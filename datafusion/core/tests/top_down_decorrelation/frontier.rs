// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::streaming::StreamingTable;
use datafusion::common::JoinType;
use datafusion::common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{Distinct, MaterializedCtePlan};
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::{RecordBatchStream, displayable, execute_stream};
use futures::{Stream, StreamExt};
use tokio::sync::Notify;

use super::cases::{Inputs, SEEDS, Shape, select, values};
use super::oracle::{Comparison, Expr, Query, Relation, Value};
use super::{
    DECORRELATION_OPTION, DFResult, LogicalPlan, SessionConfig, SessionContext,
    native_sql,
};

const BOUNDED: &str = "top_down_decorrelation_exact_domain";
const STREAMING: &str = "top_down_decorrelation_streaming_equality";

fn enabled_context() -> DFResult<SessionContext> {
    let mut config = SessionConfig::new();
    config.options_mut().set(DECORRELATION_OPTION, "true")?;
    Ok(SessionContext::new_with_config(config))
}

async fn analyzed(
    ctx: &SessionContext,
    sql: &str,
) -> DFResult<(LogicalPlan, Option<&'static str>)> {
    let state = ctx.state();
    let plan = state.create_logical_plan(sql).await?;
    let mut route = None;
    let result = state.analyzer().execute_and_check(
        plan,
        state.config_options(),
        |plan, rule| {
            if rule.name() == "top_down_decorrelation_analysis" {
                plan.apply(|node| {
                    match node {
                        LogicalPlan::MaterializedCte(_) => route = Some(BOUNDED),
                        LogicalPlan::Join(join)
                            if join.join_type == JoinType::RightSemi =>
                        {
                            route = Some(STREAMING);
                        }
                        _ => {}
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
                .unwrap();
            }
        },
    )?;
    Ok((result, route))
}

#[tokio::test]
async fn bounded_exists_takes_exact_domain_route() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (1), (2), (NULL)) o(k)
        WHERE EXISTS (SELECT 1 FROM (VALUES (1), (1), (NULL)) i(k) WHERE i.k = o.k)";
    let (_, route) = analyzed(&ctx, sql).await?;
    assert_eq!(route, Some(BOUNDED));
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_sorted_eq!(
        ["+---+", "| k |", "+---+", "| 1 |", "| 1 |", "+---+"],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn exact_domain_keeps_qualified_duplicate_names_and_public_order() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT j.k, o.k, o.payload
        FROM (VALUES (1, 10), (2, 20)) o(k, payload) CROSS JOIN (VALUES (3)) j(k)
        WHERE EXISTS (SELECT 1 FROM (VALUES (1), (2)) i(k) WHERE i.k = o.k)
        ORDER BY o.k DESC";
    let (plan, route) = analyzed(&ctx, sql).await?;
    assert_eq!(route, Some(BOUNDED));
    assert_eq!(plan.schema().field_names(), ["j.k", "o.k", "o.payload"]);
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_eq!(
        [
            "+---+---+---------+",
            "| k | k | payload |",
            "+---+---+---------+",
            "| 3 | 2 | 20      |",
            "| 3 | 1 | 10      |",
            "+---+---+---------+"
        ],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn out_of_scope_exists_uses_the_original_plan() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (2), (NULL)) o(k)
        WHERE NOT EXISTS (SELECT 1 FROM (VALUES (1), (NULL)) i(k) WHERE i.k = o.k)";
    assert_eq!(analyzed(&ctx, sql).await?.1, None);
    for ctx in [&ctx, &SessionContext::new()] {
        let rows = ctx.sql(sql).await?.collect().await?;
        datafusion::assert_batches_sorted_eq!(
            ["+---+", "| k |", "+---+", "|   |", "| 2 |", "+---+"],
            &rows
        );
    }
    Ok(())
}

#[tokio::test]
async fn exists_reads_correlated_values() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (1), (2), (NULL)) o(k)
        WHERE EXISTS (SELECT 1 FROM (VALUES (o.k)) i(k) WHERE i.k = 1)";
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_sorted_eq!(
        ["+---+", "| k |", "+---+", "| 1 |", "| 1 |", "+---+"],
        &rows
    );
    assert_eq!(analyzed(&ctx, sql).await?.1, Some(BOUNDED));
    Ok(())
}

#[tokio::test]
async fn nested_exists_uses_parent_and_grandparent() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (1), (2), (NULL)) o(k)
        WHERE EXISTS (
            SELECT 1 FROM (VALUES (1), (2), (NULL)) i(k)
            WHERE EXISTS (
                SELECT 1 FROM (VALUES (1), (2)) j(k)
                WHERE j.k = o.k AND j.k = i.k
            )
        )";
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+", "| k |", "+---+", "| 1 |", "| 1 |", "| 2 |", "+---+"
        ],
        &rows
    );
    assert_eq!(analyzed(&ctx, sql).await?.1, Some(BOUNDED));
    Ok(())
}

#[tokio::test]
async fn generated_exact_domains_match_oracle() -> DFResult<()> {
    let ctx = enabled_context()?;
    for seed in SEEDS {
        let query = Inputs::generate(seed).query(Shape::Exists);
        assert_eq!(
            analyzed(&ctx, &query.sql()).await?.1,
            Some(BOUNDED),
            "seed {seed}"
        );
        let actual = native_sql(&ctx, &query).await;
        assert!(
            actual.matches(&query.evaluate().result),
            "seed {seed}\n{}\n{actual:?}",
            query.sql()
        );
    }
    Ok(())
}

fn nested(level: usize, last: usize) -> Relation {
    let number = |value| Value::Int(Some(value));
    let pair = |key, payload| vec![number(key), number(payload)];
    if level == 0 {
        return select(
            values(
                2,
                vec![
                    pair(1, 10),
                    pair(1, 10),
                    pair(2, 20),
                    vec![Value::Int(None), number(20)],
                ],
            ),
            Some(Expr::Exists(Box::new(nested(1, last)))),
            vec![Expr::int_col(0, 0), Expr::int_col(0, 1)],
        );
    }
    let test = if level == last {
        let eq = |local, depth, captured| {
            Expr::Compare(
                Comparison::Equal,
                Box::new(Expr::int_col(0, local)),
                Box::new(Expr::int_col(depth, captured)),
            )
        };
        Expr::And(
            Box::new(eq(0, last, 0)),
            Box::new(Expr::And(Box::new(eq(1, last, 1)), Box::new(eq(0, 1, 0)))),
        )
    } else {
        Expr::Exists(Box::new(nested(level + 1, last)))
    };
    select(
        values(2, vec![pair(1, 10), pair(1, 20), pair(2, 10)]),
        Some(test),
        vec![Expr::int_col(0, 0)],
    )
}

#[tokio::test]
async fn deep_exists_owns_each_dependency_and_reads_each_domain_once() -> DFResult<()> {
    let ctx = enabled_context()?;
    for depth in 2..=10 {
        let query = Query {
            relation: nested(0, depth),
            order_by: vec![],
        };
        let (plan, route) = analyzed(&ctx, &query.sql()).await?;
        assert_eq!(route, Some(BOUNDED), "depth {depth}");
        let mut domains = 0;
        let mut semis = 0;
        plan.apply(|node| {
            match node {
                LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte))
                    if matches!(
                        cte.body().as_ref(),
                        LogicalPlan::Distinct(Distinct::All(_))
                    ) =>
                {
                    domains += 1;
                    assert_eq!(cte.scans()?.len(), 1, "depth {depth}");
                }
                LogicalPlan::Join(join) if join.join_type == JoinType::LeftSemi => {
                    semis += 1
                }
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!((domains, semis), (depth, depth), "depth {depth}");
        let actual = native_sql(&ctx, &query).await;
        assert!(
            actual.matches(&query.evaluate().result),
            "depth {depth}\n{}\n{actual:?}",
            query.sql()
        );
    }
    Ok(())
}

#[tokio::test]
async fn independent_frontier_finishes_local_exists_before_attaching_parent()
-> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (1), (2)) o(k)
        WHERE EXISTS (
            SELECT 1 FROM (
                SELECT i.k FROM (VALUES (1), (2)) i(k)
                WHERE EXISTS (SELECT 1 FROM (VALUES (2)) j(k) WHERE j.k = i.k)
                  AND EXISTS (SELECT 1 FROM (VALUES (1)) j(k) WHERE j.k < i.k)
            ) m
            WHERE m.k = o.k
        )";
    assert_eq!(analyzed(&ctx, sql).await?.1, Some(BOUNDED));
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_eq!(["+---+", "| k |", "+---+", "| 2 |", "+---+"], &rows);
    Ok(())
}

#[tokio::test]
async fn null_safe_user_comparison_keeps_null_binding() -> DFResult<()> {
    let ctx = enabled_context()?;
    let sql = "SELECT o.k FROM (VALUES (1), (NULL), (NULL)) o(k)
        WHERE EXISTS (SELECT 1 FROM (VALUES (2), (NULL)) i(k)
                      WHERE i.k IS NOT DISTINCT FROM o.k)";
    assert_eq!(analyzed(&ctx, sql).await?.1, Some(BOUNDED));
    let rows = ctx.sql(sql).await?.collect().await?;
    datafusion::assert_batches_eq!(
        ["+---+", "| k |", "+---+", "|   |", "|   |", "+---+"],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn independent_exists_has_empty_and_nonempty_identity() -> DFResult<()> {
    let ctx = enabled_context()?;
    for (predicate, expected) in [("i.k = 1", 3), ("i.k = 2", 0)] {
        let sql = format!(
            "SELECT o.k FROM (VALUES (1), (1), (NULL)) o(k)
             WHERE EXISTS (SELECT 1 FROM (VALUES (1)) i(k) WHERE {predicate})"
        );
        let (plan, _) = analyzed(&ctx, &sql).await?;
        assert!(plan.exists(|node| Ok(matches!(node, LogicalPlan::Join(join) if join.join_type == JoinType::LeftSemi && join.on.is_empty())))?);
        let batches = ctx.sql(&sql).await?.collect().await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            expected
        );
    }
    Ok(())
}

#[tokio::test]
async fn correlated_values_constructor_rows_are_a_bag() -> DFResult<()> {
    let ctx = enabled_context()?;
    let (plan, route) = analyzed(
        &ctx,
        "SELECT o.k FROM (VALUES (1), (1), (NULL)) o(k)
        WHERE EXISTS (SELECT * FROM (VALUES (o.k), (o.k)) i(k))",
    )
    .await?;
    assert_eq!(route, Some(BOUNDED));
    let LogicalPlan::Projection(projection) = plan else {
        panic!("expected a public projection");
    };
    let inner_bag = Arc::unwrap_or_clone(projection.input)
        .transform_down(|node| match node {
            LogicalPlan::Join(join) if join.join_type == JoinType::LeftSemi => {
                Ok(Transformed::yes(Arc::unwrap_or_clone(join.right)))
            }
            _ => Ok(Transformed::no(node)),
        })
        .data()?;
    let value = inner_bag.schema().columns()[0].clone();
    let rows = ctx
        .execute_logical_plan(inner_bag)
        .await?
        .select(vec![datafusion::logical_expr::Expr::Column(value)])?
        .collect()
        .await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+", "| k |", "+---+", "|   |", "|   |", "| 1 |", "| 1 |", "+---+"
        ],
        &rows
    );
    Ok(())
}

#[derive(Debug)]
struct OpenEnded {
    batch: RecordBatch,
    dropped: Arc<Notify>,
}

struct OpenEndedStream {
    first: Option<RecordBatch>,
    schema: SchemaRef,
    dropped: Arc<Notify>,
}

impl Drop for OpenEndedStream {
    fn drop(&mut self) {
        self.dropped.notify_one();
    }
}

impl Stream for OpenEndedStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        match self.first.take() {
            Some(batch) => Poll::Ready(Some(Ok(batch))),
            None => Poll::Pending,
        }
    }
}

impl RecordBatchStream for OpenEndedStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl PartitionStream for OpenEnded {
    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        Box::pin(OpenEndedStream {
            first: Some(self.batch.clone()),
            schema: self.batch.schema(),
            dropped: Arc::clone(&self.dropped),
        })
    }
}

#[tokio::test]
async fn live_outer_returns_first_row_and_releases_on_drop() -> DFResult<()> {
    for enabled in [false, true] {
        let mut config = SessionConfig::new();
        config
            .options_mut()
            .set(DECORRELATION_OPTION, if enabled { "true" } else { "false" })?;
        let ctx = SessionContext::new_with_config(config);
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )?;
        let dropped = Arc::new(Notify::new());
        let source = StreamingTable::try_new(
            schema,
            vec![Arc::new(OpenEnded {
                batch,
                dropped: Arc::clone(&dropped),
            })],
        )?
        .with_infinite_table(true);
        ctx.register_table("live", Arc::new(source))?;
        let sql = "SELECT o.k FROM live o WHERE EXISTS
            (SELECT 1 FROM (VALUES (1), (2)) i(k) WHERE i.k = o.k) LIMIT 1";
        assert_eq!(analyzed(&ctx, sql).await?.1, enabled.then_some(STREAMING));
        let frame = ctx.sql(sql).await?;
        let task = Arc::new(frame.task_ctx());
        let plan = frame.create_physical_plan().await?;
        let physical = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            physical.lines().any(|line| {
                line.contains("HashJoinExec")
                    && line.contains("join_type=RightSemi")
                    && line.contains("fetch=1")
            }),
            "{physical}"
        );
        let mut stream = execute_stream(plan, task)?;
        let first = tokio::time::timeout(Duration::from_secs(3), stream.next())
            .await
            .expect("the first match must arrive while the input remains pending")
            .expect("the first match")?;
        datafusion::assert_batches_eq!(
            ["+---+", "| k |", "+---+", "| 1 |", "+---+"],
            &[first]
        );
        drop(stream);
        tokio::time::timeout(Duration::from_secs(3), dropped.notified())
            .await
            .expect("dropping execution must release the probe stream");
    }
    Ok(())
}
