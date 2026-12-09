// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::{ArrayRef, AsArray, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{
    DataType, Field, Int32Type, Int64Type, Schema, SchemaRef,
};
use datafusion::catalog::streaming::StreamingTable;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, ScalarValue, exec_err};
use datafusion::dataframe::DataFrame;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{
    Accumulator, Aggregate, CorrelationScope, Distinct, Expr, JoinType, LogicalPlan,
    LogicalPlanBuilder, MaterializedCtePlan, Volatility, create_udaf, create_udf, exists,
    lit, out_ref_col,
};
use datafusion::optimizer::analyzer::{Analyzer, AnalyzerRule};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::{SendableRecordBatchStream, collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use rand::{Rng, SeedableRng, rngs::StdRng};

#[path = "top_down_decorrelation/follow_up.rs"]
mod follow_up;

type Row = Vec<ScalarValue>;

async fn query_rows(
    ctx: &SessionContext,
    sql: &str,
    bindings: &[ScalarValue],
) -> Result<Vec<Row>> {
    let query = ctx.sql(sql).await?;
    let query = if bindings.is_empty() {
        query
    } else {
        query.with_param_values(bindings.to_vec())?
    };
    dataframe_rows(query).await
}

async fn dataframe_rows(query: DataFrame) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for batch in query.collect().await? {
        for index in 0..batch.num_rows() {
            let row = batch
                .columns()
                .iter()
                .map(|column| ScalarValue::try_from_array(column.as_ref(), index))
                .collect::<Result<_>>()?;
            rows.push(row);
        }
    }
    Ok(rows)
}

async fn reference_exists(
    ctx: &SessionContext,
    outer_sql: &str,
    inner_sql: &str,
) -> Result<Vec<Row>> {
    let mut matches = Vec::new();
    for outer_row in query_rows(ctx, outer_sql, &[]).await? {
        if !query_rows(ctx, inner_sql, &outer_row).await?.is_empty() {
            matches.push(outer_row);
        }
    }
    Ok(matches)
}

fn assert_row_bag(actual: Vec<Row>, expected: &[Row]) {
    compare_row_bags(actual, expected).unwrap_or_else(|message| panic!("{message}"));
}

fn compare_row_bags(
    mut actual: Vec<Row>,
    expected: &[Row],
) -> std::result::Result<(), String> {
    for row in expected {
        let Some(index) = actual.iter().position(|candidate| candidate == row) else {
            return Err(format!("Missing row {row:?} in remaining rows {actual:?}"));
        };
        actual.swap_remove(index);
    }
    if !actual.is_empty() {
        return Err(format!("Unexpected rows {actual:?}"));
    }
    Ok(())
}

async fn nested_exists_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    for sql in [
        "CREATE TABLE outer_rows(g INT, cohort INT) AS
            VALUES (1, 10), (1, 10), (2, 10), (3, 20), (NULL, 20), (4, 30)",
        "CREATE TABLE parent_rows(p INT, cohort INT) AS
            VALUES (101, 10), (202, 20), (303, 30)",
        "CREATE TABLE leaf_rows(p INT, g INT) AS
            VALUES (101, 1), (202, NULL), (303, 2)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }

    Ok(ctx)
}

const OUTER_ROWS: &str = "SELECT g, cohort FROM outer_rows";
const INNER_MATCH: &str = "SELECT 1 FROM parent_rows m JOIN leaf_rows i ON i.p = m.p
                           WHERE m.cohort = $2 AND i.g IS NOT DISTINCT FROM $1";
const NESTED_EXISTS: &str = "EXISTS (
    SELECT 1 FROM parent_rows m
    WHERE m.cohort = o.cohort AND EXISTS (
        SELECT 1 FROM leaf_rows i WHERE i.p = m.p AND i.g IS NOT DISTINCT FROM o.g
    )
)";

#[tokio::test]
async fn oracle_nested_exists_preserves_outer_bag() -> Result<()> {
    let ctx = nested_exists_context().await?;
    let rows = reference_exists(&ctx, OUTER_ROWS, INNER_MATCH).await?;

    let matched = vec![ScalarValue::from(1_i32), ScalarValue::from(10_i32)];
    assert_row_bag(
        rows,
        &[
            matched.clone(),
            matched,
            vec![ScalarValue::Int32(None), ScalarValue::from(20_i32)],
        ],
    );
    Ok(())
}

#[tokio::test]
async fn seeded_nullable_consumers_match_oracle() -> Result<()> {
    let mut config = SessionConfig::new().with_target_partitions(2);
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("v", DataType::Int32, true),
    ]));
    let group = "FROM inner_rows i WHERE i.k IS NOT DISTINCT FROM o.k";
    let sql = format!(
        "SELECT o.k, o.v,
            EXISTS (SELECT 1 {group}),
            o.v IN (SELECT i.v {group}),
            o.v NOT IN (SELECT i.v {group}),
            o.v < ANY (SELECT i.v {group}),
            o.v <= ALL (SELECT i.v {group}),
            (SELECT count(*) {group}),
            (SELECT min(i.v) {group})
         FROM outer_rows o"
    );

    for seed in 0..64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let values = [None, Some(-1), Some(0), Some(1)];
        let mut pick = || values[rng.random_range(0..values.len())];
        let mut outer = (0..7).map(|_| (pick(), pick())).collect::<Vec<_>>();
        outer.push(outer[0]);
        let inner = (0..seed % 8).map(|_| (pick(), pick())).collect::<Vec<_>>();
        for (table, rows) in [("outer_rows", &outer), ("inner_rows", &inner)] {
            let (keys, values): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(keys)),
                    Arc::new(Int32Array::from(values)),
                ],
            )?;
            ctx.deregister_table(table)?;
            ctx.register_batch(table, batch)?;
        }
        let expected = outer
            .into_iter()
            .map(|(key, probe)| {
                let matches = inner
                    .iter()
                    .filter_map(|&(k, v)| (k == key).then_some(v))
                    .collect::<Vec<_>>();
                let quantify = |compare: fn(i32, i32) -> bool, decisive: bool| {
                    let mut result = Some(!decisive);
                    for &value in &matches {
                        match probe.zip(value).map(|(a, b)| compare(a, b)) {
                            Some(value) if value == decisive => return Some(value),
                            None => result = None,
                            _ => {}
                        }
                    }
                    result
                };
                let membership = quantify(|a, b| a == b, true);
                vec![
                    ScalarValue::Int32(key),
                    ScalarValue::Int32(probe),
                    ScalarValue::Boolean(Some(!matches.is_empty())),
                    ScalarValue::Boolean(membership),
                    ScalarValue::Boolean(membership.map(|value| !value)),
                    ScalarValue::Boolean(quantify(|a, b| a < b, true)),
                    ScalarValue::Boolean(quantify(|a, b| a <= b, false)),
                    ScalarValue::Int64(Some(matches.len() as i64)),
                    ScalarValue::Int32(matches.iter().flatten().copied().min()),
                ]
            })
            .collect::<Vec<_>>();
        assert_row_bag(query_rows(&ctx, &sql, &[]).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn nested_exists_matches_reference() -> Result<()> {
    let ctx = nested_exists_context().await?;
    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = false",
        &[],
    )
    .await?;
    let filtered =
        format!("SELECT o.g, o.cohort FROM outer_rows o WHERE {NESTED_EXISTS}");
    let error = query_rows(&ctx, &filtered, &[]).await.unwrap_err();
    assert!(error.to_string().contains("No field named o.g"), "{error}");

    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        &[],
    )
    .await?;
    let expected = reference_exists(&ctx, OUTER_ROWS, INNER_MATCH).await?;
    assert_row_bag(query_rows(&ctx, &filtered, &[]).await?, &expected);

    let mut excluded = Vec::new();
    let projected = query_rows(&ctx, OUTER_ROWS, &[])
        .await?
        .into_iter()
        .map(|mut row| {
            let found = expected.contains(&row);
            if !found {
                excluded.push(row.clone());
            }
            row.extend([ScalarValue::from(found), ScalarValue::from(!found)]);
            row
        })
        .collect::<Vec<_>>();
    let negated =
        format!("SELECT o.g, o.cohort FROM outer_rows o WHERE NOT {NESTED_EXISTS}");
    assert_row_bag(query_rows(&ctx, &negated, &[]).await?, &excluded);

    let sql = format!(
        "SELECT o.g, o.cohort, {NESTED_EXISTS}, NOT {NESTED_EXISTS} FROM outer_rows o"
    );
    assert_row_bag(query_rows(&ctx, &sql, &[]).await?, &projected);
    let query = ctx.sql(&sql).await?;
    let original_schema = query.schema().clone();
    let plan = query.into_optimized_plan()?;
    assert_eq!(plan.schema().fields(), original_schema.fields());
    let mut mark_joins = 0;
    plan.apply_with_subqueries(|plan| {
        assert!(!matches!(plan, LogicalPlan::Subquery(_)));
        if let LogicalPlan::Join(join) = plan
            && join.join_type == JoinType::LeftMark
        {
            mark_joins += 1;
        }
        plan.apply_expressions(|expr| {
            expr.apply(|expr| {
                assert!(!matches!(
                    expr,
                    Expr::OuterReferenceColumn(..)
                        | Expr::BoundOuterReferenceColumn(..)
                        | Expr::Exists(_)
                ));
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    assert!(mark_joins > 0);

    let explain = query_rows(&ctx, &format!("EXPLAIN VERBOSE {sql}"), &[]).await?;
    let analyzer_passes = explain
        .iter()
        .filter(|row| {
            row[0] == ScalarValue::from("logical_plan after decorrelate_subqueries")
        })
        .count();
    assert_eq!(analyzer_passes, 1);
    Ok(())
}

#[tokio::test]
async fn replanning_bound_sql_with_experiment_disabled() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let experimental = SessionContext::new_with_config(config);
    let sql = "SELECT o.k, (WITH q AS (SELECT o.k AS carried)
        SELECT (SELECT q.carried FROM q) FROM (VALUES (9)) o(k)) AS result
        FROM (VALUES (1), (3)) o(k)";
    let (_, plan) = experimental.sql(sql).await?.into_parts();
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = false;
    let legacy = SessionContext::new_with_config(config);
    let query = legacy.execute_logical_plan(plan).await?;
    let expected = [1_i64, 3].map(|key| vec![key.into(), key.into()]);
    assert_row_bag(dataframe_rows(query).await?, &expected);
    legacy.register_table("bound_cte_view", experimental.sql(sql).await?.into_view())?;
    assert_row_bag(
        query_rows(&legacy, "SELECT k, result FROM bound_cte_view", &[]).await?,
        &expected,
    );
    Ok(())
}

#[tokio::test]
async fn raw_sql_unparse_requires_analysis_of_bound_captures() -> Result<()> {
    use datafusion::sql::unparser::plan_to_sql;

    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    ctx.sql("CREATE TABLE bound_keys(k INT) AS VALUES (1), (2)")
        .await?
        .collect()
        .await?;
    let (_, plan) = ctx
        .sql(
            "SELECT o.k FROM bound_keys o WHERE EXISTS (
        SELECT 1 FROM bound_keys i WHERE i.k = o.k
    )",
        )
        .await?
        .into_parts();
    let error = plan_to_sql(&plan).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Analyze experimental SQL bindings before unparsing"),
        "{error}"
    );
    Ok(())
}

#[derive(Debug)]
struct ElideOuterCapture;

impl AnalyzerRule for ElideOuterCapture {
    fn name(&self) -> &str {
        "elide_outer_capture"
    }

    fn analyze(&self, plan: LogicalPlan, _: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|plan| {
            plan.map_expressions(|expr| {
                expr.transform_up(|expr| {
                    Ok(match expr {
                        Expr::BoundOuterReferenceColumn(..) => {
                            Transformed::yes(lit(5_i64))
                        }
                        expr => Transformed::no(expr),
                    })
                })
            })
        })
        .map(|plan| plan.data)
    }
}

#[tokio::test]
async fn analyzer_can_elide_the_only_lateral_capture() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let (state, plan) = ctx
        .sql(
            "SELECT x.k FROM (VALUES (5)) p(k),
         LATERAL (SELECT p.k AS k) x JOIN (VALUES (1)) y(z) ON true",
        )
        .await?
        .into_parts();
    let mut analyzer = Analyzer::new();
    analyzer.rules.insert(0, Arc::new(ElideOuterCapture));
    let plan = analyzer.execute_and_check(plan, state.config_options(), |_, _| {})?;
    assert_ne!(
        plan.apply_with_subqueries(|plan| Ok(match plan {
            LogicalPlan::Subquery(_) => TreeNodeRecursion::Stop,
            _ if CorrelationScope::from_plan(plan).is_some() => TreeNodeRecursion::Stop,
            _ => TreeNodeRecursion::Continue,
        }))?,
        TreeNodeRecursion::Stop,
    );
    let query = ctx.execute_logical_plan(plan).await?;
    assert_row_bag(
        dataframe_rows(query).await?,
        &[vec![ScalarValue::Int64(Some(5))]],
    );
    Ok(())
}

#[tokio::test]
async fn nested_domain_contains_only_co_occurring_keys() -> Result<()> {
    let ctx = nested_exists_context().await?;
    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        &[],
    )
    .await?;
    let sql = "SELECT o.g, o.cohort FROM outer_rows o WHERE EXISTS (
        SELECT 1 FROM (SELECT m.p FROM parent_rows m WHERE m.cohort = o.cohort) m
        WHERE EXISTS (SELECT 1 FROM leaf_rows i WHERE i.p = m.p AND i.g IS NOT DISTINCT FROM o.g)
    )";
    let expected = reference_exists(&ctx, OUTER_ROWS, INNER_MATCH).await?;
    assert_row_bag(query_rows(&ctx, sql, &[]).await?, &expected);

    let (state, plan) = ctx.sql(sql).await?.into_parts();
    let analyzed =
        state
            .analyzer()
            .execute_and_check(plan, state.config_options(), |_, _| {})?;
    let mut outer = None;
    analyzed.apply(|plan| {
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan {
            outer = Some(cte.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let outer = outer.expect("the outer input is materialized");

    let mut nested_domain = None;
    outer.continuation().apply(|plan| {
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(nested)) = plan {
            nested.continuation().apply(|plan| {
                if let LogicalPlan::Distinct(Distinct::All(input)) = plan
                    && let LogicalPlan::Projection(projection) = input.as_ref()
                    && let LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(scan)) =
                        projection.input.as_ref()
                    && scan.id() == nested.id()
                {
                    nested_domain = Some((nested.clone(), plan.clone()));
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        } else {
            Ok(TreeNodeRecursion::Continue)
        }
    })?;
    let (nested, domain) =
        nested_domain.expect("the inner domain reads the nested left input");
    // Retain both CTE owners while examining the rows that feed the inner subquery.
    let nested = nested
        .map_continuation(|_| Ok(Transformed::yes(domain)))?
        .data;
    let outer = outer
        .map_continuation(|_| Ok(Transformed::yes(nested.into())))?
        .data;
    let tuples = dataframe_rows(ctx.execute_logical_plan(outer.into()).await?).await?;
    assert_row_bag(
        tuples,
        &[
            vec![ScalarValue::from(1_i32), ScalarValue::from(101_i32)],
            vec![ScalarValue::from(2_i32), ScalarValue::from(101_i32)],
            vec![ScalarValue::from(3_i32), ScalarValue::from(202_i32)],
            vec![ScalarValue::Int32(None), ScalarValue::from(202_i32)],
            vec![ScalarValue::from(4_i32), ScalarValue::from(303_i32)],
        ],
    );
    Ok(())
}

#[tokio::test]
async fn outer_volatile_input_is_evaluated_once() -> Result<()> {
    let mut config = SessionConfig::new().with_target_partitions(1);
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let calls = Arc::new(AtomicUsize::new(0));
    let udf_calls = Arc::clone(&calls);
    ctx.register_udf(create_udf(
        "ticket",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            udf_calls.fetch_add(1, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    let rows = query_rows(
        &ctx,
        "SELECT o.k, EXISTS (SELECT 1 FROM (VALUES (1)) i(k) WHERE i.k = o.k)
         FROM (SELECT ticket(v.k) AS k FROM (VALUES (1), (1), (2)) v(k)) o",
        &[],
    )
    .await?;
    assert_row_bag(
        rows,
        &[
            vec![ScalarValue::from(1_i64), ScalarValue::from(true)],
            vec![ScalarValue::from(1_i64), ScalarValue::from(true)],
            vec![ScalarValue::from(2_i64), ScalarValue::from(false)],
        ],
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);

    let rows = query_rows(
        &ctx,
        "SELECT o.k, x.matched
         FROM (SELECT ticket(v.k) AS k FROM (VALUES (1), (1), (2)) v(k)) o
         LEFT JOIN LATERAL (
             SELECT true AS matched FROM (VALUES (1)) i(k) WHERE i.k >= o.k
         ) x ON true",
        &[],
    )
    .await?;
    assert_row_bag(
        rows,
        &[
            vec![ScalarValue::from(1_i64), ScalarValue::from(true)],
            vec![ScalarValue::from(1_i64), ScalarValue::from(true)],
            vec![ScalarValue::from(2_i64), ScalarValue::Boolean(None)],
        ],
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn simple_equalities_eliminate_the_domain() -> Result<()> {
    let ctx = simple_equality_context().await?;
    for (sql, reference) in [
        (
            "SELECT o.k, EXISTS (SELECT 1 FROM inner_rows i WHERE o.k = i.k AND i.p > 0)
             FROM outer_rows o",
            "SELECT k, k IS NOT NULL AND k = 1 FROM outer_rows",
        ),
        (
            "SELECT o.k, EXISTS (SELECT 1 FROM inner_rows i WHERE o.k = i.k AND o.p <= i.p)
             FROM outer_rows o",
            "SELECT k, k IS NOT NULL AND k = 1 AND p <= 10 FROM outer_rows",
        ),
        (
            "SELECT o.k, x.p FROM outer_rows o LEFT JOIN LATERAL (
                 SELECT i.p FROM inner_rows i WHERE i.k = o.k
             ) AS x(p) ON x.p > 0",
            "SELECT o.k, i.p FROM outer_rows o LEFT JOIN inner_rows i
             ON i.k = o.k AND i.p > 0",
        ),
        (
            "SELECT o.k, o.p NOT IN (SELECT i.p FROM inner_rows i WHERE i.k = o.k)
             FROM outer_rows o",
            "SELECT k, NOT (p = 10 AND k IS NOT NULL AND k = 1) FROM outer_rows",
        ),
        (
            "SELECT o.k, o.k IN (SELECT i.k FROM inner_rows i WHERE i.p = o.p)
             FROM outer_rows o",
            "SELECT k, CASE WHEN p <> 10 THEN false WHEN k = 1 THEN true END FROM outer_rows",
        ),
        (
            "SELECT o.k, o.p IN (SELECT i.k FROM inner_rows i WHERE i.k = o.k)
             FROM outer_rows o",
            "SELECT k, false FROM outer_rows",
        ),
    ] {
        let expected = query_rows(&ctx, reference, &[]).await?;
        let query = ctx.sql(sql).await?;
        let plan = query.clone().into_optimized_plan()?;
        assert_row_bag(dataframe_rows(query).await?, &expected);
        assert!(
            !plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?,
            "{}",
            plan.display_indent()
        );
    }
    Ok(())
}

#[tokio::test]
async fn nullable_membership_uses_both_correlation_keys() -> Result<()> {
    let ctx = simple_equality_context().await?;
    for sql in [
        "CREATE TABLE probes(id INT, a INT, b INT, probe INT) AS VALUES
         (1, 1, 1, 10), (2, 1, 1, 20), (3, 1, 1, NULL), (4, 1, 2, 20),
         (5, 1, 2, NULL), (6, 1, 3, NULL), (7, 1, NULL, 10), (8, NULL, 1, NULL)",
        "CREATE TABLE compared(a INT, b INT, v INT) AS VALUES
         (1, 1, 10), (1, 1, NULL), (1, 2, 10), (1, NULL, NULL), (NULL, 1, 10)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    let query = ctx
        .sql(
            "SELECT id, probe IN (SELECT i.v FROM compared i WHERE i.a=o.a AND i.b=o.b)
              FROM probes o ORDER BY id",
        )
        .await?;
    let plan = query.clone().into_optimized_plan()?;
    assert!(plan.exists(|node| Ok(matches!(node, LogicalPlan::Join(join)
        if join.null_aware && join.null_aware_value_keys == 1 && join.on.len() == 3
        && matches!(&join.on[0].0, Expr::Column(column) if column.name == "probe"))))?);
    assert!(!plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?);
    let rows = dataframe_rows(query).await?;
    let actual = rows
        .into_iter()
        .map(|row| row[1].clone())
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        [
            Some(true),
            None,
            None,
            Some(false),
            None,
            Some(false),
            Some(false),
            Some(false)
        ]
        .map(ScalarValue::Boolean)
    );
    Ok(())
}

async fn simple_equality_context() -> Result<SessionContext> {
    let mut config = SessionConfig::new().with_target_partitions(1);
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    for sql in [
        "CREATE TABLE outer_rows(k INT, p INT NOT NULL) AS
         VALUES (1, 10), (1, 10), (1, 42), (NULL, 10), (2, 10), (2, 20)",
        "CREATE TABLE inner_rows(k INT, p INT NOT NULL) AS
         VALUES (1, 10), (1, 10), (NULL, 10), (3, 99)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    Ok(ctx)
}

#[tokio::test]
async fn global_aggregate_uses_the_binding_domain_once_for_exact_equality() -> Result<()>
{
    let ctx = simple_equality_context().await?;
    let sql = "SELECT o.k, x.c, x.s FROM outer_rows o CROSS JOIN LATERAL (
                   SELECT count(*) AS c, sum(i.p) FILTER (WHERE i.p < 20) AS s
                   FROM inner_rows i WHERE i.k = o.k
               ) x";
    let reference = "SELECT o.k, coalesce(i.c, 0), i.s FROM outer_rows o LEFT JOIN (
                         SELECT k, count(*) AS c, sum(p) FILTER (WHERE p < 20) AS s
                         FROM inner_rows GROUP BY k
                     ) i ON i.k = o.k";
    let expected = query_rows(&ctx, reference, &[]).await?;
    let query = ctx.sql(sql).await?;
    let mut scans = 0;
    let plan = query.clone().into_optimized_plan()?;
    plan.apply(|node| {
        scans += usize::from(matches!(
            node,
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(_))
        ));
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert_row_bag(dataframe_rows(query).await?, &expected);
    assert_eq!(scans, 2, "{}", plan.display_indent());
    Ok(())
}

#[tokio::test]
async fn domain_preserves_the_evaluation_scope_of_a_bound_function() -> Result<()> {
    let ctx = simple_equality_context().await?;
    ctx.register_udf(create_udf(
        "abs",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Immutable,
        Arc::new(|args| {
            if args[0]
                .clone()
                .into_array(1)?
                .as_primitive::<Int32Type>()
                .values()
                .contains(&99)
            {
                return exec_err!("unmatched input evaluated");
            }
            Ok(args[0].clone())
        }),
    ));
    let query = ctx
        .sql(
            "SELECT x.p FROM outer_rows o CROSS JOIN LATERAL (
             SELECT abs(i.p) AS p FROM inner_rows i WHERE i.k = o.k
         ) x",
        )
        .await?;
    let plan = query.clone().into_optimized_plan()?;
    assert!(plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?);
    assert_row_bag(
        dataframe_rows(query).await?,
        &vec![vec![ScalarValue::from(10_i32)]; 6],
    );
    Ok(())
}

#[derive(Debug)]
struct CountingOuterSource {
    schema: SchemaRef,
    executions: Arc<AtomicUsize>,
}

impl PartitionStream for CountingOuterSource {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let execution = self.executions.fetch_add(1, Ordering::Relaxed);
        let keys = if execution == 0 { [1, 1, 2] } else { [3, 3, 4] };
        let batch = RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![Arc::new(Int32Array::from(keys.to_vec()))],
        );
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            futures::stream::iter([batch.map_err(Into::into)]),
        ))
    }
}

#[tokio::test]
async fn domain_reads_each_outer_source_partition_once_per_query() -> Result<()> {
    let ctx = simple_equality_context().await?;
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
    let executions = Arc::new(AtomicUsize::new(0));
    ctx.register_table(
        "changing_outer",
        Arc::new(StreamingTable::try_new(
            Arc::clone(&schema),
            vec![Arc::new(CountingOuterSource {
                schema,
                executions: Arc::clone(&executions),
            })],
        )?),
    )?;
    let sql = "SELECT o.k, EXISTS (SELECT 1 FROM inner_rows i WHERE i.k >= o.k) AS e
               FROM changing_outer o ORDER BY o.k";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(executions.load(Ordering::Relaxed), 0);
    let batches = collect(plan, ctx.task_ctx()).await?;
    datafusion::assert_batches_eq!(
        [
            "+---+------+",
            "| k | e    |",
            "+---+------+",
            "| 1 | true |",
            "| 1 | true |",
            "| 2 | true |",
            "+---+------+"
        ],
        &batches
    );
    assert_eq!(executions.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    let rows = query_rows(&ctx, sql, &[]).await?;
    assert_row_bag(
        rows,
        &[
            vec![ScalarValue::from(3_i32), ScalarValue::from(true)],
            vec![ScalarValue::from(3_i32), ScalarValue::from(true)],
            vec![ScalarValue::from(4_i32), ScalarValue::from(false)],
        ],
    );
    assert_eq!(executions.load(Ordering::Relaxed), 2);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn unsupported_correlation_fails_with_skip_failed_rules() -> Result<()> {
    let ctx = nested_exists_context().await?;
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "SET datafusion.optimizer.skip_failed_rules = true",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    let error = query_rows(
        &ctx,
        "SELECT COALESCE(o.g, (SELECT i.p FROM leaf_rows i WHERE i.g = o.g))
         FROM outer_rows o",
        &[],
    )
    .await
    .unwrap_err();
    assert!(
        error.to_string().contains(
            "top-down decorrelation of a conditionally evaluated scalar subquery"
        ),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn lateral_joins_match_reference() -> Result<()> {
    let ctx = nested_exists_context().await?;
    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        &[],
    )
    .await?;

    for (join, on, reference_on) in [
        ("CROSS JOIN", "", ""),
        ("INNER JOIN", "ON x.g > 0", "AND l.g > 0"),
        ("LEFT JOIN", "ON x.g > 0", "AND l.g > 0"),
    ] {
        let inner =
            "SELECT l.p, l.g FROM leaf_rows l CROSS JOIN (VALUES (0), (1)) copies(n)";
        let sql = format!(
            "SELECT o.g, x.p FROM outer_rows o {join} LATERAL (
                 {inner} WHERE l.g IS NOT DISTINCT FROM o.g
             ) x {on}"
        );
        let reference = format!(
            "SELECT p FROM ({inner} WHERE l.g IS NOT DISTINCT FROM $1 {reference_on}) x"
        );
        let mut expected = Vec::new();
        for outer in query_rows(&ctx, "SELECT g FROM outer_rows", &[]).await? {
            let matches = query_rows(&ctx, &reference, &outer).await?;
            if matches.is_empty() && join == "LEFT JOIN" {
                expected.push(vec![outer[0].clone(), ScalarValue::Int32(None)]);
            }
            expected.extend(
                matches
                    .into_iter()
                    .map(|right| vec![outer[0].clone(), right[0].clone()]),
            );
        }
        let query = ctx.sql(&sql).await?;
        let schema = query.schema().clone();
        let optimized = query.clone().into_optimized_plan()?;
        assert!(optimized.schema().iter().eq(schema.iter()));
        optimized.apply_with_subqueries(|plan| {
            assert!(!matches!(plan, LogicalPlan::Subquery(_)));
            assert!(!plan.contains_outer_reference());
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }

    Ok(())
}

#[tokio::test]
async fn ordinary_outer_joins_match_reference() -> Result<()> {
    let ctx = nested_exists_context().await?;
    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        &[],
    )
    .await?;

    let preserved = "(SELECT p FROM parent_rows WHERE cohort = $2) a";
    let nullable = "(SELECT p FROM leaf_rows WHERE g IS NOT DISTINCT FROM $1) b";
    for input in [
        format!("{preserved} LEFT JOIN {nullable} ON a.p = b.p"),
        format!("{nullable} RIGHT JOIN {preserved} ON a.p = b.p"),
    ] {
        let reference = format!("SELECT 1 FROM {input} WHERE b.p IS NULL");
        let expected = reference_exists(&ctx, OUTER_ROWS, &reference).await?;
        let correlated = reference.replace("$1", "o.g").replace("$2", "o.cohort");
        let sql =
            format!("SELECT o.g, o.cohort FROM outer_rows o WHERE EXISTS ({correlated})");
        assert_row_bag(query_rows(&ctx, &sql, &[]).await?, &expected);
    }

    Ok(())
}

async fn aggregate_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE aggregate_keys(k INT, cutoff INT) AS
         VALUES (1, 2), (1, 2), (2, 1), (3, 0), (4, 1), (NULL, 1), (NULL, 1)",
        "CREATE TABLE aggregate_rows(k INT, v INT, keep BOOLEAN) AS
         VALUES (1, 7, true), (1, 7, true), (1, NULL, true), (1, 9, false),
                (2, NULL, true), (NULL, 5, true)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    Ok(ctx)
}

#[tokio::test]
async fn aggregate_exists_matches_reference() -> Result<()> {
    let ctx = aggregate_context().await?;
    let outer = "SELECT k, cutoff FROM aggregate_keys";
    for clause in [
        "",
        "HAVING count(*) = 0",
        "HAVING count(v) < count(*) AND min(v) IS NULL",
        "GROUP BY v",
        "GROUP BY v HAVING count(*) >= $2",
    ] {
        let reference = format!(
            "SELECT count(*) FROM aggregate_rows WHERE k IS NOT DISTINCT FROM $1
             {clause}"
        );
        let subquery = reference.replace("$1", "o.k").replace("$2", "o.cutoff");
        let sql =
            format!("SELECT o.k, o.cutoff FROM ({outer}) o WHERE EXISTS ({subquery})");
        let expected = reference_exists(&ctx, outer, &reference).await?;
        assert_row_bag(query_rows(&ctx, &sql, &[]).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn aggregate_lateral_matches_reference() -> Result<()> {
    let ctx = aggregate_context().await?;
    let outer = "SELECT k, cutoff FROM aggregate_keys";
    let aggregate = "SELECT count(*) AS n, count(v) AS present, min(v) AS smallest,
                            sum(DISTINCT v) FILTER (WHERE keep) AS total
                     FROM aggregate_rows WHERE k IS NOT DISTINCT FROM $1";
    for (clause, kind, on) in [
        ("", "INNER", "true"),
        ("GROUP BY v", "LEFT", "true"),
        ("HAVING count(*) >= $2", "LEFT", "x.smallest < 8 OR x.n = 0"),
    ] {
        let subquery = format!("{aggregate} {clause}")
            .replace("$1", "o.k")
            .replace("$2", "o.cutoff");
        let sql = format!(
            "SELECT o.k, o.cutoff, x.n, x.present, x.smallest, x.total
             FROM ({outer}) o {kind} JOIN LATERAL ({subquery}) x ON {on}"
        );
        let reference = format!("SELECT * FROM ({aggregate} {clause}) x WHERE {on}");
        let mut expected = Vec::new();
        for outer in query_rows(&ctx, outer, &[]).await? {
            let matches = query_rows(&ctx, &reference, &outer).await?;
            if matches.is_empty() && kind == "LEFT" {
                let mut row = outer.clone();
                row.extend([
                    ScalarValue::Int64(None),
                    ScalarValue::Int64(None),
                    ScalarValue::Int32(None),
                    ScalarValue::Int64(None),
                ]);
                expected.push(row);
            }
            for matched in matches {
                let mut row = outer.clone();
                row.extend(matched);
                expected.push(row);
            }
        }
        let query = ctx.sql(&sql).await?;
        let plan = query.clone().into_optimized_plan()?;
        assert!(plan.schema().iter().eq(query.schema().iter()));
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn grouping_sets_match_per_binding_execution() -> Result<()> {
    let ctx = aggregate_context().await?;
    for clause in [
        "CUBE(i.v, i.keep)",
        "GROUPING SETS ((i.v), (), (i.keep, i.v), (i.v, i.keep), (i.v), ())",
        "GROUPING SETS ((i.v), (i.keep))",
    ] {
        let reference = format!(
            "SELECT i.v, i.keep, GROUPING(i.v) AS g, count(*) AS n,
                    sum(DISTINCT i.v) FILTER (WHERE i.keep) AS total
             FROM aggregate_rows i WHERE i.k IS NOT DISTINCT FROM $1
             GROUP BY {clause}"
        );
        let right = reference.replace("$1", "o.k");
        let sql = format!(
            "SELECT o.k, x.v, x.keep, x.g, x.n, x.total
             FROM aggregate_keys o CROSS JOIN LATERAL ({right}) x"
        );
        let mut expected = Vec::new();
        for key in query_rows(&ctx, "SELECT k FROM aggregate_keys", &[]).await? {
            for matched in query_rows(&ctx, &reference, &key).await? {
                let mut row = key.clone();
                row.extend(matched);
                expected.push(row);
            }
        }
        let query = ctx.sql(&sql).await?;
        let inner = ctx
            .sql(&reference)
            .await?
            .with_param_values(vec![ScalarValue::from(1_i32)])?;
        let (state, plan) = query.clone().into_parts();
        let analyzed = state.analyzer().execute_and_check(
            plan,
            state.config_options(),
            |_, _| {},
        )?;
        let (state, plan) = inner.clone().into_parts();
        let analyzed_inner = state.analyzer().execute_and_check(
            plan,
            state.config_options(),
            |_, _| {},
        )?;
        assert_eq!(
            &analyzed.schema().fields()[1..],
            &analyzed_inner.schema().fields()[..],
        );
        let optimized = query.clone().into_optimized_plan()?;
        let optimized_inner = inner.into_optimized_plan()?;
        assert_eq!(
            &optimized.schema().fields()[1..],
            &optimized_inner.schema().fields()[..],
        );
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn grouping_sets_restore_id_type_and_skip_padding_expressions() -> Result<()> {
    let ctx = aggregate_context().await?;
    let sql = "SELECT o.k, x.g, x.n FROM (VALUES (1), (2)) o(k) CROSS JOIN LATERAL (
        SELECT GROUPING(a,b,c,d,e,f,g,24 / coalesce(h, 0)) AS g,
               count(1 / coalesce(h, 0)) FILTER (WHERE 2 / coalesce(h, 0) >= 0) AS n
        FROM (VALUES (1, 10, 20, 30, 40, 50, 60, 70, 80)) i(k,a,b,c,d,e,f,g,h)
        WHERE i.k = o.k
        GROUP BY ROLLUP(a,b,c,d,e,f,g,24 / coalesce(h, 0))
    ) x";
    let query = ctx.sql(sql).await?;
    let (state, plan) = query.clone().into_parts();
    let analyzed =
        state
            .analyzer()
            .execute_and_check(plan, state.config_options(), |_, _| {})?;
    let mut restored = false;
    let mut widened = false;
    analyzed.apply(|plan| {
        if let Ok(field) = plan.schema().field_with_unqualified_name("__grouping_id") {
            match plan {
                LogicalPlan::Aggregate(_) => {
                    widened |= field.data_type() == &DataType::UInt16
                }
                LogicalPlan::Projection(_) => {
                    restored |= field.data_type() == &DataType::UInt8
                }
                _ => {}
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert!(widened && restored);
    let mut expected = (0..=8)
        .map(|n| {
            vec![
                ScalarValue::from(1_i64),
                ScalarValue::from((1_i32 << n) - 1),
                ScalarValue::from(1_i64),
            ]
        })
        .collect::<Vec<_>>();
    expected.push(vec![
        ScalarValue::from(2_i64),
        ScalarValue::from(255_i32),
        ScalarValue::from(0_i64),
    ]);
    assert_row_bag(dataframe_rows(query).await?, &expected);
    Ok(())
}

#[tokio::test]
async fn grouping_sets_restore_duplicate_ordinals() -> Result<()> {
    let ctx = aggregate_context().await?;
    let sql = "SELECT x.g FROM (VALUES (1), (2)) o(k) CROSS JOIN LATERAL (
        SELECT GROUPING(v) AS g FROM (VALUES (1, NULL::INT)) i(k, v) WHERE i.k = o.k
        GROUP BY GROUPING SETS ((v), (), (v), ())
    ) x";
    let (state, plan) = ctx.sql(sql).await?.into_parts();
    let analyzed =
        state
            .analyzer()
            .execute_and_check(plan, state.config_options(), |_, _| {})?;
    let mut owner = None;
    analyzed.apply(|plan| {
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan {
            owner = Some(cte.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let owner = owner.expect("the outer input is materialized");

    let id = Column::new_unqualified(Aggregate::INTERNAL_GROUPING_ID);
    let mut boundary = None;
    owner.continuation().apply(|plan| {
        if plan.schema().has_column(&id) && matches!(plan, LogicalPlan::Projection(_)) {
            let binding = plan
                .schema()
                .columns()
                .pop()
                .expect("last field is the binding");
            boundary = Some(
                LogicalPlanBuilder::from(plan.clone())
                    .project([Expr::Column(binding), Expr::Column(id.clone())])?
                    .build()?,
            );
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let boundary = boundary.expect("the projection restores the original ID");
    let query = owner
        .map_continuation(|_| Ok(Transformed::yes(boundary)))?
        .data;
    let rows = dataframe_rows(ctx.execute_logical_plan(query.into()).await?).await?;
    let expected = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 3)].map(|(key, id)| {
        vec![ScalarValue::from(key as i64), ScalarValue::from(id as u8)]
    });
    assert_row_bag(rows, &expected);
    Ok(())
}

#[tokio::test]
async fn lossy_cast_aggregate_matches_reference() -> Result<()> {
    let ctx = SessionContext::new();
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE days(d DATE) AS
         VALUES (DATE '2024-01-01'), (DATE '2024-01-01'), (DATE '2024-01-02'), (NULL)",
        "CREATE TABLE events(ts TIMESTAMP, v INT) AS
         VALUES (TIMESTAMP '2024-01-01 02:00:00', 3),
                (TIMESTAMP '2024-01-01 22:00:00', 7), (NULL, 9)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    let aggregate =
        "SELECT count(*) AS n, sum(v) AS total FROM events WHERE CAST(ts AS DATE) =";
    let reference = format!("{aggregate} $1");
    let sql = format!(
        "SELECT o.d, x.n, x.total FROM days o CROSS JOIN LATERAL ({aggregate} o.d) x"
    );
    let mut expected = Vec::new();
    for outer in query_rows(&ctx, "SELECT d FROM days", &[]).await? {
        for matched in query_rows(&ctx, &reference, &outer).await? {
            let mut row = outer.clone();
            row.extend(matched);
            expected.push(row);
        }
    }
    assert_row_bag(query_rows(&ctx, &sql, &[]).await?, &expected);
    Ok(())
}

#[derive(Debug, Default)]
struct NonemptyCount(i64);

impl Accumulator for NonemptyCount {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.0 += values[0].len() as i64;
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.0 += states[0]
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .sum::<i64>();
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::from(self.0)])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if self.0 == 0 {
            return exec_err!("nonempty_count received no rows");
        }
        Ok(ScalarValue::from(self.0))
    }

    fn size(&self) -> usize {
        size_of::<Self>()
    }
}

#[tokio::test]
async fn aggregate_never_evaluates_an_unused_empty_group() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.register_udaf(create_udaf(
        "nonempty_count",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::<NonemptyCount>::default())),
        Arc::new(vec![DataType::Int64]),
    ));
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE matched_keys AS SELECT value AS k FROM generate_series(1, 8)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    let reference = "SELECT nonempty_count(k) FROM matched_keys WHERE k = $1";
    let mut expected = Vec::new();
    for outer in query_rows(&ctx, "SELECT k FROM matched_keys", &[]).await? {
        let mut row = outer.clone();
        row.extend(query_rows(&ctx, reference, &outer).await?.remove(0));
        expected.push(row);
    }
    let sql = "SELECT o.k, x.n FROM matched_keys o CROSS JOIN LATERAL (
                   SELECT nonempty_count(i.k) AS n FROM matched_keys i WHERE i.k = o.k
               ) x";
    assert_row_bag(query_rows(&ctx, sql, &[]).await?, &expected);
    let missing = sql.replace("i.k = o.k", "i.k = o.k + 100");
    let error = query_rows(&ctx, &missing, &[]).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("nonempty_count received no rows"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn scalar_matches_per_binding_execution() -> Result<()> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE scalar_keys(k INT) AS VALUES (1), (1), (2), (3), (NULL)",
        "CREATE TABLE scalar_rows(k INT, v INT) AS VALUES (1, 7), (2, NULL), (NULL, 9)",
        "CREATE TABLE duplicate_nulls(k INT, v INT) AS VALUES (1, NULL), (1, NULL)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }

    for (value_expr, expected_type) in [
        ("i.v", DataType::Int32),
        (
            "make_array(i.v, i.v)",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, true))),
        ),
    ] {
        let inner = format!(
            "SELECT {value_expr} FROM scalar_rows i WHERE i.k IS NOT DISTINCT FROM $1"
        );
        let mut expected = Vec::new();
        for mut key in query_rows(&ctx, "SELECT k FROM scalar_keys", &[]).await? {
            let selected = query_rows(&ctx, &format!("SELECT ({inner})"), &key).await?;
            key.extend(selected.into_iter().flatten());
            expected.push(key);
        }
        let correlated = inner.replace("$1", "o.k");
        let query = ctx
            .sql(&format!(
                "SELECT o.k, ({correlated}) AS v FROM scalar_keys o"
            ))
            .await?;
        let field = query.schema().field(1);
        assert_eq!(field.data_type(), &expected_type);
        assert!(field.is_nullable());
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }

    let reference_error = query_rows(
        &ctx,
        "SELECT (SELECT i.v FROM duplicate_nulls i WHERE i.k = $1)",
        &[ScalarValue::from(1_i32)],
    )
    .await
    .unwrap_err();
    let experiment_error = query_rows(
        &ctx,
        "SELECT (SELECT i.v FROM duplicate_nulls i WHERE i.k = o.k) FROM scalar_keys o",
        &[],
    )
    .await
    .unwrap_err();
    assert_eq!(
        experiment_error.find_root().strip_backtrace(),
        reference_error.find_root().strip_backtrace()
    );
    assert!(matches!(
        experiment_error.find_root(),
        datafusion::common::DataFusionError::Execution(_)
    ));
    Ok(())
}

#[tokio::test]
async fn scalar_lossy_cast_matches_per_binding_execution() -> Result<()> {
    let ctx = SessionContext::new();
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE days(d DATE) AS
         VALUES (DATE '2024-01-01'), (DATE '2024-01-01'), (DATE '2024-01-02'), (NULL)",
        "CREATE TABLE events(ts TIMESTAMP) AS
         VALUES (TIMESTAMP '2024-01-01 02:00:00'), (TIMESTAMP '2024-01-01 22:00:00'), (NULL)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }

    for (having, nullable) in [("", false), (" HAVING count(*) > 0", true)] {
        let inner =
            format!("SELECT count(*) FROM events WHERE CAST(ts AS DATE) = $1{having}");
        let mut expected = Vec::new();
        for mut key in query_rows(&ctx, "SELECT d FROM days", &[]).await? {
            let selected = query_rows(&ctx, &format!("SELECT ({inner})"), &key).await?;
            key.extend(selected.into_iter().flatten());
            expected.push(key);
        }
        let correlated = inner.replace("$1", "o.d");
        let query = ctx
            .sql(&format!("SELECT o.d, ({correlated}) AS n FROM days o"))
            .await?;
        assert_eq!(query.schema().field(1).is_nullable(), nullable);
        let plan = query.clone().into_optimized_plan()?;
        assert!(
            !plan
                .display_indent()
                .to_string()
                .contains("__df_scalar_rows")
        );
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}

async fn ordered_context() -> Result<SessionContext> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE ordered_keys(k INT) AS VALUES (1), (1), (2), (3), (4), (NULL)",
        "CREATE TABLE ordered_rows(k INT, p INT, score INT, v INT) AS VALUES
            (1, NULL, 8, 10), (1, NULL, 8, 11), (1, NULL, NULL, 12), (1, 9, 8, 13),
            (2, NULL, 5, 20), (2, NULL, 2, 21), (3, NULL, 7, 30),
            (NULL, NULL, 6, 40), (NULL, NULL, 5, 41)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    Ok(ctx)
}

#[tokio::test]
async fn ordered_subqueries_match_per_binding_execution() -> Result<()> {
    let ctx = ordered_context().await?;
    for inner in [
        "SELECT i.v FROM ordered_rows i WHERE i.k IS NOT DISTINCT FROM $1
         ORDER BY i.score DESC NULLS FIRST, i.v DESC LIMIT 2 OFFSET 1",
        "SELECT sum(i.v) OVER (PARTITION BY i.p ORDER BY i.score ASC NULLS LAST
            RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS v
         FROM ordered_rows i WHERE i.k IS NOT DISTINCT FROM $1",
        "SELECT sum(i.v) OVER (PARTITION BY i.p ORDER BY i.score DESC NULLS FIRST
            GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW) AS v
         FROM ordered_rows i WHERE i.k IS NOT DISTINCT FROM $1",
        "SELECT sum(count(*)) OVER () AS v
         FROM ordered_rows i WHERE i.k IS NOT DISTINCT FROM $1",
    ] {
        let sql = format!(
            "SELECT o.k, x.v FROM ordered_keys o LEFT JOIN LATERAL ({}) x ON true",
            inner.replace("$1", "o.k")
        );
        let query = ctx.sql(&sql).await?;
        let schema = query.schema().clone();
        let optimized = query.clone().into_optimized_plan()?;
        assert!(optimized.schema().iter().eq(schema.iter()));
        optimized.apply_with_subqueries(|plan| {
            assert!(!matches!(plan, LogicalPlan::Subquery(_)));
            assert!(!plan.contains_outer_reference());
            Ok(TreeNodeRecursion::Continue)
        })?;

        let mut expected = Vec::new();
        for key in query_rows(&ctx, "SELECT k FROM ordered_keys", &[]).await? {
            let rows = query_rows(&ctx, inner, &key).await?;
            if rows.is_empty() {
                expected.push(vec![
                    key[0].clone(),
                    ScalarValue::try_from(schema.field(1).data_type())?,
                ]);
            } else {
                expected.extend(
                    rows.into_iter()
                        .map(|row| vec![key[0].clone(), row[0].clone()]),
                );
            }
        }
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn sort_fetch_uses_binding_partitions() -> Result<()> {
    let ctx = ordered_context().await?;
    let query = ctx
        .sql(
            "SELECT o.k, (SELECT i.v FROM ordered_rows i
                          WHERE i.k IS NOT DISTINCT FROM o.k ORDER BY i.v DESC LIMIT 1) AS v
             FROM ordered_keys o",
        )
        .await?;
    let input = query.clone().into_unoptimized_plan();
    let mut converted = false;
    let sort_fetch = input
        .transform_up_with_subqueries(|plan| {
            let LogicalPlan::Limit(limit) = &plan else {
                return Ok(Transformed::no(plan));
            };
            let LogicalPlan::Sort(sort) = limit.input.as_ref() else {
                return Ok(Transformed::no(plan));
            };
            converted = true;
            let mut sort = sort.clone();
            sort.fetch = Some(1);
            Ok(Transformed::yes(LogicalPlan::Sort(sort)))
        })?
        .data;
    assert!(converted);

    let sort_query = ctx.execute_logical_plan(sort_fetch).await?;
    let plan = sort_query.clone().into_optimized_plan()?;
    assert!(plan.schema().iter().eq(query.schema().iter()));
    assert!(
        plan.display_indent()
            .to_string()
            .contains("__df_binding_row_number() PARTITION BY [__df_exists_binding_"),
        "{plan:?}"
    );
    let physical = sort_query.clone().create_physical_plan().await?;
    let physical_text = displayable(physical.as_ref()).indent(false).to_string();
    assert!(
        physical_text.contains("BoundedWindowAggExec"),
        "{physical_text}"
    );
    assert!(
        physical_text.lines().any(|line| line.contains("SortExec:")
            && line.contains("__df_exists_binding_")
            && line.contains("v@")),
        "{physical_text}"
    );

    assert_row_bag(
        dataframe_rows(sort_query).await?,
        &dataframe_rows(query).await?,
    );
    Ok(())
}

#[tokio::test]
async fn set_operations_match_per_binding_bags() -> Result<()> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "CREATE TABLE set_keys(k INT) AS VALUES (1), (1), (2), (3), (NULL)",
        "CREATE TABLE set_left(k INT, v INT, p INT) AS VALUES
            (1, 7, 4), (1, 7, 4), (1, 7, 4), (1, 7, NULL),
            (1, NULL, 4), (1, NULL, 4),
            (2, 7, 4), (2, 7, 4), (2, NULL, 4), (NULL, 7, 4),
            (NULL, NULL, NULL), (NULL, NULL, NULL)",
        "CREATE TABLE set_right(k INT, w INT, q INT) AS VALUES
            (1, 7, 4), (1, NULL, 4), (1, 9, 5),
            (2, 8, 4), (2, NULL, 4), (2, NULL, 4), (NULL, 7, 4), (NULL, 7, 4),
            (NULL, NULL, NULL)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }

    assert!(
        ctx.state()
            .config_options()
            .optimizer
            .enable_top_down_decorrelation
    );
    let left = "SELECT l.v, l.p FROM set_left l WHERE l.k IS NOT DISTINCT FROM $1";
    let right = "SELECT r.w, r.q FROM set_right r WHERE r.k IS NOT DISTINCT FROM $1";
    for (operation, distinct_left) in [
        ("DISTINCT", true),
        ("UNION", false),
        ("UNION ALL", false),
        ("INTERSECT", false),
        ("EXCEPT", false),
        ("INTERSECT ALL", true),
        ("EXCEPT ALL", true),
        ("INTERSECT ALL", false),
        ("EXCEPT ALL", false),
    ] {
        let left = if distinct_left {
            left.replace("SELECT", "SELECT DISTINCT")
        } else {
            left.to_owned()
        };
        let inner = if operation == "DISTINCT" {
            left.clone()
        } else {
            format!("{left} {operation} {right}")
        };
        let sql = format!(
            "SELECT o.k, x.v, x.p FROM set_keys o CROSS JOIN LATERAL ({}) x",
            inner.replace("$1", "o.k")
        );
        let mut expected = Vec::new();
        for key in query_rows(&ctx, "SELECT k FROM set_keys", &[]).await? {
            let left_rows = query_rows(&ctx, &left, &key).await?;
            let mut right_rows = query_rows(&ctx, right, &key).await?;
            let mut rows = Vec::new();
            for row in left_rows {
                let matching = right_rows.iter().position(|right| *right == row);
                let keep = match operation {
                    "INTERSECT ALL" | "EXCEPT ALL" => {
                        if let Some(index) = matching {
                            right_rows.swap_remove(index);
                        }
                        matching.is_some() == (operation == "INTERSECT ALL")
                    }
                    "INTERSECT" => matching.is_some(),
                    "EXCEPT" => matching.is_none(),
                    _ => true,
                };
                if keep && (operation.ends_with(" ALL") || !rows.contains(&row)) {
                    rows.push(row);
                }
            }
            for row in right_rows {
                if operation == "UNION ALL"
                    || (operation == "UNION" && !rows.contains(&row))
                {
                    rows.push(row);
                }
            }
            expected.extend(rows.into_iter().map(|row| {
                let mut result = key.clone();
                result.extend(row);
                result
            }));
        }
        if !distinct_left && matches!(operation, "INTERSECT ALL" | "EXCEPT ALL") {
            let repeated_row = vec![1_i32.into(), 7_i32.into(), 4_i32.into()];
            let occurrences = expected.iter().filter(|row| **row == repeated_row).count();
            assert_eq!(
                occurrences,
                if operation == "INTERSECT ALL" { 2 } else { 4 }
            );
            let mut extra_duplicate = expected.clone();
            extra_duplicate.push(repeated_row);
            assert!(compare_row_bags(extra_duplicate, &expected).is_err());
        }
        let query = ctx.sql(&sql).await?;
        let schema = query.schema().clone();
        let optimized = query.clone().into_optimized_plan()?;
        assert!(optimized.schema().iter().eq(schema.iter()), "{operation}");
        optimized.apply_with_subqueries(|plan| {
            assert!(!plan.contains_outer_reference());
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn dataframe_set_operations_preserve_occurrences_after_coercion() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("SET datafusion.optimizer.enable_top_down_decorrelation = true")
        .await?
        .collect()
        .await?;
    assert!(
        ctx.state()
            .config_options()
            .optimizer
            .enable_top_down_decorrelation
    );
    let left = ctx
        .sql("SELECT CAST(v AS INT) AS v FROM (VALUES (7), (7), (7), (9), (NULL), (NULL)) t(v)")
        .await?;
    let right = ctx
        .sql("SELECT w FROM (VALUES (7), (8), (NULL)) t(w)")
        .await?;
    let schema = left.schema().clone();
    let except = left.clone().except(right.clone())?;
    let intersect = left.intersect(right)?;
    let null = ScalarValue::Int32(None);
    for (query, expected) in [
        (
            except,
            vec![7_i32.into(), 7_i32.into(), 9_i32.into(), null.clone()],
        ),
        (intersect, vec![7_i32.into(), null]),
    ] {
        let unoptimized = query.logical_plan().display_indent().to_string();
        assert!(unoptimized.starts_with("SetOperation: "), "{unoptimized}");
        let optimized = query.clone().into_optimized_plan()?;
        assert!(optimized.schema().iter().eq(schema.iter()));
        let explained = optimized.display_indent().to_string();
        assert!(!explained.contains("SetOperation:"), "{explained}");
        assert_eq!(explained.matches("row_number()").count(), 2, "{explained}");
        assert_row_bag(
            dataframe_rows(query).await?,
            &expected
                .into_iter()
                .map(|value| vec![value])
                .collect::<Vec<_>>(),
        );
    }
    Ok(())
}

#[tokio::test]
async fn independent_scalar_subquery_keeps_its_set_operations() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let sql = "SELECT l.k
               FROM (VALUES (2)) l(k) JOIN (VALUES (1)) r(v)
                 ON l.k = r.v + (SELECT count(*) FROM (
                     SELECT v FROM (VALUES (7), (7)) a(v) EXCEPT ALL SELECT 7
                 ) bag)";
    assert_row_bag(query_rows(&ctx, sql, &[]).await?, &[vec![2_i64.into()]]);
    Ok(())
}

#[tokio::test]
async fn set_operations_preserve_duplicate_output_from_grouping_sets() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let sql = "SELECT 7 AS v FROM (VALUES (1)) t(k)
               GROUP BY GROUPING SETS ((k), ()) EXCEPT ALL SELECT 7";
    assert_row_bag(query_rows(&ctx, sql, &[]).await?, &[vec![7_i64.into()]]);
    Ok(())
}

#[tokio::test]
async fn correlated_set_operations_reject_lossy_left_comparisons() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let query = ctx
        .sql(
            "SELECT bag.v FROM (VALUES (1), (2)) o(k) CROSS JOIN LATERAL (
                SELECT v FROM (VALUES ('7'), ('07')) l(v) WHERE o.k = 1
                EXCEPT ALL SELECT 7
            ) bag",
        )
        .await?;
    let error = query.into_optimized_plan().unwrap_err();
    follow_up::assert_unsupported(&error, "non-injective left comparison cast");
    Ok(())
}

#[tokio::test]
async fn correlated_raw_set_membership_requires_explicit_quantifier() -> Result<()> {
    let mut config = SessionConfig::new();
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    let outer = ctx.sql("SELECT k FROM (VALUES (7), (8)) o(k)").await?;
    let left = ctx.sql("SELECT v FROM (VALUES (7), (7), (8)) l(v)").await?;
    let right = ctx.sql("SELECT w FROM (VALUES (7)) r(w)").await?;
    let left = left.into_unoptimized_plan();
    let right = right.into_unoptimized_plan();
    let predicate = Expr::Column(Column::new_unqualified("v")).eq(out_ref_col(
        DataType::Int64,
        Column::from_qualified_name("o.k"),
    ));
    let dependent_left = LogicalPlanBuilder::from(left.clone())
        .filter(predicate.clone())?
        .build()?;
    let dependent_set = LogicalPlanBuilder::except(dependent_left, right.clone(), true)?;
    let independent_set = LogicalPlanBuilder::except(left, right, true)?;
    let dependent_filter = LogicalPlanBuilder::from(independent_set)
        .filter(predicate)?
        .build()?;
    for membership in [dependent_set, dependent_filter] {
        let query = outer.clone().filter(exists(Arc::new(membership)))?;
        let error = query.into_optimized_plan().unwrap_err();
        follow_up::assert_unsupported(&error, "unannotated full-row membership join");
    }
    Ok(())
}

#[tokio::test]
async fn cte_rows_match_per_binding() -> Result<()> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "SET datafusion.sql_parser.dialect = 'PostgreSQL'",
        "CREATE TABLE cte_keys(k INT, tag INT) AS VALUES (1, 1), (1, 2), (2, 1), (NULL, 3)",
        "CREATE TABLE cte_data(k INT, n INT) AS VALUES (1, 5), (1, 5), (2, 5), (NULL, 6)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }
    let inner = "WITH c AS MATERIALIZED (
                     SELECT d.n FROM cte_data d WHERE d.k IS NOT DISTINCT FROM o.k
                 )
                 SELECT l.n AS x, r.n AS y FROM c l CROSS JOIN (
                     WITH c AS MATERIALIZED (SELECT n + 10 AS n FROM c)
                     SELECT n FROM c
                 ) r";
    let query = ctx
        .sql(&format!(
            "SELECT o.k, o.tag, a.x, a.y FROM cte_keys o CROSS JOIN LATERAL ({inner}) a"
        ))
        .await?;
    let explained = query
        .clone()
        .into_optimized_plan()?
        .display_indent()
        .to_string();
    assert_eq!(
        explained.matches("MaterializedCte: name=c\n").count(),
        2,
        "{explained}"
    );
    assert!(
        explained.matches("MaterializedCteScan: name=c").count() >= 3,
        "{explained}"
    );
    let mut expected = Vec::new();
    for binding in query_rows(&ctx, "SELECT k, tag FROM cte_keys", &[]).await? {
        let matches = query_rows(
            &ctx,
            "SELECT n FROM cte_data WHERE k IS NOT DISTINCT FROM $1",
            &binding[..1],
        )
        .await?;
        for left in &matches {
            for right in &matches {
                let ScalarValue::Int32(Some(right)) = right[0] else {
                    unreachable!()
                };
                let mut row = binding.clone();
                row.extend([
                    left[0].clone(),
                    ScalarValue::Int64(Some(i64::from(right) + 10)),
                ]);
                expected.push(row);
            }
        }
    }
    assert_row_bag(dataframe_rows(query).await?, &expected);
    Ok(())
}

#[tokio::test]
async fn recursion_rows_match_per_binding() -> Result<()> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    let bindings = [
        (Some(1), Some(3)),
        (Some(1), Some(3)),
        (Some(2), Some(5)),
        (None, Some(5)),
        (Some(1), None),
    ];
    let edges = [(1, 3), (1, 3), (2, 3), (3, 4), (4, 5), (5, 3)];
    for sql in [
        "SET datafusion.optimizer.enable_top_down_decorrelation = true",
        "SET datafusion.sql_parser.dialect = 'PostgreSQL'",
        "CREATE TABLE cte_seeds(seed INT, cap INT) AS VALUES (1, 3), (1, 3), (2, 5), (NULL, 5), (1, NULL)",
        "CREATE TABLE cte_edges(src INT, dst INT) AS VALUES (1, 3), (1, 3), (2, 3), (3, 4), (4, 5), (5, 3)",
    ] {
        query_rows(&ctx, sql, &[]).await?;
    }

    for (dependent_seed, dependent_term, distinct) in [
        (true, false, true),
        (false, true, true),
        (true, true, true),
        (true, true, false),
    ] {
        let seed_term = if dependent_seed {
            "o.seed"
        } else {
            "CAST(3 AS INT)"
        };
        let union = if distinct { "UNION" } else { "UNION ALL" };
        let edge_filter = match (dependent_term, distinct) {
            (true, true) => "WHERE e.dst <= o.cap",
            (true, false) => "WHERE e.dst <= o.cap AND e.dst > e.src",
            (false, _) => "",
        };
        let query = ctx.sql(&format!(
            "SELECT o.seed, o.cap, a.n FROM cte_seeds o CROSS JOIN LATERAL (
                WITH RECURSIVE reach(n) AS (
                    SELECT {seed_term}
                    {union}
                    SELECT e.dst FROM reach r JOIN cte_edges e ON r.n = e.src {edge_filter}
                )
                SELECT n FROM reach
            ) a"
        )).await?;
        let schema = query.schema().clone();
        let plan = query.clone().into_optimized_plan()?;
        assert!(plan.schema().iter().eq(schema.iter()));
        plan.apply_with_subqueries(|plan| {
            assert!(!plan.contains_outer_reference());
            if let LogicalPlan::RecursiveQuery(recursion) = plan {
                assert!(recursion.schema.fields().len() > 1);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let physical = query.clone().create_physical_plan().await?;
        let explained = displayable(physical.as_ref()).indent(false).to_string();
        assert!(explained.contains("RecursiveQueryExec:"), "{explained}");
        assert!(explained.contains("WorkTableExec:"), "{explained}");

        let mut expected = Vec::new();
        for (seed, cap) in bindings {
            let mut frontier = vec![if dependent_seed { seed } else { Some(3) }];
            let mut visited = Vec::new();
            while !frontier.is_empty() {
                assert!(visited.len() < 12, "expected a finite recursive reference");
                visited.extend_from_slice(&frontier);
                let mut next = Vec::new();
                for source in frontier {
                    for (from, to) in edges {
                        if source == Some(from)
                            && (!dependent_term || cap.is_some_and(|cap| to <= cap))
                            && (distinct || from < to)
                            && (!distinct
                                || (!visited.contains(&Some(to))
                                    && !next.contains(&Some(to))))
                        {
                            next.push(Some(to));
                        }
                    }
                }
                frontier = next;
            }
            expected.extend(visited.into_iter().map(|n| {
                vec![
                    ScalarValue::Int32(seed),
                    ScalarValue::Int32(cap),
                    ScalarValue::Int32(n),
                ]
            }));
        }
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    Ok(())
}
