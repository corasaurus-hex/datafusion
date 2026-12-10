// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::catalog::{
    MemTable, TableFunctionArgs, TableFunctionImpl, TableProvider,
};
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::displayable;

use super::{DECORRELATION_OPTION, DFResult, SessionConfig, SessionContext};

fn enabled() -> DFResult<SessionContext> {
    let mut config = SessionConfig::new()
        .with_batch_size(2)
        .with_target_partitions(1);
    config.options_mut().set(DECORRELATION_OPTION, "true")?;
    Ok(SessionContext::new_with_config(config))
}

#[tokio::test]
async fn integer_series_per_row() -> DFResult<()> {
    let ctx = enabled()?;
    let frame = ctx
        .sql(
            "SELECT o.id, g.value, g.ordinal
        FROM (VALUES (1, 0, 6, 3), (2, 6, 0, -3), (3, 1, 0, 1), (4, NULL, 5, 1))
          o(id, start_value, stop_value, delta)
        LEFT JOIN LATERAL generate_series(o.start_value, o.stop_value, o.delta)
          WITH ORDINALITY g(value, ordinal) ON TRUE
        ORDER BY o.id, g.ordinal",
        )
        .await?;
    let batches = frame.collect().await?;
    datafusion::assert_batches_eq!(
        [
            "+----+-------+---------+",
            "| id | value | ordinal |",
            "+----+-------+---------+",
            "| 1  | 0     | 1       |",
            "| 1  | 3     | 2       |",
            "| 1  | 6     | 3       |",
            "| 2  | 6     | 1       |",
            "| 2  | 3     | 2       |",
            "| 2  | 0     | 3       |",
            "| 3  |       |         |",
            "| 4  |       |         |",
            "+----+-------+---------+",
        ],
        &batches
    );
    Ok(())
}

#[tokio::test]
async fn unnest_per_row() -> DFResult<()> {
    let ctx = enabled()?;
    let batches = ctx.sql("SELECT o.id, u.value, u.ordinal
        FROM (VALUES (1, ARRAY[5, NULL, 5]), (2, ARRAY[]::INTEGER[]), (3, NULL::INTEGER[]))
          o(id, elements)
        LEFT JOIN LATERAL unnest(o.elements) WITH ORDINALITY u(value, ordinal) ON TRUE
        ORDER BY o.id, u.ordinal").await?.collect().await?;
    datafusion::assert_batches_eq!(
        [
            "+----+-------+---------+",
            "| id | value | ordinal |",
            "+----+-------+---------+",
            "| 1  | 5     | 1       |",
            "| 1  |       | 2       |",
            "| 1  | 5     | 3       |",
            "| 2  |       |         |",
            "| 3  |       |         |",
            "+----+-------+---------+",
        ],
        &batches
    );
    Ok(())
}

#[tokio::test]
async fn skipped_series_instance() -> DFResult<()> {
    let ctx = enabled()?;
    let batches = ctx
        .sql(
            "SELECT o.id, CASE WHEN o.requested THEN (
            SELECT count(*) FROM generate_series(0, o.stop, o.stride)
        ) END AS n
        FROM (VALUES (1, true, 2, 1), (2, false, 2, 0), (3, true, 2, -1))
          o(id, requested, stop, stride) ORDER BY o.id",
        )
        .await?
        .collect()
        .await?;
    datafusion::assert_batches_eq!(
        [
            "+----+---+",
            "| id | n |",
            "+----+---+",
            "| 1  | 3 |",
            "| 2  |   |",
            "| 3  | 0 |",
            "+----+---+",
        ],
        &batches
    );
    Ok(())
}

#[tokio::test]
async fn enormous_series_only_opens_demanded_instances() -> DFResult<()> {
    let ctx = enabled()?;
    let frame = ctx.sql("SELECT g.v
        FROM (VALUES (9223372036854775807::BIGINT, 1::BIGINT), (8, 0)) o(stop_value, stride)
        CROSS JOIN LATERAL generate_series(1::BIGINT, stop_value, stride) g(v)
        LIMIT 2").await?;
    let plan = frame.clone().create_physical_plan().await?;
    assert!(
        displayable(plan.as_ref())
            .indent(false)
            .to_string()
            .contains("TableFunctionExpansionExec: GenerateSeries")
    );
    let batches = tokio::time::timeout(Duration::from_secs(5), frame.collect())
        .await
        .expect("the caller only requests a prefix")?;
    assert_eq!(first_column(&batches)?, [1, 2]);
    Ok(())
}

#[tokio::test]
async fn left_expansion_filters_before_padding_and_after_ordinality() -> DFResult<()> {
    let ctx = enabled()?;
    let batches = ctx
        .sql(
            "SELECT o.id, u.v, u.n
        FROM (VALUES (1, ARRAY[5, 7]), (2, ARRAY[4, 8])) o(id, items)
        LEFT JOIN UNNEST(items) WITH ORDINALITY u(v, n) ON u.v = 7
        ORDER BY o.id",
        )
        .await?
        .collect()
        .await?;
    datafusion::assert_batches_eq!(
        [
            "+----+---+---+",
            "| id | v | n |",
            "+----+---+---+",
            "| 1  | 7 | 2 |",
            "| 2  |   |   |",
            "+----+---+---+",
        ],
        &batches
    );
    Ok(())
}

#[tokio::test]
async fn filtered_limit_does_not_evaluate_past_the_match() -> DFResult<()> {
    let ctx = enabled()?;
    let batches = ctx
        .sql(
            "SELECT g.v
        FROM (VALUES (8)) o(stop_value)
        JOIN LATERAL generate_series(0, o.stop_value) g(v)
          ON CASE WHEN g.v = 0 THEN FALSE WHEN g.v = 1 THEN TRUE
                  ELSE CAST(concat('skip ', g.v) AS BIGINT) = 0 END
        LIMIT 1",
        )
        .await?
        .collect()
        .await?;
    assert_eq!(first_column(&batches)?, [1]);
    Ok(())
}

#[tokio::test]
async fn native_series_types_and_bounds() -> DFResult<()> {
    let ctx = enabled()?;
    let batches = ctx
        .sql(
            "SELECT g.v
        FROM (VALUES (9223372036854775805::BIGINT, 9223372036854775807::BIGINT, 2),
                     ('-9223372036854775806'::BIGINT, '-9223372036854775808'::BIGINT, -2))
          o(start_value, stop_value, stride)
        CROSS JOIN LATERAL generate_series(o.start_value, o.stop_value, o.stride) g(v)
        ORDER BY g.v",
        )
        .await?
        .collect()
        .await?;
    assert_eq!(
        first_column(&batches)?,
        [i64::MIN, i64::MIN + 2, i64::MAX - 2, i64::MAX]
    );

    let batches = ctx.sql("SELECT CAST(g.ts AS DATE) AS day, g.n
        FROM (VALUES (DATE '2026-01-03', DATE '2026-01-01', INTERVAL '-1 day')) o(start_day, stop_day, stride)
        CROSS JOIN LATERAL generate_series(o.start_day, o.stop_day, o.stride) WITH ORDINALITY g(ts, n)
        ORDER BY g.n").await?.collect().await?;
    datafusion::assert_batches_eq!(
        [
            "+------------+---+",
            "| day        | n |",
            "+------------+---+",
            "| 2026-01-03 | 1 |",
            "| 2026-01-02 | 2 |",
            "| 2026-01-01 | 3 |",
            "+------------+---+",
        ],
        &batches
    );
    Ok(())
}

fn first_column(batches: &[RecordBatch]) -> DFResult<Vec<i64>> {
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(|i| {
                match ScalarValue::try_from_array(batch.column(0), i)? {
                    ScalarValue::Int64(Some(value)) => Ok(value),
                    value => datafusion::common::internal_err!(
                        "expected an integer, got {value}"
                    ),
                }
            })
        })
        .collect()
}

#[derive(Debug)]
struct CustomSeries {
    calls: Arc<Mutex<Vec<Vec<Expr>>>>,
    provider: Arc<MemTable>,
}

impl TableFunctionImpl for CustomSeries {
    fn call_with_args(
        &self,
        args: TableFunctionArgs<'_, '_>,
    ) -> DFResult<Arc<dyn TableProvider>> {
        self.calls.lock().unwrap().push(args.exprs().to_vec());
        Ok(Arc::clone(&self.provider) as Arc<dyn TableProvider>)
    }
}

#[tokio::test]
async fn overridden_native_name_retains_provider_and_dml_contracts() -> DFResult<()> {
    for enabled_flag in ["false", "true"] {
        let mut config = SessionConfig::new().with_target_partitions(1);
        config
            .options_mut()
            .set(DECORRELATION_OPTION, enabled_flag)?;
        let ctx = SessionContext::new_with_config(config);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![9]))],
        )?;
        let provider = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);
        ctx.register_table("owned", Arc::clone(&provider) as Arc<dyn TableProvider>)?;
        ctx.register_udtf(
            "generate_series",
            Arc::new(CustomSeries {
                calls: Arc::clone(&calls),
                provider,
            }),
        );

        let batches = ctx
            .sql("SELECT * FROM generate_series(3)")
            .await?
            .collect()
            .await?;
        assert_eq!(first_column(&batches)?, [9]);
        ctx.sql("INSERT INTO owned VALUES (10)")
            .await?
            .collect()
            .await?;
        let batches = ctx
            .sql(
                "SELECT g.value FROM (VALUES (2)) o(stop_value)
             CROSS JOIN LATERAL generate_series(o.stop_value) g ORDER BY g.value",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(first_column(&batches)?, [9, 10]);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(matches!(
            &calls[0][..],
            [Expr::Literal(ScalarValue::Int64(Some(3)), _)]
        ));
        assert!(
            matches!(&calls[1][..], [Expr::Column(column)] if column.name == "stop_value")
        );
    }
    Ok(())
}

#[tokio::test]
async fn list_expansion_omits_unused_outer_list() -> DFResult<()> {
    let ctx = enabled()?;
    let frame = ctx
        .sql(
            "SELECT u.value FROM (VALUES (ARRAY[4, 6, 8])) o(items)
        CROSS JOIN UNNEST(o.items) u(value)",
        )
        .await?;
    let plan = frame.clone().create_physical_plan().await?;
    let mut width = None;
    plan.apply(|node| {
        if node.name() == "TableFunctionExpansionExec" {
            width = Some(node.schema().fields().len());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert_eq!(width, Some(1));
    assert_eq!(first_column(&frame.collect().await?)?, [4, 6, 8]);
    Ok(())
}

#[tokio::test]
async fn guarded_snapshot_checks_cardinality_at_the_probe() -> DFResult<()> {
    let ctx = enabled()?;
    ctx.sql("CREATE TABLE snapshot AS VALUES (1, 11), (2, 21), (2, 22)")
        .await?
        .collect()
        .await?;
    let sql = |demand_duplicate| {
        format!(
        "SELECT CASE WHEN o.requested THEN (SELECT column2 FROM snapshot WHERE column1 = o.k)
        ELSE -1 END AS v FROM (VALUES (1, 1, true), (2, 1, true), (3, 2, {demand_duplicate}))
        o(id, k, requested) ORDER BY o.id")
    };
    let skipped = ctx.sql(&sql(false)).await?.collect().await?;
    assert_eq!(first_column(&skipped)?, [11, 11, -1]);
    let error = ctx.sql(&sql(true)).await?.collect().await.unwrap_err();
    datafusion::common::assert_contains!(
        error.to_string(),
        "Scalar subquery returned more than one row"
    );
    Ok(())
}
