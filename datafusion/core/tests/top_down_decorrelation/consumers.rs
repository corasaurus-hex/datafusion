// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;
use datafusion::arrow::array::RecordBatch;

fn enabled() -> DFResult<SessionContext> {
    let mut config = SessionConfig::new()
        .with_batch_size(2)
        .with_target_partitions(4);
    config.options_mut().set(DECORRELATION_OPTION, "true")?;
    Ok(SessionContext::new_with_config(config))
}

async fn run(ctx: &SessionContext, sql: &str) -> DFResult<Vec<RecordBatch>> {
    ctx.sql(sql).await?.collect().await
}

#[tokio::test]
async fn exists_requests_rows_and_set_comparison_requests_values() -> DFResult<()> {
    let ctx = enabled()?;
    let scalar = "(SELECT v FROM (VALUES (1), (2)) AS s(v))";
    let plain = format!("SELECT EXISTS (SELECT {scalar}) AS has_row");
    let rows = run(&ctx, &plain).await?;
    datafusion::assert_batches_eq!(
        [
            "+---------+",
            "| has_row |",
            "+---------+",
            "| true    |",
            "+---------+"
        ],
        &rows
    );

    for rhs in [
        format!("SELECT {scalar} INTERSECT SELECT 1"),
        format!("SELECT 1 FROM (SELECT {scalar} AS v) s WHERE s.v = 1"),
        format!("SELECT DISTINCT {scalar} FROM (VALUES (1), (2)) v(k) OFFSET 1"),
    ] {
        let sql = format!("SELECT EXISTS ({rhs}) AS matched");
        let error = run(&ctx, &sql).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Scalar subquery returned more than one row"),
            "{sql}: {error}"
        );
    }
    Ok(())
}

async fn analyzed(ctx: &SessionContext, sql: &str) -> DFResult<LogicalPlan> {
    let state = ctx.state();
    let plan = state.create_logical_plan(sql).await?;
    state
        .analyzer()
        .execute_and_check(plan, state.config_options(), |_, _| {})
}

#[tokio::test]
async fn bounded_marks_keep_unknown_and_empty_bindings() -> DFResult<()> {
    let ctx = enabled()?;
    let sql = "SELECT o.k, o.a,
        (o.a, CAST(NULL AS BIGINT)) IN (SELECT i.a, i.b
          FROM (VALUES (1, 1, 5), (2, 7, 5), (4, 4, NULL)) i(k,a,b) WHERE i.k = o.k) AS m,
        o.a = ANY (SELECT i.b FROM (VALUES (1, NULL), (1, 1), (2, NULL), (4, 4), (NULL, NULL)) i(k,b)
          WHERE i.k IS NOT DISTINCT FROM o.k) AS any_match,
        o.a <> ALL (SELECT i.b FROM (VALUES (1, NULL), (1, 1), (2, NULL), (4, 4), (NULL, NULL)) i(k,b)
          WHERE i.k IS NOT DISTINCT FROM o.k) AS all_differ
        FROM (VALUES (1, 1), (1, 1), (2, 2), (3, 3), (NULL, 3), (4, 4)) o(k,a)";
    let plan = analyzed(&ctx, sql).await?;
    assert!(
        plan.exists(|node| Ok(matches!(
            node,
            LogicalPlan::Join(join) if join.join_type == JoinType::LeftMark
        )))?,
        "{}",
        plan.display_indent()
    );
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+---+-------+-----------+------------+",
            "| k | a | m     | any_match | all_differ |",
            "+---+---+-------+-----------+------------+",
            "|   | 3 | false |           |            |",
            "| 1 | 1 |       | true      | false      |",
            "| 1 | 1 |       | true      | false      |",
            "| 2 | 2 | false |           |            |",
            "| 3 | 3 | false | false     | true       |",
            "| 4 | 4 |       | true      | false      |",
            "+---+---+-------+-----------+------------+",
        ],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn bounded_lateral_values_keep_constructor_and_outer_multiplicity() -> DFResult<()>
{
    let ctx = enabled()?;
    let sql = "SELECT o.k, r.v
        FROM (VALUES (1), (1), (2), (NULL)) o(k)
        CROSS JOIN LATERAL (VALUES (o.k), (o.k + 1)) r(v)";
    let plan = analyzed(&ctx, sql).await?;
    assert!(
        plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?,
        "{}",
        plan.display_indent()
    );
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+---+",
            "| k | v |",
            "+---+---+",
            "|   |   |",
            "|   |   |",
            "| 1 | 1 |",
            "| 1 | 1 |",
            "| 1 | 2 |",
            "| 1 | 2 |",
            "| 2 | 2 |",
            "| 2 | 3 |",
            "+---+---+",
        ],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn bounded_single_preserves_missing_and_null_payloads() -> DFResult<()> {
    let ctx = enabled()?;
    let sql = "SELECT o.k, (SELECT o.v WHERE o.k IS NOT NULL) AS single_value
        FROM (VALUES (1, CAST(NULL AS BIGINT)), (1, NULL), (2, 7), (NULL, 9)) o(k,v)";
    let plan = analyzed(&ctx, sql).await?;
    assert!(
        plan.exists(|node| Ok(matches!(
            node, LogicalPlan::Join(join) if join.join_type == JoinType::Left
        )))?,
        "{}",
        plan.display_indent()
    );
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+--------------+",
            "| k | single_value |",
            "+---+--------------+",
            "|   |              |",
            "| 1 |              |",
            "| 1 |              |",
            "| 2 | 7            |",
            "+---+--------------+",
        ],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn guarded_scalar_stays_in_its_expression() -> DFResult<()> {
    let ctx = enabled()?;
    let sql = "SELECT CASE
        WHEN o.k = 1 THEN 42
        ELSE CASE WHEN o.k = 2 THEN (SELECT o.k) ELSE 0 END
        END AS v FROM (VALUES (1), (1), (2), (NULL)) o(k)";
    let plan = analyzed(&ctx, sql).await?;
    assert!(!plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?);
    assert!(
        plan.expressions()
            .iter()
            .any(LogicalExpr::contains_scalar_subquery)
    );
    let independent = sql.replace("(SELECT o.k)", "(SELECT 2)");
    let rows = run(&ctx, &independent).await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+----+", "| v  |", "+----+", "| 0  |", "| 2  |", "| 42 |", "| 42 |",
            "+----+"
        ],
        &rows
    );

    let sql = "SELECT COALESCE(42, (SELECT v FROM (VALUES (1), (2)) s(v))) AS v";
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_eq!(
        ["+----+", "| v  |", "+----+", "| 42 |", "+----+"],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn unused_exists_payload_keeps_surviving_lexical_captures() -> DFResult<()> {
    let ctx = enabled()?;
    let sql = "SELECT o.k FROM (VALUES (1), (1), (2), (NULL)) o(k)
        WHERE EXISTS (
            SELECT (SELECT v FROM (VALUES (1), (2)) s(v))
            FROM (VALUES (1), (2)) p(k)
            WHERE p.k = o.k AND EXISTS (
                SELECT 1 FROM (VALUES (1), (NULL)) q(k)
                WHERE q.k = p.k AND q.k = o.k
            )
        )";
    let plan = analyzed(&ctx, sql).await?;
    assert!(
        plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?,
        "{}",
        plan.display_indent()
    );
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_sorted_eq!(
        ["+---+", "| k |", "+---+", "| 1 |", "| 1 |", "+---+"],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn left_lateral_pads_each_unmatched_outer_occurrence() -> DFResult<()> {
    let ctx = enabled()?;
    let sql = "SELECT o.k, r.v FROM (VALUES (1), (1), (2), (NULL)) o(k)
        LEFT JOIN LATERAL (
            SELECT i.v FROM (VALUES (1, 10), (1, 20)) i(k,v)
            WHERE i.k = o.k
        ) r ON TRUE";
    let plan = analyzed(&ctx, sql).await?;
    assert!(
        plan.exists(|node| Ok(matches!(node, LogicalPlan::MaterializedCte(_))))?,
        "{}",
        plan.display_indent()
    );
    let rows = run(&ctx, sql).await?;
    datafusion::assert_batches_sorted_eq!(
        [
            "+---+----+",
            "| k | v  |",
            "+---+----+",
            "|   |    |",
            "| 1 | 10 |",
            "| 1 | 10 |",
            "| 1 | 20 |",
            "| 1 | 20 |",
            "| 2 |    |",
            "+---+----+"
        ],
        &rows
    );
    Ok(())
}

#[tokio::test]
async fn volatile_case_base_and_coalesce_prefix_remain_single_evaluations() -> DFResult<()>
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    let ctx = enabled()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let udf_calls = Arc::clone(&calls);
    ctx.register_udf(create_udf(
        "ticket",
        vec![],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |_| {
            let ticket = udf_calls.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(
                ticket as i64,
            ))))
        }),
    ));
    for (index, expr) in [
        "CASE ticket() WHEN 0 THEN 0 WHEN 1 THEN 42 ELSE (SELECT 99) END",
        "COALESCE(ticket() + 40, (SELECT 99))",
    ]
    .into_iter()
    .enumerate()
    {
        let sql = format!("SELECT {expr} AS v");
        let plan = analyzed(&ctx, &sql).await?;
        assert!(
            plan.expressions()
                .iter()
                .any(LogicalExpr::contains_scalar_subquery)
        );
        let rows = run(&ctx, &sql).await?;
        datafusion::assert_batches_eq!(
            ["+----+", "| v  |", "+----+", "| 42 |", "+----+"],
            &rows
        );
        assert_eq!(calls.load(Ordering::Relaxed), index + 1, "{expr}");
    }
    Ok(())
}
