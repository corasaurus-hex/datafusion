// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::{Float64Array, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::error::ArrowError;
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
use datafusion::optimizer::replace_distinct_aggregate::ReplaceDistinctWithAggregate;
use datafusion::prelude::{SessionConfig, SessionContext};

use super::{Row, assert_row_bag, compare_row_bags, dataframe_rows, query_rows};

#[derive(Debug, PartialEq, Eq)]
enum FailureKind {
    Unsupported,
    Cardinality,
    Cast,
}

fn failure_kind(error: &DataFusionError) -> Option<FailureKind> {
    match error.find_root() {
        DataFusionError::NotImplemented(message)
            if message.starts_with("top-down decorrelation ") =>
        {
            Some(FailureKind::Unsupported)
        }
        DataFusionError::Execution(message)
            if message.contains("Scalar subquery returned more than one row") =>
        {
            Some(FailureKind::Cardinality)
        }
        DataFusionError::ArrowError(error, _)
            if matches!(**error, ArrowError::CastError(_)) =>
        {
            Some(FailureKind::Cast)
        }
        _ => None,
    }
}

pub(super) fn assert_unsupported(error: &DataFusionError, reason: &str) {
    assert_eq!(
        failure_kind(error),
        Some(FailureKind::Unsupported),
        "{error}"
    );
    assert!(error.to_string().contains(reason), "{error}");
}

async fn context(statements: &[&str]) -> Result<SessionContext> {
    let mut config = SessionConfig::new().with_target_partitions(2);
    config.options_mut().optimizer.enable_top_down_decorrelation = true;
    let ctx = SessionContext::new_with_config(config);
    assert!(
        ctx.state()
            .config_options()
            .optimizer
            .enable_top_down_decorrelation
    );
    for sql in statements {
        query_rows(&ctx, sql, &[]).await?;
    }
    Ok(ctx)
}

#[tokio::test]
async fn float_equality_and_having_have_independent_oracles() -> Result<()> {
    let ctx = context(&[
        "CREATE TABLE probes(id INT, k INT, f DOUBLE) AS
         VALUES (1, 1, 1.25), (2, 2, 2.5), (3, 3, 3.75)",
        "CREATE TABLE float_keys(f DOUBLE) AS VALUES (1.25), (3.75)",
        "CREATE TABLE hits(k INT) AS VALUES (2), (2)",
    ])
    .await?;
    let mut expected = Vec::new();
    for probe in query_rows(&ctx, "SELECT id, k, f FROM probes", &[]).await? {
        let direct =
            query_rows(&ctx, "SELECT 1 FROM float_keys WHERE f = $1", &probe[2..])
                .await?;
        let having = query_rows(
            &ctx,
            "SELECT count(*) FROM hits WHERE k = $1 HAVING count(*) + $1 > 1",
            &probe[1..2],
        )
        .await?;
        expected.push(vec![
            probe[0].clone(),
            (!direct.is_empty()).into(),
            (!having.is_empty()).into(),
        ]);
    }
    assert_row_bag(
        expected.clone(),
        &[(1_i32, true, false), (2, false, true), (3, true, true)]
            .map(|(id, direct, having)| vec![id.into(), direct.into(), having.into()]),
    );

    let having = "SELECT o.id FROM probes o WHERE EXISTS (
        SELECT count(*) FROM hits i WHERE i.k = o.k HAVING count(*) + o.k > 1)";
    assert_row_bag(
        query_rows(&ctx, having, &[]).await?,
        &[vec![2_i32.into()], vec![3_i32.into()]],
    );
    let plan = query_rows(&ctx, &format!("EXPLAIN VERBOSE {having}"), &[]).await?;
    assert!(
        plan.iter().any(|row| {
            row[0] == ScalarValue::from("logical_plan after decorrelate_subqueries")
                && row[1].to_string().contains("Join")
        }),
        "{plan:?}"
    );

    let direct = "EXISTS (SELECT 1 FROM float_keys i WHERE i.f = o.f)";
    let mixed = format!(
        "SELECT o.id, {direct} AS float_match, EXISTS (
        SELECT count(*) FROM hits i WHERE i.k = o.k HAVING count(*) + o.k > 1
    ) AS having_match FROM probes o"
    );
    let float_only = format!("SELECT o.id FROM probes o WHERE {direct}");
    assert_row_bag(
        query_rows(&ctx, &float_only, &[]).await?,
        &[vec![1_i32.into()], vec![3_i32.into()]],
    );
    assert_row_bag(query_rows(&ctx, &mixed, &[]).await?, &expected);

    query_rows(
        &ctx,
        "SET datafusion.optimizer.enable_top_down_decorrelation = false",
        &[],
    )
    .await?;
    assert_row_bag(
        query_rows(&ctx, &float_only, &[]).await?,
        &[vec![1_i32.into()], vec![3_i32.into()]],
    );
    assert_row_bag(query_rows(&ctx, having, &[]).await?, &[vec![2_i32.into()]]);
    Ok(())
}

#[tokio::test]
async fn direct_float_equality_matches_parameterized_predicate() -> Result<()> {
    let ctx = context(&[]).await?;
    let matching_nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let distinct_nan = f64::from_bits(0x7ff8_0000_0000_0002);
    ctx.register_batch(
        "float_probes",
        RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![1, 1, 2, 3, 4, 5, 6])) as _,
            ),
            (
                "f",
                Arc::new(Float64Array::from(vec![
                    Some(1.25),
                    Some(1.25),
                    Some(-0.0),
                    Some(0.0),
                    Some(matching_nan),
                    Some(distinct_nan),
                    None,
                ])) as _,
            ),
        ])?,
    )?;
    ctx.register_batch(
        "float_keys",
        RecordBatch::try_from_iter([(
            "f",
            Arc::new(Float64Array::from(vec![
                Some(1.25),
                Some(1.25),
                Some(-0.0),
                Some(matching_nan),
                None,
            ])) as _,
        )])?,
    )?;

    let mut expected = Vec::new();
    for row in query_rows(&ctx, "SELECT id, f FROM float_probes", &[]).await? {
        let matches =
            query_rows(&ctx, "SELECT 1 FROM float_keys WHERE f = $1", &row[1..]).await?;
        expected.push(vec![row[0].clone(), (!matches.is_empty()).into()]);
    }
    assert_row_bag(
        expected.clone(),
        &[
            (1_i32, true),
            (1, true),
            (2, true),
            (3, true),
            (4, true),
            (5, false),
            (6, false),
        ]
        .map(|(id, matched)| vec![id.into(), matched.into()]),
    );

    let sql =
        "SELECT o.id, EXISTS (SELECT 1 FROM float_keys i WHERE i.f = o.f) AS matched
               FROM float_probes o";
    let query = ctx.sql(sql).await?;
    let plan = query.clone().into_optimized_plan()?;
    let fields = plan.schema().fields();
    assert_eq!(
        fields
            .iter()
            .map(|field| (
                field.name().as_str(),
                field.data_type(),
                field.is_nullable()
            ))
            .collect::<Vec<_>>(),
        [
            ("id", &DataType::Int32, false),
            ("matched", &DataType::Boolean, false)
        ]
    );
    assert_row_bag(dataframe_rows(query).await?, &expected);
    let plan = query_rows(&ctx, &format!("EXPLAIN VERBOSE {sql}"), &[]).await?;
    let analyzed = plan
        .iter()
        .find(|row| {
            row[0] == ScalarValue::from("logical_plan after decorrelate_subqueries")
        })
        .expect("the analyzer decorrelates float equality")[1]
        .to_string();
    assert!(
        analyzed.contains("LeftMark Join:") && !analyzed.contains("MaterializedCte"),
        "{analyzed}"
    );
    assert!(
        plan.iter()
            .any(|row| row[0] == ScalarValue::from("physical_plan")
                && row[1].to_string().contains("HashJoinExec")),
        "{plan:?}"
    );
    Ok(())
}

async fn demand_context() -> Result<SessionContext> {
    context(&[
        "CREATE TABLE demands(id INT, k INT, needed BOOLEAN) AS VALUES
         (1, 10, true), (2, 99, false), (3, 42, true), (4, 99, NULL), (5, 10, false), (6, 10, true)",
        "CREATE TABLE scalar_rows(k INT, v INT) AS VALUES (10, 7), (99, 8), (99, 9)",
        "CREATE TABLE text_rows(k INT, v VARCHAR) AS VALUES (10, '7'), (99, 'bad')",
    ]).await
}

async fn demanded_scalar(ctx: &SessionContext, inner: &str) -> Result<Vec<Row>> {
    let mut expected = Vec::new();
    for row in query_rows(ctx, "SELECT id, k, needed FROM demands", &[]).await? {
        let value = if row[2] == ScalarValue::Boolean(Some(true)) {
            query_rows(ctx, inner, &row[1..2])
                .await?
                .remove(0)
                .remove(0)
        } else {
            99_i32.into()
        };
        expected.push(vec![row[0].clone(), value]);
    }
    Ok(expected)
}

#[tokio::test]
async fn guarded_scalar_demand_preserves_results_and_runtime_errors() -> Result<()> {
    let ctx = demand_context().await?;
    query_rows(
        &ctx,
        "INSERT INTO demands VALUES (6, 10, true), (7, 10, NULL)",
        &[],
    )
    .await?;
    let expected = [
        Some(7),
        Some(99),
        None,
        Some(99),
        Some(99),
        Some(7),
        Some(7),
        Some(99),
    ]
    .into_iter()
    .zip([1_i32, 2, 3, 4, 5, 6, 6, 7])
    .map(|(value, id)| vec![id.into(), ScalarValue::Int32(value)])
    .collect::<Vec<_>>();
    let scalar = "SELECT (SELECT i.v FROM scalar_rows i WHERE i.k = $1)";
    assert_row_bag(demanded_scalar(&ctx, scalar).await?, &expected);
    let error = query_rows(&ctx, scalar, &[99_i32.into()])
        .await
        .unwrap_err();
    assert_eq!(
        failure_kind(&error),
        Some(FailureKind::Cardinality),
        "{error}"
    );

    let guarded = "SELECT o.id, CASE WHEN o.needed THEN (
        SELECT i.v FROM scalar_rows i WHERE i.k = o.k
    ) ELSE 99::INT END AS v FROM demands o";
    for partitions in [2, 1] {
        query_rows(
            &ctx,
            &format!("SET datafusion.execution.target_partitions = {partitions}"),
            &[],
        )
        .await?;
        let query = ctx.sql(guarded).await?;
        let (_, field) = query.schema().qualified_field(1);
        assert_eq!(
            (
                field.name().as_str(),
                field.data_type(),
                field.is_nullable()
            ),
            ("v", &DataType::Int32, true)
        );
        assert_row_bag(dataframe_rows(query).await?, &expected);
    }
    let demanded = guarded.replace("WHEN o.needed", "WHEN o.needed OR o.k = 99");
    let error = query_rows(&ctx, &demanded, &[]).await.unwrap_err();
    assert_eq!(
        failure_kind(&error),
        Some(FailureKind::Cardinality),
        "{error}"
    );

    for condition in ["false", "false AND o.needed"] {
        let skipped = guarded.replace("WHEN o.needed", &format!("WHEN {condition}"));
        let query = ctx.sql(&skipped).await?;
        assert!(!query.schema().field(1).is_nullable());
        assert_row_bag(
            dataframe_rows(query).await?,
            &[1_i32, 2, 3, 4, 5, 6, 6, 7].map(|id| vec![id.into(), 99_i32.into()]),
        );
    }

    let cast = "SELECT (SELECT CAST(i.v AS INT) FROM text_rows i WHERE i.k = $1)";
    assert_row_bag(demanded_scalar(&ctx, cast).await?, &expected);
    let error = query_rows(&ctx, cast, &[99_i32.into()]).await.unwrap_err();
    assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");
    let guarded_cast =
        guarded.replace("i.v FROM scalar_rows", "CAST(i.v AS INT) FROM text_rows");
    assert_row_bag(query_rows(&ctx, &guarded_cast, &[]).await?, &expected);
    let demanded_cast = guarded_cast.replace("WHEN o.needed", "WHEN o.k = 99");
    let error = query_rows(&ctx, &demanded_cast, &[]).await.unwrap_err();
    assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");
    let unused = format!("SELECT id FROM ({demanded_cast}) q");
    assert_row_bag(
        query_rows(&ctx, &unused, &[]).await?,
        &query_rows(&ctx, "SELECT id FROM demands", &[]).await?,
    );
    let constant_error = "SELECT CASE WHEN o.needed THEN (
        SELECT 1::INT / 0::INT FROM text_rows i WHERE i.k = o.k
    ) ELSE 99::INT END FROM demands o";
    let skipped =
        constant_error.replace("FROM demands o", "FROM demands o WHERE o.id = 2");
    assert_row_bag(
        query_rows(&ctx, &skipped, &[]).await?,
        &[vec![99_i32.into()]],
    );
    let demanded =
        constant_error.replace("FROM demands o", "FROM demands o WHERE o.id = 1");
    let error = query_rows(&ctx, &demanded, &[]).await.unwrap_err();
    assert!(
        error
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero"),
        "{error}"
    );
    let wrong_kind =
        DataFusionError::Plan("Scalar subquery returned more than one row".into());
    assert_eq!(failure_kind(&wrong_kind), None);
    Ok(())
}

#[tokio::test]
async fn guarded_scalar_builds_its_domain_from_selected_rows() -> Result<()> {
    let ctx = demand_context().await?;
    let query = "EXPLAIN VERBOSE SELECT CASE WHEN o.needed THEN
        (SELECT i.v FROM scalar_rows i WHERE i.k = o.k) END FROM demands o";
    let plans = query_rows(&ctx, query, &[]).await?;
    let analyzed = plans
        .iter()
        .find(|row| {
            row[0] == ScalarValue::from("logical_plan after decorrelate_subqueries")
        })
        .expect("the analyzer decorrelates the CASE")[1]
        .to_string();
    assert_eq!(
        analyzed.matches("o.needed AS __df_guard").count(),
        1,
        "{analyzed}"
    );
    assert!(
        analyzed
            .split_once("Distinct:")
            .is_some_and(|(_, domain)| domain.contains("IS TRUE"))
            && analyzed
                .lines()
                .any(|line| { line.contains("Left Join:") && line.contains("IS TRUE") })
            && analyzed.contains("__df_check_scalar_rows"),
        "{analyzed}"
    );
    let physical = plans
        .iter()
        .find(|row| row[0] == ScalarValue::from("physical_plan"))
        .expect("the guarded CASE has a physical plan")[1]
        .to_string();
    assert!(
        physical.lines().any(|line| {
            line.contains("HashJoinExec")
                && line.contains("filter=")
                && line.contains("__df_guard")
        }),
        "{physical}"
    );
    Ok(())
}

#[tokio::test]
async fn guarded_exists_only_evaluates_the_bound_cast() -> Result<()> {
    let ctx = demand_context().await?;
    let inner = "SELECT 1 FROM text_rows i WHERE i.k = $1 AND CAST(i.v AS INT) > 0";
    let mut expected = Vec::new();
    for row in query_rows(&ctx, "SELECT id, k, needed FROM demands", &[]).await? {
        if row[2] == ScalarValue::Boolean(Some(true))
            && !query_rows(&ctx, inner, &row[1..2]).await?.is_empty()
        {
            expected.push(vec![row[0].clone()]);
        }
    }
    assert_row_bag(expected.clone(), &[vec![1_i32.into()], vec![6_i32.into()]]);
    let error = query_rows(&ctx, inner, &[99_i32.into()]).await.unwrap_err();
    assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");

    let query = format!(
        "SELECT o.id FROM demands o WHERE CASE WHEN o.needed THEN EXISTS ({}) ELSE false END",
        inner.replace("$1", "o.k")
    );
    let split = format!(
        "SELECT o.id FROM (SELECT * FROM demands WHERE needed IS TRUE) o WHERE EXISTS ({})",
        inner.replace("$1", "o.k")
    );
    let split_control = split.replace(
        "i.k = o.k AND CAST(i.v AS INT) > 0",
        "CASE WHEN i.k = o.k THEN CAST(i.v AS INT) > 0 ELSE false END",
    );
    assert_row_bag(query_rows(&ctx, &split_control, &[]).await?, &expected);
    let plans = query_rows(&ctx, &format!("EXPLAIN VERBOSE {query}"), &[]).await?;
    let optimized = plans
        .iter()
        .find_map(|row| {
            let plan = row[1].to_string();
            (row[0] == ScalarValue::from("logical_plan after push_down_filter")
                && plan.contains("MaterializedCte:"))
            .then_some(plan)
        })
        .expect("the push-down phase includes the protected subquery");
    let (_, matched) = optimized
        .split_once("MaterializedCte: name=__df_exists_matched")
        .expect("the binding join has a materialized result");
    let (producer, residual) = matched
        .split_once("Filter: CAST(i.v AS Int32)")
        .expect("the cast is in the residual filter");
    assert!(
        producer.contains("Inner Join: i.k")
            && !producer.contains("CAST(i.v")
            && residual.contains("MaterializedCteScan: name=__df_exists_matched"),
        "{optimized}"
    );
    let physical = plans
        .iter()
        .find(|row| row[0] == ScalarValue::from("physical_plan"))
        .expect("the protected subquery has a physical plan")[1]
        .to_string();
    assert!(
        physical.lines().collect::<Vec<_>>().windows(2).any(|pair| {
            pair[0].contains("FilterExec: CAST(")
                && pair[1].contains("MaterializedCteScanExec: name=__df_exists_matched")
        }),
        "{physical}"
    );
    let reduced = SessionContext::new_with_state(
        SessionStateBuilder::new_from_existing(ctx.state())
            .with_optimizer_rules(vec![Arc::new(ReplaceDistinctWithAggregate::new())])
            .build(),
    );
    for ctx in [&ctx, &reduced] {
        assert!(
            ctx.state()
                .config_options()
                .optimizer
                .enable_top_down_decorrelation
        );
        assert_row_bag(query_rows(ctx, &query, &[]).await?, &expected);
        let demanded = query.replace("WHEN o.needed", "WHEN o.k = 99");
        let error = query_rows(ctx, &demanded, &[]).await.unwrap_err();
        assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn signed_zero_remains_visible_to_a_parameterized_consumer() -> Result<()> {
    let ctx = context(&["CREATE TABLE zero_keys(id INT, f DOUBLE) AS VALUES
         (1, CAST('-0.0' AS DOUBLE)), (2, CAST('0.0' AS DOUBLE))"])
    .await?;
    let inner = "SELECT min(CASE WHEN CAST(1 AS DOUBLE) / $1 > 0 THEN i.x ELSE -i.x END)
                 FROM (VALUES (1), (2)) i(x)";
    let mut expected = Vec::new();
    for row in query_rows(&ctx, "SELECT id, f FROM zero_keys", &[]).await? {
        let inner = format!("SELECT ({inner})");
        let value = query_rows(&ctx, &inner, &row[1..])
            .await?
            .remove(0)
            .remove(0);
        expected.push(vec![row[0].clone(), value]);
    }
    let by_sign = [
        vec![1_i32.into(), (-2_i64).into()],
        vec![2_i32.into(), 1_i64.into()],
    ];
    assert_row_bag(expected, &by_sign);
    let swapped = [
        vec![1_i32.into(), 1_i64.into()],
        vec![2_i32.into(), (-2_i64).into()],
    ];
    assert!(compare_row_bags(swapped.to_vec(), &by_sign).is_err());

    let query = format!(
        "SELECT o.id, ({}) FROM zero_keys o",
        inner.replace("$1", "o.f")
    );
    assert_unsupported(&query_rows(&ctx, &query, &[]).await.unwrap_err(), "Float64");
    Ok(())
}

#[tokio::test]
async fn volatile_consumer_counts_each_demanded_occurrence() -> Result<()> {
    let ctx = demand_context().await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let function_calls = Arc::clone(&calls);
    ctx.register_udf(create_udf(
        "count_evaluation",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = match &args[0] {
                ColumnarValue::Scalar(_) => 1,
                ColumnarValue::Array(array) => array.len(),
            };
            function_calls.fetch_add(rows, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    let inner = "SELECT count_evaluation(i.v) FROM scalar_rows i WHERE i.k = $1";
    demanded_scalar(&ctx, &format!("SELECT ({inner})")).await?;
    assert_eq!(calls.swap(0, Ordering::Relaxed), 2);

    let query = format!(
        "SELECT o.id, ({}) FROM demands o WHERE o.k = 10",
        inner.replace("$1", "o.k")
    );
    assert_unsupported(
        &query_rows(&ctx, &query, &[]).await.unwrap_err(),
        "volatile scalar",
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    Ok(())
}
