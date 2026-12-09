// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::{
    ArrayRef, DictionaryArray, Float64Array, Int32Array, RecordBatch, RunArray,
    StringArray, UInt64Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Schema};
use datafusion::arrow::error::ArrowError;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::datasource::MemTable;
use datafusion::execution::SessionStateBuilder;
use datafusion::functions_aggregate::expr_fn::min;
use datafusion::logical_expr::{
    ColumnarValue, Volatility, col, create_udf, out_ref_col, scalar_subquery,
};
use datafusion::optimizer::replace_distinct_aggregate::ReplaceDistinctWithAggregate;
use datafusion::physical_plan::ExecutionPlanProperties;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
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

async fn set_layout(
    ctx: &SessionContext,
    partitions: usize,
    batch_size: usize,
) -> Result<()> {
    for statement in [
        format!("SET datafusion.execution.target_partitions = {partitions}"),
        format!("SET datafusion.execution.batch_size = {batch_size}"),
    ] {
        query_rows(ctx, &statement, &[]).await?;
    }
    Ok(())
}

#[tokio::test]
async fn correlated_tuple_membership_matches_truth_table() -> Result<()> {
    let ctx = context(&[
        "CREATE TABLE probes(id INT, k INT, g INT, a INT, b INT) AS VALUES
         (1, 1, 1, 1, 2), (1, 1, 1, 1, 2), (2, 1, 1, NULL, 3),
         (3, 1, 1, NULL, 2), (4, 1, 1, 9, NULL), (5, NULL, 1, 1, 2),
         (6, 2, 1, NULL, NULL), (7, 1, 2, 1, 2)",
        "CREATE TABLE items(k INT, g INT, x INT, y INT) AS VALUES
         (1, 1, 1, 2), (1, 1, NULL, 2), (2, 2, 9, NULL),
         (NULL, 1, NULL, NULL)",
    ])
    .await?;
    let probes = query_rows(&ctx, "SELECT * FROM probes", &[]).await?;
    let items = query_rows(&ctx, "SELECT * FROM items", &[]).await?;
    let sql_eq = |left: &ScalarValue, right: &ScalarValue| {
        (!left.is_null() && !right.is_null()).then(|| left == right)
    };
    for (correlation, fallback) in [
        ("i.k = o.k AND i.g = o.g", false),
        ("i.k >= o.k AND i.g = o.g", true),
    ] {
        let mut expected = Vec::new();
        let mut absent = Vec::new();
        for probe in &probes {
            let mut matched = Some(false);
            for item in &items {
                let k_matches = if fallback {
                    !probe[1].is_null() && !item[0].is_null() && item[0] >= probe[1]
                } else {
                    sql_eq(&item[0], &probe[1]) == Some(true)
                };
                if !k_matches || sql_eq(&item[1], &probe[2]) != Some(true) {
                    continue;
                }
                match (sql_eq(&probe[3], &item[2]), sql_eq(&probe[4], &item[3])) {
                    (Some(true), Some(true)) => {
                        matched = Some(true);
                        break;
                    }
                    (Some(false), _) | (_, Some(false)) => {}
                    _ => matched = None,
                }
            }
            let not_in = matched.map(|value| !value);
            expected.push(vec![
                probe[0].clone(),
                ScalarValue::Boolean(matched),
                ScalarValue::Boolean(not_in),
            ]);
            if not_in == Some(true) {
                absent.push(vec![probe[0].clone()]);
            }
        }
        let rhs = format!("(SELECT x, y FROM items i WHERE {correlation})");
        let projection =
            format!("SELECT id, (a, b) IN {rhs}, (a, b) NOT IN {rhs} FROM probes o");
        assert_row_bag(query_rows(&ctx, &projection, &[]).await?, &expected);
        let filter = format!("SELECT id FROM probes o WHERE (a, b) NOT IN {rhs}");
        assert_row_bag(query_rows(&ctx, &filter, &[]).await?, &absent);
    }
    Ok(())
}

#[tokio::test]
async fn encoded_probe_preserves_nulls_in_nonnullable_fields() -> Result<()> {
    let ctx = context(&[]).await?;
    for (name, keys, values) in [
        ("probes", vec![1, 2, 3], vec![None, None, Some(7)]),
        ("items", vec![1, 3], vec![Some(7), None]),
    ] {
        let ends = Int32Array::from_iter_values(1..=keys.len() as i32);
        let values = Int32Array::from(values);
        let encoded = RunArray::<Int32Type>::try_new(&ends, &values)?;
        let batch = RecordBatch::try_from_iter([
            ("k", Arc::new(Int32Array::from(keys)) as ArrayRef),
            ("a", Arc::new(encoded) as ArrayRef),
        ])?;
        assert!(!batch.schema().field(1).is_nullable());
        ctx.register_batch(name, batch)?;
    }
    assert_row_bag(
        query_rows(
            &ctx,
            "SELECT o.k FROM probes o WHERE o.a NOT IN
             (SELECT i.a FROM items i WHERE i.k = o.k)",
            &[],
        )
        .await?,
        &[vec![2_i32.into()]],
    );
    Ok(())
}

#[tokio::test]
async fn dictionary_bindings_compare_values_and_preserve_logical_nulls() -> Result<()> {
    let ctx = context(&[]).await?;
    for (name, ids, keys, values) in [
        (
            "probes",
            vec![1, 2, 2, 3],
            vec![0, 1, 1, 2],
            vec![None, Some("beta"), Some("alpha")],
        ),
        (
            "items",
            vec![1, 2, 3],
            vec![0, 1, 2],
            vec![Some("zulu"), Some("beta"), None],
        ),
    ] {
        let values = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(keys),
            Arc::new(StringArray::from(values)),
        )?;
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from(ids)) as ArrayRef),
            ("v", Arc::new(values) as ArrayRef),
        ])?;
        assert!(!batch.schema().field(1).is_nullable());
        ctx.register_batch(name, batch)?;
    }

    let sql = "SELECT o.id, EXISTS (SELECT 1 FROM items i WHERE o.v = i.v) AS equal,
                      EXISTS (SELECT 1 FROM items i WHERE o.v < i.v) AS less,
                      (SELECT max(i.id + CASE WHEN o.v IS NULL THEN 10 ELSE 0 END)
                       FROM items i)
               FROM probes o";
    assert_row_bag(
        query_rows(&ctx, sql, &[]).await?,
        &[
            (1_i32, false, false, 13_i64),
            (2, true, true, 3),
            (2, true, true, 3),
            (3, false, true, 3),
        ]
        .map(|(id, equal, less, max)| {
            vec![id.into(), equal.into(), less.into(), max.into()]
        }),
    );
    let plans = query_rows(&ctx, &format!("EXPLAIN VERBOSE {sql}"), &[]).await?;
    let analyzed = plans
        .iter()
        .find(|row| {
            row[0] == ScalarValue::from("logical_plan after decorrelate_subqueries")
        })
        .expect("the experimental analyzer must produce a plan")[1]
        .to_string();
    assert_eq!(analyzed.matches("LeftMark Join").count(), 2, "{analyzed}");
    assert_eq!(analyzed.matches("WindowAggr").count(), 1, "{analyzed}");
    Ok(())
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
    let guarded_having = format!(
        "SELECT o.id, CASE WHEN {direct} THEN EXISTS (
            SELECT count(*) FROM hits i WHERE i.k = o.k HAVING count(*) + o.k > 1
         ) END FROM probes o"
    );
    for (partitions, batch_size) in [(1, 64), (4, 1)] {
        set_layout(&ctx, partitions, batch_size).await?;
        assert_row_bag(
            query_rows(&ctx, &guarded_having, &[]).await?,
            &[
                vec![1_i32.into(), false.into()],
                vec![2_i32.into(), ScalarValue::Boolean(None)],
                vec![3_i32.into(), true.into()],
            ],
        );
    }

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
async fn guarded_case_routes_later_and_nested_arms() -> Result<()> {
    let ctx = demand_context().await?;
    let query = "SELECT o.id, CASE
        WHEN o.needed THEN (SELECT i.v FROM scalar_rows i WHERE i.k = o.k)
        WHEN o.k = 99 THEN 99::INT
        ELSE CASE WHEN o.k = 10 THEN
            (SELECT CAST(i.v AS INT) FROM text_rows i WHERE i.k = o.k)
        END
    END FROM demands o";
    assert_row_bag(
        query_rows(&ctx, query, &[]).await?,
        &[
            (1_i32, Some(7)),
            (2, Some(99)),
            (3, None),
            (4, Some(99)),
            (5, Some(7)),
            (6, Some(7)),
        ]
        .map(|(id, value)| vec![id.into(), ScalarValue::Int32(value)]),
    );
    let bypass_later_duplicate = "SELECT CASE
        WHEN o.k = 99 THEN (SELECT o.id)
        WHEN o.needed THEN (SELECT i.v FROM scalar_rows i WHERE i.k = o.k)
        ELSE (SELECT i.v FROM scalar_rows i WHERE i.k = o.k)
    END FROM demands o";
    assert_row_bag(
        query_rows(&ctx, bypass_later_duplicate, &[]).await?,
        &[Some(7), Some(2), None, Some(4), Some(7), Some(7)]
            .map(|value| vec![ScalarValue::Int32(value)]),
    );
    Ok(())
}

#[tokio::test]
async fn guarded_aggregate_can_fail_only_for_a_demanded_key() -> Result<()> {
    let ctx = demand_context().await?;
    let input = "SELECT o.id, CASE WHEN o.id = 1 THEN (
        SELECT 100::INT / CAST(count(*) AS INT)
        FROM scalar_rows i, (VALUES (10), (20)) p(bound)
        WHERE i.k = o.k AND p.bound BETWEEN 10 AND 10 + 1
    ) ELSE 99::INT END FROM demands o";
    assert_row_bag(
        query_rows(&ctx, input, &[]).await?,
        &(1_i32..=6)
            .map(|id| vec![id.into(), (if id == 1 { 100_i32 } else { 99 }).into()])
            .collect::<Vec<_>>(),
    );
    let demanded_empty = input.replace("WHEN o.id = 1", "WHEN o.id = 3");
    let error = query_rows(&ctx, &demanded_empty, &[]).await.unwrap_err();
    assert!(
        error
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn guarded_simple_case_evaluates_the_base_once() -> Result<()> {
    let ctx = demand_context().await?;
    let rows = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&rows);
    ctx.register_udf(create_udf(
        "counted_base",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Volatile,
        Arc::new(move |args: &[ColumnarValue]| {
            let count = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            counted.fetch_add(count, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    let sql = "SELECT o.id, CASE counted_base(CASE WHEN o.id = 3 THEN NULL ELSE o.k END)
        WHEN 99 THEN (SELECT o.id)
        WHEN NULL::INT THEN (SELECT i.v FROM scalar_rows i WHERE i.k = 99 AND o.k = 42)
        WHEN CAST(CASE WHEN o.id = 3 THEN 'bad' ELSE '10' END AS INT)
          THEN (SELECT i.v FROM scalar_rows i WHERE i.k = o.k)
        ELSE (SELECT o.k)
    END AS v FROM demands o";
    assert_row_bag(
        query_rows(&ctx, sql, &[]).await?,
        &[(1_i32, 7_i32), (2, 2), (3, 42), (4, 4), (5, 7), (6, 7)]
            .map(|(id, value)| vec![id.into(), value.into()]),
    );
    assert_eq!(rows.swap(0, Ordering::Relaxed), 6);
    assert_row_bag(
        query_rows(&ctx, &format!("SELECT id FROM ({sql}) q"), &[]).await?,
        &(1_i32..=6).map(|id| vec![id.into()]).collect::<Vec<_>>(),
    );
    assert_eq!(rows.load(Ordering::Relaxed), 0);
    Ok(())
}

#[tokio::test]
async fn guarded_boolean_preserves_unknown_and_cast_demand() -> Result<()> {
    let ctx = demand_context().await?;
    let rhs = "EXISTS (
        SELECT 1 FROM text_rows i WHERE i.k = o.k AND CAST(i.v AS INT) > 0
    )";
    let sql = format!(
        "SELECT o.id, o.needed AND {rhs}, NOT o.needed OR {rhs}
         FROM demands o WHERE o.id <> 4"
    );
    assert_row_bag(
        query_rows(&ctx, &sql, &[]).await?,
        &[
            (1_i32, true, true),
            (2, false, true),
            (3, false, false),
            (5, false, true),
            (6, true, true),
        ]
        .map(|(id, a, b)| vec![id.into(), a.into(), b.into()]),
    );
    for query in [
        format!("SELECT o.needed AND {rhs} FROM demands o WHERE o.id = 4"),
        format!("SELECT NOT o.needed OR {rhs} FROM demands o WHERE o.id = 4"),
    ] {
        let error = query_rows(&ctx, &query, &[]).await.unwrap_err();
        assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");
    }
    let sql = format!(
        "SELECT lhs AND {rhs}, lhs OR {rhs}
         FROM demands o CROSS JOIN (VALUES (CAST(NULL AS BOOLEAN))) a(lhs)
         WHERE id IN (1, 3)"
    );
    assert_row_bag(
        query_rows(&ctx, &sql, &[]).await?,
        &[
            vec![ScalarValue::Boolean(None), true.into()],
            vec![false.into(), ScalarValue::Boolean(None)],
        ],
    );
    Ok(())
}

#[tokio::test]
async fn guarded_quantified_probe_can_fail_only_when_demanded() -> Result<()> {
    let ctx = context(&[
        "CREATE TABLE probes(id INT, k INT, needed BOOLEAN, v VARCHAR) AS VALUES
         (1, 1, true, '7'), (2, 2, false, 'bad'), (3, 3, true, '7'),
         (4, 4, true, '7'), (5, 2, NULL, 'bad')",
        "CREATE TABLE rhs(k INT, v INT) AS VALUES (1, 7), (2, 7), (3, NULL)",
    ])
    .await?;
    let mut expected = Vec::new();
    for row in query_rows(&ctx, "SELECT id, k, needed, v FROM probes", &[]).await? {
        let mut output = vec![row[0].clone()];
        if row[2] == ScalarValue::Boolean(Some(true)) {
            output.extend(
                query_rows(
                    &ctx,
                    "SELECT
                        CAST($1 AS INT) IN (SELECT v FROM rhs WHERE k = $2),
                        CAST($1 AS INT) NOT IN (SELECT v FROM rhs WHERE k = $2),
                        CAST($1 AS INT) = ANY (SELECT v FROM rhs WHERE k = $2),
                        CAST($1 AS INT) >= ALL (SELECT v FROM rhs WHERE k = $2)",
                    &[row[3].clone(), row[1].clone()],
                )
                .await?
                .remove(0),
            );
        } else {
            output.extend((0..4).map(|_| ScalarValue::Boolean(None)));
        }
        expected.push(output);
    }
    let sql = "SELECT id,
        CASE WHEN needed THEN CAST(o.v AS INT) IN (SELECT i.v FROM rhs i WHERE i.k = o.k) END,
        CASE WHEN needed THEN CAST(o.v AS INT) NOT IN (SELECT i.v FROM rhs i WHERE i.k = o.k) END,
        CASE WHEN needed THEN CAST(o.v AS INT) = ANY (SELECT i.v FROM rhs i WHERE i.k = o.k) END,
        CASE WHEN needed THEN CAST(o.v AS INT) >= ALL (SELECT i.v FROM rhs i WHERE i.k = o.k) END
        FROM probes o";
    assert_row_bag(query_rows(&ctx, sql, &[]).await?, &expected);
    let demanded = sql.replace("WHEN needed", "WHEN id = 2");
    let error = query_rows(&ctx, &demanded, &[]).await.unwrap_err();
    assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");
    assert_row_bag(
        query_rows(&ctx, &format!("SELECT id FROM ({demanded}) q"), &[]).await?,
        &(1_i32..=5).map(|id| vec![id.into()]).collect::<Vec<_>>(),
    );
    Ok(())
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
async fn set_bags_and_windows_are_local_to_the_selected_binding() -> Result<()> {
    let ctx = context(&[
        "CREATE TABLE probes(id INT, k INT, needed BOOLEAN) AS
         VALUES (1, 10, true), (1, 10, true), (2, 20, false),
                (3, 30, true), (4, 40, NULL), (5, 50, true)",
        "CREATE TABLE set_left(k INT, v INT) AS VALUES
         (10, 9), (10, 7), (10, 7), (10, NULL), (20, 2), (20, 1),
         (50, 6), (50, 4), (50, 4), (50, NULL), (50, NULL)",
        "CREATE TABLE set_right(k INT, v BIGINT) AS VALUES
         (10, 7), (10, NULL), (10, NULL), (50, 4), (50, 4), (50, NULL)",
        "CREATE TABLE hazardous(k INT, v VARCHAR) AS VALUES (20, 'bad'), (40, 'bad')",
    ])
    .await?;
    let window = "SELECT o.id, (
        SELECT w.v FROM (
            SELECT v, row_number() OVER (ORDER BY v DESC NULLS LAST) AS rn
            FROM set_left i WHERE i.k = o.k AND o.needed
        ) w WHERE w.rn = 2
    ) FROM probes o";
    let mut expected_window = Vec::new();
    for probe in query_rows(&ctx, "SELECT id, k, needed FROM probes", &[]).await? {
        let value = if probe[2] == true.into() {
            let values = query_rows(
                &ctx,
                "SELECT v FROM set_left WHERE k = $1 ORDER BY v DESC NULLS LAST",
                &probe[1..2],
            )
            .await?;
            values
                .get(1)
                .map_or(ScalarValue::Int32(None), |row| row[0].clone())
        } else {
            ScalarValue::Int32(None)
        };
        expected_window.push(vec![probe[0].clone(), value]);
    }

    for (partitions, batch_size) in [(1, 64), (2, 2), (4, 1)] {
        set_layout(&ctx, partitions, batch_size).await?;
        assert_row_bag(query_rows(&ctx, window, &[]).await?, &expected_window);
        for op in ["EXCEPT ALL", "INTERSECT ALL"] {
            let query = format!(
                "SELECT o.id, CASE WHEN o.id IN (1, 3) AND o.needed THEN (
                    SELECT l.v FROM set_left l WHERE l.k = o.k AND l.v IS NOT NULL AND l.v <> 9
                    {op}
                    SELECT r.v FROM set_right r WHERE r.k = o.k AND r.v IS NOT NULL
                ) WHEN o.id = 0 THEN (
                    SELECT CAST(h.v AS BIGINT) FROM hazardous h WHERE h.k = o.k
                ) ELSE -1 END FROM probes o"
            );
            assert_row_bag(
                query_rows(&ctx, &query, &[]).await?,
                &[
                    (1_i32, Some(7_i64)),
                    (1, Some(7)),
                    (2, Some(-1)),
                    (3, None),
                    (4, Some(-1)),
                    (5, Some(-1)),
                ]
                .map(|(id, value)| vec![id.into(), ScalarValue::Int64(value)]),
            );
            let demanded = query.replace("WHEN o.id = 0", "WHEN o.id = 2");
            let error = query_rows(&ctx, &demanded, &[]).await.unwrap_err();
            assert_eq!(failure_kind(&error), Some(FailureKind::Cast), "{error}");

            let count = format!(
                "SELECT o.id, (SELECT count(*) FROM (
                    SELECT l.v FROM set_left l WHERE l.k = o.k
                    {op}
                    SELECT r.v FROM set_right r WHERE r.k = o.k
                ) s) FROM probes o"
            );
            let (one, two, five) = if op == "EXCEPT ALL" {
                (2_i64, 2, 2)
            } else {
                (2, 0, 3)
            };
            assert_row_bag(
                query_rows(&ctx, &count, &[]).await?,
                &[(1_i32, one), (1, one), (2, two), (3, 0), (4, 0), (5, five)]
                    .map(|(id, value)| vec![id.into(), value.into()]),
            );
            let invalid_scalar = if op == "EXCEPT ALL" {
                query.replace("o.id IN (1, 3) AND o.needed", "o.id = 2")
            } else {
                query.replace("o.id IN (1, 3) AND o.needed", "o.id = 5")
            };
            let error = query_rows(&ctx, &invalid_scalar, &[]).await.unwrap_err();
            assert_eq!(
                failure_kind(&error),
                Some(FailureKind::Cardinality),
                "{error}"
            );
        }
    }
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
    let unused = format!(
        "SELECT id FROM (SELECT o.id,
            CASE WHEN o.k = 99 THEN EXISTS ({}) ELSE false END
            FROM demands o) q",
        inner.replace("$1", "o.k"),
    );
    assert_row_bag(
        query_rows(&ctx, &unused, &[]).await?,
        &(1_i32..=6).map(|id| vec![id.into()]).collect::<Vec<_>>(),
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
    assert_row_bag(query_rows(&ctx, &query, &[]).await?, &by_sign);
    Ok(())
}

#[tokio::test]
async fn programmatic_aggregate_remains_at_its_plan_level() -> Result<()> {
    let ctx = context(&[
        "CREATE TABLE outer_keys(k INT) AS VALUES (1), (2), (2), (NULL)",
        "CREATE TABLE inner_keys(k INT) AS VALUES (2), (3)",
    ])
    .await?;
    let binding = out_ref_col(DataType::Int32, "outer_keys.k");
    let aggregate = ctx
        .table("inner_keys")
        .await?
        .filter(col("inner_keys.k").lt_eq(binding.clone()))?
        .aggregate(vec![], vec![min(binding)])?;
    let query = ctx.table("outer_keys").await?.select(vec![
        col("outer_keys.k"),
        scalar_subquery(Arc::new(aggregate.into_unoptimized_plan())).alias("m"),
    ])?;
    assert_row_bag(
        dataframe_rows(query).await?,
        &[
            vec![1_i32.into(), ScalarValue::Int32(None)],
            vec![2_i32.into(), 2_i32.into()],
            vec![2_i32.into(), 2_i32.into()],
            vec![ScalarValue::Int32(None), ScalarValue::Int32(None)],
        ],
    );
    Ok(())
}

#[tokio::test]
async fn occurrence_keys_preserve_capture_bits_across_partitions() -> Result<()> {
    let zeroes = [(1, Some(-0.0)), (1, Some(-0.0)), (2, Some(0.0))];
    let nan_values = [
        (3, Some(f64::from_bits(0x7ff8_0000_0000_0001))),
        (4, Some(f64::from_bits(0x7ff8_0000_0000_0002))),
        (5, None),
    ];

    for (partitions, batch_size, pairs) in [
        (1, 64, [zeroes, nan_values]),
        (2, 2, [nan_values, zeroes]),
        (4, 1, [nan_values, [zeroes[2], zeroes[0], zeroes[1]]]),
    ] {
        let mut config = SessionConfig::new()
            .with_target_partitions(partitions)
            .with_batch_size(batch_size);
        config.options_mut().optimizer.enable_top_down_decorrelation = true;
        let ctx = SessionContext::new_with_config(config);
        assert!(
            ctx.state()
                .config_options()
                .optimizer
                .enable_top_down_decorrelation
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("f", DataType::Float64, true),
        ]));
        let batches = pairs
            .iter()
            .map(|partition| {
                partition
                    .iter()
                    .map(|(id, value)| {
                        RecordBatch::try_new(
                            Arc::clone(&schema),
                            vec![
                                Arc::new(Int32Array::from(vec![*id])),
                                Arc::new(Float64Array::from(vec![*value])),
                            ],
                        )
                        .map_err(DataFusionError::from)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        ctx.register_table("float_input", Arc::new(MemTable::try_new(schema, batches)?))?;
        ctx.register_udf(create_udf(
            "float_bits",
            vec![DataType::Float64],
            DataType::UInt64,
            Volatility::Immutable,
            Arc::new(|args| match &args[0] {
                ColumnarValue::Scalar(ScalarValue::Float64(value)) => Ok(
                    ColumnarValue::Scalar(ScalarValue::UInt64(value.map(f64::to_bits))),
                ),
                ColumnarValue::Array(values) => {
                    let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
                    Ok(ColumnarValue::Array(Arc::new(UInt64Array::from_iter(
                        values.iter().map(|value| value.map(f64::to_bits)),
                    ))))
                }
                unexpected => panic!("unexpected input: {unexpected:?}"),
            }),
        ));
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        ctx.register_udf(create_udf(
            "observed_float",
            vec![DataType::Float64],
            DataType::Float64,
            Volatility::Volatile,
            Arc::new(move |args| {
                let rows = match &args[0] {
                    ColumnarValue::Array(array) => array.len(),
                    ColumnarValue::Scalar(_) => 1,
                };
                observed.fetch_add(rows, Ordering::Relaxed);
                Ok(args[0].clone())
            }),
        ));
        // Reading a local column in FILTER binds the aggregate to the inner query.
        let inner = "SELECT min(float_bits($1)) FILTER (WHERE i.x > 0) FROM (VALUES (1), (2)) i(x)";
        let mut expected = Vec::new();
        for (id, value) in pairs.into_iter().flatten() {
            let mut result =
                query_rows(&ctx, inner, &[ScalarValue::Float64(value)]).await?;
            assert_eq!(
                result,
                vec![vec![ScalarValue::UInt64(value.map(f64::to_bits))]]
            );
            expected.push(vec![id.into(), result.remove(0).remove(0)]);
        }
        let query = format!(
            "SELECT o.id, ({}) AS bits FROM (SELECT id, observed_float(f) AS f FROM float_input) o",
            inner.replace("$1", "o.f")
        );
        let plan = ctx.sql(&query).await?.create_physical_plan().await?;
        let mut numbered = 0;
        plan.apply(|node| {
            if let Some((expressions, input)) = node
                .downcast_ref::<BoundedWindowAggExec>()
                .map(|window| (window.window_expr(), window.input()))
                .or_else(|| {
                    node.downcast_ref::<WindowAggExec>()
                        .map(|window| (window.window_expr(), window.input()))
                })
                && expressions
                    .iter()
                    .any(|expr| expr.name().contains("occurrence"))
            {
                assert_eq!(input.output_partitioning().partition_count(), 1);
                numbered += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(numbered, 1);
        assert_row_bag(query_rows(&ctx, &query, &[]).await?, &expected);
        assert_eq!(calls.load(Ordering::Relaxed), expected.len());

        let nested = "SELECT o.id, (SELECT min(v) FROM (
            SELECT (SELECT min(float_bits(o.f)) FILTER (WHERE i.x > 0)
                    FROM (VALUES (1), (2)) i(x) WHERE i.x <= m.x) AS v
            FROM (VALUES (1), (2)) m(x)) n) AS bits FROM float_input o";
        assert_row_bag(query_rows(&ctx, nested, &[]).await?, &expected);
    }
    Ok(())
}

#[tokio::test]
async fn volatile_consumer_counts_each_demanded_occurrence() -> Result<()> {
    let ctx = demand_context().await?;
    let (calls, invocations) = register_count_evaluation(&ctx);
    let guard_calls = Arc::new(AtomicUsize::new(0));
    let guard_count = Arc::clone(&guard_calls);
    ctx.register_udf(create_udf(
        "count_guard",
        vec![DataType::Boolean],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = match &args[0] {
                ColumnarValue::Scalar(_) => 1,
                ColumnarValue::Array(array) => array.len(),
            };
            guard_count.fetch_add(rows, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    let inner = "SELECT count_evaluation(i.v) FROM scalar_rows i WHERE i.k = $1";
    let expected = demanded_scalar(&ctx, &format!("SELECT ({inner})")).await?;
    assert_eq!(calls.swap(0, Ordering::Relaxed), 2);

    let query = format!(
        "SELECT o.id, CASE WHEN count_guard(o.needed) THEN ({}) ELSE 99::INT END AS result
         FROM demands o",
        inner.replace("$1", "o.k")
    );
    for (partitions, batch_size) in [(1, 4), (4, 1)] {
        set_layout(&ctx, partitions, batch_size).await?;
        assert_row_bag(query_rows(&ctx, &query, &[]).await?, &expected);
        assert_eq!(guard_calls.swap(0, Ordering::Relaxed), expected.len());
        assert_eq!(calls.swap(0, Ordering::Relaxed), 2);
    }

    for (predicate, expected_calls) in [
        ("o.id IN (2, 4, 5)", 0),
        ("o.id = 3", 0),
        ("o.id IN (1, 3, 5)", 1),
    ] {
        invocations.store(0, Ordering::Relaxed);
        query_rows(&ctx, &format!("{query} WHERE {predicate}"), &[]).await?;
        assert_eq!(calls.swap(0, Ordering::Relaxed), expected_calls);
        if expected_calls == 0 {
            assert_eq!(invocations.load(Ordering::Relaxed), 0);
        }
    }

    let unused = format!("SELECT id FROM ({query}) q");
    guard_calls.store(0, Ordering::Relaxed);
    invocations.store(0, Ordering::Relaxed);
    query_rows(&ctx, &unused, &[]).await?;
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(guard_calls.load(Ordering::Relaxed), 0);
    assert_eq!(invocations.load(Ordering::Relaxed), 0);

    let plans = query_rows(&ctx, &format!("EXPLAIN VERBOSE {query}"), &[]).await?;
    let physical = plans
        .iter()
        .find(|row| row[0] == ScalarValue::from("physical_plan"))
        .expect("the volatile scalar has a physical plan")[1]
        .to_string();
    assert!(
        physical.lines().collect::<Vec<_>>().windows(2).any(|pair| {
            pair[0].contains("ProjectionExec:")
                && pair[0].contains("count_evaluation(")
                && pair[1].contains("MaterializedCteScanExec: name=__df_exists_matched")
        }),
        "{physical}"
    );
    assert_eq!(
        physical
            .lines()
            .filter(|line| line.contains("WindowAggExec:") && line.contains("occurrence"))
            .count(),
        1,
        "{physical}"
    );

    let demanded_duplicates = query.replace("count_guard(o.needed)", "o.id = 2");
    let error = query_rows(&ctx, &demanded_duplicates, &[])
        .await
        .unwrap_err();
    assert_eq!(failure_kind(&error), Some(FailureKind::Cardinality));

    let unsupported = format!(
        "SELECT coalesce(o.id, ({})) FROM demands o",
        inner.replace("$1", "o.k")
    );
    assert_unsupported(
        &query_rows(&ctx, &unsupported, &[]).await.unwrap_err(),
        "volatile scalar",
    );
    Ok(())
}

fn register_count_evaluation(
    ctx: &SessionContext,
) -> (Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let function_calls = Arc::clone(&calls);
    let invocations = Arc::new(AtomicUsize::new(0));
    let function_invocations = Arc::clone(&invocations);
    ctx.register_udf(create_udf(
        "count_evaluation",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Volatile,
        Arc::new(move |args| {
            function_invocations.fetch_add(1, Ordering::Relaxed);
            let rows = match &args[0] {
                ColumnarValue::Scalar(_) => 1,
                ColumnarValue::Array(array) => array.len(),
            };
            function_calls.fetch_add(rows, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    (calls, invocations)
}

#[tokio::test]
async fn volatile_quantified_input_is_evaluated_for_each_demand() -> Result<()> {
    let ctx = demand_context().await?;
    let (calls, _) = register_count_evaluation(&ctx);
    let inner = "SELECT count_evaluation(i.v) FROM scalar_rows i WHERE i.k = $1";
    let bound = format!("SELECT 8::INT IN ({inner})");
    let matched = query_rows(&ctx, &bound, &[99_i32.into()]).await?;
    assert_eq!(calls.swap(0, Ordering::Relaxed), 2);
    let absent = query_rows(&ctx, &bound, &[42_i32.into()]).await?;
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let query = format!(
        "SELECT o.id, CASE WHEN o.id <> 1 THEN
            CASE WHEN o.id IN (2, 3, 4) THEN 8::INT IN ({}) END
         END
         FROM demands o",
        inner.replace("$1", "o.k")
    );
    for (partitions, batch_size) in [(1, 64), (4, 1)] {
        set_layout(&ctx, partitions, batch_size).await?;
        assert_row_bag(
            query_rows(&ctx, &query, &[]).await?,
            &[
                vec![1_i32.into(), ScalarValue::Boolean(None)],
                vec![2_i32.into(), matched[0][0].clone()],
                vec![3_i32.into(), absent[0][0].clone()],
                vec![4_i32.into(), matched[0][0].clone()],
                vec![5_i32.into(), ScalarValue::Boolean(None)],
                vec![6_i32.into(), ScalarValue::Boolean(None)],
            ],
        );
        assert_eq!(calls.swap(0, Ordering::Relaxed), 4);
    }
    Ok(())
}
