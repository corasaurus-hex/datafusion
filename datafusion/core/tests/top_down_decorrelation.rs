// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::common::{Result, ScalarValue};
use datafusion::prelude::SessionContext;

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

fn assert_row_bag(mut actual: Vec<Row>, expected: &[Row]) {
    for row in expected {
        let index = actual
            .iter()
            .position(|candidate| candidate == row)
            .unwrap_or_else(|| {
                panic!("Missing row {row:?} in remaining rows {actual:?}")
            });
        actual.swap_remove(index);
    }
    assert!(actual.is_empty(), "Unexpected rows {actual:?}");
}

#[tokio::test]
async fn oracle_nested_exists_preserves_outer_bag() -> Result<()> {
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

    let rows = reference_exists(
        &ctx,
        "SELECT g, cohort FROM outer_rows",
        "SELECT 1 FROM parent_rows m JOIN leaf_rows i ON i.p = m.p
         WHERE m.cohort = $2 AND i.g IS NOT DISTINCT FROM $1",
    )
    .await?;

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
