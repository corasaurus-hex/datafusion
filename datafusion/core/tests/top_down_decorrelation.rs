// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#[path = "top_down_decorrelation/cases.rs"]
mod cases;
#[path = "top_down_decorrelation/oracle.rs"]
mod oracle;

use arrow::array::{Array, BooleanArray, Int64Array};
use arrow::datatypes::DataType;
use datafusion::error::DataFusionError;
use datafusion::prelude::{SessionConfig, SessionContext};

use cases::{Inputs, SEEDS, Shape, select, values};
use oracle::{Expr, Output, Query, SqlError, Truth, Value};

#[derive(Debug, PartialEq, Eq)]
enum NativeOutcome {
    Rows(Output),
    SqlError(SqlError),
    Unsupported(String),
    OtherError {
        phase: &'static str,
        message: String,
    },
}

impl NativeOutcome {
    fn error(error: &DataFusionError, phase: &'static str) -> Self {
        match error.find_root() {
            DataFusionError::NotImplemented(message) => {
                Self::Unsupported(message.clone())
            }
            DataFusionError::Execution(message)
                if message == "Scalar subquery returned more than one row" =>
            {
                Self::SqlError(SqlError::ScalarCardinality)
            }
            _ => Self::OtherError {
                phase,
                message: error.to_string(),
            },
        }
    }

    fn matches(&self, result: &Result<Output, SqlError>) -> bool {
        match (self, result) {
            (Self::Rows(actual), Ok(expected)) => actual == expected,
            (Self::SqlError(actual), Err(expected)) => actual == expected,
            _ => false,
        }
    }
}

async fn native_sql(ctx: &SessionContext, query: &Query) -> NativeOutcome {
    let dataframe = match ctx.sql(&query.sql()).await {
        Ok(dataframe) => dataframe,
        Err(error) => return NativeOutcome::error(&error, "SQL planning"),
    };
    let batches = match dataframe.collect().await {
        Ok(batches) => batches,
        Err(error) => return NativeOutcome::error(&error, "collection"),
    };
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|array| match array.data_type() {
                        DataType::Int64 => {
                            let array =
                                array.as_any().downcast_ref::<Int64Array>().unwrap();
                            Value::Int(array.is_valid(row).then(|| array.value(row)))
                        }
                        DataType::Boolean => {
                            let array =
                                array.as_any().downcast_ref::<BooleanArray>().unwrap();
                            Value::Bool(if array.is_valid(row) {
                                array.value(row).into()
                            } else {
                                Truth::Unknown
                            })
                        }
                        ty => panic!(
                            "native SQL returned {ty:?} outside the oracle's types"
                        ),
                    })
                    .collect(),
            );
        }
    }
    NativeOutcome::Rows(Output::from_rows(rows, !query.order_by.is_empty()))
}

#[tokio::test]
async fn native_generated_bags_match_dependent_oracle() {
    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_batch_size(2)
            .with_target_partitions(4),
    );
    for shape in [Shape::Exists, Shape::Count] {
        for seed in SEEDS {
            let mut input = Inputs::generate(seed);
            let query = input.query(shape);
            let actual = native_sql(&ctx, &query).await;
            if actual.matches(&query.evaluate().result) {
                continue;
            }
            let failure_kind = std::mem::discriminant(&actual);
            loop {
                let mut smaller = None;
                for candidate in input.smaller() {
                    let query = candidate.query(shape);
                    let actual = native_sql(&ctx, &query).await;
                    if std::mem::discriminant(&actual) == failure_kind
                        && !actual.matches(&query.evaluate().result)
                    {
                        smaller = Some(candidate);
                        break;
                    }
                }
                let Some(candidate) = smaller else { break };
                input = candidate;
            }
            let query = input.query(shape);
            panic!(
                "Apache native SQL, {shape:?}, seed {seed}\n{};\nexpected: {:?}\nactual: {:?}",
                query.sql(),
                query.evaluate().result,
                native_sql(&ctx, &query).await
            );
        }
    }
}

#[tokio::test]
async fn native_scalar_cardinality_matches_dependent_oracle() {
    let rows = vec![vec![Value::Int(None)]; 2];
    let query = Query {
        relation: select(
            values(1, vec![vec![Value::Int(Some(1))]]),
            None,
            vec![Expr::Scalar(Box::new(values(1, rows)))],
        ),
        order_by: vec![],
    };
    let actual = native_sql(&SessionContext::new(), &query).await;
    assert_eq!(query.evaluate().result, Err(SqlError::ScalarCardinality));
    assert_eq!(actual, NativeOutcome::SqlError(SqlError::ScalarCardinality));
}
