// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::oracle::{
    Aggregate, Comparison, Expr, Output, Projection, Query, Relation, Row, Type, Value,
};

pub(super) const SEEDS: std::ops::Range<u64> = 0..64;

#[derive(Debug, Clone, Copy)]
pub(super) enum Shape {
    Exists,
    Count,
    IntersectAll,
}

#[derive(Debug, Clone)]
pub(super) struct Inputs {
    tables: [Vec<Row>; 3],
}

impl Inputs {
    pub(super) fn generate(seed: u64) -> Self {
        let mut state = seed;
        let mut pick = |bound| {
            // Fixed arithmetic keeps seed receipts reproducible across toolchains.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) % bound
        };
        let tables = [2, 1, 1].map(|width| {
            (0..pick(6))
                .map(|_| {
                    (0..width)
                        .map(|_| {
                            Value::Int(match pick(4) {
                                0 => None,
                                1 => Some(-1),
                                2 => Some(0),
                                _ => Some(1),
                            })
                        })
                        .collect()
                })
                .collect()
        });
        Self { tables }
    }

    pub(super) fn smaller(&self) -> Vec<Self> {
        let mut candidates = Vec::new();
        for (table, rows) in self.tables.iter().enumerate() {
            for (row, values) in rows.iter().enumerate() {
                let mut candidate = self.clone();
                candidate.tables[table].remove(row);
                candidates.push(candidate);
                for (slot, value) in values.iter().enumerate() {
                    if *value != Value::Int(None) {
                        let mut candidate = self.clone();
                        candidate.tables[table][row][slot] = Value::Int(None);
                        candidates.push(candidate);
                    }
                }
            }
        }
        candidates
    }

    pub(super) fn query(&self, shape: Shape) -> Query {
        let [outer, inner, right] = &self.tables;
        let on_key = || {
            Expr::Compare(
                Comparison::Equal,
                Box::new(Expr::int_col(0, 0)),
                Box::new(Expr::int_col(1, 0)),
            )
        };
        let outer = values(2, outer.clone());
        let inner = values(1, inner.clone());
        let outer_columns = vec![Expr::int_col(0, 0), Expr::int_col(0, 1)];
        let relation = match shape {
            Shape::Exists => {
                let exists = select(inner, Some(on_key()), vec![Expr::int_col(0, 0)]);
                select(outer, Some(Expr::Exists(Box::new(exists))), outer_columns)
            }
            Shape::Count => {
                let count = Relation::Select {
                    input: Box::new(inner),
                    filter: Some(on_key()),
                    projection: Projection::Aggregate {
                        by: vec![],
                        values: vec![Aggregate::CountRows],
                    },
                };
                let mut projection = outer_columns;
                projection.push(Expr::Scalar(Box::new(count)));
                select(outer, None, projection)
            }
            Shape::IntersectAll => Relation::IntersectAll(
                Box::new(inner),
                Box::new(values(1, right.clone())),
            ),
        };
        Query {
            relation,
            order_by: vec![],
        }
    }

    fn intersection_by_occurrence(&self) -> Output {
        let [_, left, right] = &self.tables;
        let mut unmatched = right.clone();
        let mut result = Vec::new();
        for row in left {
            if let Some(position) =
                unmatched.iter().position(|candidate| row == candidate)
            {
                unmatched.remove(position);
                result.push(row.clone());
            }
        }
        Output::from_rows(result, false)
    }

    fn intersection_disagrees(&self) -> bool {
        self.query(Shape::IntersectAll).evaluate().result
            != Ok(self.intersection_by_occurrence())
    }
}

pub(super) fn values(width: usize, rows: Vec<Row>) -> Relation {
    Relation::Values {
        types: vec![Type::Int; width],
        rows,
    }
}

pub(super) fn select(
    input: Relation,
    filter: Option<Expr>,
    expressions: Vec<Expr>,
) -> Relation {
    Relation::Select {
        input: Box::new(input),
        filter,
        projection: Projection::Expressions(expressions),
    }
}

#[test]
fn generated_intersect_all_matches_occurrence_pairing() {
    for seed in SEEDS {
        let mut input = Inputs::generate(seed);
        if input.intersection_disagrees() {
            while let Some(smaller) = input
                .smaller()
                .into_iter()
                .find(Inputs::intersection_disagrees)
            {
                input = smaller;
            }
            let query = input.query(Shape::IntersectAll);
            panic!(
                "seed {seed}\n{};\nexpected: {:?}\nactual: {:?}",
                query.sql(),
                input.intersection_by_occurrence(),
                query.evaluate().result,
            );
        }
    }
}
