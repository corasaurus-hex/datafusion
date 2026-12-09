// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_expr::subquery_functions::QuantifiedOutcomesAggregate;
use datafusion_expr::{AggregateUDF, Expr};

pub(super) fn summarize_outcomes(rank: Expr) -> Expr {
    AggregateUDF::from(QuantifiedOutcomesAggregate::default()).call(vec![rank])
}
