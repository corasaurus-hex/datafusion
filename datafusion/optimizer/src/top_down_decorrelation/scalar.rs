// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::datatypes::{DataType, FieldRef};
use datafusion_expr::subquery_functions::{CheckScalarRows, ScalarRowsAggregate};
use datafusion_expr::{AggregateUDF, Expr, ScalarUDF};

pub(super) use datafusion_expr::subquery_functions::summary_type;

pub(super) fn summarize(value: Expr, value_type: &DataType) -> Expr {
    AggregateUDF::from(ScalarRowsAggregate::new(value_type.clone())).call(vec![value])
}

pub(super) fn checked_value(summary: Expr, field: FieldRef) -> Expr {
    ScalarUDF::from(CheckScalarRows::new(field)).call(vec![summary])
}
