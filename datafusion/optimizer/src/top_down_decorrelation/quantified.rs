// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray};
use arrow::compute::max;
use arrow::datatypes::{DataType, Int8Type};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{Accumulator, Expr, Volatility, create_udaf};

pub(super) fn summarize_outcomes(rank: Expr) -> Expr {
    create_udaf(
        "__df_quantified_outcomes",
        vec![DataType::Int8],
        Arc::new(DataType::Int8),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(QuantifiedOutcomes::default()))),
        Arc::new(vec![DataType::Int8]),
    )
    .call(vec![rank])
}

#[derive(Debug, Default)]
struct QuantifiedOutcomes(Option<i8>);

impl Accumulator for QuantifiedOutcomes {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.0 = self.0.max(max(values[0].as_primitive::<Int8Type>()));
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int8(self.0))
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn size(&self) -> usize {
        size_of::<Self>()
    }
}
