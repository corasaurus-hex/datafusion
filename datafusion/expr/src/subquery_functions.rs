// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Runtime functions used by decorrelated subquery plans.

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, StructArray, UInt64Array, new_null_array};
use arrow::compute::max;
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Int8Type};
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err};

use crate::function::{
    AccumulatorArgs, PartitionEvaluatorArgs, StateFieldsArgs, WindowUDFFieldArgs,
};
use crate::{
    Accumulator, AggregateUDFImpl, ColumnarValue, PartitionEvaluator, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility, WindowUDFImpl,
};

/// Numbers evaluation bindings or set-operation occurrences.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, Eq, PartialEq, Hash)]
#[doc(hidden)]
pub struct DecorrelatorRowNumber {
    name: &'static str,
    signature: Signature,
}

impl DecorrelatorRowNumber {
    /// Build the row number used by a set operation or an evaluation binding.
    pub fn new(set_operation: bool) -> Self {
        Self {
            name: if set_operation {
                "row_number"
            } else {
                "__df_binding_row_number"
            },
            signature: Signature::nullary(Volatility::Immutable),
        }
    }
}

impl WindowUDFImpl for DecorrelatorRowNumber {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn field(&self, args: WindowUDFFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(args.name(), DataType::UInt64, false)))
    }

    fn partition_evaluator(
        &self,
        _: PartitionEvaluatorArgs,
    ) -> Result<Box<dyn PartitionEvaluator>> {
        Ok(Box::<RowNumberEvaluator>::default())
    }
}

#[derive(Debug, Default)]
struct RowNumberEvaluator {
    position: u64,
}

impl PartitionEvaluator for RowNumberEvaluator {
    fn is_causal(&self) -> bool {
        true
    }

    fn supports_bounded_execution(&self) -> bool {
        true
    }

    fn evaluate_all(&mut self, _: &[ArrayRef], num_rows: usize) -> Result<ArrayRef> {
        Ok(Arc::new(UInt64Array::from_iter_values(1..=num_rows as u64)))
    }

    fn evaluate(&mut self, _: &[ArrayRef], _: &Range<usize>) -> Result<ScalarValue> {
        self.position = self.position.checked_add(1).ok_or_else(|| {
            exec_datafusion_err!("top-down decorrelation row position overflow")
        })?;
        Ok(ScalarValue::UInt64(Some(self.position)))
    }
}

/// The aggregate that preserves scalar subquery cardinality through joins.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub struct ScalarRowsAggregate {
    value_type: DataType,
    signature: Signature,
}

impl ScalarRowsAggregate {
    /// Build a summary of zero, one, or multiple scalar rows.
    pub fn new(value_type: DataType) -> Self {
        Self {
            signature: Signature::exact(vec![value_type.clone()], Volatility::Immutable),
            value_type,
        }
    }

    /// The scalar value type before it is summarized.
    pub fn value_type(&self) -> &DataType {
        &self.value_type
    }
}

impl AggregateUDFImpl for ScalarRowsAggregate {
    fn name(&self) -> &str {
        "__df_scalar_rows"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(summary_type(&self.value_type))
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(ScalarRows {
            fields: summary_fields(&self.value_type),
            rows: Rows::Empty,
        }))
    }

    fn state_fields(&self, _: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new(
            "0",
            summary_type(&self.value_type),
            true,
        ))])
    }
}

/// Restores a scalar value and enforces its cardinality at the point of use.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub struct CheckScalarRows {
    signature: Signature,
    field: FieldRef,
    state_type: DataType,
}

impl CheckScalarRows {
    /// Reconstruct the scalar check with its visible output field.
    pub fn new(field: FieldRef) -> Self {
        Self {
            // Keep the error at the scalar expression even when a relational rule
            // can move or duplicate an ordinary deterministic expression.
            signature: Signature::any(1, Volatility::Volatile),
            state_type: summary_type(field.data_type()),
            field,
        }
    }

    /// The visible output field, including metadata and nullability.
    pub fn output_field(&self) -> &FieldRef {
        &self.field
    }
}

impl ScalarUDFImpl for CheckScalarRows {
    fn name(&self) -> &str {
        "__df_check_scalar_rows"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(self.field.data_type().clone())
    }

    fn return_field_from_args(&self, _: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        Ok(Arc::clone(&self.field))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let Ok([arg]) = <[_; 1]>::try_from(args.args) else {
            return exec_err!("Scalar row check requires one summary argument");
        };
        let is_scalar = matches!(arg, ColumnarValue::Scalar(_));
        let array = arg.into_array(1)?;
        if array.data_type() != &self.state_type {
            return exec_err!("Scalar row check received the wrong summary type");
        }
        let state = array.as_struct();
        let multiple = state.column(1).as_boolean();
        if (0..state.len()).any(|i| state.is_valid(i) && multiple.value(i)) {
            return exec_err!("Scalar subquery returned more than one row");
        }
        // The left join represents an absent result as a null struct.
        let (_, mut children) = state.flatten();
        let value = children.remove(0);
        if is_scalar {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &value, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(value))
        }
    }
}

#[derive(Debug)]
enum Rows {
    Empty,
    One(ScalarValue),
    Multiple,
}

#[derive(Debug)]
struct ScalarRows {
    fields: Fields,
    rows: Rows,
}

impl Accumulator for ScalarRows {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = &values[0];
        self.rows = match (&self.rows, values.len()) {
            (_, 0) => return Ok(()),
            (Rows::Empty, 1) => Rows::One(ScalarValue::try_from_array(values, 0)?),
            _ => Rows::Multiple,
        };
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let states = states[0].as_struct();
        self.rows = match (&self.rows, states.len() - states.null_count()) {
            (_, 0) => return Ok(()),
            (Rows::Empty, 1) => {
                let i = (0..states.len()).find(|&i| states.is_valid(i)).unwrap();
                if states.column(1).as_boolean().value(i) {
                    Rows::Multiple
                } else {
                    Rows::One(ScalarValue::try_from_array(states.column(0), i)?)
                }
            }
            _ => Rows::Multiple,
        };
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if matches!(self.rows, Rows::Empty) {
            return Ok(ScalarValue::Struct(Arc::new(StructArray::new_null(
                self.fields.clone(),
                1,
            ))));
        }
        let value = match &self.rows {
            Rows::One(value) => value.to_array()?,
            _ => new_null_array(self.fields[0].data_type(), 1),
        };
        let multiple = ScalarValue::Boolean(Some(matches!(self.rows, Rows::Multiple)));
        let state = StructArray::try_new(
            self.fields.clone(),
            vec![value, multiple.to_array()?],
            None,
        )?;
        Ok(ScalarValue::Struct(Arc::new(state)))
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + match &self.rows {
                Rows::One(value) => value.size() - size_of::<ScalarValue>(),
                _ => 0,
            }
    }
}

/// The Arrow type returned by the scalar row aggregate.
pub fn summary_type(value_type: &DataType) -> DataType {
    DataType::Struct(summary_fields(value_type))
}

fn summary_fields(value_type: &DataType) -> Fields {
    Fields::from(vec![
        Field::new("value", value_type.clone(), true),
        Field::new("multiple", DataType::Boolean, false),
    ])
}

/// Selects the strongest outcome from the ranked values of a quantified subquery.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub struct QuantifiedOutcomesAggregate(Signature);

impl Default for QuantifiedOutcomesAggregate {
    fn default() -> Self {
        Self(Signature::exact(
            vec![DataType::Int8],
            Volatility::Immutable,
        ))
    }
}

impl AggregateUDFImpl for QuantifiedOutcomesAggregate {
    fn name(&self) -> &str {
        "__df_quantified_outcomes"
    }

    fn signature(&self) -> &Signature {
        &self.0
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int8)
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::<QuantifiedOutcomes>::default())
    }

    fn state_fields(&self, _: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new("0", DataType::Int8, true))])
    }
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

#[cfg(test)]
mod tests {
    use arrow::array::Int32Array;

    use super::*;

    #[test]
    fn merges_null_rows_from_separate_partials() -> Result<()> {
        let fields = summary_fields(&DataType::Int32);
        let mut first = ScalarRows {
            fields: fields.clone(),
            rows: Rows::Empty,
        };
        let mut second = ScalarRows {
            fields: fields.clone(),
            rows: Rows::Empty,
        };
        let mut final_rows = ScalarRows {
            fields,
            rows: Rows::Empty,
        };
        let null = Arc::new(Int32Array::from(vec![None])) as ArrayRef;
        first.update_batch(&[Arc::clone(&null)])?;
        second.update_batch(&[null])?;
        final_rows.merge_batch(&[first.evaluate()?.to_array()?])?;
        assert!(matches!(
            final_rows.rows,
            Rows::One(ScalarValue::Int32(None))
        ));

        final_rows.merge_batch(&[second.evaluate()?.to_array()?])?;
        assert!(matches!(final_rows.rows, Rows::Multiple));
        Ok(())
    }
}
