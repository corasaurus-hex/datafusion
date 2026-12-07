// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, StructArray, new_null_array};
use arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion_common::{Result, ScalarValue, exec_err};
use datafusion_expr::{
    Accumulator, ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility, create_udaf,
};

pub(super) fn summarize(value: Expr, value_type: &DataType) -> Expr {
    let fields = summary_fields(value_type);
    let state_type = DataType::Struct(fields.clone());
    create_udaf(
        "__df_scalar_rows",
        vec![value_type.clone()],
        Arc::new(state_type.clone()),
        Volatility::Immutable,
        Arc::new(move |_| {
            Ok(Box::new(ScalarRows {
                fields: fields.clone(),
                rows: Rows::Empty,
            }))
        }),
        Arc::new(vec![state_type]),
    )
    .call(vec![value])
}

pub(super) fn checked_value(summary: Expr, field: FieldRef) -> Expr {
    ScalarUDF::from(CheckScalarRows {
        // Keep the error at the scalar expression even when a relational rule
        // can move or duplicate an ordinary deterministic expression.
        signature: Signature::any(1, Volatility::Volatile),
        field,
    })
    .call(vec![summary])
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct CheckScalarRows {
    signature: Signature,
    field: FieldRef,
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
        let arg = args.args.into_iter().next().expect("one summary argument");
        let is_scalar = matches!(arg, ColumnarValue::Scalar(_));
        let array = arg.into_array(1)?;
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

pub(super) fn summary_type(value_type: &DataType) -> DataType {
    DataType::Struct(summary_fields(value_type))
}

fn summary_fields(value_type: &DataType) -> Fields {
    Fields::from(vec![
        Field::new("value", value_type.clone(), true),
        Field::new("multiple", DataType::Boolean, false),
    ])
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
