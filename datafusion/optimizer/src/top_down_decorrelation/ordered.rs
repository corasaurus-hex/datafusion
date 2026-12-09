// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Column, Result, ScalarValue, exec_datafusion_err, not_impl_err};
use datafusion_expr::expr::{Sort as SortExpr, WindowFunction};
use datafusion_expr::function::{PartitionEvaluatorArgs, WindowUDFFieldArgs};
use datafusion_expr::logical_plan::{FetchType, Limit, SkipType, Sort, Window};
use datafusion_expr::{
    Expr, LogicalPlan, LogicalPlanBuilder, PartitionEvaluator, Signature, Volatility,
    WindowUDF, WindowUDFImpl, lit,
};

use super::{Domain, LoweredPlan, Rewriter, with_output_name};

impl Rewriter {
    pub(super) fn rewrite_window(
        &mut self,
        window: &Window,
        input: LoweredPlan,
        expressions: Vec<Expr>,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let input = self.rewrite(input, Some(domain))?;
        let partition = domain.keys().cloned().map(Expr::Column);
        let outputs = window.schema.columns();
        let window_expr = expressions
            .into_iter()
            .zip(&outputs[window.input.schema().fields().len()..])
            .map(|(mut expr, output)| {
                let function = match &mut expr {
                    Expr::Alias(alias) => alias.expr.as_mut(),
                    function => function,
                };
                let Expr::WindowFunction(function) = function else {
                    return not_impl_err!(
                        "top-down decorrelation of window expression {expr}"
                    );
                };
                function.params.partition_by.splice(0..0, partition.clone());
                Ok(with_output_name(expr, output))
            })
            .collect::<Result<Vec<_>>>()?;

        // A Window appends its fields after its input, which now includes the bindings.
        let result = LogicalPlanBuilder::from(input)
            .window(window_expr)?
            .project(
                outputs
                    .into_iter()
                    .chain(domain.columns().cloned())
                    .map(Expr::Column),
            )?
            .build()?;
        if !result
            .schema()
            .iter()
            .take(window.schema.fields().len())
            .eq(window.schema.iter())
        {
            return not_impl_err!("top-down decorrelation changed a window output field");
        }
        Ok(result)
    }

    pub(super) fn rewrite_limit(
        &mut self,
        limit: &Limit,
        input: LoweredPlan,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let (SkipType::Literal(skip), FetchType::Literal(fetch)) =
            (limit.get_skip_type()?, limit.get_fetch_type()?)
        else {
            return not_impl_err!(
                "top-down decorrelation of a nonliteral LIMIT or OFFSET"
            );
        };
        let input = self.rewrite(input, Some(domain))?;
        if fetch == Some(0) {
            return LogicalPlanBuilder::from(input).limit(0, Some(0))?.build();
        }
        if skip == 0 && fetch.is_none() {
            return Ok(input);
        }
        if has_sort_order(&limit.input) {
            self.slice_ordered_input(input, domain, skip, fetch)
        } else {
            self.slice_bindings(input, domain, Vec::new(), skip, fetch)
        }
    }

    pub(super) fn rewrite_sort_fetch(
        &mut self,
        sort: &Sort,
        input: LoweredPlan,
        expressions: Vec<Expr>,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let input = self.rewrite(input, Some(domain))?;
        let order_by = sort
            .expr
            .iter()
            .zip(expressions)
            .map(|(sort, expr)| sort.with_expr(expr))
            .collect();
        self.slice_bindings(input, domain, order_by, 0, sort.fetch)
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn slice_ordered_input(
        &mut self,
        input: LogicalPlan,
        domain: &Domain,
        skip: usize,
        fetch: Option<usize>,
    ) -> Result<LogicalPlan> {
        match input {
            LogicalPlan::Sort(Sort {
                expr,
                input,
                fetch: None,
            }) => self.slice_bindings(
                Arc::unwrap_or_clone(input),
                domain,
                expr,
                skip,
                fetch,
            ),
            LogicalPlan::Projection(projection)
                if projection
                    .expr
                    .iter()
                    .all(|expr| matches!(expr, Expr::Column(_))) =>
            {
                // SQL planning can project away sort keys used by LIMIT.
                let child = self.slice_ordered_input(
                    Arc::unwrap_or_clone(projection.input),
                    domain,
                    skip,
                    fetch,
                )?;
                LogicalPlanBuilder::from(child)
                    .project(projection.expr)?
                    .build()
            }
            _ => not_impl_err!(
                "top-down decorrelation of LIMIT or OFFSET consuming ordering through {}",
                input.display()
            ),
        }
    }

    fn slice_bindings(
        &mut self,
        input: LogicalPlan,
        domain: &Domain,
        order_by: Vec<SortExpr>,
        skip: usize,
        fetch: Option<usize>,
    ) -> Result<LogicalPlan> {
        if fetch == Some(0) {
            return LogicalPlanBuilder::from(input).limit(0, Some(0))?.build();
        }
        let output = input.schema().columns().into_iter().map(Expr::Column);
        let position = self.new_name("row_number");
        let mut window = binding_row_number();
        window.params.partition_by = domain.keys().cloned().map(Expr::Column).collect();
        window.params.order_by.clone_from(&order_by);

        let skip = skip as u64;
        let number = Expr::Column(Column::new_unqualified(&position));
        let mut keep = number.clone().gt(lit(skip));
        if let Some(fetch) = fetch {
            // A bound beyond UInt64 admits every representable row position.
            keep = keep.and(number.lt_eq(lit(skip.saturating_add(fetch as u64))));
        }

        let builder = LogicalPlanBuilder::from(input)
            .window([Expr::WindowFunction(Box::new(window)).alias(position)])?
            .filter(keep)?
            .project(output)?;
        if order_by.is_empty() {
            builder.build()
        } else {
            builder.sort(order_by)?.build()
        }
    }
}

pub(super) fn binding_row_number() -> WindowFunction {
    row_number("__df_binding_row_number")
}

pub(super) fn set_row_number() -> WindowFunction {
    // Standalone sets can be serialized as an ordinary window and join.
    row_number("row_number")
}

fn row_number(name: &'static str) -> WindowFunction {
    WindowFunction::new(
        Arc::new(WindowUDF::from(RowNumber {
            name,
            signature: Signature::nullary(Volatility::Immutable),
        })),
        vec![],
    )
}

fn has_sort_order(mut plan: &LogicalPlan) -> bool {
    loop {
        plan = match plan {
            LogicalPlan::Sort(_) => return true,
            LogicalPlan::Projection(projection) => &projection.input,
            LogicalPlan::Filter(filter) => &filter.input,
            LogicalPlan::SubqueryAlias(alias) => &alias.input,
            LogicalPlan::Limit(limit) => &limit.input,
            _ => return false,
        };
    }
}

#[derive(Debug, Eq, PartialEq, Hash)]
struct RowNumber {
    name: &'static str,
    signature: Signature,
}

impl WindowUDFImpl for RowNumber {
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
