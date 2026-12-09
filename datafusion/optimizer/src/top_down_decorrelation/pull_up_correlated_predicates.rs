// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;

use arrow::datatypes::DataType;
use datafusion_common::nested_struct::is_injective_cast;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{
    Column, DFSchema, ExprSchema, NullEquality, Result, ScalarValue, TableReference,
    internal_datafusion_err,
};
use datafusion_expr::expr::{BinaryExpr, SetQuantifier};
use datafusion_expr::logical_plan::SetOperation;
use datafusion_expr::utils::{can_hash, conjunction, split_conjunction};
use datafusion_expr::{
    Expr, ExprSchemable, Join, JoinConstraint, JoinType, LogicalPlan, LogicalPlanBuilder,
    Operator as BinaryOperator, Sort, binary_expr,
};

use super::{
    BindingId, CorrelationScope, DependentConsumer, Domain, LoweredPlan, Operator,
    OuterReference, OuterReferences, PlanNode, QuantifiedOutput, Rewriter, project_mark,
    supports_null_equal_identity,
};

struct IndependentRight<'a> {
    plan: LogicalPlan,
    comparisons: Vec<PulledUpComparison>,
    filters: Vec<(Expr, &'a OuterReferences)>,
}

struct PulledUpComparison {
    binding: BindingId,
    op: BinaryOperator,
    column: Column,
}

enum SimpleAttachment<'a> {
    MarkOrAnti {
        mark: Option<&'a Column>,
        membership_probes: Vec<Column>,
        nullable: bool,
    },
    Lateral(&'a Join),
}

impl Rewriter {
    pub(super) fn join_exact_aggregate_input(
        &mut self,
        input: &LoweredPlan,
        domain: &Domain,
    ) -> Result<Option<(LogicalPlan, Column)>> {
        if input.free_bindings.is_empty() {
            return Ok(None);
        }
        let Some(IndependentRight {
            plan: right,
            comparisons,
            ..
        }) = self.pull_up_correlated_comparisons(input, false)?
        else {
            return Ok(None);
        };
        if comparisons
            .iter()
            .any(|comparison| comparison.op != BinaryOperator::Eq)
        {
            return Ok(None);
        }
        let (left_keys, right_keys): (Vec<_>, Vec<_>) = comparisons
            .into_iter()
            .map(|comparison| {
                (
                    domain.captures[&comparison.binding].clone(),
                    comparison.column,
                )
            })
            .unzip();
        let (actual, marker) = self.mark_aggregate_input(right)?;
        let padded = LogicalPlanBuilder::from(domain.plan.clone())
            .join_detailed(
                actual,
                JoinType::Left,
                (left_keys, right_keys),
                None,
                NullEquality::NullEqualsNothing,
            )?
            .build()?;
        Ok(Some((padded, marker)))
    }

    pub(super) fn try_decorrelate_with_predicate_pull_up(
        &mut self,
        left: &LogicalPlan,
        subquery: &LoweredPlan,
        left_keys: &[Column],
        consumer: &DependentConsumer,
        schema: &DFSchema,
        domain: Option<&Domain>,
    ) -> Result<Option<LogicalPlan>> {
        if left_keys.is_empty() {
            return Ok(None);
        }
        let attachment = match consumer {
            DependentConsumer::Exists(output) => SimpleAttachment::MarkOrAnti {
                mark: Some(output),
                membership_probes: Vec::new(),
                nullable: false,
            },
            DependentConsumer::Quantified(comparison)
                if comparison.op == BinaryOperator::Eq
                    && comparison.quantifier == SetQuantifier::Any =>
            {
                let Some(probes) = comparison
                    .probes
                    .iter()
                    .map(|probe| match probe {
                        Expr::Column(column) => Some(column.clone()),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                for (probe, value) in probes.iter().zip(subquery.schema().fields()) {
                    if left.schema().field_from_column(probe)?.data_type()
                        != value.data_type()
                    {
                        return Ok(None);
                    }
                }
                SimpleAttachment::MarkOrAnti {
                    mark: match &comparison.output {
                        QuantifiedOutput::Mark(output) => Some(output),
                        QuantifiedOutput::NotInFilter => None,
                    },
                    membership_probes: probes,
                    nullable: comparison.nullable,
                }
            }
            DependentConsumer::Lateral {
                join,
                outer_references,
            } if outer_references.is_empty()
                && join.on.is_empty()
                && join.join_constraint == JoinConstraint::On
                && matches!(join.join_type, JoinType::Inner | JoinType::Left)
                && join.filter.as_ref().is_none_or(|filter| {
                    split_conjunction(filter).into_iter().all(|part| {
                        // The ON expression was resolved against both visible inputs.
                        total_filter(part, &join.schema)
                    })
                }) =>
            {
                SimpleAttachment::Lateral(join)
            }
            _ => return Ok(None),
        };

        let Some(IndependentRight {
            plan: right,
            comparisons,
            filters,
        }) = self.pull_up_correlated_comparisons(
            subquery,
            matches!(consumer, DependentConsumer::Exists(_)),
        )?
        else {
            return Ok(None);
        };
        if comparisons
            .iter()
            .any(|comparison| comparison.op != BinaryOperator::Eq)
            && !matches!(consumer, DependentConsumer::Exists(_))
        {
            return Ok(None);
        }
        let bindings: BTreeMap<_, _> =
            subquery.free_bindings.keys().zip(left_keys).collect();
        let mut comparisons = comparisons
            .into_iter()
            .map(|comparison| {
                (
                    bindings[&comparison.binding].clone(),
                    comparison.op,
                    comparison.column,
                )
            })
            .collect::<Vec<_>>();

        match attachment {
            SimpleAttachment::MarkOrAnti {
                mark,
                membership_probes,
                nullable,
            } => {
                let value_key_count = membership_probes.len();
                let value_keys = membership_probes
                    .into_iter()
                    .enumerate()
                    .map(|(index, probe)| {
                        (
                            probe,
                            BinaryOperator::Eq,
                            Column::from(right.schema().qualified_field(index)),
                        )
                    })
                    .collect::<Vec<_>>();
                // Even if the SQL predicate repeats the same equality in both
                // roles, a null-aware join needs the independent scope check.
                if nullable && value_keys.iter().any(|key| comparisons.contains(key)) {
                    return Ok(None);
                }
                comparisons.splice(0..0, value_keys);
                let right_alias = TableReference::bare(self.new_name("right"));
                let mut right_output = comparisons
                    .iter()
                    .enumerate()
                    .map(|(index, (_, _, column))| {
                        Expr::Column(column.clone()).alias(format!("key_{index}"))
                    })
                    .collect::<Vec<_>>();
                let mut filter_columns = BTreeMap::new();
                let mut residual = filters
                    .into_iter()
                    .map(|(expr, outer_references)| {
                        expr.transform_up(|expr| {
                            if let Expr::Column(column) = expr {
                                let output = filter_columns
                                    .entry(column.clone())
                                    .or_insert_with(|| {
                                        let name = self.new_name("filter_key");
                                        right_output
                                            .push(Expr::Column(column).alias(&name));
                                        Column::new(Some(right_alias.clone()), name)
                                    });
                                Ok(Transformed::yes(Expr::Column(output.clone())))
                            } else if let Some(reference) =
                                OuterReference::from_expr(&expr)
                            {
                                let column = outer_references
                                    .get(&reference.key())
                                    .and_then(|binding| bindings.get(binding))
                                    .ok_or_else(|| {
                                        internal_datafusion_err!(
                                            "top-down decorrelation lost binding for {}",
                                            reference.column
                                        )
                                    })?;
                                Ok(Transformed::yes(Expr::Column((*column).clone())))
                            } else {
                                Ok(Transformed::no(expr))
                            }
                        })
                        .data()
                    })
                    .collect::<Result<Vec<_>>>()?;
                let right = LogicalPlanBuilder::from(right)
                    .project(right_output)?
                    .alias(right_alias.clone())?
                    .build()?;
                let mut keys = Vec::new();
                for ((outer, op, _), inner) in
                    comparisons.into_iter().zip(right.schema().columns())
                {
                    if op == BinaryOperator::Eq {
                        keys.push((outer, inner));
                    } else {
                        residual.push(binary_expr(
                            Expr::Column(outer),
                            op,
                            Expr::Column(inner),
                        ));
                    }
                }
                let (left_keys, right_keys): (Vec<_>, Vec<_>) = keys.into_iter().unzip();
                let joined = LogicalPlanBuilder::from(left.clone())
                    .join_detailed_with_options(
                        right,
                        if mark.is_some() {
                            JoinType::LeftMark
                        } else {
                            JoinType::LeftAnti
                        },
                        (left_keys, right_keys),
                        conjunction(residual),
                        NullEquality::NullEqualsNothing,
                        nullable,
                    )?;
                let joined = if nullable {
                    let LogicalPlan::Join(join) = joined.build()? else {
                        unreachable!();
                    };
                    LogicalPlanBuilder::from(LogicalPlan::Join(
                        join.with_null_aware_value_keys(value_key_count),
                    ))
                } else {
                    joined
                };
                let plan = if let Some(mark) = mark {
                    project_mark(
                        joined,
                        left.schema().columns(),
                        right_alias,
                        mark.clone(),
                        nullable,
                    )?
                } else {
                    joined.build()?
                };
                Ok(Some(plan))
            }
            SimpleAttachment::Lateral(join) => {
                let (left_keys, right_keys): (Vec<_>, Vec<_>) = comparisons
                    .into_iter()
                    .map(|(left, _, right)| (left, right))
                    .unzip();
                let hidden = domain.into_iter().flat_map(Domain::columns);
                LogicalPlanBuilder::from(left.clone())
                    .join_detailed(
                        right,
                        join.join_type,
                        (left_keys, right_keys),
                        join.filter.clone(),
                        NullEquality::NullEqualsNothing,
                    )?
                    .project(
                        schema
                            .columns()
                            .into_iter()
                            .chain(hidden.cloned())
                            .map(Expr::Column),
                    )?
                    .build()
                    .map(Some)
            }
        }
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn pull_up_correlated_comparisons<'a>(
        &mut self,
        lowered: &'a LoweredPlan,
        allow_residual: bool,
    ) -> Result<Option<IndependentRight<'a>>> {
        let Operator {
            plan,
            inputs,
            outer_references,
            ..
        } = match &lowered.node {
            PlanNode::Ordinary(plan) if ordinary_input_is_total(plan)? => {
                return Ok(Some(IndependentRight {
                    plan: plan.clone(),
                    comparisons: vec![],
                    filters: vec![],
                }));
            }
            PlanNode::Operator(
                operator @ Operator {
                    evaluation_boundary: None,
                    ..
                },
            ) => operator,
            _ => return Ok(None),
        };
        if !matches!(
            plan,
            LogicalPlan::Projection(_)
                | LogicalPlan::Filter(_)
                | LogicalPlan::SubqueryAlias(_)
        ) {
            return Ok(None);
        }
        let [input] = inputs.as_slice() else {
            unreachable!("selection, projection and alias have one input");
        };
        let Some(IndependentRight {
            plan: input,
            mut comparisons,
            mut filters,
        }) = self.pull_up_correlated_comparisons(input, allow_residual)?
        else {
            return Ok(None);
        };
        // A row with no matching outer key can now be evaluated on the right.
        // Move the comparisons through operators whose remaining expressions are total.
        let result = match plan {
            LogicalPlan::Filter(filter) => {
                let mut residual = Vec::new();
                for part in split_conjunction(&filter.predicate) {
                    if let Some(comparison) = pull_up_correlated_comparison(
                        part,
                        input.schema(),
                        outer_references,
                    ) {
                        comparisons.push(comparison);
                    } else if total_filter(part, input.schema()) {
                        residual.push(part.clone());
                    } else if allow_residual
                        && part.contains_outer()
                        && !part.column_refs().is_empty()
                        && matches!(
                            part,
                            Expr::BinaryExpr(BinaryExpr { left, op, right })
                                if is_comparison(*op)
                                    && total_comparison(left, right, input.schema(), subquery_value)
                        )
                    {
                        filters.push((part.clone(), outer_references));
                    } else {
                        return Ok(None);
                    }
                }
                if let Some(predicate) = conjunction(residual) {
                    plan.with_new_exprs(vec![predicate], vec![input])?
                } else {
                    input
                }
            }
            LogicalPlan::Projection(projection) => {
                if !projection.expr.iter().all(|expr| {
                    total_operand(expr, projection.input.schema(), &total_value)
                }) {
                    return Ok(None);
                }
                let mut exprs = projection.expr.clone();
                let mut carry_column = |column: Column| {
                    if let Some(index) = projection.expr.iter().position(|expr| {
                        matches!(without_alias(expr), Expr::Column(existing) if existing == &column)
                    }) {
                        let (qualifier, field) = projection.schema.qualified_field(index);
                        Column::new(qualifier.cloned(), field.name())
                    } else {
                        let name = self.new_name("key");
                        exprs.push(Expr::Column(column).alias(&name));
                        Column::new_unqualified(name)
                    }
                };
                for PulledUpComparison { column, .. } in &mut comparisons {
                    *column = carry_column(column.clone());
                }
                for (expr, _) in &mut filters {
                    *expr = map_filter_columns(expr.clone(), &mut carry_column)?;
                }
                plan.with_new_exprs(exprs, vec![input])?
            }
            LogicalPlan::SubqueryAlias(alias) => {
                for PulledUpComparison { column, .. } in &mut comparisons {
                    column.relation = Some(alias.alias.clone());
                }
                for (expr, _) in &mut filters {
                    *expr = map_filter_columns(expr.clone(), |mut column| {
                        column.relation = Some(alias.alias.clone());
                        column
                    })?;
                }
                plan.with_new_exprs(vec![], vec![input])?
            }
            _ => unreachable!(),
        };
        Ok(Some(IndependentRight {
            plan: result,
            comparisons,
            filters,
        }))
    }
}

fn map_filter_columns(expr: Expr, mut map: impl FnMut(Column) -> Column) -> Result<Expr> {
    expr.transform_up(|expr| {
        Ok(match expr {
            Expr::Column(column) => Transformed::yes(Expr::Column(map(column))),
            expr => Transformed::no(expr),
        })
    })
    .data()
}

pub(super) fn is_binding_comparison(
    expr: &Expr,
    schema: &DFSchema,
    outer_references: &OuterReferences,
) -> bool {
    pull_up_correlated_comparison(expr, schema, outer_references).is_some()
}

fn pull_up_correlated_comparison(
    expr: &Expr,
    schema: &DFSchema,
    outer_references: &OuterReferences,
) -> Option<PulledUpComparison> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr else {
        return None;
    };
    if !is_comparison(*op) {
        return None;
    }
    let (inner, reference, op) = match (left.as_ref(), right.as_ref()) {
        (outer, Expr::Column(inner)) => (inner, OuterReference::from_expr(outer)?, *op),
        (Expr::Column(inner), outer) => {
            (inner, OuterReference::from_expr(outer)?, op.swap()?)
        }
        _ => return None,
    };
    let data_type = reference.field.data_type();
    if !supports_native_comparison(data_type)
        || (op == BinaryOperator::Eq && !can_hash(data_type))
        || schema.field_from_column(inner).ok()?.data_type() != data_type
    {
        return None;
    }
    Some(PulledUpComparison {
        binding: *outer_references.get(&reference.key())?,
        op,
        column: inner.clone(),
    })
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn supports_native_comparison(data_type: &DataType) -> bool {
    match data_type {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date32
        | DataType::Timestamp(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View => true,
        DataType::Dictionary(key, value) => {
            key.is_dictionary_key_type() && value.is_string()
        }
        DataType::List(element)
        | DataType::LargeList(element)
        | DataType::FixedSizeList(element, _) => {
            supports_native_comparison(element.data_type())
        }
        DataType::Struct(fields) => fields
            .iter()
            .all(|field| supports_native_comparison(field.data_type())),
        _ => false,
    }
}

fn is_comparison(op: BinaryOperator) -> bool {
    matches!(
        op,
        BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq
    )
}

fn ordinary_input_is_total(plan: &LogicalPlan) -> Result<bool> {
    Ok(!plan.exists(|node| {
        Ok(match node {
            LogicalPlan::TableScan(scan) => !scan.filters.is_empty(),
            LogicalPlan::EmptyRelation(_) | LogicalPlan::SubqueryAlias(_) => false,
            LogicalPlan::Values(values) => !values
                .values
                .iter()
                .flatten()
                .all(|expr| total_operand(expr, &values.schema, &total_value)),
            LogicalPlan::Projection(projection) => !projection
                .expr
                .iter()
                .all(|expr| total_operand(expr, projection.input.schema(), &total_value)),
            LogicalPlan::Filter(filter) => !split_conjunction(&filter.predicate)
                .into_iter()
                .all(|part| total_filter(part, filter.input.schema())),
            LogicalPlan::Sort(sort) => !total_sort(sort),
            _ => true,
        })
    })?)
}

pub(super) fn subquery_body_is_total(plan: &LogicalPlan) -> Result<bool> {
    let result = plan.apply_with_subqueries(|node| {
        let total = match node {
            LogicalPlan::TableScan(scan) => {
                scan.filters.is_empty() && scan.statistics_requests.is_empty()
            }
            LogicalPlan::EmptyRelation(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Subquery(_) => true,
            LogicalPlan::Extension(_) => {
                CorrelationScope::from_plan(node).is_some()
                    || SetOperation::from_plan(node).is_some()
            }
            LogicalPlan::Values(values) => {
                values.values.iter().flatten().all(total_value)
            }
            LogicalPlan::Projection(projection) => projection
                .expr
                .iter()
                .all(|expr| subquery_expr_is_total(expr, projection.input.schema())),
            LogicalPlan::Filter(filter) => {
                subquery_expr_is_total(&filter.predicate, filter.input.schema())
            }
            LogicalPlan::Sort(sort) => total_sort(sort),
            LogicalPlan::Join(join) => match join.join_type {
                JoinType::LeftSemi | JoinType::LeftAnti => {
                    let left = join.left.schema();
                    let right = join.right.schema();
                    !join.null_aware
                        && join.filter.is_none()
                        && join.on.iter().all(|(l, r)| {
                            subquery_operand_is_total(l, left)
                                && subquery_operand_is_total(r, right)
                                && l.get_type(left).is_ok_and(|data_type| {
                                    supports_null_equal_identity(&data_type)
                                        && r.get_type(right)
                                            .is_ok_and(|other| data_type == other)
                                })
                        })
                }
                JoinType::Inner => {
                    join.on.is_empty()
                        && join.filter.as_ref().is_none_or(|predicate| {
                            subquery_expr_is_total(predicate, &join.schema)
                        })
                }
                _ => false,
            },
            _ => false,
        };
        Ok(if total {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    Ok(result != TreeNodeRecursion::Stop)
}

pub(super) fn case_guard_is_total(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    // An EXISTS expression needs a separate proof about its body.
    Ok(subquery_expr_is_total(expr, schema)
        && !expr.exists(|expr| Ok(matches!(expr, Expr::Exists(_))))?)
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
pub(super) fn subquery_expr_is_total(expr: &Expr, schema: &DFSchema) -> bool {
    match without_alias(expr) {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => match op {
            BinaryOperator::And | BinaryOperator::Or => {
                subquery_expr_is_total(left, schema)
                    && subquery_expr_is_total(right, schema)
            }
            BinaryOperator::IsDistinctFrom | BinaryOperator::IsNotDistinctFrom => {
                total_comparison(left, right, schema, subquery_value)
            }
            BinaryOperator::Plus | BinaryOperator::Modulo => {
                subquery_operand_is_total(expr, schema)
            }
            _ => {
                is_comparison(*op)
                    && total_comparison(left, right, schema, subquery_value)
            }
        },
        // apply_with_subqueries also checks the body of each EXISTS.
        Expr::Exists(_) => true,
        Expr::Not(expr)
        | Expr::IsTrue(expr)
        | Expr::IsFalse(expr)
        | Expr::IsNotTrue(expr)
        | Expr::IsNotFalse(expr)
        | Expr::IsUnknown(expr)
        | Expr::IsNotUnknown(expr)
        | Expr::IsNull(expr)
        | Expr::IsNotNull(expr) => subquery_expr_is_total(expr, schema),
        Expr::Between(between) => {
            total_comparison(&between.expr, &between.low, schema, subquery_value)
                && total_comparison(&between.expr, &between.high, schema, subquery_value)
        }
        Expr::InList(list) => list
            .list
            .iter()
            .all(|value| total_comparison(&list.expr, value, schema, subquery_value)),
        expr => subquery_operand_is_total(expr, schema),
    }
}

pub(super) fn subquery_operand_is_total(expr: &Expr, schema: &DFSchema) -> bool {
    total_operand(expr, schema, &subquery_value)
}

fn subquery_value(expr: &Expr) -> bool {
    total_value(expr) || OuterReference::from_expr(without_alias(expr)).is_some()
}

fn total_value(expr: &Expr) -> bool {
    matches!(without_alias(expr), Expr::Column(_) | Expr::Literal(..))
}

fn without_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn total_filter(expr: &Expr, schema: &DFSchema) -> bool {
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            is_comparison(*op) && total_comparison(left, right, schema, total_value)
        }
        Expr::IsNull(expr) | Expr::IsNotNull(expr) => total_value(expr),
        _ => total_value(expr),
    }
}

fn total_sort(sort: &Sort) -> bool {
    sort.fetch.is_none() && sort_keys_are_total(sort)
}

pub(super) fn sort_keys_are_total(sort: &Sort) -> bool {
    sort.expr.iter().all(|order| {
        subquery_operand_is_total(&order.expr, sort.input.schema())
            && order
                .expr
                .get_type(sort.input.schema())
                .is_ok_and(|data_type| supports_native_comparison(&data_type))
    })
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn total_operand(
    expr: &Expr,
    schema: &DFSchema,
    total_value: &impl Fn(&Expr) -> bool,
) -> bool {
    if constant_value(expr).is_some() {
        return true;
    }
    match without_alias(expr) {
        Expr::Cast(cast) => {
            total_value(&cast.expr)
                && cast.expr.get_type(schema).is_ok_and(|source| {
                    is_injective_cast(&source, cast.field.data_type())
                        || matches!(
                            (source, cast.field.data_type()),
                            (
                                DataType::Int8
                                    | DataType::Int16
                                    | DataType::Int32
                                    | DataType::UInt8
                                    | DataType::UInt16
                                    | DataType::UInt32,
                                DataType::Float64
                            )
                        )
                })
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: BinaryOperator::Plus,
            right,
        }) => {
            // Ordinary integer SQL addition wraps on overflow. Moving a comparison
            // containing it must still evaluate that same addition on each pair.
            total_operand(left, schema, total_value)
                && total_operand(right, schema, total_value)
                && left.get_type(schema).is_ok_and(|data_type| {
                    data_type.is_integer()
                        && right.get_type(schema).is_ok_and(|right| right == data_type)
                })
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: BinaryOperator::Modulo,
            right,
        }) => {
            let Some(divisor) = constant_value(right) else {
                return false;
            };
            let data_type = divisor.data_type();
            // A positive divisor excludes division by zero and MIN % -1.
            total_value(left)
                && data_type.is_integer()
                && !divisor.is_null()
                && left.get_type(schema).is_ok_and(|ty| ty == data_type)
                && ScalarValue::new_zero(&data_type).is_ok_and(|zero| divisor > zero)
        }
        _ => total_value(expr),
    }
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn constant_value(expr: &Expr) -> Option<ScalarValue> {
    match without_alias(expr) {
        Expr::Literal(value, _) => Some(value.clone()),
        Expr::Cast(cast) => constant_value(&cast.expr)?
            .cast_to(cast.field.data_type())
            .ok(),
        Expr::ScalarFunction(access) => {
            let [Expr::ScalarFunction(constructor), keys @ ..] = access.args.as_slice()
            else {
                return None;
            };
            use datafusion_expr::Volatility;
            if constructor.func.signature().volatility != Volatility::Immutable
                || access.func.signature().volatility != Volatility::Immutable
            {
                return None;
            }
            let constructor_args = constructor
                .args
                .iter()
                .map(constant_value)
                .map(|value| value.map(Some))
                .collect::<Option<Vec<_>>>()?;
            let keys = keys
                .iter()
                .map(constant_value)
                .collect::<Option<Vec<_>>>()?;
            let mapping = constructor.func.struct_field_mapping(&constructor_args)?;
            if mapping.field_accessor != access.func
                || !mapping.fields.iter().any(|(path, _)| path == &keys)
            {
                return None;
            }
            // The accessor's own rewrite can prove a literal for this typed
            // constructor. Do not execute either function during this check.
            let simplified = access
                .func
                .simplify(
                    access.args.clone(),
                    &datafusion_expr::simplify::SimplifyContext::default(),
                )
                .ok()?;
            if let datafusion_expr::simplify::ExprSimplifyResult::Simplified(
                Expr::Literal(value, _),
            ) = simplified
            {
                Some(value)
            } else {
                None
            }
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => match op {
            BinaryOperator::Plus => constant_value(left)?
                .add_checked(constant_value(right)?)
                .ok(),
            BinaryOperator::Minus => constant_value(left)?
                .sub_checked(constant_value(right)?)
                .ok(),
            _ => None,
        },
        _ => None,
    }
}

fn total_comparison(
    left: &Expr,
    right: &Expr,
    schema: &DFSchema,
    total_value: impl Fn(&Expr) -> bool,
) -> bool {
    total_operand(left, schema, &total_value)
        && total_operand(right, schema, &total_value)
        && left.get_type(schema).is_ok_and(|data_type| {
            supports_native_comparison(&data_type)
                && right
                    .get_type(schema)
                    .is_ok_and(|right_type| data_type == right_type)
        })
}
