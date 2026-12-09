// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::{Result, tree_node::TreeNode};
use datafusion_expr::logical_plan::{FetchType, SkipType};
use datafusion_expr::utils::{conjunction, split_conjunction, split_conjunction_owned};
use datafusion_expr::{Expr, LogicalPlan, LogicalPlanBuilder, MaterializedCteBuilder};

use super::pull_up_correlated_predicates::{
    is_binding_comparison, sort_keys_are_total, subquery_body_is_total,
    subquery_expr_is_total,
};
use super::{LoweredPlan, PlanNode, Rewriter};

#[derive(Debug, Clone, Copy)]
pub(super) enum EvaluationBoundary {
    ProjectionInput,
    FilterResidual { total_prefix: usize },
}

impl LoweredPlan {
    pub(super) fn protect_volatile_projection(&mut self) -> Result<bool> {
        let PlanNode::Operator(operator) = &mut self.node else {
            return Ok(false);
        };
        let (LogicalPlan::Projection(projection), [input]) =
            (&operator.plan, operator.inputs.as_mut_slice())
        else {
            return Ok(false);
        };
        for expr in &projection.expr {
            if !supports_protected_expression(expr, true)? {
                return Ok(false);
            }
        }
        if input.protect_after_binding_filter()? != Some(true) {
            return Ok(false);
        }
        operator.evaluation_boundary = Some(EvaluationBoundary::ProjectionInput);
        Ok(true)
    }

    pub(super) fn protect_fallible_evaluation(&mut self) -> Result<bool> {
        Ok(self.protect_after_binding_filter()?.is_some())
    }

    // Some(matched) means this entire path is supported, and records whether a
    // total binding predicate below this point has restricted its input.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn protect_after_binding_filter(&mut self) -> Result<Option<bool>> {
        let operator = match &mut self.node {
            PlanNode::Ordinary(plan) => {
                return Ok(subquery_body_is_total(plan)?.then_some(false));
            }
            PlanNode::Operator(operator) => operator,
            _ => return Ok(None),
        };
        let [input] = operator.inputs.as_mut_slice() else {
            return Ok(None);
        };
        let Some(mut matched) = input.protect_after_binding_filter()? else {
            return Ok(None);
        };
        match &operator.plan {
            LogicalPlan::Filter(filter) => {
                let conjuncts = split_conjunction(&filter.predicate);
                let mut total_prefix = 0;
                for (index, conjunct) in conjuncts.iter().enumerate() {
                    if !supports_protected_expression(conjunct, false)? {
                        return Ok(None);
                    }
                    if subquery_expr_is_total(conjunct, filter.input.schema()) {
                        if index != total_prefix {
                            return Ok(None);
                        }
                        total_prefix += 1;
                        matched |= is_binding_comparison(
                            conjunct,
                            filter.input.schema(),
                            &operator.outer_references,
                        );
                    }
                }
                if total_prefix < conjuncts.len() {
                    if !matched {
                        return Ok(None);
                    }
                    operator.evaluation_boundary =
                        Some(EvaluationBoundary::FilterResidual { total_prefix });
                }
            }
            LogicalPlan::Projection(projection) => {
                for expr in &projection.expr {
                    if !supports_protected_expression(expr, false)? {
                        return Ok(None);
                    }
                    if !subquery_expr_is_total(expr, projection.input.schema()) {
                        if !matched {
                            return Ok(None);
                        }
                        operator.evaluation_boundary =
                            Some(EvaluationBoundary::ProjectionInput);
                    }
                }
            }
            LogicalPlan::Aggregate(aggregate) => {
                let schema = aggregate.input.schema();
                if aggregate
                    .group_expr
                    .iter()
                    .any(|expr| !subquery_expr_is_total(expr, schema))
                    || aggregate
                        .aggr_expr
                        .iter()
                        .any(|expr| !aggregate_arguments_are_total(expr, schema))
                {
                    return Ok(None);
                }
                // This aggregate is in the dependent operator tree. Its
                // transfer groups by the demanded keys even for empty input.
                matched = true;
            }
            LogicalPlan::SubqueryAlias(_) => {}
            LogicalPlan::Sort(sort) if sort_keys_are_total(sort) => {}
            LogicalPlan::Limit(limit)
                if matches!(limit.get_skip_type(), Ok(SkipType::Literal(_)))
                    && matches!(limit.get_fetch_type(), Ok(FetchType::Literal(_))) => {}
            _ => return Ok(None),
        }
        Ok(Some(matched))
    }
}

fn supports_protected_expression(expr: &Expr, allow_scalar_calls: bool) -> Result<bool> {
    Ok(!expr.exists(|part| {
        if allow_scalar_calls && matches!(part, Expr::ScalarFunction(_)) {
            return Ok(false);
        }
        Ok(!matches!(
            part,
            Expr::Alias(_)
                | Expr::Column(_)
                | Expr::OuterReferenceColumn(..)
                | Expr::BoundOuterReferenceColumn(_)
                | Expr::Literal(..)
                | Expr::BinaryExpr(_)
                | Expr::Cast(_)
                | Expr::TryCast(_)
                | Expr::Case(_)
                | Expr::Negative(_)
                | Expr::Not(_)
                | Expr::IsNull(_)
                | Expr::IsNotNull(_)
                | Expr::IsTrue(_)
                | Expr::IsFalse(_)
                | Expr::IsNotTrue(_)
                | Expr::IsNotFalse(_)
                | Expr::IsUnknown(_)
                | Expr::IsNotUnknown(_)
                | Expr::Between(_)
                | Expr::InList(_)
        ))
    })?)
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn aggregate_arguments_are_total(
    expr: &Expr,
    schema: &datafusion_common::DFSchema,
) -> bool {
    match expr {
        Expr::Alias(alias) => aggregate_arguments_are_total(&alias.expr, schema),
        Expr::AggregateFunction(function) => function
            .params
            .args
            .iter()
            .chain(function.params.filter.iter().map(Box::as_ref))
            .chain(function.params.order_by.iter().map(|sort| &sort.expr))
            .all(|expr| subquery_expr_is_total(expr, schema)),
        _ => false,
    }
}

impl Rewriter {
    pub(super) fn materialize_matched_rows(
        &mut self,
        boundary: EvaluationBoundary,
        inputs: &mut Vec<LogicalPlan>,
        expressions: &mut [Expr],
    ) -> Result<MaterializedCteBuilder> {
        let mut input = inputs.pop().expect("protected operator has one input");
        if let EvaluationBoundary::FilterResidual { total_prefix } = boundary {
            let mut conjuncts =
                split_conjunction_owned(std::mem::take(&mut expressions[0]));
            let residual = conjuncts.split_off(total_prefix);
            if let Some(prefix) = conjunction(conjuncts) {
                input = LogicalPlanBuilder::from(input).filter(prefix)?.build()?;
            }
            expressions[0] =
                conjunction(residual).expect("protected filter has a residual");
        }
        // A plain filter or projection can move below the binding join. The
        // scan is the first input on which every row has matched the binding.
        let matched = MaterializedCteBuilder::new(self.new_name("matched"), input);
        inputs.push(matched.scan().into());
        Ok(matched)
    }
}
