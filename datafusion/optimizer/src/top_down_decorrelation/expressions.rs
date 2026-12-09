// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Not;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field};
use datafusion_common::{
    Result, ScalarValue, not_impl_err, plan_err,
    tree_node::{Transformed, TreeNode, TreeNodeRecursion},
};
use datafusion_expr::{
    EmptyRelation, Expr, ExprSchemable, LogicalPlan, Operator as BinaryOperator,
    Subquery, binary_expr,
    expr::{BinaryExpr, Case, in_subquery_tuple_values},
    lit,
    logical_plan::check_subquery_expr,
    when,
};

use super::ctes::DependentBodyCheck;
use super::pull_up_correlated_predicates::{
    case_guard_is_total, subquery_body_is_total, subquery_operand_is_total,
};
use super::{
    Bindings, DependentConsumer, LoweredPlan, Lowerer, Operator, OuterReference,
    OuterReferences, PlanNode, ScalarCardinality, ScalarConsumer, Scope, SubqueryGuard,
    has_correlation, scalar, unpack_correlation_scope,
};

#[derive(Clone)]
pub(super) enum Demand {
    All,
    Selected(Expr),
    Unknown,
}

impl Demand {
    fn and(&self, predicate: Expr) -> Self {
        match self {
            Self::All => Self::Selected(predicate),
            Self::Selected(previous) => Self::Selected(previous.clone().and(predicate)),
            Self::Unknown => Self::Unknown,
        }
    }
}

pub(super) struct ExpressionInput<'a> {
    pub(super) plan: &'a LogicalPlan,
    pub(super) scope: &'a Scope,
    pub(super) inputs: &'a mut Vec<LoweredPlan>,
    pub(super) used_bindings: &'a mut Bindings,
    pub(super) outer_references: &'a mut OuterReferences,
}

impl Lowerer {
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    pub(super) fn lower_expression(
        &mut self,
        expr: Expr,
        demand: Demand,
        input: &mut ExpressionInput<'_>,
    ) -> Result<Expr> {
        if let Some(reference) = OuterReference::from_expr(&expr) {
            let (id, field) = self.resolve(&reference)?;
            input.used_bindings.insert(id, field);
            input.outer_references.insert(reference.key(), id);
            return Ok(expr);
        }
        if let Some(subquery) = expression_subquery(&expr) {
            return self.lower_subquery_expression(&expr, subquery, demand, input);
        }

        if !matches!(demand, Demand::Unknown)
            && matches!(
                input.plan,
                LogicalPlan::Filter(_) | LogicalPlan::Projection(_)
            )
        {
            match &expr {
                Expr::Case(_) if self.has_observable_subquery(&expr)? => {
                    let Expr::Case(case) = expr else {
                        unreachable!()
                    };
                    return self.lower_case(case, demand, input);
                }
                Expr::BinaryExpr(BinaryExpr {
                    op: BinaryOperator::And | BinaryOperator::Or,
                    ..
                }) => {
                    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr else {
                        unreachable!()
                    };
                    let left = self.lower_expression(*left, demand.clone(), input)?;
                    if !self.has_observable_subquery(&right)? {
                        let right =
                            self.lower_expression(*right, Demand::Unknown, input)?;
                        return Ok(binary_expr(left, op, right));
                    }
                    let left = self.save_expression(left, &demand, input)?;
                    let selected = if op == BinaryOperator::And {
                        left.clone().is_not_false()
                    } else {
                        left.clone().is_not_true()
                    };
                    let right =
                        self.lower_expression(*right, demand.and(selected), input)?;
                    return Ok(binary_expr(left, op, right));
                }
                _ => {}
            }
        }

        let child_demand = if expr.short_circuits()
            || matches!(expr, Expr::Between(_) | Expr::InList(_) | Expr::Lambda(_))
        {
            Demand::Unknown
        } else {
            demand
        };
        Ok(expr
            .map_children(|child| {
                self.lower_expression(child, child_demand.clone(), input)
                    .map(Transformed::yes)
            })?
            .data)
    }

    fn is_aggregate_quantifier(&self, expr: &Expr) -> bool {
        self.aggregate_subquery_input
            && matches!(expr, Expr::InSubquery(_) | Expr::SetComparison(_))
    }
    fn has_observable_subquery(&self, expr: &Expr) -> Result<bool> {
        expr.exists(|expr| {
            let Some(subquery) = expression_subquery(expr) else {
                return Ok(false);
            };
            if self.is_aggregate_quantifier(expr) {
                return Ok(true);
            }
            if matches!(expr, Expr::Exists(_))
                && subquery_body_is_total(&subquery.subquery)?
            {
                return Ok(false);
            }
            Ok(!subquery.outer_ref_columns.is_empty()
                || has_correlation(&subquery.subquery)?)
        })
    }

    fn lower_case(
        &mut self,
        mut case: Case,
        mut remaining: Demand,
        input: &mut ExpressionInput<'_>,
    ) -> Result<Expr> {
        let base = case
            .expr
            .take()
            .map(|base| {
                let base = self.lower_expression(*base, remaining.clone(), input)?;
                self.save_expression(base, &remaining, input)
            })
            .transpose()?;
        for (condition, result) in &mut case.when_then_expr {
            let original = std::mem::take(condition.as_mut());
            let condition_demand = match &base {
                Some(base) => remaining.and(base.clone().is_not_null()),
                None => remaining.clone(),
            };
            let lowered =
                self.lower_expression(original.clone(), condition_demand.clone(), input)?;
            let schema = input.inputs[0].schema();
            let condition_is_total =
                base.is_none() && case_guard_is_total(&lowered, schema)?;
            let lowered = if condition_is_total
                && !when(lowered.clone(), lit(ScalarValue::Boolean(None)))
                    .otherwise(lit(false))?
                    .nullable(schema)?
            {
                lit(false)
            } else {
                lowered
            };
            let saved = self.save_expression(lowered, &condition_demand, input)?;
            let matches = match &base {
                Some(base) => base.clone().eq(saved.clone()),
                None => saved.clone(),
            };
            let branch = remaining.and(matches.clone());
            remaining = remaining.and(matches.is_not_true());
            // Keep CASE's inference that a nullable value can become non-null in
            // an arm whose total predicate checks that value, such as x IS NOT NULL.
            **condition = if condition_is_total
                && !matches!(saved, Expr::Literal(..))
                && !self.has_observable_subquery(result)?
                && !Expr::Case(Case::new(
                    None,
                    vec![(Box::new(original.clone()), result.clone())],
                    Some(Box::new(lit(false))),
                ))
                .nullable(input.inputs[0].schema())?
                && result.nullable(input.inputs[0].schema())?
            {
                original
            } else {
                saved
            };
            **result =
                self.lower_expression(std::mem::take(result.as_mut()), branch, input)?;
        }
        case.expr = base.map(Box::new);
        case.else_expr = case
            .else_expr
            .map(|expr| self.lower_expression(*expr, remaining, input).map(Box::new))
            .transpose()?;
        Ok(Expr::Case(case))
    }

    fn save_expression(
        &mut self,
        expr: Expr,
        demand: &Demand,
        input: &mut ExpressionInput<'_>,
    ) -> Result<Expr> {
        if matches!(expr, Expr::Column(_) | Expr::Literal(..)) {
            return Ok(expr);
        }
        let outer = input.inputs.remove(0);
        let column = self.new_result_column(outer.schema(), "condition");
        let value = match demand {
            Demand::Selected(predicate) => {
                let null = ScalarValue::try_from(&expr.get_type(outer.schema())?)?;
                when(predicate.clone(), expr).otherwise(lit(null))?
            }
            _ => expr,
        };
        let (captures, outer_references) = self.expression_bindings(&value)?;
        let field = value.to_field(outer.schema())?.1.as_ref().clone();
        let schema = outer.with_outputs([field.with_name(&column.name)])?;
        let expressions = outer
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .chain([value.alias(&column.name)])
            .collect();
        let original = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(outer.schema().clone()),
        });
        let plan = datafusion_expr::Projection::try_new_with_schema(
            expressions,
            Arc::new(original),
            schema,
        )?;
        let mut free_bindings = outer.free_bindings.clone();
        free_bindings.extend(captures);
        let reads_work_table = outer.reads_work_table;
        input.inputs.push(LoweredPlan {
            node: PlanNode::Operator(Operator {
                plan: LogicalPlan::Projection(plan),
                inputs: vec![outer],
                outer_references,
                evaluation_boundary: None,
            }),
            free_bindings,
            reads_work_table,
        });
        Ok(Expr::Column(column))
    }

    fn lower_subquery_expression(
        &mut self,
        expr: &Expr,
        subquery: &Subquery,
        demand: Demand,
        input: &mut ExpressionInput<'_>,
    ) -> Result<Expr> {
        // A subquery summary can omit references made in nested expressions.
        let (body, annotation) = unpack_correlation_scope(&subquery.subquery);
        self.outer_scopes.push(Scope {
            supplied_frame: annotation.map(super::supplied_frame),
            ..input.scope.clone()
        });
        let inner = self.plan(body);
        self.outer_scopes.pop();
        let mut inner = inner?;
        if inner.is_ordinary_except_set_operations()
            && !self.is_aggregate_quantifier(expr)
        {
            if !subquery.outer_ref_columns.is_empty() {
                return plan_err!(
                    "{} has an outer reference summary but an independent body",
                    expr.variant_name()
                );
            }
            // Marked set operations still need relational lowering. Independence
            // leaves the expression consumer responsible for executing its body.
            self.has_independent_expression_sets |= !inner.is_ordinary();
            // Ordinary quantified predicates can still contain a correlated probe.
            return Ok(expr
                .clone()
                .map_children(|child| {
                    self.lower_expression(child, demand.clone(), input)
                        .map(Transformed::yes)
                })?
                .data);
        }

        let consumer = match expr {
            Expr::Exists(_) => "EXISTS",
            Expr::ScalarSubquery(_) => "scalar subquery",
            Expr::InSubquery(_) | Expr::SetComparison(_) => "quantified comparison",
            _ => unreachable!("validated subquery expression"),
        };
        if !matches!(
            input.plan,
            LogicalPlan::Filter(_) | LogicalPlan::Projection(_)
        ) {
            return not_impl_err!(
                "top-down decorrelation of {consumer} in {}",
                input.plan.display()
            );
        }
        let outer = input.inputs.remove(0);
        let body_is_total =
            matches!(demand, Demand::All) || subquery_body_is_total(body)?;
        let probes = comparison_probes(expr, &subquery.subquery)?;
        if let Some(probes) = &probes
            && probes.len() != inner.schema().fields().len()
        {
            check_subquery_expr(input.plan, &subquery.subquery, expr).map_err(
                |error| error.context("Invalid (non-executable) plan after Analyzer"),
            )?;
            return plan_err!(
                "Quantified subquery must return one column for each probe"
            );
        }
        let probe_is_total = probes.as_ref().is_none_or(|probes| {
            probes
                .iter()
                .zip(inner.schema().fields())
                .all(|(probe, field)| {
                    subquery_operand_is_total(probe, outer.schema())
                        && probe
                            .get_type(outer.schema())
                            .is_ok_and(|ty| field.data_type() == &ty)
                })
        });
        let check = if matches!(demand, Demand::Selected(_))
            && !matches!(expr, Expr::Exists(_))
            && !inner.free_bindings.is_empty()
        {
            DependentBodyCheck::TerminalProjection
        } else {
            DependentBodyCheck::Deterministic
        };
        let volatile_projection = self.check_dependent_body(body, consumer, check)?;
        let eager = body_is_total
            && probe_is_total
            && !matches!(expr, Expr::ScalarSubquery(_))
            && !volatile_projection;
        let predicate = match demand {
            Demand::All => None,
            Demand::Unknown if eager => None,
            Demand::Selected(_) if eager => None,
            Demand::Selected(predicate) if volatile_projection => {
                if !inner.protect_volatile_projection()? {
                    return not_impl_err!(
                        "top-down decorrelation of a volatile {consumer} subquery without a protected projection"
                    );
                }
                Some(predicate)
            }
            Demand::Selected(predicate)
                if body_is_total
                    || (!inner.free_bindings.is_empty()
                        && inner.protect_fallible_evaluation()?) =>
            {
                Some(predicate)
            }
            _ => {
                return not_impl_err!(
                    "top-down decorrelation of a conditionally evaluated {consumer}"
                );
            }
        };
        let (dependent_consumer, replacement, output, mut free_bindings) = match expr {
            Expr::Exists(exists) => {
                let column = self.new_result_column(outer.schema(), "exists");
                let field = Field::new(&column.name, DataType::Boolean, false);
                let value = Expr::Column(column.clone());
                (
                    DependentConsumer::Exists(column),
                    if exists.negated { value.not() } else { value },
                    Some(field),
                    Bindings::new(),
                )
            }
            Expr::InSubquery(_) | Expr::SetComparison(_) => {
                let anti_filter = matches!(expr, Expr::InSubquery(subquery) if subquery.negated)
                    && matches!(input.plan, LogicalPlan::Filter(filter) if &filter.predicate == expr);
                self.quantified_comparison(
                    expr,
                    &outer,
                    &inner,
                    probes.expect("quantified expression has probes"),
                    anti_filter,
                )?
            }
            Expr::ScalarSubquery(_) => {
                if subquery.subquery.schema().fields().len() != 1 {
                    return plan_err!("Scalar subquery must return exactly one column");
                }
                let (_, field) = expr.to_field(outer.schema())?;
                let output = self.new_result_column(outer.schema(), "scalar");
                let mut output_field = field.as_ref().clone().with_name(&output.name);
                let value = Expr::Column(output.clone());
                let cardinality = ScalarCardinality::for_plan(body);
                // A guarded attachment needs an explicit unique join key
                // so an unused CASE can discard the entire dependent join.
                let summarize = matches!(cardinality, ScalarCardinality::MayReturnMany)
                    || predicate.is_some();
                let replacement = if summarize {
                    output_field = output_field
                        .with_data_type(scalar::summary_type(field.data_type()))
                        .with_nullable(true);
                    scalar::checked_value(value, field)
                } else {
                    value
                };
                (
                    DependentConsumer::Scalar(ScalarConsumer {
                        output,
                        cardinality,
                        summarize,
                    }),
                    replacement,
                    Some(output_field),
                    Bindings::new(),
                )
            }
            _ => unreachable!("validated subquery expression"),
        };
        let mut fields = output.into_iter().collect::<Vec<_>>();
        let guard = if let Some(predicate) = predicate {
            let column = self.new_result_column(outer.schema(), "guard");
            let (_, field) = predicate.to_field(outer.schema())?;
            fields.insert(0, field.as_ref().clone().with_name(&column.name));
            let (bindings, outer_references) = self.expression_bindings(&predicate)?;
            free_bindings.extend(bindings);
            Some(Box::new(SubqueryGuard {
                predicate,
                column,
                outer_references,
                per_occurrence: volatile_projection,
            }))
        } else {
            None
        };
        let schema = outer.with_outputs(fields)?;
        input.inputs.push(LoweredPlan::dependent_join(
            outer,
            inner,
            input.scope.id,
            dependent_consumer,
            guard,
            schema,
            free_bindings,
        ));
        Ok(replacement)
    }

    fn expression_bindings(&self, expr: &Expr) -> Result<(Bindings, OuterReferences)> {
        let mut bindings = Bindings::new();
        let mut references = OuterReferences::new();
        expr.apply(|expr| {
            if let Some(reference) = OuterReference::from_expr(expr) {
                let (id, field) = self.resolve(&reference)?;
                bindings.insert(id, field);
                references.insert(reference.key(), id);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok((bindings, references))
    }
}

fn expression_subquery(expr: &Expr) -> Option<&Subquery> {
    match expr {
        Expr::Exists(exists) => Some(&exists.subquery),
        Expr::InSubquery(predicate) => Some(&predicate.subquery),
        Expr::SetComparison(comparison) => Some(&comparison.subquery),
        Expr::ScalarSubquery(subquery) => Some(subquery),
        _ => None,
    }
}

fn comparison_probes(expr: &Expr, subquery: &LogicalPlan) -> Result<Option<Vec<Expr>>> {
    Ok(match expr {
        Expr::InSubquery(predicate) => Some(
            in_subquery_tuple_values(&predicate.expr, subquery)?
                .map(|values| values.into_owned())
                .unwrap_or_else(|| vec![predicate.expr.as_ref().clone()]),
        ),
        Expr::SetComparison(comparison) => Some(vec![comparison.expr.as_ref().clone()]),
        _ => None,
    })
}
