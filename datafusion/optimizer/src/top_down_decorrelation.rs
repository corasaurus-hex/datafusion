// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod ctes;
mod grouping_sets;
mod ordered;
mod protected_evaluation;
mod pull_up_correlated_predicates;
mod quantified;
mod scalar;
mod sets;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Not;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, FieldRef, Metadata};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, NullEquality, Result, ScalarValue, TableReference,
    internal_datafusion_err, internal_err, not_impl_err, plan_err,
};
use datafusion_expr::{
    Aggregate, AsOfJoin, BindingFrameId, CorrelationScope, Distinct, Expr, ExprSchemable,
    Join, JoinConstraint, JoinType, LogicalPlan, LogicalPlanBuilder,
    MaterializedCteBuilder, MaterializedCteId, MaterializedCtePlan, MaterializedCteScan,
    Operator as BinaryOperator, OuterBinding, Subquery, SubqueryAlias, TableScan,
    binary_expr, case, expr::Case, expr::SetQuantifier, expr_rewriter::NamePreserver,
    lit, logical_plan::FetchType, utils::grouping_set_to_exprlist, when,
};

use crate::analyzer::AnalyzerRule;
use protected_evaluation::EvaluationBoundary;

#[derive(Debug)]
pub(crate) struct DecorrelateSubqueries;

impl AnalyzerRule for DecorrelateSubqueries {
    fn analyze(&self, plan: LogicalPlan, _: &ConfigOptions) -> Result<LogicalPlan> {
        let lowered = lower(&plan)?;
        if !lowered.free_bindings.is_empty() {
            return internal_err!("top-down decorrelation found unbound root bindings");
        }
        let rewritten = Rewriter::new(&plan)?.rewrite(lowered, None)?;
        if has_correlation(&rewritten)?
            || !rewritten.schema().iter().eq(plan.schema().iter())
        {
            return internal_err!(
                "top-down decorrelation changed the root schema or left outer references"
            );
        }
        Ok(rewritten)
    }

    fn name(&self) -> &str {
        "decorrelate_subqueries"
    }
}

pub(crate) fn has_correlation(plan: &LogicalPlan) -> Result<bool> {
    Ok(plan.apply_with_subqueries(|plan| {
        if matches!(plan, LogicalPlan::Subquery(subquery) if !subquery.outer_ref_columns.is_empty())
            || plan.contains_outer_reference()
            || CorrelationScope::from_plan(plan).is_some()
        {
            Ok(TreeNodeRecursion::Stop)
        } else {
            Ok(TreeNodeRecursion::Continue)
        }
    })? == TreeNodeRecursion::Stop)
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ScopeId(usize);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct BindingId {
    scope: ScopeId,
    slot: usize,
}

type Bindings = BTreeMap<BindingId, FieldRef>;
type OuterReferences = BTreeMap<ReferenceKey, BindingId>;

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ReferenceKey {
    Unbound(Column),
    Bound(OuterBinding),
}

struct OuterReference<'a> {
    field: &'a FieldRef,
    column: &'a Column,
    binding: Option<OuterBinding>,
}

impl<'a> OuterReference<'a> {
    fn from_expr(expr: &'a Expr) -> Option<Self> {
        let (field, column, binding) = match expr {
            Expr::OuterReferenceColumn(field, column) => (field, column, None),
            Expr::BoundOuterReferenceColumn(reference) => {
                (&reference.field, &reference.column, Some(reference.binding))
            }
            _ => return None,
        };
        Some(Self {
            field,
            column,
            binding,
        })
    }

    fn key(&self) -> ReferenceKey {
        match self.binding {
            Some(binding) => ReferenceKey::Bound(binding),
            None => ReferenceKey::Unbound(self.column.clone()),
        }
    }
}

#[derive(Debug)]
struct LoweredPlan {
    node: PlanNode,
    free_bindings: Bindings,
    reads_work_table: bool,
}

#[derive(Debug)]
enum PlanNode {
    Ordinary(LogicalPlan),
    Operator(Operator),
    WorkTable(TableScan),
    MaterializedScan(MaterializedCteScan),
    DependentJoin(DependentJoin),
}

#[derive(Debug)]
struct Operator {
    // Holds the analyzed output schema and prepared expressions. The lowered
    // inputs below replace the original inputs stored in the logical node.
    plan: LogicalPlan,
    inputs: Vec<LoweredPlan>,
    outer_references: OuterReferences,
    evaluation_boundary: Option<EvaluationBoundary>,
}

#[derive(Debug)]
struct DependentJoin {
    outer: Box<LoweredPlan>,
    subquery: Box<LoweredPlan>,
    scope: ScopeId,
    consumer: DependentConsumer,
    guard: Option<Box<SubqueryGuard>>,
    schema: DFSchemaRef,
}

#[derive(Debug)]
enum DependentConsumer {
    Exists(Column),
    Quantified(Box<QuantifiedComparison>),
    Scalar(ScalarConsumer),
    Lateral {
        join: Box<Join>,
        outer_references: OuterReferences,
    },
}

#[derive(Debug)]
struct ScalarConsumer {
    output: Column,
    cardinality: ScalarCardinality,
    summarize: bool,
}

#[derive(Debug)]
struct SubqueryGuard {
    predicate: Expr,
    column: Column,
    outer_references: OuterReferences,
}

#[derive(Debug)]
struct QuantifiedComparison {
    probe: Expr,
    outer_references: OuterReferences,
    op: BinaryOperator,
    quantifier: SetQuantifier,
    output: Column,
    nullable: bool,
}

#[derive(Clone, Copy, Debug)]
enum ScalarCardinality {
    ExactlyOne,
    AtMostOne,
    MayReturnMany,
}

impl ScalarCardinality {
    fn for_plan(plan: &LogicalPlan) -> Self {
        let mut source = plan;
        loop {
            source = match source {
                LogicalPlan::Projection(projection) => projection.input.as_ref(),
                LogicalPlan::Filter(filter) => filter.input.as_ref(),
                LogicalPlan::SubqueryAlias(alias) => alias.input.as_ref(),
                _ => break,
            };
        }
        if matches!(source, LogicalPlan::Limit(limit)
            if matches!(limit.get_fetch_type(), Ok(FetchType::Literal(Some(0 | 1)))))
            || matches!(source, LogicalPlan::Sort(sort) if matches!(sort.fetch, Some(0 | 1)))
        {
            return Self::AtMostOne;
        }

        // Only use a bound from operators whose transfer preserves it per
        // binding. In particular, a global aggregate retains its empty group.
        let preserves_bound = match source {
            LogicalPlan::Aggregate(aggregate) => aggregate
                .group_expr
                .iter()
                .all(|expr| matches!(expr, Expr::Literal(..))),
            LogicalPlan::EmptyRelation(_) | LogicalPlan::Values(_) => true,
            _ => false,
        };
        if preserves_bound && source.max_rows().is_some_and(|max| max <= 1) {
            if plan.min_rows() == 1 {
                Self::ExactlyOne
            } else {
                Self::AtMostOne
            }
        } else {
            Self::MayReturnMany
        }
    }
}

impl LoweredPlan {
    fn schema(&self) -> &DFSchema {
        match &self.node {
            PlanNode::Ordinary(plan) | PlanNode::Operator(Operator { plan, .. }) => {
                plan.schema()
            }
            PlanNode::DependentJoin(join) => &join.schema,
            PlanNode::WorkTable(scan) => &scan.projected_schema,
            PlanNode::MaterializedScan(scan) => scan.schema(),
        }
    }

    fn is_ordinary(&self) -> bool {
        matches!(self.node, PlanNode::Ordinary(_))
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn is_ordinary_except_work_table(&self) -> bool {
        match &self.node {
            PlanNode::WorkTable(_) | PlanNode::Ordinary(_) => true,
            PlanNode::Operator(operator) => {
                self.free_bindings.is_empty()
                    && operator
                        .inputs
                        .iter()
                        .all(Self::is_ordinary_except_work_table)
            }
            _ => false,
        }
    }

    fn with_outputs(
        &self,
        fields: impl IntoIterator<Item = Field>,
    ) -> Result<DFSchemaRef> {
        let output = DFSchema::new_with_metadata(
            fields
                .into_iter()
                .map(|field| (None, Arc::new(field)))
                .collect(),
            Metadata::new(),
        )?;
        Ok(Arc::new(self.schema().join(&output)?))
    }

    fn dependent_join(
        outer: Self,
        subquery: Self,
        scope: ScopeId,
        consumer: DependentConsumer,
        guard: Option<Box<SubqueryGuard>>,
        schema: DFSchemaRef,
        mut free_bindings: Bindings,
    ) -> Self {
        free_bindings.extend(outer.free_bindings.clone());
        for (&id, field) in &subquery.free_bindings {
            if id.scope != scope {
                free_bindings.insert(id, Arc::clone(field));
            }
        }
        Self {
            reads_work_table: outer.reads_work_table || subquery.reads_work_table,
            node: PlanNode::DependentJoin(DependentJoin {
                outer: Box::new(outer),
                subquery: Box::new(subquery),
                scope,
                consumer,
                guard,
                schema,
            }),
            free_bindings,
        }
    }
}

#[derive(Clone)]
struct Scope {
    id: ScopeId,
    schemas: Vec<DFSchemaRef>,
    pre_grouping_schemas: Vec<Option<DFSchemaRef>>,
    supplied_frame: Option<(BindingFrameId, DFSchemaRef)>,
}

fn supplied_frame(annotation: &CorrelationScope) -> (BindingFrameId, DFSchemaRef) {
    (annotation.id, Arc::clone(&annotation.original_schema))
}

#[derive(Default)]
struct Lowerer {
    outer_scopes: Vec<Scope>,
    next_scope: usize,
    next_result: usize,
    materialized_ctes: BTreeMap<MaterializedCteId, ctes::CteDefinition>,
}

fn lower(plan: &LogicalPlan) -> Result<LoweredPlan> {
    Lowerer::default().plan(plan)
}

impl Lowerer {
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn plan(&mut self, plan: &LogicalPlan) -> Result<LoweredPlan> {
        if matches!(plan, LogicalPlan::Subquery(_)) {
            return not_impl_err!(
                "top-down decorrelation of a lateral subquery outside a join's right input"
            );
        }

        if CorrelationScope::from_plan(plan).is_some() {
            return internal_err!("correlation scope is outside its subquery body");
        }

        if let LogicalPlan::TableScan(scan) = plan
            && scan.source.cte_work_table_name().is_some()
        {
            return Ok(LoweredPlan {
                node: PlanNode::WorkTable(scan.clone()),
                free_bindings: Bindings::new(),
                reads_work_table: true,
            });
        }
        if let LogicalPlan::MaterializedCte(cte) = plan {
            return self.lower_materialized_cte(plan, cte);
        }

        let logical_inputs = plan.inputs();
        let lateral = match plan {
            LogicalPlan::Join(join) => lateral_body(&join.right),
            _ => None,
        };
        let scope = Scope {
            id: ScopeId(self.next_scope),
            schemas: logical_inputs
                .iter()
                .map(|input| Arc::clone(input.schema()))
                .collect(),
            pre_grouping_schemas: logical_inputs
                .iter()
                .map(|input| pre_grouping_schema(input).cloned())
                .collect(),
            supplied_frame: None,
        };
        self.next_scope += 1;

        let mut inputs = Vec::with_capacity(logical_inputs.len());
        for (index, input) in logical_inputs.into_iter().enumerate() {
            if let Some((body, annotation)) = &lateral
                && index == 1
            {
                self.outer_scopes.push(Scope {
                    id: scope.id,
                    schemas: vec![Arc::clone(&scope.schemas[0])],
                    pre_grouping_schemas: vec![scope.pre_grouping_schemas[0].clone()],
                    supplied_frame: annotation.map(supplied_frame),
                });
                let right = self.plan(body);
                self.outer_scopes.pop();
                inputs.push(right?);
            } else {
                inputs.push(self.plan(input)?);
            }
        }

        let mut used_bindings = Bindings::new();
        let mut outer_references = BTreeMap::new();
        let mut lower_expression = |expr: Expr| {
            transform_with_condition(expr, false, &mut |expr, conditional| {
                if let Some(reference) = OuterReference::from_expr(&expr) {
                    let (id, owner_field) = self.resolve(&reference)?;
                    used_bindings.insert(id, owner_field);
                    outer_references.insert(reference.key(), id);
                    return Ok(Transformed::no(expr));
                }
                let guarded_arm = if conditional {
                    None
                } else {
                    guarded_subquery_arm(&expr)
                };
                // A total EXISTS can still use the direct mark-join path.
                if let Some((_, Expr::Exists(exists))) = guarded_arm
                    && pull_up_correlated_predicates::subquery_body_is_total(
                        &exists.subquery.subquery,
                    )?
                {
                    return Ok(Transformed::no(expr));
                }
                let subquery_expr = guarded_arm.map_or(&expr, |(_, scalar)| scalar);
                let subquery = match subquery_expr {
                    Expr::Exists(exists) => &exists.subquery,
                    Expr::InSubquery(in_subquery) => &in_subquery.subquery,
                    Expr::SetComparison(set_comparison) => &set_comparison.subquery,
                    Expr::ScalarSubquery(subquery) => subquery,
                    _ => return Ok(Transformed::no(expr)),
                };
                if conditional
                    && matches!(subquery_expr, Expr::ScalarSubquery(_))
                    && (!subquery.outer_ref_columns.is_empty()
                        || has_correlation(&subquery.subquery)?)
                {
                    return not_impl_err!(
                        "top-down decorrelation of a conditionally evaluated scalar subquery"
                    );
                }

                // The subquery summary can omit references made in nested expressions.
                let (body, annotation) = unpack_correlation_scope(&subquery.subquery);
                self.outer_scopes.push(Scope {
                    supplied_frame: annotation.map(supplied_frame),
                    ..scope.clone()
                });
                let inner = self.plan(body);
                self.outer_scopes.pop();
                let mut inner = inner?;
                if inner.is_ordinary() {
                    if !subquery.outer_ref_columns.is_empty() {
                        return plan_err!(
                            "{} has an outer reference summary but an independent body",
                            subquery_expr.variant_name()
                        );
                    }
                    return Ok(Transformed::no(expr));
                }

                let consumer = match subquery_expr {
                    Expr::Exists(_) => "EXISTS",
                    Expr::ScalarSubquery(_) => "scalar subquery",
                    Expr::InSubquery(_) | Expr::SetComparison(_) => {
                        "quantified comparison"
                    }
                    _ => unreachable!("validated subquery expression"),
                };
                if !matches!(plan, LogicalPlan::Filter(_) | LogicalPlan::Projection(_)) {
                    return not_impl_err!(
                        "top-down decorrelation of {consumer} in {}",
                        plan.display()
                    );
                }
                if (conditional || guarded_arm.is_some())
                    && !pull_up_correlated_predicates::subquery_body_is_total(body)?
                    && (guarded_arm.is_none()
                        || inner.free_bindings.is_empty()
                        || !inner.protect_fallible_evaluation()?)
                {
                    return not_impl_err!(
                        "top-down decorrelation of a conditionally evaluated {consumer}"
                    );
                }
                self.check_dependent_body(body, consumer, true)?;
                let outer = inputs.remove(0);
                let (dependent_consumer, replacement, output_field) = match subquery_expr
                {
                    Expr::Exists(exists) => {
                        let mark = self.new_result_column(outer.schema(), "exists");
                        let field = Field::new(&mark.name, DataType::Boolean, false);
                        let value = Expr::Column(mark.clone());
                        (
                            DependentConsumer::Exists(mark),
                            if exists.negated { value.not() } else { value },
                            field,
                        )
                    }
                    Expr::InSubquery(_) | Expr::SetComparison(_) => {
                        let (join, replacement) = self.quantified_join(
                            &expr,
                            outer,
                            inner,
                            scope.id,
                            conditional,
                        )?;
                        inputs.push(join);
                        return Ok(Transformed::yes(replacement));
                    }
                    Expr::ScalarSubquery(_) => {
                        if subquery.subquery.schema().fields().len() != 1 {
                            return plan_err!(
                                "Scalar subquery must return exactly one column"
                            );
                        }
                        let (_, field) = subquery_expr.to_field(outer.schema())?;
                        let output = self.new_result_column(outer.schema(), "scalar");
                        let mut output_field =
                            field.as_ref().clone().with_name(&output.name);
                        let output_expr = Expr::Column(output.clone());
                        let cardinality = ScalarCardinality::for_plan(body);
                        // A guarded join can pad skipped rows. The check restores
                        // the original field inside CASE, where the scalar is needed.
                        let summarize =
                            matches!(cardinality, ScalarCardinality::MayReturnMany)
                                || (guarded_arm.is_some() && !field.is_nullable());
                        let replacement = if summarize {
                            output_field = output_field
                                .with_data_type(scalar::summary_type(field.data_type()))
                                .with_nullable(true);
                            scalar::checked_value(output_expr, field)
                        } else {
                            output_expr
                        };
                        (
                            DependentConsumer::Scalar(ScalarConsumer {
                                output,
                                cardinality,
                                summarize,
                            }),
                            replacement,
                            output_field,
                        )
                    }
                    _ => unreachable!("validated subquery consumer"),
                };
                let mut fields = vec![output_field];
                let mut guard_bindings = Bindings::new();
                let (guard, replacement) = if let Some((predicate, _)) = guarded_arm {
                    if !pull_up_correlated_predicates::case_guard_is_total(
                        predicate,
                        outer.schema(),
                    )? {
                        return not_impl_err!(
                            "top-down decorrelation of a conditionally evaluated {consumer}"
                        );
                    }
                    let column = self.new_result_column(outer.schema(), "guard");
                    let Expr::Case(mut arm) = expr.clone() else {
                        unreachable!("a guarded subquery is a CASE arm")
                    };
                    let (when, then) = &mut arm.when_then_expr[0];
                    let predicate = if then.nullable(outer.schema())?
                        && !expr.nullable(outer.schema())?
                    {
                        // A nullable arm in a non-null CASE is unreachable when
                        // the guard cannot refer to the subquery.
                        lit(false)
                    } else {
                        predicate.clone()
                    };
                    let (_, field) = predicate.to_field(outer.schema())?;
                    fields.insert(0, field.as_ref().clone().with_name(&column.name));
                    let mut references = OuterReferences::new();
                    predicate.apply(|expr| {
                        if let Some(reference) = OuterReference::from_expr(expr) {
                            let (id, owner_field) = self.resolve(&reference)?;
                            guard_bindings.insert(id, owner_field);
                            references.insert(reference.key(), id);
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                    // CASE uses literal WHEN predicates to infer nullability.
                    **when = if matches!(predicate, Expr::Literal(..)) {
                        predicate.clone()
                    } else {
                        Expr::Column(column.clone())
                    };
                    **then = std::mem::take(then.as_mut())
                        .transform_down(|expr| {
                            Ok(
                                if matches!(
                                    expr,
                                    Expr::ScalarSubquery(_) | Expr::Exists(_)
                                ) {
                                    Transformed::yes(replacement.clone())
                                } else {
                                    Transformed::no(expr)
                                },
                            )
                        })?
                        .data;
                    (
                        Some(Box::new(SubqueryGuard {
                            predicate,
                            column,
                            outer_references: references,
                        })),
                        Expr::Case(arm),
                    )
                } else {
                    (None, replacement)
                };
                let schema = outer.with_outputs(fields)?;
                let join = LoweredPlan::dependent_join(
                    outer,
                    inner,
                    scope.id,
                    dependent_consumer,
                    guard,
                    schema,
                    guard_bindings,
                );
                inputs.push(join);
                Ok(Transformed::yes(replacement))
            })
        };

        let mut prepared = plan.clone();
        match &mut prepared {
            LogicalPlan::Projection(projection) => {
                // Re-deriving the schema would expose generated marks in unnamed outputs.
                for expr in &mut projection.expr {
                    *expr = lower_expression(expr.clone())?.data;
                }
            }
            LogicalPlan::Filter(filter) => {
                filter.predicate = lower_expression(filter.predicate.clone())?.data;
            }
            _ => {
                plan.apply_expressions(|expr| {
                    lower_expression(expr.clone())?;
                    Ok(TreeNodeRecursion::Continue)
                })?;
            }
        }

        if let (Some((body, _)), LogicalPlan::Join(join)) = (lateral, plan) {
            if !matches!(join.join_type, JoinType::Inner | JoinType::Left)
                || join.null_aware
            {
                return not_impl_err!(
                    "top-down decorrelation of a lateral {} join",
                    join.join_type
                );
            }
            let right = inputs.pop().expect("join has a right input");
            let left = inputs.pop().expect("join has a left input");
            if !right.is_ordinary() {
                self.check_dependent_body(
                    &body,
                    "LATERAL",
                    !right.free_bindings.is_empty(),
                )?;
            }
            return Ok(LoweredPlan::dependent_join(
                left,
                right,
                scope.id,
                DependentConsumer::Lateral {
                    join: Box::new(join.clone()),
                    outer_references,
                },
                None,
                Arc::clone(&join.schema),
                used_bindings,
            ));
        }

        let ordinary = if matches!(plan, LogicalPlan::RecursiveQuery(_)) {
            inputs
                .iter()
                .all(LoweredPlan::is_ordinary_except_work_table)
        } else {
            inputs.iter().all(LoweredPlan::is_ordinary)
        };
        if used_bindings.is_empty() && ordinary {
            return Ok(LoweredPlan {
                node: PlanNode::Ordinary(plan.clone()),
                free_bindings: Bindings::new(),
                reads_work_table: false,
            });
        }

        for input in &inputs {
            used_bindings.extend(
                input
                    .free_bindings
                    .iter()
                    .map(|(&id, field)| (id, Arc::clone(field))),
            );
        }

        Ok(LoweredPlan {
            reads_work_table: !matches!(plan, LogicalPlan::RecursiveQuery(_))
                && inputs.iter().any(|input| input.reads_work_table),
            node: PlanNode::Operator(Operator {
                plan: prepared,
                inputs,
                outer_references,
                evaluation_boundary: None,
            }),
            free_bindings: used_bindings,
        })
    }

    fn quantified_join(
        &mut self,
        expr: &Expr,
        outer: LoweredPlan,
        inner: LoweredPlan,
        scope: ScopeId,
        conditional: bool,
    ) -> Result<(LoweredPlan, Expr)> {
        let (probe, op, quantifier, negated) = match expr {
            Expr::InSubquery(in_subquery) => (
                in_subquery.expr.as_ref(),
                BinaryOperator::Eq,
                SetQuantifier::Any,
                in_subquery.negated,
            ),
            Expr::SetComparison(comparison) => (
                comparison.expr.as_ref(),
                comparison.op,
                comparison.quantifier,
                false,
            ),
            _ => unreachable!("validated quantified comparison"),
        };
        if inner.schema().fields().len() != 1 {
            return not_impl_err!(
                "top-down decorrelation of a row-valued quantified comparison"
            );
        }
        if !matches!(
            op,
            BinaryOperator::Eq
                | BinaryOperator::NotEq
                | BinaryOperator::Lt
                | BinaryOperator::LtEq
                | BinaryOperator::Gt
                | BinaryOperator::GtEq
        ) {
            return not_impl_err!(
                "top-down decorrelation of quantified comparison with {op}"
            );
        }
        if probe.is_volatile() {
            return not_impl_err!(
                "top-down decorrelation of a volatile quantified comparison probe"
            );
        }
        let mut bindings = Bindings::new();
        let mut outer_references = BTreeMap::new();
        probe.apply(|child| {
            if let Some(reference) = OuterReference::from_expr(child) {
                let (id, field) = self.resolve(&reference)?;
                bindings.insert(id, field);
                outer_references.insert(reference.key(), id);
                return Ok(TreeNodeRecursion::Continue);
            }
            if matches!(child, Expr::Exists(_) | Expr::InSubquery(_) | Expr::SetComparison(_) | Expr::ScalarSubquery(_)) {
                return not_impl_err!("top-down decorrelation of a subquery in a quantified comparison probe");
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let data_type = probe.get_type(outer.schema())?;
        if !supports_null_equal_identity(&data_type) {
            return not_impl_err!(
                "top-down decorrelation of quantified comparison with probe type {data_type}"
            );
        }
        if conditional
            && (!pull_up_correlated_predicates::subquery_operand_is_total(
                probe,
                outer.schema(),
            ) || inner.schema().field(0).data_type() != &data_type)
        {
            return not_impl_err!(
                "top-down decorrelation of a conditionally evaluated quantified comparison"
            );
        }
        let nullable = expr.nullable(outer.schema())?;
        let output = self.new_result_column(outer.schema(), "quantified");
        let schema = outer.with_outputs([Field::new(
            &output.name,
            DataType::Boolean,
            nullable,
        )])?;
        let replacement = Expr::Column(output.clone());
        let comparison = QuantifiedComparison {
            probe: probe.clone(),
            outer_references,
            op,
            quantifier,
            output,
            nullable,
        };
        let join = LoweredPlan::dependent_join(
            outer,
            inner,
            scope,
            DependentConsumer::Quantified(Box::new(comparison)),
            None,
            schema,
            bindings,
        );
        Ok((
            join,
            if negated {
                replacement.not()
            } else {
                replacement
            },
        ))
    }

    fn resolve(&self, reference: &OuterReference) -> Result<(BindingId, FieldRef)> {
        if let Some(binding) = reference.binding {
            self.resolve_bound(binding, reference.column, reference.field)
        } else {
            self.resolve_unbound(reference.column, reference.field)
        }
    }

    fn resolve_bound(
        &self,
        binding: OuterBinding,
        column: &Column,
        reference: &FieldRef,
    ) -> Result<(BindingId, FieldRef)> {
        let Some((scope, original_schema)) =
            self.outer_scopes.iter().rev().find_map(|scope| {
                let (id, schema) = scope.supplied_frame.as_ref()?;
                (*id == binding.frame).then_some((scope, schema))
            })
        else {
            return plan_err!("unowned SQL outer reference {column}");
        };
        if binding.slot >= original_schema.fields().len() {
            return internal_err!(
                "outer reference {column} is outside its original binding frame"
            );
        }
        let original = original_schema.qualified_field(binding.slot);
        if Column::from(original) != *column {
            return internal_err!(
                "outer reference {column} does not match its original binding slot"
            );
        }

        // Grouping and projection can reorder the original frame's visible slots.
        // Search only in the owner the binder selected.
        let mut matches = scope
            .schemas
            .iter()
            .flat_map(|schema| schema.iter())
            .enumerate()
            .filter(|(_, (qualifier, field))| {
                *qualifier == original.0 && field.name() == original.1.name()
            });
        let Some((slot, (_, field))) = matches.next() else {
            if scope
                .pre_grouping_schemas
                .iter()
                .flatten()
                .any(|schema| schema.has_column(column))
            {
                return plan_err!(
                    "outer reference {column} must appear in the GROUP BY clause or be used in an aggregate function"
                );
            }
            return plan_err!(
                "outer reference {column} is no longer visible in its binding frame"
            );
        };
        if matches.next().is_some() {
            return plan_err!("ambiguous outer reference {column} in its binding frame");
        }
        if field.data_type() != reference.data_type() {
            return plan_err!(
                "outer reference {column} has type {}, expected {}",
                reference.data_type(),
                field.data_type()
            );
        }
        log::trace!(
            target: "datafusion::optimizer::bound_outer_reference",
            "frame={} slot={} column={column} analyzed_scope={} analyzed_slot={slot}",
            binding.frame, binding.slot, scope.id.0
        );
        Ok((
            BindingId {
                scope: scope.id,
                slot,
            },
            Arc::clone(field),
        ))
    }

    fn resolve_unbound(
        &self,
        column: &Column,
        reference: &FieldRef,
    ) -> Result<(BindingId, FieldRef)> {
        // SQL planning has already canonicalized qualified references. A partial
        // qualifier match here could pick a nearer alias with the same table name.
        for scope in self.outer_scopes.iter().rev() {
            let mut matches = scope
                .schemas
                .iter()
                .flat_map(|schema| schema.iter())
                .enumerate()
                .filter(|(_, (qualifier, field))| {
                    field.name() == &column.name
                        && (column.relation.is_none()
                            || *qualifier == column.relation.as_ref())
                });
            if let Some((slot, (_, field))) = matches.next() {
                if matches.next().is_some() {
                    return plan_err!("ambiguous outer reference {column}");
                }
                if field.data_type() != reference.data_type() {
                    return plan_err!(
                        "outer reference {column} has type {}, expected {}",
                        reference.data_type(),
                        field.data_type()
                    );
                }
                return Ok((
                    BindingId {
                        scope: scope.id,
                        slot,
                    },
                    Arc::clone(field),
                ));
            }
            // SQL binds HAVING and SELECT before rebasing expressions onto the
            // aggregate. An unavailable local input column must fail instead of
            // becoming a reference to a farther query with the same name.
            if scope
                .pre_grouping_schemas
                .iter()
                .flatten()
                .any(|schema| schema.has_column(column))
            {
                return plan_err!(
                    "outer reference {column} must appear in the GROUP BY clause or be used in an aggregate function"
                );
            }
            if let Some(relation) = &column.relation
                && scope
                    .schemas
                    .iter()
                    .flat_map(|schema| schema.iter())
                    .any(|(qualifier, _)| qualifier == Some(relation))
            {
                return plan_err!(
                    "unowned outer reference {column} in relation {relation}"
                );
            }
        }
        plan_err!("unowned outer reference {column}")
    }

    fn new_result_column(&mut self, schema: &DFSchema, kind: &str) -> Column {
        loop {
            let column =
                Column::new_unqualified(format!("__df_{kind}_{}", self.next_result));
            self.next_result += 1;
            if schema.maybe_index_of_column(&column).is_none() {
                return column;
            }
        }
    }
}

fn pre_grouping_schema(mut plan: &LogicalPlan) -> Option<&DFSchemaRef> {
    loop {
        plan = match plan {
            LogicalPlan::Aggregate(aggregate) => return Some(aggregate.input.schema()),
            LogicalPlan::Filter(filter) => &filter.input,
            LogicalPlan::Limit(limit) => &limit.input,
            LogicalPlan::Sort(sort) => &sort.input,
            LogicalPlan::Window(window) => &window.input,
            _ => return None,
        };
    }
}

fn unpack_correlation_scope(
    body: &Arc<LogicalPlan>,
) -> (&Arc<LogicalPlan>, Option<&CorrelationScope>) {
    let annotation = CorrelationScope::from_plan(body);
    (annotation.map_or(body, |scope| &scope.body), annotation)
}

fn lateral_body(plan: &LogicalPlan) -> Option<(LogicalPlan, Option<&CorrelationScope>)> {
    match plan {
        LogicalPlan::Subquery(Subquery { subquery, .. }) => {
            let (body, annotation) = unpack_correlation_scope(subquery);
            Some(((**body).clone(), annotation))
        }
        LogicalPlan::SubqueryAlias(alias @ SubqueryAlias { input, .. }) => {
            let LogicalPlan::Subquery(Subquery { subquery, .. }) = input.as_ref() else {
                return None;
            };
            let (body, annotation) = unpack_correlation_scope(subquery);
            let mut alias = alias.clone();
            alias.input = Arc::clone(body);
            Some((LogicalPlan::SubqueryAlias(alias), annotation))
        }
        _ => None,
    }
}

fn guarded_subquery_arm(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Case(Case {
        expr: None,
        when_then_expr,
        ..
    }) = expr
    else {
        return None;
    };
    let [(when, then)] = when_then_expr.as_slice() else {
        return None;
    };
    let mut scalar = then.as_ref();
    loop {
        scalar = match scalar {
            Expr::Cast(cast) => cast.expr.as_ref(),
            Expr::TryCast(cast) => cast.expr.as_ref(),
            Expr::ScalarSubquery(_) | Expr::Exists(_) => return Some((when, scalar)),
            _ => return None,
        };
    }
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn transform_with_condition(
    expr: Expr,
    conditional: bool,
    transform: &mut impl FnMut(Expr, bool) -> Result<Transformed<Expr>>,
) -> Result<Transformed<Expr>> {
    // Lifting a subquery can evaluate its input before its result is needed.
    let children_conditional = conditional
        || expr.short_circuits()
        || matches!(expr, Expr::Between(_) | Expr::InList(_) | Expr::Lambda(_));
    transform(expr, conditional)?.transform_children(|expr| {
        expr.map_children(|child| {
            transform_with_condition(child, children_conditional, transform)
        })
    })
}

fn supports_null_equal_identity(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Date32
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
    )
}

struct Domain {
    plan: LogicalPlan,
    columns: BTreeMap<BindingId, Column>,
}

struct Rewriter {
    used_names: BTreeSet<String>,
    next_name: usize,
    materialized_ctes: BTreeMap<MaterializedCteId, ctes::BoundCte>,
    work_table: Option<ctes::BoundWorkTable>,
}

impl Rewriter {
    fn new(plan: &LogicalPlan) -> Result<Self> {
        let mut used_names = BTreeSet::new();
        plan.apply_with_subqueries(|plan| {
            if let LogicalPlan::RecursiveQuery(query) = plan {
                used_names.insert(query.name.clone());
            }
            for (qualifier, field) in plan.schema().iter() {
                used_names.insert(field.name().clone());
                if let Some(qualifier) = qualifier {
                    used_names.insert(qualifier.table().to_owned());
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Self {
            used_names,
            next_name: 0,
            materialized_ctes: BTreeMap::new(),
            work_table: None,
        })
    }

    fn new_name(&mut self, kind: &str) -> String {
        loop {
            let name = format!("__df_exists_{kind}_{}", self.next_name);
            self.next_name += 1;
            if self.used_names.insert(name.clone()) {
                return name;
            }
        }
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn rewrite(
        &mut self,
        lowered: LoweredPlan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        match lowered.node {
            PlanNode::Ordinary(plan) => match domain {
                Some(domain) => LogicalPlanBuilder::from(plan)
                    .cross_join(domain.plan.clone())?
                    .build(),
                None => Ok(plan),
            },
            PlanNode::Operator(operator) => {
                self.rewrite_operator(operator, domain, &lowered.free_bindings)
            }
            PlanNode::WorkTable(scan) => self.rewrite_work_table(scan, domain),
            PlanNode::MaterializedScan(scan) => {
                self.rewrite_materialized_scan(&scan, domain)
            }
            PlanNode::DependentJoin(join) => self.rewrite_dependent_join(join, domain),
        }
    }

    fn rewrite_operator(
        &mut self,
        operator: Operator,
        domain: Option<&Domain>,
        free_bindings: &Bindings,
    ) -> Result<LogicalPlan> {
        let Operator {
            plan,
            inputs,
            outer_references,
            evaluation_boundary,
        } = operator;
        if matches!(
            plan,
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(_))
        ) {
            return self.rewrite_materialized_cte(&plan, inputs, domain);
        }
        if let LogicalPlan::RecursiveQuery(query) = &plan {
            return self.rewrite_recursion(query, inputs, domain, free_bindings);
        }
        if let LogicalPlan::Join(join) = &plan
            && matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
            && (domain.is_some() || sets::is_set_membership_shape(join))
        {
            sets::check_set_membership(join)?;
        }
        if let (LogicalPlan::Join(join), Some(domain)) = (&plan, domain) {
            let [left, right] = inputs.try_into().expect("join has two inputs");
            return self.rewrite_binary_join(
                join,
                left,
                right,
                &outer_references,
                domain,
            );
        }
        if let (LogicalPlan::AsOfJoin(join), Some(domain)) = (&plan, domain) {
            if !outer_references.is_empty() {
                return not_impl_err!(
                    "top-down decorrelation of correlated ASOF match or equality expressions"
                );
            }
            let [left, right] = inputs.try_into().expect("ASOF join has two inputs");
            return self.rewrite_asof_join(join, left, right, domain);
        }
        if let (LogicalPlan::Aggregate(aggregate), Some(domain)) = (&plan, domain) {
            let [input] = inputs.try_into().expect("aggregate has one input");
            if matches!(aggregate.group_expr.as_slice(), [Expr::GroupingSet(_)]) {
                let expressions = replace_outer_references_in_plan_exprs(
                    &plan,
                    &outer_references,
                    Some(domain),
                )?;
                return self.rewrite_grouping_sets(aggregate, input, expressions, domain);
            }
            return self.rewrite_aggregate(aggregate, input, &outer_references, domain);
        }
        if let Some(domain) = domain {
            match &plan {
                LogicalPlan::Union(union) => {
                    return self.rewrite_union(union, inputs, domain);
                }
                LogicalPlan::Window(window) => {
                    let [input] = inputs.try_into().expect("window has one input");
                    let expressions = replace_outer_references_in_plan_exprs(
                        &plan,
                        &outer_references,
                        Some(domain),
                    )?;
                    return self.rewrite_window(window, input, expressions, domain);
                }
                LogicalPlan::Limit(limit) => {
                    let [input] = inputs.try_into().expect("limit has one input");
                    return self.rewrite_limit(limit, input, domain);
                }
                LogicalPlan::Sort(sort) if sort.fetch.is_some() => {
                    let [input] = inputs.try_into().expect("sort has one input");
                    let expressions = replace_outer_references_in_plan_exprs(
                        &plan,
                        &outer_references,
                        Some(domain),
                    )?;
                    return self.rewrite_sort_fetch(sort, input, expressions, domain);
                }
                _ => {}
            }
        }
        if domain.is_some()
            && !matches!(
                plan,
                LogicalPlan::Projection(_)
                    | LogicalPlan::Distinct(Distinct::All(_))
                    | LogicalPlan::Sort(_)
                    | LogicalPlan::Filter(_)
                    | LogicalPlan::SubqueryAlias(_)
            )
        {
            return not_impl_err!("top-down decorrelation through {}", plan.display());
        }
        let mut inputs = inputs
            .into_iter()
            .map(|input| self.rewrite(input, domain))
            .collect::<Result<Vec<_>>>()?;
        let mut expressions =
            replace_outer_references_in_plan_exprs(&plan, &outer_references, domain)?;
        let matched_rows = evaluation_boundary
            .map(|boundary| {
                self.materialize_matched_rows(boundary, &mut inputs, &mut expressions)
            })
            .transpose()?;
        let mut output_columns = plan.schema().columns();
        let bindings = domain
            .into_iter()
            .flat_map(|domain| domain.columns.values());
        let rewritten = match &plan {
            LogicalPlan::Projection(_) => {
                for (expr, column) in expressions.iter_mut().zip(&output_columns) {
                    if expr.qualified_name()
                        != (column.relation.clone(), column.name.clone())
                    {
                        *expr = expr
                            .clone()
                            .alias_qualified(column.relation.clone(), &column.name);
                    }
                }
                expressions.extend(bindings.cloned().map(Expr::Column));
                plan.with_new_exprs(expressions, inputs)
            }
            LogicalPlan::Filter(_) => {
                output_columns.extend(bindings.cloned());
                let filter = plan.with_new_exprs(expressions, inputs)?;
                if filter.schema().columns() == output_columns {
                    Ok(filter)
                } else {
                    LogicalPlanBuilder::from(filter)
                        .project(output_columns.into_iter().map(Expr::Column))?
                        .build()
                }
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let aliased = plan.with_new_exprs(expressions, inputs)?;
                let hidden = bindings.map(|column| {
                    Expr::Column(Column::new(Some(alias.alias.clone()), &column.name))
                        .alias(&column.name)
                });
                if domain.is_none() {
                    return Ok(aliased);
                }
                LogicalPlanBuilder::from(aliased)
                    .project(output_columns.into_iter().map(Expr::Column).chain(hidden))?
                    .build()
            }
            _ => plan.with_new_exprs(expressions, inputs),
        }?;
        match matched_rows {
            Some(matched_rows) => Ok(matched_rows.build(rewritten)?.into()),
            None => Ok(rewritten),
        }
    }

    fn rewrite_aggregate(
        &mut self,
        aggregate: &Aggregate,
        input: LoweredPlan,
        outer_references: &OuterReferences,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let grouping = grouping_set_to_exprlist(&aggregate.group_expr)?;
        let group_count = grouping.len();
        let columns = aggregate.schema.columns();
        let expressions = grouping
            .into_iter()
            .chain(&aggregate.aggr_expr)
            .zip(&columns)
            .map(|(expr, column)| {
                replace_outer_references(expr.clone(), outer_references, Some(domain))
                    .map(|expr| with_output_name(expr, column))
            })
            .collect::<Result<Vec<_>>>()?;

        let (group_expr, aggr_expr) = expressions.split_at(group_count);
        let keys = domain.columns.values().cloned().collect::<Vec<_>>();
        let groups = group_expr
            .iter()
            .cloned()
            .chain(keys.iter().cloned().map(Expr::Column))
            .collect();
        let (input, aggr_expr) = if group_count == 0 {
            if let Some((input, marker)) =
                self.join_exact_aggregate_input(&input, domain)?
            {
                (input, guard_aggregate_inputs(aggr_expr.to_vec(), &marker)?)
            } else {
                let input = self.rewrite(input, Some(domain))?;
                let (input, aggr_expr, _) = self.retain_empty_aggregate_groups(
                    input,
                    aggr_expr.to_vec(),
                    domain,
                    &keys,
                )?;
                (input, aggr_expr)
            }
        } else {
            (self.rewrite(input, Some(domain))?, aggr_expr.to_vec())
        };
        let result = LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(input),
            groups,
            aggr_expr,
        )?);
        let output = columns.into_iter().chain(keys).map(Expr::Column);
        project_aggregate_output(aggregate, result, output)
    }

    fn retain_empty_aggregate_groups(
        &mut self,
        input: LogicalPlan,
        aggr_expr: Vec<Expr>,
        domain: &Domain,
        keys: &[Column],
    ) -> Result<(LogicalPlan, Vec<Expr>, Column)> {
        let actual_columns = input.schema().columns();
        let (actual, marker) = self.mark_aggregate_input(input)?;
        let left_keys = self
            .new_binding_columns(domain.columns.keys().copied())
            .into_values()
            .collect::<Vec<_>>();
        let all_keys = LogicalPlanBuilder::from(domain.plan.clone())
            .project(keys.iter().zip(&left_keys).map(|(source, target)| {
                Expr::Column(source.clone()).alias(&target.name)
            }))?
            .build()?;
        let input =
            LogicalPlanBuilder::from(all_keys)
                .join_detailed(
                    actual,
                    JoinType::Left,
                    (left_keys.clone(), keys.to_vec()),
                    None,
                    NullEquality::NullEqualsNull,
                )?
                .project(
                    actual_columns
                        .into_iter()
                        .filter(|column| !keys.contains(column))
                        .map(Expr::Column)
                        .chain(left_keys.into_iter().zip(keys).map(|(source, target)| {
                            Expr::Column(source).alias(&target.name)
                        }))
                        .chain([Expr::Column(marker.clone())]),
                )?
                .build()?;

        let aggr_expr = guard_aggregate_inputs(aggr_expr, &marker)?;
        Ok((input, aggr_expr, marker))
    }

    fn mark_aggregate_input(
        &mut self,
        input: LogicalPlan,
    ) -> Result<(LogicalPlan, Column)> {
        let marker = self.new_name("aggregate_input");
        let columns = input.schema().columns().into_iter().map(Expr::Column);
        let actual = LogicalPlanBuilder::from(input)
            .project(columns.chain([lit(true).alias(&marker)]))?
            .build()?;
        Ok((actual, Column::new_unqualified(marker)))
    }

    fn rewrite_binary_join(
        &mut self,
        join: &Join,
        left: LoweredPlan,
        right: LoweredPlan,
        outer_references: &OuterReferences,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let left_depends = !left.free_bindings.is_empty() || left.reads_work_table;
        let right_depends = !right.free_bindings.is_empty() || right.reads_work_table;
        // The preserved side must have rows for each binding even when the other
        // side has no match for that binding.
        let (bind_left, bind_right) = match join.join_type {
            JoinType::Inner => (left_depends || !right_depends, right_depends),
            JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti => {
                (true, right_depends)
            }
            JoinType::Right => (left_depends, true),
            other => return not_impl_err!("top-down decorrelation through {other} Join"),
        };
        let renamed_right = (bind_left && bind_right)
            .then(|| self.rename_domain(domain))
            .transpose()?;
        let left_domain = bind_left.then_some(domain);
        let right_domain = bind_right.then_some(renamed_right.as_ref().unwrap_or(domain));
        let output_domain = if join.join_type == JoinType::Right {
            right_domain
        } else {
            left_domain.or(right_domain)
        }
        .expect("at least one side carries the domain");

        let left = self.rewrite(left, left_domain)?;
        let right = self.rewrite(right, right_domain)?;
        let keys = left_domain
            .into_iter()
            .zip(right_domain)
            .flat_map(|(left, right)| {
                left.columns
                    .values()
                    .cloned()
                    .zip(right.columns.values().cloned())
            });
        let plan = join_with_binding_keys(
            join,
            left,
            right,
            outer_references,
            Some(output_domain),
            keys,
        )?;
        let output_bindings = output_domain
            .columns
            .values()
            .zip(domain.columns.values())
            .map(|(source, target)| {
                let expr = Expr::Column(source.clone());
                if source == target {
                    expr
                } else {
                    expr.alias(&target.name)
                }
            });
        LogicalPlanBuilder::from(plan)
            .project(
                join.schema
                    .columns()
                    .into_iter()
                    .map(Expr::Column)
                    .chain(output_bindings),
            )?
            .build()
    }

    fn rewrite_asof_join(
        &mut self,
        join: &AsOfJoin,
        left: LoweredPlan,
        right: LoweredPlan,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let right_domain = (!right.free_bindings.is_empty() || right.reads_work_table)
            .then(|| self.rename_domain(domain))
            .transpose()?;
        // ASOF emits a left row even when its binding has no right candidate.
        let mut left = self.rewrite(left, Some(domain))?;
        let mut right = self.rewrite(right, right_domain.as_ref())?;
        let mut on = join.on.clone();
        if let Some(right_domain) = &right_domain {
            let mut projected_left = Vec::new();
            let mut projected_right = Vec::new();
            for (left_key, right_key) in
                domain.columns.values().zip(right_domain.columns.values())
            {
                let left_expr = Expr::Column(left_key.clone());
                let right_expr = Expr::Column(right_key.clone());
                if !left_expr.nullable(left.schema())?
                    && !right_expr.nullable(right.schema())?
                {
                    on.push((left_expr, right_expr));
                    continue;
                }

                // ASOF skips any equality key tuple containing NULL. Encode
                // binding identity with two non-null keys so NULL can match
                // itself without colliding with the placeholder value.
                let placeholder = lit(ScalarValue::new_default(
                    &left_expr.get_type(left.schema())?,
                )?);
                let left_is_null = left_expr.clone().is_null();
                let right_is_null = right_expr.clone().is_null();
                let left_value = when(left_is_null.clone(), placeholder.clone())
                    .otherwise(left_expr)?;
                let right_value =
                    when(right_is_null.clone(), placeholder).otherwise(right_expr)?;
                // USING requires column keys, including the hidden ones.
                for (left_expr, right_expr) in
                    [(left_is_null, right_is_null), (left_value, right_value)]
                {
                    let left_name = self.new_name("asof_key");
                    let right_name = self.new_name("asof_key");
                    projected_left.push(left_expr.alias(&left_name));
                    projected_right.push(right_expr.alias(&right_name));
                    on.push((
                        Expr::Column(Column::new_unqualified(left_name)),
                        Expr::Column(Column::new_unqualified(right_name)),
                    ));
                }
            }
            if !projected_left.is_empty() {
                let columns = left.schema().columns().into_iter().map(Expr::Column);
                left = LogicalPlanBuilder::from(left)
                    .project(columns.chain(projected_left))?
                    .build()?;
                let columns = right.schema().columns().into_iter().map(Expr::Column);
                right = LogicalPlanBuilder::from(right)
                    .project(columns.chain(projected_right))?
                    .build()?;
            }
        }
        let asof = AsOfJoin::try_new(
            Arc::new(left),
            Arc::new(right),
            on,
            (*join.match_condition).clone(),
            join.join_constraint,
        )?;
        LogicalPlanBuilder::from(LogicalPlan::AsOfJoin(asof))
            .project(
                join.schema
                    .columns()
                    .into_iter()
                    .chain(domain.columns.values().cloned())
                    .map(Expr::Column),
            )?
            .build()
    }

    fn rename_domain(&mut self, domain: &Domain) -> Result<Domain> {
        let columns = self.new_binding_columns(domain.columns.keys().copied());
        let plan = LogicalPlanBuilder::from(domain.plan.clone())
            .project(domain.columns.values().zip(columns.values()).map(
                |(source, target)| Expr::Column(source.clone()).alias(&target.name),
            ))?
            .build()?;
        Ok(Domain { plan, columns })
    }

    fn new_binding_columns(
        &mut self,
        ids: impl Iterator<Item = BindingId>,
    ) -> BTreeMap<BindingId, Column> {
        ids.map(|id| (id, Column::new_unqualified(self.new_name("binding"))))
            .collect()
    }

    fn rewrite_dependent_join(
        &mut self,
        join: DependentJoin,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let DependentJoin {
            outer,
            subquery,
            scope,
            consumer,
            guard,
            schema,
        } = join;
        let local_columns = outer.schema().columns();
        let left = self.rewrite(*outer, domain)?;
        let left_keys = subquery
            .free_bindings
            .keys()
            .map(|id| {
                if id.scope == scope {
                    Ok(local_columns[id.slot].clone())
                } else {
                    domain
                        .and_then(|domain| domain.columns.get(id))
                        .cloned()
                        .ok_or_else(|| {
                            internal_datafusion_err!(
                                "top-down decorrelation lost ancestor binding {id:?}"
                            )
                        })
                }
            })
            .collect::<Result<Vec<_>>>()?;

        if guard.is_none()
            && let Some(plan) = self.try_decorrelate_with_predicate_pull_up(
                &left, &subquery, &left_keys, &consumer, &schema, domain,
            )?
        {
            return Ok(plan);
        }

        for field in subquery.free_bindings.values() {
            if !supports_null_equal_identity(field.data_type()) {
                return not_impl_err!(
                    "top-down decorrelation with binding type {}",
                    field.data_type()
                );
            }
        }

        let (left, guard_column) = match guard {
            Some(guard) => {
                let predicate = replace_outer_references(
                    guard.predicate.clone(),
                    &guard.outer_references,
                    domain,
                )?;
                let visible = left.schema().columns().into_iter().map(Expr::Column);
                let left = LogicalPlanBuilder::from(left)
                    .project(visible.chain([predicate.alias(&guard.column.name)]))?
                    .build()?;
                (left, Some(guard.column))
            }
            None => (left, None),
        };
        let (left, probe_column) =
            if let DependentConsumer::Quantified(comparison) = &consumer {
                let probe = replace_outer_references(
                    comparison.probe.clone(),
                    &comparison.outer_references,
                    domain,
                )?;
                let column = Column::new_unqualified(self.new_name("probe"));
                let visible = left.schema().columns().into_iter().map(Expr::Column);
                let left = LogicalPlanBuilder::from(left)
                    .project(visible.chain([probe.alias(&column.name)]))?
                    .build()?;
                (left, Some(column))
            } else {
                (left, None)
            };
        let (left, shared) =
            if left_keys.is_empty() && probe_column.is_none() && guard_column.is_none() {
                (left, None)
            } else {
                // Both consumers must see the same outer rows, including values from sources
                // or expressions whose results may change between evaluations.
                let shared = MaterializedCteBuilder::new(self.new_name("outer"), left);
                (shared.scan().into(), Some(shared))
            };
        let right_domain = if left_keys.is_empty() {
            None
        } else {
            let columns =
                self.new_binding_columns(subquery.free_bindings.keys().copied());
            let projected_keys = left_keys
                .iter()
                .zip(columns.values())
                .map(|(src, dest)| Expr::Column(src.clone()).alias(&dest.name));
            let input = LogicalPlanBuilder::from(left.clone());
            let input = if let Some(guard) = &guard_column {
                input.filter(Expr::Column(guard.clone()).is_true())?
            } else {
                input
            };
            let plan = input.project(projected_keys)?.distinct()?.build()?;
            Some(Domain { plan, columns })
        };

        let right = self.rewrite(*subquery, right_domain.as_ref())?;
        let continuation = match consumer {
            DependentConsumer::Exists(mark) => self.attach_exists(
                left,
                right,
                left_keys,
                right_domain.as_ref(),
                mark,
                guard_column,
            )?,
            DependentConsumer::Quantified(comparison) => self.attach_quantified(
                left,
                right,
                left_keys,
                right_domain.as_ref(),
                probe_column
                    .as_ref()
                    .expect("quantified comparison has a materialized probe"),
                *comparison,
            )?,
            DependentConsumer::Scalar(scalar) => attach_scalar(
                left,
                right,
                left_keys,
                right_domain.as_ref(),
                scalar,
                guard_column,
            )?,
            DependentConsumer::Lateral {
                join,
                outer_references,
            } => {
                let right_keys = right_domain
                    .iter()
                    .flat_map(|domain| domain.columns.values());
                let keys = left_keys.into_iter().zip(right_keys.cloned());
                let joined = join_with_binding_keys(
                    &join,
                    left,
                    right,
                    &outer_references,
                    domain,
                    keys,
                )?;
                let hidden = domain
                    .into_iter()
                    .flat_map(|domain| domain.columns.values());
                LogicalPlanBuilder::from(joined)
                    .project(
                        schema
                            .columns()
                            .into_iter()
                            .chain(hidden.cloned())
                            .map(Expr::Column),
                    )?
                    .build()?
            }
        };
        match shared {
            Some(shared) => Ok(shared.build(continuation)?.into()),
            None => Ok(continuation),
        }
    }

    fn attach_exists(
        &mut self,
        left: LogicalPlan,
        right: LogicalPlan,
        left_keys: Vec<Column>,
        right_domain: Option<&Domain>,
        mark: Column,
        guard: Option<Column>,
    ) -> Result<LogicalPlan> {
        let right_alias = TableReference::bare(self.new_name("right"));
        let right_keys = right_domain
            .iter()
            .flat_map(|domain| domain.columns.values());
        let right_projection = if right_domain.is_some() {
            right_keys.clone().cloned().map(Expr::Column).collect()
        } else {
            vec![lit(true).alias("matched")]
        };
        let right = LogicalPlanBuilder::from(right)
            .project(right_projection)?
            .alias(right_alias.clone())?
            .build()?;
        let right_keys = right_keys
            .map(|column| Column::new(Some(right_alias.clone()), &column.name))
            .collect::<Vec<_>>();
        let matched = right_keys
            .is_empty()
            .then(|| Expr::Column(Column::new(Some(right_alias.clone()), "matched")));
        let guard = guard.map(|column| Expr::Column(column).is_true());
        let filter =
            datafusion_expr::utils::conjunction(matched.into_iter().chain(guard));
        let outer_columns = left.schema().columns();
        let joined = LogicalPlanBuilder::from(left).join_detailed(
            right,
            JoinType::LeftMark,
            (left_keys, right_keys),
            filter,
            NullEquality::NullEqualsNull,
        )?;
        project_mark(joined, outer_columns, right_alias, mark, false)
    }

    fn attach_quantified(
        &mut self,
        left: LogicalPlan,
        right: LogicalPlan,
        mut left_keys: Vec<Column>,
        right_domain: Option<&Domain>,
        probe: &Column,
        comparison: QuantifiedComparison,
    ) -> Result<LogicalPlan> {
        let (qualifier, field) = right.schema().qualified_field(0);
        let right_value = Expr::Column(Column::new(qualifier.cloned(), field.name()));
        let binding_count = left_keys.len();
        left_keys.push(probe.clone());
        let summary_keys = left_keys
            .iter()
            .map(|_| Column::new_unqualified(self.new_name("comparison_key")))
            .collect::<Vec<_>>();
        let probes = LogicalPlanBuilder::from(left.clone())
            .project(
                left_keys
                    .iter()
                    .zip(&summary_keys)
                    .map(|(src, dest)| Expr::Column(src.clone()).alias(&dest.name)),
            )?
            .distinct()?;
        // Only real RHS rows contribute comparisons. The probe does not select
        // the RHS, so only the preceding binding columns join these relations.
        let pairs = if let Some(domain) = right_domain {
            probes.join_detailed(
                right,
                JoinType::Inner,
                (
                    summary_keys[..binding_count].to_vec(),
                    domain.columns.values().cloned().collect::<Vec<_>>(),
                ),
                None,
                NullEquality::NullEqualsNull,
            )?
        } else {
            probes.cross_join(right)?
        };
        let probe_value = Expr::Column(summary_keys[binding_count].clone());
        let cmp = binary_expr(probe_value, comparison.op, right_value);
        let decisive = matches!(comparison.quantifier, SetQuantifier::Any);

        // A decisive comparison wins over UNKNOWN, which wins over the identity.
        const DECISIVE: i8 = 2;
        const UNKNOWN: i8 = 1;
        const NEUTRAL: i8 = 0;
        let rank = case(cmp)
            .when(lit(decisive), lit(DECISIVE))
            .when(lit(!decisive), lit(NEUTRAL))
            .otherwise(lit(UNKNOWN))?;
        let state_name = self.new_name("comparison_state");
        let summary = pairs
            .aggregate(
                summary_keys.iter().cloned().map(Expr::Column),
                [quantified::summarize_outcomes(rank).alias(&state_name)],
            )?
            .build()?;
        let state = Expr::Column(Column::new_unqualified(state_name));
        let has_decisive = Expr::IsTrue(Box::new(state.clone().eq(lit(DECISIVE))));
        let value = if comparison.nullable {
            when(has_decisive, lit(decisive))
                .when(state.eq(lit(UNKNOWN)), lit(ScalarValue::Boolean(None)))
                .otherwise(lit(!decisive))?
        } else if decisive {
            has_decisive
        } else {
            has_decisive.not()
        };
        let outer_columns = left
            .schema()
            .columns()
            .into_iter()
            .filter(|column| column != probe);
        LogicalPlanBuilder::from(left)
            .join_detailed(
                summary,
                JoinType::Left,
                (left_keys, summary_keys),
                None,
                NullEquality::NullEqualsNull,
            )?
            .project(
                outer_columns
                    .map(Expr::Column)
                    .chain([value.alias(comparison.output.name)]),
            )?
            .build()
    }
}

fn project_mark(
    joined: LogicalPlanBuilder,
    outer_columns: Vec<Column>,
    right_alias: TableReference,
    mark: Column,
    nullable: bool,
) -> Result<LogicalPlan> {
    let generated_mark = Expr::Column(Column::new(Some(right_alias), "mark"));
    let value = if nullable {
        generated_mark
    } else {
        Expr::IsTrue(Box::new(generated_mark))
    };
    joined
        .project(
            outer_columns
                .into_iter()
                .map(Expr::Column)
                .chain([value.alias(mark.name)]),
        )?
        .build()
}

fn attach_scalar(
    left: LogicalPlan,
    right: LogicalPlan,
    left_keys: Vec<Column>,
    right_domain: Option<&Domain>,
    scalar: ScalarConsumer,
    guard: Option<Column>,
) -> Result<LogicalPlan> {
    let ScalarConsumer {
        output,
        cardinality,
        summarize,
    } = scalar;
    let right_keys = right_domain
        .into_iter()
        .flat_map(|domain| domain.columns.values())
        .cloned()
        .collect::<Vec<_>>();
    let (qualifier, field) = right.schema().qualified_field(0);
    let value = Expr::Column(Column::new(qualifier.cloned(), field.name()));
    let keys = right_keys.iter().cloned().map(Expr::Column);
    let right = if summarize {
        let summary = scalar::summarize(value, field.data_type()).alias(output.name);
        LogicalPlanBuilder::from(right)
            .aggregate(keys, [summary])?
            .build()?
    } else {
        LogicalPlanBuilder::from(right)
            .project(keys.chain([value.alias(output.name)]))?
            .build()?
    };
    let join_type =
        if matches!(cardinality, ScalarCardinality::ExactlyOne) && guard.is_none() {
            JoinType::Inner
        } else {
            JoinType::Left
        };
    LogicalPlanBuilder::from(left)
        .join_detailed(
            right,
            join_type,
            (left_keys, right_keys),
            guard.map(|guard| Expr::Column(guard).is_true()),
            NullEquality::NullEqualsNull,
        )?
        .build()
}

fn guard_aggregate_inputs(aggr_expr: Vec<Expr>, marker: &Column) -> Result<Vec<Expr>> {
    // Keep a group for a missing binding without passing the padding row
    // to an accumulator or evaluating an original filter on it.
    let present = Expr::Column(marker.clone()).is_not_null();
    let names = NamePreserver::new_for_projection();
    aggr_expr
        .into_iter()
        .map(|expr| {
            let name = names.save(&expr);
            let expr = expr
                .transform_down(|mut expr| {
                    let Expr::AggregateFunction(aggregate) = &mut expr else {
                        return Ok(Transformed::no(expr));
                    };
                    let filter = match aggregate.params.filter.take() {
                        Some(filter) => {
                            when(present.clone(), *filter).otherwise(lit(false))?
                        }
                        None => present.clone(),
                    };
                    aggregate.params.filter = Some(Box::new(filter));
                    // A physical sort can evaluate ordering keys before the filter.
                    // Keep matching arguments equal for DISTINCT aggregates.
                    for sort in &mut aggregate.params.order_by {
                        if !matches!(sort.expr, Expr::Column(_) | Expr::Literal(..)) {
                            let guarded =
                                when(present.clone(), sort.expr.clone()).end()?;
                            for arg in &mut aggregate.params.args {
                                if *arg == sort.expr {
                                    *arg = guarded.clone();
                                }
                            }
                            sort.expr = guarded;
                        }
                    }
                    Ok(Transformed::new(expr, true, TreeNodeRecursion::Jump))
                })
                .data()?;
            Ok(name.restore(expr))
        })
        .collect()
}

fn with_output_name(expr: Expr, column: &Column) -> Expr {
    if expr.qualified_name() == (column.relation.clone(), column.name.clone()) {
        expr
    } else {
        expr.alias_qualified(column.relation.clone(), &column.name)
    }
}

fn project_aggregate_output(
    aggregate: &Aggregate,
    result: LogicalPlan,
    output: impl IntoIterator<Item = Expr>,
) -> Result<LogicalPlan> {
    let result = LogicalPlanBuilder::from(result).project(output)?.build()?;
    if !result
        .schema()
        .iter()
        .take(aggregate.schema.fields().len())
        .eq(aggregate.schema.iter())
    {
        return not_impl_err!("top-down decorrelation changed an aggregate output field");
    }
    Ok(result)
}

fn replace_outer_references_in_plan_exprs(
    plan: &LogicalPlan,
    outer_references: &OuterReferences,
    domain: Option<&Domain>,
) -> Result<Vec<Expr>> {
    plan.expressions()
        .into_iter()
        .map(|expr| replace_outer_references(expr, outer_references, domain))
        .collect()
}

fn replace_outer_references(
    expr: Expr,
    outer_references: &OuterReferences,
    domain: Option<&Domain>,
) -> Result<Expr> {
    expr.transform_up(|expr| {
        if let Some(reference) = OuterReference::from_expr(&expr) {
            let replacement = outer_references
                .get(&reference.key())
                .and_then(|id| domain?.columns.get(id))
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "top-down decorrelation lost binding for {}",
                        reference.column
                    )
                })?;
            Ok(Transformed::yes(Expr::Column(replacement.clone())))
        } else {
            Ok(Transformed::no(expr))
        }
    })
    .data()
}

fn join_with_binding_keys(
    join: &Join,
    left: LogicalPlan,
    right: LogicalPlan,
    outer_references: &OuterReferences,
    domain: Option<&Domain>,
    keys: impl Iterator<Item = (Column, Column)>,
) -> Result<LogicalPlan> {
    // A pre-existing equijoin key must keep its inputs on their original sides.
    // SQL supplies correlated ON expressions as a residual predicate.
    if join
        .on
        .iter()
        .any(|(left, right)| left.contains_outer() || right.contains_outer())
    {
        return not_impl_err!(
            "top-down decorrelation of an outer reference in a join key"
        );
    }
    let original = LogicalPlan::Join(join.clone());
    let expressions =
        replace_outer_references_in_plan_exprs(&original, outer_references, domain)?;
    let LogicalPlan::Join(mut join) =
        original.with_new_exprs(expressions, vec![left, right])?
    else {
        unreachable!("rebuilding a join preserves its operator");
    };
    let mut keys = keys.peekable();
    if keys.peek().is_none() {
        return Ok(LogicalPlan::Join(join));
    }

    // A join has one null-equality mode for every equijoin key. Keep the
    // analyzed mode for user keys and use explicit null-safe predicates for
    // binding identity if the two modes differ.
    let keys = keys.map(|(left, right)| (Expr::Column(left), Expr::Column(right)));
    if join.join_constraint == JoinConstraint::On
        && (join.on.is_empty() || join.null_equality == NullEquality::NullEqualsNull)
    {
        join.null_equality = NullEquality::NullEqualsNull;
        join.on.extend(keys);
    } else {
        for (left, right) in keys {
            let identity = binary_expr(left, BinaryOperator::IsNotDistinctFrom, right);
            join.filter = Some(match join.filter {
                Some(filter) => filter.and(identity),
                None => identity,
            });
        }
    }
    Ok(LogicalPlan::Join(join))
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::Schema;
    use datafusion_common::{DataFusionError, Spans, assert_contains};
    use datafusion_expr::expr::Exists;
    use datafusion_expr::logical_plan::builder::table_scan;
    use datafusion_expr::{
        LogicalPlanBuilder, Subquery, col, exists, lit, not_exists, out_ref_col,
    };

    use super::*;

    fn aliased_scan(alias: &str) -> Result<LogicalPlan> {
        table_scan(
            Some("source"),
            &Schema::new(vec![
                Field::new("cohort", DataType::Int32, false),
                Field::new("key", DataType::Int32, true),
            ]),
            None,
        )?
        .alias(alias)?
        .build()
    }

    fn filter(plan: LogicalPlan, predicate: Expr) -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(plan).filter(predicate)?.build()
    }

    fn operator(plan: &LoweredPlan) -> &Operator {
        let PlanNode::Operator(operator) = &plan.node else {
            panic!(
                "expected an operator carrying dependencies: {:?}",
                plan.node
            );
        };
        operator
    }

    fn dependent_input(plan: &LoweredPlan) -> &DependentJoin {
        let PlanNode::DependentJoin(join) = &operator(plan).inputs[0].node else {
            panic!("expected a dependent join as the input");
        };
        join
    }

    fn exists_mark(join: &DependentJoin) -> &Column {
        let DependentConsumer::Exists(mark) = &join.consumer else {
            panic!("expected an EXISTS consumer");
        };
        mark
    }

    fn free_ids(plan: &LoweredPlan) -> Vec<BindingId> {
        plan.free_bindings.keys().copied().collect()
    }

    #[test]
    fn sql_binding_uses_its_original_owner_after_slots_move() -> Result<()> {
        let original = Arc::clone(aliased_scan("p")?.schema());
        let reordered = Arc::new(DFSchema::new_with_metadata(
            (0..original.fields().len())
                .rev()
                .map(|slot| {
                    let (qualifier, field) = original.qualified_field(slot);
                    (qualifier.cloned(), Arc::clone(field))
                })
                .collect(),
            original.metadata().clone(),
        )?);
        let owner = BindingFrameId::allocate();
        let column = Column::from("p.key");
        let binding = OuterBinding {
            frame: owner,
            slot: 1,
        };
        let mut lowerer = Lowerer {
            outer_scopes: vec![
                Scope {
                    id: ScopeId(0),
                    schemas: vec![reordered],
                    pre_grouping_schemas: vec![None],
                    supplied_frame: Some((owner, Arc::clone(&original))),
                },
                Scope {
                    id: ScopeId(1),
                    schemas: vec![Arc::clone(&original)],
                    pre_grouping_schemas: vec![None],
                    supplied_frame: Some((
                        BindingFrameId::allocate(),
                        Arc::clone(&original),
                    )),
                },
            ],
            ..Default::default()
        };
        let reference = OuterReference {
            field: original.field(1),
            column: &column,
            binding: Some(binding),
        };
        assert_eq!(
            lowerer.resolve(&reference)?.0,
            BindingId {
                scope: ScopeId(0),
                slot: 0
            }
        );

        lowerer.outer_scopes[0].schemas.clear();
        let error = lowerer.resolve(&reference).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no longer visible in its binding frame"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn binds_nested_parent_and_grandparent() -> Result<()> {
        let leaf = filter(
            aliased_scan("i")?,
            col("i.key")
                .eq(out_ref_col(DataType::Int32, "m.key"))
                .and(col("i.cohort").eq(out_ref_col(DataType::Int32, "o.key"))),
        )?;
        let parent = filter(
            aliased_scan("m")?,
            col("m.cohort")
                .eq(out_ref_col(DataType::Int32, "o.cohort"))
                .and(exists(Arc::new(leaf))),
        )?;
        let pred = exists(Arc::new(parent));
        let Expr::Exists(Exists { subquery, .. }) = &pred else {
            unreachable!()
        };
        assert_eq!(
            subquery.outer_ref_columns,
            vec![out_ref_col(DataType::Int32, "o.cohort")],
        );
        let plan = filter(aliased_scan("o")?, pred)?;

        let lowered = lower(&plan)?;
        let outer = dependent_input(&lowered);
        let nested = dependent_input(&outer.subquery);
        let outer_cohort = BindingId {
            scope: outer.scope,
            slot: 0,
        };
        let outer_key = BindingId {
            scope: outer.scope,
            slot: 1,
        };
        let parent_key = BindingId {
            scope: nested.scope,
            slot: 1,
        };

        assert!(lowered.free_bindings.is_empty());
        assert!(outer.outer.free_bindings.is_empty());
        assert_eq!(free_ids(&outer.subquery), vec![outer_cohort, outer_key]);
        assert_eq!(
            free_ids(&operator(&outer.subquery).inputs[0]),
            vec![outer_key]
        );
        assert_eq!(free_ids(&nested.subquery), vec![outer_key, parent_key]);
        assert_eq!(
            operator(&nested.subquery).outer_references,
            BTreeMap::from([
                (ReferenceKey::Unbound(Column::from("m.key")), parent_key),
                (ReferenceKey::Unbound(Column::from("o.key")), outer_key),
            ]),
        );
        assert_eq!(
            outer.subquery.free_bindings[&outer_key].as_ref(),
            plan.schema().field(1).as_ref(),
        );
        assert_eq!(operator(&lowered).plan.schema(), plan.schema());
        Ok(())
    }

    #[test]
    fn binds_only_nested_captures_with_resolved_qualifiers() -> Result<()> {
        let leaf = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")).and(
                col("i.cohort")
                    .eq(out_ref_col(DataType::Int32, "catalog.schema.o.cohort")),
            ),
        )?;
        let parent = filter(aliased_scan("o")?, exists(Arc::new(leaf)))?;
        let pred = exists(Arc::new(parent));
        let Expr::Exists(exists) = &pred else {
            unreachable!()
        };
        assert!(exists.subquery.outer_ref_columns.is_empty());
        let plan = filter(aliased_scan("catalog.schema.o")?, pred)?;

        let lowered = lower(&plan)?;
        let outer = dependent_input(&lowered);
        let nested = dependent_input(&outer.subquery);
        let outer_cohort = BindingId {
            scope: outer.scope,
            slot: 0,
        };
        let parent_key = BindingId {
            scope: nested.scope,
            slot: 1,
        };
        assert_eq!(free_ids(&outer.subquery), vec![outer_cohort]);
        assert_eq!(free_ids(&nested.subquery), vec![outer_cohort, parent_key]);
        assert!(!outer.subquery.free_bindings[&outer_cohort].is_nullable());
        Ok(())
    }

    #[test]
    fn equal_subplans_have_distinct_scopes_and_marks() -> Result<()> {
        let inner = Arc::new(filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")),
        )?);
        let projection = LogicalPlanBuilder::from(aliased_scan("o")?)
            .project([
                exists(Arc::clone(&inner)).alias("present"),
                not_exists(inner).alias("absent"),
            ])?
            .build()?;
        let plan = LogicalPlanBuilder::from(projection.clone())
            .union(projection.clone())?
            .build()?;

        let lowered = lower(&plan)?;
        let arms = &operator(&lowered).inputs;
        let first = dependent_input(&arms[0]);
        let second = dependent_input(&arms[1]);
        assert_ne!(first.scope, second.scope);
        for arm in arms {
            let last = dependent_input(arm);
            let PlanNode::DependentJoin(previous) = &last.outer.node else {
                panic!("expected a separate dependent join for each occurrence");
            };
            let binding = BindingId {
                scope: last.scope,
                slot: 1,
            };
            assert_eq!(last.scope, previous.scope);
            assert_eq!(free_ids(&last.subquery), vec![binding]);
            assert_eq!(free_ids(&previous.subquery), vec![binding]);
            assert_ne!(exists_mark(last), exists_mark(previous));
            let field = last
                .schema
                .field_with_unqualified_name(&exists_mark(last).name)?;
            assert_eq!(field.data_type(), &DataType::Boolean);
            assert!(!field.is_nullable());
            let projected = &operator(arm).plan;
            assert_eq!(projected.schema(), projection.schema());
            assert_eq!(
                projected.expressions(),
                [
                    Expr::Column(exists_mark(previous).clone()).alias("present"),
                    Expr::Column(exists_mark(last).clone())
                        .not()
                        .alias("absent"),
                ],
            );
        }
        assert_ne!(exists_mark(first), exists_mark(second));
        Ok(())
    }

    #[test]
    fn rejects_unowned_reference() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "missing.key")),
        )?;
        let plan = filter(aliased_scan("o")?, exists(Arc::new(inner)))?;
        let error = lower(&plan).expect_err("reference has no enclosing owner");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "unowned outer reference missing.key");
        Ok(())
    }

    #[test]
    fn rejects_ambiguous_reference() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "key")),
        )?;
        let outer = LogicalPlanBuilder::from(aliased_scan("left_table")?)
            .cross_join(aliased_scan("right_table")?)?
            .build()?;
        let plan = filter(outer, exists(Arc::new(inner)))?;
        let error = lower(&plan).expect_err("both joined tables have a key");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "ambiguous outer reference key");
        Ok(())
    }

    #[test]
    fn binds_correlated_scalar_with_empty_summary() -> Result<()> {
        let inner = LogicalPlanBuilder::from(aliased_scan("i")?)
            .filter(col("i.key").eq(out_ref_col(DataType::Int32, "o.key")))?
            .project([col("i.key")])?
            .build()?;
        let scalar = Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(inner),
            outer_ref_columns: vec![],
            spans: Spans::new(),
        });
        let plan = LogicalPlanBuilder::from(aliased_scan("o")?)
            .project([scalar.alias("key")])?
            .build()?;
        let lowered = lower(&plan)?;
        let join = dependent_input(&lowered);
        assert!(matches!(join.consumer, DependentConsumer::Scalar { .. }));
        assert_eq!(join.subquery.free_bindings.len(), 1);
        assert!(lowered.free_bindings.is_empty());
        Ok(())
    }

    #[test]
    fn binds_lateral_body_to_left_input() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")),
        )?;
        let lateral = LogicalPlan::Subquery(Subquery {
            outer_ref_columns: inner.all_out_ref_exprs(),
            subquery: Arc::new(inner),
            spans: Spans::new(),
        });
        let plan = LogicalPlanBuilder::from(aliased_scan("o")?)
            .cross_join(lateral)?
            .build()?;
        let lowered = lower(&plan)?;
        assert!(lowered.free_bindings.is_empty());
        let PlanNode::DependentJoin(join) = lowered.node else {
            panic!("expected a dependent join");
        };
        assert!(matches!(join.consumer, DependentConsumer::Lateral { .. }));
        assert_eq!(
            free_ids(&join.subquery),
            vec![BindingId {
                scope: join.scope,
                slot: 1
            }]
        );
        Ok(())
    }

    #[test]
    fn rejects_outer_reference_summary_without_a_dependency() -> Result<()> {
        let predicate = Expr::Exists(Exists {
            subquery: Subquery {
                subquery: Arc::new(aliased_scan("i")?),
                outer_ref_columns: vec![out_ref_col(DataType::Int32, "o.key")],
                spans: Spans::new(),
            },
            negated: false,
        });
        let plan = filter(aliased_scan("o")?, predicate)?;
        let error = lower(&plan).expect_err("legacy correlation metadata would escape");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "outer reference summary");
        Ok(())
    }

    #[test]
    fn preserves_uncorrelated_subquery() -> Result<()> {
        let plan = filter(
            aliased_scan("o")?,
            exists(Arc::new(filter(aliased_scan("i")?, lit(true))?)),
        )?;
        let lowered = lower(&plan)?;
        let PlanNode::Ordinary(ordinary) = lowered.node else {
            panic!("uncorrelated EXISTS needed lowering");
        };
        assert_eq!(ordinary, plan);
        assert!(lowered.free_bindings.is_empty());
        Ok(())
    }
}
