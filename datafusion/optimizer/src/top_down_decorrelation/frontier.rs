// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};

use datafusion_common::arrow::datatypes::DataType;
use datafusion_common::metadata::FieldMetadata;
use datafusion_common::tree_node::{Transformed, TransformedResult};
use datafusion_common::{
    ExprSchema, JoinType, NullEquality, ScalarValue, internal_datafusion_err,
};
use datafusion_expr::expr::BinaryExpr;
use datafusion_expr::utils::{conjunction, split_conjunction};
use datafusion_expr::{
    Distinct, ExprSchemable, Filter, Join, JoinConstraint, Limit, MaterializedCteBuilder,
    Operator, Projection, Sort, SubqueryAlias, Union, lit,
};

use super::*;

mod consumers;
mod equality;

pub(super) fn rewrite(plan: LogicalPlan, index: &BindingIndex) -> Result<LogicalPlan> {
    if index.dependencies.is_empty() || !index.unresolved.is_empty() {
        return Ok(plan);
    }
    let plan = Arc::new(plan);
    let admission = if index.dependencies.iter().all(|dep| match &dep.consumer {
        Consumer::Exists { negated } => !negated,
        Consumer::Single { at_most_one } => {
            *at_most_one && !dep.accesses.is_empty() && dep.usage.guards.is_empty()
        }
        Consumer::Mark(_) => !dep.accesses.is_empty() && dep.usage.guards.is_empty(),
        Consumer::Apply(kind) => {
            matches!(kind, JoinType::Inner | JoinType::Left) && !dep.accesses.is_empty()
        }
    }) && finite(&plan, true, true)?
    {
        Admission::Bounded
    } else if let Some(join) = streaming_equality(&plan, index)? {
        Admission::StreamingEquality(join)
    } else {
        Admission::Original
    };

    let result = match admission {
        Admission::Bounded => {
            let mut frontier = Frontier::new(index, &plan)?;
            let result = frontier.rewrite(&plan, InputEdge::Root, None)?;
            if frontier.processed.len() != index.dependencies.len() {
                return internal_err!(
                    "top-down decorrelation left an unprocessed dependency"
                );
            }
            result.plan
        }
        Admission::StreamingEquality(join) => Arc::new(
            plan.as_ref()
                .clone()
                .transform_down(|node| match node {
                    LogicalPlan::Filter(filter)
                        if matches!(filter.predicate, Expr::Exists(_)) =>
                    {
                        Ok(Transformed::yes(LogicalPlan::Join(join.clone())))
                    }
                    _ => Ok(Transformed::no(node)),
                })
                .data()?,
        ),
        Admission::Original => return Ok(Arc::unwrap_or_clone(plan)),
    };
    if plan.schema().fields().len() != result.schema().fields().len() {
        return internal_err!("top-down decorrelation changed the public schema width");
    }
    OutputMap::checked(
        plan.schema(),
        result.schema(),
        (0..plan.schema().fields().len()).collect(),
        BTreeMap::new(),
    )?;
    Ok(Arc::unwrap_or_clone(result))
}

enum Admission {
    Bounded,
    StreamingEquality(Join),
    Original,
}

fn exact_type(data_type: &DataType) -> bool {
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
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
    )
}

// The eager bounded route can change which rows evaluate an expression.
// Restrict it to repeatable operations that cannot fail on those rows.
pub(super) fn total(expr: &Expr, schema: &DFSchema, outer: bool) -> Result<bool> {
    Ok(match expr {
        Expr::Column(_) | Expr::Literal(_, _) => true,
        Expr::OuterReferenceColumn(field, _) => outer && exact_type(field.data_type()),
        Expr::Alias(alias) => total(&alias.expr, schema, outer)?,
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        }) => {
            // The ordinary SQL Int64 addition kernel wraps on overflow.
            left.get_type(schema)? == DataType::Int64
                && right.get_type(schema)? == DataType::Int64
                && total(left, schema, outer)?
                && total(right, schema, outer)?
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
                    | Operator::And
                    | Operator::Or
                    | Operator::IsDistinctFrom
                    | Operator::IsNotDistinctFrom
            ) && total(left, schema, outer)?
                && total(right, schema, outer)?
                && exact_type(&left.get_type(schema)?)
                && left.get_type(schema)? == right.get_type(schema)?
        }
        Expr::IsNull(expr) | Expr::IsNotNull(expr) | Expr::Not(expr) => {
            total(expr, schema, outer)?
        }
        Expr::Cast(cast) => {
            total(&cast.expr, schema, outer)?
                && (cast.expr.get_type(schema)? == cast.field.data_type().clone()
                    || cast.expr.get_type(schema)? == DataType::Null)
        }
        _ => false,
    })
}

fn unalias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn finite(plan: &LogicalPlan, dependencies: bool, outside: bool) -> Result<bool> {
    match plan {
        LogicalPlan::Values(values) => {
            for expr in values.values.iter().flatten() {
                if !total(expr, &values.schema, dependencies)? {
                    return Ok(false);
                }
            }
        }
        LogicalPlan::EmptyRelation(_) | LogicalPlan::SubqueryAlias(_) => {}
        LogicalPlan::Projection(projection) => {
            for expr in &projection.expr {
                if dependencies
                    && let Some((subquery, consumer)) =
                        Consumer::from_expr(unalias(expr))?
                {
                    match consumer {
                        Consumer::Single { at_most_one: true }
                            if subquery.subquery.schema().fields().len() == 1 => {}
                        Consumer::Mark(mark)
                            if matches!(
                                mark.comparison,
                                Operator::Eq
                                    | Operator::NotEq
                                    | Operator::Lt
                                    | Operator::LtEq
                                    | Operator::Gt
                                    | Operator::GtEq
                            ) && mark.left.len()
                                == subquery.subquery.schema().fields().len() =>
                        {
                            for (expr, field) in
                                mark.left.iter().zip(subquery.subquery.schema().fields())
                            {
                                if !total(expr, projection.input.schema(), true)?
                                    || !exact_type(field.data_type())
                                    || &expr.get_type(projection.input.schema())?
                                        != field.data_type()
                                {
                                    return Ok(false);
                                }
                            }
                        }
                        _ => return Ok(false),
                    }
                    if !finite(&subquery.subquery, true, false)? {
                        return Ok(false);
                    }
                } else if !total(expr, projection.input.schema(), dependencies)? {
                    return Ok(false);
                }
            }
        }
        LogicalPlan::Filter(filter) => {
            for expr in split_conjunction(&filter.predicate) {
                if let Expr::Exists(exists) = expr {
                    if !dependencies
                        || exists.negated
                        || !finite(&exists.subquery.subquery, dependencies, false)?
                    {
                        return Ok(false);
                    }
                } else if !total(expr, filter.input.schema(), dependencies)? {
                    return Ok(false);
                }
            }
            // A shared left bag has no order guarantee. An explicit sort can
            // surround this rewrite but cannot be absorbed into that bag.
            return finite(&filter.input, dependencies, false);
        }
        LogicalPlan::Join(join)
            if dependencies && lateral_subquery(&join.right).is_some() =>
        {
            let subquery = lateral_subquery(&join.right).expect("matched lateral join");
            return Ok(matches!(join.join_type, JoinType::Inner | JoinType::Left)
                && join.on.is_empty()
                && join.filter.as_ref().is_none_or(|filter| {
                    matches!(filter, Expr::Literal(ScalarValue::Boolean(Some(true)), _))
                })
                && finite(&join.left, true, false)?
                && finite(&subquery.subquery, true, false)?);
        }
        LogicalPlan::Join(join)
            if join.join_type == JoinType::Inner
                && join.on.is_empty()
                && join.filter.is_none() =>
        {
            return Ok(
                finite(&join.left, false, false)? && finite(&join.right, false, false)?
            );
        }
        LogicalPlan::Limit(_) | LogicalPlan::Sort(_) if outside => {
            let mut safe = true;
            let inputs = plan.inputs();
            plan.apply_expressions(|expr| {
                safe &= total(expr, inputs[0].schema(), false)?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            if !safe {
                return Ok(false);
            }
        }
        _ => return Ok(false),
    }
    for input in plan.inputs() {
        if !finite(input, dependencies, outside)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn streaming_equality(plan: &LogicalPlan, index: &BindingIndex) -> Result<Option<Join>> {
    let [dependency] = index.dependencies.as_slice() else {
        return Ok(None);
    };
    if !matches!(dependency.consumer, Consumer::Exists { negated: false }) {
        return Ok(None);
    }
    let mut outer = plan;
    let filter = loop {
        match outer {
            LogicalPlan::Filter(filter)
                if matches!(filter.predicate, Expr::Exists(_)) =>
            {
                break filter;
            }
            LogicalPlan::Projection(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_) => outer = outer.inputs()[0],
            _ => return Ok(None),
        }
    };
    let mut source = filter.input.as_ref();
    while matches!(
        source,
        LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_)
    ) {
        source = source.inputs()[0];
    }
    if !matches!(source, LogicalPlan::TableScan(_)) {
        return Ok(None);
    }

    let mut inner = dependency.right.plan.as_ref();
    while let LogicalPlan::Projection(projection) = inner {
        for expr in &projection.expr {
            if !total(expr, projection.input.schema(), false)? {
                return Ok(None);
            }
        }
        inner = &projection.input;
    }
    let LogicalPlan::Filter(inner) = inner else {
        return Ok(None);
    };
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = &inner.predicate
    else {
        return Ok(None);
    };
    let ((Expr::Column(local), Expr::OuterReferenceColumn(field, capture))
    | (Expr::OuterReferenceColumn(field, capture), Expr::Column(local))) =
        (left.as_ref(), right.as_ref())
    else {
        return Ok(None);
    };
    if !exact_type(field.data_type())
        || field.data_type() != inner.input.schema().field_from_column(local)?.data_type()
        || !finite(&inner.input, false, false)?
    {
        return Ok(None);
    }
    let capture = filter.input.schema().index_of_column(capture)?;
    if filter.input.schema().field(capture).data_type() != field.data_type() {
        return Ok(None);
    }
    // RightSemi probes the outer while the finite inner is the build side.
    Join::try_new(
        Arc::clone(&inner.input),
        Arc::clone(&filter.input),
        vec![(
            Expr::Column(local.clone()),
            column_at(filter.input.schema(), capture),
        )],
        None,
        JoinType::RightSemi,
        JoinConstraint::On,
        NullEquality::NullEqualsNothing,
        false,
    )
    .map(Some)
}

struct Domain {
    scan: RewrittenSubtree,
}

struct Frontier<'a> {
    index: &'a BindingIndex,
    operators: BTreeMap<InputEdge, OperatorId>,
    owners: BTreeMap<OperatorId, Vec<usize>>,
    accesses: BTreeMap<Binding, Vec<OperatorId>>,
    names: HashSet<String>,
    next_name: usize,
    processed: BTreeSet<usize>,
}

impl<'a> Frontier<'a> {
    fn new(index: &'a BindingIndex, plan: &LogicalPlan) -> Result<Self> {
        let operators = index
            .operators
            .iter()
            .enumerate()
            .map(|(id, occurrence)| (occurrence.input, OperatorId(id)))
            .collect();
        let mut owners = BTreeMap::<_, Vec<_>>::new();
        let mut accesses = BTreeMap::<_, Vec<_>>::new();
        for (id, dependency) in index.dependencies.iter().enumerate() {
            owners
                .entry(dependency.owner.operator)
                .or_default()
                .push(id);
            for access in dependency.accesses.values().flatten() {
                accesses
                    .entry(access.binding)
                    .or_default()
                    .push(access.at.operator);
            }
        }
        for operators in accesses.values_mut() {
            operators.sort_unstable();
        }
        let mut names = HashSet::new();
        plan.apply_with_subqueries(|node| {
            names.extend(
                node.schema()
                    .fields()
                    .iter()
                    .map(|field| field.name().clone()),
            );
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Self {
            index,
            operators,
            owners,
            accesses,
            names,
            next_name: 0,
            processed: BTreeSet::new(),
        })
    }

    fn name(&mut self) -> String {
        loop {
            self.next_name += 1;
            let candidate = format!("__datafusion_binding_{}", self.next_name);
            if self.names.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn rewrite(
        &mut self,
        plan: &Arc<LogicalPlan>,
        edge: InputEdge,
        domain: Option<&Domain>,
    ) -> Result<RewrittenSubtree> {
        let operator = *self.operators.get(&edge).ok_or_else(|| {
            internal_datafusion_err!("missing original occurrence at {edge:?}")
        })?;
        let end = self.index.operators[operator.0].end;
        let active = domain.filter(|domain| {
            domain.scan.output.representatives.keys().any(|binding| {
                self.accesses.get(binding).is_some_and(|accesses| {
                    accesses
                        .get(accesses.partition_point(|access| *access < operator))
                        .is_some_and(|&access| access < end)
                })
            })
        });
        let pending = self.owners.range(operator..end).next().is_some();
        let result = if !pending && active.is_none() {
            RewrittenSubtree::unchanged(plan)?
        } else {
            self.rewrite_node(plan, operator, active)?
        };
        match (active, domain) {
            (None, Some(domain)) => {
                let representatives = append_bindings(&result, &domain.scan);
                let joined = cross_join(result.plan, Arc::clone(&domain.scan.plan))?;
                checked(plan, joined, representatives)
            }
            _ => Ok(result),
        }
    }

    fn rewrite_node(
        &mut self,
        plan: &Arc<LogicalPlan>,
        operator: OperatorId,
        domain: Option<&Domain>,
    ) -> Result<RewrittenSubtree> {
        let child = |this: &mut Self, plan, ordinal| {
            this.rewrite(plan, InputEdge::Child(operator, ordinal), domain)
        };
        match plan.as_ref() {
            LogicalPlan::Filter(filter) => {
                let mut result = child(self, &filter.input, 0)?;
                let mut clauses = Vec::new();
                for predicate in split_conjunction(&filter.predicate) {
                    if !matches!(predicate, Expr::Exists(_)) {
                        clauses.push(self.bind(predicate, operator, &result)?);
                    }
                }
                if let Some(predicate) = conjunction(clauses) {
                    result.plan = Arc::new(LogicalPlan::Filter(Filter::try_new(
                        predicate,
                        result.plan,
                    )?));
                }
                if let Some(owners) = self.owners.get(&operator).cloned() {
                    for dependency in owners {
                        result = self.exists(plan, result, dependency)?;
                    }
                }
                Ok(result)
            }
            LogicalPlan::Projection(projection) => {
                let mut result = child(self, &projection.input, 0)?;
                let mut expressions = Vec::with_capacity(projection.expr.len());
                let owners = self.owners.get(&operator).cloned().unwrap_or_default();
                let mut owners = owners.into_iter().peekable();
                for (slot, expression) in projection.expr.iter().enumerate() {
                    if let Some(&id) = owners.peek()
                        && self.index.dependencies[id].usage.root == slot
                    {
                        owners.next();
                        let (rewritten, value) = self.projected_consumer(result, id)?;
                        result = rewritten;
                        expressions.push(value);
                    } else {
                        expressions.push(self.bind(expression, operator, &result)?);
                    }
                }
                project(plan, expressions, &result)
            }
            LogicalPlan::Join(join) => {
                let left = child(self, &join.left, 0)?;
                let id = self
                    .owners
                    .get(&operator)
                    .and_then(|ids| ids.first())
                    .copied()
                    .ok_or_else(|| {
                        internal_datafusion_err!("missing lateral consumer")
                    })?;
                self.lateral(plan, join, left, id)
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let result = child(self, &alias.input, 0)?;
                let aliased = LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(
                    result.plan,
                    alias.alias.clone(),
                )?);
                checked(plan, aliased, result.output.representatives)
            }
            LogicalPlan::Values(values) => {
                let Some(domain) = domain else {
                    return internal_err!("correlated VALUES has no binding domain");
                };
                let mut rows = values
                    .values
                    .iter()
                    .map(|row| {
                        let expressions = row
                            .iter()
                            .map(|expr| self.bind(expr, operator, &domain.scan))
                            .collect::<Result<Vec<_>>>()?;
                        project(plan, expressions, &domain.scan)
                    })
                    .collect::<Result<Vec<_>>>()?;
                if rows.len() == 1 {
                    return Ok(rows.swap_remove(0));
                }
                let representatives = rows
                    .first()
                    .ok_or_else(|| internal_datafusion_err!("empty correlated VALUES"))?
                    .output
                    .representatives
                    .clone();
                let inputs = rows.into_iter().map(|row| row.plan).collect();
                checked(
                    plan,
                    LogicalPlan::Union(Union::try_new(inputs)?),
                    representatives,
                )
            }
            LogicalPlan::Limit(Limit { input, .. })
            | LogicalPlan::Sort(Sort { input, .. }) => {
                let result = child(self, input, 0)?;
                let rewritten = plan.with_new_exprs(
                    plan.expressions(),
                    vec![Arc::unwrap_or_clone(result.plan)],
                )?;
                checked(plan, rewritten, BTreeMap::new())
            }
            _ => internal_err!("missing admitted top-down decorrelation operator"),
        }
    }

    fn bind(
        &self,
        expression: &Expr,
        operator: OperatorId,
        input: &RewrittenSubtree,
    ) -> Result<Expr> {
        expression
            .clone()
            .transform_up(|expr| {
                let Expr::OuterReferenceColumn(field, column) = &expr else {
                    return Ok(Transformed::no(expr));
                };
                let binding = self.binding(operator, field, column)?;
                Ok(Transformed::yes(representative(input, binding)?))
            })
            .data()
    }

    fn binding(
        &self,
        operator: OperatorId,
        field: &FieldRef,
        column: &Column,
    ) -> Result<&Binding> {
        self.index
            .references
            .get(&operator)
            .and_then(|references| references.get(&(Arc::as_ptr(field), column.clone())))
            .ok_or_else(|| {
                internal_datafusion_err!("missing resolved outer reference {column}")
            })
    }
}

pub(super) fn column_at(schema: &DFSchema, slot: usize) -> Expr {
    let (relation, field) = schema.qualified_field(slot);
    Expr::Column(Column::new(relation.cloned(), field.name()))
}

fn representative(input: &RewrittenSubtree, binding: &Binding) -> Result<Expr> {
    let slot = input.output.representatives.get(binding).ok_or_else(|| {
        internal_datafusion_err!("missing representative for binding {binding:?}")
    })?;
    Ok(column_at(input.plan.schema(), *slot))
}

fn binding_keys(
    left: &LogicalPlan,
    right: &RewrittenSubtree,
    slots: &BTreeMap<Binding, usize>,
) -> Result<Vec<(Expr, Expr)>> {
    slots
        .iter()
        .map(|(binding, &slot)| {
            Ok((
                column_at(left.schema(), slot),
                representative(right, binding)?,
            ))
        })
        .collect()
}

fn checked(
    original: &LogicalPlan,
    rewritten: LogicalPlan,
    representatives: BTreeMap<Binding, usize>,
) -> Result<RewrittenSubtree> {
    let output = OutputMap::checked(
        original.schema(),
        rewritten.schema(),
        (0..original.schema().fields().len()).collect(),
        representatives,
    )?;
    Ok(RewrittenSubtree {
        plan: Arc::new(rewritten),
        output,
    })
}

fn append_bindings(
    left: &RewrittenSubtree,
    right: &RewrittenSubtree,
) -> BTreeMap<Binding, usize> {
    let mut representatives = left.output.representatives.clone();
    let width = left.plan.schema().fields().len();
    representatives.extend(
        right
            .output
            .representatives
            .iter()
            .map(|(&key, &slot)| (key, width + slot)),
    );
    representatives
}

fn project(
    original: &LogicalPlan,
    expressions: Vec<Expr>,
    input: &RewrittenSubtree,
) -> Result<RewrittenSubtree> {
    let schema = original.schema();
    if expressions.len() != schema.fields().len() {
        return internal_err!(
            "top-down decorrelation changed the visible projection width"
        );
    }
    let mut expressions = expressions
        .into_iter()
        .zip(schema.iter())
        .map(|(expr, (relation, field))| {
            let (expr_relation, name) = expr.qualified_name();
            if expr_relation.as_ref() == relation && &name == field.name() {
                expr
            } else {
                let metadata = (!field.metadata().is_empty())
                    .then(|| FieldMetadata::from(field.metadata().clone()));
                expr.unalias().alias_qualified_with_metadata(
                    relation.cloned(),
                    field.name(),
                    metadata,
                )
            }
        })
        .collect::<Vec<_>>();
    let mut fields = schema
        .iter()
        .map(|(relation, field)| (relation.cloned(), Arc::clone(field)))
        .collect::<Vec<_>>();
    let mut representatives = BTreeMap::new();
    for (&binding, &slot) in &input.output.representatives {
        let (relation, field) = input.plan.schema().qualified_field(slot);
        representatives.insert(binding, fields.len());
        fields.push((relation.cloned(), Arc::clone(field)));
        expressions.push(column_at(input.plan.schema(), slot));
    }
    let schema = if representatives.is_empty() {
        Arc::clone(schema)
    } else {
        Arc::new(DFSchema::new_with_metadata(
            fields,
            schema.as_ref().metadata().clone(),
        )?)
    };
    let projection = LogicalPlan::Projection(Projection::try_new_with_schema(
        expressions,
        Arc::clone(&input.plan),
        schema,
    )?);
    checked(original, projection, representatives)
}

fn cross_join(left: Arc<LogicalPlan>, right: Arc<LogicalPlan>) -> Result<LogicalPlan> {
    Join::try_new(
        left,
        right,
        Vec::new(),
        None,
        JoinType::Inner,
        JoinConstraint::On,
        NullEquality::NullEqualsNothing,
        false,
    )
    .map(LogicalPlan::Join)
}

fn semi_join(
    left: Arc<LogicalPlan>,
    right: Arc<LogicalPlan>,
    on: Vec<(Expr, Expr)>,
    null_equality: NullEquality,
) -> Result<LogicalPlan> {
    let filter = on.is_empty().then(|| lit(true));
    Join::try_new(
        left,
        right,
        on,
        filter,
        JoinType::LeftSemi,
        JoinConstraint::On,
        null_equality,
        false,
    )
    .map(LogicalPlan::Join)
}
