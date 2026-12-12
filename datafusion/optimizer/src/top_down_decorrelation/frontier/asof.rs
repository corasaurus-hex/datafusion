// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;
use datafusion_expr::{AsOfMatch, TableScan, when};
use indexmap::IndexSet;

pub(super) enum AsOfInput {
    Direct(RewrittenSubtree),
    KeyedDomain,
    Domain,
}

struct DirectInput {
    plan: Arc<LogicalPlan>,
    keys: Vec<Comparison>,
    bounds: Vec<Comparison>,
    guard: Option<Expr>,
}

struct FlatInput<'a> {
    source: &'a Arc<LogicalPlan>,
    path: Vec<(&'a LogicalPlan, OperatorId)>,
}

struct Comparison {
    left: Expr,
    op: Operator,
    right: Expr,
}

fn asof_total(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    total_with_consumers(expr, schema, Totality::DirectAsOf, &|_| Ok(false))
}

fn asof_comparison<'a>(
    predicate: &'a Expr,
    schema: &DFSchema,
) -> Result<Option<(&'a Expr, Operator, &'a Expr)>> {
    let Expr::BinaryExpr(expr) = predicate else {
        return Ok(None);
    };
    let (left, op, right) =
        match (expr.left.contains_outer(), expr.right.contains_outer()) {
            (true, false) => (expr.left.as_ref(), expr.op, expr.right.as_ref()),
            (false, true) => {
                let Some(op) = expr.op.swap() else {
                    return Ok(None);
                };
                (expr.right.as_ref(), op, expr.left.as_ref())
            }
            _ => return Ok(None),
        };
    if left.any_column_refs() || !right.any_column_refs() {
        return Ok(None);
    }
    let left_type = left.get_type(schema)?;
    let right_type = right.get_type(schema)?;
    let supported = match op {
        Operator::Eq => {
            matches!(left, Expr::OuterReferenceColumn(..))
                && matches!(right, Expr::Column(_))
                && exact_type(&left_type)
                && left_type == right_type
        }
        Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => {
            AsOfJoin::supports_bound(&left_type, &right_type)
                && asof_total(left, schema)?
                && asof_total(right, schema)?
        }
        _ => false,
    };
    Ok(supported.then_some((left, op, right)))
}

fn flat_child(
    plan: &LogicalPlan,
    side: JoinSide,
) -> Result<Option<(&Arc<LogicalPlan>, bool)>> {
    Ok(match plan {
        LogicalPlan::SubqueryAlias(alias) => Some((&alias.input, false)),
        LogicalPlan::Projection(projection) => {
            let mut requires_direct = false;
            for expr in &projection.expr {
                let schema = projection.input.schema();
                if total(expr, schema, false)? {
                    continue;
                }
                if expr.contains_outer() || !asof_total(expr, schema)? {
                    return Ok(None);
                }
                requires_direct = true;
            }
            Some((&projection.input, requires_direct))
        }
        LogicalPlan::Filter(filter) => {
            let schema = filter.input.schema();
            let mut requires_direct = false;
            for predicate in split_conjunction(&filter.predicate) {
                if total(predicate, schema, true)? {
                    continue;
                }
                if side != JoinSide::Right
                    || asof_comparison(predicate, schema)?.is_none()
                {
                    return Ok(None);
                }
                requires_direct = true;
            }
            Some((&filter.input, requires_direct))
        }
        _ => None,
    })
}

pub(super) enum DeferredInput<'a> {
    Scan(&'a TableScan),
    Direct,
}

// A projection or comparison may be safe for a direct search without
// proving that a distinct binding relation would preserve it.
pub(super) fn deferred_input(
    mut plan: &LogicalPlan,
    side: JoinSide,
) -> Result<Option<DeferredInput<'_>>> {
    let mut requires_direct = false;
    while let Some((child, direct)) = flat_child(plan, side)? {
        requires_direct |= direct;
        plan = child;
    }
    Ok(match plan {
        LogicalPlan::TableScan(scan)
            if scan.filters.is_empty() && scan.source.cte_work_table_name().is_none() =>
        {
            if scan.source.is_bounded_memory_scan() {
                requires_direct.then_some(DeferredInput::Direct)
            } else {
                Some(DeferredInput::Scan(scan))
            }
        }
        LogicalPlan::Values(_)
            if requires_direct
                && finite(plan, false, false, BoundedAdmission::default())? =>
        {
            Some(DeferredInput::Direct)
        }
        _ => None,
    })
}

impl<'a> Frontier<'a> {
    pub(super) fn asof_input(
        &mut self,
        original: &LogicalPlan,
        join: &AsOfJoin,
        left: &RewrittenSubtree,
        id: usize,
    ) -> Result<AsOfInput> {
        let dependency = &self.index.dependencies[id];
        let mut input = AsOfInput::Domain;
        if !dependency.accesses.is_empty()
            && let Some(path) = self.flat_asof_input(id)?
        {
            input = if let Some(candidate) = self.direct_asof_input(id, path, left)?
                && let Some(result) = self.direct_asof(original, join, left, candidate)?
            {
                AsOfInput::Direct(result)
            } else {
                AsOfInput::KeyedDomain
            };
        }
        for (operand, side) in [
            (&join.left, JoinSide::Left),
            (&dependency.right.plan, JoinSide::Right),
        ] {
            let Some(requirement) = deferred_input(operand, side)? else {
                continue;
            };
            if !matches!(input, AsOfInput::Direct(_)) || dependency.parent.is_some() {
                return unsupported_lateral_asof();
            }
            if let DeferredInput::Scan(scan) = requirement
                && !scan.source.supports_single_bounded_scan()
            {
                return unsupported_lateral_asof();
            }
        }
        Ok(input)
    }

    // Neither splitting the domain by key nor moving a predicate into the
    // search may cross row selection such as LIMIT or window ranking.
    fn flat_asof_input(&self, id: usize) -> Result<Option<FlatInput<'a>>> {
        let mut source = &self.index.dependencies[id].right.plan;
        let mut edge = InputEdge::Dependent(id);
        let mut path = vec![];
        while let Some((input, _)) = flat_child(source, JoinSide::Right)? {
            let operator = self.operators[&edge];
            path.push((source.as_ref(), operator));
            source = input;
            edge = InputEdge::Child(operator, 0);
        }
        if !matches!(
            source.as_ref(),
            LogicalPlan::TableScan(_) | LogicalPlan::Values(_)
        ) {
            return Ok(None);
        }
        Ok(Some(FlatInput { source, path }))
    }

    fn asof_left(
        &self,
        expr: &Expr,
        operator: OperatorId,
        owner: Evaluation,
        left: &RewrittenSubtree,
    ) -> Result<Option<Expr>> {
        let bound = expr
            .clone()
            .transform_up(|expr| {
                if let Expr::OuterReferenceColumn(field, column) = &expr {
                    let binding = self.binding(operator, field, column)?;
                    if binding.owner == owner
                        && let BindingSlot::Value(slot) = binding.slot
                    {
                        return Ok(Transformed::yes(column_at(
                            left.plan.schema(),
                            left.output.visible[slot],
                        )));
                    }
                }
                Ok(Transformed::no(expr))
            })?
            .data;
        Ok((!bound.contains_outer()).then_some(bound))
    }

    fn project_asof_operands<'b>(
        &mut self,
        mut plan: Arc<LogicalPlan>,
        layer: Option<&LogicalPlan>,
        operands: impl Iterator<Item = &'b mut Expr>,
    ) -> Result<Arc<LogicalPlan>> {
        let projection = match layer {
            Some(LogicalPlan::Projection(p)) => Some(p),
            _ => None,
        };
        let width =
            projection.map_or_else(|| plan.schema().fields().len(), |p| p.expr.len());
        let mut extra = IndexSet::new();
        let mut slots = vec![];
        for operand in operands {
            // Resolve before renaming. An output can have a different name
            // from its input or reuse the name of another input.
            let existing = match projection {
                Some(p) => p.expr.iter().position(|e| unalias(e) == operand),
                None => match operand {
                    Expr::Column(c) => Some(plan.schema().index_of_column(c)?),
                    _ => None,
                },
            };
            let slot =
                existing.unwrap_or_else(|| width + extra.insert_full(operand.clone()).0);
            slots.push((operand, slot));
        }
        if projection.is_some() || !extra.is_empty() {
            let mut expressions = match projection {
                Some(p) => p.expr.clone(),
                None => plan
                    .schema()
                    .columns()
                    .into_iter()
                    .map(Expr::Column)
                    .collect(),
            };
            expressions.extend(extra.into_iter().map(|expr| expr.alias(self.name())));
            plan = Arc::new(LogicalPlan::Projection(Projection::try_new(
                expressions,
                plan,
            )?));
        }
        if let Some(LogicalPlan::SubqueryAlias(alias)) = layer {
            plan = Arc::new(LogicalPlan::SubqueryAlias(alias.with_input(plan)?));
        }
        for (operand, slot) in slots {
            *operand = column_at(plan.schema(), slot);
        }
        Ok(plan)
    }

    fn direct_asof_input(
        &mut self,
        id: usize,
        input: FlatInput<'_>,
        left: &RewrittenSubtree,
    ) -> Result<Option<DirectInput>> {
        if self.join_applies.contains(&id)
            || deferred_input(input.source, JoinSide::Right)?.is_none()
                && !finite(
                    input.source,
                    false,
                    false,
                    BoundedAdmission {
                        memory_scans: true,
                        speculative: true,
                        ..BoundedAdmission::default()
                    },
                )?
        {
            return Ok(None);
        }
        let owner = self.index.dependencies[id].owner;
        let mut plan = Arc::clone(input.source);
        let mut keys = vec![];
        let mut bounds = vec![];
        let mut guards = vec![];
        for (node, operator) in input.path.into_iter().rev() {
            plan = match node {
                LogicalPlan::Filter(filter) => {
                    let schema = filter.input.schema();
                    let mut local = vec![];
                    for predicate in split_conjunction(&filter.predicate) {
                        if !predicate.contains_outer() {
                            local.push(predicate.clone());
                            continue;
                        }
                        if !predicate.any_column_refs() {
                            let Some(guard) =
                                self.asof_left(predicate, operator, owner, left)?
                            else {
                                return Ok(None);
                            };
                            guards.push(guard);
                            continue;
                        }
                        let Some((outer, op, right)) =
                            asof_comparison(predicate, schema)?
                        else {
                            return Ok(None);
                        };
                        let Some(left) = self.asof_left(outer, operator, owner, left)?
                        else {
                            return Ok(None);
                        };
                        let comparison = Comparison {
                            left,
                            op,
                            right: right.clone(),
                        };
                        if comparison.op == Operator::Eq {
                            keys.push(comparison);
                        } else {
                            bounds.push(comparison);
                        }
                    }
                    if let Some(predicate) = conjunction(local) {
                        Arc::new(LogicalPlan::Filter(Filter::try_new(predicate, plan)?))
                    } else {
                        plan
                    }
                }
                LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) => self
                    .project_asof_operands(
                        plan,
                        Some(node),
                        keys.iter_mut().chain(&mut bounds).map(|c| &mut c.right),
                    )?,
                _ => unreachable!("flat ASOF input"),
            };
        }
        if keys.is_empty() && bounds.is_empty() {
            return Ok(None);
        }
        Ok(Some(DirectInput {
            plan,
            keys,
            bounds,
            guard: conjunction(guards),
        }))
    }

    fn direct_asof(
        &mut self,
        original: &LogicalPlan,
        join: &AsOfJoin,
        left: &RewrittenSubtree,
        input: DirectInput,
    ) -> Result<Option<RewrittenSubtree>> {
        if !left.output.representatives.is_empty() {
            return Ok(None);
        }
        let DirectInput {
            plan,
            mut keys,
            mut bounds,
            guard,
        } = input;
        let plan = self.project_asof_operands(
            plan,
            Some(&join.right),
            keys.iter_mut().chain(&mut bounds).map(|c| &mut c.right),
        )?;
        let right = checked(&join.right, Arc::unwrap_or_clone(plan), BTreeMap::new())?;
        let mut left = RewrittenSubtree {
            plan: Arc::clone(&left.plan),
            output: left.output.clone(),
        };
        for bound in join.bounds.iter() {
            let Expr::Column(column) = &bound.right else {
                return Ok(None);
            };
            let slot = join.right.schema().index_of_column(column)?;
            bounds.push(Comparison {
                left: bound.left.clone(),
                op: bound.op,
                right: column_at(right.plan.schema(), right.output.visible[slot]),
            });
        }
        let upper = |op| matches!(op, Operator::Gt | Operator::GtEq);
        if let Some(first) = bounds.first()
            && bounds
                .iter()
                .skip(1)
                .any(|b| b.right != first.right || upper(b.op) != upper(first.op))
        {
            return Ok(None);
        }
        if let Some(guard) = guard {
            if bounds.is_empty() && join.join_constraint == JoinConstraint::Using {
                // USING must keep both original key names. On an equal key
                // the inclusive bound succeeds exactly when its guard is true.
                let key = &keys[0];
                bounds.push(Comparison {
                    left: key.left.clone(),
                    op: Operator::GtEq,
                    right: key.right.clone(),
                });
            }
            // A false or unknown guard removes candidates, never the request.
            let guarded = bounds.first_mut().unwrap_or_else(|| &mut keys[0]);
            guarded.left = when(guard, guarded.left.clone()).end()?;
        }
        left.plan = self.project_asof_operands(
            left.plan,
            None,
            keys.iter_mut().chain(&mut bounds).map(|c| &mut c.left),
        )?;
        let mut on = join.on.clone();
        for key in keys {
            let pair = (key.left, key.right);
            if !on.contains(&pair) {
                // Adding a key would change the names exposed by USING.
                if join.join_constraint == JoinConstraint::Using {
                    return Ok(None);
                }
                on.push(pair);
            }
        }
        let bounds = bounds
            .into_iter()
            .map(|b| AsOfMatch::new(b.left, b.op, b.right))
            .collect();
        let result = AsOfJoin::try_new(
            Arc::clone(&left.plan),
            Arc::clone(&right.plan),
            on,
            *join.match_condition.clone(),
            join.join_constraint,
        )?
        .with_bounds(bounds)?;
        self.join_output(
            original,
            JoinType::Left,
            &left,
            &right,
            LogicalPlan::AsOfJoin(result),
        )
        .map(Some)
    }
}
