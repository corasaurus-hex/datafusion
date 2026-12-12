// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;
use datafusion_expr::{AsOfMatch, TableScan, when};

pub(super) enum AsOfInput {
    Direct(RewrittenSubtree),
    KeyedDomain,
    Domain,
}

struct DirectInput {
    plan: Arc<LogicalPlan>,
    keys: Vec<Comparison>,
    bound: Option<Comparison>,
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

    fn asof_slot(&mut self, plan: &mut Arc<LogicalPlan>, expr: &Expr) -> Result<usize> {
        if let Expr::Column(column) = expr {
            return plan.schema().index_of_column(column);
        }
        let mut expressions: Vec<_> = plan
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        let slot = expressions.len();
        expressions.push(expr.clone().alias(self.name()));
        *plan = Arc::new(LogicalPlan::Projection(Projection::try_new(
            expressions,
            Arc::clone(plan),
        )?));
        Ok(slot)
    }

    fn asof_alias<'b>(
        &mut self,
        mut plan: Arc<LogicalPlan>,
        alias: Option<&SubqueryAlias>,
        comparisons: impl Iterator<Item = &'b mut Comparison>,
    ) -> Result<Arc<LogicalPlan>> {
        let mut slots = vec![];
        for comparison in comparisons {
            let slot = self.asof_slot(&mut plan, &comparison.right)?;
            slots.push((comparison, slot));
        }
        if let Some(alias) = alias {
            plan = Arc::new(LogicalPlan::SubqueryAlias(alias.with_input(plan)?));
        }
        for (comparison, slot) in slots {
            comparison.right = column_at(plan.schema(), slot);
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
        let mut bound = None;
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
                        } else if bound.replace(comparison).is_some() {
                            return Ok(None);
                        }
                    }
                    if let Some(predicate) = conjunction(local) {
                        Arc::new(LogicalPlan::Filter(Filter::try_new(predicate, plan)?))
                    } else {
                        plan
                    }
                }
                LogicalPlan::Projection(projection) => {
                    let mut expr = projection.expr.clone();
                    // Keep omitted predicate columns private. Reuse an output
                    // slot even if the query gave it a different name.
                    let mut slots = vec![];
                    for comparison in keys.iter_mut().chain(&mut bound) {
                        let slot = expr
                            .iter()
                            .position(|e| unalias(e) == &comparison.right)
                            .unwrap_or_else(|| {
                                expr.push(comparison.right.clone().alias(self.name()));
                                expr.len() - 1
                            });
                        slots.push((comparison, slot));
                    }
                    let projection = Projection::try_new(expr, plan)?;
                    for (comparison, slot) in slots {
                        comparison.right = column_at(&projection.schema, slot);
                    }
                    Arc::new(LogicalPlan::Projection(projection))
                }
                LogicalPlan::SubqueryAlias(alias) => {
                    self.asof_alias(plan, Some(alias), keys.iter_mut().chain(&mut bound))?
                }
                _ => unreachable!("flat ASOF input"),
            };
        }
        if keys.is_empty() && bound.is_none() {
            return Ok(None);
        }
        Ok(Some(DirectInput {
            plan,
            keys,
            bound,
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
        if join.bound.is_some() || !left.output.representatives.is_empty() {
            return Ok(None);
        }
        let DirectInput {
            plan,
            mut keys,
            mut bound,
            guard,
        } = input;
        let alias = match join.right.as_ref() {
            LogicalPlan::SubqueryAlias(alias) => Some(alias),
            _ => None,
        };
        let plan = self.asof_alias(plan, alias, keys.iter_mut().chain(&mut bound))?;
        let right = checked(&join.right, Arc::unwrap_or_clone(plan), BTreeMap::new())?;
        let mut left = RewrittenSubtree {
            plan: Arc::clone(&left.plan),
            output: left.output.clone(),
        };
        if let Some(guard) = guard {
            if bound.is_none() && join.join_constraint == JoinConstraint::Using {
                // USING must keep both original key names. On an equal key
                // the inclusive bound succeeds exactly when its guard is true.
                let key = &keys[0];
                bound = Some(Comparison {
                    left: key.left.clone(),
                    op: Operator::GtEq,
                    right: key.right.clone(),
                });
            }
            // A false or unknown guard removes candidates, never the request.
            let guarded = bound.as_mut().unwrap_or_else(|| &mut keys[0]);
            guarded.left = when(guard, guarded.left.clone()).end()?;
        }
        for comparison in keys.iter_mut().chain(&mut bound) {
            let slot = self.asof_slot(&mut left.plan, &comparison.left)?;
            comparison.left = column_at(left.plan.schema(), slot);
        }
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
        let bound = bound.map(|b| AsOfMatch::new(b.left, b.op, b.right));
        let result = AsOfJoin::try_new(
            Arc::clone(&left.plan),
            Arc::clone(&right.plan),
            on,
            *join.match_condition.clone(),
            join.join_constraint,
        )?
        .with_bound(bound)?;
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
