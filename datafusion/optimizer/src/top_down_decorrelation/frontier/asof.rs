// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;
use datafusion_expr::AsOfMatch;

pub(super) enum AsOfInput {
    Direct(DirectInput),
    KeyedDomain,
}

pub(super) struct DirectInput {
    plan: Arc<LogicalPlan>,
    keys: Vec<Comparison>,
    bound: Option<Comparison>,
}

struct FlatInput<'a> {
    source: &'a Arc<LogicalPlan>,
    path: Vec<(&'a LogicalPlan, OperatorId)>,
}

struct Comparison {
    left: usize,
    op: Operator,
    right: usize,
}

impl<'a> Frontier<'a> {
    pub(super) fn classify_asof_inputs(&mut self) -> Result<()> {
        for (id, dependency) in self.index.dependencies.iter().enumerate() {
            if matches!(dependency.consumer, Consumer::AsOf)
                && !dependency.accesses.is_empty()
                && let Some(path) = self.flat_asof_input(id)?
            {
                let input = match self.direct_asof_input(id, path)? {
                    Some(input) => AsOfInput::Direct(input),
                    None => AsOfInput::KeyedDomain,
                };
                self.asof_inputs.insert(id, input);
            }
        }
        Ok(())
    }

    // Neither splitting the domain by key nor moving a predicate into the
    // search may cross row selection such as LIMIT or window ranking.
    fn flat_asof_input(&self, id: usize) -> Result<Option<FlatInput<'a>>> {
        let mut source = &self.index.dependencies[id].right.plan;
        let mut edge = InputEdge::Dependent(id);
        let mut path = vec![];
        loop {
            let operator = self.operators[&edge];
            let input = match source.as_ref() {
                LogicalPlan::SubqueryAlias(alias) => &alias.input,
                LogicalPlan::Projection(projection)
                    if projection
                        .expr
                        .iter()
                        .all(|e| matches!(unalias(e), Expr::Column(_))) =>
                {
                    &projection.input
                }
                LogicalPlan::Filter(filter)
                    if total(&filter.predicate, filter.input.schema(), true)? =>
                {
                    &filter.input
                }
                LogicalPlan::TableScan(_) | LogicalPlan::Values(_) => break,
                _ => return Ok(None),
            };
            path.push((source.as_ref(), operator));
            source = input;
            edge = InputEdge::Child(operator, 0);
        }
        Ok(Some(FlatInput { source, path }))
    }

    fn asof_comparison(
        &self,
        predicate: &Expr,
        operator: OperatorId,
        owner: Evaluation,
        right: &DFSchema,
    ) -> Result<Option<Comparison>> {
        let Expr::BinaryExpr(expr) = predicate else {
            return Ok(None);
        };
        let (field, outer, op, column) = match (expr.left.as_ref(), expr.right.as_ref()) {
            (Expr::OuterReferenceColumn(field, outer), Expr::Column(column)) => {
                (field, outer, expr.op, column)
            }
            (Expr::Column(column), Expr::OuterReferenceColumn(field, outer)) => {
                let Some(op) = expr.op.swap() else {
                    return Ok(None);
                };
                (field, outer, op, column)
            }
            _ => return Ok(None),
        };
        let binding = self.binding(operator, field, outer)?;
        let BindingSlot::Value(slot) = binding.slot else {
            return Ok(None);
        };
        if binding.owner != owner {
            return Ok(None);
        }
        // The totality check proved identical operand types. Ordered search
        // supports a narrower set than the general comparison kernels.
        let ty = field.data_type();
        if op != Operator::Eq
            && !(matches!(
                op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) && (ty.is_integer()
                || matches!(ty, DataType::Date32 | DataType::Date64)))
        {
            return Ok(None);
        }
        Ok(Some(Comparison {
            left: slot,
            op,
            right: right.index_of_column(column)?,
        }))
    }

    fn direct_asof_input(
        &mut self,
        id: usize,
        input: FlatInput<'_>,
    ) -> Result<Option<DirectInput>> {
        if self.join_applies.contains(&id)
            || !finite(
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
                        let Some(comparison) =
                            self.asof_comparison(predicate, operator, owner, schema)?
                        else {
                            return Ok(None);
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
                    for comparison in keys.iter_mut().chain(&mut bound) {
                        let column = column_at(plan.schema(), comparison.right);
                        comparison.right = expr
                            .iter()
                            .position(|e| unalias(e) == &column)
                            .unwrap_or_else(|| {
                                expr.push(column.alias(self.name()));
                                expr.len() - 1
                            });
                    }
                    Arc::new(LogicalPlan::Projection(Projection::try_new(expr, plan)?))
                }
                LogicalPlan::SubqueryAlias(alias) => {
                    Arc::new(LogicalPlan::SubqueryAlias(alias.with_input(plan)?))
                }
                _ => unreachable!("flat ASOF input"),
            };
        }
        if keys.is_empty() && bound.is_none() {
            return Ok(None);
        }
        Ok(Some(DirectInput { plan, keys, bound }))
    }

    pub(super) fn direct_asof(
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
            mut plan,
            keys,
            bound,
        } = input;
        if let LogicalPlan::SubqueryAlias(alias) = join.right.as_ref() {
            plan = Arc::new(LogicalPlan::SubqueryAlias(alias.with_input(plan)?));
        }
        let right = checked(&join.right, Arc::unwrap_or_clone(plan), BTreeMap::new())?;
        let lhs = |slot| column_at(left.plan.schema(), left.output.visible[slot]);
        let rhs = |slot| column_at(right.plan.schema(), slot);
        let mut on = join.on.clone();
        for key in keys {
            let pair = (lhs(key.left), rhs(key.right));
            if !on.contains(&pair) {
                // Adding a key would change the names exposed by USING.
                if join.join_constraint == JoinConstraint::Using {
                    return Ok(None);
                }
                on.push(pair);
            }
        }
        let bound = bound.map(|b| AsOfMatch::new(lhs(b.left), b.op, rhs(b.right)));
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
            left,
            &right,
            LogicalPlan::AsOfJoin(result),
        )
        .map(Some)
    }
}
