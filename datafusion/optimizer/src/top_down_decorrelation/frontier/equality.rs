// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EqualitySlot {
    Local(usize),
    Captured(Binding),
}

impl Frontier<'_> {
    pub(super) fn linear_equality_right(
        &mut self,
        id: usize,
        slots: &BTreeMap<Binding, usize>,
    ) -> Result<Option<RewrittenSubtree>> {
        let mut right = &self.index.dependencies[id].right.plan;
        let mut edge = InputEdge::Dependent(id);
        // EXISTS observes only row presence. Skip projections with no captured work.
        loop {
            match right.as_ref() {
                LogicalPlan::Projection(projection) => {
                    for expr in &projection.expr {
                        if !total(expr, projection.input.schema(), false)? {
                            return Ok(None);
                        }
                    }
                    right = &projection.input;
                }
                LogicalPlan::SubqueryAlias(alias) => right = &alias.input,
                _ => break,
            }
            edge = InputEdge::Child(self.operators[&edge], 0);
        }

        let mut equalities = BTreeMap::<EqualitySlot, Vec<EqualitySlot>>::new();
        let mut predicates = Vec::new();
        // Filters retain the input layout. An intervening operator may change
        // the slots or null-pad a key, so its equalities are outside this proof.
        while let LogicalPlan::Filter(filter) = right.as_ref() {
            let operator = self.operators[&edge];
            let input = filter.input.schema();
            for predicate in split_conjunction(&filter.predicate) {
                if matches!(predicate, Expr::Exists(_)) {
                    return Ok(None);
                }
                predicates.push((operator, predicate));
                let Expr::BinaryExpr(BinaryExpr {
                    left,
                    op: Operator::Eq,
                    right,
                }) = predicate
                else {
                    continue;
                };
                let data_type = left.get_type(input)?;
                if exact_type(&data_type)
                    && data_type == right.get_type(input)?
                    && let Some(left) = self.equality_slot(left, operator, input)?
                    && let Some(right) = self.equality_slot(right, operator, input)?
                {
                    equalities.entry(left).or_default().push(right);
                    equalities.entry(right).or_default().push(left);
                }
            }
            right = &filter.input;
            edge = InputEdge::Child(operator, 0);
        }

        let representatives = local_representatives(&equalities);
        if representatives.len() != slots.len()
            || !slots
                .keys()
                .all(|binding| representatives.contains_key(binding))
            || !finite(right, false, false, BoundedAdmission::default())?
        {
            return Ok(None);
        }

        // Equality supplies representatives for this dependency. The input
        // still needs the lexical remap of any enclosing materialized CTE.
        let mut right = self.rewrite(right, edge, None)?;
        let non_null = representatives
            .values()
            .map(|&slot| column_at(right.plan.schema(), right.output.visible[slot]))
            .collect::<HashSet<_>>();
        right.output.representatives.extend(
            representatives
                .into_iter()
                .map(|(binding, slot)| (binding, right.output.visible[slot])),
        );
        let mut residuals = Vec::new();
        for (operator, predicate) in predicates {
            let residual = self.bind(predicate, operator, &right)?;
            // The ordinary join rejects NULL in its keys. Other equalities
            // still enforce the transitive match, including nullable members.
            if matches!(&residual, Expr::BinaryExpr(BinaryExpr { left, op: Operator::Eq, right })
                if left == right && non_null.contains(left.as_ref()))
            {
                continue;
            }
            residuals.push(residual);
        }
        if let Some(predicate) = conjunction(residuals) {
            right.plan =
                Arc::new(LogicalPlan::Filter(Filter::try_new(predicate, right.plan)?));
        }
        Ok(Some(right))
    }

    fn equality_slot(
        &self,
        expr: &Expr,
        operator: OperatorId,
        schema: &DFSchema,
    ) -> Result<Option<EqualitySlot>> {
        Ok(match expr {
            Expr::Column(column) => {
                Some(EqualitySlot::Local(schema.index_of_column(column)?))
            }
            Expr::OuterReferenceColumn(field, column) => Some(EqualitySlot::Captured(
                *self.binding(operator, field, column)?,
            )),
            _ => None,
        })
    }
}

fn local_representatives(
    equalities: &BTreeMap<EqualitySlot, Vec<EqualitySlot>>,
) -> BTreeMap<Binding, usize> {
    let mut representatives = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for &key in equalities.keys() {
        let EqualitySlot::Local(slot) = key else {
            break;
        };
        if seen.contains(&key) {
            continue;
        }
        let mut pending = vec![key];
        while let Some(key) = pending.pop() {
            if seen.insert(key) {
                if let EqualitySlot::Captured(binding) = key {
                    representatives.insert(binding, slot);
                }
                pending.extend(&equalities[&key]);
            }
        }
    }
    representatives
}
