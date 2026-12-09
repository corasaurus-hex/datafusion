// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{Result, not_impl_err};
use datafusion_expr::logical_plan::{SetOperation, Sort};
use datafusion_expr::{
    CorrelationScope, Expr, Filter, Join, JoinType, LogicalPlan, LogicalPlanBuilder,
    Projection, WriteOp,
};

use super::{Lowerer, Rewriter, has_correlation, lateral_body};

impl Lowerer {
    pub(super) fn expand_subquery_placement(
        &mut self,
        plan: &LogicalPlan,
    ) -> Result<Option<LogicalPlan>> {
        if let LogicalPlan::Join(join) = plan
            && let Some(join) = include_preceding_lateral_input(join)?
        {
            return Ok(Some(LogicalPlan::Join(join)));
        }
        match plan {
            LogicalPlan::Join(join)
                if join.join_type == JoinType::Inner
                    && !join.null_aware
                    && let Some(predicate) = &join.filter
                    && has_correlated_subquery(predicate)? =>
            {
                // An inner join has no null-extended rows. Its residual predicate
                // sees exactly the rows from the join's candidate relation.
                let candidates = LogicalPlan::Join(Join {
                    filter: None,
                    ..join.clone()
                });
                Ok(Some(LogicalPlan::Filter(Filter::try_new(
                    predicate.clone(),
                    Arc::new(candidates),
                )?)))
            }
            LogicalPlan::Sort(sort) => {
                let mut sort_keys = None;
                let mut computed = Vec::new();
                for (index, key) in sort.expr.iter().enumerate() {
                    if has_correlated_subquery(&key.expr)? {
                        let name = self.new_result_column(sort.input.schema(), "sort");
                        computed.push(key.expr.clone().alias(&name.name));
                        sort_keys.get_or_insert_with(|| sort.expr.clone())[index].expr =
                            Expr::Column(name);
                    }
                }
                let Some(sort_keys) = sort_keys else {
                    return Ok(None);
                };
                let visible = sort
                    .input
                    .schema()
                    .columns()
                    .into_iter()
                    .map(Expr::Column)
                    .collect::<Vec<_>>();
                let projection = LogicalPlan::Projection(Projection::try_new(
                    visible.iter().cloned().chain(computed).collect(),
                    Arc::clone(&sort.input),
                )?);
                let sorted = LogicalPlan::Sort(Sort {
                    expr: sort_keys,
                    input: Arc::new(projection),
                    fetch: sort.fetch,
                });
                Ok(Some(LogicalPlan::Projection(Projection::try_new(
                    visible,
                    Arc::new(sorted),
                )?)))
            }
            _ => Ok(None),
        }
    }
}

fn include_preceding_lateral_input(join: &Join) -> Result<Option<Join>> {
    if join.join_type != JoinType::Inner
        || join.null_aware
        || !join.on.is_empty()
        || join.filter.is_some()
    {
        return Ok(None);
    }
    let LogicalPlan::Join(nested) = join.right.as_ref() else {
        return Ok(None);
    };
    if !matches!(nested.join_type, JoinType::Inner | JoinType::Left) || nested.null_aware
    {
        return Ok(None);
    }
    let Some((body, Some(scope))) = lateral_body(&nested.right) else {
        return Ok(None);
    };
    let prefix = join.left.schema().fields().len();
    if scope.original_schema.fields().len()
        != prefix + nested.left.schema().fields().len()
    {
        return Ok(None);
    }
    let has_preceding_reference = body.apply_with_subqueries(|plan| {
        plan.apply_expressions(|expr| {
            Ok(if expr.exists(|expr| {
                Ok(matches!(expr, Expr::BoundOuterReferenceColumn(reference)
                    if reference.binding.frame == scope.id && reference.binding.slot < prefix))
            })? {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })
    })? == TreeNodeRecursion::Stop;
    if !has_preceding_reference {
        return Ok(None);
    }
    // The preserved input of the LATERAL join must supply the complete
    // lexical frame, including preceding FROM items.
    let left = LogicalPlanBuilder::from(Arc::clone(&join.left))
        .cross_join(nested.left.as_ref().clone())?
        .build()?;
    if left.schema().as_ref() != scope.original_schema.as_ref() {
        return Ok(None);
    }
    Ok(Some(Join {
        left: Arc::new(left),
        schema: Arc::clone(&join.schema),
        ..nested.clone()
    }))
}

fn has_correlated_subquery(expr: &Expr) -> Result<bool> {
    expr.exists(|expr| {
        let subquery = match expr {
            Expr::Exists(expr) => &expr.subquery,
            Expr::InSubquery(expr) => &expr.subquery,
            Expr::SetComparison(expr) => &expr.subquery,
            Expr::ScalarSubquery(subquery) => subquery,
            _ => return Ok(false),
        };
        Ok(
            !subquery.outer_ref_columns.is_empty()
                || has_correlation(&subquery.subquery)?,
        )
    })
}

pub(crate) fn restore_provider_subqueries(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_down(|plan| {
        let LogicalPlan::Dml(mut dml) = plan else {
            return Ok(Transformed::no(plan));
        };
        match &dml.op {
            WriteOp::Delete | WriteOp::Update => {
                // A provider receives predicates and assignments, with no
                // relation on which to attach a dependent join.
                dml.input =
                    Arc::new(restore_provider_plan(Arc::unwrap_or_clone(dml.input))?);
                Ok(Transformed::new(
                    LogicalPlan::Dml(dml),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            WriteOp::MergeInto(_) => {
                // The target fields are only present in the provider's pair of
                // rows. The USING plan is still an ordinary executable input.
                LogicalPlan::Dml(dml).map_subqueries(|plan| {
                    Ok(Transformed::yes(restore_provider_plan(plan)?))
                })
            }
            _ => Ok(Transformed::no(LogicalPlan::Dml(dml))),
        }
    })
    .map(|result| result.data)
}

fn restore_provider_plan(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut has_sets = false;
    let plan = plan
        .transform_up_with_subqueries(|mut plan| {
            if let Some(scope) = CorrelationScope::from_plan(&plan) {
                return Ok(Transformed::yes(scope.body.as_ref().clone()));
            }
            if SetOperation::from_plan(&plan).is_some() {
                if has_correlation(&plan)? {
                    return not_impl_err!(
                        "correlated set operation in a table provider's DML expression"
                    );
                }
                has_sets = true;
            }
            if let LogicalPlan::Subquery(subquery) = &mut plan {
                let mut changed = false;
                for expr in &mut subquery.outer_ref_columns {
                    if let Expr::BoundOuterReferenceColumn(reference) = expr {
                        *expr = Expr::OuterReferenceColumn(
                            Arc::clone(&reference.field),
                            reference.column.clone(),
                        );
                        changed = true;
                    }
                }
                return Ok(Transformed::new_transformed(plan, changed));
            }
            plan.map_expressions(|expr| {
                expr.transform_up(|expr| {
                    Ok(match expr {
                        Expr::BoundOuterReferenceColumn(reference) => {
                            let reference = Arc::unwrap_or_clone(reference);
                            Transformed::yes(Expr::OuterReferenceColumn(
                                reference.field,
                                reference.column,
                            ))
                        }
                        expr => Transformed::no(expr),
                    })
                })
            })
        })?
        .data;
    if has_sets {
        Rewriter::new(&plan)?.rewrite_independent_set_operations(plan)
    } else {
        Ok(plan)
    }
}
