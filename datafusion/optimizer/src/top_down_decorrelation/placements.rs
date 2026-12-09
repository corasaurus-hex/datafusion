// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{Result, ScalarValue, not_impl_err};
use datafusion_expr::logical_plan::{SetOperation, Sort, builder::build_join_schema};
use datafusion_expr::utils::{conjunction, split_conjunction};
use datafusion_expr::{
    Aggregate, CorrelationScope, Expr, ExprSchemable, Filter, Join, JoinType,
    LogicalPlan, LogicalPlanBuilder, Projection, WriteOp, lit, when,
};

use super::pull_up_correlated_predicates::{
    subquery_body_is_total, subquery_operand_is_total,
};
use super::{
    Lowerer, Rewriter, has_correlation, lateral_body, supports_null_equal_identity,
};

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
            LogicalPlan::Join(join)
                if matches!(
                    join.join_type,
                    JoinType::Left | JoinType::Right | JoinType::Full
                ) && !join.null_aware =>
            {
                self.project_outer_join_subqueries(join)
            }
            LogicalPlan::Aggregate(aggregate) => {
                self.project_aggregate_subqueries(aggregate)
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

    fn project_outer_join_subqueries(
        &mut self,
        join: &Join,
    ) -> Result<Option<LogicalPlan>> {
        let Some(filter) = &join.filter else {
            return Ok(None);
        };
        let mut projected = [Vec::new(), Vec::new()];
        let mut terms = Vec::new();
        for term in split_conjunction(filter) {
            if let Some(side) = total_subquery_side(term, join)? {
                let column = self.new_result_column(&join.schema, "join_predicate");
                projected[side].push(term.clone().alias(&column.name));
                terms.push(Expr::Column(column));
            } else {
                terms.push(term.clone());
            }
        }
        if projected.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let [left_exprs, right_exprs] = projected;
        let left = project_additions(Arc::clone(&join.left), left_exprs)?;
        let right = project_additions(Arc::clone(&join.right), right_exprs)?;
        let schema = build_join_schema(left.schema(), right.schema(), &join.join_type)?;
        // A false predicate on the preserved input means "no match". Leave
        // the projected boolean in ON so the join still emits the padded row.
        let input = LogicalPlan::Join(Join {
            left,
            right,
            filter: conjunction(terms),
            schema: Arc::new(schema),
            ..join.clone()
        });
        Ok(Some(LogicalPlan::Projection(Projection::try_new(
            join.schema
                .columns()
                .into_iter()
                .map(Expr::Column)
                .collect(),
            Arc::new(input),
        )?)))
    }

    fn project_aggregate_subqueries(
        &mut self,
        aggregate: &Aggregate,
    ) -> Result<Option<LogicalPlan>> {
        let schema = aggregate.input.schema();
        let mut predicates = Vec::new();
        let mut computed = Vec::new();
        let mut grouped: Vec<(Expr, Expr)> = Vec::new();
        let mut group_key = |expr: Expr| {
            if !has_subquery_expression(&expr)? {
                return Ok(Transformed::no(expr));
            }
            let (qualifier, name) = expr.qualified_name();
            let key = if let Some((_, key)) =
                grouped.iter().find(|(value, _)| value == &expr)
            {
                key.clone()
            } else {
                let column = self.new_result_column(schema, "group_key");
                computed.push(expr.clone().alias(&column.name));
                let key = Expr::Column(column);
                grouped.push((expr, key.clone()));
                key
            };
            Ok(Transformed::yes(key.alias_qualified(qualifier, &name)))
        };
        let group_expr = aggregate
            .group_expr
            .iter()
            .cloned()
            .map(|expr| match expr {
                Expr::GroupingSet(_) => expr.map_children(&mut group_key).map(|r| r.data),
                expr => group_key(expr).map(|r| r.data),
            })
            .collect::<Result<Vec<_>>>()?;
        let aggr_expr = aggregate
            .aggr_expr
            .iter()
            .cloned()
            .map(|expr| {
                let original_name = expr.qualified_name();
                expr.transform_up(|expr| {
                    let Expr::AggregateFunction(mut function) = expr else {
                        return Ok(Transformed::no(expr));
                    };
                    let params = &mut function.params;
                    let argument_subquery = params
                        .args
                        .iter()
                        .chain(params.order_by.iter().map(|sort| &sort.expr))
                        .try_fold(false, |found, expr| {
                            Ok::<_, datafusion_common::DataFusionError>(
                                found || has_subquery_expression(expr)?,
                            )
                        })?;
                    let filter_subquery = params
                        .filter
                        .as_deref()
                        .map(has_subquery_expression)
                        .transpose()?
                        .unwrap_or(false);
                    if !argument_subquery && !filter_subquery {
                        return Ok(Transformed::no(Expr::AggregateFunction(function)));
                    }
                    // A shared predicate both guards lifted arguments and filters
                    // the aggregate. Skipped scalar subqueries must stay undemanded.
                    let mut filter = params.filter.take().map(|expr| *expr);
                    if let Some(predicate) = filter.as_mut() {
                        let name = self.new_result_column(schema, "aggregate_filter");
                        predicates.push(std::mem::take(predicate).alias(&name.name));
                        *predicate = Expr::Column(name);
                    }
                    for argument in params
                        .args
                        .iter_mut()
                        .chain(params.order_by.iter_mut().map(|sort| &mut sort.expr))
                    {
                        if has_subquery_expression(argument)? {
                            let name = self.new_result_column(schema, "aggregate_arg");
                            let value = std::mem::take(argument);
                            let value = if let Some(predicate) = &filter {
                                let null =
                                    ScalarValue::try_from(&value.get_type(schema)?)?;
                                when(predicate.clone(), value).otherwise(lit(null))?
                            } else {
                                value
                            };
                            computed.push(value.alias(&name.name));
                            *argument = Expr::Column(name);
                        }
                    }
                    params.filter = filter.map(Box::new);
                    Ok(Transformed::yes(Expr::AggregateFunction(function)))
                })
                .map(|result| {
                    let expr = result.data;
                    if expr.qualified_name() == original_name {
                        expr
                    } else {
                        expr.alias_qualified(original_name.0, &original_name.1)
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if predicates.is_empty() && computed.is_empty() {
            return Ok(None);
        }
        let mut input = Arc::clone(&aggregate.input);
        for expressions in [predicates, computed] {
            input = project_additions(input, expressions)?;
        }
        Ok(Some(LogicalPlan::Aggregate(
            Aggregate::try_new_with_schema(
                input,
                group_expr,
                aggr_expr,
                Arc::clone(&aggregate.schema),
            )?,
        )))
    }
}

fn project_additions(
    input: Arc<LogicalPlan>,
    expressions: Vec<Expr>,
) -> Result<Arc<LogicalPlan>> {
    if expressions.is_empty() {
        return Ok(input);
    }
    let columns = input.schema().columns().into_iter().map(Expr::Column);
    Ok(Arc::new(LogicalPlan::Projection(Projection::try_new(
        columns.chain(expressions).collect(),
        input,
    )?)))
}

fn total_subquery_side(expr: &Expr, join: &Join) -> Result<Option<usize>> {
    let (subquery, probe) = match expr {
        Expr::Exists(exists) => (&exists.subquery, None),
        Expr::InSubquery(in_subquery) => {
            (&in_subquery.subquery, Some(&*in_subquery.expr))
        }
        Expr::SetComparison(set) => (&set.subquery, Some(&*set.expr)),
        _ => return Ok(None),
    };
    if !subquery_body_is_total(&subquery.subquery)? {
        return Ok(None);
    }
    if let Some(probe) = probe
        && (!subquery_operand_is_total(probe, &join.schema)
            || subquery.subquery.schema().fields().len() != 1
            || !probe.get_type(&join.schema).is_ok_and(|ty| {
                supports_null_equal_identity(&ty)
                    && &ty == subquery.subquery.schema().field(0).data_type()
            }))
    {
        return Ok(None);
    }
    let mut sides = [true, true];
    let mut require = |column: &datafusion_common::Column| {
        sides[0] &= join.left.schema().has_column(column);
        sides[1] &= join.right.schema().has_column(column);
    };
    for column in expr.column_refs() {
        require(column);
    }
    let scope = CorrelationScope::from_plan(&subquery.subquery);
    let unbound = subquery.subquery.apply_with_subqueries(|plan| {
        plan.apply_expressions(|expr| {
            expr.apply(|expr| {
                match expr {
                    Expr::BoundOuterReferenceColumn(reference)
                        if scope
                            .is_some_and(|scope| reference.binding.frame == scope.id) =>
                    {
                        let schema =
                            &scope.expect("matched binding frame").original_schema;
                        if reference.binding.slot >= schema.fields().len()
                            || datafusion_common::Column::from(
                                schema.qualified_field(reference.binding.slot),
                            ) != reference.column
                        {
                            return Ok(TreeNodeRecursion::Stop);
                        }
                        require(&reference.column);
                    }
                    Expr::OuterReferenceColumn(..) => return Ok(TreeNodeRecursion::Stop),
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })? == TreeNodeRecursion::Stop;
    if unbound {
        return Ok(None);
    }
    Ok(match sides {
        [true, false] => Some(0),
        [false, true] => Some(1),
        _ => None,
    })
}

fn has_subquery_expression(expr: &Expr) -> Result<bool> {
    expr.exists(|expr| {
        Ok(matches!(
            expr,
            Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::SetComparison(_)
                | Expr::ScalarSubquery(_)
        ))
    })
}

pub(crate) fn has_aggregate_subqueries(plan: &LogicalPlan) -> Result<bool> {
    Ok(plan.apply_with_subqueries(|plan| {
        if matches!(plan, LogicalPlan::Aggregate(_)) {
            plan.apply_expressions(|expr| {
                Ok(if has_subquery_expression(expr)? {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        } else {
            Ok(TreeNodeRecursion::Continue)
        }
    })? == TreeNodeRecursion::Stop)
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
