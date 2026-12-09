// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::nested_struct::is_injective_cast;
use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, DFSchema, NullEquality, Result, not_impl_err};
use datafusion_expr::{
    Distinct, Expr, ExprSchemable, Join, JoinConstraint, JoinType, LogicalPlan,
    LogicalPlanBuilder, Union, logical_plan::SetOperation,
};

use super::{
    Bindings, Domain, LoweredPlan, OuterReferences, PlanNode, Rewriter,
    ScalarCardinality, ordered::set_row_number, supports_null_equal_identity,
};

impl Rewriter {
    pub(super) fn rewrite_union(
        &mut self,
        union: &Union,
        inputs: Vec<LoweredPlan>,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let width = union.schema.fields().len();
        let inputs = inputs
            .into_iter()
            .zip(&union.inputs)
            .map(|(input, original)| {
                let input = self.rewrite(input, Some(domain))?;
                let columns = original
                    .schema()
                    .columns()
                    .into_iter()
                    .chain(domain.columns().cloned())
                    .collect::<Vec<_>>();
                let input = if input.schema().columns() == columns {
                    input
                } else {
                    LogicalPlanBuilder::from(input)
                        .project(columns.into_iter().map(Expr::Column))?
                        .build()?
                };
                if !input
                    .schema()
                    .fields()
                    .iter()
                    .take(width)
                    .map(|field| field.data_type())
                    .eq(union.schema.fields().iter().map(|field| field.data_type()))
                {
                    return not_impl_err!(
                        "top-down decorrelation changed a UNION input type"
                    );
                }
                Ok(Arc::new(input))
            })
            .collect::<Result<Vec<_>>>()?;

        let bindings = inputs[0].schema().iter().skip(width);
        let fields = union
            .schema
            .iter()
            .chain(bindings)
            .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
            .collect();
        let schema =
            DFSchema::new_with_metadata(fields, union.schema.metadata().clone())?;
        Ok(LogicalPlan::Union(Union {
            inputs,
            schema: Arc::new(schema),
        }))
    }
}

impl Rewriter {
    pub(super) fn rewrite_independent_set_operations(
        &mut self,
        plan: LogicalPlan,
    ) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|plan| {
            let Some(operation) = SetOperation::from_plan(&plan) else {
                return Ok(Transformed::no(plan));
            };
            let join = operation.join();
            let ordinary = |input: &Arc<LogicalPlan>| LoweredPlan {
                node: PlanNode::Ordinary(input.as_ref().clone()),
                free_bindings: Bindings::new(),
                reads_work_table: false,
            };
            self.rewrite_set_operation(
                operation,
                ordinary(&join.left),
                ordinary(&join.right),
                None,
            )
            .map(Transformed::yes)
        })
        .map(|plan| plan.data)
    }

    pub(super) fn rewrite_set_operation(
        &mut self,
        operation: &SetOperation,
        left: LoweredPlan,
        right: LoweredPlan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let join = operation.join();
        let kind = if join.join_type == JoinType::LeftAnti {
            "EXCEPT"
        } else {
            "INTERSECT"
        };
        if !operation.is_all() {
            if domain.is_some() && !has_identity_preserving_comparison_keys(join) {
                return not_impl_err!(
                    "top-down decorrelation of {kind} requires full row keys with identity-preserving comparison types"
                );
            }
            return self.rewrite_set_membership(operation, left, right, domain);
        }

        if operation.projection().is_none() && membership_preserves_occurrences(join) {
            return self.rewrite_set_membership(operation, left, right, domain);
        }

        for (index, (l, r)) in join.on.iter().enumerate() {
            let data_type = l.get_type(join.left.schema())?;
            if !supports_null_equal_identity(&data_type)
                || data_type != r.get_type(join.right.schema())?
            {
                if domain.is_none() {
                    // The opt-in path only changes types whose sort and join use
                    // the same partition equality. Keep the standalone legacy plan otherwise.
                    return self.rewrite_set_membership(operation, left, right, None);
                }
                return not_impl_err!(
                    "top-down decorrelation of {kind} ALL with comparison type {data_type}"
                );
            }
            // Equal comparison keys must have interchangeable visible left values.
            let left_type = join.left.schema().field(index).data_type();
            if left_type != &data_type
                && left_type != &DataType::Null
                && !is_injective_cast(left_type, &data_type)
            {
                if domain.is_none() {
                    return self.rewrite_set_membership(operation, left, right, None);
                }
                return not_impl_err!(
                    "top-down decorrelation of {kind} ALL with a non-injective left comparison cast from {left_type} to {data_type}"
                );
            }
        }

        let right_domain = domain
            .map(|domain| self.rename_domain(domain))
            .transpose()?;
        let left = self.rewrite(left, domain)?;
        let right = self.rewrite(right, right_domain.as_ref())?;
        let (left, left_keys) =
            self.number_set_rows(left, domain, join.on.iter().map(|(l, _)| l))?;
        let (right, right_keys) = self.number_set_rows(
            right,
            right_domain.as_ref(),
            join.on.iter().map(|(_, r)| r),
        )?;
        let paired = LogicalPlanBuilder::from(left)
            .join_detailed(
                right,
                join.join_type,
                (left_keys, right_keys),
                None,
                NullEquality::NullEqualsNull,
            )?
            .build()?;
        project_set_output(operation, paired, domain)
    }

    fn rewrite_set_membership(
        &mut self,
        operation: &SetOperation,
        left: LoweredPlan,
        right: LoweredPlan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let join = operation.join();
        if let Some(domain) = domain {
            let plan = self.rewrite_binary_join(
                join,
                left,
                right,
                &OuterReferences::new(),
                domain,
            )?;
            return if operation.projection().is_some() {
                project_set_output(operation, plan, Some(domain))
            } else {
                Ok(plan)
            };
        }
        let left = self.rewrite(left, None)?;
        let right = self.rewrite(right, None)?;
        let right = if operation.is_all() && operation.projection().is_some() {
            // Preserve the legacy Substrait field projection for unproven bag types.
            LogicalPlanBuilder::from(right).distinct()?.build()?
        } else {
            right
        };
        let plan = LogicalPlan::Join(Join {
            left: Arc::new(left),
            right: Arc::new(right),
            ..join.clone()
        });
        if operation.projection().is_some() {
            project_set_output(operation, plan, None)
        } else {
            Ok(plan)
        }
    }

    fn number_set_rows<'a>(
        &mut self,
        input: LogicalPlan,
        domain: Option<&Domain>,
        values: impl Iterator<Item = &'a Expr>,
    ) -> Result<(LogicalPlan, Vec<Column>)> {
        let mut keys = domain
            .into_iter()
            .flat_map(Domain::keys)
            .cloned()
            .collect::<Vec<_>>();
        let mut cast_keys = Vec::new();
        for value in values {
            if let Expr::Column(column) = value {
                keys.push(column.clone());
            } else {
                let key = self.new_name("set_key");
                cast_keys.push(value.clone().alias(&key));
                keys.push(Column::new_unqualified(key));
            }
        }
        let mut input = LogicalPlanBuilder::from(input);
        if !cast_keys.is_empty() {
            let visible = input.schema().columns().into_iter().map(Expr::Column);
            input = input.project(visible.chain(cast_keys))?;
        }
        let mut number = set_row_number();
        number.params.partition_by = keys.iter().cloned().map(Expr::Column).collect();
        let ordinal = self.new_name("set_ordinal");
        keys.push(Column::new_unqualified(&ordinal));
        let input = input
            .window([Expr::WindowFunction(Box::new(number)).alias(ordinal)])?
            .build()?;
        Ok((input, keys))
    }
}

fn project_set_output(
    operation: &SetOperation,
    input: LogicalPlan,
    domain: Option<&Domain>,
) -> Result<LogicalPlan> {
    let visible = operation.projection().map_or_else(
        || {
            operation
                .join()
                .schema
                .columns()
                .into_iter()
                .map(Expr::Column)
                .collect()
        },
        |projection| projection.expr.clone(),
    );
    let hidden = domain.into_iter().flat_map(Domain::columns).cloned();
    LogicalPlanBuilder::from(input)
        .project(visible.into_iter().chain(hidden.map(Expr::Column)))?
        .build()
}

pub(super) fn check_legacy_membership(join: &Join) -> Result<()> {
    // The public LogicalPlanBuilder can produce an unannotated set operation.
    // A join with precisely that shape cannot tell us which semantics it needs.
    if matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
        && join.join_constraint == JoinConstraint::On
        && join.null_equality == NullEquality::NullEqualsNull
        && !join.null_aware
        && join.filter.is_none()
        && join.on.len() == join.left.schema().fields().len()
        && join.on.len() == join.right.schema().fields().len()
        && !membership_preserves_occurrences(join)
    {
        return not_impl_err!(
            "top-down decorrelation of an unannotated full-row membership join with unknown quantifier"
        );
    }
    Ok(())
}

fn membership_preserves_occurrences(join: &Join) -> bool {
    !matches!(
        ScalarCardinality::for_plan(&join.left),
        ScalarCardinality::MayReturnMany
    ) || (matches!(join.left.as_ref(), LogicalPlan::Distinct(Distinct::All(_)))
        && has_exact_row_keys(join))
}

fn has_exact_row_keys(join: &Join) -> bool {
    let left = join.left.schema();
    let right = join.right.schema();
    join.on.iter().enumerate().all(|(index, (l, r))| {
        let (Expr::Column(l), Expr::Column(r)) = (l, r) else {
            return false;
        };
        let data_type = left.field(index).data_type();
        supports_null_equal_identity(data_type)
            && data_type == right.field(index).data_type()
            && left.index_of_column(l).is_ok_and(|slot| slot == index)
            && right.index_of_column(r).is_ok_and(|slot| slot == index)
    })
}

fn has_identity_preserving_comparison_keys(join: &Join) -> bool {
    let left = join.left.schema();
    let right = join.right.schema();
    join.on.iter().enumerate().all(|(index, (l, r))| {
        let Ok(comparison) = l.get_type(left) else {
            return false;
        };
        supports_null_equal_identity(&comparison)
            && r.get_type(right).is_ok_and(|ty| ty == comparison)
            && [(left, l), (right, r)].into_iter().all(|(schema, key)| {
                let visible = schema.field(index).data_type();
                key.get_as_join_column().is_some_and(|column| {
                    schema
                        .index_of_column(column)
                        .is_ok_and(|slot| slot == index)
                }) && (visible == &comparison
                    || visible == &DataType::Null
                    || is_injective_cast(visible, &comparison))
            })
    })
}
