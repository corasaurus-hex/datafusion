// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion_common::{DFSchema, NullEquality, Result, not_impl_err};
use datafusion_expr::{
    Distinct, Expr, Join, JoinConstraint, JoinType, LogicalPlan, LogicalPlanBuilder,
    Union,
};

use super::{Domain, LoweredPlan, Rewriter, supports_null_equal_identity};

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
                    .chain(domain.columns.values().cloned())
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

pub(super) fn is_set_membership_shape(join: &Join) -> bool {
    matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
        && join.join_constraint == JoinConstraint::On
        && join.null_equality == NullEquality::NullEqualsNull
        && !join.null_aware
        && join.filter.is_none()
        && join.on.len() == join.left.schema().fields().len()
        && join.on.len() == join.right.schema().fields().len()
}

pub(super) fn check_set_membership(join: &Join) -> Result<()> {
    if !is_set_membership_shape(join) {
        return not_impl_err!("top-down decorrelation through {} Join", join.join_type);
    }
    let operation = if join.join_type == JoinType::LeftSemi {
        "INTERSECT"
    } else {
        "EXCEPT"
    };
    // SQL lowers both quantifiers to membership joins. Membership implements
    // either quantifier when each exact row occurs at most once on the left.
    if !matches!(join.left.as_ref(), LogicalPlan::Distinct(Distinct::All(_))) {
        return not_impl_err!(
            "top-down decorrelation of {operation} ALL without a DISTINCT left input requires occurrence matching"
        );
    }
    let left = join.left.schema();
    let right = join.right.schema();
    if !join.on.iter().enumerate().all(|(index, (l, r))| {
        let (Expr::Column(l), Expr::Column(r)) = (l, r) else {
            return false;
        };
        let data_type = left.field(index).data_type();
        supports_null_equal_identity(data_type)
            && data_type == right.field(index).data_type()
            && left.index_of_column(l).is_ok_and(|slot| slot == index)
            && right.index_of_column(r).is_ok_and(|slot| slot == index)
    }) {
        return not_impl_err!(
            "top-down decorrelation of {operation} requires full row keys of supported identical types without join casts"
        );
    }
    Ok(())
}
