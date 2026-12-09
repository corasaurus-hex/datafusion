// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::producer::SubstraitProducer;
use datafusion::common::JoinType;
use datafusion::logical_expr::logical_plan::SetOperation;
use datafusion::logical_expr::{Distinct, LogicalPlan, Union};
use substrait::proto::rel::RelType;
use substrait::proto::set_rel::SetOp;
use substrait::proto::{Rel, SetRel};

pub fn from_union(
    producer: &mut impl SubstraitProducer,
    union: &Union,
) -> datafusion::common::Result<Box<Rel>> {
    let input_rels = union
        .inputs
        .iter()
        .map(|input| producer.handle_plan(input.as_ref()))
        .collect::<datafusion::common::Result<Vec<_>>>()?
        .into_iter()
        .map(|ptr| *ptr)
        .collect();
    Ok(Box::new(Rel {
        rel_type: Some(RelType::Set(SetRel {
            common: None,
            inputs: input_rels,
            op: SetOp::UnionAll as i32, // UNION DISTINCT gets translated to AGGREGATION + UNION ALL
            advanced_extension: None,
        })),
    }))
}

pub(super) fn from_set_operation(
    producer: &mut impl SubstraitProducer,
    operation: &SetOperation,
) -> datafusion::common::Result<Box<Rel>> {
    let join = operation.join();
    let op = match (join.join_type, operation.is_all()) {
        (JoinType::LeftAnti, false) => SetOp::MinusPrimary,
        (JoinType::LeftAnti, true) => SetOp::MinusPrimaryAll,
        (_, false) => SetOp::IntersectionMultiset,
        (_, true) => SetOp::IntersectionMultisetAll,
    };
    // SetRel itself removes duplicates for DISTINCT.
    let mut inputs = Vec::with_capacity(2);
    for operand in [&join.left, &join.right] {
        let operand = match (operation.is_all(), operand.as_ref()) {
            (false, LogicalPlan::Distinct(Distinct::All(input))) => input,
            _ => operand,
        };
        inputs.push(*producer.handle_plan(operand)?);
    }
    Ok(Box::new(Rel {
        rel_type: Some(RelType::Set(SetRel {
            common: None,
            inputs,
            op: op as i32,
            advanced_extension: None,
        })),
    }))
}
