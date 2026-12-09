// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{Result, internal_datafusion_err, internal_err};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::materialized_cte::{
    MaterializedCteBuffer, MaterializedCteExec, MaterializedCteScanExec,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

struct Producer {
    buffer: Arc<MaterializedCteBuffer>,
    body: Arc<dyn ExecutionPlan>,
}

pub(super) fn bind_scans(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    // Scalar subquery plans can be siblings of their producer in the physical
    // tree. Their scans must be rebound after the whole tree has been decoded.
    let mut producers = HashMap::new();
    plan.apply(|node| {
        if let Some(cte) = node.downcast_ref::<MaterializedCteExec>() {
            let id = cte.buffer().id();
            let producer = Producer {
                buffer: Arc::clone(cte.buffer()),
                body: Arc::clone(cte.body()),
            };
            if producers.insert(id, producer).is_some() {
                return internal_err!("Duplicate materialized CTE id {id}");
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    for &id in producers.keys() {
        visit_dependencies(id, &producers, &mut visiting, &mut visited)?;
    }
    Ok(plan
        .transform_up(|node| {
            let Some(scan) = node.downcast_ref::<MaterializedCteScanExec>() else {
                return Ok(Transformed::no(node));
            };
            let owner = producer(&producers, scan.id())?;
            scan.check_body_schema(&owner.body.schema())?;
            Ok(Transformed::yes(
                Arc::new(scan.bind(Arc::clone(&owner.buffer))) as Arc<dyn ExecutionPlan>,
            ))
        })?
        .data)
}

fn producer(producers: &HashMap<u64, Producer>, id: u64) -> Result<&Producer> {
    producers.get(&id).ok_or_else(|| {
        internal_datafusion_err!("Materialized CTE scan has no producer for id {id}")
    })
}

#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn visit_dependencies(
    id: u64,
    producers: &HashMap<u64, Producer>,
    visiting: &mut HashSet<u64>,
    visited: &mut HashSet<u64>,
) -> Result<()> {
    if visited.contains(&id) {
        return Ok(());
    }
    if !visiting.insert(id) {
        return internal_err!("Cyclic materialized CTE dependencies at id {id}");
    }
    producer(producers, id)?.body.apply(|node| {
        if let Some(scan) = node.downcast_ref::<MaterializedCteScanExec>() {
            visit_dependencies(scan.id(), producers, visiting, visited)?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    visiting.remove(&id);
    visited.insert(id);
    Ok(())
}
