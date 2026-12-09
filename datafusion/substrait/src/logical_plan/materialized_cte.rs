// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::consumer::{SubstraitConsumer, SubstraitConsumerContext};
use super::producer::SubstraitProducer;
use datafusion::common::{Result, substrait_datafusion_err, substrait_err};
use datafusion::logical_expr::logical_plan::{MaterializedCte, MaterializedCteScan};
use datafusion::logical_expr::{LogicalPlan, MaterializedCteBuilder};
use pbjson_types::Any;
use prost::Message;
use std::sync::Arc;
use substrait::proto::rel::RelType;
use substrait::proto::{ExtensionLeafRel, ExtensionMultiRel, Rel};

pub(super) const CTE_URL: &str = "type.googleapis.com/apache.datafusion.MaterializedCte";
pub(super) const SCAN_URL: &str =
    "type.googleapis.com/apache.datafusion.MaterializedCteScan";

#[derive(Clone, Message)]
struct Cte {
    #[prost(uint64, tag = "1")]
    id: u64,
    #[prost(string, tag = "2")]
    name: String,
}

#[derive(Clone, Message)]
struct Scan {
    #[prost(uint64, tag = "1")]
    id: u64,
    #[prost(message, optional, tag = "2")]
    projection: Option<Projection>,
}

#[derive(Clone, Message)]
struct Projection {
    #[prost(uint64, repeated, tag = "1")]
    indices: Vec<u64>,
}

struct CteScope {
    id: u64,
    scan: MaterializedCteScan,
    outer: Option<Arc<CteScope>>,
}

pub(super) fn produce_cte(
    producer: &mut impl SubstraitProducer,
    cte: &MaterializedCte,
) -> Result<Box<Rel>> {
    let body = producer.handle_plan(cte.body())?;
    let continuation = producer.handle_plan(cte.continuation())?;
    let value = Cte {
        id: cte.id().as_u64(),
        name: cte.name().to_owned(),
    }
    .encode_to_vec();
    Ok(Box::new(Rel {
        rel_type: Some(RelType::ExtensionMulti(ExtensionMultiRel {
            common: None,
            inputs: vec![*body, *continuation],
            detail: Some(Any {
                type_url: CTE_URL.into(),
                value: value.into(),
            }),
        })),
    }))
}

pub(super) fn produce_scan(scan: &MaterializedCteScan) -> Box<Rel> {
    let value = Scan {
        id: scan.id().as_u64(),
        projection: scan.projection().map(|indices| Projection {
            indices: indices.iter().map(|&index| index as u64).collect(),
        }),
    }
    .encode_to_vec();
    Box::new(Rel {
        rel_type: Some(RelType::ExtensionLeaf(ExtensionLeafRel {
            common: None,
            detail: Some(Any {
                type_url: SCAN_URL.into(),
                value: value.into(),
            }),
        })),
    })
}

fn scoped_scan(mut scope: Option<&CteScope>, id: u64) -> Option<&MaterializedCteScan> {
    while let Some(cte) = scope {
        if cte.id == id {
            return Some(&cte.scan);
        }
        scope = cte.outer.as_deref();
    }
    None
}

pub(super) async fn consume_cte(
    consumer: &impl SubstraitConsumer,
    value: &[u8],
    inputs: &[Rel],
    context: &SubstraitConsumerContext,
) -> Result<LogicalPlan> {
    let Cte { id, name } = Cte::decode(value).map_err(|e| {
        substrait_datafusion_err!("Invalid materialized CTE payload: {e}")
    })?;
    let [body, continuation] = inputs else {
        return substrait_err!("Materialized CTE requires a body and a continuation");
    };
    let outer = context.get_extension::<CteScope>();
    if scoped_scan(outer.as_deref(), id).is_some() {
        return substrait_err!("Duplicate materialized CTE id {id}");
    }
    let body = consumer.consume_rel(body, context).await?;
    let builder = MaterializedCteBuilder::new(name, body);
    let context = context.with_extension(Arc::new(CteScope {
        id,
        scan: builder.scan(),
        outer,
    }));
    let continuation = consumer.consume_rel(continuation, &context).await?;
    Ok(builder.build(continuation)?.into())
}

pub(super) fn consume_scan(
    value: &[u8],
    context: &SubstraitConsumerContext,
) -> Result<LogicalPlan> {
    let Scan { id, projection } = Scan::decode(value).map_err(|e| {
        substrait_datafusion_err!("Invalid materialized CTE scan payload: {e}")
    })?;
    let scope = context.get_extension::<CteScope>();
    let scan = scoped_scan(scope.as_deref(), id).ok_or_else(|| {
        substrait_datafusion_err!("Materialized CTE scan has no producer for id {id}")
    })?;
    let Some(projection) = projection else {
        return Ok(scan.clone().into());
    };
    let indices = projection
        .indices
        .into_iter()
        .map(|index| {
            usize::try_from(index).map_err(|_| {
                substrait_datafusion_err!("Invalid materialized CTE scan index")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(scan.with_projection(&indices)?.into())
}
