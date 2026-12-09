// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use arrow::datatypes::Schema;

use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{Column, NullEquality, Result, internal_err, not_impl_err};
use datafusion_expr::logical_plan::SetOperation;
use datafusion_expr::{
    CorrelationScope, Expr, JoinType, LogicalPlan, LogicalPlanBuilder,
    MaterializedCteBuilder, MaterializedCtePlan, MaterializedCteScan, RecursiveQuery,
    TableScan, TableScanBuilder, TableSource,
};

use super::{
    BindingId, Bindings, Domain, LoweredPlan, Lowerer, Occurrence, Operator, PlanNode,
    Rewriter, lateral_body, sets,
};

pub(super) struct CteDefinition {
    plan: Arc<LogicalPlan>,
    bindings: Bindings,
}

pub(super) struct BoundCte {
    scan: MaterializedCteScan,
    columns: BTreeMap<BindingId, Column>,
    occurrence: Option<Occurrence>,
}

pub(super) struct BoundWorkTable {
    original: Arc<dyn TableSource>,
    widened: Arc<dyn TableSource>,
    columns: BTreeMap<BindingId, Column>,
    occurrence: Option<Occurrence>,
}

impl Lowerer {
    pub(super) fn lower_materialized_cte(
        &mut self,
        plan: &LogicalPlan,
        cte: &MaterializedCtePlan,
    ) -> Result<LoweredPlan> {
        let cte = match cte {
            MaterializedCtePlan::Cte(cte) => cte,
            MaterializedCtePlan::Scan(scan) => {
                let definition = self
                    .materialized_ctes
                    .get(&scan.id())
                    .filter(|cte| !cte.bindings.is_empty());
                let (node, free_bindings) = match definition {
                    Some(cte) => (
                        PlanNode::MaterializedScan(scan.clone()),
                        cte.bindings.clone(),
                    ),
                    None => (PlanNode::Ordinary(plan.clone()), Bindings::new()),
                };
                return Ok(LoweredPlan {
                    node,
                    free_bindings,
                    reads_work_table: false,
                });
            }
        };

        let body = self.plan(cte.body())?;
        if !body.free_bindings.is_empty() {
            self.check_dependent_body(
                cte.body(),
                "MATERIALIZED CTE",
                DependentBodyCheck::Deterministic,
            )?;
        }
        self.materialized_ctes.insert(
            cte.id(),
            CteDefinition {
                plan: Arc::clone(cte.body()),
                bindings: body.free_bindings.clone(),
            },
        );
        let continuation = self.plan(cte.continuation());
        self.materialized_ctes.remove(&cte.id());
        let continuation = continuation?;
        if body.is_ordinary() && continuation.is_ordinary() {
            return Ok(LoweredPlan {
                node: PlanNode::Ordinary(plan.clone()),
                free_bindings: Bindings::new(),
                reads_work_table: false,
            });
        }
        let mut free_bindings = body.free_bindings.clone();
        free_bindings.extend(continuation.free_bindings.clone());
        Ok(LoweredPlan {
            reads_work_table: body.reads_work_table || continuation.reads_work_table,
            node: PlanNode::Operator(Operator {
                plan: plan.clone(),
                inputs: vec![body, continuation],
                outer_references: BTreeMap::new(),
                evaluation_boundary: None,
            }),
            free_bindings,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum DependentBodyCheck {
    SetOperations,
    Deterministic,
    TerminalProjection,
}

impl Lowerer {
    pub(super) fn check_dependent_body(
        &self,
        plan: &LogicalPlan,
        consumer: &str,
        check: DependentBodyCheck,
    ) -> Result<bool> {
        let terminal_projection = matches!(check, DependentBodyCheck::TerminalProjection)
            && matches!(plan, LogicalPlan::Projection(_));
        let mut volatile_projection = false;
        let mut pending = vec![(plan, check)];
        let mut visited = BTreeSet::new();
        let mut annotated_joins = HashSet::new();
        while let Some((root, check)) = pending.pop() {
            root.apply_with_subqueries(|node| {
                let is_terminal_projection =
                    terminal_projection && std::ptr::eq(node, plan);
                if let Some(operation) = SetOperation::from_plan(node) {
                    annotated_joins.insert(std::ptr::from_ref(operation.join()));
                } else if let LogicalPlan::Join(join) = node
                    && !annotated_joins.remove(&std::ptr::from_ref(join))
                {
                    sets::check_legacy_membership(join)?;
                }
                // A lexically enclosing producer is absent from this subtree.
                // Validate its set operations without reclassifying its evaluation scope.
                if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(scan)) =
                    node
                    && let Some(cte) = self.materialized_ctes.get(&scan.id())
                    && visited.insert(scan.id())
                {
                    pending.push((cte.plan.as_ref(), DependentBodyCheck::SetOperations));
                }
                if matches!(check, DependentBodyCheck::SetOperations) {
                    return Ok(TreeNodeRecursion::Continue);
                }
                if matches!(node, LogicalPlan::Extension(_))
                    && CorrelationScope::from_plan(node).is_none()
                    && SetOperation::from_plan(node).is_none()
                {
                    return not_impl_err!(
                        "top-down decorrelation of an extension in {consumer}"
                    );
                }
                node.apply_expressions(|expr| {
                    if expr.is_volatile() {
                        if is_terminal_projection {
                            volatile_projection = true;
                        } else {
                            return not_impl_err!(
                                "top-down decorrelation of a volatile {consumer} subquery"
                            );
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })?;
        }
        Ok(volatile_projection)
    }
}

impl Rewriter {
    pub(super) fn rewrite_materialized_cte(
        &mut self,
        plan: &LogicalPlan,
        inputs: Vec<LoweredPlan>,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan else {
            unreachable!()
        };
        let [body, continuation] = inputs.try_into().expect("CTE has two inputs");
        if body.free_bindings.is_empty() {
            let body = self.rewrite(body, None)?;
            let continuation = self.rewrite(continuation, domain)?;
            return plan.with_new_exprs(vec![], vec![body, continuation]);
        }

        let Some(domain) = domain else {
            return internal_err!(
                "top-down decorrelation lost MATERIALIZED CTE bindings"
            );
        };
        // If the continuation needs extra bindings, those bindings must not
        // multiply the rows saved for a read that captures only the producer's keys.
        let projected_domain;
        let body_domain = if domain.occurrence.is_some()
            || body.free_bindings.len() == domain.captures.len()
        {
            domain
        } else {
            let columns = body
                .free_bindings
                .keys()
                .map(|id| (*id, domain.captures[id].clone()))
                .collect::<BTreeMap<_, _>>();
            let plan = LogicalPlanBuilder::from(domain.plan.clone())
                .project(columns.values().cloned().map(Expr::Column))?
                .distinct()?
                .build()?;
            projected_domain = Domain {
                plan,
                captures: columns,
                occurrence: None,
            };
            &projected_domain
        };
        let body = self.rewrite(body, Some(body_domain))?;
        let builder = MaterializedCteBuilder::new(cte.name(), body);
        self.materialized_ctes.insert(
            cte.id(),
            BoundCte {
                scan: builder.scan(),
                columns: body_domain.captures.clone(),
                occurrence: body_domain.occurrence.clone(),
            },
        );
        let continuation = self.rewrite(continuation, Some(domain));
        self.materialized_ctes.remove(&cte.id());
        Ok(builder.build(continuation?)?.into())
    }

    pub(super) fn rewrite_materialized_scan(
        &mut self,
        scan: &MaterializedCteScan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let (Some(domain), Some(cte)) = (domain, self.materialized_ctes.get(&scan.id()))
        else {
            return internal_err!(
                "top-down decorrelation lost MATERIALIZED CTE scan bindings"
            );
        };

        let fields = scan.schema().columns();
        let input = LogicalPlanBuilder::from(LogicalPlan::from(cte.scan.clone()));
        if cte.occurrence.as_ref().map(|occurrence| &occurrence.source)
            != domain
                .occurrence
                .as_ref()
                .map(|occurrence| &occurrence.source)
        {
            return not_impl_err!(
                "top-down decorrelation of a MATERIALIZED CTE read across occurrence domains"
            );
        }
        if cte.columns.keys().eq(domain.captures.keys()) {
            let stored = cte
                .columns
                .values()
                .chain(cte.occurrence.iter().map(|occurrence| &occurrence.column));
            return input
                .project(fields.into_iter().map(Expr::Column).chain(
                    stored.zip(domain.columns()).map(|(source, target)| {
                        Expr::Column(source.clone()).alias(&target.name)
                    }),
                ))?
                .build();
        }
        if domain.occurrence.is_some() {
            return not_impl_err!(
                "top-down decorrelation of a MATERIALIZED CTE read with different occurrence captures"
            );
        }

        let bindings = cte.columns.clone();
        let left_keys = self
            .new_binding_columns(bindings.keys().copied())
            .into_values()
            .collect::<Vec<_>>();
        let right_keys = bindings
            .keys()
            .map(|id| domain.captures[id].clone())
            .collect::<Vec<_>>();
        input
            .project(fields.iter().cloned().map(Expr::Column).chain(
                bindings.values().zip(&left_keys).map(|(source, target)| {
                    Expr::Column(source.clone()).alias(&target.name)
                }),
            ))?
            .join_detailed(
                domain.plan.clone(),
                JoinType::Inner,
                (left_keys, right_keys),
                None,
                NullEquality::NullEqualsNull,
            )?
            .project(
                fields
                    .into_iter()
                    .chain(domain.columns().cloned())
                    .map(Expr::Column),
            )?
            .build()
    }

    pub(super) fn rewrite_recursion(
        &mut self,
        query: &RecursiveQuery,
        inputs: Vec<LoweredPlan>,
        domain: Option<&Domain>,
        free_bindings: &Bindings,
    ) -> Result<LogicalPlan> {
        let [seed, term] = inputs.try_into().expect("recursion has two inputs");
        if free_bindings.is_empty() {
            let seed = self.rewrite(seed, None)?;
            let term = self.rewrite(term, None)?;
            let recursive = LogicalPlanBuilder::from(seed).to_recursive_query(
                query.name.clone(),
                term,
                query.is_distinct,
            )?;
            return match domain {
                Some(domain) => recursive.cross_join(domain.plan.clone())?.build(),
                None => recursive.build(),
            };
        }

        let Some(domain) = domain else {
            return internal_err!("top-down decorrelation lost recursive CTE bindings");
        };
        let source = find_work_table(query)?;
        if !check_recursive_path(&query.recursive_term, &source)? {
            return not_impl_err!(
                "top-down decorrelation of a recursive work table in a subquery"
            );
        }
        let project_work_rows = |plan: LogicalPlan| {
            if domain.occurrence.is_some() {
                let columns = plan
                    .schema()
                    .columns()
                    .into_iter()
                    .take(query.schema.fields().len())
                    .chain(domain.keys().cloned());
                LogicalPlanBuilder::from(plan)
                    .project(columns.map(Expr::Column))?
                    .build()
            } else {
                Ok(plan)
            }
        };
        let seed = project_work_rows(self.rewrite(seed, Some(domain))?)?;
        let name = self.new_name("work_table");
        let schema = source.schema();
        let fields = schema
            .fields()
            .iter()
            .cloned()
            .chain(
                seed.schema()
                    .fields()
                    .iter()
                    .skip(query.schema.fields().len())
                    .cloned(),
            )
            .collect::<Vec<_>>();
        let widened = source
            .rebuild_cte_work_table(&name, Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())))
            .ok_or_else(|| datafusion_common::not_impl_datafusion_err!(
                "top-down decorrelation requires a recursive work table with a rebuildable schema"
            ))?;
        let saved = self.work_table.replace(BoundWorkTable {
            original: source,
            widened,
            columns: domain.captures.clone(),
            occurrence: domain.occurrence.clone(),
        });
        let term = self.rewrite(term, Some(domain));
        self.work_table = saved;

        // The visited table needs the visible row and its identity. The
        // original capture values are read via that key at every scan.
        let recursive = LogicalPlanBuilder::from(seed)
            .to_recursive_query(name, project_work_rows(term?)?, query.is_distinct)?
            .build()?;
        self.restore_captures(recursive, domain)
    }

    pub(super) fn rewrite_work_table(
        &mut self,
        scan: TableScan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let Some(domain) = domain else {
            return Ok(LogicalPlan::TableScan(scan));
        };
        let Some(work_table) = &self.work_table else {
            return not_impl_err!(
                "top-down decorrelation of an unbound recursive work table"
            );
        };
        if !Arc::ptr_eq(&scan.source, &work_table.original) {
            return not_impl_err!(
                "top-down decorrelation of a different recursive work table"
            );
        }
        if !scan.filters.is_empty()
            || scan.fetch.is_some()
            || scan.skip.is_some()
            || !scan.statistics_requests.is_empty()
        {
            return not_impl_err!(
                "top-down decorrelation of a recursive scan with pushed operations"
            );
        }

        let visible = scan.source.schema().fields().len();
        let stored_keys = if let Some(occurrence) = &work_table.occurrence {
            vec![occurrence.column.clone()]
        } else {
            work_table.columns.values().cloned().collect()
        };
        let projection = scan.projection.map(|mut projection| {
            projection.extend(visible..visible + stored_keys.len());
            projection
        });
        let fields = scan.projected_schema.columns();
        let table_name = scan.table_name;
        let widened =
            TableScanBuilder::new(table_name.clone(), Arc::clone(&work_table.widened))
                .with_projection(projection)
                .build()?;
        if work_table
            .occurrence
            .as_ref()
            .map(|occurrence| &occurrence.source)
            != domain
                .occurrence
                .as_ref()
                .map(|occurrence| &occurrence.source)
            || !work_table.columns.keys().eq(domain.captures.keys())
        {
            return not_impl_err!(
                "top-down decorrelation changed the recursive work-table bindings"
            );
        }
        let bindings =
            stored_keys
                .into_iter()
                .zip(domain.keys())
                .map(|(source, target)| {
                    Expr::Column(Column::new(Some(table_name.clone()), &source.name))
                        .alias(&target.name)
                });
        let plan = LogicalPlanBuilder::from(LogicalPlan::TableScan(widened))
            .project(fields.into_iter().map(Expr::Column).chain(bindings))?
            .build()?;
        self.restore_captures(plan, domain)
    }
}

fn find_work_table(query: &RecursiveQuery) -> Result<Arc<dyn TableSource>> {
    let mut source = None;
    query.recursive_term.apply_with_subqueries(|plan| {
        if matches!(plan, LogicalPlan::RecursiveQuery(_)) {
            // Nested recursive producers can own a different source with this name.
            return Ok(TreeNodeRecursion::Jump);
        }
        if let LogicalPlan::TableScan(scan) = plan
            && scan.source.cte_work_table_name() == Some(query.name.as_str())
        {
            source = Some(Arc::clone(&scan.source));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let Some(source) = source else {
        return not_impl_err!(
            "top-down decorrelation requires a recursive work table with a rebuildable schema"
        );
    };

    let mut scanned = false;
    query.recursive_term.apply_with_subqueries(|plan| {
        if let LogicalPlan::TableScan(scan) = plan
            && scan.source.cte_work_table_name() == Some(query.name.as_str())
        {
            if !Arc::ptr_eq(&scan.source, &source) {
                return Ok(TreeNodeRecursion::Continue);
            }
            if scanned {
                return not_impl_err!(
                    "top-down decorrelation requires one recursive work-table reference"
                );
            }
            scanned = true;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(source)
}

// Every emitted row must descend from the current frontier for its binding.
// In particular, an operator that can generate rows on empty input could
// restart a binding that has already finished.
#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn check_recursive_path(
    plan: &LogicalPlan,
    source: &Arc<dyn TableSource>,
) -> Result<bool> {
    if let LogicalPlan::TableScan(scan) = plan {
        return Ok(Arc::ptr_eq(&scan.source, source));
    }
    let mut on_path = false;
    for input in plan.inputs() {
        on_path |= check_recursive_path(input, source)?;
    }
    if on_path
        && !match plan {
            LogicalPlan::Projection(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::SubqueryAlias(_) => true,
            LogicalPlan::Join(join) => {
                join.join_type == JoinType::Inner && lateral_body(&join.right).is_none()
            }
            _ => false,
        }
    {
        return not_impl_err!(
            "top-down decorrelation through {} in a recursive work-table path",
            plan.display()
        );
    }
    Ok(on_path)
}
