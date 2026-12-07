// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Not;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, FieldRef, Metadata};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, NullEquality, Result, TableReference,
    internal_datafusion_err, internal_err, not_impl_err, plan_err,
};
use datafusion_expr::{
    Expr, JoinType, LogicalPlan, LogicalPlanBuilder, MaterializedCteBuilder, lit,
};

use crate::analyzer::AnalyzerRule;

#[derive(Debug)]
pub(crate) struct TopDownDecorrelation;

impl AnalyzerRule for TopDownDecorrelation {
    fn analyze(&self, plan: LogicalPlan, _: &ConfigOptions) -> Result<LogicalPlan> {
        let lowered = lower(&plan)?;
        if !lowered.free_bindings.is_empty() {
            return internal_err!("top-down decorrelation found unbound root bindings");
        }
        let rewritten = Rewriter::new(&plan)?.rewrite(lowered, None)?;
        if has_correlation(&rewritten)?
            || !rewritten.schema().iter().eq(plan.schema().iter())
        {
            return internal_err!(
                "top-down decorrelation changed the root schema or left outer references"
            );
        }
        Ok(rewritten)
    }

    fn name(&self) -> &str {
        "top_down_decorrelation"
    }
}

pub(crate) fn has_correlation(plan: &LogicalPlan) -> Result<bool> {
    Ok(plan.apply_with_subqueries(|plan| {
        if matches!(plan, LogicalPlan::Subquery(subquery) if !subquery.outer_ref_columns.is_empty())
            || plan.contains_outer_reference()
        {
            Ok(TreeNodeRecursion::Stop)
        } else {
            Ok(TreeNodeRecursion::Continue)
        }
    })? == TreeNodeRecursion::Stop)
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ScopeId(usize);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct BindingId {
    scope: ScopeId,
    slot: usize,
}

type Bindings = BTreeMap<BindingId, FieldRef>;

#[derive(Debug)]
struct LoweredPlan {
    node: PlanNode,
    free_bindings: Bindings,
}

#[derive(Debug)]
enum PlanNode {
    Ordinary(LogicalPlan),
    Operator(Operator),
    DependentJoin(DependentJoin),
}

#[derive(Debug)]
struct Operator {
    // Holds the analyzed output schema and prepared expressions. The lowered
    // inputs below replace the original inputs stored in the logical node.
    plan: LogicalPlan,
    inputs: Vec<LoweredPlan>,
    outer_references: BTreeMap<Column, BindingId>,
}

#[derive(Debug)]
struct DependentJoin {
    outer: Box<LoweredPlan>,
    subquery: Box<LoweredPlan>,
    scope: ScopeId,
    // EXISTS produces a non-null mark regardless of the right input's schema.
    mark: Column,
    schema: DFSchemaRef,
}

impl LoweredPlan {
    fn schema(&self) -> &DFSchema {
        match &self.node {
            PlanNode::Ordinary(plan) | PlanNode::Operator(Operator { plan, .. }) => {
                plan.schema()
            }
            PlanNode::DependentJoin(join) => &join.schema,
        }
    }

    fn is_ordinary(&self) -> bool {
        matches!(self.node, PlanNode::Ordinary(_))
    }

    fn exists_join(
        outer: Self,
        subquery: Self,
        scope: ScopeId,
        mark: Column,
    ) -> Result<Self> {
        let mark_schema = DFSchema::new_with_metadata(
            vec![(
                None,
                Arc::new(Field::new(&mark.name, DataType::Boolean, false)),
            )],
            Metadata::new(),
        )?;
        let schema = Arc::new(outer.schema().join(&mark_schema)?);
        let mut free_bindings = outer.free_bindings.clone();
        for (&id, field) in &subquery.free_bindings {
            if id.scope != scope {
                free_bindings.insert(id, Arc::clone(field));
            }
        }
        Ok(Self {
            node: PlanNode::DependentJoin(DependentJoin {
                outer: Box::new(outer),
                subquery: Box::new(subquery),
                scope,
                mark,
                schema,
            }),
            free_bindings,
        })
    }
}

#[derive(Clone)]
struct Scope {
    id: ScopeId,
    schemas: Vec<DFSchemaRef>,
}

#[derive(Default)]
struct Lowerer {
    outer_scopes: Vec<Scope>,
    next_scope: usize,
    next_mark: usize,
}

fn lower(plan: &LogicalPlan) -> Result<LoweredPlan> {
    Lowerer::default().plan(plan)
}

impl Lowerer {
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn plan(&mut self, plan: &LogicalPlan) -> Result<LoweredPlan> {
        if let LogicalPlan::Subquery(subquery) = plan
            && !subquery.outer_ref_columns.is_empty()
        {
            return not_impl_err!("top-down decorrelation of a lateral subquery");
        }

        let logical_inputs = plan.inputs();
        let scope = Scope {
            id: ScopeId(self.next_scope),
            schemas: logical_inputs
                .iter()
                .map(|input| Arc::clone(input.schema()))
                .collect(),
        };
        self.next_scope += 1;

        let mut inputs = logical_inputs
            .into_iter()
            .map(|input| self.plan(input))
            .collect::<Result<Vec<_>>>()?;
        if matches!(plan, LogicalPlan::Subquery(_))
            && inputs.iter().any(|input| !input.is_ordinary())
        {
            return not_impl_err!("top-down decorrelation of a lateral subquery");
        }

        let mut used_bindings = Bindings::new();
        let mut outer_references = BTreeMap::new();
        let mut lower_expression = |expr: Expr| {
            expr.transform_down(|expr| {
                let (subquery, negated) = match &expr {
                    Expr::OuterReferenceColumn(field, column) => {
                        let (id, owner_field) = self.resolve(column, field)?;
                        used_bindings.insert(id, owner_field);
                        outer_references.insert(column.clone(), id);
                        return Ok(Transformed::no(expr));
                    }
                    Expr::Exists(exists) => (&exists.subquery, Some(exists.negated)),
                    Expr::InSubquery(in_subquery) => (&in_subquery.subquery, None),
                    Expr::SetComparison(set_comparison) => {
                        (&set_comparison.subquery, None)
                    }
                    Expr::ScalarSubquery(subquery) => (subquery, None),
                    _ => return Ok(Transformed::no(expr)),
                };

                // The subquery summary can omit references made in nested expressions.
                self.outer_scopes.push(scope.clone());
                let inner = self.plan(&subquery.subquery);
                self.outer_scopes.pop();
                let inner = inner?;
                if inner.is_ordinary() {
                    if !subquery.outer_ref_columns.is_empty() {
                        return plan_err!(
                            "{} has an outer reference summary but an independent body",
                            expr.variant_name()
                        );
                    }
                    return Ok(Transformed::no(expr));
                }

                let Some(negated) = negated else {
                    return not_impl_err!(
                        "top-down decorrelation of {}",
                        expr.variant_name()
                    );
                };
                if !matches!(plan, LogicalPlan::Filter(_) | LogicalPlan::Projection(_)) {
                    return not_impl_err!(
                        "top-down decorrelation of EXISTS in {}",
                        plan.display()
                    );
                }
                check_deterministic(&subquery.subquery)?;
                let outer = inputs.remove(0);
                let mark = self.new_mark(outer.schema());
                inputs.push(LoweredPlan::exists_join(
                    outer,
                    inner,
                    scope.id,
                    mark.clone(),
                )?);
                let mark_expr = Expr::Column(mark);
                Ok(Transformed::yes(if negated {
                    mark_expr.not()
                } else {
                    mark_expr
                }))
            })
        };

        let mut prepared = plan.clone();
        match &mut prepared {
            LogicalPlan::Projection(projection) => {
                // Re-deriving the schema would expose generated marks in unnamed outputs.
                for expr in &mut projection.expr {
                    *expr = lower_expression(expr.clone())?.data;
                }
            }
            LogicalPlan::Filter(filter) => {
                filter.predicate = lower_expression(filter.predicate.clone())?.data;
            }
            _ => {
                plan.apply_expressions(|expr| {
                    lower_expression(expr.clone())?;
                    Ok(TreeNodeRecursion::Continue)
                })?;
            }
        }

        if used_bindings.is_empty() && inputs.iter().all(LoweredPlan::is_ordinary) {
            return Ok(LoweredPlan {
                node: PlanNode::Ordinary(plan.clone()),
                free_bindings: Bindings::new(),
            });
        }

        for input in &inputs {
            used_bindings.extend(
                input
                    .free_bindings
                    .iter()
                    .map(|(&id, field)| (id, Arc::clone(field))),
            );
        }

        Ok(LoweredPlan {
            node: PlanNode::Operator(Operator {
                plan: prepared,
                inputs,
                outer_references,
            }),
            free_bindings: used_bindings,
        })
    }

    fn resolve(
        &self,
        column: &Column,
        reference: &FieldRef,
    ) -> Result<(BindingId, FieldRef)> {
        // SQL planning has already canonicalized qualified references. A partial
        // qualifier match here could pick a nearer alias with the same table name.
        for scope in self.outer_scopes.iter().rev() {
            let mut matches = scope
                .schemas
                .iter()
                .flat_map(|schema| schema.iter())
                .enumerate()
                .filter(|(_, (qualifier, field))| {
                    field.name() == &column.name
                        && (column.relation.is_none()
                            || *qualifier == column.relation.as_ref())
                });
            if let Some((slot, (_, field))) = matches.next() {
                if matches.next().is_some() {
                    return plan_err!("ambiguous outer reference {column}");
                }
                if field.data_type() != reference.data_type() {
                    return plan_err!(
                        "outer reference {column} has type {}, expected {}",
                        reference.data_type(),
                        field.data_type()
                    );
                }
                return Ok((
                    BindingId {
                        scope: scope.id,
                        slot,
                    },
                    Arc::clone(field),
                ));
            }
        }
        plan_err!("unowned outer reference {column}")
    }

    fn new_mark(&mut self, schema: &DFSchema) -> Column {
        loop {
            let mark = Column::new_unqualified(format!("__df_exists_{}", self.next_mark));
            self.next_mark += 1;
            if schema.maybe_index_of_column(&mark).is_none() {
                return mark;
            }
        }
    }
}

fn check_deterministic(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|plan| {
        if matches!(plan, LogicalPlan::Extension(_)) {
            return not_impl_err!("top-down decorrelation of an extension in EXISTS");
        }
        plan.apply_expressions(|expr| {
            if expr.is_volatile() {
                return not_impl_err!(
                    "top-down decorrelation of a volatile EXISTS subquery"
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(())
}

struct Domain {
    plan: LogicalPlan,
    columns: BTreeMap<BindingId, Column>,
}

struct Rewriter {
    used_names: BTreeSet<String>,
    next_name: usize,
}

impl Rewriter {
    fn new(plan: &LogicalPlan) -> Result<Self> {
        let mut used_names = BTreeSet::new();
        plan.apply_with_subqueries(|plan| {
            for (qualifier, field) in plan.schema().iter() {
                used_names.insert(field.name().clone());
                if let Some(qualifier) = qualifier {
                    used_names.insert(qualifier.table().to_owned());
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Self {
            used_names,
            next_name: 0,
        })
    }

    fn new_name(&mut self, kind: &str) -> String {
        loop {
            let name = format!("__df_exists_{kind}_{}", self.next_name);
            self.next_name += 1;
            if self.used_names.insert(name.clone()) {
                return name;
            }
        }
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn rewrite(
        &mut self,
        lowered: LoweredPlan,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        match lowered.node {
            PlanNode::Ordinary(plan) => match domain {
                Some(domain) => LogicalPlanBuilder::from(plan)
                    .cross_join(domain.plan.clone())?
                    .build(),
                None => Ok(plan),
            },
            PlanNode::Operator(operator) => self.rewrite_operator(operator, domain),
            PlanNode::DependentJoin(join) => self.rewrite_exists(join, domain),
        }
    }

    fn rewrite_operator(
        &mut self,
        operator: Operator,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let Operator {
            plan,
            inputs,
            outer_references,
        } = operator;
        if domain.is_some()
            && !matches!(
                plan,
                LogicalPlan::Projection(_)
                    | LogicalPlan::Filter(_)
                    | LogicalPlan::SubqueryAlias(_)
            )
        {
            return not_impl_err!("top-down decorrelation through {}", plan.display());
        }
        let inputs = inputs
            .into_iter()
            .map(|input| self.rewrite(input, domain))
            .collect::<Result<Vec<_>>>()?;
        let mut expressions = plan
            .expressions()
            .into_iter()
            .map(|expr| {
                expr.transform_up(|expr| {
                    if let Expr::OuterReferenceColumn(_, column) = &expr {
                        let replacement = outer_references
                            .get(column)
                            .and_then(|id| domain?.columns.get(id));
                        let replacement = replacement.ok_or_else(|| {
                            internal_datafusion_err!(
                                "top-down decorrelation lost binding for {column}"
                            )
                        })?;
                        Ok(Transformed::yes(Expr::Column(replacement.clone())))
                    } else {
                        Ok(Transformed::no(expr))
                    }
                })
                .data()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut output_columns = plan.schema().columns();
        let bindings = domain
            .into_iter()
            .flat_map(|domain| domain.columns.values());
        match &plan {
            LogicalPlan::Projection(_) => {
                for (expr, column) in expressions.iter_mut().zip(&output_columns) {
                    if expr.qualified_name()
                        != (column.relation.clone(), column.name.clone())
                    {
                        *expr = expr
                            .clone()
                            .alias_qualified(column.relation.clone(), &column.name);
                    }
                }
                expressions.extend(bindings.cloned().map(Expr::Column));
                plan.with_new_exprs(expressions, inputs)
            }
            LogicalPlan::Filter(_) => {
                output_columns.extend(bindings.cloned());
                let filter = plan.with_new_exprs(expressions, inputs)?;
                if filter.schema().columns() == output_columns {
                    return Ok(filter);
                }
                LogicalPlanBuilder::from(filter)
                    .project(output_columns.into_iter().map(Expr::Column))?
                    .build()
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let aliased = plan.with_new_exprs(expressions, inputs)?;
                let hidden = bindings.map(|column| {
                    Expr::Column(Column::new(Some(alias.alias.clone()), &column.name))
                        .alias(&column.name)
                });
                if domain.is_none() {
                    return Ok(aliased);
                }
                LogicalPlanBuilder::from(aliased)
                    .project(output_columns.into_iter().map(Expr::Column).chain(hidden))?
                    .build()
            }
            _ => plan.with_new_exprs(expressions, inputs),
        }
    }

    fn rewrite_exists(
        &mut self,
        join: DependentJoin,
        domain: Option<&Domain>,
    ) -> Result<LogicalPlan> {
        let DependentJoin {
            outer,
            subquery,
            scope,
            mark,
            schema: _,
        } = join;
        let local_columns = outer.schema().columns();
        let left = self.rewrite(*outer, domain)?;
        let left_keys = subquery
            .free_bindings
            .iter()
            .map(|(id, field)| {
                match field.data_type() {
                    DataType::Boolean
                    | DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Utf8View => {}
                    other => {
                        return not_impl_err!(
                            "top-down decorrelation with binding type {other}"
                        );
                    }
                }
                if id.scope == scope {
                    Ok(local_columns[id.slot].clone())
                } else {
                    domain
                        .and_then(|domain| domain.columns.get(id))
                        .cloned()
                        .ok_or_else(|| {
                            internal_datafusion_err!(
                                "top-down decorrelation lost ancestor binding {id:?}"
                            )
                        })
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let (left, shared, right_domain) = if left_keys.is_empty() {
            (left, None, None)
        } else {
            // Both consumers must see the same outer rows, including values from sources
            // or expressions whose results may change between evaluations.
            let shared = MaterializedCteBuilder::new(self.new_name("outer"), left);
            let columns = subquery
                .free_bindings
                .keys()
                .map(|id| (*id, Column::new_unqualified(self.new_name("binding"))))
                .collect::<BTreeMap<_, _>>();
            let projected_keys = left_keys
                .iter()
                .zip(columns.values())
                .map(|(src, dest)| Expr::Column(src.clone()).alias(&dest.name));
            let plan = LogicalPlanBuilder::from(LogicalPlan::from(shared.scan()))
                .project(projected_keys)?
                .distinct()?
                .build()?;
            (
                shared.scan().into(),
                Some(shared),
                Some(Domain { plan, columns }),
            )
        };

        let right = self.rewrite(*subquery, right_domain.as_ref())?;
        let right_alias = TableReference::bare(self.new_name("right"));
        let right_keys = right_domain
            .iter()
            .flat_map(|domain| domain.columns.values());
        let right_projection = if right_domain.is_some() {
            right_keys.clone().cloned().map(Expr::Column).collect()
        } else {
            vec![lit(true).alias("matched")]
        };
        let right = LogicalPlanBuilder::from(right)
            .project(right_projection)?
            .alias(right_alias.clone())?
            .build()?;
        let right_keys = right_keys
            .map(|column| Column::new(Some(right_alias.clone()), &column.name))
            .collect::<Vec<_>>();
        let filter = right_keys
            .is_empty()
            .then(|| Expr::Column(Column::new(Some(right_alias.clone()), "matched")));
        let mut output = left
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect::<Vec<_>>();
        let generated_mark = Expr::Column(Column::new(Some(right_alias), "mark"));
        output.push(Expr::IsTrue(Box::new(generated_mark)).alias(mark.name));
        let continuation = LogicalPlanBuilder::from(left)
            .join_detailed(
                right,
                JoinType::LeftMark,
                (left_keys, right_keys),
                filter,
                NullEquality::NullEqualsNull,
            )?
            .project(output)?
            .build()?;
        match shared {
            Some(shared) => Ok(shared.build(continuation)?.into()),
            None => Ok(continuation),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::Schema;
    use datafusion_common::{DataFusionError, Spans, assert_contains};
    use datafusion_expr::expr::Exists;
    use datafusion_expr::logical_plan::builder::table_scan;
    use datafusion_expr::{
        LogicalPlanBuilder, Subquery, col, exists, lit, not_exists, out_ref_col,
    };

    use super::*;

    fn aliased_scan(alias: &str) -> Result<LogicalPlan> {
        table_scan(
            Some("source"),
            &Schema::new(vec![
                Field::new("cohort", DataType::Int32, false),
                Field::new("key", DataType::Int32, true),
            ]),
            None,
        )?
        .alias(alias)?
        .build()
    }

    fn filter(plan: LogicalPlan, predicate: Expr) -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(plan).filter(predicate)?.build()
    }

    fn operator(plan: &LoweredPlan) -> &Operator {
        let PlanNode::Operator(operator) = &plan.node else {
            panic!(
                "expected an operator carrying dependencies: {:?}",
                plan.node
            );
        };
        operator
    }

    fn dependent_input(plan: &LoweredPlan) -> &DependentJoin {
        let PlanNode::DependentJoin(join) = &operator(plan).inputs[0].node else {
            panic!("expected a dependent join as the input");
        };
        join
    }

    fn free_ids(plan: &LoweredPlan) -> Vec<BindingId> {
        plan.free_bindings.keys().copied().collect()
    }

    #[test]
    fn binds_nested_parent_and_grandparent() -> Result<()> {
        let leaf = filter(
            aliased_scan("i")?,
            col("i.key")
                .eq(out_ref_col(DataType::Int32, "m.key"))
                .and(col("i.cohort").eq(out_ref_col(DataType::Int32, "o.key"))),
        )?;
        let parent = filter(
            aliased_scan("m")?,
            col("m.cohort")
                .eq(out_ref_col(DataType::Int32, "o.cohort"))
                .and(exists(Arc::new(leaf))),
        )?;
        let pred = exists(Arc::new(parent));
        let Expr::Exists(Exists { subquery, .. }) = &pred else {
            unreachable!()
        };
        assert_eq!(
            subquery.outer_ref_columns,
            vec![out_ref_col(DataType::Int32, "o.cohort")],
        );
        let plan = filter(aliased_scan("o")?, pred)?;

        let lowered = lower(&plan)?;
        let outer = dependent_input(&lowered);
        let nested = dependent_input(&outer.subquery);
        let outer_cohort = BindingId {
            scope: outer.scope,
            slot: 0,
        };
        let outer_key = BindingId {
            scope: outer.scope,
            slot: 1,
        };
        let parent_key = BindingId {
            scope: nested.scope,
            slot: 1,
        };

        assert!(lowered.free_bindings.is_empty());
        assert!(outer.outer.free_bindings.is_empty());
        assert_eq!(free_ids(&outer.subquery), vec![outer_cohort, outer_key]);
        assert_eq!(
            free_ids(&operator(&outer.subquery).inputs[0]),
            vec![outer_key]
        );
        assert_eq!(free_ids(&nested.subquery), vec![outer_key, parent_key]);
        assert_eq!(
            operator(&nested.subquery).outer_references,
            BTreeMap::from([
                (Column::from("m.key"), parent_key),
                (Column::from("o.key"), outer_key),
            ]),
        );
        assert_eq!(
            outer.subquery.free_bindings[&outer_key].as_ref(),
            plan.schema().field(1).as_ref(),
        );
        assert_eq!(operator(&lowered).plan.schema(), plan.schema());
        Ok(())
    }

    #[test]
    fn binds_only_nested_captures_with_resolved_qualifiers() -> Result<()> {
        let leaf = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")).and(
                col("i.cohort")
                    .eq(out_ref_col(DataType::Int32, "catalog.schema.o.cohort")),
            ),
        )?;
        let parent = filter(aliased_scan("o")?, exists(Arc::new(leaf)))?;
        let pred = exists(Arc::new(parent));
        let Expr::Exists(exists) = &pred else {
            unreachable!()
        };
        assert!(exists.subquery.outer_ref_columns.is_empty());
        let plan = filter(aliased_scan("catalog.schema.o")?, pred)?;

        let lowered = lower(&plan)?;
        let outer = dependent_input(&lowered);
        let nested = dependent_input(&outer.subquery);
        let outer_cohort = BindingId {
            scope: outer.scope,
            slot: 0,
        };
        let parent_key = BindingId {
            scope: nested.scope,
            slot: 1,
        };
        assert_eq!(free_ids(&outer.subquery), vec![outer_cohort]);
        assert_eq!(free_ids(&nested.subquery), vec![outer_cohort, parent_key]);
        assert!(!outer.subquery.free_bindings[&outer_cohort].is_nullable());
        Ok(())
    }

    #[test]
    fn equal_subplans_have_distinct_scopes_and_marks() -> Result<()> {
        let inner = Arc::new(filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")),
        )?);
        let projection = LogicalPlanBuilder::from(aliased_scan("o")?)
            .project([
                exists(Arc::clone(&inner)).alias("present"),
                not_exists(inner).alias("absent"),
            ])?
            .build()?;
        let plan = LogicalPlanBuilder::from(projection.clone())
            .union(projection.clone())?
            .build()?;

        let lowered = lower(&plan)?;
        let arms = &operator(&lowered).inputs;
        let first = dependent_input(&arms[0]);
        let second = dependent_input(&arms[1]);
        assert_ne!(first.scope, second.scope);
        for arm in arms {
            let last = dependent_input(arm);
            let PlanNode::DependentJoin(previous) = &last.outer.node else {
                panic!("expected a separate dependent join for each occurrence");
            };
            let binding = BindingId {
                scope: last.scope,
                slot: 1,
            };
            assert_eq!(last.scope, previous.scope);
            assert_eq!(free_ids(&last.subquery), vec![binding]);
            assert_eq!(free_ids(&previous.subquery), vec![binding]);
            assert_ne!(last.mark, previous.mark);
            let field = last.schema.field_with_unqualified_name(&last.mark.name)?;
            assert_eq!(field.data_type(), &DataType::Boolean);
            assert!(!field.is_nullable());
            let projected = &operator(arm).plan;
            assert_eq!(projected.schema(), projection.schema());
            assert_eq!(
                projected.expressions(),
                [
                    Expr::Column(previous.mark.clone()).alias("present"),
                    Expr::Column(last.mark.clone()).not().alias("absent"),
                ],
            );
        }
        assert_ne!(first.mark, second.mark);
        Ok(())
    }

    #[test]
    fn rejects_unowned_reference() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "missing.key")),
        )?;
        let plan = filter(aliased_scan("o")?, exists(Arc::new(inner)))?;
        let error = lower(&plan).expect_err("reference has no enclosing owner");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "unowned outer reference missing.key");
        Ok(())
    }

    #[test]
    fn rejects_ambiguous_reference() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "key")),
        )?;
        let outer = LogicalPlanBuilder::from(aliased_scan("left_table")?)
            .cross_join(aliased_scan("right_table")?)?
            .build()?;
        let plan = filter(outer, exists(Arc::new(inner)))?;
        let error = lower(&plan).expect_err("both joined tables have a key");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "ambiguous outer reference key");
        Ok(())
    }

    #[test]
    fn rejects_correlated_scalar_with_empty_summary() -> Result<()> {
        let inner = LogicalPlanBuilder::from(aliased_scan("i")?)
            .filter(col("i.key").eq(out_ref_col(DataType::Int32, "o.key")))?
            .project([col("i.key")])?
            .build()?;
        let scalar = Expr::ScalarSubquery(Subquery {
            subquery: Arc::new(inner),
            outer_ref_columns: vec![],
            spans: Spans::new(),
        });
        let plan = LogicalPlanBuilder::from(aliased_scan("o")?)
            .project([scalar.alias("key")])?
            .build()?;
        let error = lower(&plan).expect_err("scalar consumer is unsupported");
        assert!(matches!(error, DataFusionError::NotImplemented(_)));
        assert_contains!(error.to_string(), "ScalarSubquery");
        Ok(())
    }

    #[test]
    fn rejects_lateral_before_binding_its_body() -> Result<()> {
        let inner = filter(
            aliased_scan("i")?,
            col("i.key").eq(out_ref_col(DataType::Int32, "o.key")),
        )?;
        let lateral = LogicalPlan::Subquery(Subquery {
            outer_ref_columns: inner.all_out_ref_exprs(),
            subquery: Arc::new(inner),
            spans: Spans::new(),
        });
        let plan = LogicalPlanBuilder::from(aliased_scan("o")?)
            .cross_join(lateral)?
            .build()?;
        let error = lower(&plan).expect_err("lateral consumer is unsupported");
        assert!(matches!(error, DataFusionError::NotImplemented(_)));
        assert_contains!(error.to_string(), "lateral subquery");
        Ok(())
    }

    #[test]
    fn rejects_outer_reference_summary_without_a_dependency() -> Result<()> {
        let predicate = Expr::Exists(Exists {
            subquery: Subquery {
                subquery: Arc::new(aliased_scan("i")?),
                outer_ref_columns: vec![out_ref_col(DataType::Int32, "o.key")],
                spans: Spans::new(),
            },
            negated: false,
        });
        let plan = filter(aliased_scan("o")?, predicate)?;
        let error = lower(&plan).expect_err("legacy correlation metadata would escape");
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert_contains!(error.to_string(), "outer reference summary");
        Ok(())
    }

    #[test]
    fn preserves_uncorrelated_subquery() -> Result<()> {
        let plan = filter(
            aliased_scan("o")?,
            exists(Arc::new(filter(aliased_scan("i")?, lit(true))?)),
        )?;
        let lowered = lower(&plan)?;
        let PlanNode::Ordinary(ordinary) = lowered.node else {
            panic!("uncorrelated EXISTS needed lowering");
        };
        assert_eq!(ordinary, plan);
        assert!(lowered.free_bindings.is_empty());
        Ok(())
    }
}
