// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::sync::Arc;

use super::{Domain, LoweredPlan, Rewriter, project_aggregate_output, with_output_name};
use arrow::datatypes::DataType;
use datafusion_common::metadata::FieldMetadata;
use datafusion_common::{Column, DFSchema, Result, internal_err, not_impl_err};
use datafusion_expr::expr::GroupingSet;
use datafusion_expr::utils::powerset;
use datafusion_expr::{
    Aggregate, Expr, LogicalPlan, LogicalPlanBuilder, bitwise_and, bitwise_or,
    bitwise_shift_right, cast, lit, when,
};

impl Rewriter {
    pub(super) fn rewrite_grouping_sets(
        &mut self,
        aggregate: &Aggregate,
        input: LoweredPlan,
        expressions: Vec<Expr>,
        domain: &Domain,
    ) -> Result<LogicalPlan> {
        let mut expressions = expressions.into_iter();
        let Some(Expr::GroupingSet(grouping)) = expressions.next() else {
            return internal_err!("top-down decorrelation lost the grouping sets");
        };
        let user_groups = grouping.distinct_expr();
        let user_count = aggregate.group_expr_len()? - 1;
        if user_groups.len() != user_count {
            return not_impl_err!(
                "top-down decorrelation changed the grouping expressions"
            );
        }
        let keys = domain.keys().cloned().collect::<Vec<_>>();
        if user_count + keys.len() > 64 {
            return not_impl_err!("top-down decorrelation exceeds 64 grouping ID bits");
        }

        let sets = grouping_set_positions(&grouping, &user_groups)?;
        let has_empty_set = sets.iter().any(Vec::is_empty);
        let needs_padding_filter = has_empty_set && user_count > 0;
        let columns = aggregate.schema.columns();
        let id_type = aggregate.schema.field(user_count).data_type();
        let mut counts = BTreeMap::new();
        for set in &sets {
            *counts.entry(set).or_insert(0usize) += 1;
        }
        let max_ordinal = counts.into_values().max().unwrap_or(0).saturating_sub(1);
        let prefix_count = keys.len() + usize::from(needs_padding_filter);
        let ordinal_bits = (usize::BITS - max_ordinal.leading_zeros()) as usize;
        if user_count + prefix_count + ordinal_bits > 64
            || &Aggregate::grouping_id_type(user_count, max_ordinal) != id_type
        {
            return not_impl_err!(
                "top-down decorrelation cannot preserve the original grouping ID encoding"
            );
        }

        let input = self.rewrite(input, Some(domain))?;
        let aggr_expr = expressions
            .zip(&columns[user_count + 1..])
            .map(|(expr, column)| with_output_name(expr, column))
            .collect::<Vec<_>>();
        let (input, aggr_expr, marker) = if has_empty_set {
            let (input, aggr_expr, marker) =
                self.retain_empty_aggregate_groups(input, aggr_expr, domain)?;
            (
                input,
                aggr_expr,
                needs_padding_filter.then(|| Expr::Column(marker)),
            )
        } else {
            (input, aggr_expr, None)
        };

        // A missing binding has one padding row and a matching binding has only
        // real rows, so grouping by the marker cannot split an original group.
        let prefix = keys.iter().cloned().map(Expr::Column).chain(marker.clone());
        let user_groups = user_groups
            .into_iter()
            .zip(aggregate.schema.iter())
            .map(|(expr, (qualifier, field))| {
                if let Some(marker) = &marker
                    && !matches!(expr, Expr::Column(_) | Expr::Literal(..))
                {
                    Ok(when(marker.clone().is_not_null(), expr.clone())
                        .end()?
                        .alias_qualified_with_metadata(
                            qualifier.cloned(),
                            field.name(),
                            Some(FieldMetadata::from(field.metadata())),
                        ))
                } else {
                    Ok(with_output_name(
                        expr.clone(),
                        &Column::from((qualifier, field)),
                    ))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let group_expr = Expr::GroupingSet(GroupingSet::GroupingSets(
            sets.into_iter()
                .map(|set| {
                    prefix
                        .clone()
                        .chain(set.into_iter().map(|i| user_groups[i].clone()))
                        .collect()
                })
                .collect(),
        ));
        let grouped = Aggregate::try_new(Arc::new(input), vec![group_expr], aggr_expr)?;
        let mut fields = grouped
            .schema
            .iter()
            .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
            .collect::<Vec<_>>();
        // Every generated set includes the bindings, and padding takes them
        // from the preserved side. A grouping set cannot introduce NULLs for them.
        for key in &keys {
            let field = &mut fields[grouped.schema.index_of_column(key)?].1;
            let (_, binding) = domain.plan.schema().qualified_field_from_column(key)?;
            let (_, input) = grouped.input.schema().qualified_field_from_column(key)?;
            if field.data_type() != binding.data_type()
                || input.is_nullable() && !binding.is_nullable()
            {
                return internal_err!(
                    "top-down decorrelation changed the grouping-set binding field {key}"
                );
            }
            if field.is_nullable() != binding.is_nullable() {
                *field =
                    Arc::new(field.as_ref().clone().with_nullable(binding.is_nullable()));
            }
        }
        let schema =
            DFSchema::new_with_metadata(fields, grouped.schema.metadata().clone())?;
        let result = LogicalPlan::Aggregate(Aggregate::try_new_with_schema(
            grouped.input,
            grouped.group_expr,
            grouped.aggr_expr,
            Arc::new(schema),
        )?);

        let id = Expr::Column(Column::new_unqualified(Aggregate::INTERNAL_GROUPING_ID));
        let wide_id = cast(id.clone(), DataType::UInt64);
        let user_mask = 1_u64
            .checked_shl(user_count as u32)
            .map_or(u64::MAX, |bit| bit - 1);
        let user_bits = bitwise_and(wide_id.clone(), lit(user_mask));
        let result = if let Some(marker) = marker {
            LogicalPlanBuilder::from(result)
                .filter(
                    marker
                        .is_not_null()
                        .or(user_bits.clone().eq(lit(user_mask))),
                )?
                .build()?
        } else {
            result
        };
        let restored_id = if max_ordinal == 0 {
            id
        } else {
            // The prefixed keys always have zero mask bits. The duplicate
            // ordinal starts above those keys in the native ID.
            let ordinal = bitwise_and(
                bitwise_shift_right(wide_id, lit(prefix_count as u64)),
                lit(!user_mask),
            );
            bitwise_or(ordinal, user_bits)
        };
        let restored_id =
            cast(restored_id, id_type.clone()).alias(Aggregate::INTERNAL_GROUPING_ID);
        let output = columns
            .into_iter()
            .enumerate()
            .map(|(index, column)| {
                if index == user_count {
                    restored_id.clone()
                } else {
                    Expr::Column(column)
                }
            })
            .chain(keys.into_iter().map(Expr::Column));
        let result = project_aggregate_output(aggregate, result, output)?;
        self.restore_captures(result, domain)
    }
}

fn grouping_set_positions(
    grouping: &GroupingSet,
    user_groups: &[&Expr],
) -> Result<Vec<Vec<usize>>> {
    let positions = (0..user_groups.len()).collect::<Vec<_>>();
    let sets = match grouping {
        GroupingSet::GroupingSets(sets) => sets
            .iter()
            .map(|set| {
                positions
                    .iter()
                    .copied()
                    .filter(|&index| set.contains(user_groups[index]))
                    .collect()
            })
            .collect(),
        GroupingSet::Rollup(_) => (0..=positions.len())
            .rev()
            .map(|end| positions[..end].to_vec())
            .collect(),
        GroupingSet::Cube(_) => {
            // Match the existing 4096-set limit for expanding mixed GROUP BY clauses.
            if positions.len() > 12 {
                return not_impl_err!(
                    "top-down decorrelation of CUBE with more than 4096 grouping sets"
                );
            }
            // Start with the full set so the native mask uses the original column order.
            powerset(&positions)?
                .into_iter()
                .rev()
                .map(|set| set.into_iter().copied().collect())
                .collect()
        }
    };
    Ok(sets)
}
