// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::{fmt, sync::Arc};

use datafusion_common::{DFSchemaRef, NullEquality, Result, internal_err};

use super::{
    Distinct, Extension, InvariantLevel, Join, JoinConstraint, JoinType, LogicalPlan,
    Projection, UserDefinedLogicalNodeCore,
};
use crate::Expr;

/// Set-operation intent attached to an INTERSECT or EXCEPT membership join.
///
/// The join supplies positional alignment and the analyzer's comparison coercions.
/// A projected inner join can choose required fields from the matched right row.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Hash)]
#[doc(hidden)]
pub struct SetOperation {
    input: Arc<LogicalPlan>,
    is_all: bool,
}

impl SetOperation {
    /// Preserve the quantifier of a set operation built as a membership join.
    #[doc(hidden)]
    pub fn annotate(input: LogicalPlan, is_all: bool) -> Result<LogicalPlan> {
        Self::validate_input(&input, is_all)?;
        Ok(LogicalPlan::Extension(Extension {
            node: Arc::new(Self {
                input: Arc::new(input),
                is_all,
            }),
        }))
    }

    fn input_join(input: &LogicalPlan) -> Option<&Join> {
        let input = match input {
            LogicalPlan::Projection(projection) => projection.input.as_ref(),
            input => input,
        };
        match input {
            LogicalPlan::Join(join) => Some(join),
            _ => None,
        }
    }

    fn validate_input(input: &LogicalPlan, is_all: bool) -> Result<&Join> {
        let Some(join) = Self::input_join(input) else {
            return internal_err!("a set operation requires a membership join");
        };
        let left = join.left.schema();
        let right = join.right.schema();
        let valid_kind = match input {
            LogicalPlan::Projection(projection) => {
                join.join_type == JoinType::Inner
                    && projection.expr.len() == left.fields().len()
                    && (is_all
                        || (matches!(
                            join.left.as_ref(),
                            LogicalPlan::Distinct(Distinct::All(_))
                        ) && matches!(
                            join.right.as_ref(),
                            LogicalPlan::Distinct(Distinct::All(_))
                        )))
            }
            _ => matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti),
        };
        let valid = valid_kind
            && join.join_constraint == JoinConstraint::On
            && join.null_equality == NullEquality::NullEqualsNull
            && !join.null_aware
            && join.filter.is_none()
            && join.on.len() == left.fields().len()
            && join.on.len() == right.fields().len()
            && join.on.iter().enumerate().all(|(slot, (l, r))| {
                l.get_as_join_column().is_some_and(|column| {
                    left.index_of_column(column)
                        .is_ok_and(|index| index == slot)
                }) && r.get_as_join_column().is_some_and(|column| {
                    right
                        .index_of_column(column)
                        .is_ok_and(|index| index == slot)
                })
            });
        if !valid {
            return internal_err!("invalid set-operation membership join");
        }
        Ok(join)
    }

    /// Read the set-operation annotation, when present.
    #[doc(hidden)]
    pub fn from_plan(plan: &LogicalPlan) -> Option<&Self> {
        let LogicalPlan::Extension(Extension { node }) = plan else {
            return None;
        };
        node.as_any().downcast_ref()
    }

    /// Read the membership join and its comparison expressions.
    #[doc(hidden)]
    pub fn join(&self) -> &Join {
        Self::input_join(&self.input).expect("validated set-operation join")
    }

    /// Read the projection that selects required fields from a paired right row.
    #[doc(hidden)]
    pub fn projection(&self) -> Option<&Projection> {
        match self.input.as_ref() {
            LogicalPlan::Projection(projection) => Some(projection),
            _ => None,
        }
    }

    /// Whether this operation preserves duplicate occurrences.
    #[doc(hidden)]
    pub fn is_all(&self) -> bool {
        self.is_all
    }
}

impl UserDefinedLogicalNodeCore for SetOperation {
    fn name(&self) -> &str {
        "SetOperation"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.input.as_ref()]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.input.schema()
    }

    fn check_invariants(&self, check: InvariantLevel) -> Result<()> {
        match check {
            InvariantLevel::Always => Ok(()),
            InvariantLevel::Executable => {
                internal_err!("a set-operation annotation survived analysis")
            }
        }
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.join().join_type {
            JoinType::LeftSemi | JoinType::Inner => "INTERSECT",
            JoinType::LeftAnti => "EXCEPT",
            _ => unreachable!("validated membership join"),
        };
        let quantifier = if self.is_all { "ALL" } else { "DISTINCT" };
        write!(f, "SetOperation: {kind} {quantifier}")
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        let Ok([input]) = <[_; 1]>::try_from(inputs) else {
            return internal_err!("a set-operation annotation requires one input");
        };
        let join = Self::validate_input(&input, self.is_all)?;
        if !exprs.is_empty() || join.join_type != self.join().join_type {
            return internal_err!(
                "a set-operation annotation requires its membership join"
            );
        }
        Ok(Self {
            input: Arc::new(input),
            is_all: self.is_all,
        })
    }
}
