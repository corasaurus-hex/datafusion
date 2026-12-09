// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Lexical ownership carried between the experimental SQL binder and analyzer.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use arrow::datatypes::FieldRef;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Column, DFSchemaRef, Result, internal_err};

use super::{Extension, InvariantLevel, LogicalPlan, UserDefinedLogicalNodeCore};
use crate::Expr;

/// A lexical binding frame allocated by SQL planning.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[doc(hidden)]
pub struct BindingFrameId(u64);

static NEXT_FRAME: AtomicU64 = AtomicU64::new(0);

impl BindingFrameId {
    /// Allocate an identity that can survive clones and independently planned inputs.
    pub fn allocate() -> Self {
        Self(NEXT_FRAME.fetch_add(1, Relaxed))
    }

    /// Whether this process can contain plans with allocated frames.
    pub fn has_allocated() -> bool {
        NEXT_FRAME.load(Relaxed) != 0
    }

    /// Whether this frame is referenced by a surviving expression in the body.
    pub fn is_referenced_by(self, plan: &LogicalPlan) -> Result<bool> {
        Ok(plan.apply_with_subqueries(|plan| {
            plan.apply_expressions(|expr| {
                expr.apply(|expr| {
                    Ok(match expr {
                        Expr::BoundOuterReferenceColumn(reference)
                            if reference.binding.frame == self =>
                        {
                            TreeNodeRecursion::Stop
                        }
                        _ => TreeNodeRecursion::Continue,
                    })
                })
            })
        })? == TreeNodeRecursion::Stop)
    }
}

impl fmt::Display for BindingFrameId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A slot selected in a lexical frame before analysis.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[doc(hidden)]
pub struct OuterBinding {
    /// The frame supplying this slot.
    pub frame: BindingFrameId,
    /// The slot in the original frame schema.
    pub slot: usize,
}

/// A reference to a column in an enclosing SQL scope with its selected owner.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Clone, Debug, Eq, Hash, PartialEq, PartialOrd)]
#[doc(hidden)]
pub struct BoundOuterReferenceColumn {
    /// The field observed by the binder.
    pub field: FieldRef,
    /// The canonical column used for diagnostics.
    pub column: Column,
    /// The original lexical owner and slot.
    pub binding: OuterBinding,
    /// Whether name lookup would select this binding in the original scope.
    pub name_resolves_to_binding: bool,
}

/// Annotates the body of a subquery with the frame the enclosing operator supplies.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct CorrelationScope {
    /// Identity of the supplied frame.
    pub id: BindingFrameId,
    /// The schema the SQL binder used to number slots.
    pub original_schema: DFSchemaRef,
    /// The subquery body.
    pub body: Arc<LogicalPlan>,
}

impl CorrelationScope {
    /// Read the frame supplied to a body, if it carries an annotation.
    pub fn from_plan(plan: &LogicalPlan) -> Option<&Self> {
        let LogicalPlan::Extension(Extension { node }) = plan else {
            return None;
        };
        node.as_any().downcast_ref()
    }

    /// Attach the frame to the body.
    pub fn into_plan(self) -> LogicalPlan {
        LogicalPlan::Extension(Extension {
            node: Arc::new(self),
        })
    }
}

impl PartialEq for CorrelationScope {
    fn eq(&self, other: &Self) -> bool {
        (self.id, &self.original_schema, &self.body)
            == (other.id, &other.original_schema, &other.body)
    }
}

impl Eq for CorrelationScope {}

impl PartialOrd for CorrelationScope {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (self.id, &self.body)
            .partial_cmp(&(other.id, &other.body))
            .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}

impl Hash for CorrelationScope {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.id, &self.original_schema, &self.body).hash(state);
    }
}

impl UserDefinedLogicalNodeCore for CorrelationScope {
    fn name(&self) -> &str {
        "CorrelationScope"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.body]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.body.schema()
    }

    fn check_invariants(&self, check: InvariantLevel) -> Result<()> {
        match check {
            InvariantLevel::Always => Ok(()),
            InvariantLevel::Executable => {
                internal_err!("a lexical correlation scope survived analysis")
            }
        }
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        let Ok([body]) = <[_; 1]>::try_from(inputs) else {
            return internal_err!("a lexical correlation scope requires one input");
        };
        if !exprs.is_empty() {
            return internal_err!("a lexical correlation scope has no expressions");
        }
        Ok(Self {
            id: self.id,
            original_schema: Arc::clone(&self.original_schema),
            body: Arc::new(body),
        })
    }
}
