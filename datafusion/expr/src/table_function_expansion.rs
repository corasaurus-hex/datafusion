// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, FieldRef, Metadata};
use datafusion_common::{DFSchema, DFSchemaRef, Result, TableReference, internal_err};

use crate::logical_plan::{Extension, UserDefinedLogicalNodeCore};
use crate::{Expr, LogicalPlan, LogicalPlanBuilder};

/// Functions with a built-in expansion contract and a known output schema.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableFunctionKind {
    /// The inclusive native series.
    GenerateSeries,
    /// The exclusive native series.
    Range,
    /// SQL list expansion.
    Unnest,
}

/// Expand native table-function arguments for each row of the input.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TableFunctionExpansion {
    kind: TableFunctionKind,
    input: Arc<LogicalPlan>,
    args: Vec<Expr>,
    ordinality: bool,
    filter: Option<Expr>,
    preserve_empty: bool,
    schema: DFSchemaRef,
}

impl TableFunctionExpansion {
    /// Plan the function in its original lexical scope.
    pub fn plan(
        kind: TableFunctionKind,
        args: Vec<Expr>,
        fields: Vec<(Option<TableReference>, FieldRef)>,
        ordinality: bool,
    ) -> Result<LogicalPlan> {
        let mut fields = fields;
        if ordinality {
            fields.push((
                None,
                Arc::new(Field::new("ordinality", DataType::Int64, false)),
            ));
        }
        Ok(Self {
            kind,
            input: Arc::new(LogicalPlanBuilder::empty(true).build()?),
            args,
            ordinality,
            filter: None,
            preserve_empty: false,
            schema: Arc::new(DFSchema::new_with_metadata(fields, Metadata::default())?),
        }
        .into_plan())
    }

    /// Attach the lateral left input after resolving the original captures.
    pub fn with_input(
        &self,
        input: Arc<LogicalPlan>,
        args: Vec<Expr>,
        filter: Option<Expr>,
        preserve_empty: bool,
        schema: DFSchemaRef,
    ) -> LogicalPlan {
        Self {
            input,
            args,
            filter,
            preserve_empty,
            schema,
            ..self.clone()
        }
        .into_plan()
    }

    /// Reconstruct an expansion whose input and arguments already share a scope.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn try_from_encoded(
        kind: TableFunctionKind,
        input: Arc<LogicalPlan>,
        args: Vec<Expr>,
        options: (bool, bool),
        filter: Option<Expr>,
        schema: DFSchemaRef,
    ) -> Result<LogicalPlan> {
        use crate::ExprSchemable;
        for arg in &args {
            arg.get_type(input.schema())?;
        }
        if let Some(predicate) = &filter
            && predicate.get_type(&schema)? != DataType::Boolean
        {
            return datafusion_common::plan_err!(
                "TableFunctionExpansion filter must be Boolean"
            );
        }
        let (ordinality, preserve_empty) = options;
        Ok(Self {
            kind,
            input,
            args,
            ordinality,
            filter,
            preserve_empty,
            schema,
        }
        .into_plan())
    }

    fn into_plan(self) -> LogicalPlan {
        LogicalPlan::Extension(Extension {
            node: Arc::new(self),
        })
    }

    /// Return the native function that generates the rows.
    pub fn kind(&self) -> TableFunctionKind {
        self.kind
    }

    /// Return the row-local argument expressions.
    pub fn args(&self) -> &[Expr] {
        &self.args
    }

    /// Return the optional join predicate.
    pub fn filter(&self) -> Option<&Expr> {
        self.filter.as_ref()
    }

    /// Return whether the expansion generates ordinality.
    pub fn ordinality(&self) -> bool {
        self.ordinality
    }

    /// Return whether to pad the right side when there are no matches.
    pub fn preserve_empty(&self) -> bool {
        self.preserve_empty
    }
}

impl PartialOrd for TableFunctionExpansion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (
            self.kind,
            &self.input,
            &self.args,
            self.ordinality,
            &self.filter,
            self.preserve_empty,
        )
            .partial_cmp(&(
                other.kind,
                &other.input,
                &other.args,
                other.ordinality,
                &other.filter,
                other.preserve_empty,
            ))
            .filter(|order| *order != Ordering::Equal || self == other)
    }
}

impl UserDefinedLogicalNodeCore for TableFunctionExpansion {
    fn name(&self) -> &'static str {
        "TableFunctionExpansion"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        self.args.iter().chain(&self.filter).cloned().collect()
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "TableFunctionExpansion: {:?}({})",
            self.kind,
            crate::expr_vec_fmt!(&self.args)
        )
    }
    fn with_exprs_and_inputs(
        &self,
        mut exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if inputs.len() != 1
            || exprs.len() != self.args.len() + usize::from(self.filter.is_some())
        {
            return internal_err!(
                "invalid table function expansion expressions or inputs"
            );
        }
        let filter = self.filter.as_ref().map(|_| exprs.pop().unwrap());
        Ok(Self {
            input: Arc::new(inputs.remove(0)),
            args: exprs,
            filter,
            ..self.clone()
        })
    }
}
