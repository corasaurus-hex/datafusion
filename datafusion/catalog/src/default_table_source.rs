// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Default TableSource implementation used in DataFusion physical plans

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::TableProvider;
use crate::cte_worktable::CteWorkTable;

use arrow::datatypes::SchemaRef;
use datafusion_common::{Constraints, internal_err};
use datafusion_expr::{Expr, TableProviderFilterPushDown, TableSource, TableType};

/// Implements [`TableSource`] for a [`TableProvider`]
///
/// This structure adapts a [`TableProvider`] (a physical plan trait) to the
/// [`TableSource`] (logical plan trait).
///
/// It is used so logical plans in the `datafusion_expr` crate do not have a
/// direct dependency on physical plans, such as [`TableProvider`]s.
pub struct DefaultTableSource {
    /// table provider
    pub table_provider: Arc<dyn TableProvider>,
}

impl DefaultTableSource {
    /// Create a new DefaultTableSource to wrap a TableProvider
    pub fn new(table_provider: Arc<dyn TableProvider>) -> Self {
        Self { table_provider }
    }
}

impl TableSource for DefaultTableSource {
    /// Get a reference to the schema for this table
    fn schema(&self) -> SchemaRef {
        self.table_provider.schema()
    }

    /// Get a reference to applicable constraints, if any exists.
    fn constraints(&self) -> Option<&Constraints> {
        self.table_provider.constraints()
    }

    /// Get the type of this table for metadata/catalog purposes.
    fn table_type(&self) -> TableType {
        self.table_provider.table_type()
    }

    /// Tests whether the table provider can make use of any or all filter expressions
    /// to optimize data retrieval.
    fn supports_filters_pushdown(
        &self,
        filter: &[&Expr],
    ) -> datafusion_common::Result<Vec<TableProviderFilterPushDown>> {
        self.table_provider.supports_filters_pushdown(filter)
    }

    fn supports_skip_pushdown(&self) -> bool {
        self.table_provider.supports_skip_pushdown()
    }

    fn get_logical_plan(&'_ self) -> Option<Cow<'_, datafusion_expr::LogicalPlan>> {
        self.table_provider.get_logical_plan()
    }

    fn cte_work_table_name(&self) -> Option<&str> {
        self.table_provider
            .downcast_ref::<CteWorkTable>()
            .map(CteWorkTable::name)
    }

    fn rebuild_cte_work_table(
        &self,
        name: &str,
        schema: SchemaRef,
    ) -> Option<Arc<dyn TableSource>> {
        self.cte_work_table_name()?;
        Some(provider_as_source(Arc::new(CteWorkTable::new(
            name, schema,
        ))))
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.table_provider.get_column_default(column)
    }
}

/// Wrap TableProvider in TableSource
pub fn provider_as_source(
    table_provider: Arc<dyn TableProvider>,
) -> Arc<dyn TableSource> {
    Arc::new(DefaultTableSource::new(table_provider))
}

struct TableFunctionSource {
    source: DefaultTableSource,
    identity: u64,
}

impl TableSource for TableFunctionSource {
    fn schema(&self) -> SchemaRef {
        self.source.schema()
    }

    fn scan_identity(&self) -> Option<u64> {
        Some(self.identity)
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.source.constraints()
    }

    fn table_type(&self) -> TableType {
        self.source.table_type()
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> datafusion_common::Result<Vec<TableProviderFilterPushDown>> {
        self.source.supports_filters_pushdown(filters)
    }

    fn supports_skip_pushdown(&self) -> bool {
        self.source.supports_skip_pushdown()
    }

    fn get_logical_plan(&'_ self) -> Option<Cow<'_, datafusion_expr::LogicalPlan>> {
        self.source.get_logical_plan()
    }

    fn cte_work_table_name(&self) -> Option<&str> {
        self.source.cte_work_table_name()
    }

    fn rebuild_cte_work_table(
        &self,
        name: &str,
        schema: SchemaRef,
    ) -> Option<Arc<dyn TableSource>> {
        self.source.rebuild_cte_work_table(name, schema)
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.source.get_column_default(column)
    }
}

/// Adapt the provider returned by one table-function invocation.
///
/// Even two calls with the same arguments can produce different providers.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn table_function_as_source(
    provider: Arc<dyn TableProvider>,
) -> Arc<dyn TableSource> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    Arc::new(TableFunctionSource {
        source: DefaultTableSource::new(provider),
        identity: NEXT_ID.fetch_add(1, Ordering::Relaxed),
    })
}

/// Access the original [`TableProvider`] from a source adapted by DataFusion.
pub fn source_as_provider(
    source: &Arc<dyn TableSource>,
) -> datafusion_common::Result<Arc<dyn TableProvider>> {
    let source = source.downcast_ref::<DefaultTableSource>().or_else(|| {
        source
            .downcast_ref::<TableFunctionSource>()
            .map(|source| &source.source)
    });
    match source {
        Some(source) => Ok(Arc::clone(&source.table_provider)),
        None => internal_err!("TableSource was not created from a TableProvider"),
    }
}

#[test]
fn preserves_table_type() {
    use async_trait::async_trait;
    use datafusion_common::DataFusionError;

    #[derive(Debug)]
    struct TestTempTable;

    #[async_trait]
    impl TableProvider for TestTempTable {
        fn table_type(&self) -> TableType {
            TableType::Temporary
        }

        fn schema(&self) -> SchemaRef {
            unimplemented!()
        }

        async fn scan(
            &self,
            _: &dyn crate::Session,
            _: Option<&[usize]>,
            _: &[Expr],
            _: Option<usize>,
        ) -> Result<Arc<dyn datafusion_physical_plan::ExecutionPlan>, DataFusionError>
        {
            unimplemented!()
        }
    }

    let table_source = DefaultTableSource::new(Arc::new(TestTempTable));
    assert_eq!(table_source.table_type(), TableType::Temporary);
}
