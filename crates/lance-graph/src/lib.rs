// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance Graph Query Engine
//!
//! This crate provides graph query capabilities for Lance datasets using Cypher syntax.
//! It interprets Lance datasets as property graphs and translates Cypher queries into
//! DataFusion SQL queries for execution.
//!
//! # Features
//!
//! - Cypher query parsing and AST representation
//! - Graph pattern matching on columnar data
//! - Property graph interpretation of Lance datasets
//! - Translation to optimized SQL via DataFusion
//! - Support for nodes, relationships, and properties
//!
//! # Example
//!
//! ```no_run
//! use lance_graph::{CypherQuery, GraphConfig, Result};
//!
//! # fn example() -> Result<()> {
//! let config = GraphConfig::builder()
//!     .with_node_label("Person", "person_id")
//!     .with_relationship("KNOWS", "src_person_id", "dst_person_id")
//!     .build()?;
//!
//! let query = CypherQuery::new("MATCH (p:Person) WHERE p.age > 30 RETURN p.name")?
//!     .with_config(config);
//!
//! // Execute against a dataset (would need actual dataset integration)
//! // let results = query.execute(&dataset).await?;
//! # Ok(())
//! # }
//! ```

/// The Cypher front end lives in `lance-graph-cypher`, which has no engine
/// dependency. Re-exported here under the paths it always had.
pub use lance_graph_cypher::{
    ast, case_insensitive, config, logical_plan, parameter_substitution, parser, semantic,
};

pub mod cam_pq;
pub mod csr_index;
pub mod datafusion_planner;
pub mod dev_s3_env;
pub mod error;
/// The fold path: mask-risc, Quack and R2IL. Behind the `fold` feature, off by
/// default, because R2IL takes OGAR from a moving branch (DECISION FLOAT-REFS B).
#[cfg(feature = "fold")]
pub mod fold;
pub mod graph;
pub mod lance_native_planner;
pub mod lance_vector_search;
pub mod nsm;
pub mod query;
/// The curated consumer reasoning seam (NARS deduction, differential,
/// counterfactual, guard rules) — concept-blind. See the module docs before
/// adding anything: no domain vocabulary belongs here.
#[cfg(feature = "planner")]
pub mod reasoning;
pub mod soa_config;
pub mod spark_dialect;
pub mod sql_catalog;
pub mod sql_query;
pub mod table_readers;

/// Maximum allowed hops for variable-length relationship expansion (e.g., *1..N)
pub const MAX_VARIABLE_LENGTH_HOPS: u32 = 20;

pub use config::{GraphConfig, NodeMapping, RelationshipMapping};
pub use csr_index::{build_bidirectional_index, CsrIndex, CsrIndexBuilder};
pub use error::{GraphError, Result};
pub use lance_graph_catalog::{
    DirNamespace, GraphSourceCatalog, InMemoryCatalog, SimpleTableSource,
};
// Catalog provider re-exports
pub use lance_graph_catalog::{
    CatalogError, CatalogInfo, CatalogProvider, CatalogResult, ColumnInfo, Connector,
    DataSourceFormat, SchemaInfo, TableInfo, TableReader, TableType,
};
#[cfg(feature = "unity-catalog")]
pub use lance_graph_catalog::{UnityCatalogConfig, UnityCatalogProvider};
pub use lance_vector_search::VectorSearch;
pub use query::{CypherQuery, ExecutionStrategy, SqlDialect};
pub use sql_query::SqlQuery;
pub use table_readers::{default_table_readers, ParquetTableReader};
