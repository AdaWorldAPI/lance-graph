// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The Cypher front end: text to a bound logical plan, and nothing after it.
//!
//! ```text
//! text ─parser─▶ ast ─semantic─▶ ast ($params substituted) ─logical_plan─▶ LogicalOperator
//! ```
//!
//! No engine lives here. DataFusion (`lance-graph`) and Quack
//! (`lance-graph-cypher-quack`) both start from [`logical_plan::LogicalOperator`],
//! so there is one Cypher parser and a consumer that wants Quack does not
//! build DataFusion.
//!
//! The modules came from `lance-graph`, which re-exports them under their old
//! paths. They were inherited from upstream lance-graph; their bodies are
//! unchanged, so an upstream change to one still applies here as a patch.

pub mod ast;
pub mod case_insensitive;
pub mod config;
pub mod error;
pub mod logical_plan;
pub mod parameter_substitution;
pub mod parser;
pub mod semantic;

pub use config::{GraphConfig, NodeMapping, RelationshipMapping};
pub use error::{CypherError, Result};
