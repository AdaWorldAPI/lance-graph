// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What the front end can fail with. `lance_graph::GraphError` has these
//! variants plus the engines' own errors, and converts from this type
//! variant by variant.

use snafu::{prelude::*, Location};

pub type Result<T> = std::result::Result<T, CypherError>;

/// A Cypher query that cannot be parsed, bound or planned.
#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum CypherError {
    /// Error parsing Cypher query syntax
    #[snafu(display("Cypher parse error at position {position}: {message}"))]
    ParseError {
        message: String,
        position: usize,
        location: Location,
    },

    /// Error with graph configuration
    #[snafu(display("Graph configuration error: {message}"))]
    ConfigError { message: String, location: Location },

    /// Error during query planning
    #[snafu(display("Query planning error: {message}"))]
    PlanError { message: String, location: Location },

    /// Unsupported Cypher feature
    #[snafu(display("Unsupported Cypher feature: {feature}"))]
    UnsupportedFeature { feature: String, location: Location },
}
