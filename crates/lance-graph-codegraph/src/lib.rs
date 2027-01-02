//! Codegraph queries and structural diagnostics over the ruff_charon store
//! artifacts (`*.rows.tsv`), folded through the xlog cube. This crate reads
//! the artifact format itself and has no dependency on ruff_charon.
#![forbid(unsafe_code)]

pub mod artifact;
pub mod artifact_bin;
pub mod certificate;
pub mod certificate_store;
pub mod diag;
pub mod effects;
pub mod graph;
pub mod impact_report;
#[cfg(test)]
mod lab_wal;
#[cfg(test)]
mod exo547_native_precursor;
pub mod occurrences;
pub mod proofs;
pub mod query;

pub use graph::{Codegraph, IntakeRefusal, Pos, RefreshRefusal, RefreshStats, RunStatus};
