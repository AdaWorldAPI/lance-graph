//! Numerical kernels, carrier admission, and measured execution costs for
//! bidirectional circular observation, lagged coherence, motion-compensated
//! residuals, circular harmonics, streaming attention, and phase probes.
//!
//! Every kernel operates on borrowed slices or caller-owned scratch and
//! consumes ordinal lists that the caller has already filtered and
//! authorized. Kernels never decide authorization, never store reciprocal
//! relations, never persist counts, and never materialize an observer by
//! participant matrix outside test-only verification oracles.

pub mod circ_harm;
pub mod echolot_c;
pub mod motion;
pub mod phase;
pub mod signed360_num;
pub mod stream;
pub mod wind;
