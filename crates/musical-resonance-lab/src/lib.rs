//! Bowed-string physical instrument, causal cochlear-style observation baseline,
//! and replayable perception-learning loop with per-subsystem state ownership.
//!
//! All hot-path DSP steps are allocation-free and use fixed-size state. Learning
//! updates run only at explicit block boundaries outside any audio callback.
//! Mechanism labels: mechanical modal model is DERIVED; rosin thermal/shear memory
//! is HYPOTHESIZED; learned residuals are never interpreted as human feeling.

pub mod body;
pub mod curve;
pub mod instrument;
pub mod observer;
pub mod predict;
pub mod replay;
pub mod room;
pub mod rosin;
pub mod sha256;
pub mod string;
pub mod wav;
pub mod worlds;
