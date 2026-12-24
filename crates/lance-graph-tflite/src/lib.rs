//! D-TFLP lab probe: a TFLite model (the EasyOCR recognizer) on native
//! kernels, certified operator by operator against the LiteRT reference
//! kernels, with each certification held as a CausalEdge64 register over the
//! 64 W thought lanes.
//!
//! Cold intake ([`model`]) decodes the FlatBuffer with pinned schema slots;
//! [`exec`] runs it on [`kernels`] (ndarray fixed-point for every int8
//! requantization); [`certify`] records the comparisons. [`program`] runs the
//! same kernels in memory that is planned at compile time ([`plan`]) and
//! allocated once per context; it is what a consumer runs repeatedly, and
//! [`exec`] stays the reference it is compared with.
//!
//! Renamed from `tflite-harvest-probe` (2026-12-04). No TFLite op signature
//! is registered as a behaviour-lens item yet; that is D-OCRL-1 in
//! `.claude/plans/ocr-lanes-registered-behaviour-v1.md`.

#![forbid(unsafe_code)]

pub mod certify;
mod direct;
pub mod easyocr;
pub mod exec;
pub mod fb;
pub mod fixtures;
pub mod improved;
pub mod kernels;
pub mod kernels_i8;
pub mod landmarks;
pub mod lanes;
pub mod model;
pub mod plan;
pub mod program;
pub mod registered;
pub mod resident;
pub mod value;
