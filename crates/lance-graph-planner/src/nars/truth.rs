//! NARS Truth Values — the data that lives on edges.
//!
//! Every edge has: frequency (f), confidence (c), temporal_index (t).
//! f = proportion of positive evidence (0..1)
//! c = total evidence weight (0..1, where 1 = maximum certainty)
//! t = when this truth was last updated
//!
//! # ⊘ SUPERSEDED AS THE CARRIER (2026-12-04) — truth lives in CausalEdge64 bytes
//!
//! VERIFIED-IN-CODE. The `f32` pair below is no longer where a new reasoning
//! path stores truth. The carrier is `CausalEdge64`: frequency and confidence
//! are two bytes at `causal_edge::layout::{FREQ_SHIFT, CONF_SHIFT}` (bits
//! 24-31 and 32-39), read with `frequency_u8()` / `confidence_u8()`. One edge
//! per live thought, its W naming the thought-git lane.
//!
//! Where the integer arithmetic is:
//!
//! - deduction / induction / abduction: `causal_edge::isa::truth::code` —
//!   exact integer, measured over all 2^32 inputs
//!   (`causal-edge/examples/truth_exact_probe.rs`).
//! - revision (pooling): `causal_edge::isa::truth::code::revision` — exact
//!   closed form, one rounding per output. `causal_edge::tables::NarsTables::revise`
//!   is the table alternative, and quantizes confidence into `c_levels`
//!   buckets at `(c_levels² + 1) × 128 KB` (32 MB at the 16-bucket maximum),
//!   so the closed form is what a consumer pooling a handful of premises
//!   wants.
//! - expectation (ranking): `lance_graph_thought_git::resolve::expectation_key`
//!   — `c·(2f − 255)`, which orders exactly as `c·(f − ½)` does.
//! - selection among rivals: `lance_graph_thought_git::resolve::decide` —
//!   certification, then expectation, then corroboration.
//!
//! One gap remains, and one was closed here:
//!
//! 1. CLOSED (2026-12-04). `isa::truth::code` carried deduction, induction and
//!    abduction but no `revision`, so the only integer pooling was the
//!    `NarsTables` lookup. `code::revision` now completes the set: exact,
//!    `Option` like its `f32` counterpart, and DEFINED at double saturation
//!    where the `f32` form returns `(0.0, NaN)` — a defect pinned for that
//!    path in `tests/ce64_isa_golden.rs`. MEASURED on the every-5th grid of
//!    `tests/ce64_truth_exact.rs`: the `f32` revision is off by a code on
//!    **8,710** rows, against 12 for deduction and 17 each for induction and
//!    abduction. Revision was by far the least accurate of the four in `f32`.
//! 2. OPEN. `CausalEdge64::revision` still reaches its result through the
//!    `f32` accessors at runtime (`edge.rs`), so the pooling method ON the
//!    byte carrier is not yet integer arithmetic, while its `execute`-reached
//!    siblings are. It can now route through `code::revision`; that is a
//!    behaviour change on a shipped method and is its own measured step.
//!
//! This type stays for the paths already written against it and every function
//! below is unchanged. New work takes the bytes.

/// NARS truth value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthValue {
    /// Frequency: proportion of positive evidence (0..1).
    pub frequency: f32,
    /// Confidence: total evidence weight (0..1).
    pub confidence: f32,
}

impl Default for TruthValue {
    fn default() -> Self {
        Self {
            frequency: 0.5,
            confidence: 0.0,
        }
    }
}

impl TruthValue {
    pub fn new(frequency: f32, confidence: f32) -> Self {
        Self {
            frequency: frequency.clamp(0.0, 1.0),
            confidence: confidence.clamp(0.0, 1.0),
        }
    }

    /// Expectation: weighted average of frequency and 0.5.
    /// Higher confidence → expectation closer to frequency.
    pub fn expectation(&self) -> f32 {
        self.confidence * (self.frequency - 0.5) + 0.5
    }

    /// Surprise: how unexpected this truth value is given prior expectation.
    pub fn surprise(&self, prior: f32) -> f32 {
        (self.frequency - prior).abs() * self.confidence
    }

    /// Evidence weight (w = c / (1 - c)).
    pub fn evidence_weight(&self) -> f32 {
        if self.confidence >= 1.0 {
            f32::MAX
        } else {
            self.confidence / (1.0 - self.confidence)
        }
    }

    /// NARS Revision: merge two truth values for the same statement.
    /// f_revised = (f1*w1 + f2*w2) / (w1 + w2)
    /// c_revised = (w1 + w2) / (w1 + w2 + 1)
    pub fn revise(&self, other: &TruthValue) -> TruthValue {
        let w1 = self.evidence_weight();
        let w2 = other.evidence_weight();
        let w_sum = w1 + w2;

        if w_sum < f32::EPSILON {
            return TruthValue::default();
        }

        let f_revised = (self.frequency * w1 + other.frequency * w2) / w_sum;
        let c_revised = w_sum / (w_sum + 1.0);

        TruthValue::new(f_revised, c_revised)
    }

    /// NARS Deduction: A→B, B→C ⊢ A→C.
    /// f_conclusion = f1 * f2
    /// c_conclusion = f1 * f2 * c1 * c2
    pub fn deduction(&self, other: &TruthValue) -> TruthValue {
        let f = self.frequency * other.frequency;
        let c = f * self.confidence * other.confidence;
        TruthValue::new(f, c)
    }

    /// NARS Induction: A→B, A→C ⊢ B→C.
    /// f_conclusion = f2
    /// c_conclusion = f1 * c1 * c2 / (f1 * c1 * c2 + 1)
    pub fn induction(&self, other: &TruthValue) -> TruthValue {
        let f = other.frequency;
        let w = self.frequency * self.confidence * other.confidence;
        let c = w / (w + 1.0);
        TruthValue::new(f, c)
    }

    /// NARS Abduction: A→B, C→B ⊢ A→C.
    /// f_conclusion = f1
    /// c_conclusion = f2 * c1 * c2 / (f2 * c1 * c2 + 1)
    pub fn abduction(&self, other: &TruthValue) -> TruthValue {
        let f = self.frequency;
        let w = other.frequency * self.confidence * other.confidence;
        let c = w / (w + 1.0);
        TruthValue::new(f, c)
    }

    /// NARS Analogy: `{S↔S′ (this = the belief), sim} ⊢ S′-substituted`.
    /// Given a belief truth (`self`) and a similarity truth (`sim`), the
    /// sibling-substituted conclusion carries `f = f·f_sim`, `c = c·c_sim·f_sim`
    /// (OpenNARS `analogy` = `and(c1, c2, f2)` on the confidence; the similarity
    /// premise's frequency discounts both). Used by the divergence tactic (TR)
    /// where the sibling comes from a `Sim` BELIEF, never a tree distance.
    pub fn analogy(&self, sim: &TruthValue) -> TruthValue {
        let f = self.frequency * sim.frequency;
        let c = self.confidence * sim.confidence * sim.frequency;
        TruthValue::new(f, c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_revision_increases_confidence() {
        let a = TruthValue::new(0.8, 0.5);
        let b = TruthValue::new(0.8, 0.5);
        let revised = a.revise(&b);

        assert!(
            revised.confidence > a.confidence,
            "Revision with agreeing evidence should increase confidence"
        );
        assert!(
            (revised.frequency - 0.8).abs() < 0.01,
            "Revision of agreeing evidence should preserve frequency"
        );
    }

    #[test]
    fn test_deduction_attenuates() {
        let premise = TruthValue::new(0.9, 0.8);
        let edge = TruthValue::new(0.7, 0.9);
        let conclusion = premise.deduction(&edge);

        assert!(conclusion.frequency < premise.frequency);
        assert!(conclusion.confidence < premise.confidence);
    }

    #[test]
    fn test_expectation() {
        let high = TruthValue::new(0.9, 0.8);
        let low = TruthValue::new(0.9, 0.1);

        assert!(
            high.expectation() > low.expectation(),
            "Higher confidence should push expectation toward frequency"
        );
    }
}
