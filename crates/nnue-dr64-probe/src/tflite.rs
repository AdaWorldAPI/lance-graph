//! TFLite softmax verdicts as evidence for one edge's F and C. Integer only.
//!
//! A TFLM int8 softmax output has scale 1/256 and zero point −128
//! (`softmax_common.cc:103-104`), so a verdict `q` is the probability
//! `(q + 128) / 256`. The byte is taken as given: the softmax that produced
//! it is the C++-exact transcode, not this crate's concern.
//!
//! Revision over independent verdicts is the sum of their evidence: each
//! verdict adds `q + 128` positive evidence in 1/256 units and one unit of
//! total evidence. F and C are read out of the sums, never revised byte by
//! byte, so the result does not depend on the order verdicts arrive in.
//!
//! - `F = Σ(q + 128) · 255 / (256 · N)`: the pooled probability on the
//!   0..255 frequency byte. TFLite's top code `127` is `255/256`, which reads
//!   as `254`.
//! - `C = N · 255 / (N + k)`: the NARS confidence for `N` verdicts, the same
//!   `m / (m + k)` arm-discovery uses, with `k` = [`NARS_PERSONALITY_K`].

use causal_edge::CausalEdge64;
use lance_graph_arm_discovery::NARS_PERSONALITY_K;

/// The evidence one edge has collected from TFLite verdicts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Verdicts {
    /// `Σ(q + 128)`, positive evidence in 1/256 units.
    pub positive: u64,
    /// Number of verdicts, `N`.
    pub count: u64,
}

impl Verdicts {
    /// Add one int8 softmax output.
    pub fn observe(&mut self, q: i8) {
        self.positive += u64::from((i16::from(q) + 128) as u16);
        self.count += 1;
    }

    /// The frequency and confidence bytes, or `None` with no verdict.
    pub fn truth(&self) -> Option<(u8, u8)> {
        if self.count == 0 {
            return None;
        }
        let f = self.positive * 255 / (256 * self.count);
        let k = u64::from(NARS_PERSONALITY_K);
        let c = self.count * 255 / (self.count + k);
        Some((f as u8, c as u8))
    }

    /// `edge` with its F and C set from the verdicts; unchanged with none.
    pub fn apply(&self, mut edge: CausalEdge64) -> CausalEdge64 {
        if let Some((f, c)) = self.truth() {
            edge.set_frequency_u8(f);
            edge.set_confidence_u8(c);
        }
        edge
    }
}
