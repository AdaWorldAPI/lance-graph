//! CausalEdge64: the atomic causal unit.
//!
//! One u64. One register. One read. Full causal edge with epistemic state.

use super::pearl::CausalMask;
use super::plasticity::PlasticityState;
use crate::isa::{Compose, IsaFault, Opcode};
use crate::orientation::Orientation;

/// NARS inference types encoded in 3 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InferenceType {
    /// A→B, B→C ⊢ A→C. Follow the chain.
    Deduction = 0,
    /// A→B, A→C ⊢ B→C. Generalize from shared cause.
    Induction = 1,
    /// A→B, C→B ⊢ A→C. Infer from shared effect.
    Abduction = 2,
    /// Merge two truth values for the same statement.
    Revision = 3,
    /// Combine complementary evidence across domains.
    Synthesis = 4,
    /// Do-calculus intervention: fix a variable by external action (Pearl's do-operator).
    /// Signals that the edge represents an interventional distribution P(Y | do(X=x)).
    Intervention = 5,
    /// Counterfactual: reason about what would have happened under a different world.
    /// Requires SPO mask + high confidence (see [`CausalEdge64::counterfactual_ready`]).
    Counterfactual = 6,
    /// Reserved for future inference types.
    Reserved7 = 7,
}

impl InferenceType {
    // Used only on the v1 (non-`causal-edge-v2-layout`) read path; under v2 the
    // 4-bit signed mantissa decode (`from_mantissa`) supersedes it. Dead under
    // the default v2 feature, live under `--no-default-features`.
    #[allow(dead_code)]
    #[inline]
    fn from_bits(v: u8) -> Self {
        match v & 0b111 {
            0 => Self::Deduction,
            1 => Self::Induction,
            2 => Self::Abduction,
            3 => Self::Revision,
            4 => Self::Synthesis,
            5 => Self::Intervention,
            6 => Self::Counterfactual,
            _ => Self::Reserved7,
        }
    }

    /// Convert to the v2 signed inference mantissa (i4, range −8..+7).
    ///
    /// Mapping per pr-ce64-mb-2-causaledge64-v2.md §"Signed Mantissa Rationale":
    /// - Positive mantissa (+1..+7) = forward-chain direction.
    /// - Negative mantissa (−1..−7) = backward-chain direction.
    /// - Zero (0) = Identity / neutral — bare SPO assertions, no active NARS rule.
    ///
    /// Slot table (|mantissa| = base rule index):
    ///   0=Identity, 1=Deduction(+)/Abduction(-), 2=Induction(+)/Contraposition(-),
    ///   3=Exemplification(+)/Analogy-negative(-), 4=Revision+(+)/Revision-(-),
    ///   5=Synthesis(+)/Decomposition(-),
    ///   6=Intervention(+)/Counterfactual(-) [PR-LL-1 absorbed per L-9],
    ///   7=Extension(+)/Intension-negative(-) [future].
    #[inline]
    pub const fn to_mantissa(self) -> i8 {
        match self {
            // Forward-chain (positive mantissa)
            Self::Deduction => 1,
            Self::Induction => 2,
            // NOTE: Abduction is backward in the signed encoding; v1 enum maps it to +3 slot
            // for forward semantics, but in v2 signed scheme Abduction is negative direction.
            // For v1 back-compat, Abduction here returns the forward slot (+3 = Exemplification
            // slot). Callers must use from_mantissa() to distinguish signed direction.
            Self::Abduction => -1,   // backward: |1| = Abduction
            Self::Revision => 4,     // forward: Revision-positive slot
            Self::Synthesis => 5,    // forward: Synthesis slot
            Self::Intervention => 6, // forward: PR-LL-1 Intervention (+6 per L-9)
            // Backward-chain (negative mantissa)
            Self::Counterfactual => -6, // backward: PR-LL-1 Counterfactual (−6 per L-9)
            Self::Reserved7 => 7,       // extension slot (positive, forward)
        }
    }

    /// Construct from the v2 signed inference mantissa (i4, range −8..+7).
    ///
    /// Maps magnitude + sign to the closest v1 InferenceType for back-compat.
    /// Positive values = forward-chain; negative values = backward-chain.
    /// Zero = Identity (returns Deduction as the neutral forward-chain rule).
    #[inline]
    pub fn from_mantissa(m: i8) -> Self {
        let mag = m.unsigned_abs() & 0x7; // magnitude 0..7
        let forward = m >= 0;
        match mag {
            0 => Self::Deduction, // 0 = Identity/neutral → treat as Deduction
            1 => {
                if forward {
                    Self::Deduction
                } else {
                    Self::Abduction
                }
            }
            2 => {
                if forward {
                    Self::Induction
                } else {
                    Self::Abduction
                }
            } // Contraposition → Abduction
            3 => {
                if forward {
                    Self::Synthesis
                } else {
                    Self::Abduction
                }
            } // Exemplification / Analogy-neg
            4 => Self::Revision,  // Revision +/- (same enum, sign distinguishes)
            5 => Self::Synthesis, // Synthesis / Decomposition (same enum, sign distinguishes)
            6 => {
                if forward {
                    Self::Intervention
                } else {
                    Self::Counterfactual
                }
            } // PR-LL-1 (L-9)
            _ => Self::Reserved7, // 7 = Extension / Intension-negative (future)
        }
    }
}

/// The 64-bit causal neuron.
///
/// Layout (LSB to MSB):
/// ```text
/// [0:7]   S palette index
/// [8:15]  P palette index
/// [16:23] O palette index
/// [24:31] NARS frequency (u8, f = val/255)
/// [32:39] NARS confidence (u8, c = val/255)
/// [40:42] Causal mask (3 bits, Pearl's 2³)
/// [43:45] Direction triad (3 bits, sign(dim0) per S,P,O)
/// [46:48] Inference type (3 bits)
/// [49:51] Plasticity flags (3 bits, hot/cold per S,P,O)
/// [52:63] Temporal index (12 bits, 4096 time slots)
/// ```
///
/// `#[repr(transparent)]`: a single-`u64` newtype whose layout is GUARANTEED
/// identical to `u64`, so `&[CausalEdge64]` can be soundly reinterpreted as
/// `&[u64]` (the zero-copy `MailboxSoaView::edges_raw` borrow in
/// `cognitive-shader-driver`). Layout-neutral — the in-memory representation
/// was already a bare `u64`; this only documents and compiler-enforces it for
/// the reinterpret (a future second field becomes a compile error). Mirrors
/// the ndarray twin `ndarray::hpc::causal_diff::CausalEdge64`.
///
/// # Register contract (D-CE64-NEXTSTATE-0)
///
/// - **Bit numbering:** bit 0 is the least significant bit of the `u64`; the
///   v2 fields are the `*_SHIFT` / `*_MASK` constants in [`crate::layout`].
/// - **Byte order:** in memory the word is a native `u64`. Its canonical byte
///   form is [`CausalEdge64::to_le_bytes`] (bits 59..63 land in byte 7, bits
///   3..7). Nothing in-tree persists a v2 edge as bytes today; a writer that
///   does must use this form.
/// - **Sparse update:** every `with_*` / `set_*` v2 writer is one mask and
///   insert on the word, and leaves every bit outside its field unchanged.
///   Writing bits 59..63 with `with_spare` + `with_truth` compiles to
///   `bzhi; shl; or` on x86-64 (no decode/repack).
/// - **Cycle semantics:** a write through `MailboxSoA::write_row` lands in
///   place and is visible at once; the mailbox does not double-buffer. A
///   state certified in cycle k is authoritative from cycle k+1 only by read
///   discipline: read the register once at cycle start, and treat a row
///   whose `last_write_cycle` equals the current cycle as pending.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CausalEdge64(pub u64);

// Bit field positions and masks
const S_SHIFT: u32 = 0;
const P_SHIFT: u32 = 8;
const O_SHIFT: u32 = 16;
const FREQ_SHIFT: u32 = 24;
const CONF_SHIFT: u32 = 32;
const CAUSAL_SHIFT: u32 = 40;
const ORIENT_SHIFT: u32 = 43;
const INFER_SHIFT: u32 = 46;
// v1 plasticity bit position; under v2 plasticity moves to `crate::layout::PLAST_SHIFT`.
// Live on the v1 pack/read paths, dead under the default v2 feature.
#[allow(dead_code)]
const PLAST_SHIFT: u32 = 49;
const TEMPORAL_SHIFT: u32 = 52;

const BYTE_MASK: u64 = 0xFF;
const BITS3_MASK: u64 = 0b111;
const BITS12_MASK: u64 = 0xFFF;

impl CausalEdge64 {
    /// Canonical little-endian bytes of the word (the form a persisted or
    /// transported edge uses; see the register contract on the type).
    /// Mirrors `EpisodicEdges64::to_le_bytes`.
    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    /// Reconstruct from canonical little-endian bytes.
    #[inline]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(bytes))
    }

    /// Zero edge: unknown, no evidence, no time.
    pub const ZERO: Self = Self(0);

    /// Pack all fields into a CausalEdge64 (v1 signature — retained for back-compat).
    ///
    /// When `causal-edge-v2-layout` is enabled:
    /// - The inference parameter is packed as a 3-bit value into bits 46-48 (lower
    ///   3 bits of the 4-bit mantissa field). This is compatible with v2 reads via
    ///   `inference_mantissa()` for non-negative v1 InferenceType values (0..7).
    /// - Plasticity is packed at v2 PLAST_SHIFT=50 (bits 50-52), not v1 PLAST_SHIFT=49.
    /// - **The `temporal` parameter is IGNORED.** Bits 52-63 are reclaimed by v2 for
    ///   W-slot (53-58), truth-band lens (59-60), and spare (61-63); bit 52 belongs
    ///   to plasticity. Writing temporal into those bits would corrupt the reclaim
    ///   zone (see plan §6 Option F, decision L-2). Use `pack_v2()` for new code.
    ///
    /// For new code, prefer `pack_v2()` (feature `causal-edge-v2-layout`).
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "v1 packer: one argument per packed field, public API kept for back-compat"
    )]
    pub fn pack(
        s_idx: u8,
        p_idx: u8,
        o_idx: u8,
        frequency: u8,
        confidence: u8,
        causal_mask: CausalMask,
        orientation: Orientation,
        inference: InferenceType,
        plasticity: PlasticityState,
        temporal: u16,
    ) -> Self {
        let mut v: u64 = 0;
        v |= (s_idx as u64) << S_SHIFT;
        v |= (p_idx as u64) << P_SHIFT;
        v |= (o_idx as u64) << O_SHIFT;
        v |= (frequency as u64) << FREQ_SHIFT;
        v |= (confidence as u64) << CONF_SHIFT;
        v |= ((causal_mask as u64) & BITS3_MASK) << CAUSAL_SHIFT;
        v |= (orientation.code() as u64) << ORIENT_SHIFT;
        // v2 layout: write the signed mantissa (4 bits, bits 46-49) via the
        // enum→mantissa mapping so that subsequent reads via inference_mantissa()
        // + InferenceType::from_mantissa() round-trip the *semantic* meaning.
        // Writing the raw enum discriminant into 3 bits would silently re-route
        // Abduction(2) as Induction(+2), Revision(3) as Synthesis(+3), etc.
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            let mantissa_raw = (inference.to_mantissa() as u8) as u64 & 0xF;
            v |= mantissa_raw << INFER_SHIFT;
            v |= ((plasticity.bits() as u64) & BITS3_MASK) << crate::layout::PLAST_SHIFT;
            // v2: temporal is IGNORED. Bits 52-63 are reclaimed for plasticity[2]
            // + W-slot + truth + spare per plan §6 Option F / L-2. Writing the
            // v1 temporal here would corrupt the reclaim zone; silently drop it.
            let _ = temporal;
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            v |= ((inference as u8 as u64) & BITS3_MASK) << INFER_SHIFT;
            v |= ((plasticity.bits() as u64) & BITS3_MASK) << PLAST_SHIFT;
            v |= ((temporal as u64) & BITS12_MASK) << TEMPORAL_SHIFT;
        }
        Self(v)
    }

    // ─── Palette Indices ────────────────────────────────────────────

    /// Subject palette index.
    #[inline(always)]
    pub fn s_idx(self) -> u8 {
        (self.0 >> S_SHIFT) as u8
    }

    /// Predicate palette index.
    #[inline(always)]
    pub fn p_idx(self) -> u8 {
        (self.0 >> P_SHIFT) as u8
    }

    /// Object palette index.
    #[inline(always)]
    pub fn o_idx(self) -> u8 {
        (self.0 >> O_SHIFT) as u8
    }

    /// Set subject palette index.
    #[inline]
    pub fn set_s_idx(&mut self, v: u8) {
        self.0 = (self.0 & !(BYTE_MASK << S_SHIFT)) | ((v as u64) << S_SHIFT);
    }

    /// Set predicate palette index.
    #[inline]
    pub fn set_p_idx(&mut self, v: u8) {
        self.0 = (self.0 & !(BYTE_MASK << P_SHIFT)) | ((v as u64) << P_SHIFT);
    }

    /// Set object palette index.
    #[inline]
    pub fn set_o_idx(&mut self, v: u8) {
        self.0 = (self.0 & !(BYTE_MASK << O_SHIFT)) | ((v as u64) << O_SHIFT);
    }

    // ─── NARS Truth ─────────────────────────────────────────────────

    /// NARS frequency as u8 (raw quantized value).
    #[inline(always)]
    pub fn frequency_u8(self) -> u8 {
        (self.0 >> FREQ_SHIFT) as u8
    }

    /// NARS confidence as u8 (raw quantized value).
    #[inline(always)]
    pub fn confidence_u8(self) -> u8 {
        (self.0 >> CONF_SHIFT) as u8
    }

    /// NARS frequency as f32 in [0, 1].
    #[inline]
    pub fn frequency(self) -> f32 {
        self.frequency_u8() as f32 / 255.0
    }

    /// NARS confidence as f32 in [0, 1].
    #[inline]
    pub fn confidence(self) -> f32 {
        self.confidence_u8() as f32 / 255.0
    }

    /// NARS expectation: c * (f - 0.5) + 0.5.
    #[inline]
    pub fn expectation(self) -> f32 {
        let f = self.frequency();
        let c = self.confidence();
        c * (f - 0.5) + 0.5
    }

    /// Evidence weight: c / (1 - c). Returns u16::MAX if c == 255.
    #[inline]
    pub fn evidence_weight(self) -> f32 {
        crate::isa::truth::evidence_weight(self.confidence())
    }

    /// Set frequency (u8).
    #[inline]
    pub fn set_frequency_u8(&mut self, v: u8) {
        self.0 = (self.0 & !(BYTE_MASK << FREQ_SHIFT)) | ((v as u64) << FREQ_SHIFT);
    }

    /// Set confidence (u8).
    #[inline]
    pub fn set_confidence_u8(&mut self, v: u8) {
        self.0 = (self.0 & !(BYTE_MASK << CONF_SHIFT)) | ((v as u64) << CONF_SHIFT);
    }

    /// Set frequency from f32.
    #[inline]
    pub fn set_frequency(&mut self, f: f32) {
        self.set_frequency_u8((f.clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    /// Set confidence from f32.
    #[inline]
    pub fn set_confidence(&mut self, c: f32) {
        self.set_confidence_u8((c.clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    // ─── Causal Mask (Pearl's 2³) ───────────────────────────────────

    /// The 3-bit causal projection mask.
    #[inline(always)]
    pub fn causal_mask(self) -> CausalMask {
        CausalMask::from_bits(((self.0 >> CAUSAL_SHIFT) & BITS3_MASK) as u8)
    }

    /// Set the causal mask.
    #[inline]
    pub fn set_causal_mask(&mut self, m: CausalMask) {
        self.0 = (self.0 & !(BITS3_MASK << CAUSAL_SHIFT))
            | (((m as u8 as u64) & BITS3_MASK) << CAUSAL_SHIFT);
    }

    /// Match if this edge's causal mask contains AT LEAST the bits in `query_mask`.
    ///
    /// `query_mask` is interpreted as the low 3 bits of the Pearl 2³ packing
    /// (S=0b100, P=0b010, O=0b001 — see [`CausalMask`]). Higher bits are ignored.
    ///
    /// This is the query-side predicate used by graph WHERE clauses to filter
    /// edges by causal type. For example, `query_mask = CausalMask::PO as u8`
    /// (`0b011`) matches every edge whose causal mask has at least the P and O
    /// planes active — i.e. interventional edges (`PO`) and counterfactual
    /// edges (`SPO`), but not pure association (`SO`).
    ///
    /// Semantics:
    /// - `query_mask == edge_mask`: full match
    /// - `query_mask` is a subset of `edge_mask`: subset match
    /// - `query_mask` and `edge_mask` are disjoint (sharing no required bits):
    ///   no match
    /// - `query_mask == 0` (`CausalMask::None`): matches every edge — there
    ///   are no required bits, so the predicate is vacuously satisfied.
    #[inline(always)]
    pub const fn matches_causal(&self, query_mask: u8) -> bool {
        let q = query_mask & 0b111;
        let edge_mask = ((self.0 >> CAUSAL_SHIFT) & BITS3_MASK) as u8;
        (edge_mask & q) == q
    }

    /// Type-safe variant of [`Self::matches_causal`] taking a [`CausalMask`].
    #[inline(always)]
    pub fn matches_causal_mask(&self, query_mask: CausalMask) -> bool {
        self.matches_causal(query_mask as u8)
    }

    /// Is the S-plane active in the current causal projection?
    #[inline(always)]
    pub fn s_active(self) -> bool {
        (self.0 >> CAUSAL_SHIFT) & 0b100 != 0
    }

    /// Is the P-plane active in the current causal projection?
    #[inline(always)]
    pub fn p_active(self) -> bool {
        (self.0 >> CAUSAL_SHIFT) & 0b010 != 0
    }

    /// Is the O-plane active in the current causal projection?
    #[inline(always)]
    pub fn o_active(self) -> bool {
        (self.0 >> CAUSAL_SHIFT) & 0b001 != 0
    }

    // ─── Orientation (bits 43..45) ──────────────────────────────────

    /// The relation's orientation (bits 43..45); see [`Orientation`].
    #[inline(always)]
    pub fn orientation(self) -> Orientation {
        Orientation::from_code(((self.0 >> ORIENT_SHIFT) & BITS3_MASK) as u8)
    }

    /// Set the orientation (bits 43..45).
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        self.0 = (self.0 & !(BITS3_MASK << ORIENT_SHIFT)) | ((o.code() as u64) << ORIENT_SHIFT);
    }

    // ─── Inference Type ─────────────────────────────────────────────

    /// Canonical, layout-agnostic NARS inference read — the **unified accessor
    /// every consumer should use** (the bit-49 unification). Under the v2 layout
    /// it decodes the 4-bit SIGNED mantissa (bits 46-49) via `from_mantissa` (so
    /// the sign at bit 49 that distinguishes e.g. Intervention `+6` from
    /// Counterfactual `−6` is honoured); under v1 it reads the 3-bit field (bits
    /// 46-48). `pack(X).inference()` round-trips to `X` for all enum variants on
    /// both layouts. This is the non-deprecated successor to `inference_type()` —
    /// call sites use this instead of `inference_type()` + `#[allow(deprecated)]`.
    #[inline(always)]
    pub fn inference(self) -> InferenceType {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            let raw = ((self.0 >> INFER_SHIFT) & 0xF) as i8;
            let m = (raw << 4) >> 4; // sign-extend 4-bit → i8
            InferenceType::from_mantissa(m)
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            InferenceType::from_bits(((self.0 >> INFER_SHIFT) & BITS3_MASK) as u8)
        }
    }

    /// NARS inference type for this edge (v1 3-bit accessor name).
    ///
    /// DEPRECATED since 0.2.0: use [`inference`](Self::inference) — the canonical
    /// layout-agnostic accessor (v2 decodes the 4-bit signed mantissa incl. the
    /// bit-49 sign; v1 reads the 3-bit field). This deprecated shim now DELEGATES
    /// to `inference()`, so it is behaviourally identical; the deprecation remains
    /// only as an API nudge to migrate call sites off the v1 name.
    #[deprecated(
        since = "0.2.0",
        note = "use inference() — the canonical layout-agnostic accessor (v2 \
                decodes the 4-bit signed mantissa incl. the bit-49 sign; v1 reads \
                the 3-bit field); see pr-ce64-mb-2-causaledge64-v2.md."
    )]
    #[inline(always)]
    pub fn inference_type(self) -> InferenceType {
        self.inference()
    }

    /// Canonical inference write — the **unified setter** (bit-49). v2 writes the
    /// 4-bit signed mantissa via `to_mantissa` (bits 46-49, sign at 49); v1 writes
    /// the 3-bit field (bits 46-48). Round-trips with [`inference`](Self::inference).
    #[inline]
    pub fn set_inference(&mut self, t: InferenceType) {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            let raw = (t.to_mantissa() as u8) as u64 & 0xF;
            self.0 = (self.0 & !(0xF << INFER_SHIFT)) | (raw << INFER_SHIFT);
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            self.0 = (self.0 & !(BITS3_MASK << INFER_SHIFT))
                | (((t as u8 as u64) & BITS3_MASK) << INFER_SHIFT);
        }
    }

    /// Set inference type (v1 name). Delegates to the canonical
    /// [`set_inference`](Self::set_inference) — behaviourally identical.
    #[inline]
    pub fn set_inference_type(&mut self, t: InferenceType) {
        self.set_inference(t);
    }

    // ─── Plasticity ─────────────────────────────────────────────────

    /// Plasticity state for all three planes.
    ///
    /// In v1 layout, plasticity occupies bits 49-51 (PLAST_SHIFT=49).
    /// In v2 layout (`causal-edge-v2-layout` feature), plasticity occupies bits 50-52
    /// (PLAST_SHIFT=50) because the inference mantissa expanded from 3b to 4b (L-4).
    #[inline(always)]
    pub fn plasticity(self) -> PlasticityState {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            PlasticityState::from_bits(((self.0 >> crate::layout::PLAST_SHIFT) & BITS3_MASK) as u8)
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            PlasticityState::from_bits(((self.0 >> PLAST_SHIFT) & BITS3_MASK) as u8)
        }
    }

    /// Set plasticity state.
    ///
    /// Uses v2 PLAST_SHIFT=50 when `causal-edge-v2-layout` feature is enabled,
    /// v1 PLAST_SHIFT=49 otherwise.
    #[inline]
    pub fn set_plasticity(&mut self, p: PlasticityState) {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            let shift = crate::layout::PLAST_SHIFT;
            self.0 =
                (self.0 & !(BITS3_MASK << shift)) | (((p.bits() as u64) & BITS3_MASK) << shift);
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            self.0 = (self.0 & !(BITS3_MASK << PLAST_SHIFT))
                | (((p.bits() as u64) & BITS3_MASK) << PLAST_SHIFT);
        }
    }

    // ─── Temporal Index ─────────────────────────────────────────────

    /// 12-bit temporal index (0..4095).
    ///
    /// DEPRECATED since 0.2.0: In v2 layout, bits 52-63 are reclaimed for
    /// W-slot (53-58), truth-band-lens (59-60), and spare (61-63). This accessor
    /// returns GARBAGE for v2-written edges. Temporal causality is structural:
    /// use chain-position in SpoWitnessChain or AriGraph Triplet.timestamp instead.
    /// See cognitive-substrate-convergence-v1.md L-2.
    #[deprecated(
        since = "0.2.0",
        note = "bits 52-63 reclaimed in v2 layout; temporal is structural \
                (SpoWitnessChain chain-position + AriGraph Triplet.timestamp); \
                see cognitive-substrate-convergence-v1.md L-2."
    )]
    #[inline(always)]
    pub fn temporal(self) -> u16 {
        ((self.0 >> TEMPORAL_SHIFT) & BITS12_MASK) as u16
    }

    /// Set temporal index.
    ///
    /// **v2 behavior:** NO-OP. Under `causal-edge-v2-layout` (default since
    /// 0.2.0), bits 52-63 are reclaimed for plasticity[2] + W-slot + lens +
    /// spare per plan §6 / L-2. Writing the v1 temporal here would corrupt
    /// the reclaim zone — same bug pattern as the v1-temporal-aliases-W3-
    /// reclaim-zone P1 codex caught in PR #381. Temporal causality is now
    /// structural (chain-position + AriGraph anchor); use those instead.
    ///
    /// Existing v1 callers (e.g. `CausalEdge64::learn`) continue to compile
    /// — the temporal arg becomes a silent drop under v2 with the rest of
    /// the reclaim-zone integrity preserved.
    #[inline]
    pub fn set_temporal(&mut self, t: u16) {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            let _ = t; // v2: bits 52-63 are W/lens/spare; do not overwrite
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            self.0 = (self.0 & !(BITS12_MASK << TEMPORAL_SHIFT))
                | (((t as u64) & BITS12_MASK) << TEMPORAL_SHIFT);
        }
    }

    // ─── Causal Distance ────────────────────────────────────────────

    /// Distance between two edges, respecting causal mask.
    /// Only palette planes where the mask bit is set contribute to distance.
    /// Uses precomputed 256×256 distance matrices per plane.
    #[inline]
    pub fn causal_distance(
        self,
        other: Self,
        s_dm: &[u16; 256 * 256],
        p_dm: &[u16; 256 * 256],
        o_dm: &[u16; 256 * 256],
    ) -> u32 {
        let mask = self.causal_mask() as u8;
        let mut d = 0u32;
        if mask & 0b100 != 0 {
            d += s_dm[self.s_idx() as usize * 256 + other.s_idx() as usize] as u32;
        }
        if mask & 0b010 != 0 {
            d += p_dm[self.p_idx() as usize * 256 + other.p_idx() as usize] as u32;
        }
        if mask & 0b001 != 0 {
            d += o_dm[self.o_idx() as usize * 256 + other.o_idx() as usize] as u32;
        }
        d
    }

    // ─── ISA-LEGACY: the opcode reading of bits 46..49 ──────────────

    /// **The declared ISA-LEGACY reader** (decision C40, 2026-10-17): bits
    /// 46..49 read as an executable instruction. The canonical meaning of the
    /// field is [`Self::activation`], a signed semantic pressure; the opcode
    /// reading survives only here and in [`Self::with_isa_legacy_opcode`], so
    /// every site that decodes the field as an instruction says so by name.
    ///
    /// Decoding is strict ([`Opcode::decode`], or [`Opcode::decode_v1`] on the
    /// v1 layout): a code with no implementation is an [`IsaFault`].
    ///
    /// # Errors
    ///
    /// [`IsaFault::Unsupported`] when the field carries no executable code.
    #[inline]
    pub fn isa_legacy_opcode(self) -> Result<Opcode, IsaFault> {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            Opcode::decode(self.inference_mantissa())
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            #[allow(deprecated)] // v1 layout: the 3-bit code is the canonical read
            Opcode::decode_v1(self.inference_type())
        }
    }

    /// The ISA-LEGACY writer of bits 46..49: the instruction's signed code
    /// ([`Opcode::encoding`]) under v2, the 3-bit inference code under v1.
    /// Nothing else moves.
    #[inline]
    #[must_use]
    pub fn with_isa_legacy_opcode(self, op: Opcode) -> Self {
        #[cfg(feature = "causal-edge-v2-layout")]
        {
            self.with_inference_mantissa(op.encoding())
        }
        #[cfg(not(feature = "causal-edge-v2-layout"))]
        {
            let mut e = self;
            e.set_inference(op.inference_type());
            e
        }
    }

    // ─── Forward Pass (BNN-style) ───────────────────────────────────

    /// The forward pass: decode `weight`'s inference code, then execute
    /// exactly that instruction (`self.deduction(weight, ..)` and so on).
    ///
    /// Decoding is strict ([`Opcode::decode`]): a code with no implementation
    /// (counterfactual, intervention, the reserved values) is an
    /// [`IsaFault`], never executed as another instruction. The field
    /// contract is [`contracts::FORWARD`](crate::isa::contracts::FORWARD).
    ///
    /// # Errors
    ///
    /// [`IsaFault::Unsupported`] when `weight` carries an unexecutable code.
    #[inline]
    pub fn forward(
        self,
        weight: Self,
        compose_s: &[u8; 256 * 256],
        compose_p: &[u8; 256 * 256],
        compose_o: &[u8; 256 * 256],
    ) -> Result<Self, IsaFault> {
        let op = weight.isa_legacy_opcode()?;
        Ok(self.execute(
            op,
            weight,
            Compose {
                s: compose_s,
                p: compose_p,
                o: compose_o,
            },
        ))
    }

    /// Deduction with `rhs` as the second premise. See [`execute`](Self::execute).
    #[inline]
    #[must_use]
    pub fn deduction(self, rhs: Self, compose: Compose<'_>) -> Self {
        self.execute(Opcode::Deduction, rhs, compose)
    }

    /// Induction with `rhs` as the second premise. See [`execute`](Self::execute).
    #[inline]
    #[must_use]
    pub fn induction(self, rhs: Self, compose: Compose<'_>) -> Self {
        self.execute(Opcode::Induction, rhs, compose)
    }

    /// Abduction with `rhs` as the second premise. See [`execute`](Self::execute).
    #[inline]
    #[must_use]
    pub fn abduction(self, rhs: Self, compose: Compose<'_>) -> Self {
        self.execute(Opcode::Abduction, rhs, compose)
    }

    /// NARS revision: pool the evidence of `self` and `rhs` for the same
    /// statement. Truth arithmetic only: writes frequency and confidence,
    /// keeps every other field of `self`, needs no payload algebra
    /// ([`contracts::REVISION`](crate::isa::contracts::REVISION)).
    ///
    /// With no evidence on either side the result is unknown, `(0.5, 0.0)`.
    ///
    /// Revision accumulates: the evidence weights of both operands add, so
    /// frequency and confidence are a power sum over what was revised in,
    /// repeats included. Independence is not judged here. It is accounted on
    /// the certification coordinate of the epistemic field (bits 61..63, see
    /// `lance_graph_contract::epistemic_state5`), which moves only on the
    /// evidence path, where `SupportLedger` counts distinct sources: a
    /// repeated source can raise confidence, it cannot raise certification.
    #[inline]
    #[must_use]
    pub fn revision(self, rhs: Self) -> Self {
        let (f, c) = Opcode::Revision.truth(
            self.frequency(),
            self.confidence(),
            rhs.frequency(),
            rhs.confidence(),
        );
        let mut out = self;
        out.set_frequency(f);
        out.set_confidence(c);
        out
    }

    /// Synthesis (component-wise mean) with `rhs`. See [`execute`](Self::execute).
    #[inline]
    #[must_use]
    pub fn synthesis(self, rhs: Self, compose: Compose<'_>) -> Self {
        self.execute(Opcode::Synthesis, rhs, compose)
    }

    /// Counterfactual. Partial; no implementation exists yet, so it always
    /// refuses. It never runs another instruction in its place.
    ///
    /// # Errors
    ///
    /// Always [`IsaFault::Unsupported`] with the counterfactual code in the
    /// active layout (`-6` in v2, `6` in v1); see [`IsaFault::unsupported`].
    #[inline]
    pub fn counterfactual(self, _rhs: Self, _compose: Compose<'_>) -> Result<Self, IsaFault> {
        Err(IsaFault::unsupported(InferenceType::Counterfactual))
    }

    /// Intervention. Partial; no implementation exists yet, so it always
    /// refuses.
    ///
    /// # Errors
    ///
    /// Always [`IsaFault::Unsupported`] with the intervention code in the
    /// active layout (`+6` in v2, `5` in v1); see [`IsaFault::unsupported`].
    #[inline]
    pub fn intervention(self, _rhs: Self, _compose: Compose<'_>) -> Result<Self, IsaFault> {
        Err(IsaFault::unsupported(InferenceType::Intervention))
    }

    /// Execute one chain step under `op` on `(self, rhs)`: what `forward`
    /// runs after decoding the weight's code.
    ///
    /// - S/P/O: composed per plane through `compose`;
    /// - truth: `op`'s truth codes ([`Opcode::truth_code`]);
    /// - Pearl mask: AND of both operands;
    /// - inference field: `op`'s own encoding;
    /// - direction and plasticity: passed through from `rhs`;
    /// - witness and epistemic state: written 0.
    ///
    /// No policy: the caller has already chosen the operands and the
    /// instruction.
    #[inline]
    #[must_use]
    pub fn execute(self, op: Opcode, rhs: Self, compose: Compose<'_>) -> Self {
        let s_out = compose.s[self.s_idx() as usize * 256 + rhs.s_idx() as usize];
        let p_out = compose.p[self.p_idx() as usize * 256 + rhs.p_idx() as usize];
        let o_out = compose.o[self.o_idx() as usize * 256 + rhs.o_idx() as usize];

        let (f_out, c_out) = op.truth_code(
            self.frequency_u8(),
            self.confidence_u8(),
            rhs.frequency_u8(),
            rhs.confidence_u8(),
        );

        let mask_out =
            CausalMask::from_bits((self.causal_mask() as u8) & (rhs.causal_mask() as u8));

        // Temporal: latest of the two (v1; `pack` ignores it under v2).
        #[allow(deprecated)]
        let t_out = self.temporal().max(rhs.temporal());

        #[allow(deprecated)] // v2 `pack` ignores temporal
        let result = Self::pack(
            s_out,
            p_out,
            o_out,
            f_out,
            c_out,
            mask_out,
            rhs.orientation(), // the conclusion is read in the second premise's orientation
            op.inference_type(),
            rhs.plasticity(),
            t_out,
        );
        // The result carries the instruction that made it (ISA-LEGACY).
        result.with_isa_legacy_opcode(op)
    }

    // ─── Learning (Evidence-Driven Plasticity) ──────────────────────

    /// Learn from an observation: NARS revision + plasticity update.
    ///
    /// This IS reinforcement learning — but the reward signal is
    /// evidence accumulation, not a scalar.
    #[inline]
    pub fn learn(&mut self, observation: Self, current_time: u16) {
        let plast = self.plasticity();

        // Only update planes that are HOT (plastic)
        if plast.s_hot() && observation.s_idx() != self.s_idx() {
            // Evidence disagrees with current archetype on S-plane
            // If confidence is high → archetype needs splitting (discovery)
            // For now: adopt observation's archetype if it has higher confidence
            if observation.confidence() > self.confidence() {
                self.set_s_idx(observation.s_idx());
            }
        }
        if plast.p_hot()
            && observation.p_idx() != self.p_idx()
            && observation.confidence() > self.confidence()
        {
            self.set_p_idx(observation.p_idx());
        }
        if plast.o_hot()
            && observation.o_idx() != self.o_idx()
            && observation.confidence() > self.confidence()
        {
            self.set_o_idx(observation.o_idx());
        }

        // NARS revision: merge evidence (the canonical truth function).
        if let Some((f_new, c_new)) = crate::isa::truth::revision(
            self.frequency(),
            self.confidence(),
            observation.frequency(),
            observation.confidence(),
        ) {
            self.set_frequency(f_new);
            self.set_confidence(c_new);

            // Plasticity transitions based on confidence
            let mut new_plast = plast;
            if c_new > 0.9 {
                // High confidence: freeze all planes
                new_plast = PlasticityState::ALL_FROZEN;
            } else if c_new > 0.7 {
                // Moderate confidence: freeze planes with low error
                if observation.s_idx() == self.s_idx() {
                    new_plast = new_plast.freeze_s();
                }
                if observation.p_idx() == self.p_idx() {
                    new_plast = new_plast.freeze_p();
                }
                if observation.o_idx() == self.o_idx() {
                    new_plast = new_plast.freeze_o();
                }
            }
            self.set_plasticity(new_plast);
        }

        // Update temporal index
        self.set_temporal(current_time);
    }

    // ─── Diagnostics ────────────────────────────────────────────────

    /// Is this edge at the interventional level (do-calculus)?
    #[inline]
    pub fn is_interventional(self) -> bool {
        self.causal_mask() == CausalMask::PO
    }

    /// Is this edge at the counterfactual level?
    #[inline]
    pub fn is_counterfactual(self) -> bool {
        self.causal_mask() == CausalMask::SPO
    }

    /// Is there sufficient evidence for counterfactual reasoning?
    /// Requires SPO mask AND confidence > threshold.
    #[inline]
    pub fn counterfactual_ready(self, confidence_threshold: f32) -> bool {
        self.causal_mask() == CausalMask::SPO && self.confidence() >= confidence_threshold
    }

    /// Is this edge fully frozen (all planes)?
    #[inline]
    pub fn is_frozen(self) -> bool {
        self.plasticity() == PlasticityState::ALL_FROZEN
    }
    // ─── V2 Pack ───────────────────────────────────────────────────────

    /// V2 pack: construct a CausalEdge64 without temporal (dropped per L-2).
    ///
    /// The 12 bits formerly used by temporal are reclaimed for W-slot (53-58),
    /// truth-band-lens (59-60), spare (61-63), and the mantissa expansion (46-49).
    /// W-slot, truth-band, spare, and inference mantissa default to zero on pack_v2.
    /// Set them after construction with `with_w_slot`, `with_truth`,
    /// `with_inference_mantissa`, `with_spare`, or `with_routing`.
    ///
    /// Note: the v1 `pack()` retains its 9-arg signature (with `temporal`) for
    /// back-compat and migration tests. Use `pack_v2()` for all new v2 code.
    #[cfg(feature = "causal-edge-v2-layout")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per v2 field; the remaining fields are set by the with_* builders"
    )]
    pub fn pack_v2(
        s_idx: u8,
        p_idx: u8,
        o_idx: u8,
        frequency: u8,
        confidence: u8,
        causal_mask: CausalMask,
        orientation: Orientation,
        plasticity: PlasticityState,
    ) -> Self {
        use crate::layout::{
            BITS3_MASK as B3, CAUSAL_SHIFT as LCA, CONF_SHIFT as LC, FREQ_SHIFT as LF,
            ORIENT_SHIFT as LD, O_SHIFT as LO, PLAST_SHIFT as LPL, P_SHIFT as LP, S_SHIFT as LS,
        };
        let mut v: u64 = 0;
        v |= (s_idx as u64) << LS;
        v |= (p_idx as u64) << LP;
        v |= (o_idx as u64) << LO;
        v |= (frequency as u64) << LF;
        v |= (confidence as u64) << LC;
        v |= ((causal_mask as u64) & B3) << LCA;
        v |= (orientation.code() as u64) << LD;
        // inference mantissa defaults to 0 (Identity/neutral)
        v |= ((plasticity.bits() as u64) & B3) << LPL;
        // W-slot, truth-band, spare default to 0
        Self(v)
    }
}

// ─── V2 Accessors and Builders ─────────────────────────────────────────────
// All gated on `#[cfg(feature = "causal-edge-v2-layout")]`.
// G-slot is NOT present in v2 (L-3: redundant via palette family-prefix).
// See pr-ce64-mb-2-causaledge64-v2.md §4 for full method semantics.

#[cfg(feature = "causal-edge-v2-layout")]
impl CausalEdge64 {
    // ── Read Accessors ──────────────────────────────────────────────────────

    /// Thought layer (6-bit, 0..=63): 0 = main (the givens), 1..=63 =
    /// hypothesis lanes. It names the lane the state belongs to and points
    /// nowhere (decided 2026-10-17, #1597).
    ///
    /// WARNING: Returns GARBAGE for non-zero v1 edges — bits 53-58 were
    /// temporal MSBs in v1. Apply a version gate before calling on edges
    /// of unknown provenance. `CausalEdge64::ZERO` returns 0 (correct default).
    #[inline(always)]
    pub fn w_slot(self) -> u8 {
        use crate::layout::{BITS6_MASK, W_SHIFT};
        ((self.0 >> W_SHIFT) & BITS6_MASK) as u8
    }

    /// Inference mantissa: 4-bit signed i4, range −8..+7.
    ///
    /// sign = chain direction (+ = forward-chain, − = backward-chain).
    /// abs = base NARS rule index (0..7). See §"Signed Mantissa Rationale".
    /// `CausalEdge64::ZERO` returns 0 (neutral/identity — no NARS rule applied).
    ///
    /// Sign-extension: bits 46-49 extracted as 4-bit unsigned, then
    /// sign-extended to i8 via arithmetic shift: if bit 3 set, OR with 0xF0.
    #[inline(always)]
    pub fn inference_mantissa(self) -> i8 {
        use crate::layout::{BITS4_MASK, INFER_SHIFT};
        let raw = ((self.0 >> INFER_SHIFT) & BITS4_MASK) as u8;
        if raw & 0x8 != 0 {
            (raw | 0xF0) as i8
        } else {
            raw as i8
        }
    }

    /// Chain direction extracted from mantissa sign: 1=forward, −1=backward, 0=neutral.
    #[inline(always)]
    pub fn inference_direction(self) -> i8 {
        let m = self.inference_mantissa();
        if m > 0 {
            1
        } else if m < 0 {
            -1
        } else {
            0
        }
    }

    /// Base NARS rule index (0..7) extracted from mantissa magnitude.
    #[inline(always)]
    pub fn inference_rule_index(self) -> u8 {
        self.inference_mantissa().unsigned_abs() & 0x7
    }

    /// Truth-band lens as `TrustTexture` (2-bit). Returns `Crystalline` for ZERO edges.
    ///
    /// WARNING: Bits 59-60 were temporal bits 7-8 in v1. v1 edges with temporal >= 128
    /// may read as Solid/Fuzzy/Murky. Apply a version gate on edges of unknown provenance.
    #[inline(always)]
    pub fn truth(self) -> crate::layout::TrustTexture {
        use crate::layout::{TrustTexture, BITS2_MASK, TRUTH_SHIFT};
        TrustTexture::from_bits_2(((self.0 >> TRUTH_SHIFT) & BITS2_MASK) as u8)
    }

    /// Raw 2-bit truth-band value (0..=3) without `TrustTexture` conversion.
    /// Useful for round-trip tests and direct comparisons.
    #[inline(always)]
    pub fn truth_raw(self) -> u8 {
        use crate::layout::{BITS2_MASK, TRUTH_SHIFT};
        ((self.0 >> TRUTH_SHIFT) & BITS2_MASK) as u8
    }

    /// Causal-topology lens: reads the identical two bits as `truth()` /
    /// `truth_raw()` (bits 59-60), projected through
    /// [`crate::layout::CausalTopology`] instead of
    /// [`crate::layout::TrustTexture`]. Purely additive — no bits move.
    ///
    /// See [`crate::layout::CausalTopology`] for the full compatibility
    /// statement: wire and ordinal compatibility with `TrustTexture` are
    /// exact, the legacy behavioural projection onto old rows is
    /// intentional, but the *historical factual provenance* of old rows is
    /// **not** guaranteed — do not treat this as ground truth for a row
    /// written before this accessor existed.
    #[inline(always)]
    pub fn topology(self) -> crate::layout::CausalTopology {
        use crate::layout::{CausalTopology, BITS2_MASK, TRUTH_SHIFT};
        CausalTopology::from_bits_2(((self.0 >> TRUTH_SHIFT) & BITS2_MASK) as u8)
    }

    /// Spare 3-bit field (bits 61-63). Reserved for sprint-12+ use.
    /// Returns 0 for ZERO edges.
    ///
    /// **CORRECTION (measured):** this line previously also claimed "and all
    /// v1-written edges (temporal MSBs were <= 0xFFF)". That is false. Bits
    /// 61-63 are v1 temporal bits **9-11**, so any v1 edge with
    /// `temporal >= 512` reads a NON-ZERO spare. Apply a version gate on
    /// edges of unknown provenance — the same rule `truth()` already states
    /// for bits 59-60 at its own threshold (`temporal >= 128`).
    #[inline(always)]
    pub fn spare(self) -> u8 {
        use crate::layout::{BITS3_MASK, SPARE_SHIFT};
        ((self.0 >> SPARE_SHIFT) & BITS3_MASK) as u8
    }

    /// Quantized reasoning-level projection: reads the identical three bits
    /// as `spare()` (bits 61-63), projected through
    /// [`crate::layout::ReasoningBand`]. Purely additive — no bits move, and
    /// nothing auto-derives this value; see the type's doc comment for the
    /// no-auto-derivation guarantee and the orthogonality notes against
    /// `CausalMask` / the inference mantissa / `direction`.
    #[inline(always)]
    pub fn reasoning_band(self) -> crate::layout::ReasoningBand {
        use crate::layout::{ReasoningBand, BITS3_MASK, SPARE_SHIFT};
        ReasoningBand::from_bits_3(((self.0 >> SPARE_SHIFT) & BITS3_MASK) as u8)
    }

    /// Bits 59..63 as ONE 5-bit `EpistemicState5` code (`0..=31`).
    ///
    /// This is the canonical physical read of the field; `truth_raw()` /
    /// `topology()` / `spare()` / `reasoning_band()` are legacy projections of
    /// its halves. The code is semantically opaque without a declared reading:
    /// project it through `lance_graph_contract::epistemic_state5`, which also
    /// enforces provenance (a v1 edge with `temporal >= 128` reads non-zero
    /// here).
    ///
    /// Equal to `(spare() << 2) | truth_raw()` by construction.
    #[inline(always)]
    pub fn epistemic_raw5(self) -> u8 {
        use crate::layout::{BITS5_MASK, EPISTEMIC_SHIFT};
        ((self.0 >> EPISTEMIC_SHIFT) & BITS5_MASK) as u8
    }

    // ── Builder-Shape Setters (functional update, returns Self) ─────────────

    /// Return new edge with W slot set to `w` (0..=63).
    #[inline]
    pub fn with_w_slot(self, w: u8) -> Self {
        use crate::layout::{BITS6_MASK, W_MASK, W_SHIFT};
        debug_assert!(w <= 63, "w_slot must fit 6 bits (0..=63), got {w}");
        Self((self.0 & !W_MASK) | (((w as u64) & BITS6_MASK) << W_SHIFT))
    }

    /// The raw three bits 50..52, with no reading applied.
    ///
    /// ⊘ This doc used to give the field an order of its own (`0` = not on
    /// the ladder, `1` = Staunen … `7` = wisdom). WIRE-50 A governs instead:
    /// the bits are a maturation stage in pyramid order (`7` Astonishment …
    /// `0` Wisdom) only under the field's presence plane, read through
    /// [`Self::maturation`]; this accessor is the raw value either reading
    /// starts from.
    ///
    /// These are the same three bits [`Self::plasticity`] reads. The CE64
    /// semantic upper-half contract (2026-10-16: 40..42 Pearl ladder, 43..45
    /// orientation/syntax, 46..49 activation i4, 50..52 entropy/novelty, 53..58
    /// belief-state update witness, 59..63 epistemic state) names this field
    /// entropy/novelty; per-plane plasticity is the older reading of it. One
    /// field, two vocabularies, no bits moved. A writer picks one vocabulary
    /// per class and says which.
    #[inline(always)]
    pub fn novelty_wisdom(self) -> u8 {
        ((self.0 >> crate::layout::PLAST_SHIFT) & crate::layout::BITS3_MASK) as u8
    }

    /// Return new edge with the novelty → wisdom rung (bits 50..52) set.
    /// Values above 7 saturate to 7 rather than wrapping to a lower rung.
    #[inline]
    pub fn with_novelty_wisdom(self, level: u8) -> Self {
        use crate::layout::{BITS3_MASK, PLAST_MASK, PLAST_SHIFT};
        let level = u64::from(level.min(7));
        Self((self.0 & !PLAST_MASK) | ((level & BITS3_MASK) << PLAST_SHIFT))
    }

    /// The maturation stage over bits 50..52 (WIRE-50 A, pyramid order
    /// `7` Astonishment … `0` Wisdom), or `None` when `present` is false.
    ///
    /// `present` is this edge's bit in the maturation field's presence plane
    /// (PRESENCE STRIDE: the plane handed beside the lane, read in the same
    /// pass). It is never inferred from the bits: without it the same three
    /// bits are per-plane plasticity ([`Self::plasticity`]), and a raw zero is
    /// not Wisdom.
    #[inline(always)]
    #[must_use]
    pub fn maturation(self, present: bool) -> Option<crate::Maturation3> {
        present.then(|| crate::Maturation3::from_code(self.novelty_wisdom()))
    }

    /// Return new edge with the maturation stage in bits 50..52; nothing else
    /// moves. The writer sets the edge's bit in the maturation presence plane
    /// in the same pass; until it does, [`Self::maturation`] reads `None`.
    #[inline]
    #[must_use]
    pub fn with_maturation(self, m: crate::Maturation3) -> Self {
        self.with_novelty_wisdom(m.code())
    }

    /// Semantic pressure over bits 46..49, a signed i4 (`+7` excitation, `0`
    /// neutral, `-8` inhibition): the net evidence pushing a statement up or
    /// down the [`Self::novelty_wisdom`] ladder.
    ///
    /// These are the same four bits [`Self::inference_mantissa`] reads. The
    /// semantic upper-half contract (2026-10-16) names the field activation;
    /// the ISA reads it as a signed NARS rule index. One field, two
    /// vocabularies: an edge written with a pressure must not be decoded as an
    /// inference rule ([`Self::inference_type`]), and the reverse.
    #[inline(always)]
    pub fn activation(self) -> i8 {
        self.inference_mantissa()
    }

    /// Return new edge with the semantic pressure (bits 46..49) set, clamped
    /// to `-8..=7` rather than wrapping to the opposite sign.
    #[inline]
    pub fn with_activation(self, pressure: i8) -> Self {
        self.with_inference_mantissa(pressure.clamp(-8, 7))
    }

    /// Return new edge with bits 59..63 set to the 5-bit `EpistemicState5`
    /// code `code` (`0..=31`). The ONE canonical writer of the field: all five
    /// bits move together, nothing else moves.
    ///
    /// Callers pass a code obtained from a declared reading
    /// (`lance_graph_contract::epistemic_state5::EpistemicState5::raw`) — this
    /// crate is zero-dep and cannot check the codebook itself.
    #[inline]
    pub fn with_epistemic_raw5(self, code: u8) -> Self {
        use crate::layout::{BITS5_MASK, EPISTEMIC_MASK, EPISTEMIC_SHIFT};
        debug_assert!(
            code <= 31,
            "EpistemicState5 code must fit 5 bits, got {code}"
        );
        Self((self.0 & !EPISTEMIC_MASK) | ((code as u64 & BITS5_MASK) << EPISTEMIC_SHIFT))
    }

    /// Return new edge with truth-band lens set.
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_truth(self, t: crate::layout::TrustTexture) -> Self {
        use crate::layout::{BITS2_MASK, TRUTH_MASK, TRUTH_SHIFT};
        Self((self.0 & !TRUTH_MASK) | ((t.to_bits_2() as u64 & BITS2_MASK) << TRUTH_SHIFT))
    }

    /// Return new edge with the causal-topology lens set (bits 59-60).
    ///
    /// D-EPI-CANON-0: this is the canonical TOPOLOGY-FACTOR writer of
    /// `EpistemicState5` (`raw5 = topology | certification << 2`); it moves
    /// only bits 59..60 and holds the certification, a legal product-space
    /// transition. Not deprecated, unlike `with_truth` (the `TrustTexture`
    /// reading of the same bits).
    ///
    /// Consuming builder, register-style (`edge.with_topology(t)`), matching
    /// `with_truth`/`with_spare`. Shares storage with `truth`/`with_truth`
    /// — the last writer of either view wins, by construction, since it is
    /// one 2-bit register read through two lenses. See
    /// [`crate::layout::CausalTopology`] for the compatibility statement.
    #[inline]
    pub fn with_topology(self, topo: crate::layout::CausalTopology) -> Self {
        use crate::layout::{BITS2_MASK, TRUTH_MASK, TRUTH_SHIFT};
        Self((self.0 & !TRUTH_MASK) | ((topo.to_bits_2() as u64 & BITS2_MASK) << TRUTH_SHIFT))
    }

    /// Return new edge with signed inference mantissa set (range −8..+7).
    ///
    /// Stored as 4-bit two's-complement in bits 46-49. Values outside −8..+7
    /// are naturally wrapped by the 4-bit mask (low nibble of `m as u8`).
    #[inline]
    pub fn with_inference_mantissa(self, m: i8) -> Self {
        use crate::layout::{BITS4_MASK, INFER_MASK, INFER_SHIFT};
        debug_assert!((-8..=7).contains(&m), "mantissa must be −8..+7, got {m}");
        let raw = (m as u8) & 0xF;
        Self((self.0 & !INFER_MASK) | ((raw as u64 & BITS4_MASK) << INFER_SHIFT))
    }

    /// Return new edge with spare bits set (0..=7, 3-bit field).
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_spare(self, s: u8) -> Self {
        use crate::layout::{BITS3_MASK, SPARE_MASK, SPARE_SHIFT};
        debug_assert!(s <= 7, "spare must fit 3 bits (0..=7), got {s}");
        Self((self.0 & !SPARE_MASK) | ((s as u64 & BITS3_MASK) << SPARE_SHIFT))
    }

    /// Return new edge with the texture-band projection set (bits 61-63).
    ///
    /// Consuming builder, register-style (`edge.with_reasoning_band(b)`),
    /// matching `with_spare`/`with_topology`. Shares storage with
    /// `spare`/`with_spare` — the last writer of either view wins, by
    /// construction, since it is one 3-bit register read through two
    /// lenses. See [`crate::layout::ReasoningBand`] for the full semantics,
    /// # ⚠ Writing a non-zero band perturbs the deprecated `temporal()`
    ///
    /// `temporal()` reads bits **52..63**, a window that CONTAINS these three
    /// bits (and the truth bits below them). Decomposed under v2 it is
    /// `plast_bit2 | (w_slot << 1) | (truth << 7) | (band << 9)`. So a
    /// non-zero band becomes the DOMINANT term of that composite.
    ///
    /// `Network::evidence_trail` sorts by `temporal()` and its comment claims
    /// the sort "degrades to a stable no-op" under v2. That holds only while
    /// bits 52..63 are all zero — it is already false for any edge carrying a
    /// `w_slot` or a `truth`, and writing a band makes the ordering
    /// band-dominated. That ordering is NOT meaningful. Nothing in-tree
    /// writes a band today, so this is a trap for the first producer, not a
    /// live defect.
    /// the orthogonality notes, and the no-auto-derivation guarantee.
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_reasoning_band(self, band: crate::layout::ReasoningBand) -> Self {
        use crate::layout::{BITS3_MASK, SPARE_MASK, SPARE_SHIFT};
        Self((self.0 & !SPARE_MASK) | ((band.to_bits_3() as u64 & BITS3_MASK) << SPARE_SHIFT))
    }

    /// Set W-slot and truth-band in one mask-and-or operation (hot-path emit).
    ///
    /// This note used to name `MailboxSoA::dispatch_cycle()` as its caller; no
    /// such function exists in-tree, and nothing outside this crate's tests
    /// calls `with_routing`.
    /// NOTE: No `g` parameter — G-slot is absent in v2 layout (L-3: redundant via
    /// palette family-prefix + SoA partition + witness corpus root).
    /// Composable: `edge.with_routing(12, TrustTexture::Solid).with_inference_mantissa(-1)`.
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_routing(self, w: u8, t: crate::layout::TrustTexture) -> Self {
        use crate::layout::{BITS2_MASK, BITS6_MASK, TRUTH_MASK, TRUTH_SHIFT, W_MASK, W_SHIFT};
        debug_assert!(w <= 63, "w_slot ({w}) out of 6-bit range");
        let routing = ((w as u64 & BITS6_MASK) << W_SHIFT)
            | ((t.to_bits_2() as u64 & BITS2_MASK) << TRUTH_SHIFT);
        Self((self.0 & !(W_MASK | TRUTH_MASK)) | routing)
    }

    // ── Mutating Setters (&mut self, hot-path callers) ─────────────────────

    /// Set W slot in-place.
    #[inline]
    pub fn set_w_slot(&mut self, w: u8) {
        use crate::layout::{BITS6_MASK, W_MASK, W_SHIFT};
        debug_assert!(w <= 63);
        self.0 = (self.0 & !W_MASK) | (((w as u64) & BITS6_MASK) << W_SHIFT);
    }

    /// Set truth-band lens in-place.
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn set_truth(&mut self, t: crate::layout::TrustTexture) {
        use crate::layout::{BITS2_MASK, TRUTH_MASK, TRUTH_SHIFT};
        self.0 = (self.0 & !TRUTH_MASK) | ((t.to_bits_2() as u64 & BITS2_MASK) << TRUTH_SHIFT);
    }

    /// Set signed inference mantissa in-place (range −8..+7).
    #[inline]
    pub fn set_inference_mantissa(&mut self, m: i8) {
        use crate::layout::{BITS4_MASK, INFER_MASK, INFER_SHIFT};
        debug_assert!((-8..=7).contains(&m));
        let raw = (m as u8) & 0xF;
        self.0 = (self.0 & !INFER_MASK) | ((raw as u64 & BITS4_MASK) << INFER_SHIFT);
    }

    /// Set spare bits in-place (0..=7, 3-bit field).
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn set_spare(&mut self, s: u8) {
        use crate::layout::{BITS3_MASK, SPARE_MASK, SPARE_SHIFT};
        debug_assert!(s <= 7);
        self.0 = (self.0 & !SPARE_MASK) | ((s as u64 & BITS3_MASK) << SPARE_SHIFT);
    }
}

// ─── V1 Stub Accessors (feature off) ────────────────────────────────────────
// When the v2-layout feature is disabled, v2 accessors return safe defaults
// so callers compile without feature-gating at every call site.

#[cfg(not(feature = "causal-edge-v2-layout"))]
impl CausalEdge64 {
    #[inline(always)]
    pub fn w_slot(self) -> u8 {
        0
    }
    #[inline(always)]
    pub fn inference_mantissa(self) -> i8 {
        0
    }
    #[inline(always)]
    pub fn inference_direction(self) -> i8 {
        0
    }
    #[inline(always)]
    pub fn inference_rule_index(self) -> u8 {
        0
    }
    #[inline(always)]
    pub fn truth(self) -> crate::layout::TrustTexture {
        crate::layout::TrustTexture::Crystalline
    }
    #[inline(always)]
    pub fn truth_raw(self) -> u8 {
        0
    }
    /// V1 stub: additive `CausalTopology` lens is a no-op under v1 (matches
    /// the `truth()` stub above — same bits, same "feature off" behaviour).
    #[inline(always)]
    pub fn topology(self) -> crate::layout::CausalTopology {
        crate::layout::CausalTopology::Direct
    }
    #[inline(always)]
    pub fn spare(self) -> u8 {
        0
    }
    /// V1 stub: additive `ReasoningBand` lens is a no-op under v1 (matches
    /// the `spare()` stub above — same bits, same "feature off" behaviour).
    #[inline(always)]
    pub fn reasoning_band(self) -> crate::layout::ReasoningBand {
        crate::layout::ReasoningBand::Surface
    }
    /// V1 stub: bits 59..63 are temporal under v1; the joint field is a
    /// documented zero (matches `truth_raw()` / `spare()`).
    #[inline(always)]
    pub fn epistemic_raw5(self) -> u8 {
        0
    }
    /// V1 stub: no-op (same rule as every v2 writer under v1).
    #[inline]
    pub fn with_epistemic_raw5(self, _code: u8) -> Self {
        self
    }
    #[inline]
    pub fn with_w_slot(self, _w: u8) -> Self {
        self
    }
    #[inline(always)]
    pub fn novelty_wisdom(self) -> u8 {
        0
    }
    #[inline]
    pub fn with_novelty_wisdom(self, _level: u8) -> Self {
        self
    }
    /// v1 layout: bits 50..52 hold no maturation field.
    #[inline(always)]
    pub fn maturation(self, _present: bool) -> Option<crate::Maturation3> {
        None
    }
    #[inline]
    pub fn with_maturation(self, _m: crate::Maturation3) -> Self {
        self
    }
    #[inline(always)]
    pub fn activation(self) -> i8 {
        0
    }
    #[inline]
    pub fn with_activation(self, _pressure: i8) -> Self {
        self
    }
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_truth(self, _t: crate::layout::TrustTexture) -> Self {
        self
    }
    #[inline]
    pub fn with_topology(self, _topo: crate::layout::CausalTopology) -> Self {
        self
    }
    #[inline]
    pub fn with_inference_mantissa(self, _m: i8) -> Self {
        self
    }
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_spare(self, _s: u8) -> Self {
        self
    }
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_reasoning_band(self, _band: crate::layout::ReasoningBand) -> Self {
        self
    }
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn with_routing(self, _w: u8, _t: crate::layout::TrustTexture) -> Self {
        self
    }
    #[inline]
    pub fn set_w_slot(&mut self, _w: u8) {}
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn set_truth(&mut self, _t: crate::layout::TrustTexture) {}
    #[inline]
    pub fn set_inference_mantissa(&mut self, _m: i8) {}
    #[deprecated(
        since = "0.2.0",
        note = "writes bits 59..63 under a reading that is not the declared EpistemicState5 one (TrustTexture, historical ReasoningBand, or untyped spare); its bits would then be consumed as canonical without a declaration. Write a state from `lance_graph_contract::epistemic_state5` with `with_epistemic_raw5`, or the topology factor with `with_topology`"
    )]
    #[inline]
    pub fn set_spare(&mut self, _s: u8) {}
}

impl std::fmt::Debug for CausalEdge64 {
    // Debug prints the v1 views (`inference_type`/`temporal`) for readability; under
    // v2 these are deprecated accessors but harmless for a diagnostic dump.
    #[allow(deprecated)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalEdge64")
            .field("spo", &(self.s_idx(), self.p_idx(), self.o_idx()))
            .field("f", &format!("{:.3}", self.frequency()))
            .field("c", &format!("{:.3}", self.confidence()))
            .field("pearl", &self.causal_mask())
            .field("orient", &self.orientation())
            .field("infer", &self.inference_type())
            .field("plast", &self.plasticity())
            .field("t", &self.temporal())
            .finish()
    }
}

#[cfg(test)]
// The half-field writers are deprecated (D-EPI-CANON-0); these tests
// pin their physical layout, so they keep calling them.
#[allow(deprecated)]
mod tests {
    use super::*;

    /// Novelty reads and writes bits 50..52 only, saturates at 7, and is the
    /// same register plasticity reads (one field, two vocabularies).
    #[cfg(feature = "causal-edge-v2-layout")]
    #[test]
    fn novelty_wisdom_owns_bits_50_to_52_only() {
        let base = CausalEdge64(0xFFFF_FFFF_FFFF_FFFF ^ (0b111 << 50));
        for level in 0..=7u8 {
            let e = base.with_novelty_wisdom(level);
            assert_eq!(e.novelty_wisdom(), level);
            assert_eq!(e.0 & !(0b111 << 50), base.0, "no other bit moved");
            assert_eq!(e.plasticity().bits(), level, "same three bits");
        }
        assert_eq!(
            CausalEdge64::ZERO.with_novelty_wisdom(200).novelty_wisdom(),
            7
        );
    }

    /// WIRE-50 A: maturation moves bits 50..52 only, reads back exactly under
    /// presence, and reads `None` without it, a raw zero included.
    #[cfg(feature = "causal-edge-v2-layout")]
    #[test]
    fn maturation_owns_bits_50_to_52_and_needs_presence() {
        use crate::Maturation3;
        let base = CausalEdge64(0xFFFF_FFFF_FFFF_FFFF ^ (0b111 << 50));
        for m in Maturation3::ALL {
            let e = base.with_maturation(m);
            assert_eq!(e.maturation(true), Some(m));
            assert_eq!(e.maturation(false), None, "no presence, no stage");
            assert_eq!(e.0 & !(0b111 << 50), base.0, "no other bit moved");
        }
        // Pyramid order: 7 is Astonishment, 0 is Wisdom.
        assert_eq!(Maturation3::from_code(7), Maturation3::Astonishment);
        assert_eq!(Maturation3::from_code(0), Maturation3::Wisdom);
        // A raw zero is not Wisdom without presence.
        assert_eq!(CausalEdge64::ZERO.maturation(false), None);
        assert_eq!(
            CausalEdge64::ZERO.maturation(true),
            Some(Maturation3::Wisdom)
        );
        // Without presence the bits keep their plasticity reading.
        let hot = CausalEdge64::ZERO.with_maturation(Maturation3::Astonishment);
        assert_eq!(hot.plasticity().bits(), 0b111);
    }

    /// ISA-LEGACY: the named reader and writer are the only opcode reading of
    /// bits 46..49 and round-trip every executable opcode; nothing else moves.
    #[cfg(feature = "causal-edge-v2-layout")]
    #[test]
    fn isa_legacy_opcode_round_trips_on_bits_46_to_49_only() {
        let base = CausalEdge64(0xFFFF_FFFF_FFFF_FFFF ^ (0b1111 << 46));
        for op in [
            Opcode::Deduction,
            Opcode::Induction,
            Opcode::Abduction,
            Opcode::Revision,
        ] {
            let e = base.with_isa_legacy_opcode(op);
            assert_eq!(e.isa_legacy_opcode(), Ok(op));
            assert_eq!(e.activation(), op.encoding(), "same four bits");
            assert_eq!(e.0 & !(0b1111 << 46), base.0, "no other bit moved");
        }
        // A pressure with no instruction behind it is a fault, not an opcode.
        assert!(CausalEdge64::ZERO
            .with_activation(0)
            .isa_legacy_opcode()
            .is_err());
    }

    /// Activation reads and writes bits 46..49 only, as a signed i4, clamps
    /// instead of wrapping, and is the register the inference mantissa reads.
    #[cfg(feature = "causal-edge-v2-layout")]
    #[test]
    fn activation_owns_bits_46_to_49_only() {
        let base = CausalEdge64(0xFFFF_FFFF_FFFF_FFFF ^ (0b1111 << 46));
        for p in -8..=7i8 {
            let e = base.with_activation(p);
            assert_eq!(e.activation(), p);
            assert_eq!(e.0 & !(0b1111 << 46), base.0, "no other bit moved");
            assert_eq!(e.inference_mantissa(), p, "same four bits");
        }
        assert_eq!(CausalEdge64::ZERO.with_activation(100).activation(), 7);
        assert_eq!(CausalEdge64::ZERO.with_activation(-100).activation(), -8);
    }

    /// The canonical byte form is little-endian and round-trips every bit,
    /// including bits 59..63 (byte 7, bits 3..7).
    #[test]
    fn le_bytes_round_trip_and_byte_order() {
        for w in [
            0x0123_4567_89AB_CDEF_u64,
            0xF800_0000_0000_0001,
            0x0800_0000_0000_0000,
            u64::MAX ^ 1,
        ] {
            let b = CausalEdge64(w).to_le_bytes();
            assert_eq!(CausalEdge64::from_le_bytes(b).0, w);
            assert_eq!(b[0], (w & 0xFF) as u8, "byte 0 holds bits 0..7");
            assert_eq!(
                b[7] >> 3,
                (w >> 59) as u8,
                "byte 7 bits 3..7 hold bits 59..63"
            );
        }
    }

    #[test]
    #[cfg(not(feature = "causal-edge-v2-layout"))]
    fn test_roundtrip() {
        // v1-only: pack() carries temporal in bits 52-63. Under v2 (default),
        // those bits are reclaimed; pack() drops temporal and pack_v2() is
        // the canonical constructor.
        let edge = CausalEdge64::pack(
            143,
            7,
            201, // SPO palette indices
            209,
            181,            // f=0.82, c=0.71
            CausalMask::PO, // interventional level
            Orientation::Recipient,
            InferenceType::Deduction,
            PlasticityState::S_HOT,
            42, // temporal index
        );

        assert_eq!(edge.s_idx(), 143);
        assert_eq!(edge.p_idx(), 7);
        assert_eq!(edge.o_idx(), 201);
        assert_eq!(edge.frequency_u8(), 209);
        assert_eq!(edge.confidence_u8(), 181);
        assert_eq!(edge.causal_mask(), CausalMask::PO);
        assert_eq!(edge.orientation(), Orientation::Recipient);
        assert_eq!(edge.inference_type(), InferenceType::Deduction);
        assert_eq!(edge.plasticity(), PlasticityState::S_HOT);
        assert_eq!(edge.temporal(), 42);
    }

    #[test]
    fn test_forward_deduction_attenuates() {
        let input = CausalEdge64::pack(
            10,
            20,
            30,
            204,
            178, // f=0.80, c=0.70
            CausalMask::SPO,
            crate::orientation::Orientation::Core,
            InferenceType::Deduction,
            PlasticityState::ALL_HOT,
            1,
        );
        let weight = CausalEdge64::pack(
            40,
            50,
            60,
            229,
            204, // f=0.90, c=0.80
            CausalMask::SPO,
            crate::orientation::Orientation::Core,
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            2,
        );

        // Dummy compose tables (identity for test)
        let compose = [0u8; 256 * 256];
        let result = input
            .forward(weight, &compose, &compose, &compose)
            .expect("deduction weight");

        // Deduction: f_out = f_in * f_w ≈ 0.80 * 0.90 = 0.72
        assert!(
            result.frequency() < input.frequency(),
            "Deduction should attenuate frequency: got {}",
            result.frequency()
        );
        // Confidence should also attenuate
        assert!(
            result.confidence() < input.confidence(),
            "Deduction should attenuate confidence: got {}",
            result.confidence()
        );
    }

    #[test]
    fn test_learn_increases_confidence() {
        let mut edge = CausalEdge64::pack(
            10,
            20,
            30,
            204,
            127, // f=0.80, c=0.50
            CausalMask::SPO,
            crate::orientation::Orientation::Core,
            InferenceType::Revision,
            PlasticityState::ALL_HOT,
            1,
        );
        let observation = CausalEdge64::pack(
            10,
            20,
            30,
            204,
            127, // same frequency, same confidence
            CausalMask::SPO,
            crate::orientation::Orientation::Core,
            InferenceType::Revision,
            PlasticityState::ALL_HOT,
            2,
        );

        let c_before = edge.confidence();
        edge.learn(observation, 3);
        assert!(
            edge.confidence() > c_before,
            "Learning from agreeing evidence should increase confidence"
        );
    }

    #[test]
    fn test_causal_mask_projection() {
        let edge = CausalEdge64::pack(
            10,
            20,
            30,
            200,
            200,
            CausalMask::PO,
            crate::orientation::Orientation::Core,
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        );

        // Interventional: P and O active, S inactive
        assert!(!edge.s_active());
        assert!(edge.p_active());
        assert!(edge.o_active());
        assert!(edge.is_interventional());
    }

    #[test]
    #[cfg(not(feature = "causal-edge-v2-layout"))]
    fn test_temporal_in_msb_gives_sort_order() {
        // v1-only: temporal bits 52-63 sort u64-naturally for the v1 layout.
        // Under v2 these bits are W/lens/spare per L-2; sort semantics are
        // intentionally different (chain-position carries time, not the edge).
        let early = CausalEdge64::pack(
            10,
            20,
            30,
            200,
            200,
            CausalMask::SPO,
            Orientation::Core,
            InferenceType::Revision,
            PlasticityState::ALL_HOT,
            100,
        );
        let late = CausalEdge64::pack(
            10,
            20,
            30,
            200,
            200,
            CausalMask::SPO,
            Orientation::Core,
            InferenceType::Revision,
            PlasticityState::ALL_HOT,
            200,
        );

        // Temporal is in MSBs → native u64 sort gives temporal ordering
        assert!(
            late.0 > early.0,
            "Later temporal index should produce larger u64"
        );
    }

    #[test]
    fn test_size() {
        assert_eq!(
            std::mem::size_of::<CausalEdge64>(),
            8,
            "CausalEdge64 must be exactly 8 bytes"
        );
    }

    // ─── matches_causal: query-side Pearl 2³ predicate (TD-INT-7) ────

    fn make_edge(mask: CausalMask) -> CausalEdge64 {
        CausalEdge64::pack(
            10,
            20,
            30,
            200,
            200,
            mask,
            crate::orientation::Orientation::Core,
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        )
    }

    #[test]
    fn test_matches_causal_full_match() {
        // query_mask == edge_mask: must match.
        let edge = make_edge(CausalMask::PO);
        assert!(edge.matches_causal(CausalMask::PO as u8));
        assert!(edge.matches_causal_mask(CausalMask::PO));

        let edge_spo = make_edge(CausalMask::SPO);
        assert!(edge_spo.matches_causal(CausalMask::SPO as u8));
    }

    #[test]
    fn test_matches_causal_subset_match() {
        // query_mask is a strict subset of edge_mask: must match.
        // SPO (0b111) contains PO (0b011), SO (0b101), SP (0b110), S, P, O.
        let edge = make_edge(CausalMask::SPO);
        assert!(
            edge.matches_causal(CausalMask::PO as u8),
            "SPO edge should match PO query (PO bits are subset of SPO)"
        );
        assert!(
            edge.matches_causal(CausalMask::SO as u8),
            "SPO edge should match SO query"
        );
        assert!(
            edge.matches_causal(CausalMask::P as u8),
            "SPO edge should match single-plane P query"
        );
        assert!(edge.matches_causal_mask(CausalMask::S));

        // PO (0b011) contains O (0b001) and P (0b010), but NOT S (0b100).
        let edge_po = make_edge(CausalMask::PO);
        assert!(edge_po.matches_causal(CausalMask::O as u8));
        assert!(edge_po.matches_causal(CausalMask::P as u8));
    }

    #[test]
    fn test_matches_causal_non_match() {
        // query_mask requires bits the edge does not have: must NOT match.
        // SO edge (0b101) does NOT have the P plane (0b010).
        let edge_so = make_edge(CausalMask::SO);
        assert!(!edge_so.matches_causal(CausalMask::P as u8));
        assert!(
            !edge_so.matches_causal(CausalMask::PO as u8),
            "SO edge must not match PO query — P bit is missing"
        );
        assert!(
            !edge_so.matches_causal_mask(CausalMask::SPO),
            "SO edge must not match SPO query — P bit is missing"
        );

        // P-only edge (0b010) does NOT match SO query (0b101).
        let edge_p = make_edge(CausalMask::P);
        assert!(!edge_p.matches_causal(CausalMask::SO as u8));
        assert!(!edge_p.matches_causal(CausalMask::S as u8));
        assert!(!edge_p.matches_causal(CausalMask::O as u8));
    }

    #[test]
    fn test_matches_causal_zero_mask_matches_anything() {
        // query_mask == 0 has no required bits → vacuously matches every edge.
        // This is the documented semantics: zero is the predicate-true element
        // of the bit lattice (no requirements means nothing to fail).
        for variant in [
            CausalMask::None,
            CausalMask::O,
            CausalMask::P,
            CausalMask::PO,
            CausalMask::S,
            CausalMask::SO,
            CausalMask::SP,
            CausalMask::SPO,
        ] {
            let edge = make_edge(variant);
            assert!(
                edge.matches_causal(0),
                "zero query_mask must match edge with mask {variant:?}"
            );
            assert!(
                edge.matches_causal_mask(CausalMask::None),
                "CausalMask::None query must match edge with mask {variant:?}"
            );
        }
    }

    #[test]
    fn test_matches_causal_high_bits_ignored() {
        // matches_causal must mask query down to the low 3 bits, so callers
        // passing a u8 with stray high bits get the same result as passing
        // the cleaned value.
        let edge = make_edge(CausalMask::PO);
        // 0b1111_0011 → low 3 bits = 0b011 = PO.
        assert!(edge.matches_causal(0b1111_0011));
        // 0b1111_0100 → low 3 bits = 0b100 = S — not present in PO edge.
        assert!(!edge.matches_causal(0b1111_0100));
    }
}
