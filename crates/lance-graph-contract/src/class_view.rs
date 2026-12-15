//! # `class_view` — the class as a META lookup that flies ABOVE the SoA.
//!
//! ## The XML-parse framing
//!
//! Today OGIT (`lance-graph-ontology::OntologyRegistry`) is a **hashtable doing
//! single lookups**: `uri → row`, `entity_type_id → row` — one key, one value,
//! O(1), leaf. That is the *single* lookup. What a class needs is a **meta
//! lookup**: `class_id → the whole shape` — the ordered field set, labels,
//! template, and the presence-bit basis. The class composes many leaf lookups
//! into one shape — the way an XSD schema composes element declarations.
//!
//! ```text
//!   SoA row          =  the XML document   (agnostic bytes, no meaning)
//!   class / ObjectView =  the XSD schema     (the shape: which fields, in order)
//!   ClassView (this) =  the parser+schema  (projects row → typed view, late-bound)
//!   FieldMask        =  which optional elements are present  (structural)
//!   askama template  =  the XSLT            (renders the projected view)
//! ```
//!
//! ## Classes fly as a meta-DTO ABOVE the SoA — the SoA stays agnostic
//!
//! The load-bearing rule (`cognitive-risc-classes.md`:39 "the meta-DTO resolves;
//! it does not store"; `cognitive-risc-core.md` invariant #1 "nothing semantic in
//! the register file"): the SoA row carries **only** `class_id` + a presence
//! [`FieldMask`] + agnostic columns. **Zero labels in the bytes.** The
//! labels / template / DOLCE-category are resolved *at projection time* by the
//! flying meta-DTO from the OGIT cache — never hand-rolled onto the row.
//!
//! That makes the presence/semantics split (C2) fall out for free:
//! - **bit = presence** — structural, lives on the SoA ("field N is populated").
//! - **bit → field → label → template** — semantic resolution, lives in the
//!   meta-DTO *above* the SoA. A bit NEVER means "field N behaves differently."
//!
//! ## Layering (dependency inversion, same shape as `MailboxSoaView`)
//!
//! - **contract (here, zero-dep):** the agnostic surface — [`FieldMask`] presence
//!   bits + the [`ClassView`] resolver *trait*. Extends the existing
//!   [`crate::ontology::ObjectView`] (the per-class ordered field set = the bit
//!   basis), does not duplicate it.
//! - **ontology (one layer up):** *implements* [`ClassView`] — the "parser" that
//!   walks the class shape and resolves labels late from the OGIT hashmap.
//! - **render (a consumer):** reads the projected view + mask, picks the askama
//!   template, skips off-bits.

use crate::ontology::{DisplayTemplate, FieldRef};
use std::hash::{Hash, Hasher};

/// Per-row class discriminator — the Cognitive-RISC `class_id` / `shape_id`.
///
/// A `u16` (≤ 65,535 shape-families; OD-CLASSID-WIDTH ratified). It is a
/// *discriminator*, never a content hash — it stays OUTSIDE the CAM identity
/// layer (`I-VSA-IDENTITIES`: never hashed-as-content, never superposed). Reuses
/// the width of the existing [`crate::soa_view::MailboxSoaView::class_id`] accessor.
pub type ClassId = u16;

/// A class's **presence bitmask** — one bit per field of its class
/// [`ObjectView`](crate::ontology::ObjectView), set iff that field is populated
/// on a given instance.
///
/// The instance's *delta from its class* (`cognitive-risc-classes.md`:48), as
/// **pure presence bits**. Bit position `N` = the `N`-th field in the class's
/// ordered field list — stable + append-only (N3): once instances persist, a
/// field's bit position never moves and retired bits are never reused. Zero-dep
/// (`u64`, no `bitflags`); mask width is bounded by the *class's* field count
/// (dozens), never the entity union.
///
/// **Presence, NEVER semantics (C2).** `has(n)` answers "is field n populated
/// here"; it must never gate "field n means something different here."
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct FieldMask(pub u64);

impl FieldMask {
    /// The empty mask (no fields populated).
    pub const EMPTY: Self = Self(0);

    /// Maximum addressable field positions in one `u64` mask.
    pub const MAX_FIELDS: u32 = 64;

    /// Build a mask from the populated field positions. Positions `>= MAX_FIELDS`
    /// (64) are **ignored** — NOT folded onto a valid bit. Folding (`& 63`) would
    /// alias position 64 onto bit 0 and silently corrupt the presence contract for
    /// an oversized class shape (Codex P2 on #441); ignoring keeps the no-panic
    /// property without misrepresenting which fields are present.
    pub const fn from_positions(positions: &[u8]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < positions.len() {
            if (positions[i] as u32) < Self::MAX_FIELDS {
                bits |= 1u64 << positions[i];
            }
            i += 1;
        }
        Self(bits)
    }

    /// Set field position `n` as populated. `n >= MAX_FIELDS` (64) is a no-op
    /// (NOT folded — see [`from_positions`](FieldMask::from_positions)).
    #[inline]
    pub const fn with(self, n: u8) -> Self {
        if (n as u32) < Self::MAX_FIELDS {
            Self(self.0 | (1u64 << n))
        } else {
            self
        }
    }

    /// Is field position `n` populated? (presence — C2). `n >= MAX_FIELDS` (64) is
    /// always `false` — an out-of-range field is never "present" (NOT folded onto
    /// a valid bit).
    #[inline]
    pub const fn has(self, n: u8) -> bool {
        (n as u32) < Self::MAX_FIELDS && self.0 & (1u64 << n) != 0
    }

    /// Number of populated fields.
    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Is nothing populated?
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The full mask — every addressable field position present. The
    /// "no projection constraint" default for an RBAC role that has not
    /// narrowed its view (lance-graph-rbac `PermissionSpec::projection`).
    pub const FULL: Self = Self(u64::MAX);

    /// Bitwise intersection — the field positions present in BOTH masks.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise union — the field positions present in EITHER mask. The fold an
    /// RBAC kernel uses to combine the projections a user's several granting
    /// roles each permit (a user sees the union of the columns any of their
    /// roles may see).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Do the two masks share NO field position? RBAC uses this to assert
    /// two roles project **distinct** views of the same class — e.g. a
    /// research projection must be disjoint from the identifier fields
    /// (`classid :: role :: membership`, where the role is the projection).
    #[inline]
    pub const fn is_disjoint(self, other: Self) -> bool {
        self.0 & other.0 == 0
    }

    /// Set difference — the field positions present in `self` but NOT in
    /// `other`. The missing half of the widen/narrow pair (`standing_mask`'s
    /// `widen` is a union with no narrowing sibling) and the primitive a
    /// provenance surface is built from (D-MAR-1,
    /// `mask-algebra-revision-read-v1` §2.1 — the substrate-first STOP rule:
    /// the rejected external draft hand-rolled a whole `EvidenceMask` trait
    /// because this method was absent).
    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Is every field position of `self` also present in `other`? The
    /// containment assertion an RBAC kernel needs to check that a projection
    /// stays inside the permitted surface (`authorize.rs` folds role masks
    /// with `union`; this is the read on the folded result). Equivalent to
    /// `self.difference(other).is_empty()` (D-MAR-1).
    #[inline]
    pub const fn is_subset_of(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Inherit a parent class's presence into this mask — the **mask-inherits-as-
    /// delta** of the HHTL `subClassOf` walk (`wikidata-hhtl-load.md`). A child
    /// IS-A its parent, so its mask carries every field the parent declares
    /// present PLUS its own `delta`: a bitwise union. N3 stable positions mean the
    /// parent's bits never move — the child only adds (multi-parent
    /// "flying-family" facets are orthogonal bits in this same mask, never a
    /// second path). Read `parent.inherit(own_delta)` → the child's full mask;
    /// the union is commutative, so the direction is documentation, not a
    /// constraint. See [`crate::hhtl`].
    #[inline]
    pub const fn inherit(self, delta: FieldMask) -> FieldMask {
        FieldMask(self.0 | delta.0)
    }
}

impl From<u64> for FieldMask {
    /// Additive convenience alongside the untouched tuple constructor
    /// `FieldMask(bits)` — `FieldMask::from(bits)` is equivalent, never a
    /// replacement (Ruling c: nothing about `FieldMask` changes).
    #[inline]
    fn from(bits: u64) -> Self {
        Self(bits)
    }
}

/// Backward-compatible widening companion to [`FieldMask`] for classes with
/// MORE than [`FieldMask::MAX_FIELDS`] (64) fields (Ruling c,
/// `D-FIELDMASK-WIDENING`; account.move/Odoo — 109 fields — is the motivating
/// case).
///
/// **Non-footgun by construction: `FieldMask` above is completely untouched.**
/// An earlier design considered swapping `FieldMask`'s internals for an
/// enum (`Repr::Small(u64) | Repr::Wide(Box<[u64]>)`) so ONE type covered both
/// tiers. That was rejected: `FieldMask::with`/`has`/`count`/`is_empty`/
/// `intersect`/`union`/`inherit` all take `self` **by value** and rely on
/// `FieldMask: Copy` so the same variable can be reused after a method call
/// (e.g. [`ClassProjection::next`] reads `self.mask.has(..)` out of a
/// `&mut self` field every iteration; [`FieldMask::from_positions`] folds
/// `with` over a slice). A `Box`-bearing repr cannot be `Copy`, so that design
/// would have broken every such call site — the exact footgun Ruling (c)
/// forbids. Keeping `FieldMask` byte-for-byte identical and adding this
/// sibling type instead means the acceptance criterion ("every existing
/// u64 constructor/call site compiles and behaves identically") holds
/// trivially: nothing about `FieldMask` changed.
///
/// **N3 stability across the pair:** bit position `n` denotes the same
/// logical field in both types — `WideFieldMask`'s positions 0..63 read
/// bit-for-bit identically to a `FieldMask` over the same class, the widening
/// only adds positions >= 64, never moves 0..63.
///
/// **Allocates only on demand:** internally `Small(u64)` (bit-identical to
/// `FieldMask`, zero heap) until a position >= 64 is set, at which point it
/// promotes once to `Wide(Box<[u64]>)` (chunk `k` = bits `64k..64k+63`). A
/// mask that never crosses the 64 boundary never allocates.
///
/// **When to use which:** reach for [`FieldMask`] for classes with <= 64
/// fields; reach for `WideFieldMask` only when a class's field count may
/// exceed 64.
///
/// `PartialEq`/`Eq`/`Hash` are hand-written (see the impls below), NOT
/// derived: equality must be representation-independent (a `Wide` value
/// whose high chunks are all zero must compare equal to, and hash
/// identically with, the equivalent `Small` value), which a structural
/// derive over `WideRepr` cannot express.
#[derive(Debug, Clone)]
pub struct WideFieldMask(WideRepr);

#[derive(Debug, Clone)]
enum WideRepr {
    /// <= 64 positions — zero-allocation, bit-identical to `FieldMask(u64)`.
    Small(u64),
    /// > 64 positions. `chunks[k]` holds bits `64k..64k+63`.
    Wide(Box<[u64]>),
}

impl Default for WideFieldMask {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl From<u64> for WideFieldMask {
    fn from(bits: u64) -> Self {
        Self(WideRepr::Small(bits))
    }
}

impl From<FieldMask> for WideFieldMask {
    /// Promote a `FieldMask` into the wide-tier vocabulary — always lands in
    /// `Small` (no allocation): every `FieldMask` bit is already `< 64`.
    fn from(m: FieldMask) -> Self {
        Self(WideRepr::Small(m.0))
    }
}

impl WideFieldMask {
    /// The empty mask (no fields populated). Zero-allocation (`Small`).
    pub const EMPTY: Self = Self(WideRepr::Small(0));

    /// Set field position `n` as populated. Promotes `Small` → `Wide` only
    /// when `n >= 64` (or the mask already promoted); a mask that never sets
    /// a position >= 64 never allocates.
    #[must_use]
    pub fn with(self, n: u8) -> Self {
        let chunk = (n / 64) as usize;
        let bit = 1u64 << (n % 64);
        match self.0 {
            WideRepr::Small(bits) if chunk == 0 => Self(WideRepr::Small(bits | bit)),
            WideRepr::Small(bits) => {
                let mut v = vec![0u64; chunk + 1];
                v[0] = bits;
                v[chunk] |= bit;
                Self(WideRepr::Wide(v.into_boxed_slice()))
            }
            WideRepr::Wide(v) => {
                let mut v = if chunk >= v.len() {
                    let mut grown = vec![0u64; chunk + 1];
                    grown[..v.len()].copy_from_slice(&v);
                    grown
                } else {
                    v.into_vec()
                };
                v[chunk] |= bit;
                Self(WideRepr::Wide(v.into_boxed_slice()))
            }
        }
    }

    /// Build a mask from populated field positions — the wide-tier sibling of
    /// [`FieldMask::from_positions`]; folds [`with`](Self::with) over
    /// `positions` (same allocate-on-demand contract).
    #[must_use]
    pub fn from_positions(positions: &[u8]) -> Self {
        positions.iter().fold(Self::EMPTY, |m, &p| m.with(p))
    }

    /// Is field position `n` populated?
    #[inline]
    #[must_use]
    pub fn has(&self, n: u8) -> bool {
        let chunk = (n / 64) as usize;
        let bit = 1u64 << (n % 64);
        match &self.0 {
            WideRepr::Small(bits) => chunk == 0 && bits & bit != 0,
            WideRepr::Wide(v) => v.get(chunk).is_some_and(|w| w & bit != 0),
        }
    }

    /// Number of populated fields.
    #[must_use]
    pub fn count(&self) -> u32 {
        match &self.0 {
            WideRepr::Small(bits) => bits.count_ones(),
            WideRepr::Wide(v) => v.iter().map(|w| w.count_ones()).sum(),
        }
    }

    /// Is nothing populated?
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match &self.0 {
            WideRepr::Small(bits) => *bits == 0,
            WideRepr::Wide(v) => v.iter().all(|&w| w == 0),
        }
    }

    /// The mask's current representable capacity in bit positions. `64` while
    /// `Small` (mirrors [`FieldMask::MAX_FIELDS`]); grows in steps of 64 once
    /// promoted to `Wide`. Reports capacity, not [`count`](Self::count).
    #[must_use]
    pub fn max_fields(&self) -> u32 {
        match &self.0 {
            WideRepr::Small(_) => FieldMask::MAX_FIELDS,
            WideRepr::Wide(v) => (v.len() as u32) * 64,
        }
    }

    /// The full mask over exactly `field_count` positions (`0..field_count`
    /// all present) — the wide-tier sibling of [`FieldMask::FULL`], which is
    /// only meaningful for a *fixed* 64-wide class; a wide class's "all
    /// fields" sentinel must instead know how many fields it has.
    #[must_use]
    pub fn full_for(field_count: usize) -> Self {
        if field_count == 0 {
            return Self::EMPTY;
        }
        if field_count <= 64 {
            let bits = if field_count == 64 {
                u64::MAX
            } else {
                (1u64 << field_count) - 1
            };
            return Self(WideRepr::Small(bits));
        }
        let chunks = field_count.div_ceil(64);
        let mut v = vec![u64::MAX; chunks];
        let rem = field_count % 64;
        if rem != 0 {
            v[chunks - 1] = (1u64 << rem) - 1;
        }
        Self(WideRepr::Wide(v.into_boxed_slice()))
    }

    /// Bitwise intersection — field positions present in BOTH masks. Folds
    /// tier-agnostically: a `Small`∩`Wide` pair reads the `Small` side's
    /// missing high chunks as `0` (never aliases a low bit onto a high one).
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (WideRepr::Small(a), WideRepr::Small(b)) => Self(WideRepr::Small(a & b)),
            _ => self.zip_fold(other, |a, b| a & b),
        }
    }

    /// Bitwise union — field positions present in EITHER mask. Same
    /// tier-agnostic fold as [`intersect`](Self::intersect).
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (WideRepr::Small(a), WideRepr::Small(b)) => Self(WideRepr::Small(a | b)),
            _ => self.zip_fold(other, |a, b| a | b),
        }
    }

    /// Set difference — field positions present in `self` but NOT in `other`
    /// (the wide-tier sibling of [`FieldMask::difference`], D-MAR-1). The
    /// tier-agnostic fold is already correct for this operator: a missing
    /// `other` chunk reads `0` so `a & !0 = a` (nothing to subtract there); a
    /// missing `self` chunk reads `0` so `0 & !b = 0`. [`zip_fold`]'s
    /// normalization (trailing-zero trim + demote-to-`Small`) keeps the
    /// REPRESENTATION canonical — equality and hashing are canonical either
    /// way (`PartialEq`/`Hash` fold over `canonical_len`), which is what lets
    /// the in-place forms below skip the normalization and still compare
    /// equal to this one; what the trim buys is a canonical `words()` width.
    ///
    /// [`zip_fold`]: Self::zip_fold
    #[must_use]
    pub fn difference(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (WideRepr::Small(a), WideRepr::Small(b)) => Self(WideRepr::Small(a & !b)),
            _ => self.zip_fold(other, |a, b| a & !b),
        }
    }

    // ── In-place algebra + borrowed word view (2026-09-13) ─────────────
    //
    // The three folds above (`intersect`/`union`/`difference`) return a NEW
    // mask — on the `Wide` arm that is a fresh `Vec` per operation
    // (`zip_fold`). A field mask is facet GEOMETRY ("which facets participate")
    // and stays exactly that; what changes here is its EXECUTION behaviour:
    // an in-place form that mutates the caller's own chunks, and a borrowed
    // view so a consumer can lower the same words onto `ndarray::simd` (the
    // contract itself stays zero-dep, so these are plain word loops).
    //
    // The in-place forms do NOT re-normalize (no trailing-chunk trim, no
    // demotion to `Small`); the hand-written `PartialEq`/`Hash` are
    // representation-independent, so a `Wide` value whose high chunks became
    // zero still compares and hashes as its `Small` equivalent.

    /// `self &= other`, in place. Never allocates: intersecting cannot raise
    /// a bit `self` did not already hold, so a `Small` self stays `Small`
    /// whatever tier `other` is.
    pub fn intersect_with(&mut self, other: &Self) {
        match &mut self.0 {
            WideRepr::Small(a) => *a &= other.chunk_at(0),
            WideRepr::Wide(v) => {
                for (i, slot) in v.iter_mut().enumerate() {
                    *slot &= other.chunk_at(i);
                }
            }
        }
    }

    /// `self &= !other`, in place. Never allocates (a difference is a subset
    /// of `self`).
    pub fn difference_with(&mut self, other: &Self) {
        match &mut self.0 {
            WideRepr::Small(a) => *a &= !other.chunk_at(0),
            WideRepr::Wide(v) => {
                for (i, slot) in v.iter_mut().enumerate() {
                    *slot &= !other.chunk_at(i);
                }
            }
        }
    }

    /// `self |= other`, in place. Allocates in exactly ONE case — `other`
    /// carries chunks `self` does not have (a `Small`/shorter self absorbing
    /// a wider union), where the wider result genuinely needs the room; that
    /// growth is the promotion `with` already pays, not a per-operation copy.
    /// Every other shape mutates in place.
    pub fn union_with(&mut self, other: &Self) {
        let need = other.raw_len();
        if self.raw_len() >= need || other.high_chunks_are_zero(self.raw_len()) {
            match &mut self.0 {
                WideRepr::Small(a) => *a |= other.chunk_at(0),
                WideRepr::Wide(v) => {
                    for (i, slot) in v.iter_mut().enumerate() {
                        *slot |= other.chunk_at(i);
                    }
                }
            }
            return;
        }
        let mut v = vec![0u64; need];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = self.chunk_at(i) | other.chunk_at(i);
        }
        self.0 = WideRepr::Wide(v.into_boxed_slice());
    }

    /// Are all chunks at index `>= from` zero (so a union into a mask of
    /// `from` chunks needs no growth)?
    #[inline]
    fn high_chunks_are_zero(&self, from: usize) -> bool {
        (from..self.raw_len()).all(|i| self.chunk_at(i) == 0)
    }

    /// The packed chunks as a borrowed slice — `Small` is a one-element view
    /// of its `u64`, `Wide` the boxed chunks. A BORROW, never a copy: this is
    /// the seam a SIMD consumer reads a field mask through when it
    /// participates in a fused expression (chunk `k` = positions
    /// `64k..64k+63`, exactly `FieldMask`'s bit order).
    ///
    /// **Width is representation-dependent.** Two `==`-equal masks can
    /// present different `words().len()` — an in-place fold leaves a
    /// `Wide` value as wide as it was, the allocating fold trims it — and
    /// `ndarray::simd`'s two-operand ops assert equal lengths. A SIMD
    /// consumer that combines two masks feeds it [`Self::canonical_words`]
    /// (equal masks ⇒ equal width) or sizes both to the wider
    /// `max_fields()`; `words()` stays the raw view of this mask's own
    /// storage.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        match &self.0 {
            WideRepr::Small(bits) => core::slice::from_ref(bits),
            WideRepr::Wide(v) => v,
        }
    }

    /// The packed chunks with trailing zero chunks trimmed — the width a
    /// mask's VALUE has, so two equal masks always return equal slices
    /// (`canonical_len` is the same quantity `PartialEq`/`Hash` fold over).
    /// Always at least one chunk long. A borrow, never a copy.
    #[must_use]
    pub fn canonical_words(&self) -> &[u64] {
        let n = self.canonical_len().max(1);
        &self.words()[..n]
    }

    /// The packed chunks, mutably — the write seam for an external mask
    /// writer over this mask's own storage. Cannot grow the mask: a writer
    /// that needs a position past `64 * words().len()` promotes via
    /// [`with`](Self::with) first.
    pub fn words_mut(&mut self) -> &mut [u64] {
        match &mut self.0 {
            WideRepr::Small(bits) => core::slice::from_mut(bits),
            WideRepr::Wide(v) => v,
        }
    }

    /// Is every field position of `self` also present in `other`? Specified
    /// as `self.difference(other).is_empty()` — one code path,
    /// identity-honest (plan §2.1). This allocates on the `Wide` arm; the
    /// non-allocating `chunk_at`/`canonical_len` loop is a recorded option if
    /// a measurement ever justifies it — do not ship both.
    #[must_use]
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.difference(other).is_empty()
    }

    /// Chunk-wise fold across tiers (only reached when at least one side is
    /// already `Wide`, so the allocation is not new spend for that side).
    ///
    /// Normalizes the result before returning: trailing all-zero chunks are
    /// trimmed, and a result that now fits in a single chunk demotes back to
    /// `Small` (V-L P0: an un-normalized `Wide` result — e.g. intersecting a
    /// mask that has bits >= 64 down to only bits < 64 — must still compare
    /// equal to, and hash identically with, the equivalent `Small` mask).
    fn zip_fold(&self, other: &Self, f: impl Fn(u64, u64) -> u64) -> Self {
        let len = self.raw_len().max(other.raw_len());
        let mut v = vec![0u64; len];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = f(self.chunk_at(i), other.chunk_at(i));
        }
        while v.last() == Some(&0) {
            v.pop();
        }
        if v.len() <= 1 {
            return Self(WideRepr::Small(v.first().copied().unwrap_or(0)));
        }
        Self(WideRepr::Wide(v.into_boxed_slice()))
    }

    /// Raw (un-trimmed) chunk count of this mask's representation.
    #[inline]
    fn raw_len(&self) -> usize {
        match &self.0 {
            WideRepr::Small(_) => 1,
            WideRepr::Wide(v) => v.len(),
        }
    }

    /// Chunk `i` of this mask, `0` past the end — the tier-agnostic accessor
    /// the canonical-equality/hash impls fold over.
    #[inline]
    fn chunk_at(&self, i: usize) -> u64 {
        match &self.0 {
            WideRepr::Small(bits) => {
                if i == 0 {
                    *bits
                } else {
                    0
                }
            }
            WideRepr::Wide(v) => v.get(i).copied().unwrap_or(0),
        }
    }

    /// The number of chunks in this mask's *canonical* form: the raw chunk
    /// count with trailing all-zero chunks trimmed. Two masks denote the same
    /// field set, regardless of tier, iff they agree on this length AND on
    /// every chunk below it — this is the representation-independent view
    /// `PartialEq`/`Hash` are built over.
    fn canonical_len(&self) -> usize {
        let mut n = self.raw_len();
        while n > 0 && self.chunk_at(n - 1) == 0 {
            n -= 1;
        }
        n
    }
}

impl PartialEq for WideFieldMask {
    /// Representation-independent equality: two masks are equal iff they
    /// denote the same populated field set, regardless of whether either
    /// side is `Small` or `Wide` (or, for two `Wide` values, regardless of
    /// their chunk-vector lengths) — trailing all-zero chunks never affect
    /// equality (V-L P0).
    fn eq(&self, other: &Self) -> bool {
        let len = self.canonical_len();
        if len != other.canonical_len() {
            return false;
        }
        (0..len).all(|i| self.chunk_at(i) == other.chunk_at(i))
    }
}

impl Eq for WideFieldMask {}

impl Hash for WideFieldMask {
    /// Must stay consistent with [`PartialEq`]: hashes exactly the canonical
    /// (trailing-zero-trimmed) chunk sequence, length-prefixed like a slice's
    /// `Hash` impl, so `a == b` implies `hash(a) == hash(b)` regardless of
    /// which tier either side happens to be stored in.
    fn hash<H: Hasher>(&self, state: &mut H) {
        let len = self.canonical_len();
        len.hash(state);
        for i in 0..len {
            self.chunk_at(i).hash(state);
        }
    }
}

/// Positions in [`WideFieldMask`] are `u8`, so a mask can address at most 256
/// fields. The doctrine (lance-graph #651 body) is explicit: capacity beyond
/// 256 is headroom, never license — a class whose universe genuinely exceeds
/// 256 fields is an OGAR-SOC (separation-of-concerns) split signal, not a case
/// to widen the mask type further. [`WideFieldMask::from_universe_present`]
/// refuses loudly rather than silently truncating or wrapping such a universe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideMaskCapError {
    /// `universe.len()` exceeded the 256-position cap that `u8` positions
    /// impose on [`WideFieldMask`].
    UniverseExceedsSocCap {
        /// The offending universe size.
        fields: usize,
    },
}

impl std::fmt::Display for WideMaskCapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UniverseExceedsSocCap { fields } => write!(
                f,
                "universe of {fields} fields exceeds the 256-field cap (u8 positions) \
                 — an OGAR-SOC split signal, not a mask to widen further"
            ),
        }
    }
}

impl std::error::Error for WideMaskCapError {}

impl WideFieldMask {
    /// Mint the projection mask from a domain-blind `universe`/`present` pair:
    /// bit `i` is set iff `universe[i]` ∈ `present` — the same sort-agnostic
    /// membership rule odoo-rs's `od_ontology::view_mask::mint_wide_mask` uses,
    /// so any consumer (Rails/ERB `ViewFieldSet` included) mints the identical
    /// mask from the identical inputs. Positions are the universe index (`u8`).
    ///
    /// **One more brick, not a parallel path.** This is a plain constructor
    /// stacked on top of the existing kit — it computes the populated
    /// positions and hands them to [`Self::from_positions`] (which itself
    /// folds [`Self::with`] over the slice); no bit-fiddling is reimplemented
    /// here. The `Self` it returns composes exactly like any other
    /// `WideFieldMask`: keep stacking `.with(...)`, [`Self::union`],
    /// [`Self::intersect`], etc. on the result.
    ///
    /// # Errors
    ///
    /// Returns [`WideMaskCapError::UniverseExceedsSocCap`] if
    /// `universe.len() > 256` — `WideFieldMask` positions are `u8`, so a larger
    /// universe cannot be addressed at all. This is a loud refusal, never a
    /// silent drop or truncation.
    pub fn from_universe_present(
        universe: &[&str],
        present: &[&str],
    ) -> Result<Self, WideMaskCapError> {
        if universe.len() > 256 {
            return Err(WideMaskCapError::UniverseExceedsSocCap {
                fields: universe.len(),
            });
        }
        let present_set: std::collections::BTreeSet<&str> = present.iter().copied().collect();
        #[allow(clippy::cast_possible_truncation)] // guarded: universe.len() <= 256 above
        let positions: Vec<u8> = universe
            .iter()
            .enumerate()
            .filter(|(_, field)| present_set.contains(*field))
            .map(|(i, _)| i as u8)
            .collect();
        Ok(Self::from_positions(&positions))
    }
}

/// One recompute edge in a class's **compute DAG**: field position `target` is
/// (re)computed from the field positions in `inputs`.
///
/// Harvest-sourced — `target` is the `emitted_by` field, `inputs` are its
/// `depends_on` precedents (Odoo `@api.depends`, an Excel formula's referenced
/// cells, a chess-eval feature's inputs). All fields are `&'static` so a
/// generated `const DAG: &[ComputeEdge] = &[..]` compiles (the harvest IS the
/// manifest — mirrors [`crate::codegen_manifest::MethodSig`] /
/// [`crate::action::ActionDef`]). Positions are field positions `0..=255`,
/// the [`WideFieldMask`] range, matching [`ClassView::fields`].
///
/// This is the Core home for recompute *dispatch* (`E-EXCEL-SHADER-PROJECTION` /
/// `probe-excel-compute-dag-v1`): the manifest lives ABOVE the SoA (resolution
/// metadata, stores nothing on the row); no adapter carries its own `@api.depends`
/// table (`core-first-transcode-doctrine` — that would be the Adapter-State-Leak).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeEdge {
    /// Field position this edge recomputes (the `emitted_by` target).
    pub target: u8,
    /// Field positions this target reads (its `depends_on` precedents).
    pub inputs: &'static [u8],
}

/// Whether a class's `compute_dag` is **acyclic** — the registry-build gate.
///
/// A cyclic recompute DAG (a formula loop `A=B+1, B=A+1`, or a `@api.depends`
/// cycle) MUST be rejected at registry-build: it has no topological order and
/// would never converge. Returns `false` on any cycle (incl. a self-loop
/// `target ∈ inputs`).
///
/// Every `u8` position takes part (`0..=255`, the [`WideFieldMask`] range), so
/// no target or input is ignored and no width needs refusing: a position past
/// 255 cannot be written. Allocation-free.
#[must_use]
pub fn compute_dag_is_acyclic(edges: &[ComputeEdge]) -> bool {
    compute_dag_kahn(edges, |_| {})
}

/// A valid **recompute order** for a class's `compute_dag` — the target field
/// positions in an order where every target appears after all targets it
/// (transitively) depends on. `None` if the DAG is cyclic (no topological order).
///
/// Leaves (positions that are only inputs, never targets) are not included — they
/// are the already-present values a recompute reads. Each pass scans targets
/// in ascending position and emits those whose inputs are already resolved,
/// so a target can follow its input within the same pass. Every `u8` position
/// takes part, as in [`compute_dag_is_acyclic`].
/// The consumer recomputes targets in this order, each gated by the cycle-aware
/// `write_row` (`probe-excel-compute-dag-v1` Inc 2). Allocation = one `Vec` of
/// the target positions (≤ 256).
#[must_use]
pub fn compute_dag_topo_order(edges: &[ComputeEdge]) -> Option<Vec<u8>> {
    let mut order = Vec::new();
    compute_dag_kahn(edges, |t| order.push(t)).then_some(order)
}

/// Positions as four 64-bit words: the whole `u8` range.
type Positions = [u64; 4];

const fn bit(p: u8) -> (usize, u64) {
    ((p >> 6) as usize, 1u64 << (p & 63))
}

/// Kahn rounds over 256-position bit sets. `emit` receives each target as it
/// is resolved; returns whether every target was resolved (no cycle).
fn compute_dag_kahn(edges: &[ComputeEdge], mut emit: impl FnMut(u8)) -> bool {
    // deps[t] = positions target `t` reads.
    let mut deps = [[0u64; 4]; 256];
    let mut is_target: Positions = [0; 4];
    for e in edges {
        let (w, m) = bit(e.target);
        is_target[w] |= m;
        for &inp in e.inputs {
            let (w, m) = bit(inp);
            deps[e.target as usize][w] |= m;
        }
    }
    // Leaves (non-targets) are resolved; peel any target whose deps are all
    // resolved. A round with no progress and targets remaining is a cycle.
    let mut resolved: Positions = is_target.map(|w| !w);
    let mut remaining = is_target;
    loop {
        if remaining == [0; 4] {
            return true;
        }
        let mut progressed = false;
        let snapshot = remaining;
        for (w, &word) in snapshot.iter().enumerate() {
            let mut r = word;
            while r != 0 {
                let t = (w as u32 * 64 + r.trailing_zeros()) as u8;
                r &= r - 1;
                let d = &deps[t as usize];
                if (0..4).all(|i| d[i] & !resolved[i] == 0) {
                    let (tw, tm) = bit(t);
                    resolved[tw] |= tm;
                    remaining[tw] &= !tm;
                    emit(t);
                    progressed = true;
                }
            }
        }
        if !progressed {
            return false;
        }
    }
}

/// Which screens are reachable from `root` by following navigation edges —
/// the **jump** half of the stackable-topology Lego kit (the `navigates_to`
/// Klickweg harvested by `ruff_csharp_spo`).
///
/// **One more brick, not a parallel path.** A navigation graph reuses the
/// existing [`ComputeEdge`] shape (`target` = the destination screen, `inputs`
/// = the source screens that navigate to it) and returns a plain
/// [`WideFieldMask`] of reached screen positions — no new edge type, no new
/// mask type. The *representation* is shared with the compute DAG; only the
/// *invariant* differs, and deliberately so:
///
/// - **Stack** (a screen composing sub-views) is acyclic — a screen cannot
///   compose itself — so composition edges go through
///   [`compute_dag_is_acyclic`] verbatim.
/// - **Jump** (this function) is a **reachability closure, cycles allowed**:
///   `A → B → A` is ordinary back-navigation, so running `compute_dag_is_acyclic`
///   on nav edges would wrongly reject every back-link. A forward fixpoint over
///   [`WideFieldMask`] (`.with` / `.has`) is the right check — cycle-safe by
///   construction (the reached set only grows, so it terminates).
///
/// Positions are `u8`, capped at 256 like every other mask (lance-graph #651
/// SoC doctrine). Out-of-range targets/inputs are ignored by
/// [`WideFieldMask::with`] / [`WideFieldMask::has`], mirroring
/// [`FieldMask::from_positions`].
#[must_use]
pub fn screens_reachable_from(root: u8, edges: &[ComputeEdge]) -> WideFieldMask {
    let mut reached = WideFieldMask::EMPTY.with(root);
    loop {
        let mut next = reached.clone();
        for e in edges {
            // edge means: any source in `e.inputs` navigates to `e.target`.
            if e.inputs.iter().any(|&src| reached.has(src)) {
                next = next.with(e.target);
            }
        }
        if next == reached {
            return reached; // fixpoint — the reached set stopped growing
        }
        reached = next;
    }
}

/// Whether **every** screen in `screens` is reachable from `root` — the
/// canonical "does every pipe lead somewhere, and is the level fully
/// connected" check (the level-editor validator, at the Core layer).
///
/// `true` iff `screens_reachable_from(root, edges) == screens` — the reached
/// set is **exactly** the declared screen universe. That single equality
/// catches all three failure modes a level editor must reject, and it does NOT
/// reject cycles (nav is legitimately cyclic):
///
/// - **orphan** — a declared screen with no click-path from `root`
///   (`screens ⊄ reached`);
/// - **dangling click** — a navigation edge whose target is NOT a declared
///   screen (`reached ⊄ screens`): a pipe that leads nowhere served, e.g.
///   `screens={0,1}`, `1→99` must FAIL despite every declared screen being
///   reachable;
/// - **unserved root** — `root` is always in `reached`, so if `root ∉ screens`
///   the equality fails: you can't enter a level whose entry screen isn't
///   served.
///
/// (A plain `screens ⊆ reached` subset test — the pre-#670-review form — passed
/// the last two; codex P2 on #670 caught it. Exact equality is the fix.)
///
/// `screens` is the universe-of-screens mask, and the SANCTIONED way to mint it
/// is [`WideFieldMask::from_universe_present`]`(universe = all screen ids,
/// present = the screens the app actually serves)` — the same membership brick
/// every other consumer uses, so the mask is byte-for-byte interchangeable and
/// carries the 256-field SoC-split guard. Do NOT hand-roll it via ad-hoc
/// `from_positions(mask_positions(..))` — that is off-brick and skips the guard.
#[must_use]
pub fn nav_is_fully_connected(root: u8, edges: &[ComputeEdge], screens: &WideFieldMask) -> bool {
    // Exact equality: no orphan (screens ⊆ reached) AND no dangling click /
    // unserved root (reached ⊆ screens). `reached` always contains `root`.
    &screens_reachable_from(root, edges) == screens
}

/// Why [`execute_compute_dag`] refused or aborted a recompute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecuteComputeError<E> {
    /// The DAG is cyclic — no topological order exists. The registry-build
    /// gate ([`compute_dag_is_acyclic`]) should have rejected this class;
    /// hitting it at execute time means an unvalidated manifest.
    Cyclic,
    /// The consumer's compute closure failed at this target position. No
    /// later targets were computed (abort-at-target — the partial recompute
    /// is visible to the store owner, matching cycle-aware `write_row`
    /// gating; earlier targets in the returned order remain written).
    Compute {
        /// The field position whose recompute failed.
        target: u8,
        /// The consumer's error.
        source: E,
    },
}

impl<E: core::fmt::Display> core::fmt::Display for ExecuteComputeError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cyclic => write!(f, "compute dag is cyclic — no topological order"),
            Self::Compute { target, source } => {
                write!(f, "recompute of field {target} failed: {source}")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ExecuteComputeError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cyclic => None,
            Self::Compute { source, .. } => Some(source),
        }
    }
}

/// Execute a class's **recompute DAG** over a consumer-owned store — a
/// pure *sequencing* primitive over [`ComputeEdge`] positions.
///
/// This owns ORDERING ONLY, never value semantics: targets run in a valid
/// topological order ([`compute_dag_topo_order`]) so every precedent is
/// recomputed before its dependents, while the caller-supplied
/// `compute_target` closure owns the actual recompute of field position `t`
/// on `store` (e.g. a hand-ported formula on the consumer side). Leaves are
/// never passed to `compute_target` — they are the already-present inputs.
///
/// Scope note: this is the topological-order half only. It is NOT an
/// `ActionDef`-body interpreter — it takes no `ActionDef`, reads no
/// `kausal`/`EnterEffect`; a value-reproducing interpreter over a populated
/// `ActionDef` is a separate (OGAR-owned) concern. Consumers pair this
/// ordering with their own value closure.
///
/// Returns the executed order (the same positions
/// [`compute_dag_topo_order`] yields).
///
/// # Errors
///
/// [`ExecuteComputeError::Cyclic`] when the DAG has no topological order;
/// [`ExecuteComputeError::Compute`] wrapping the consumer's error at the
/// failing target (later targets are not attempted).
pub fn execute_compute_dag<S, E>(
    edges: &[ComputeEdge],
    store: &mut S,
    mut compute_target: impl FnMut(&mut S, u8) -> Result<(), E>,
) -> Result<Vec<u8>, ExecuteComputeError<E>> {
    let order = compute_dag_topo_order(edges).ok_or(ExecuteComputeError::Cyclic)?;
    for &t in &order {
        compute_target(store, t)
            .map_err(|source| ExecuteComputeError::Compute { target: t, source })?;
    }
    Ok(order)
}

/// Execute a class's **default targets** over a consumer-owned store — a
/// presence-gated *fire-if-absent* sequencing primitive (the write-if-blank
/// shape, `this.Name ??= "unknown"`), sibling to [`execute_compute_dag`].
///
/// Fires each target ONLY where the field is not already populated. Same
/// split of responsibilities as
/// [`execute_compute_dag`]: this function owns the *fire/skip decision*
/// (presence-gated, slice order), while `apply_default` owns *value
/// semantics* — it writes field position `t`'s default onto `store` (a
/// hand-ported default expression; never a formula invented here).
///
/// One more brick, not a parallel path (the [`screens_reachable_from`]
/// precedent): the presence gate is the existing [`WideFieldMask`] — every
/// `u8` position is addressable, so there is no 64-field ceiling to skip
/// around (the wide-mask lesson the screen-addressing charter's #205
/// correction paid for). The error is the existing [`ExecuteComputeError`]
/// so a defaults-then-recompute pipeline threads ONE error type;
/// [`ExecuteComputeError::Cyclic`] is unreachable from this function
/// (defaults have no dependency order — a default that reads another
/// computed field is a Compute recipe, not a Default).
///
/// Fire rules, in order, per target in **slice order**:
///
/// - `present.has(t)` → **skip** (the field is populated; a default never
///   overwrites);
/// - `t` already fired earlier in this call (duplicate manifest entry) →
///   **skip** (after firing, the field IS populated — a second entry sees
///   it present);
/// - otherwise → `apply_default(store, t)`; on error, abort-at-target
///   (earlier fired defaults remain written, matching
///   [`execute_compute_dag`]'s abort semantics).
///
/// Returns the fired positions, in fire order (unique). The caller folds
/// them into its presence mask (`fired.iter().fold(present, |m, &p|
/// m.with(p))`) before running [`execute_compute_dag`] — **defaults run
/// BEFORE the recompute DAG** (a recompute reads post-default inputs), the
/// phase rule this increment documents but does not interleave.
///
/// # Errors
///
/// [`ExecuteComputeError::Compute`] wrapping the consumer's error at the
/// failing target (later targets are not attempted). Never
/// [`ExecuteComputeError::Cyclic`].
pub fn execute_defaults<S, E>(
    targets: &[u8],
    present: &WideFieldMask,
    store: &mut S,
    mut apply_default: impl FnMut(&mut S, u8) -> Result<(), E>,
) -> Result<Vec<u8>, ExecuteComputeError<E>> {
    let mut fired_mask = WideFieldMask::EMPTY;
    let mut fired = Vec::new();
    for &t in targets {
        if present.has(t) || fired_mask.has(t) {
            continue;
        }
        apply_default(store, t)
            .map_err(|source| ExecuteComputeError::Compute { target: t, source })?;
        fired_mask = fired_mask.with(t);
        fired.push(t);
    }
    Ok(fired)
}

/// Whether `classid` addresses a behaviour lens: its right (custom) half is
/// in `0xF000..=0xFFFF` (D-DT64-7 O9). A behaviour lens's basis is read with
/// [`ClassView::lens_fields`], by the full classid.
#[must_use]
pub const fn is_behaviour_lens(classid: u32) -> bool {
    crate::ogar_codebook::split_classid(classid).1 >= 0xF000
}

/// The first branch number a base class can have (D-DT64-XB-1, EXO-619).
/// Branch `0x00` is the base class itself.
pub const BRANCH_FIRST: u8 = 0x01;

/// The last branch number. `0xF0..=0xFF` in the same byte is behaviour
/// ([`is_behaviour_lens`]).
pub const BRANCH_LAST: u8 = 0xEF;

/// The classid of branch `branch` of the base class `base` (D-DT64-XB-1).
///
/// A branch is a further page of a base class whose admitted fields exceed
/// one 256-position [`WideFieldMask`] (EXO-619). It keeps the base's left
/// (concept) half; its right half is `0xBBAA`, where `AA` is the base's app
/// prefix byte and `BB` is the branch number.
///
/// `None` when `branch` is outside [`BRANCH_FIRST`]`..=`[`BRANCH_LAST`], or
/// `base` is not a base class: it is itself a branch, a behaviour lens, its
/// app prefix does not fit one byte, or it does not read in the current
/// canon-high order ([`classid_canon_compat`](crate::ogar_codebook::classid_canon_compat)).
/// Also `None` when the result would be a reserved right half: `0x1000`, the
/// retained V3 marker (`NodeGuid::CLASSID_FMA_V3` and its siblings), which is
/// branch `0x10` of a core-prefix class.
///
/// ```
/// use lance_graph_contract::class_view::{branch_classid, classid_branch};
/// let base = 0x0202_0002; // account.move, Odoo render
/// let page2 = branch_classid(base, 1).unwrap();
/// assert_eq!(page2, 0x0202_0102);
/// assert_eq!(classid_branch(page2), Some((1, base)));
/// assert_eq!(branch_classid(page2, 2), None); // a branch has no branches
/// ```
#[must_use]
pub const fn branch_classid(base: u32, branch: u8) -> Option<u32> {
    if branch < BRANCH_FIRST || branch > BRANCH_LAST {
        return None;
    }
    let (canon, custom) = crate::ogar_codebook::split_classid(base);
    if custom > 0x00FF || !reads_canon_high(canon) {
        return None;
    }
    let right = ((branch as u16) << 8) | custom;
    if right == RESERVED_V3_MARKER {
        return None;
    }
    Some(crate::ogar_codebook::compose_classid(canon, right))
}

/// The right half the retained V3 classids carry (`0x0A01_1000` and its
/// siblings in `canonical_node`). It is never a branch.
const RESERVED_V3_MARKER: u16 = 0x1000;

/// Whether a classid with this canon half reads in the current canon-high
/// order, by the same test [`classid_canon_compat`](crate::ogar_codebook::classid_canon_compat)
/// uses. A pre-flip stored id (`0xAAAA_DDCC`) has an app prefix in its canon
/// half and a concept in its right half, and must never read as a branch.
const fn reads_canon_high(canon: u16) -> bool {
    canon >= 0x0100 && canon != 0x1000
}

/// The branch number and the base classid of `classid`, when it is a branch
/// (D-DT64-XB-1). `None` for a base class, a behaviour lens, the retained V3
/// marker (right half `0x1000`) and a pre-flip stored id.
///
/// New code takes a branch's app from the returned base. Reading the low byte
/// of the right half alone is wrong: `0xF801 & 0xFF` is OpenProject's prefix.
#[must_use]
pub const fn classid_branch(classid: u32) -> Option<(u8, u32)> {
    let (canon, custom) = crate::ogar_codebook::split_classid(classid);
    let branch = (custom >> 8) as u8;
    if branch < BRANCH_FIRST
        || branch > BRANCH_LAST
        || custom == RESERVED_V3_MARKER
        || !reads_canon_high(canon)
    {
        return None;
    }
    Some((
        branch,
        crate::ogar_codebook::compose_classid(canon, custom & 0x00FF),
    ))
}

/// Whether `classid` addresses a branch of a base class (D-DT64-XB-1). A
/// branch's basis is read with [`ClassView::lens_fields`], by the full
/// classid, like a behaviour lens.
#[must_use]
pub const fn is_branch_lens(classid: u32) -> bool {
    classid_branch(classid).is_some()
}

/// The class as a **meta lookup that flies above the SoA** — the resolver trait.
///
/// An implementor (in `lance-graph-ontology`, over the OGIT cache) is the
/// "parser+schema": given a `class_id` it resolves the class's ordered field set,
/// labels, DOLCE category, and render template — all LATE-bound from the cache,
/// none stored on the SoA row. The contract owns only the *vocabulary*; the cache
/// owns the *answers* (dependency inversion, like `PlannerContract`/`MailboxSoaView`).
///
/// "Single lookup" (leaf, today) vs "meta lookup" (the class, this trait): a
/// single lookup is `uri → row`; a meta lookup is `class_id → shape`, composing
/// many leaf lookups into one projected view.
pub trait ClassView {
    /// The class's ordered field set — the bit basis. Position `i` in this slice
    /// is the stable [`FieldMask`] bit `i` (N3 append-only). This IS the
    /// per-class [`ObjectView`](crate::ontology::ObjectView)'s `fields`.
    fn fields(&self, class: ClassId) -> &[FieldRef];

    /// Which askama template renders this class.
    fn template(&self, class: ClassId) -> DisplayTemplate;

    /// The DOLCE upper-category of this class, RESOLVED from the ontology cache
    /// (not a stored enum on the row — OD-DOLCE "use the ontology cache"). Returned
    /// as the cache's opaque category id; the consumer maps it to its own enum.
    fn dolce_category_id(&self, class: ClassId) -> u8;

    /// The field basis of the behaviour lens `lens`, by its FULL classid.
    ///
    /// A behaviour lens is a classid whose right (custom) half is in
    /// `0xF000..=0xFFFF` ([`is_behaviour_lens`]). Several lenses can share a
    /// left half (`0xFFFF_F000` and `0xFFFF_F200`, or a consumer's data class
    /// `0x7F0B_0001` and its behaviour lens `0x7F0B_F001`), so their bases
    /// cannot be read from [`fields`](Self::fields), which is keyed by the
    /// left half alone.
    ///
    /// `None` means this view does not know the lens. A reader must then
    /// refuse; it must not fall back to the left half's basis. The default
    /// answers `None` for every lens, so a view that never implements this
    /// keeps its current behaviour for every other classid.
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        let _ = lens;
        None
    }

    /// The ordered field basis `class` had at schema revision `schema_rev`,
    /// answered by the source that owns the class's history (D-DT64-7
    /// Decision J, item 5).
    ///
    /// [`fields`](Self::fields) is the basis now and carries no revision, so
    /// once a source's basis evolves, a binding made at an older revision
    /// can only be replayed through this accessor.
    ///
    /// `None` means this view does not hold that revision's basis. A reader
    /// must not take [`fields`](Self::fields) in its place as if it were
    /// historical: once it has bound a basis, it may use the current basis
    /// only when it has proved it equal to the one it bound. (When it binds
    /// through a view that answers `None`, the current basis is only the
    /// caller's claim for that revision.) The default answers `None` for
    /// every revision, so a view that keeps no history keeps its current
    /// behaviour.
    fn fields_at(&self, class: ClassId, schema_rev: u32) -> Option<&[FieldRef]> {
        let _ = (class, schema_rev);
        None
    }

    /// [`fields_at`](Self::fields_at) for a behaviour lens, keyed by its FULL
    /// classid like [`lens_fields`](Self::lens_fields): two lenses sharing a
    /// left half keep separate histories. `None` means this view does not
    /// hold that lens at that revision; a reader must refuse rather than
    /// read the left half's history.
    fn lens_fields_at(&self, lens: u32, schema_rev: u32) -> Option<&[FieldRef]> {
        let _ = (lens, schema_rev);
        None
    }

    /// The label of field position `n` in `class`, resolved late from the cache
    /// (locale resolution is the consumer's job). `None` if `n` is out of range.
    fn field_label(&self, class: ClassId, n: u8) -> Option<&str> {
        self.fields(class).get(n as usize).map(|f| f.label.as_str())
    }

    /// The class's field count (mask width). Must be `<= FieldMask::MAX_FIELDS`.
    #[inline]
    fn field_count(&self, class: ClassId) -> usize {
        self.fields(class).len()
    }

    /// Project an instance: iterate `(field, populated?)` pairs in class order,
    /// gating each field by the presence `mask`. This is the render surface — the
    /// consumer skips off-bits (`cognitive-risc-classes.md`:49). The SoA supplied
    /// only `(class, mask)`; the labels come from the cache, above the SoA.
    fn project<'a>(&'a self, class: ClassId, mask: FieldMask) -> ClassProjection<'a> {
        ClassProjection {
            fields: self.fields(class),
            mask,
            pos: 0,
        }
    }

    /// The **render rows** for an instance: only the populated `(label, predicate)`
    /// pairs, off-bits skipped (`cognitive-risc-classes.md`:49). This is the
    /// template-agnostic render surface — an askama/jinja per-class template iterates
    /// these rows; the engine choice (F3, askama) lives in the deferred render crate.
    ///
    /// Presence-only (C2): a row appears iff its bit is set; the mask NEVER changes a
    /// row's meaning, only its presence. The labels are the meta-DTO's late resolution
    /// (above the SoA), the mask is the SoA's structural delta.
    fn render_rows<'a>(&'a self, class: ClassId, mask: FieldMask) -> Vec<RenderRow<'a>> {
        self.project(class, mask)
            .filter(|(_, present)| *present)
            .map(|(f, _)| RenderRow {
                label: f.label.as_str(),
                predicate: f.predicate_iri.as_str(),
            })
            .collect()
    }

    /// The **value render rows** for an instance — the value-projected sibling of
    /// [`render_rows`](ClassView::render_rows): each populated field paired with the
    /// byte it reads from the node's V3 content-blind 12-byte facet payload.
    ///
    /// Field position `i` binds to facet byte `i`
    /// (`.claude/v3/soa_layout/le-contract.md` §3 — the 12-byte payload is a *dumb
    /// byte register the ClassView projects*; the class picks which reading, never a
    /// slot in the byte). A [`ValueRow`] is emitted for each position that is BOTH
    /// mask-present (C2 presence) AND `< 12` (facet-backed).
    ///
    /// **Positions `>= 12` are value-slab fields, out of facet scope — skipped
    /// here** (never folded onto a valid byte, mirroring the
    /// [`FieldMask::MAX_FIELDS`] 64-guard style). A class whose field set exceeds the
    /// 12 facet bytes carries the overflow fields in the 480-byte value slab
    /// (`ValueSchema` tenants), read through a different surface; those never surface
    /// as [`ValueRow`]s.
    ///
    /// Presence-only (C2): the `mask` gates which rows exist; the facet byte a row
    /// carries is agnostic — its meaning is the late-resolved `label` / `predicate`,
    /// never the byte itself. The SoA supplied only `(class, mask, facet)`.
    fn facet_rows<'a>(
        &'a self,
        class: ClassId,
        mask: FieldMask,
        facet: &[u8; 12],
    ) -> Vec<ValueRow<'a>> {
        let mut rows = Vec::new();
        for (i, f) in self.fields(class).iter().enumerate() {
            // Facet-backed positions only (< 12), and only where the mask is set.
            // `i >= 12` is a value-slab field: skipped, NEVER folded onto byte i&11.
            if i < 12 && mask.has(i as u8) {
                rows.push(ValueRow {
                    label: f.label.as_str(),
                    predicate: f.predicate_iri.as_str(),
                    position: i as u8,
                    value: facet[i],
                });
            }
        }
        rows
    }

    /// The `is_a` (subClassOf) parent of `class`, resolved by the implementor from
    /// its taxonomy cache (OGIT / HHTL `subClassOf`). The taxonomy hop the
    /// zero-fallback render ladder ([`resolve_render_class`](ClassView::resolve_render_class))
    /// walks.
    ///
    /// Default `None` — **no taxonomy**: an implementor without a `subClassOf` cache
    /// leaves every class an orphan, and `resolve_render_class` degenerates to
    /// "return the class itself" (still monotonic — the ladder never fails).
    #[inline]
    fn is_a_parent(&self, _class: ClassId) -> Option<ClassId> {
        None
    }

    /// Resolve the class whose card actually renders `class` — the **zero-fallback
    /// render ladder**: bespoke card → nearest ancestor's card → (caller renders the
    /// generic facet dump).
    ///
    /// Walks [`is_a_parent`](ClassView::is_a_parent) while the current class has an
    /// EMPTY field set ([`fields`](ClassView::fields)`.is_empty()`), returning the
    /// first class with a non-empty field set (its bespoke or inherited card). If the
    /// walk reaches the taxonomy root (no parent) or hits the depth cap without
    /// finding fields, it returns the ORIGINAL `class` — **monotonic: the ladder
    /// never fails**. An empty field set on the returned class is the caller's signal
    /// to render the generic facet dump (the last rung — dump the raw
    /// [`facet_rows`](ClassView::facet_rows) with no bespoke labels).
    ///
    /// **Cycle- and depth-safe, zero-dep:** a hard cap of 16 hops bounds the walk,
    /// and an on-stack visited array rejects a `subClassOf` cycle
    /// (`A is_a B is_a A`) without a `HashSet`. Either guard hit → return the
    /// original class (never an infinite loop, never a panic).
    fn resolve_render_class(&self, class: ClassId) -> ClassId {
        const MAX_HOPS: usize = 16;
        // Seeded with `class` so an unwritten tail can never spuriously match.
        let mut visited: [ClassId; MAX_HOPS] = [class; MAX_HOPS];
        let mut current = class;
        let mut depth = 0usize;
        loop {
            if !self.fields(current).is_empty() {
                return current; // bespoke (depth 0) or nearest ancestor card
            }
            if depth >= MAX_HOPS {
                return class; // depth cap → caller renders the generic facet dump
            }
            visited[depth] = current;
            depth += 1;
            let parent = match self.is_a_parent(current) {
                Some(p) => p,
                None => return class, // taxonomy root, no card → generic facet dump
            };
            if visited[..depth].contains(&parent) {
                return class; // subClassOf cycle → generic facet dump
            }
            current = parent;
        }
    }

    /// The **menu address** of `class` — the radix-trie path lowered from the
    /// `is_a` rail, root-first: `[root_ancestor, …, parent, class]`.
    ///
    /// This is the runtime projection of the harvest-side `nav_digest`
    /// `[menu-quad]` `loc=` field (ruff `ruff_spo_triplet::nav_digest`): the
    /// existing classid ontology **is** the radix trie, and a node's menu
    /// LOCATION is a path through it — walking [`is_a_parent`](ClassView::is_a_parent),
    /// never a stored ordinal (V3 LE-contract §3 forbids a position slot). A
    /// renderer lays out the menu by prefix from this path alone, with zero
    /// value decode (OGAR "the key prerenders nodes"). A root class (no
    /// `is_a_parent`) returns `[class]` — its own single-element address.
    ///
    /// **Cycle- and depth-safe, zero-dep:** the SAME 16-hop cap + on-stack
    /// visited guard as [`resolve_render_class`](ClassView::resolve_render_class).
    /// A `subClassOf` cycle terminates at the first repeat (never loops, never
    /// panics); the only allocation is the returned path.
    fn menu_address(&self, class: ClassId) -> Vec<ClassId> {
        const MAX_HOPS: usize = 16;
        let mut path: Vec<ClassId> = Vec::new();
        let mut visited: [ClassId; MAX_HOPS] = [class; MAX_HOPS];
        let mut current = class;
        let mut depth = 0usize;
        loop {
            path.push(current);
            if depth >= MAX_HOPS {
                break; // depth cap → truncated (still root-first, monotonic)
            }
            visited[depth] = current;
            depth += 1;
            let parent = match self.is_a_parent(current) {
                Some(p) => p,
                None => break, // taxonomy root
            };
            if visited[..depth].contains(&parent) {
                break; // subClassOf cycle → stop at the first repeat
            }
            current = parent;
        }
        path.reverse(); // root-first: the radix-trie address
        path
    }

    /// Which edge-codec flavor this class reads its node edge block with.
    ///
    /// Default is
    /// [`EdgeCodecFlavor::CoarseOnly`](crate::canonical_node::EdgeCodecFlavor::CoarseOnly)
    /// — the canon zero-fallback reading (each edge byte is a palette index). An
    /// implementor overrides this to let a class opt into residue or PQ fidelity.
    /// This is *selection only*: every flavor shares the SAME byte layout, so the
    /// choice never changes `NODE_ROW_STRIDE` (canon "registry-resolved via
    /// `classid → ClassView`", never a stride change).
    #[inline]
    fn edge_codec_flavor(&self, _class: ClassId) -> crate::canonical_node::EdgeCodecFlavor {
        crate::canonical_node::EdgeCodecFlavor::CoarseOnly
    }

    /// How this class's rail register is carved, per axis — the reading a
    /// renderer (or a tree-distance) uses to lift the node's rail path out of
    /// the row. Same registry-resolution pattern as
    /// [`edge_codec_flavor`](ClassView::edge_codec_flavor): the default is the
    /// canon zero-fallback (the key facet's interleaved `X:Y` pairs at
    /// `4..16`), and a bake that measured its way to a different carving —
    /// e.g. per-axis value slabs — overrides per class. Selection only: every
    /// carving reads within the existing row, never a stride change.
    ///
    /// Downstream, [`rail_geometry`](crate::rail_geometry) turns the resolved
    /// carving into a deterministic placement (`ring` from depth, `arc` from
    /// the slots) — the key prerendering the node, zero value decode, one
    /// resolved projection under every glove.
    #[inline]
    fn rail_carving(
        &self,
        _class: ClassId,
        axis: crate::rail_geometry::RailAxis,
    ) -> crate::rail_geometry::RailCarving {
        crate::rail_geometry::RailCarving::zero_fallback(axis)
    }

    /// How this class's 12-byte content-blind register is CARVED — which of the
    /// three `G·D = 12` groupings a consumer reads it under
    /// ([`CascadeShape`](crate::facet::CascadeShape): `G6D2` rails, `G4D3`
    /// triplets, `G3D4` quads).
    ///
    /// Same registry-resolution pattern as
    /// [`edge_codec_flavor`](ClassView::edge_codec_flavor) /
    /// [`rail_carving`](ClassView::rail_carving) /
    /// [`band_reading`](ClassView::band_reading): the default is the canon
    /// zero-fallback and a class overrides per classid. Selection only — every
    /// grouping reads the SAME 12 bytes, so the choice never moves a byte and
    /// never changes `NODE_ROW_STRIDE`.
    ///
    /// The zero-fallback is [`CascadeShape::G3D4`](crate::facet::CascadeShape::G3D4),
    /// which `CascadeShape`'s own doc already names "the canonical GUID shape"
    /// — Rails classes override to `G6D2`, other frameworks to `G4D3`, exactly
    /// as [`from_levels`](crate::facet::CascadeShape::from_levels) describes.
    ///
    /// # Why this accessor exists
    ///
    /// [`CascadeShape`](crate::facet::CascadeShape) has carried the full algebra
    /// (`groups`/`levels`/`group_of`/`level_of`/`index`) and the statement that
    /// the grouping is "class-conditioned: `classid` selects it from the
    /// inherited schema" since it was written — but nothing on `ClassView`
    /// RETURNED one, so every consumer had to supply the grouping itself and no
    /// consumer could verify the one it was handed. `lance-graph-java` minted a
    /// local `Carving` enum for exactly this reason and documented that it
    /// claimed no authority it could check. This method is that missing
    /// resolution: the class answers, and a consumer can now bind the answer to
    /// a population once instead of trusting a parameter.
    ///
    /// Note this is a DIFFERENT question from
    /// [`FacetSchema::of_classid`](crate::facet_schema::FacetSchema::of_classid),
    /// whose third reading is `Pair48` (`2 × 48-bit`) rather than the
    /// le-contract L6 quads — that resolver answers "which payload FORMAT",
    /// this one "which `G·D = 12` grouping".
    #[inline]
    fn cascade_shape(&self, _class: ClassId) -> crate::facet::CascadeShape {
        crate::facet::CascadeShape::G3D4
    }

    /// How this class's edge truth/spare bits are READ, per rail axis — the
    /// D-ACR-7 band-reading contract (`.claude/plans/dacr7-band-reading-contract-v1.md`,
    /// RATIFIED). Same registry-resolution pattern as
    /// [`edge_codec_flavor`](ClassView::edge_codec_flavor) /
    /// [`rail_carving`](ClassView::rail_carving): the default is the canon
    /// zero-fallback ([`BandReading::ZERO_FALLBACK`](crate::band_reading::BandReading::ZERO_FALLBACK)
    /// — `Trust` lens, band `Absent`, witness `None`), and a class that carries
    /// topology-lensed truth or a live reasoning band overrides per
    /// `(class, rail)`. Selection only: the reading never changes stored bytes
    /// (bits 59-63 on CausalEdge64; bytes [8]/[9] hi-2/lo-3 on CausalEdgeV3) —
    /// it declares how a consumer projects them.
    ///
    /// **Legacy (D-EPI-CANON-0):** bits 59..63 are owned by
    /// [`epistemic_reading`](ClassView::epistemic_reading); this split reading
    /// is a compatibility projection only.
    #[inline]
    fn band_reading(
        &self,
        _class: ClassId,
        _rail: crate::rail_geometry::RailAxis,
    ) -> crate::band_reading::BandReading {
        crate::band_reading::BandReading::ZERO_FALLBACK
    }

    /// The canonical declaration of bits 59..63 for `(class, rail)`: which
    /// `EpistemicState5` codebook generation the class's producers write
    /// (`D-EPI-CANON-0`). `None` = undeclared, and projection REFUSES — unlike
    /// the total [`band_reading`](ClassView::band_reading) lookup, there is no
    /// zero-fallback reading for a 5-bit code whose meaning is the declaration.
    /// Selection only; never changes stored bytes.
    #[inline]
    fn epistemic_reading(
        &self,
        _class: ClassId,
        _rail: crate::rail_geometry::RailAxis,
    ) -> Option<crate::epistemic_state5::Epi5Reading> {
        None
    }

    /// The epistemic lane layout this class declares
    /// ([`lane_codec`](crate::lane_codec)): lane width, code space, and where
    /// the value and presence bytes sit (absent = presence 0, value 0). The
    /// consumer fixes it at compile time as an
    /// [`EpiLaneClass::SPEC`](crate::lane_codec::EpiLaneClass::SPEC); this
    /// lookup names that constant for a classid. `None` = undeclared, and a
    /// writer REFUSES: a lane read under a guessed layout could take a
    /// negative 9-bit value for absent. Selection only; never changes
    /// stored bytes.
    #[inline]
    fn epi_lanes(&self, _class: ClassId) -> Option<crate::lane_codec::EpiLaneSpec> {
        None
    }

    /// Which value-slab schema preset this class materialises in
    /// [`NodeRow::value`](crate::canonical_node::NodeRow::value).
    ///
    /// **TEMPORARY (POC default, 2026-06-15):** returns
    /// [`ValueSchema::Full`](crate::canonical_node::ValueSchema::Full) — every
    /// *unconfigured* class (incl. the default `classid 0x0000_0000`) materialises
    /// the whole value slab so downstream consumers (tesseract-rs / woa-rs /
    /// medcare-rs / q2) can transcode against a fully-populated `NodeRow` POC.
    /// Specialisation is **opt-IN, not opt-out**: a consumer that needs to save
    /// memory mints a class that overrides this to a smaller preset (`Cognitive` /
    /// `Compressed` / `Bootstrap`); a consumer that needs denser/specialised data
    /// mints a *separate* class. Selection only: every preset carves within the
    /// reserved 480-byte value slab, so the choice never changes `NODE_ROW_STRIDE`
    /// (canon "registry-resolved via `classid → ClassView`", never a stride change)
    /// — flipping the default is layout-preserving and a one-line revert to
    /// `Bootstrap` (the canon zero-fallback) before merge. The type-level
    /// [`ValueSchema::default()`](crate::canonical_node::ValueSchema) stays
    /// `Bootstrap`, so the substrate zero-fallback semantics are untouched; only
    /// the class→schema *resolution* default is Full.
    #[inline]
    fn value_schema(&self, _class: ClassId) -> crate::canonical_node::ValueSchema {
        // TEMPORARY POC default — see doc above. Revert to `ValueSchema::Bootstrap`
        // (canon zero-fallback) before merge. No invention: `Full` activates the
        // already-existing, already-tested 9 ValueTenants (helix-48 / turbovec /
        // signed / fingerprint / …), it adds no new property.
        crate::canonical_node::ValueSchema::Full
    }

    /// The class's **recompute DAG** — the topological manifest of which fields
    /// recompute from which (the `emitted_by` + `depends_on` harvest), the Core
    /// home for computed-field dispatch (Odoo `@api.depends`, Excel formulas,
    /// chess-eval features; `probe-excel-compute-dag-v1`).
    ///
    /// Default `&[]` — the zero-fallback: an unconfigured class has no computed
    /// fields (mirrors `compute_dag`'s no-panic siblings). An implementor returns
    /// a generated `const &[ComputeEdge]`; the registry MUST validate it with
    /// [`compute_dag_is_acyclic`] at build (a cyclic DAG is rejected, never
    /// recomputed). Layout-preserving: resolution metadata above the SoA, stores
    /// nothing on the row, never a `NODE_ROW_STRIDE`/`ENVELOPE_LAYOUT_VERSION`
    /// change. The instance recompute that consumes this is gated per-cell by the
    /// cycle-aware `write_row` (`E-SOA-CYCLE-OWNERSHIP`).
    #[inline]
    fn compute_dag(&self, _class: ClassId) -> &[ComputeEdge] {
        &[]
    }

    /// The class's **default targets** — the field positions carrying a
    /// write-if-blank default (`this.Name ??= …`; the lazy-init
    /// `if (field == null) field = new …` idiom), in declaration order. The
    /// manifest [`execute_defaults`] consumes — same layering as
    /// [`compute_dag`](ClassView::compute_dag): resolution metadata above the
    /// SoA, stores nothing on the row.
    ///
    /// Default `&[]` — the zero-fallback: an unconfigured class has no
    /// defaulted fields. An implementor returns a generated `const &[u8]`;
    /// no build-time validation is needed (defaults are order-free and
    /// duplicate-safe — [`execute_defaults`] fires each position at most
    /// once). Phase rule: defaults run BEFORE the recompute DAG.
    #[inline]
    fn default_targets(&self, _class: ClassId) -> &[u8] {
        &[]
    }
}

/// One populated field to render — the late-resolved `label` + its `predicate` key.
/// Produced only for set bits (off-bits are skipped), so a template never branches
/// on presence (C2): it just iterates the rows it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderRow<'a> {
    /// The display label, resolved late from the OGIT cache (above the SoA).
    pub label: &'a str,
    /// The field's predicate IRI (the stable key behind the label).
    pub predicate: &'a str,
}

/// The **value-projected sibling of [`RenderRow`]** — one populated field paired
/// with the byte it reads from the node's V3 content-blind 12-byte facet payload.
///
/// Where [`RenderRow`] carries only the late-resolved `(label, predicate)` of a
/// present field, `ValueRow` additionally carries the raw facet byte at that field's
/// position. Position `i` binds to facet byte `i` per
/// `.claude/v3/soa_layout/le-contract.md` §3: the 12-byte payload is a **dumb byte
/// register**, and the ClassView picks the reading — the byte's meaning is never in
/// the byte, only in the class's field (`label` / `predicate`) at that position.
///
/// Presence-only C2 still holds: the [`FieldMask`] gates which rows *exist*, never
/// what a byte *means*. Produced only for [`facet_rows`](ClassView::facet_rows)
/// positions that are both mask-present and facet-backed (`< 12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueRow<'a> {
    /// The display label, resolved late from the OGIT cache (above the SoA).
    pub label: &'a str,
    /// The field's predicate IRI (the stable key behind the label).
    pub predicate: &'a str,
    /// The field position — binds to facet byte `position` (§3 dumb byte register).
    pub position: u8,
    /// The raw facet byte at `position` (agnostic; the class picks its reading).
    pub value: u8,
}

/// An iterator over a class's fields paired with their presence bit — the
/// projected view a render template consumes (off-bits are still yielded with
/// `present = false` so the template can `{% if present %}`-skip them).
pub struct ClassProjection<'a> {
    fields: &'a [FieldRef],
    mask: FieldMask,
    pos: usize,
}

impl<'a> Iterator for ClassProjection<'a> {
    /// `(field, present)` — `present` is the C2 presence bit, never a semantics bit.
    type Item = (&'a FieldRef, bool);

    fn next(&mut self) -> Option<Self::Item> {
        let f = self.fields.get(self.pos)?;
        let present = self.mask.has(self.pos as u8);
        self.pos += 1;
        Some((f, present))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::{DisplayTemplate, FieldRef};
    use std::collections::HashMap;

    /// A tiny in-contract ClassView fake — proves the trait is satisfiable and the
    /// meta-DTO projects above an agnostic (class, mask) input, no labels stored.
    ///
    /// `extra` + `parents` extend it for the value-projection + is_a-walk surface:
    /// `extra` holds field sets for classes other than the special-cased invoice
    /// (class 7); `parents` is the `subClassOf` taxonomy `resolve_render_class` walks.
    #[derive(Default)]
    struct FakeClasses {
        // class 7 = a 3-field shape ("invoice": amount, tax, partner)
        invoice: Vec<FieldRef>,
        // per-class field sets for non-7 classes (empty vec / absent = empty shape).
        extra: HashMap<ClassId, Vec<FieldRef>>,
        // is_a (subClassOf) edges: child -> parent.
        parents: HashMap<ClassId, ClassId>,
    }

    impl FakeClasses {
        fn new() -> Self {
            Self {
                invoice: vec![
                    FieldRef::new("amount_total", "Total"),
                    FieldRef::new("amount_tax", "Tax"),
                    FieldRef::new("partner_id", "Partner"),
                ],
                ..Default::default()
            }
        }

        /// Register a class's field set (test builder for the is_a / facet surface).
        fn with_class(mut self, class: ClassId, fields: Vec<FieldRef>) -> Self {
            self.extra.insert(class, fields);
            self
        }

        /// Register an `is_a` (subClassOf) edge `child -> parent`.
        fn with_isa(mut self, child: ClassId, parent: ClassId) -> Self {
            self.parents.insert(child, parent);
            self
        }
    }

    impl ClassView for FakeClasses {
        fn fields(&self, class: ClassId) -> &[FieldRef] {
            match class {
                7 => &self.invoice,
                c => self.extra.get(&c).map_or(&[], |v| v.as_slice()),
            }
        }
        fn template(&self, _class: ClassId) -> DisplayTemplate {
            DisplayTemplate::Detail
        }
        fn dolce_category_id(&self, _class: ClassId) -> u8 {
            0 // Endurant, resolved from the cache in the real impl
        }
        fn is_a_parent(&self, class: ClassId) -> Option<ClassId> {
            self.parents.get(&class).copied()
        }
    }

    /// A view that keeps no history answers no revision, even the one its
    /// current basis was built at: the current basis is never offered as
    /// historical (D-DT64-7 Decision J, item 5).
    #[test]
    fn historical_basis_defaults_to_none_even_when_the_current_basis_exists() {
        let c = FakeClasses {
            invoice: vec![FieldRef::new("urn:total", "Total")],
            ..Default::default()
        };
        assert_eq!(c.fields(7).len(), 1);
        for rev in [0, 1, 2, u32::MAX] {
            assert_eq!(c.fields_at(7, rev), None);
            assert_eq!(c.lens_fields_at(0x0007_F000, rev), None);
        }
    }

    // ── compute_dag (probe-excel-compute-dag-v1, Inc 0) ──────────────────────

    /// Default `compute_dag` is the zero-fallback empty manifest (no computed
    /// fields for an unconfigured class).
    #[test]
    fn compute_dag_default_is_empty() {
        let c = FakeClasses {
            invoice: vec![],
            ..Default::default()
        };
        assert!(c.compute_dag(7).is_empty());
        assert!(c.compute_dag(0).is_empty());
    }

    /// `const`-constructible manifest — the exact shape a generated
    /// `const DAG: &[ComputeEdge]` emits (a chain: f2 = g(f1), f1 = h(f0)).
    const SAMPLE_DAG: &[ComputeEdge] = &[
        ComputeEdge {
            target: 1,
            inputs: &[0],
        },
        ComputeEdge {
            target: 2,
            inputs: &[1],
        },
    ];

    #[test]
    fn compute_dag_acyclic_chain_passes() {
        assert!(
            compute_dag_is_acyclic(SAMPLE_DAG),
            "a dependency chain f0→f1→f2 is acyclic"
        );
        assert!(compute_dag_is_acyclic(&[]), "empty dag is acyclic");
        // a target reading a non-computed leaf is fine
        assert!(compute_dag_is_acyclic(&[ComputeEdge {
            target: 5,
            inputs: &[3, 4]
        }]));
    }

    #[test]
    fn compute_dag_cycle_is_rejected() {
        // f0 = g(f1), f1 = h(f0) — a 2-cycle, no topological order.
        let two_cycle = &[
            ComputeEdge {
                target: 0,
                inputs: &[1],
            },
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
        ];
        assert!(
            !compute_dag_is_acyclic(two_cycle),
            "a formula loop must be rejected at registry-build"
        );
        // self-loop f0 = g(f0)
        assert!(!compute_dag_is_acyclic(&[ComputeEdge {
            target: 0,
            inputs: &[0]
        }]));
        // 3-cycle f0→f1→f2→f0
        assert!(!compute_dag_is_acyclic(&[
            ComputeEdge {
                target: 1,
                inputs: &[0]
            },
            ComputeEdge {
                target: 2,
                inputs: &[1]
            },
            ComputeEdge {
                target: 0,
                inputs: &[2]
            },
        ]));
    }

    #[test]
    fn compute_dag_positions_past_63_take_part() {
        // Every u8 position is a field position: 64 is a target and 200 is a
        // leaf input, so 64 and 5 are both ordered (64's input 0 is a leaf).
        let edges = [
            ComputeEdge {
                target: 64,
                inputs: &[0],
            },
            ComputeEdge {
                target: 5,
                inputs: &[200],
            },
        ];
        assert!(compute_dag_is_acyclic(&edges));
        let mut order = compute_dag_topo_order(&edges).expect("acyclic");
        order.sort_unstable();
        assert_eq!(order, vec![5, 64]);
    }

    /// Both functions, one verdict: `Some(order)` exactly when acyclic.
    fn dag_verdict(edges: &[ComputeEdge]) -> Option<Vec<u8>> {
        let order = compute_dag_topo_order(edges);
        assert_eq!(compute_dag_is_acyclic(edges), order.is_some());
        order
    }

    /// Every target after each of its inputs that is itself a target.
    fn assert_topological(edges: &[ComputeEdge], order: &[u8]) {
        let at = |p: u8| order.iter().position(|&q| q == p);
        for e in edges {
            let t = at(e.target).expect("every target is ordered");
            for &i in e.inputs {
                if let Some(j) = at(i) {
                    assert!(j < t, "{i} must precede {} in {order:?}", e.target);
                }
            }
        }
        let mut targets: Vec<u8> = edges.iter().map(|e| e.target).collect();
        targets.sort_unstable();
        targets.dedup();
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, targets, "each target exactly once, no leaves");
    }

    #[test]
    fn compute_dag_cycle_crossing_63_64_is_rejected() {
        // 10 → 70 → 10: one end below the old 64-bit window, one above.
        let edges = [
            ComputeEdge {
                target: 10,
                inputs: &[70],
            },
            ComputeEdge {
                target: 70,
                inputs: &[10],
            },
        ];
        assert_eq!(dag_verdict(&edges), None);
        // The tightest crossing: 63 ↔ 64.
        let edges = [
            ComputeEdge {
                target: 63,
                inputs: &[64],
            },
            ComputeEdge {
                target: 64,
                inputs: &[63],
            },
        ];
        assert_eq!(dag_verdict(&edges), None);
    }

    #[test]
    fn compute_dag_cycle_entirely_above_63_is_rejected() {
        let edges = [
            ComputeEdge {
                target: 100,
                inputs: &[200],
            },
            ComputeEdge {
                target: 200,
                inputs: &[255],
            },
            ComputeEdge {
                target: 255,
                inputs: &[100],
            },
        ];
        assert_eq!(dag_verdict(&edges), None);
        // A self-loop at the last position.
        assert_eq!(
            dag_verdict(&[ComputeEdge {
                target: 255,
                inputs: &[255],
            }]),
            None
        );
        // A cycle in each of the four 64-bit words, beside an acyclic part.
        let edges = [
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
            ComputeEdge {
                target: 190,
                inputs: &[191],
            },
            ComputeEdge {
                target: 191,
                inputs: &[190],
            },
        ];
        assert_eq!(dag_verdict(&edges), None);
    }

    #[test]
    fn compute_dag_wide_dependencies_are_ordered() {
        // A chain that crosses every 64-bit word boundary, declared in an
        // order that puts each dependent before its input.
        let edges = [
            ComputeEdge {
                target: 5,
                inputs: &[70],
            },
            ComputeEdge {
                target: 70,
                inputs: &[130, 3],
            },
            ComputeEdge {
                target: 130,
                inputs: &[255],
            },
            ComputeEdge {
                target: 255,
                inputs: &[64, 63],
            },
            ComputeEdge {
                target: 64,
                inputs: &[0],
            },
        ];
        let order = dag_verdict(&edges).expect("acyclic");
        assert_topological(&edges, &order);
        assert_eq!(order, vec![64, 255, 130, 70, 5]);
    }

    #[test]
    fn compute_dag_covers_every_u8_position() {
        // 256 positions is the whole u8 range, so position 257 cannot be
        // written and nothing needs refusing: the last addressable position
        // (255) and the first (0) both take part. A chain through all 256
        // positions orders all 255 targets.
        static INPUTS: [[u8; 1]; 256] = {
            let mut a = [[0u8; 1]; 256];
            let mut i = 0;
            while i < 256 {
                a[i] = [i as u8];
                i += 1;
            }
            a
        };
        let edges: Vec<ComputeEdge> = (1..=255u8)
            .rev()
            .map(|t| ComputeEdge {
                target: t,
                inputs: &INPUTS[t as usize - 1],
            })
            .collect();
        let order = dag_verdict(&edges).expect("acyclic");
        assert_eq!(order, (1..=255u8).collect::<Vec<_>>());
        // Closing the chain from 255 back to 1 makes it cyclic.
        let mut closed = edges.clone();
        closed.push(ComputeEdge {
            target: 1,
            inputs: &INPUTS[255],
        });
        assert_eq!(dag_verdict(&closed), None);
    }

    #[test]
    fn compute_dag_topo_order_respects_dependencies() {
        // chain f0→f1→f2: f1 must come before f2; f0 is a leaf, not emitted.
        let order = compute_dag_topo_order(SAMPLE_DAG).expect("acyclic has an order");
        assert_eq!(
            order.len(),
            2,
            "two targets (f1, f2); f0 is a read-only leaf"
        );
        let pos1 = order.iter().position(|&t| t == 1).unwrap();
        let pos2 = order.iter().position(|&t| t == 2).unwrap();
        assert!(pos1 < pos2, "f1 recomputed before its dependent f2");
        // empty manifest → empty order, not None.
        assert_eq!(compute_dag_topo_order(&[]), Some(vec![]));
    }

    #[test]
    fn compute_dag_topo_order_none_on_cycle() {
        // a 2-cycle has no topological order — None, matching is_acyclic == false.
        let two_cycle = &[
            ComputeEdge {
                target: 0,
                inputs: &[1],
            },
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
        ];
        assert!(compute_dag_topo_order(two_cycle).is_none());
        assert!(!compute_dag_is_acyclic(two_cycle));
    }

    #[test]
    fn compute_dag_topo_order_diamond() {
        // f3 = g(f1, f2); f1 = h(f0); f2 = k(f0). f0 leaf. f1,f2 before f3.
        let diamond = &[
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
            ComputeEdge {
                target: 2,
                inputs: &[0],
            },
            ComputeEdge {
                target: 3,
                inputs: &[1, 2],
            },
        ];
        let order = compute_dag_topo_order(diamond).expect("acyclic");
        let p = |t: u8| order.iter().position(|&x| x == t).unwrap();
        assert!(
            p(1) < p(3) && p(2) < p(3),
            "both precedents before the join"
        );
        assert_eq!(order.len(), 3);
    }

    // ── screen-graph jump connector (navigates_to Klickweg) ──────────────────

    // ── execute_compute_dag (topological-order sequencing primitive) ─────────

    /// Chain f0→f1→f2 executes in dependency order and the consumer closure
    /// sees precedents already recomputed (value semantics stay consumer-side).
    #[test]
    fn execute_compute_dag_runs_targets_in_order() {
        let mut row = [10i32, 0, 0]; // f0 = leaf input
        let order = execute_compute_dag(SAMPLE_DAG, &mut row, |r, t| {
            match t {
                1 => r[1] = r[0] + 1, // f1 = f0 + 1
                2 => r[2] = r[1] * 2, // f2 = f1 * 2
                _ => unreachable!("leaves are never computed"),
            }
            Ok::<(), core::convert::Infallible>(())
        })
        .expect("acyclic dag executes");
        assert_eq!(order, compute_dag_topo_order(SAMPLE_DAG).unwrap());
        assert_eq!(row, [10, 11, 22], "each target saw its precedent's value");
    }

    /// A cyclic manifest is refused before any target runs.
    #[test]
    fn execute_compute_dag_refuses_cycle_untouched_store() {
        let two_cycle = &[
            ComputeEdge {
                target: 0,
                inputs: &[1],
            },
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
        ];
        let mut row = [1i32, 2];
        let err = execute_compute_dag(two_cycle, &mut row, |_, _| {
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap_err();
        assert_eq!(err, ExecuteComputeError::Cyclic);
        assert_eq!(row, [1, 2], "store untouched on cycle refusal");
    }

    /// A failing consumer closure aborts at the failing target: earlier
    /// targets stay written, later targets never run.
    #[test]
    fn execute_compute_dag_aborts_at_failing_target() {
        let mut row = [10i32, 0, 0];
        let err = execute_compute_dag(SAMPLE_DAG, &mut row, |r, t| match t {
            1 => {
                r[1] = r[0] + 1;
                Ok(())
            }
            _ => Err("boom"),
        })
        .unwrap_err();
        assert_eq!(
            err,
            ExecuteComputeError::Compute {
                target: 2,
                source: "boom"
            }
        );
        assert_eq!(row, [10, 11, 0], "f1 written, f2 aborted");
    }

    /// Empty manifest = empty order (zero-fallback: nothing to recompute).
    #[test]
    fn execute_compute_dag_empty_is_noop() {
        let mut row = [1i32];
        let order =
            execute_compute_dag(
                &[],
                &mut row,
                |_, _| Ok::<(), core::convert::Infallible>(()),
            )
            .unwrap();
        assert!(order.is_empty());
        assert_eq!(row, [1]);
    }

    // ── execute_defaults (presence-gated fire-if-absent primitive) ───────────

    /// An empty presence mask fires every target, in SLICE order (declaration
    /// order — defaults have no dependency order to reorder by).
    #[test]
    fn execute_defaults_fires_absent_targets_in_slice_order() {
        let mut row = [0i32; 8];
        let fired = execute_defaults(&[3, 1, 7], &WideFieldMask::EMPTY, &mut row, |r, t| {
            r[t as usize] = 100 + i32::from(t);
            Ok::<(), core::convert::Infallible>(())
        })
        .expect("defaults fire");
        assert_eq!(fired, vec![3, 1, 7], "slice order, not sorted");
        assert_eq!(row[3], 103);
        assert_eq!(row[1], 101);
        assert_eq!(row[7], 107);
    }

    /// A present field is skipped — a default never overwrites (the
    /// write-if-blank contract; the C# `if (field == null)` guard).
    #[test]
    fn execute_defaults_skips_present_targets() {
        let mut row = [0i32; 8];
        row[1] = 999; // already populated
        let present = WideFieldMask::from_positions(&[1]);
        let fired = execute_defaults(&[3, 1, 7], &present, &mut row, |r, t| {
            r[t as usize] = 100 + i32::from(t);
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap();
        assert_eq!(fired, vec![3, 7], "present target 1 not fired");
        assert_eq!(row[1], 999, "populated value untouched");
    }

    /// A failing default aborts at its target: earlier fired defaults stay
    /// written, later targets never run (matching execute_compute_dag).
    #[test]
    fn execute_defaults_abort_at_target_keeps_earlier_writes() {
        let mut row = [0i32; 8];
        let err = execute_defaults(
            &[3, 1, 7],
            &WideFieldMask::EMPTY,
            &mut row,
            |r, t| match t {
                3 => {
                    r[3] = 103;
                    Ok(())
                }
                _ => Err("boom"),
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ExecuteComputeError::Compute {
                target: 1,
                source: "boom"
            }
        );
        assert_eq!(row[3], 103, "earlier default stays written");
        assert_eq!(row[7], 0, "later target never ran");
    }

    /// Empty target manifest = nothing fired (zero-fallback, mirrors
    /// `compute_dag`'s empty default).
    #[test]
    fn execute_defaults_empty_targets_is_noop() {
        let mut row = [5i32];
        let fired = execute_defaults(&[], &WideFieldMask::EMPTY, &mut row, |_, _| {
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap();
        assert!(fired.is_empty());
        assert_eq!(row, [5]);
    }

    /// Positions past 64 fire natively — the presence gate is the WIDE mask,
    /// so there is no 64-field ceiling (the wide-mask lesson the
    /// screen-addressing charter's #205 correction paid for; every u8
    /// position is addressable).
    #[test]
    fn execute_defaults_fires_wide_positions_past_64() {
        let mut hits: Vec<u8> = Vec::new();
        let fired = execute_defaults(&[133, 200], &WideFieldMask::EMPTY, &mut hits, |h, t| {
            h.push(t);
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap();
        assert_eq!(fired, vec![133, 200], "wide positions fire");
        // ...and a wide presence bit skips exactly its position.
        let present = WideFieldMask::from_positions(&[133]);
        let fired = execute_defaults(&[133, 200], &present, &mut hits, |h, t| {
            h.push(t);
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap();
        assert_eq!(fired, vec![200], "wide present bit 133 skips");
    }

    /// A duplicate manifest entry fires at most once: after a default fires,
    /// the field IS populated — the second entry sees it present. (The C#
    /// GetOrCreateChartPanel quirk: create+init run only in the absent
    /// branch; a present panel is returned untouched.)
    #[test]
    fn execute_defaults_duplicate_target_fires_once() {
        let mut count = 0u32;
        let fired = execute_defaults(&[5, 5, 5], &WideFieldMask::EMPTY, &mut count, |c, _| {
            *c += 1;
            Ok::<(), core::convert::Infallible>(())
        })
        .unwrap();
        assert_eq!(fired, vec![5], "unique fire list");
        assert_eq!(count, 1, "closure ran exactly once");
    }

    /// Default `default_targets` is the zero-fallback empty manifest (no
    /// defaulted fields for an unconfigured class).
    #[test]
    fn default_targets_default_is_empty() {
        let c = FakeClasses {
            invoice: vec![],
            ..Default::default()
        };
        assert!(c.default_targets(7).is_empty());
        assert!(c.default_targets(0).is_empty());
    }

    #[test]
    fn nav_reachability_is_a_forward_closure() {
        // root(0) -> orders(1) -> lines(2);  root -> settings(3)
        let edges = &[
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
            ComputeEdge {
                target: 2,
                inputs: &[1],
            },
            ComputeEdge {
                target: 3,
                inputs: &[0],
            },
        ];
        let reached = screens_reachable_from(0, edges);
        assert!(reached.has(0) && reached.has(1) && reached.has(2) && reached.has(3));
        assert_eq!(reached.count(), 4);
        assert!(nav_is_fully_connected(
            0,
            edges,
            &WideFieldMask::from_positions(&[0, 1, 2, 3])
        ));
    }

    #[test]
    fn nav_cycle_does_not_reject_connectivity() {
        // A(0) -> B(1) -> A(0): ordinary back-navigation. compute_dag_is_acyclic
        // WOULD reject this; the jump connector must NOT — the whole point of the
        // reachability-vs-acyclicity split. Every screen is still reachable.
        let edges = &[
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
            ComputeEdge {
                target: 0,
                inputs: &[1],
            },
        ];
        assert!(!compute_dag_is_acyclic(edges), "the nav graph IS cyclic");
        let reached = screens_reachable_from(0, edges);
        assert!(reached.has(0) && reached.has(1));
        assert!(nav_is_fully_connected(
            0,
            edges,
            &WideFieldMask::from_positions(&[0, 1])
        ));
    }

    #[test]
    fn nav_orphan_screen_fails_connectivity() {
        // root(0) -> orders(1); settings(2) has NO click-path from root — a dead
        // lane. This is the dead-link/orphan the level-editor validator catches.
        let edges = &[ComputeEdge {
            target: 1,
            inputs: &[0],
        }];
        let reached = screens_reachable_from(0, edges);
        assert!(reached.has(0) && reached.has(1) && !reached.has(2));
        assert!(
            !nav_is_fully_connected(0, edges, &WideFieldMask::from_positions(&[0, 1, 2])),
            "orphan screen 2 must break connectivity"
        );
    }

    #[test]
    fn nav_dangling_click_fails_connectivity() {
        // screens {0,1} declared; edge 1->99 clicks to a screen that is NOT
        // served (a dead link). Every DECLARED screen is reachable, but the
        // reached set {0,1,99} != {0,1}, so the level is not fully connected.
        // (codex P2 on #670: the old `screens ⊆ reached` subset test passed this.)
        let edges = &[
            ComputeEdge {
                target: 1,
                inputs: &[0],
            },
            ComputeEdge {
                target: 99,
                inputs: &[1],
            },
        ];
        assert!(
            !nav_is_fully_connected(0, edges, &WideFieldMask::from_positions(&[0, 1])),
            "a click to an undeclared screen (99) must break connectivity"
        );
    }

    #[test]
    fn nav_unserved_root_fails_connectivity() {
        // root 0 is NOT among the declared screens {1}; you can't enter a level
        // whose entry screen isn't served. reached {0,1} != {1}.
        let edges = &[ComputeEdge {
            target: 1,
            inputs: &[0],
        }];
        assert!(
            !nav_is_fully_connected(0, edges, &WideFieldMask::from_positions(&[1])),
            "an unserved root must break connectivity"
        );
    }

    #[test]
    fn field_mask_is_presence_bits() {
        let m = FieldMask::from_positions(&[0, 2]); // amount + partner populated, tax absent
        assert!(m.has(0) && !m.has(1) && m.has(2));
        assert_eq!(m.count(), 2);
        assert!(!m.is_empty() && FieldMask::EMPTY.is_empty());
        assert_eq!(
            FieldMask::EMPTY.with(1).with(1),
            FieldMask::from_positions(&[1])
        );

        // Out-of-range positions are IGNORED, never folded onto a valid bit
        // (Codex P2 #441): position 64 must NOT alias to bit 0.
        assert_eq!(
            FieldMask::from_positions(&[64]),
            FieldMask::EMPTY,
            "position 64 must be ignored, not aliased to bit 0"
        );
        assert!(
            !FieldMask::EMPTY.with(64).has(0),
            "with(64) must not set bit 0"
        );
        assert!(
            !FieldMask::from_positions(&[0]).has(64),
            "has(64) must be false, not bit-0 aliased"
        );
        // In-range bit 0 unaffected by the out-of-range guard.
        assert!(FieldMask::from_positions(&[0, 64]).has(0));
        assert_eq!(
            FieldMask::from_positions(&[0, 64]).count(),
            1,
            "only the in-range bit 0 is set"
        );
    }

    #[test]
    fn field_mask_inherit_is_nondestructive_union() {
        // inherit = bitwise OR — a child IS-A its parent: it carries the parent's
        // present fields PLUS its own delta (focused cover, CodeRabbit #442).
        let parent = FieldMask::from_positions(&[0, 2]);
        let delta = FieldMask::from_positions(&[1, 2]); // bit 2 overlaps
        let child = parent.inherit(delta);
        assert_eq!(
            child,
            FieldMask(parent.0 | delta.0),
            "inherit is the bitwise union"
        );
        assert!(child.has(0) && child.has(1) && child.has(2));
        assert_eq!(
            child.count(),
            3,
            "the overlapping bit is not double-counted"
        );
        // EMPTY is the identity, both directions; the union is commutative.
        assert_eq!(parent.inherit(FieldMask::EMPTY), parent);
        assert_eq!(FieldMask::EMPTY.inherit(parent), parent);
        assert_eq!(parent.inherit(delta), delta.inherit(parent), "commutative");
        // FieldMask is Copy — neither operand is mutated by inherit.
        assert_eq!(parent, FieldMask::from_positions(&[0, 2]));
        assert_eq!(delta, FieldMask::from_positions(&[1, 2]));
    }

    #[test]
    fn meta_dto_projects_above_agnostic_class_mask() {
        let classes = FakeClasses::new();
        // The SoA supplied ONLY (class_id=7, mask) — no labels. The meta-DTO
        // resolves the labels from above.
        let mask = FieldMask::from_positions(&[0, 2]); // tax (pos 1) is off
        let projected: Vec<(&str, bool)> = classes
            .project(7, mask)
            .map(|(f, present)| (f.label.as_str(), present))
            .collect();
        assert_eq!(
            projected,
            vec![("Total", true), ("Tax", false), ("Partner", true)],
            "labels come from the cache above the SoA; presence comes from the mask"
        );
        // The render template skips off-bits: only present fields surface.
        let rendered: Vec<&str> = classes
            .project(7, mask)
            .filter(|(_, present)| *present)
            .map(|(f, _)| f.label.as_str())
            .collect();
        assert_eq!(rendered, vec!["Total", "Partner"], "off-bit (Tax) skipped");
    }

    #[test]
    fn field_label_resolves_late_from_class_not_row() {
        let classes = FakeClasses::new();
        assert_eq!(classes.field_label(7, 1), Some("Tax"));
        assert_eq!(classes.field_label(7, 9), None); // out of range
        assert_eq!(classes.field_count(7), 3);
        assert_eq!(classes.field_count(999), 0); // unknown class
    }

    #[test]
    fn render_rows_skips_off_bits_presence_only() {
        let classes = FakeClasses::new();
        // Tax (pos 1) is off → it must NOT produce a render row (C2: off-bits skipped).
        let rows = classes.render_rows(7, FieldMask::from_positions(&[0, 2]));
        assert_eq!(rows.len(), 2, "only the 2 populated fields render");
        assert_eq!(
            rows[0],
            RenderRow {
                label: "Total",
                predicate: "amount_total"
            }
        );
        assert_eq!(
            rows[1],
            RenderRow {
                label: "Partner",
                predicate: "partner_id"
            }
        );
        // Empty mask → zero rows (no template branch needed, just an empty iteration).
        assert!(classes.render_rows(7, FieldMask::EMPTY).is_empty());
        // Full mask → all 3 rows, in class order (the bit basis).
        let all = classes.render_rows(7, FieldMask::from_positions(&[0, 1, 2]));
        assert_eq!(
            all.iter().map(|r| r.label).collect::<Vec<_>>(),
            vec!["Total", "Tax", "Partner"]
        );
    }

    #[test]
    fn value_schema_default_is_full_temporary_poc() {
        // TEMPORARY (2026-06-15 POC): the blanket ClassView default materialises the
        // FULL value slab so consumers (tesseract-rs / woa-rs / medcare-rs / q2)
        // transcode against a populated NodeRow. Specialisation is opt-IN (override
        // to a smaller preset). When the POC phase ends, revert the default to
        // `ValueSchema::Bootstrap` AND this test together.
        use crate::canonical_node::{EdgeCodecFlavor, ValueSchema};
        let classes = FakeClasses::new();
        // The default class (classid 0x0000_0000) and any unconfigured class both
        // resolve to Full while the POC default is active.
        assert_eq!(classes.value_schema(0), ValueSchema::Full);
        assert_eq!(classes.value_schema(7), ValueSchema::Full);
        // The edge-codec axis is SEPARATE and untouched (still the CoarseOnly
        // zero-fallback) — only the value slab flipped to Full.
        assert_eq!(classes.edge_codec_flavor(0), EdgeCodecFlavor::CoarseOnly);

        // cascade_shape's zero-fallback is the canonical GUID grouping, and an
        // override is a real per-class answer rather than decoration.
        use crate::facet::{CascadeShape, CASCADE_UNITS};
        assert_eq!(classes.cascade_shape(0), CascadeShape::G3D4);
        // Whatever a class answers, the grouping must tile the SAME 12 units —
        // that is what makes it a reading rather than a re-encoding.
        for shape in CascadeShape::ROTATIONS {
            assert_eq!(
                shape.groups() as usize * shape.levels() as usize,
                CASCADE_UNITS
            );
        }
        // The TYPE-level default is unchanged: substrate zero-fallback stays Bootstrap.
        assert_eq!(ValueSchema::default(), ValueSchema::Bootstrap);
    }

    // ── facet value projection + is_a-walk (unified ClassView render) ────────────

    /// `facet_rows` binds field position `i` to facet byte `i`, skips mask-off
    /// positions, and skips value-slab positions `>= 12` (never folded onto byte
    /// `i & 11`). A 14-field class with a mix of present positions proves all three.
    #[test]
    fn facet_rows_binds_position_to_byte_skips_off_and_over_twelve() {
        // A 14-field class (positions 0..13) — 12 facet-backed + 2 value-slab.
        let big: Vec<FieldRef> = (0u8..14)
            .map(|n| FieldRef::new(format!("p{n}"), format!("L{n}")))
            .collect();
        let classes = FakeClasses::new().with_class(20, big);
        // facet byte i = 100 + i, so the byte carried is unambiguous per position.
        let facet: [u8; 12] = std::array::from_fn(|i| 100 + i as u8);
        // Present: 0 and 2 (facet-backed), 1 is OFF, 12 and 13 are value-slab (>=12).
        let mask = FieldMask::from_positions(&[0, 2, 12, 13]);
        let rows = classes.facet_rows(20, mask, &facet);
        // Only the two facet-backed present positions survive: 0 and 2.
        assert_eq!(
            rows.len(),
            2,
            "off-bit (1) and value-slab bits (12,13) skipped"
        );
        assert_eq!(
            rows[0],
            ValueRow {
                label: "L0",
                predicate: "p0",
                position: 0,
                value: 100
            }
        );
        assert_eq!(
            rows[1],
            ValueRow {
                label: "L2",
                predicate: "p2",
                position: 2,
                value: 102
            },
            "position 2 reads facet byte 2, not folded/aliased"
        );
        // Empty mask → zero rows.
        assert!(classes.facet_rows(20, FieldMask::EMPTY, &facet).is_empty());
        // A mask of ONLY value-slab positions (>=12) → zero facet rows.
        assert!(
            classes
                .facet_rows(20, FieldMask::from_positions(&[12, 13]), &facet)
                .is_empty(),
            "positions >= 12 are value-slab fields, out of facet scope"
        );
    }

    /// FULL mask on a 3-field class yields exactly 3 value rows, each carrying its
    /// own facet byte in class order (the bit basis).
    #[test]
    fn facet_rows_full_mask_three_field_class() {
        let classes = FakeClasses::new(); // class 7 = invoice (3 fields)
        let facet: [u8; 12] = std::array::from_fn(|i| (i as u8) * 3); // 0,3,6,9,...
        let rows = classes.facet_rows(7, FieldMask::FULL, &facet);
        assert_eq!(
            rows.len(),
            3,
            "all three invoice fields are facet-backed & present"
        );
        assert_eq!(
            rows.iter()
                .map(|r| (r.label, r.position, r.value))
                .collect::<Vec<_>>(),
            vec![("Total", 0, 0), ("Tax", 1, 3), ("Partner", 2, 6)],
        );
    }

    /// `resolve_render_class`: a child with an empty field set resolves UP the is_a
    /// chain to the nearest ancestor that HAS a card (the middle rung of the ladder).
    #[test]
    fn resolve_render_class_walks_is_a_to_ancestor_card() {
        // class 30 is empty; 30 is_a 7 (invoice, which has fields) → resolves to 7.
        let classes = FakeClasses::new().with_isa(30, 7);
        assert!(
            classes.fields(30).is_empty(),
            "child 30 has no bespoke card"
        );
        assert_eq!(
            classes.resolve_render_class(30),
            7,
            "empty child falls through to its is_a ancestor's card"
        );
        // A class that ALREADY has a card resolves to itself (top rung, no walk).
        assert_eq!(classes.resolve_render_class(7), 7);
    }

    /// `menu_address`: the radix-trie path lowered from the `is_a` rail,
    /// root-first — the runtime twin of the nav_digest `[menu-quad]` `loc=`.
    #[test]
    fn menu_address_walks_is_a_root_first() {
        // 30 is_a 20 is_a 7 → the menu address is [7, 20, 30] (root-first).
        let classes = FakeClasses::new().with_isa(30, 20).with_isa(20, 7);
        assert_eq!(
            classes.menu_address(30),
            vec![7, 20, 30],
            "the address is the is_a ancestor chain, broadest-first"
        );
        // A root class (no is_a parent) is its own single-element address.
        assert_eq!(classes.menu_address(7), vec![7]);
    }

    /// A `subClassOf` cycle terminates: the path is the bounded chain up to the
    /// first repeat, never an infinite loop (same guard as the render ladder).
    #[test]
    fn menu_address_cycle_terminates() {
        let classes = FakeClasses::new().with_isa(40, 41).with_isa(41, 40);
        let addr = classes.menu_address(40);
        // 40 → 41 → (41's parent is 40, already visited) stop: path = [41, 40].
        assert_eq!(addr, vec![41, 40], "cycle stops at the first repeat");
        // A self-loop likewise terminates with a single element.
        let selfloop = FakeClasses::new().with_isa(50, 50);
        assert_eq!(selfloop.menu_address(50), vec![50]);
    }

    /// An orphan (no is_a parent, no fields) resolves to ITSELF — the monotonic
    /// bottom rung: the caller renders the generic facet dump.
    #[test]
    fn resolve_render_class_orphan_returns_itself() {
        let classes = FakeClasses::new(); // no taxonomy edges for class 99
        assert!(classes.fields(99).is_empty());
        assert_eq!(
            classes.resolve_render_class(99),
            99,
            "no parent + no card → return original (generic facet dump signal)"
        );
    }

    /// A `subClassOf` cycle (A is_a B is_a A, both empty) terminates and returns the
    /// ORIGINAL class — the ladder never loops, never fails.
    #[test]
    fn resolve_render_class_cycle_terminates_at_original() {
        let classes = FakeClasses::new().with_isa(40, 41).with_isa(41, 40);
        assert!(classes.fields(40).is_empty() && classes.fields(41).is_empty());
        assert_eq!(
            classes.resolve_render_class(40),
            40,
            "a 2-cycle of empty classes returns the original, no infinite loop"
        );
        // A self-loop (A is_a A, empty) likewise returns the original.
        let selfloop = FakeClasses::new().with_isa(50, 50);
        assert_eq!(selfloop.resolve_render_class(50), 50);
    }

    /// A chain of 20 empty parents exceeds the 16-hop cap: the walk stops and returns
    /// the original class (depth cap respected, no panic).
    #[test]
    fn resolve_render_class_depth_cap_returns_original() {
        // 200 is_a 201 is_a ... is_a 220 — 21 empty classes, 20 edges, none carry a card.
        let mut classes = FakeClasses::new();
        for c in 200u16..220 {
            classes = classes.with_isa(c, c + 1);
        }
        assert_eq!(
            classes.resolve_render_class(200),
            200,
            "> 16 hops of empty ancestors → cap hit → return original (generic dump)"
        );
    }

    /// Regression canary: the additive facet-value / is_a surface must NOT perturb
    /// `render_rows` (C2 presence-only, late label/predicate resolution). The
    /// value-projected `facet_rows` surfaces the SAME present positions, plus bytes.
    #[test]
    fn render_rows_unchanged_by_facet_addition_regression_canary() {
        let classes = FakeClasses::new();
        let mask = FieldMask::from_positions(&[0, 2]); // Tax (pos 1) off
                                                       // render_rows: exact pre-existing shape (label + predicate, off-bit skipped).
        let rows = classes.render_rows(7, mask);
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            RenderRow {
                label: "Total",
                predicate: "amount_total"
            }
        );
        assert_eq!(
            rows[1],
            RenderRow {
                label: "Partner",
                predicate: "partner_id"
            }
        );
        // facet_rows is the value-projected sibling: same present set, same order.
        let facet: [u8; 12] = std::array::from_fn(|i| i as u8);
        let vrows = classes.facet_rows(7, mask, &facet);
        assert_eq!(
            vrows.iter().map(|r| r.label).collect::<Vec<_>>(),
            rows.iter().map(|r| r.label).collect::<Vec<_>>(),
            "facet_rows presents the identical present fields render_rows does"
        );
        assert_eq!(
            vrows.iter().map(|r| r.position).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(
            vrows.iter().map(|r| r.value).collect::<Vec<_>>(),
            vec![0, 2]
        );
    }

    // ── WideFieldMask widening (Ruling c, D-FIELDMASK-WIDENING) ───────────────
    // `FieldMask` above is UNTOUCHED by the widening — these tests prove (1)
    // every pre-existing u64 call shape still compiles/behaves identically,
    // and (2) the new sibling type covers the >64 case the old type cannot.

    /// (L-1 acceptance #1) Every existing `FieldMask` u64 constructor/method
    /// shape still compiles and round-trips exactly as before the widening
    /// landed — the non-footgun acceptance criterion, pinned directly.
    #[test]
    fn u64_constructors_unchanged() {
        // Tuple construction (the exact call shape OGAR's render crate uses).
        let m = FieldMask(0b101);
        assert!(m.has(0) && !m.has(1) && m.has(2));
        // The new `From<u64>` is ADDITIVE sugar, not a replacement: it agrees
        // with tuple construction bit-for-bit.
        assert_eq!(FieldMask::from(0b101u64), m);
        // EMPTY / FULL / MAX_FIELDS unchanged.
        assert_eq!(FieldMask::EMPTY, FieldMask(0));
        assert_eq!(FieldMask::FULL, FieldMask(u64::MAX));
        assert_eq!(FieldMask::MAX_FIELDS, 64);
        // `FieldMask` is still `Copy`: `m` is usable after being read into `n`
        // with no `.clone()` — if the widening had swapped `FieldMask`'s
        // internals for a `Box`-bearing enum, this would fail to compile.
        let n = m;
        assert_eq!(m, n);
        assert_eq!(m.count(), 2);
        // `with`/`from_positions`/out-of-range-ignored semantics unchanged.
        assert_eq!(FieldMask::EMPTY.with(0).with(2), m);
        assert_eq!(FieldMask::from_positions(&[0, 2]), m);
        assert!(!FieldMask::EMPTY.with(64).has(0), "with(64) still a no-op");
    }

    /// (L-1 acceptance #2) A 70-field mask sets and reads back position 65 —
    /// the exact case `FieldMask` cannot represent (SPEC-2 (i) pins the old
    /// type's silent drop at this same position).
    #[test]
    fn wide_class_positions_beyond_64_are_representable() {
        let mask = WideFieldMask::EMPTY.with(0).with(65);
        assert!(mask.has(0));
        assert!(
            mask.has(65),
            "position 65 must be representable, not dropped"
        );
        assert!(!mask.has(1) && !mask.has(64));
        assert_eq!(mask.count(), 2);
        assert!(mask.max_fields() >= 66);

        // A full 70-field class, built position-by-position, keeps every bit.
        let seventy = WideFieldMask::from_positions(&(0u8..70).collect::<Vec<_>>());
        for i in 0..70u8 {
            assert!(seventy.has(i), "position {i} must be present");
        }
        assert_eq!(seventy.count(), 70);
    }

    /// A mask that never crosses the 64 boundary stays in the zero-allocation
    /// `Small` repr — the "never allocates" half of the allocate-on-demand
    /// contract.
    #[test]
    fn small_mask_never_allocates() {
        let mask = WideFieldMask::from_positions(&[0, 5, 63]);
        assert!(
            matches!(mask.0, WideRepr::Small(_)),
            "a <= 64 mask must stay Small (zero heap), not promote to Wide"
        );
        assert_eq!(mask.max_fields(), FieldMask::MAX_FIELDS);

        // Crossing 64 promotes exactly once, and only then.
        let wide = mask.with(64);
        assert!(
            matches!(wide.0, WideRepr::Wide(_)),
            "setting position 64 must promote to Wide"
        );
    }

    /// `intersect`/`union` combine masks correctly regardless of which side
    /// (or both) has promoted to `Wide` — no bit is aliased or dropped across
    /// the tier boundary.
    #[test]
    fn intersect_union_across_tiers() {
        let small = WideFieldMask::from_positions(&[0, 2]); // stays Small
        let wide = WideFieldMask::from_positions(&[2, 70]); // promotes to Wide

        let inter = small.intersect(&wide);
        assert!(inter.has(2) && !inter.has(0) && !inter.has(70));
        assert_eq!(inter.count(), 1);

        let uni = small.union(&wide);
        assert!(uni.has(0) && uni.has(2) && uni.has(70));
        assert_eq!(uni.count(), 3);

        // Order independence (both folds are commutative).
        assert_eq!(small.intersect(&wide), wide.intersect(&small));
        assert_eq!(small.union(&wide), wide.union(&small));

        // Wide ∩/∪ Wide (both already promoted) also folds correctly.
        let wide2 = WideFieldMask::from_positions(&[70, 71]);
        let wide_inter = wide.intersect(&wide2);
        assert!(wide_inter.has(70) && !wide_inter.has(71) && !wide_inter.has(2));
    }

    /// `full_for(field_count)` is the wide-tier sibling of `FieldMask::FULL`:
    /// every position `< field_count` present, nothing at or beyond it.
    #[test]
    fn full_for_wide_class_emits_all() {
        // account.move-scale case: 109 fields, all present.
        let full = WideFieldMask::full_for(109);
        for i in 0..109u8 {
            assert!(
                full.has(i),
                "position {i} must be present under full_for(109)"
            );
        }
        assert!(
            !full.has(109),
            "field_count is exclusive of its own boundary"
        );
        assert_eq!(full.count(), 109);

        // A <= 64 field_count stays in the Small tier (agrees with
        // FieldMask::FULL's bit pattern when the class happens to be 64-wide).
        let full64 = WideFieldMask::full_for(64);
        assert!(matches!(full64.0, WideRepr::Small(bits) if bits == u64::MAX));
        assert_eq!(full64, WideFieldMask::from(u64::MAX));

        // 0 fields → EMPTY, not a panic.
        assert_eq!(WideFieldMask::full_for(0), WideFieldMask::EMPTY);
    }

    /// Promoting a `FieldMask` into `WideFieldMask` (e.g. a caller migrating a
    /// <=64 class onto the wide API) preserves every bit and stays `Small`.
    #[test]
    fn field_mask_promotes_into_wide_field_mask_losslessly() {
        let narrow = FieldMask::from_positions(&[1, 3, 60]);
        let promoted: WideFieldMask = narrow.into();
        assert!(matches!(promoted.0, WideRepr::Small(_)));
        for i in 0..64u8 {
            assert_eq!(promoted.has(i), narrow.has(i), "bit {i} must round-trip");
        }
    }

    /// (V-L P0 regression) `intersect`/`union` results whose high chunks
    /// collapse away (down to <= 64 populated positions, or fewer significant
    /// chunks than either input) must compare equal to — and hash identically
    /// with — the canonical `Small`/`Wide` mask built directly from the same
    /// position set. Before this fix, `zip_fold` always returned an
    /// un-normalized `Wide`, so e.g. `from_positions(&[2, 70]).intersect(&
    /// from_positions(&[2]))` was logically `{2}` but compared UNEQUAL to
    /// `from_positions(&[2])` and hashed differently — a footgun for any
    /// `HashSet`/`HashMap` keyed on `WideFieldMask` (RBAC folds, DTO dedup).
    #[test]
    fn intersect_result_collapsing_to_small_equals_canonical_and_hashes_identically() {
        use std::collections::hash_map::DefaultHasher;

        fn hash_of(m: &WideFieldMask) -> u64 {
            let mut h = DefaultHasher::new();
            m.hash(&mut h);
            h.finish()
        }

        // intersect: {2, 70} ∩ {2} = {2}, but the left side is Wide — the
        // fold must not leave a phantom high chunk behind.
        let wide = WideFieldMask::from_positions(&[2, 70]);
        let small = WideFieldMask::from_positions(&[2]);
        let inter = wide.intersect(&small);
        let canonical = WideFieldMask::from_positions(&[2]);

        assert!(matches!(inter.0, WideRepr::Small(_)), "collapsed intersect result must demote to Small, not stay a Wide value with an all-zero high chunk");
        assert_eq!(inter, canonical);
        assert_eq!(canonical, inter, "PartialEq must be symmetric");
        assert_eq!(hash_of(&inter), hash_of(&canonical));

        // union: also exercised, since it shares `zip_fold`.
        let a = WideFieldMask::from_positions(&[70]);
        let b = WideFieldMask::from_positions(&[70]);
        // Force the fold path (both sides already Wide) rather than the
        // Small/Small fast path in `union`.
        let uni = a.union(&b);
        let canonical_uni = WideFieldMask::from_positions(&[70]);
        assert_eq!(uni, canonical_uni);
        assert_eq!(hash_of(&uni), hash_of(&canonical_uni));

        // Wide-vs-Wide with different underlying chunk-vector *lengths* that
        // denote the same field set: {2, 70} built directly (2 chunks) vs a
        // 3-chunk Wide value ({2, 70, 200} minus {200}) that collapses back
        // down to the same 2 significant chunks.
        let direct_two_chunks = WideFieldMask::from_positions(&[2, 70]);
        let three_chunk_source = WideFieldMask::from_positions(&[2, 70, 200]);
        let only_200 = WideFieldMask::from_positions(&[200]);
        // {2, 70, 200} minus {200}, expressed as intersect-with-complement via
        // union/xor-free construction: intersect against the union of the
        // low two chunks' full range plus nothing at chunk 3, i.e. simply
        // intersect the 3-chunk value against a mask that has {2, 70} set
        // (which itself is 2 chunks) — this drives zip_fold's `len =
        // a.len().max(b.len())` down from 4 chunks (chunk index 3 for
        // position 200) to the 2 significant chunks that remain non-zero.
        let three_chunk_minus_200 = three_chunk_source.intersect(&direct_two_chunks);
        assert!(!only_200.is_empty()); // sanity: 200 really set a bit somewhere
        assert_eq!(three_chunk_minus_200, direct_two_chunks);
        assert_eq!(hash_of(&three_chunk_minus_200), hash_of(&direct_two_chunks));
    }

    // ── from_universe_present minter (Q6, odoo-rs view_mask relocation) ──────

    /// A universe of 257 fields exceeds the `u8`-position cap — refused loudly,
    /// mirroring odoo-rs's `mint_wide_mask` cap error.
    #[test]
    fn from_universe_present_rejects_universe_over_256() {
        let universe: Vec<String> = (0..257).map(|i| format!("f{i:03}")).collect();
        let universe_refs: Vec<&str> = universe.iter().map(String::as_str).collect();
        let err = WideFieldMask::from_universe_present(&universe_refs, &[]).unwrap_err();
        assert_eq!(err, WideMaskCapError::UniverseExceedsSocCap { fields: 257 });
    }

    /// Membership agrees with the raw `from_positions` construction on a mixed
    /// 70-field universe — mirrors `wide_mask_agrees_with_mask_words` in
    /// odoo-rs's `view_mask.rs`.
    #[test]
    fn from_universe_present_agrees_with_from_positions() {
        let universe: Vec<String> = (0..70).map(|i| format!("f{i:02}")).collect();
        let universe_refs: Vec<&str> = universe.iter().map(String::as_str).collect();
        let present = ["f00", "f63", "f69"];

        let minted = WideFieldMask::from_universe_present(&universe_refs, &present)
            .expect("universe within cap");
        let direct = WideFieldMask::from_positions(&[0, 63, 69]);

        assert_eq!(minted, direct);
        assert_eq!(minted.count(), 3);
        for i in 0..universe.len() as u8 {
            assert_eq!(minted.has(i), direct.has(i));
        }
    }

    // ── D-MAR-1 gates (mask-algebra-revision-read-v1 §3) ────────────────────
    // Each identity gate carries its anti-half: G1 alone is satisfied by
    // `difference ≡ EMPTY` and G2 alone by `is_subset_of ≡ true`, so the
    // pairs are what make the gates falsifiable.

    /// G1 + G1-anti: `a \ b` shares nothing with `b`, and for a chosen
    /// `a ⊄ b` the difference is non-empty.
    #[test]
    fn g1_fieldmask_difference_disjoint_from_subtrahend() {
        let pairs = [
            (FieldMask(0b1011), FieldMask(0b0110)),
            (FieldMask(0), FieldMask(u64::MAX)),
            (FieldMask(u64::MAX), FieldMask(0b1)),
            (FieldMask(0xAAAA_5555), FieldMask(0xAAAA_5555)),
        ];
        for (a, b) in pairs {
            assert!(a.difference(b).intersect(b).is_empty());
        }
        // G1-anti: a ⊄ b ⇒ difference non-empty (kills difference ≡ EMPTY).
        let a = FieldMask(0b1011);
        let b = FieldMask(0b0110);
        assert!(!a.difference(b).is_empty());
        assert_eq!(a.difference(b), FieldMask(0b1001));
    }

    /// G2 + G2-anti: everything is a subset of its own union, and a chosen
    /// pair is NOT in subset relation (kills is_subset_of ≡ true).
    #[test]
    fn g2_fieldmask_subset_of_own_union_and_not_vacuous() {
        let pairs = [
            (FieldMask(0b1011), FieldMask(0b0110)),
            (FieldMask(0), FieldMask(0)),
            (FieldMask(u64::MAX), FieldMask(0)),
        ];
        for (a, b) in pairs {
            assert!(a.is_subset_of(a.union(b)));
        }
        assert!(FieldMask(0b1011).is_subset_of(FieldMask(0b1111)));
        // G2-anti
        assert!(!FieldMask(0b1011).is_subset_of(FieldMask(0b0110)));
        assert!(!FieldMask(u64::MAX).is_subset_of(FieldMask(u64::MAX >> 1)));
    }

    /// G3: the G1/G2 identities on the wide tier, including Small×Wide
    /// cross-width pairs in BOTH argument orders (the missing-chunk reads:
    /// `a & !0 = a` on the high side of a Small subtrahend, `0 & !b = 0` on
    /// the high side of a Small minuend).
    #[test]
    fn g3_widefieldmask_difference_subset_cross_width() {
        let small = WideFieldMask::from_positions(&[1, 3, 40]);
        let wide = WideFieldMask::from_positions(&[3, 70, 130]);

        // Wide \ Small keeps the high bits Small cannot address…
        let d_ws = wide.difference(&small);
        assert!(d_ws.has(70) && d_ws.has(130) && !d_ws.has(3));
        // …and Small \ Wide never grows past Small's width.
        let d_sw = small.difference(&wide);
        assert!(d_sw.has(1) && d_sw.has(40) && !d_sw.has(3) && !d_sw.has(70));

        // G1 identity, both orders + wide×wide.
        let wide2 = WideFieldMask::from_positions(&[70, 200]);
        for (a, b) in [(&wide, &small), (&small, &wide), (&wide, &wide2)] {
            assert!(a.difference(b).intersect(b).is_empty());
        }
        // G2 identity + anti, cross-width both orders.
        assert!(small.is_subset_of(&small.union(&wide)));
        assert!(wide.is_subset_of(&wide.union(&small)));
        assert!(!wide.is_subset_of(&small)); // high bits cannot fit
        assert!(!small.is_subset_of(&wide)); // 1 and 40 are missing
                                             // Subset across tiers where it genuinely holds.
        let low_only = WideFieldMask::from_positions(&[3]);
        assert!(low_only.is_subset_of(&wide));
        assert!(low_only.is_subset_of(&small));
    }

    /// G4: a Wide operand whose difference falls entirely below bit 64
    /// compares equal to AND hashes identically with the Small equivalent
    /// (the canonical-form `PartialEq`/`Hash` contract, V-L P0).
    #[test]
    fn g4_widefieldmask_difference_normalizes_to_small() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let wide = WideFieldMask::from_positions(&[2, 5, 100]);
        let high = WideFieldMask::from_positions(&[100, 101]);
        // (2,5,100) \ (100,101) = (2,5): everything above bit 64 vanishes.
        let d = wide.difference(&high);
        let small = WideFieldMask::from_positions(&[2, 5]);
        assert_eq!(d, small);
        // The representation itself must demote, not merely compare equal:
        // canonical PartialEq/Hash are representation-independent (V-L P0),
        // so equality alone CANNOT fail under a trim/demote bypass — measured
        // 2026-08-30 (the plan's stated G4 disable-run was unfalsifiable as
        // written). `max_fields()` is the observable that can.
        assert_eq!(d.max_fields(), 64);
        let hash = |m: &WideFieldMask| {
            let mut h = DefaultHasher::new();
            m.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash(&d), hash(&small));
        // And the demoted result keeps behaving: subset + emptiness reads.
        assert!(d.is_subset_of(&wide));
        assert!(wide.difference(&wide).is_empty());
    }

    // ── WideFieldMask in-place algebra + word view falsifiers (PR2, 2026-09-13) ──

    /// FAILS IF: any in-place fold computes something other than its
    /// allocating twin — e.g. `intersect_with` doing `|=`, or the `Wide`
    /// arm missing a chunk. Covers all three tier pairings (Small/Small,
    /// Small/Wide, Wide/Wide) with a genuine position >= 64 so the Wide
    /// arm is actually exercised, not merely reachable.
    #[test]
    fn intersect_with_matches_the_allocating_form_across_tiers() {
        let cases: [(WideFieldMask, WideFieldMask); 3] = [
            (
                WideFieldMask::from_positions(&[1, 3, 5]),
                WideFieldMask::from_positions(&[3, 5, 7]),
            ),
            (
                WideFieldMask::from_positions(&[1, 3, 5]),
                WideFieldMask::from_positions(&[3, 133]),
            ),
            (
                WideFieldMask::from_positions(&[3, 70, 133]),
                WideFieldMask::from_positions(&[3, 70, 200]),
            ),
        ];
        for (a, b) in cases {
            let mut r = a.clone();
            r.intersect_with(&b);
            assert_eq!(r, a.intersect(&b), "intersect_with vs intersect");
            assert_ne!(r, a, "intersect_with must actually remove something here");
        }
    }

    /// FAILS IF: `union_with` computes something other than `union` on any
    /// tier pairing. See `intersect_with_matches_the_allocating_form_across_tiers`
    /// for the case shape.
    #[test]
    fn union_with_matches_the_allocating_form_across_tiers() {
        let cases: [(WideFieldMask, WideFieldMask); 4] = [
            (
                WideFieldMask::from_positions(&[1, 3]),
                WideFieldMask::from_positions(&[3, 7]),
            ),
            (
                WideFieldMask::from_positions(&[1, 3]),
                WideFieldMask::from_positions(&[3, 133]),
            ),
            (
                WideFieldMask::from_positions(&[3, 70]),
                WideFieldMask::from_positions(&[3, 133, 200]),
            ),
            // self WIDER than other: the only pairing that reaches the
            // in-place Wide arm (every other case routes to GROW or the
            // Small arm) — measured absent from the first three by branch
            // instrumentation in the PR2 council; without it a corrupted
            // in-place Wide arm shipped green.
            (
                WideFieldMask::from_positions(&[3, 133]),
                WideFieldMask::from_positions(&[7, 70]),
            ),
        ];
        for (a, b) in cases {
            let mut r = a.clone();
            r.union_with(&b);
            assert_eq!(r, a.union(&b), "union_with vs union");
            assert_ne!(r, a, "union_with must actually add something here");
        }
    }

    /// FAILS IF: two `==`-equal masks present different `canonical_words()`
    /// (the trim stops at the wrong chunk), or `canonical_words()` silently
    /// becomes `words()` — the fixture is built so the raw widths DIFFER
    /// (3 vs 1 chunks) while the values are equal, which is exactly the pair
    /// `ndarray::simd::mask_and`'s length assert would reject on `words()`.
    #[test]
    fn equal_masks_present_equal_canonical_words_even_when_raw_widths_differ() {
        let mut a = WideFieldMask::from_positions(&[3, 133]);
        a.difference_with(&WideFieldMask::from_positions(&[133])); // stays Wide, 3 chunks
        let b = WideFieldMask::from_positions(&[3]); // Small, 1 chunk
        assert_eq!(a, b, "fixture: the values are equal");
        assert_ne!(
            a.words().len(),
            b.words().len(),
            "fixture: the raw widths differ"
        );
        assert_eq!(a.canonical_words(), b.canonical_words());
        assert_eq!(a.canonical_words(), &[8u64][..]);
        // and the empty mask is never a zero-length slice
        assert_eq!(
            WideFieldMask::from_positions(&[]).canonical_words().len(),
            1
        );
    }

    /// FAILS IF: `difference_with` computes something other than
    /// `difference` on any tier pairing.
    #[test]
    fn difference_with_matches_the_allocating_form_across_tiers() {
        let cases: [(WideFieldMask, WideFieldMask); 3] = [
            (
                WideFieldMask::from_positions(&[1, 3, 5]),
                WideFieldMask::from_positions(&[3]),
            ),
            (
                WideFieldMask::from_positions(&[1, 3, 133]),
                WideFieldMask::from_positions(&[3]),
            ),
            (
                WideFieldMask::from_positions(&[3, 70, 133]),
                WideFieldMask::from_positions(&[70, 200]),
            ),
        ];
        for (a, b) in cases {
            let mut r = a.clone();
            r.difference_with(&b);
            assert_eq!(r, a.difference(&b), "difference_with vs difference");
            assert_ne!(r, a, "difference_with must actually remove something here");
        }
    }

    /// `intersect_with`/`difference_with` can only ever REMOVE bits from
    /// `self`, so a `Small` self must stay `Small` no matter how wide
    /// `other` is — a claim about the REPRESENTATION, not just the value,
    /// so `max_fields()` (not `==`) is the observable that can catch a
    /// stray promotion (same precedent as
    /// `g4_widefieldmask_difference_normalizes_to_small`'s own comment: an
    /// equality check alone cannot fail under a demote/promote bypass,
    /// because `PartialEq` is representation-independent by design).
    /// FAILS IF: either op unconditionally matched on `other`'s tier and
    /// grew `self` to match it instead of just reading `other`'s bits.
    #[test]
    fn intersect_with_and_difference_with_never_promote_a_small_self() {
        let wide_other = WideFieldMask::from_positions(&[3, 70, 200]);

        let mut i = WideFieldMask::from_positions(&[1, 3]);
        assert_eq!(i.max_fields(), 64, "fixture must start Small");
        i.intersect_with(&wide_other);
        assert_eq!(i.max_fields(), 64, "intersect_with promoted a Small self");
        assert_eq!(i, WideFieldMask::from_positions(&[3]));

        let mut d = WideFieldMask::from_positions(&[1, 3]);
        d.difference_with(&wide_other);
        assert_eq!(d.max_fields(), 64, "difference_with promoted a Small self");
        assert_eq!(d, WideFieldMask::from_positions(&[1]));
    }

    /// `union_with`'s own doc comment claims it allocates in EXACTLY one
    /// case: `other` carries a chunk `self` has no room for. Two-sided:
    /// (a) a genuinely wider `other` DOES force growth; (b) an `other`
    /// that is `Wide` in REPRESENTATION but whose chunks past `self`'s
    /// width are all zero must NOT force growth. `padded` is built with
    /// `difference_with` (an in-place form, which — unlike the allocating
    /// `difference` — does NOT trim/demote) so it is genuinely `Wide` with
    /// an all-zero high chunk, not merely equal in value to a `Small` mask.
    /// FAILS IF: the growth check keys off `other`'s tier alone (e.g.
    /// `matches!(other.0, WideRepr::Wide(_))`) rather than its actual
    /// high-chunk content, which would grow `self` in case (b) too.
    #[test]
    fn union_with_grows_only_when_a_high_chunk_is_actually_needed() {
        // (a) other genuinely needs bit 133 — self must grow to reach it.
        let mut grows = WideFieldMask::from_positions(&[1, 3]);
        assert_eq!(grows.max_fields(), 64);
        let needs_room = WideFieldMask::from_positions(&[3, 133]);
        grows.union_with(&needs_room);
        assert!(
            grows.max_fields() > 64,
            "union_with should have promoted self to reach bit 133"
        );
        assert_eq!(grows, WideFieldMask::from_positions(&[1, 3, 133]));

        // (b) `padded` is Wide in representation but every chunk past
        // self's own width is zero — union_with must not pay for room it
        // will never use.
        let mut padded = WideFieldMask::from_positions(&[3, 130]);
        assert!(
            padded.max_fields() > 64,
            "fixture setup: padded must start Wide"
        );
        padded.difference_with(&WideFieldMask::from_positions(&[130]));
        assert!(
            padded.max_fields() > 64,
            "fixture setup: difference_with must NOT demote padded back to Small \
             (it does not normalize) — otherwise this test cannot tell case (b) \
             apart from case (a)"
        );
        assert_eq!(
            padded,
            WideFieldMask::from_positions(&[3]),
            "fixture setup: padded's VALUE must equal {{3}} even though its \
             representation is still Wide"
        );

        let mut stays_small = WideFieldMask::from_positions(&[1, 3]);
        stays_small.union_with(&padded);
        assert_eq!(
            stays_small.max_fields(),
            64,
            "union_with should not have promoted self — padded's high chunks are zero"
        );
        assert_eq!(stays_small, WideFieldMask::from_positions(&[1, 3]));
    }

    /// `words()`/`words_mut()` are a borrow, not a copy. FAILS IF:
    /// `words_mut()` returns a stale copy (an external write vanishes) or
    /// the wrong chunk (a write to a high chunk lands on the wrong bit
    /// range, or `words()` under-reports the Wide chunk count).
    #[test]
    fn words_and_words_mut_expose_the_real_backing_chunks() {
        // Small tier: one-element view of the packed u64.
        let mut small = WideFieldMask::from_positions(&[2]);
        assert_eq!(small.words(), &[0b100]);
        small.words_mut()[0] |= 1 << 5;
        assert!(
            small.has(5),
            "an external write through words_mut() must be visible via has()"
        );
        assert_eq!(small.count(), 2);

        // Wide tier: `words()` must report every chunk, and a write to a
        // HIGH chunk (not chunk 0) must land at the right position.
        let mut wide = WideFieldMask::from_positions(&[3, 133]);
        assert_eq!(wide.words().len(), 3, "133 / 64 == 2, so 3 chunks");
        assert!(wide.has(133));
        wide.words_mut()[1] |= 1 << 10; // chunk 1, bit 10 -> position 64+10=74
        assert!(
            wide.has(74),
            "an external write to a high chunk must be visible via has()"
        );
        assert!(
            wide.has(3) && wide.has(133),
            "the write must not disturb existing bits"
        );
    }

    /// D-DT64-XB-1: a branch keeps the concept half, carries the branch number
    /// in the high byte of the right half, and round-trips to its base.
    #[test]
    fn a_branch_round_trips_to_its_base_and_never_reads_as_an_app() {
        use crate::ogar_codebook::{classid_app_prefix, classid_concept, AppPrefix};
        let base = 0x0202_0002u32;
        for b in BRANCH_FIRST..=BRANCH_LAST {
            let br = branch_classid(base, b).expect("in range");
            assert_eq!(classid_concept(br), classid_concept(base));
            assert_eq!(classid_branch(br), Some((b, base)));
            assert!(is_branch_lens(br));
            assert!(!is_behaviour_lens(br));
            // An old caller handed a branch refuses rather than misreads.
            assert_eq!(AppPrefix::from_prefix(classid_app_prefix(br)), None);
        }
        // The base itself is not a branch, and neither is a behaviour lens.
        assert_eq!(classid_branch(base), None);
        assert!(!is_branch_lens(base));
        for lens in [0x0202_F801u32, 0xFFFF_F000, 0x0202_FFFF, 0x0202_F001] {
            assert!(is_behaviour_lens(lens));
            assert_eq!(classid_branch(lens), None, "{lens:#010x}");
            assert!(!is_branch_lens(lens));
        }
    }

    /// D-DT64-XB-1: out-of-range numbers and non-base classes are refused.
    #[test]
    fn a_branch_is_refused_outside_its_range_and_off_a_non_base() {
        let base = 0x0202_0002u32;
        assert_eq!(branch_classid(base, 0x00), None);
        assert_eq!(branch_classid(base, 0xF0), None);
        assert_eq!(branch_classid(base, 0xFF), None);
        assert_eq!(branch_classid(base, BRANCH_FIRST), Some(0x0202_0102));
        assert_eq!(branch_classid(base, BRANCH_LAST), Some(0x0202_EF02));
        let br = branch_classid(base, 3).unwrap();
        assert_eq!(branch_classid(br, 1), None, "a branch has no branches");
        assert_eq!(
            branch_classid(0x0202_F801, 1),
            None,
            "a lens has no branches"
        );
        // The retained V3 identities are not branches, and no base mints them.
        use crate::canonical_node::NodeGuid;
        assert_eq!(NodeGuid::CLASSID_FMA_V3, 0x0A01_1000);
        assert_eq!(classid_branch(NodeGuid::CLASSID_FMA_V3), None);
        assert!(!is_branch_lens(NodeGuid::CLASSID_FMA_V3));
        assert_eq!(branch_classid(0x0A01_0000, 0x10), None);
        assert_eq!(branch_classid(0x0A01_0002, 0x10), Some(0x0A01_1002));
        // A pre-flip stored id (app prefix in the canon half, concept on the
        // right) never reads as a branch, and is never a base.
        for legacy in [0x0002_0202u32, 0x0001_0102, 0x1000_0A01, 0x0000_0901] {
            assert_eq!(classid_branch(legacy), None, "{legacy:#010x}");
            assert_eq!(branch_classid(legacy, 1), None, "{legacy:#010x}");
        }
        // A base that does not read canon-high would mint a branch that
        // never classifies back: refused at the mint.
        for base in [0x0005_0002u32, 0x1000_0002] {
            assert_eq!(branch_classid(base, 1), None, "{base:#010x}");
        }
        // The reserved 0x00A0 prefix still fits one byte.
        assert_eq!(
            classid_branch(branch_classid(0x0202_00A0, 7).unwrap()),
            Some((7, 0x0202_00A0))
        );
    }
}
