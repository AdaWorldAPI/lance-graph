//! The eight-stage maturation code of CE64 bits 50..52 (WIRE-50 A).
//!
//! Pyramid order: `7` Astonishment (Staunen) at the top, `0` Wisdom, the
//! generative anchor, at the base. Three bits hold eight stages and nothing
//! else, so "not on the ladder" cannot live in the field: the bits encode a
//! stage **only where the maturation field's presence plane is set**
//! (PRESENCE STRIDE, the plane handed beside the lane by
//! `LaneBinding::borrow_all_present`, decision 2026-12-18). A raw zero is
//! never admitted Wisdom, and an edge with no presence bit keeps the older
//! per-plane plasticity reading of the same bits ([`crate::PlasticityState`]),
//! so no existing edge changes meaning.
//!
//! Read with [`CausalEdge64::maturation`](crate::CausalEdge64::maturation),
//! write with [`CausalEdge64::with_maturation`](crate::CausalEdge64::with_maturation).

/// One stage of a discovery's maturation. The discriminant IS the 3-bit code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Maturation3 {
    /// Consolidated explanation, demonstrably reusable as an anchor.
    Wisdom = 0,
    /// The validated explanation produced an inference in another context.
    Integration = 1,
    /// The mechanism passed a discriminating test.
    Falsification = 2,
    /// An explanatory mechanism exists and can be tested.
    Mechanism = 3,
    /// Candidate bridges identified.
    Candidates = 4,
    /// Missing link localized and bookmarked.
    DogEar = 5,
    /// The discrepancy is independently substantiated.
    Anomaly = 6,
    /// A new expectation violation (Staunen).
    Astonishment = 7,
}

impl Maturation3 {
    /// All eight stages in code order, `ALL[c] as u8 == c`.
    pub const ALL: [Maturation3; 8] = [
        Maturation3::Wisdom,
        Maturation3::Integration,
        Maturation3::Falsification,
        Maturation3::Mechanism,
        Maturation3::Candidates,
        Maturation3::DogEar,
        Maturation3::Anomaly,
        Maturation3::Astonishment,
    ];

    /// The stage a 3-bit code names. Only the low three bits are read.
    #[inline]
    #[must_use]
    pub const fn from_code(c: u8) -> Self {
        Self::ALL[(c & 0b111) as usize]
    }

    /// The 3-bit code.
    #[inline]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}
