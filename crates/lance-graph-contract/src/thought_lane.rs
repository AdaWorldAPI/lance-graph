//! The thought lane: the one meaning of CE64 bits 53..58 (W).
//!
//! W names the thought-git lane a state belongs to. Lane 0 is main, the
//! givens (thought-git's W0, the persisted state every thought branches
//! from); lanes 1..=63 are the live thoughts of `lance-graph-thought-git`'s
//! slot pool. Every thought owns one causal edge, and that edge's six W bits
//! hold its lane. Nothing else is written there: not a position, a rank, a
//! neighbour slot or a table index.
//!
//! The bits name a lane and point nowhere. Which thought the lane branched
//! from (the W1 -> W2 -> W3 breadcrumb) is not stored in the edge; the slot
//! pool keeps it (`SlotPool::lineage`). A slot's generation, which tells a
//! reused lane from the thought that lived there before, is not in the edge
//! either.
//!
//! `causal-edge` stays dependency-free, so its `with_w_slot` takes a raw
//! `u8`; producers pass [`ThoughtLane::index`] there. `lance-graph-thought-git`
//! pins both widths against this type in its tests.

/// Lanes a 6-bit W field can name: main plus the live thoughts.
pub const LANES: usize = 64;

/// Live thought lanes (1..=63). Lane 0 is main.
pub const LIVE: usize = LANES - 1;

/// A thought-git lane, 0..=63. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ThoughtLane(u8);

impl ThoughtLane {
    /// Lane 0: main, the givens.
    pub const MAIN: Self = Self(0);

    /// The lane `w`, or `None` when it does not fit six bits.
    #[must_use]
    pub const fn new(w: u8) -> Option<Self> {
        if (w as usize) < LANES {
            Some(Self(w))
        } else {
            None
        }
    }

    /// The raw lane, 0..=63, as written to CE64 bits 53..58.
    #[must_use]
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Whether this is main (lane 0).
    #[must_use]
    pub const fn is_main(self) -> bool {
        self.0 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_six_bit_value_is_a_lane_and_nothing_wider() {
        for w in 0..=255u8 {
            assert_eq!(ThoughtLane::new(w).is_some(), w < 64, "w = {w}");
        }
        assert_eq!(ThoughtLane::new(63).map(ThoughtLane::index), Some(63));
    }

    #[test]
    fn main_is_lane_zero_and_the_only_main() {
        assert!(ThoughtLane::MAIN.is_main());
        assert_eq!(ThoughtLane::MAIN, ThoughtLane::default());
        assert!((1..64).all(|w| !ThoughtLane::new(w).unwrap().is_main()));
        assert_eq!(LIVE, 63);
    }
}
