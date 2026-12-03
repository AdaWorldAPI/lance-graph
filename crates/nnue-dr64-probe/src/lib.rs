//! NNUE over DR64: one-hop neighbour accumulation over a 64-cell field.
//!
//! Integer only. No float is read or written anywhere in this crate.
//!
//! - **Field.** 64 cells on an 8 × 8 grid (one DR64 word of positions). Each
//!   cell holds one Codec9 lane ([`EpiLane9`]); `-0` means never touched.
//! - **Neighbours.** A cell's peers are its Moore slots, derived from the
//!   address (`NW, N, NE, W, E, SW, S, SE`). No edge list is stored.
//! - **Edges.** One [`CausalEdge64`] per (cell, slot). Frequency and
//!   confidence come from `arm_to_truth_u8` over the slot's co-occurrence
//!   counts. Bits 50..52 are read in the plasticity vocabulary: the O plane
//!   hot means the neighbour may move the cell's value. Bits 59..63 are the
//!   Epi5 code; its certification half (`raw5 >> 2`) must reach
//!   [`MIN_CERTIFICATION`] before the edge may pull.
//! - **Accumulator (the NNUE shape).** Per cell, `num = Σ w·v` and
//!   `den = Σ w` over the admitted, touched neighbours, `w = f·c`. A change
//!   to one cell updates only the accumulators of the cells that see it,
//!   by removing the old contribution and adding the new one. Integer
//!   addition is a group, so the incremental state equals a full refresh
//!   exactly; [`Field::refresh`] is that reference.
//! - **Prediction.** `round(num / den)`, clamped to the Codec9 range, or `-0`
//!   when nothing admitted is touched: an unknown stays unknown.
//! - **Graph term.** [`Field::graph_term`] is the NSL neighbour regularizer in
//!   integer form: `Σ |own − predicted|` over cells where both are touched.
//!
//! - **TFLite.** [`tflite::Verdicts`] turns int8 softmax outputs into an
//!   edge's F and C by summing their evidence; see that module.
//!
//! Not wired yet: the Aerial+ proposer itself (only its translator is used
//! here), a declared Epi5 reading for a class, `lance-graph-nsl` (every type
//! in it is float or string-keyed, so only its semantics are reproduced).

use causal_edge::{CausalEdge64, PlasticityState};
use lance_graph_arm_discovery::{CandidateRule, NARS_PERSONALITY_K, arm_to_truth_u8};
use ndarray::hpc::codec9::EpiLane9;

/// Grid side.
pub const SIDE: usize = 8;
/// Cells in the field.
pub const CELLS: usize = SIDE * SIDE;
/// Moore slots in canonical order `NW, N, NE, W, E, SW, S, SE`.
pub const SLOTS: [(i8, i8); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];
/// Certification (Epi5 bits 61..63) an edge needs before it may pull:
/// `3` = Supports.
pub const MIN_CERTIFICATION: u8 = 3;
/// Largest Codec9 magnitude.
const MAX_MAG: i64 = 255;

/// The slot opposite `s` (`NW` ↔ `SE`, `N` ↔ `S`, ...).
pub const fn opposite(s: usize) -> usize {
    7 - s
}

/// The cell in slot `s` of `cell`, or `None` past the grid edge.
pub fn neighbor(cell: usize, s: usize) -> Option<usize> {
    let (x, y) = ((cell % SIDE) as i8, (cell / SIDE) as i8);
    let (dx, dy) = SLOTS[s];
    let (nx, ny) = (x + dx, y + dy);
    if (0..SIDE as i8).contains(&nx) && (0..SIDE as i8).contains(&ny) {
        Some(ny as usize * SIDE + nx as usize)
    } else {
        None
    }
}

/// An integer as its Codec9 lane: `+0` for zero (never `-0`), clamped to
/// `±255`.
pub fn lane_of(v: i64) -> EpiLane9 {
    let m = v.clamp(-MAX_MAG, MAX_MAG);
    let code = if m >= 0 {
        0x100 | m as u16
    } else {
        (-m) as u16
    };
    EpiLane9::from_codeword(code).expect("a clamped value is a codeword")
}

/// The edge for one (cell, slot): truth from the slot's co-occurrence
/// counts, then plasticity and the Epi5 code.
pub fn edge_from_counts(
    cooccur: u32,
    antecedent_count: u32,
    plasticity: PlasticityState,
    epi5: u8,
) -> CausalEdge64 {
    let rule = CandidateRule {
        antecedent: Vec::new(),
        consequent: Vec::new(),
        cooccur,
        antecedent_count,
        window: antecedent_count,
    };
    let t = arm_to_truth_u8(&rule, NARS_PERSONALITY_K);
    let mut e = CausalEdge64::from_le_bytes([0; 8]);
    e.set_frequency_u8(t.frequency);
    e.set_confidence_u8(t.confidence);
    e.set_plasticity(plasticity);
    e.with_epistemic_raw5(epi5)
}

/// The weight an edge pulls with: `f·c`, or 0 when it may not pull.
pub fn weight(e: CausalEdge64) -> i64 {
    if !e.plasticity().o_hot() || (e.epistemic_raw5() >> 2) < MIN_CERTIFICATION {
        return 0;
    }
    i64::from(e.frequency_u8()) * i64::from(e.confidence_u8())
}

/// One cell's accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Acc {
    /// `Σ w·v`.
    pub num: i64,
    /// `Σ w`.
    pub den: i64,
}

/// The field: cell lanes, edges, and the incrementally kept accumulators.
#[derive(Clone)]
pub struct Field {
    lanes: [EpiLane9; CELLS],
    edges: [[CausalEdge64; 8]; CELLS],
    acc: [Acc; CELLS],
}

impl Field {
    /// A field of untouched cells over `edges`.
    pub fn new(edges: [[CausalEdge64; 8]; CELLS]) -> Self {
        Self {
            lanes: [EpiLane9::NEVER_TOUCHED; CELLS],
            edges,
            acc: [Acc::default(); CELLS],
        }
    }

    /// A cell's lane.
    pub fn lane(&self, cell: usize) -> EpiLane9 {
        self.lanes[cell]
    }

    /// A cell's accumulator.
    pub fn acc(&self, cell: usize) -> Acc {
        self.acc[cell]
    }

    /// The contribution `lane` makes through the edge in slot `s` of `cell`.
    fn contribution(&self, cell: usize, s: usize, lane: EpiLane9) -> Acc {
        match lane.value() {
            None => Acc::default(),
            Some(v) => {
                let w = weight(self.edges[cell][s]);
                Acc {
                    num: w * i64::from(v),
                    den: w,
                }
            }
        }
    }

    /// Set `cell` to `lane`, updating only the accumulators that see it.
    pub fn set(&mut self, cell: usize, lane: EpiLane9) {
        let old = self.lanes[cell];
        self.lanes[cell] = lane;
        for s in 0..8 {
            // `cell` is in slot `s` of the cell on its opposite side.
            if let Some(viewer) = neighbor(cell, opposite(s)) {
                let o = self.contribution(viewer, s, old);
                let n = self.contribution(viewer, s, lane);
                let a = &mut self.acc[viewer];
                a.num += n.num - o.num;
                a.den += n.den - o.den;
            }
        }
    }

    /// Every accumulator recomputed from the lanes: the reference the
    /// incremental state must equal.
    pub fn refresh(&self) -> [Acc; CELLS] {
        let mut out = [Acc::default(); CELLS];
        for (cell, a) in out.iter_mut().enumerate() {
            for s in 0..8 {
                if let Some(n) = neighbor(cell, s) {
                    let c = self.contribution(cell, s, self.lanes[n]);
                    a.num += c.num;
                    a.den += c.den;
                }
            }
        }
        out
    }

    /// The value the neighbourhood predicts for `cell`: `round(num / den)`,
    /// or `-0` when no admitted neighbour is touched.
    pub fn predict(&self, cell: usize) -> EpiLane9 {
        let Acc { num, den } = self.acc[cell];
        if den == 0 {
            return EpiLane9::NEVER_TOUCHED;
        }
        lane_of((2 * num + den).div_euclid(2 * den))
    }

    /// The NSL neighbour term, integer: `Σ |own − predicted|` over cells
    /// where both are touched.
    pub fn graph_term(&self) -> u64 {
        (0..CELLS)
            .filter_map(|c| {
                let own = self.lanes[c].value()?;
                let pred = self.predict(c).value()?;
                Some(u64::from((own - pred).unsigned_abs()))
            })
            .sum()
    }
}

pub mod tflite;

#[cfg(test)]
mod tests;
