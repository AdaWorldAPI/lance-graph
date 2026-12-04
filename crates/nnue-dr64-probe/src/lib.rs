//! NNUE over DR64: one-hop neighbour accumulation over a 64-cell field.
//!
//! Integer only. No float is read or written anywhere in this crate.
//!
//! - **Field.** 64 cells on an 8 × 8 grid (one DR64 word of positions). Each
//!   cell holds one Codec9 lane ([`EpiLane9`]); `-0` means never touched.
//! - **Neighbours.** A cell's peers are its Moore slots, derived from the
//!   address (`NW, N, NE, W, E, SW, S, SE`), then the sixteen ring-2 slots at
//!   Chebyshev distance 2. No edge list is stored: every edge's S and O are
//!   stamped from its own slot by [`Field::new`].
//! - **Edges.** One [`CausalEdge64`] per (cell, slot). Frequency and
//!   confidence come from `arm_to_truth_u8` over the slot's co-occurrence
//!   counts. Bits 50..52 are read in the plasticity vocabulary: the O plane
//!   hot means the neighbour may move the cell's value. Bits 59..63 are the
//!   Epi5 code; its certification half (`raw5 >> 2`) must reach
//!   [`MIN_CERTIFICATION`] before the edge may pull, and its topology half
//!   (`raw5 & 3`) must be `Direct` or `IndirectKnown`.
//! - **Hydration (`pearl::hydrate`).** A ring-2 edge is indirect: it starts
//!   `IndirectUnknown` and pulls nothing. [`Field::hydrate_ring2`] seals the
//!   admitted ring-1 edges as the chain and asks the planner's Pearl-ladder
//!   gate, for each ring-2 edge `c → y`, whether some shared Moore neighbour
//!   `b` has both bindings `c → b` and `b → y` in it. Only then does the
//!   topology become `IndirectKnown`; certification, F and C never move. The
//!   candidate `b` comes from the address and is a proposal, not evidence.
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
//! - **TFLite, revised with the counts.** [`tflite::Verdicts`] sums int8
//!   softmax outputs. The field keeps one [`Evidence`] per edge, ring 1 and
//!   ring 2: the arm-discovery counts the edge was built from plus every
//!   verdict [`Field::observe`] has added. F and C are read out of the summed
//!   evidence, so the result does not depend on arrival order, and each
//!   source keeps its own convention: arm-discovery reads frequency over
//!   `antecedent_count` and confidence mass from `cooccur`; a verdict adds
//!   `(q + 128)/256` positive and one unit to both. With no verdicts the
//!   truth is `arm_to_truth_u8`; with no counts it is `Verdicts::truth`.
//!   Verdicts move F and C; hydration moves topology; sealing reads only the
//!   admission gates ([`admitted`]), never F or C, so verdicts and hydration
//!   commute. A verdict never makes an unhydrated edge pull.
//!
//! Not wired yet: hydration of rings beyond 2, the Aerial+ proposer itself (only its translator is used
//! here), a declared Epi5 reading for a class, `lance-graph-nsl` (every type
//! in it is float or string-keyed, so only its semantics are reproduced).

use causal_edge::{CausalEdge64, PlasticityState};
use lance_graph_arm_discovery::{CandidateRule, NARS_PERSONALITY_K, arm_to_truth_u8};
use lance_graph_contract::epistemic_state5::Epi5ReadError;
use lance_graph_contract::thought_lane::ThoughtLane;
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::pearl::{self, Hydration, Reading};
use ndarray::hpc::codec9::EpiLane9;
use tflite::Verdicts;

/// Grid side.
pub const SIDE: usize = 8;
/// Cells in the field.
pub const CELLS: usize = SIDE * SIDE;
/// Moore (ring-1) slots.
pub const RING1: usize = 8;
/// Ring-1 plus ring-2 slots. Each slot's edge names itself in W (bits
/// 53..58, 64 slots), so RING must stay within 64.
pub const RING: usize = 24;
const _: () = assert!(RING <= 64);
/// Slot offsets: the Moore slots `NW, N, NE, W, E, SW, S, SE` (0..8), then the
/// sixteen ring-2 offsets in raster order (8..24). Both runs are point
/// symmetric in raster order, so reversing a run negates its offsets.
pub const SLOTS: [(i8, i8); RING] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (-2, -2),
    (-1, -2),
    (0, -2),
    (1, -2),
    (2, -2),
    (-2, -1),
    (2, -1),
    (-2, 0),
    (2, 0),
    (-2, 1),
    (2, 1),
    (-2, 2),
    (-1, 2),
    (0, 2),
    (1, 2),
    (2, 2),
];
/// The predicate every neighbour edge carries: "is a neighbour of".
pub const NEIGHBOUR: u8 = 1;
/// The step code sealed ring-1 edges are recorded under.
const SEALED_STEP: u8 = 0;
/// Certification (Epi5 bits 61..63) an edge needs before it may pull:
/// `3` = Supports.
pub const MIN_CERTIFICATION: u8 = 3;
/// Largest Codec9 magnitude.
const MAX_MAG: i64 = 255;

/// The slot opposite `s` (`NW` ↔ `SE`, `N` ↔ `S`, ...), in the same ring.
pub const fn opposite(s: usize) -> usize {
    if s < RING1 {
        RING1 - 1 - s
    } else {
        RING1 + RING - 1 - s
    }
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

/// One (cell, slot) as built: its arm-discovery counts, plasticity and Epi5
/// code. [`Field::new`] turns each into an edge and keeps the counts as the
/// base of that edge's [`Evidence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    /// Rows where the neighbour co-occurs.
    pub cooccur: u32,
    /// Rows where the antecedent holds.
    pub antecedent_count: u32,
    /// Bits 50..52.
    pub plasticity: PlasticityState,
    /// Bits 59..63.
    pub epi5: u8,
}

impl Link {
    /// The edge this link builds.
    pub fn edge(self) -> CausalEdge64 {
        edge_from_counts(
            self.cooccur,
            self.antecedent_count,
            self.plasticity,
            self.epi5,
        )
    }
}

/// An edge's evidence: arm-discovery counts plus TFLite verdicts, summed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evidence {
    /// `cooccur` from the counts.
    pub cooccur: u64,
    /// `antecedent_count` from the counts.
    pub antecedent_count: u64,
    /// The verdicts observed.
    pub verdicts: Verdicts,
}

impl Evidence {
    /// The evidence a link's counts contribute.
    pub fn of(link: Link) -> Self {
        Self {
            cooccur: u64::from(link.cooccur),
            antecedent_count: u64::from(link.antecedent_count),
            verdicts: Verdicts::default(),
        }
    }

    /// The revised frequency and confidence bytes.
    ///
    /// - `f = (cooccur·256 + Σ(q+128))·255 / (256·(antecedent_count + N))`,
    ///   clamped to 255; 128 when there is no evidence at all (arm-discovery's
    ///   "unknown").
    /// - `c = m·255 / (m + k)` with `m = cooccur + N`.
    pub fn truth(&self) -> (u8, u8) {
        let n = self.verdicts.count;
        let total = self.antecedent_count + n;
        let f = if total == 0 {
            128
        } else {
            ((self.cooccur * 256 + self.verdicts.positive) * 255 / (256 * total)).min(255) as u8
        };
        let m = self.cooccur + n;
        let k = u64::from(NARS_PERSONALITY_K);
        (f, (m * 255 / (m + k)) as u8)
    }

    /// `edge` with F and C set from [`Evidence::truth`].
    pub fn apply(&self, mut edge: CausalEdge64) -> CausalEdge64 {
        let (f, c) = self.truth();
        edge.set_frequency_u8(f);
        edge.set_confidence_u8(c);
        edge
    }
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

/// Whether an edge passes the admission gates: its O plane is hot, its
/// certification reaches [`MIN_CERTIFICATION`], and its topology is `Direct`
/// (0) or `IndirectKnown` (1). Reads no F or C.
pub fn admitted(e: CausalEdge64) -> bool {
    let raw5 = e.epistemic_raw5();
    e.plasticity().o_hot() && (raw5 >> 2) >= MIN_CERTIFICATION && (raw5 & 3) <= 1
}

/// The weight an edge pulls with: `f·c` when [`admitted`], else 0. An
/// indirect edge whose intermediates are unknown pulls nothing.
pub fn weight(e: CausalEdge64) -> i64 {
    if !admitted(e) {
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
    edges: [[CausalEdge64; RING]; CELLS],
    evidence: [[Evidence; RING]; CELLS],
    acc: [Acc; CELLS],
}

/// Why [`Field::observe`] refused a verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerdictRefusal {
    /// No such slot.
    NoSuchSlot(usize),
    /// The slot points past the grid edge: there is no edge to evidence.
    OffGrid { cell: usize, slot: usize },
}

impl Field {
    /// A field of untouched cells over `links`. Each edge's S, P and O are
    /// stamped from its slot: S = the cell, P = [`NEIGHBOUR`], O = the cell in
    /// that slot (S itself past the grid edge, where the edge reads nothing).
    /// The slot itself is the edge's index in the field, never in the edge.
    /// W (bits 53..58) is the thought-git lane
    /// (`lance_graph_contract::thought_lane`): these edges are observed links
    /// and the givens `pearl::hydrate` fills in, so they sit in main, W0.
    /// Each link's counts become the base of that edge's [`Evidence`].
    pub fn new(links: [[Link; RING]; CELLS]) -> Self {
        let mut edges = [[CausalEdge64::from_le_bytes([0; 8]); RING]; CELLS];
        let mut evidence = [[Evidence::default(); RING]; CELLS];
        for (cell, row) in links.iter().enumerate() {
            for (s, &link) in row.iter().enumerate() {
                let e = &mut edges[cell][s];
                *e = link.edge();
                e.set_s_idx(cell as u8);
                e.set_p_idx(NEIGHBOUR);
                e.set_o_idx(neighbor(cell, s).unwrap_or(cell) as u8);
                e.set_w_slot(ThoughtLane::MAIN.index());
                evidence[cell][s] = Evidence::of(link);
            }
        }
        Self {
            lanes: [EpiLane9::NEVER_TOUCHED; CELLS],
            edges,
            evidence,
            acc: [Acc::default(); CELLS],
        }
    }

    /// The edge in slot `s` of `cell`.
    pub fn edge(&self, cell: usize, s: usize) -> CausalEdge64 {
        self.edges[cell][s]
    }

    /// The sealed chain: every in-grid ring-1 edge that passes the admission
    /// gates. A frozen or uncertified edge is not a recorded fact. F and C are
    /// not read, so a verdict cannot change what is sealed.
    pub fn sealed(&self) -> Vec<ChainStep> {
        let mut out = Vec::new();
        for (cell, row) in self.edges.iter().enumerate() {
            for (s, &e) in row.iter().enumerate().take(RING1) {
                if neighbor(cell, s).is_some() && admitted(e) {
                    out.push((SEALED_STEP, e));
                }
            }
        }
        out
    }

    /// Run `pearl::hydrate` on every ring-2 edge, with each shared Moore
    /// neighbour as the candidate intermediate, against [`Field::sealed`].
    /// Returns how many edges became `IndirectKnown`, then recomputes the
    /// accumulators, since those edges now pull.
    ///
    /// # Errors
    ///
    /// An edge's bits 59..63 do not project under `reading`.
    pub fn hydrate_ring2(&mut self, reading: Reading<'_>) -> Result<usize, Epi5ReadError> {
        let sealed = self.sealed();
        let mut promoted = 0;
        for (cell, row) in self.edges.iter_mut().enumerate() {
            for (s, slot) in row.iter_mut().enumerate().skip(RING1) {
                let Some(y) = neighbor(cell, s) else { continue };
                for b in shared_moore(cell, y) {
                    let edge = *slot;
                    let (next, found) =
                        pearl::hydrate(edge, (cell as u8, b as u8, y as u8), &sealed, reading)?;
                    if next != edge {
                        *slot = next;
                        promoted += 1;
                    }
                    if found == Hydration::Hydrated {
                        break;
                    }
                }
            }
        }
        self.acc = self.refresh();
        Ok(promoted)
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

    /// The evidence behind the edge in slot `s` of `cell`.
    pub fn evidence(&self, cell: usize, s: usize) -> Option<Evidence> {
        self.evidence.get(cell)?.get(s).copied()
    }

    /// Add one TFLite int8 softmax verdict to the edge in slot `s` of `cell`
    /// (ring 1 or ring 2), revise that edge's F and C from its counts and
    /// verdicts together, and update only `cell`'s accumulator: the edge is
    /// seen by `cell` alone.
    ///
    /// # Errors
    ///
    /// `s` is not a slot, or points past the grid edge.
    pub fn observe(&mut self, cell: usize, s: usize, q: i8) -> Result<(), VerdictRefusal> {
        if s >= RING {
            return Err(VerdictRefusal::NoSuchSlot(s));
        }
        let Some(y) = neighbor(cell, s) else {
            return Err(VerdictRefusal::OffGrid { cell, slot: s });
        };
        let ev = &mut self.evidence[cell][s];
        ev.verdicts.observe(q);
        let next = ev.apply(self.edges[cell][s]);
        let lane = self.lanes[y];
        let o = self.contribution(cell, s, lane);
        self.edges[cell][s] = next;
        let n = self.contribution(cell, s, lane);
        let a = &mut self.acc[cell];
        a.num += n.num - o.num;
        a.den += n.den - o.den;
        Ok(())
    }

    /// Set `cell` to `lane`, updating only the accumulators that see it.
    pub fn set(&mut self, cell: usize, lane: EpiLane9) {
        let old = self.lanes[cell];
        self.lanes[cell] = lane;
        for s in 0..RING {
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
            for s in 0..RING {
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

/// The cells in the Moore neighbourhood of both `a` and `b`: the candidate
/// intermediates of a ring-2 path `a → b`.
pub fn shared_moore(a: usize, b: usize) -> impl Iterator<Item = usize> {
    (0..RING1).filter_map(move |s| {
        let m = neighbor(a, s)?;
        (0..RING1).any(|t| neighbor(m, t) == Some(b)).then_some(m)
    })
}

pub mod tflite;

#[cfg(test)]
mod tests;
