//! D-CAUSE-1: the chain of diamonds of [`crate::causes`] with each cause as a
//! resident `CausalEdge64` and its source beside it. Lab code over existing
//! public API.
//!
//! ```text
//! identity[i] : origin (u32), edge (u64), and presence
//! ```
//!
//! The edge says itself where it belongs: subject, predicate and object, the
//! thought lane (W) and the epistemic state. A leaf is a ternary match over
//! those bits in place, one per admitted lane and certification; no edge is
//! unpacked.

// Each test binary and the example use a different part of this module.
#![allow(dead_code)]

use causal_edge::edge::InferenceType;
use causal_edge::layout::{BITS3_MASK, BITS6_MASK, BYTE_MASK, SPARE_SHIFT, W_SHIFT};
use causal_edge::layout::{O_SHIFT, P_SHIFT, S_SHIFT};
use causal_edge::{CausalEdge64, CausalMask, PlasticityState};
use lance_graph_contract::class_view::WideFieldMask;
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Gen, EpistemicState5, Topology2};
use lance_graph_dt64::dr::{FrameRevisions, FrameStore};
use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, GroupFold, GroupKey, LaneRef, MaskOp, Operand, Out, Planes,
    Pred, Program, Scratch, Terminal,
};

use crate::causes::{chain, ends, Algebra, Origins};
use crate::constitution::call::{Lending, World};

pub const ORIGIN: u8 = 0;
pub const EDGE: u8 = 1;
/// The relation asked about.
pub const P: u8 = 0x91;

pub fn world() -> World {
    World::register(&["origin", "edge"], vec![]).unwrap()
}

pub fn state(t: Topology2, c: Certification3) -> EpistemicState5 {
    EpistemicState5::new(Epi5Gen::V1, t, c)
}

/// One edge of relation `p` in the givens (W = 0).
pub fn edge(s: u8, p: u8, o: u8, st: EpistemicState5) -> CausalEdge64 {
    CausalEdge64::pack(
        s,
        p,
        o,
        200,
        200,
        CausalMask::PO,
        Default::default(),
        InferenceType::Deduction,
        PlasticityState::ALL_FROZEN,
        0,
    )
    .with_epistemic_raw5(st.raw())
}

/// The cause at a slot of the chain: direct, and certified as a cause.
pub fn cause(slot: u32) -> CausalEdge64 {
    let (s, o) = ends(slot);
    let st = state(Topology2::Direct, Certification3::Causes);
    edge(s as u8, P, o as u8, st)
}

/// The resident table.
pub struct Edges {
    pub origin: Vec<u32>,
    /// `CausalEdge64` words.
    pub edge: Vec<u64>,
    pub present: Vec<u64>,
    revision: u64,
    pub frames: FrameStore,
}

impl Edges {
    pub fn new(rows: impl IntoIterator<Item = (u32, CausalEdge64)>) -> Self {
        let (origin, edge): (Vec<u32>, Vec<u64>) =
            rows.into_iter().map(|(from, e)| (from, e.0)).unzip();
        // A group fold drops a key past its universe, so a larger origin
        // would silently lose its row.
        assert!(origin.iter().all(|&o| o < 64), "64 origins");
        let mut present = vec![0; words_for(edge.len())];
        for i in 0..edge.len() {
            present[i / 64] |= 1 << (i % 64);
        }
        Edges {
            origin,
            edge,
            present,
            revision: 1,
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
        }
    }

    pub fn is_present(&self, i: usize) -> bool {
        self.present[i / 64] >> (i % 64) & 1 == 1
    }

    /// One presence bit; every write moves the frame.
    pub fn set_present(&mut self, i: usize, on: bool) {
        let bit = 1 << (i % 64);
        if on {
            self.present[i / 64] |= bit;
        } else {
            self.present[i / 64] &= !bit;
        }
        self.revision += 1;
        self.frames.advance(FrameRevisions {
            source: self.revision,
            relation_map: 1,
            coordinates: 1,
        });
    }

    pub fn set_origin(&mut self, origin: u32, on: bool) {
        for i in 0..self.edge.len() {
            if self.origin[i] == origin {
                self.set_present(i, on);
            }
        }
    }

    /// The present edges, for a reference that wants them one by one.
    pub fn edges(&self) -> impl Iterator<Item = CausalEdge64> + '_ {
        (0..self.edge.len())
            .filter(|&i| self.is_present(i))
            .map(|i| CausalEdge64(self.edge[i]))
    }

    pub fn lent<'a>(&'a self, w: &World) -> Lending<'a> {
        w.lending(
            vec![LaneRef::U32(&self.origin), LaneRef::U64(&self.edge)],
            &self.present,
            &self.frames,
        )
    }
}

/// Which edges may take part in a derivation.
#[derive(Clone, Copy)]
pub struct Admit<'a> {
    /// The thought lanes: `[0]` is the givens alone, `[0, k]` the givens and
    /// the live thought `k`.
    pub lanes: &'a [u8],
    /// The certifications. The reserved codes have no name, so no question
    /// can admit them.
    pub certified: &'a [Certification3],
}

/// The givens, whatever they are certified as.
pub const GIVENS: Admit<'static> = Admit {
    lanes: &[0],
    certified: &Certification3::ALL,
};

/// Rows whose edge is `(s, p, o)` and admitted, counted per origin.
fn leaf(s: u8, o: u8, admit: Admit<'_>) -> Program {
    let relation = u64::from(s) << S_SHIFT | u64::from(P) << P_SHIFT | u64::from(o) << O_SHIFT;
    let care = BYTE_MASK << S_SHIFT
        | BYTE_MASK << P_SHIFT
        | BYTE_MASK << O_SHIFT
        | BITS6_MASK << W_SHIFT
        | BITS3_MASK << SPARE_SHIFT;
    let mut ops = Vec::new();
    for w in admit.lanes {
        for c in admit.certified {
            let dst = u16::from(!ops.is_empty());
            ops.push(MaskOp::Pred {
                pred: Pred::MatchU64 {
                    lane: EDGE.into(),
                    pattern: relation
                        | u64::from(*w) << W_SHIFT
                        | u64::from(c.code()) << SPARE_SHIFT,
                    care,
                },
                under: Some(Operand::Plane(0)),
                dst,
            });
            if dst == 1 {
                ops.push(MaskOp::Or {
                    a: Operand::Scratch(0),
                    b: Operand::Scratch(1),
                    dst: 0,
                });
            }
        }
    }
    Program {
        ops,
        terminal: Terminal::GroupReduce {
            mask: Operand::Scratch(0),
            key: GroupKey::Lane(ORIGIN.into()),
            fold: GroupFold::Count,
        },
        scratch_slots: 2,
    }
}

/// What the present edges say about the chain's two ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    pub count: u64,
    pub origins: Origins,
}

/// One value per slot. Built once per question; reading allocates nothing
/// but the binding.
pub struct Leaves {
    programs: Vec<Program>,
    scratch: Scratch<'static>,
    pub count: Vec<u64>,
    pub origins: Vec<Origins>,
}

impl Leaves {
    /// `code` gives the palette code of a vertex.
    pub fn coded(stages: usize, rows: usize, admit: Admit<'_>, code: impl Fn(u32) -> u8) -> Self {
        let programs: Vec<_> = (0..4 * stages as u32)
            .map(|slot| {
                let (s, o) = ends(slot);
                leaf(code(s), code(o), admit)
            })
            .collect();
        Leaves {
            scratch: Scratch::for_program(&programs[0], rows).unwrap(),
            count: vec![0; programs.len()],
            origins: vec![Origins::NONE; programs.len()],
            programs,
        }
    }

    pub fn new(stages: usize, rows: usize, admit: Admit<'_>) -> Self {
        Self::coded(stages, rows, admit, |v| u8::try_from(v).unwrap())
    }

    pub fn read(&mut self, w: &World, t: &Edges) -> Answer {
        let source = t.lent(w);
        let fields = WideFieldMask::from_positions(&[ORIGIN, EDGE]);
        let b = w.bind(&source, &fields).unwrap();
        let mut lanes = [LaneRef::U32(&[]); 2];
        let mut present: &[u64] = &[];
        for item in b
            .borrow_all_present_bound(&w.store, &t.frames, &source)
            .unwrap()
        {
            let (field, lane, plane) = item.unwrap();
            lanes[usize::from(field)] = lane;
            present = plane;
        }
        let planes = Planes {
            n_rows: source.rows,
            masks: &[present],
            lanes: &lanes,
        };
        for (i, p) in self.programs.iter().enumerate() {
            let mut from = [0i64; 64];
            execute_into(
                p,
                &planes,
                &Foreign::NONE,
                &mut self.scratch,
                Out::I64(&mut from),
            )
            .unwrap();
            self.count[i] = from.iter().sum::<i64>() as u64;
            self.origins[i] = (0..64)
                .filter(|&o| from[o as usize] > 0)
                .fold(Origins::NONE, |a, o| a.or(Origins::of(o)));
        }
        Answer {
            count: chain(&self.count),
            origins: chain(&self.origins),
        }
    }
}

pub fn read(w: &World, t: &Edges, stages: usize, admit: Admit<'_>) -> Answer {
    Leaves::new(stages, t.edge.len(), admit).read(w, t)
}
