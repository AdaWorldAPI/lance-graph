//! IND-P02 (D-INDRA-POLYFILL-0): grounding is not identity.
//!
//! Four layers are kept apart (crosswalk
//! `.claude/harvest/indra-polyfill-crosswalk.md` §9.5):
//!
//! | layer | here |
//! |---|---|
//! | grounding candidate | relation `CAND` (mention → entity), a bag, plus SoA lanes for its ranks |
//! | preference | the entities whose candidate rows hold the lowest (namespace rank, score rank) |
//! | evidence | relation `CTX` (mention → entity) |
//! | entity identity | the class a candidate belongs to, through relation `MAP` (entity → class) |
//!
//! The law:
//!
//! ```text
//! candidates(m) = entities m reaches along CAND (a set; repeats are multiplicity)
//! narrowed(m)   = candidates(m) ∧ entities m reaches along CTX, when m has context;
//!                 an empty intersection is reported and narrows nothing
//! classes(m)    = narrowed(m) with each mapped entity replaced by its MAP class
//! identity(m)   = Resolved iff |classes| = 1; Ambiguous if > 1; Unresolved if 0
//! preference(m) = the entities sharing the lowest (namespace rank, score rank); a tie is reported
//! same(m1, m2)  = identity(m1) == identity(m2), refused unless both are Resolved
//! ```
//!
//! Shape: `CAND`, `CTX` and `MAP` are three binary relations of one cube; no
//! row carries a tag saying which. Identity is a set expression (`reach`,
//! and, and-not over relation columns) evaluated inside `Cube::set_mask`, so
//! every answer is a mask, compared with an expected mask; multiplicity is
//! `Cube::column_counts`. Preference runs on the candidate rows as SoA lanes
//! (mention, entity, namespace rank, score rank) through mask-risc: two
//! `MinI32` folds give the lowest rank pair, and a `ScatterOrU32` fold over
//! the rows holding it gives the preferred entities as a mask. Preference is
//! reported beside identity and never decides it.
//!
//! Oracle. Upstream values were executed against INDRA at the fork pin
//! `7ae3337` (crosswalk §9.5, the embedded script); P2-08 and P2-09 are
//! transcribed from reading only and labelled so. Every case is checked
//! against the structural law; parity with upstream is asserted where
//! upstream does not depend on list order or mode, and refused (the
//! difference is asserted) where it does.
//!
//! Rows are an ADAPTER written by hand: namespaces, entities and scores are
//! small integers. Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, LaneRef, Out, Planes, Scratch, Value,
};
use lance_graph_quack::{lower, Agg, Cmp, Col, Filter, Query};
use lance_graph_xlog::cube::{Cube, SetExpr};

const TILE: u32 = 5;

// Relations of the cube.
const CAND: u32 = 0;
const CTX: u32 = 1;
const MAP: u32 = 2;

// Namespace ranks (lower is preferred; mirrors INDRA's default order).
const FPLX: i32 = 1;
const HGNC: i32 = 3;
const UP: i32 = 4;
const WM: i32 = 9;

// Score ranks (lower is better; an unranked candidate carries the same rank
// as its siblings, because a list position is not a rank).
const UNRANKED: i32 = 50;

// Entities (one id per (namespace, id)).
const HGNC_1: u32 = 101;
const HGNC_2: u32 = 102;
const WM_A: u32 = 103;
const WM_B: u32 = 104;
const MAPK1: u32 = 105; // HGNC:6871
const MEK: u32 = 106; // FPLX:MEK
const MAP2K1_HGNC: u32 = 107; // HGNC:6840
const MAP2K1_UP: u32 = 108; // UP:Q02750
const T1: u32 = 109; // one-to-many mapping target
const T2: u32 = 110;
const CLASS_MAP2K1: u32 = 120; // the stated equivalence class of 107 and 108

/// The entity id space of the preference mask: entity id = bit position.
const ENTITY_SPACE: u32 = 128;

/// A candidate row: mention, entity, namespace rank, score rank.
type Cand = (u32, u32, i32, i32);

fn cand(m: u32, e: u32, ns: i32, score: i32) -> Cand {
    (m, e, ns, score)
}

/// The relations as one cube, and the candidate rows as SoA lanes.
struct World {
    t: MapTable,
    cube: Cube,
    mention: Vec<u32>,
    entity: Vec<u32>,
    ns: Vec<i32>,
    score: Vec<i32>,
    mentions: Vec<u32>,
}

impl World {
    /// `mentions` are the mentions a test asks about, present in the rows or
    /// not; each gets a one-member stored set, in that order.
    fn new(cands: &[Cand], ctx: &[(u32, u32)], maps: &[(u32, u32)], mentions: &[u32]) -> Self {
        let mut ids: Vec<u64> = cands
            .iter()
            .flat_map(|c| [c.0, c.1])
            .chain(ctx.iter().chain(maps).flat_map(|&(a, b)| [a, b]))
            .chain(mentions.iter().copied())
            .map(u64::from)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
        );
        let pairs: Vec<(u32, u32)> = cands.iter().map(|c| (c.0, c.1)).collect();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[pairs.as_slice(), ctx, maps]).unwrap();
        for &m in mentions {
            cube.add_set(&t, &[m]).unwrap();
        }
        World {
            t,
            cube,
            mention: cands.iter().map(|c| c.0).collect(),
            entity: cands.iter().map(|c| c.1).collect(),
            ns: cands.iter().map(|c| c.2).collect(),
            score: cands.iter().map(|c| c.3).collect(),
            mentions: mentions.to_vec(),
        }
    }

    fn seed(&self, m: u32) -> SetExpr {
        SetExpr::Set(self.mentions.iter().position(|&x| x == m).unwrap() as u32)
    }

    /// The entities `m` reaches along `rel`.
    fn along(&self, rel: u32, m: u32) -> SetExpr {
        SetExpr::and_not(
            SetExpr::reach(rel, self.seed(m), SetExpr::column(rel, 1)),
            self.seed(m),
        )
    }

    fn mask(&self, e: &SetExpr) -> Vec<u64> {
        self.cube.set_mask(&self.t, e).unwrap()
    }

    /// The mask of a set of ids under this cube's map, placed by the cube.
    fn ids(&mut self, ids: &[u32]) -> Vec<u64> {
        let s = self.cube.add_set(&self.t, ids).unwrap();
        self.mask(&SetExpr::Set(s))
    }

    /// Distinct candidate entities of `m`.
    fn candidates(&self, m: u32) -> Vec<u64> {
        self.mask(&self.along(CAND, m))
    }

    /// Candidate rows per entity for mention `m`: multiplicity.
    fn multiplicity(&mut self, m: u32) -> Vec<i64> {
        let s = self.cube.scan(CAND).unwrap();
        let b = self.cube.bind(&self.t, s, 0, m).unwrap();
        self.cube.column_counts(&self.t, b, 1).unwrap()
    }

    fn identity(&self, m: u32) -> Report {
        let cands = self.along(CAND, m);
        let ctx = self.along(CTX, m);
        let supported = SetExpr::and(cands.clone(), ctx.clone());
        let has_ctx = popcount(&self.mask(&ctx)) > 0;
        let supported_any = popcount(&self.mask(&supported)) > 0;
        let context_empty = has_ctx && !supported_any;
        let narrowed = if supported_any { supported } else { cands };
        // Mapped entities are replaced by their class; unmapped ones are
        // their own class.
        let classes = SetExpr::or(
            SetExpr::and_not(narrowed.clone(), SetExpr::column(MAP, 0)),
            SetExpr::and_not(
                SetExpr::reach(MAP, narrowed.clone(), SetExpr::column(MAP, 1)),
                narrowed,
            ),
        );
        let m = self.mask(&classes);
        let identity = match popcount(&m) {
            0 => Identity::Unresolved,
            1 => Identity::Resolved(m),
            _ => Identity::Ambiguous(m),
        };
        Report {
            identity,
            context_empty,
        }
    }

    fn lanes(&self) -> [LaneRef<'_>; 4] {
        [
            LaneRef::U32(&self.mention),
            LaneRef::U32(&self.entity),
            LaneRef::I32(&self.ns),
            LaneRef::I32(&self.score),
        ]
    }

    fn run(&self, filter: Filter, agg: Agg, out: Out<'_>) -> Value {
        let n = self.mention.len();
        let lanes = self.lanes();
        let planes = Planes {
            n_rows: n,
            masks: &[],
            lanes: &lanes,
        };
        let program = lower(&Query { filter, agg }).unwrap();
        let mut scratch = Scratch::for_program(&program, n).unwrap();
        execute_into(&program, &planes, &Foreign::NONE, &mut scratch, out).unwrap()
    }

    fn min(&self, filter: Filter, col: u16) -> Option<i32> {
        match self.run(filter, Agg::MinI32(Col(col)), Out::None) {
            Value::OptI32(v) => v,
            other => panic!("{other:?}"),
        }
    }

    /// The entities sharing the lowest (namespace rank, score rank) of `m`.
    fn preference(&self, m: u32) -> Preference {
        if self.mention.is_empty() {
            return Preference::None;
        }
        let of_m = Filter::cmp(Col(0), Cmp::EqU32(m));
        let Some(ns) = self.min(of_m.clone(), 2) else {
            return Preference::None;
        };
        let at_ns = Filter::and([of_m, Filter::cmp(Col(2), Cmp::EqI32(ns))]);
        let score = self.min(at_ns.clone(), 3).unwrap();
        let best = Filter::and([at_ns, Filter::cmp(Col(3), Cmp::EqI32(score))]);
        let mut words = vec![0u64; words_for(ENTITY_SPACE as usize)];
        self.run(
            best,
            Agg::ScatterOrU32 {
                fk: Col(1),
                out_rows: ENTITY_SPACE,
            },
            Out::Mask(&mut words),
        );
        if popcount(&words) == 1 {
            Preference::One(words)
        } else {
            Preference::Tie(words)
        }
    }

    fn same(&self, m1: u32, m2: u32) -> Result<bool, Refusal> {
        match (self.identity(m1).identity, self.identity(m2).identity) {
            (Identity::Resolved(a), Identity::Resolved(b)) => Ok(a == b),
            (Identity::Unresolved, _) | (_, Identity::Unresolved) => Err(Refusal::Unresolved),
            _ => Err(Refusal::Ambiguous),
        }
    }
}

fn popcount(m: &[u64]) -> u32 {
    m.iter().map(|w| w.count_ones()).sum()
}

/// An entity mask in the preference space: entity id = bit.
fn ents(ids: &[u32]) -> Vec<u64> {
    let mut w = vec![0u64; words_for(ENTITY_SPACE as usize)];
    for &e in ids {
        w[e as usize / 64] |= 1 << (e % 64);
    }
    w
}

#[derive(Debug, PartialEq, Eq)]
enum Identity {
    Resolved(Vec<u64>),
    Ambiguous(Vec<u64>),
    Unresolved,
}

#[derive(Debug, PartialEq, Eq)]
struct Report {
    identity: Identity,
    /// Context existed but supported none of the candidates.
    context_empty: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Preference {
    None,
    One(Vec<u64>),
    Tie(Vec<u64>),
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Ambiguous,
    Unresolved,
}

// ---------------------------------------------------------------- cases

/// P2-01: unranked candidates, permuted. Upstream (executed): `[1,2]` gives
/// 1, `[2,1]` gives 2. Parity refused: the native answer cannot move.
#[test]
fn p2_01_unranked_permutation_keeps_the_set_and_reports_ambiguity() {
    let a = [
        cand(1, HGNC_1, HGNC, UNRANKED),
        cand(1, HGNC_2, HGNC, UNRANKED),
    ];
    let b = [a[1], a[0]];
    for c in [&a[..], &b[..]] {
        let mut w = World::new(c, &[], &[], &[1]);
        let both = w.ids(&[HGNC_1, HGNC_2]);
        assert_eq!(w.identity(1).identity, Identity::Ambiguous(both));
        assert_eq!(w.preference(1), Preference::Tie(ents(&[HGNC_1, HGNC_2])));
    }
}

/// P2-02: explicitly ranked candidates, permuted. Upstream (executed,
/// `Concept.get_grounding`): `a` in both orders. Parity on preference; the
/// identity is still not decided by a preference.
#[test]
fn p2_02_ranked_preference_is_order_free_but_is_not_identity() {
    let a = [cand(2, WM_A, WM, 1), cand(2, WM_B, WM, 2)];
    let b = [a[1], a[0]];
    for c in [&a[..], &b[..]] {
        let mut w = World::new(c, &[], &[], &[2]);
        assert_eq!(
            w.preference(2),
            Preference::One(ents(&[WM_A])),
            "parity: upstream a"
        );
        let both = w.ids(&[WM_A, WM_B]);
        assert_eq!(w.identity(2).identity, Identity::Ambiguous(both));
    }
}

/// P2-03: equal-rank tie. Upstream (executed): `a` vs `b`, the stable sort
/// falls back to list position. Parity refused.
#[test]
fn p2_03_equal_rank_tie_is_reported_never_broken_by_position() {
    let a = [cand(3, WM_A, WM, 1), cand(3, WM_B, WM, 1)];
    let b = [a[1], a[0]];
    for c in [&a[..], &b[..]] {
        let w = World::new(c, &[], &[], &[3]);
        assert_eq!(w.preference(3), Preference::Tie(ents(&[WM_A, WM_B])));
    }
}

/// P2-04: a repeated occurrence is multiplicity, not a second candidate.
/// Upstream (executed): `[1,1]` and `[1]` both give 1. Parity.
#[test]
fn p2_04_duplicate_occurrence_is_multiplicity_not_identity() {
    let dup = [
        cand(4, HGNC_1, HGNC, UNRANKED),
        cand(4, HGNC_1, HGNC, UNRANKED),
    ];
    for (rows, times) in [(&dup[..], 2), (&dup[..1], 1)] {
        let mut w = World::new(rows, &[], &[], &[4]);
        let one = w.ids(&[HGNC_1]);
        assert_eq!(w.candidates(4), one);
        let counts = w.multiplicity(4);
        assert_eq!(counts.iter().sum::<i64>(), times);
        assert_eq!(counts.iter().filter(|&&c| c > 0).count(), 1);
        assert_eq!(w.identity(4).identity, Identity::Resolved(one));
    }
}

/// P2-05: conflicting namespace preferences. Upstream (executed): FPLX under
/// the default order, HGNC with HGNC first. Parity on preference; both
/// candidates are kept, so the order parameter never becomes identity.
#[test]
fn p2_05_namespace_order_moves_preference_not_identity() {
    let default = [cand(5, MAPK1, HGNC, UNRANKED), cand(5, MEK, FPLX, UNRANKED)];
    let hgnc_first = [cand(5, MAPK1, FPLX, UNRANKED), cand(5, MEK, HGNC, UNRANKED)];
    for (c, preferred) in [(&default[..], MEK), (&hgnc_first[..], MAPK1)] {
        let mut w = World::new(c, &[], &[], &[5]);
        assert_eq!(w.preference(5), Preference::One(ents(&[preferred])));
        let both = w.ids(&[MAPK1, MEK]);
        assert_eq!(w.identity(5).identity, Identity::Ambiguous(both));
    }
}

/// P2-06: ungrounded mentions. Upstream (executed): the refinement key is
/// `('NAME', name)`, so two ungrounded "p53" mentions compare equal on a
/// string. Parity refused: no identity exists to compare.
#[test]
fn p2_06_ungrounded_mentions_are_unresolved_and_not_compared() {
    let w = World::new(&[], &[], &[], &[6, 7]);
    assert_eq!(w.identity(6).identity, Identity::Unresolved);
    assert_eq!(w.preference(6), Preference::None);
    assert_eq!(w.same(6, 7), Err(Refusal::Unresolved));
}

/// P2-07: one entity under two namespaces. Upstream (executed): HGNC:6840
/// and UP:Q02750 give different groundings and `matches_key` differs.
/// Without a stated mapping the native answer agrees (parity); with one the
/// two resolve to one class.
#[test]
fn p2_07_equivalence_comes_from_a_stated_mapping_only() {
    let split = [
        cand(70, MAP2K1_HGNC, HGNC, UNRANKED),
        cand(71, MAP2K1_UP, UP, UNRANKED),
    ];
    let maps = [(MAP2K1_HGNC, CLASS_MAP2K1), (MAP2K1_UP, CLASS_MAP2K1)];
    let unmapped = World::new(&split, &[], &[], &[70, 71]);
    assert_eq!(unmapped.same(70, 71), Ok(false), "parity: upstream False");
    let mapped = World::new(&split, &[], &maps, &[70, 71]);
    assert_eq!(mapped.same(70, 71), Ok(true));
    // A candidate list holding both spellings of one entity is not ambiguous.
    let both = [
        cand(72, MAP2K1_HGNC, HGNC, UNRANKED),
        cand(72, MAP2K1_UP, UP, UNRANKED),
    ];
    let mut w = World::new(&both, &[], &maps, &[72]);
    let class = w.ids(&[CLASS_MAP2K1]);
    assert_eq!(w.identity(72).identity, Identity::Resolved(class));
}

/// P2-08: a one-to-many mapping. Upstream (from reading
/// `ontology/standardize.py:111`, not executed: it needs the ontology
/// resources) keeps the lexicographically smallest target and drops the
/// rest. Structural only: every target stays a candidate.
#[test]
fn p2_08_one_to_many_mapping_keeps_every_target() {
    let c = [cand(8, T1, HGNC, UNRANKED), cand(8, T2, HGNC, UNRANKED)];
    let mut w = World::new(&c, &[], &[], &[8]);
    let both = w.ids(&[T1, T2]);
    assert_eq!(w.identity(8).identity, Identity::Ambiguous(both));
}

/// P2-09: single vs batch grounding. Upstream (indra_agent, from reading
/// `autoclient_tools.py:430-454` and `:1308-1326`, not executed): the
/// single-term gate refuses when the top score is below 0.5 or another top-5
/// candidate is within 0.3; batch takes the first match. Structural: the
/// native decision has no mode, so it cannot split the way upstream does.
#[test]
fn p2_09_one_decision_for_single_and_batch() {
    // Recorded Gilda-style candidates, best first: scores 0.80 and 0.70, in
    // hundredths. Transcriptions of the two upstream modes (from reading).
    let scores = [80, 70];
    let upstream_single = (scores[0] >= 50 && scores[0] - scores[1] >= 30).then_some(HGNC_1);
    let upstream_batch = Some(HGNC_1);
    assert_eq!(upstream_single, None, "upstream single refuses");
    assert_eq!(upstream_batch, Some(HGNC_1), "upstream batch grounds");
    // Native: the same candidates, ranked by score.
    let c = [cand(9, HGNC_1, HGNC, 1), cand(9, HGNC_2, HGNC, 2)];
    let mut w = World::new(&c, &[], &[], &[9]);
    let both = w.ids(&[HGNC_1, HGNC_2]);
    assert_eq!(w.identity(9).identity, Identity::Ambiguous(both));
    assert_eq!(w.preference(9), Preference::One(ents(&[HGNC_1])));
}

/// P2-10: context narrows the candidates by intersection. Upstream INDRA
/// narrows from text, from `evidence[0]` only; no repository narrows from
/// graph knowledge, so this case makes no parity claim.
#[test]
fn p2_10_context_narrows_by_intersection_and_never_fills() {
    let four = [
        cand(10, HGNC_1, HGNC, UNRANKED),
        cand(10, HGNC_2, HGNC, UNRANKED),
        cand(10, MAPK1, HGNC, UNRANKED),
        cand(10, MEK, FPLX, UNRANKED),
    ];
    let mut w = World::new(&four, &[(10, HGNC_2)], &[], &[10]);
    // Anti-vacuity: four candidates before narrowing, one kept (1 * 3 < 4).
    assert_eq!(popcount(&w.candidates(10)), 4);
    let kept = w.ids(&[HGNC_2]);
    assert_eq!(
        w.identity(10),
        Report {
            identity: Identity::Resolved(kept),
            context_empty: false
        }
    );
    // Context that supports no candidate is reported and narrows nothing.
    let mut w = World::new(&four[..2], &[(10, MEK)], &[], &[10]);
    let both = w.ids(&[HGNC_1, HGNC_2]);
    assert_eq!(
        w.identity(10),
        Report {
            identity: Identity::Ambiguous(both),
            context_empty: true
        }
    );
}

/// Identity is compared only between resolved mentions; an ambiguous one is
/// refused, never compared through its preferred candidate.
#[test]
fn ambiguous_mentions_are_refused_not_compared_by_preference() {
    let c = [
        cand(11, WM_A, WM, 1),
        cand(11, WM_B, WM, 2),
        cand(12, WM_A, WM, 1),
    ];
    let w = World::new(&c, &[], &[], &[11, 12]);
    assert_eq!(w.preference(11), Preference::One(ents(&[WM_A])));
    assert_eq!(w.same(11, 12), Err(Refusal::Ambiguous));
}

/// Every answer is independent of row order.
#[test]
fn every_answer_is_independent_of_row_order() {
    let cands = [
        cand(20, HGNC_1, HGNC, UNRANKED),
        cand(20, HGNC_2, HGNC, UNRANKED),
        cand(20, HGNC_1, HGNC, UNRANKED),
        cand(21, MAP2K1_HGNC, HGNC, 1),
        cand(21, MAP2K1_UP, UP, 2),
    ];
    let ctx = [(20, HGNC_1)];
    let maps = [(MAP2K1_HGNC, CLASS_MAP2K1), (MAP2K1_UP, CLASS_MAP2K1)];
    let answers = |c: &[Cand], m: &[(u32, u32)]| {
        let w = World::new(c, &ctx, m, &[20, 21]);
        (
            w.identity(20),
            w.preference(20),
            w.identity(21),
            w.preference(21),
        )
    };
    let want = answers(&cands, &maps);
    let (mut c, mut m) = (cands, maps);
    for k in 0..c.len() {
        c.rotate_left(1);
        if k % 2 == 0 {
            c.reverse();
            m.reverse();
        }
        assert_eq!(answers(&c, &m), want);
    }
    let mut w = World::new(&cands, &ctx, &maps, &[20, 21]);
    let (h1, class) = (w.ids(&[HGNC_1]), w.ids(&[CLASS_MAP2K1]));
    assert_eq!(want.0.identity, Identity::Resolved(h1));
    assert_eq!(want.2.identity, Identity::Resolved(class));
}
