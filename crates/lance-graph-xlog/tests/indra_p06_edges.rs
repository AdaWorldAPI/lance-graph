//! IND-P06 (D-INDRA-POLYFILL-0): CoGEx statement → graph edges.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`,
//! `sources/indra_db/__init__.py:107-215`, grounding walk `:455-467`):
//! one `indra_rel` edge per binary statement (subject → object); a Complex
//! of at most three members becomes one edge per ordered member pair
//! (`itertools.permutations`); a larger Complex, every Conversion, a
//! statement with fewer than two real agents and a statement with any
//! ungrounded agent produce no edge; a repeated statement hash is read once.
//! An agent's grounding is the first namespace in INDRA's default order that
//! is present, even when its id is empty.
//!
//! Executed on the fixture below (`ind_p06_edges.py`, Python, the processor
//! loaded without the package `__init__`), upstream yields ten edges: s1 one,
//! s2 six, s3 two (A → A twice), s8 one (`HGNC:` → B). The native law reads
//! two of them differently:
//! - the homodimer Complex(A, A) projects its self-pair once: the native
//!   pair count of a Complex is over its distinct member entities;
//! - an agent with HGNC `''` and UP `P1` is grounded as UP:P1: native
//!   grounding skips an empty id, as INDRA's own `get_grounding` does
//!   (IND-P02 G06, executed).
//!
//! Shape: every role (SUBJ, OBJ, MEMBER, FROM, TO) is its own relation from
//! statement to agent; every namespace is its own relation from agent to
//! entity (`GROUND_HGNC`, `GROUND_UP`), and INDRA's namespace order is which
//! relation is read first. Statement kinds and the empty ids are stored sets.
//! No row carries a role, a kind or a namespace. Every answer is a fold: a
//! statement's endpoint entities are a set expression (`reach`, `reach_back`)
//! inside `Cube::set_mask`, its agent multiplicity is `Cube::column_counts`,
//! and its edge count is computed from those. No edge pair is built.
//!
//! The member cap of three is a parameter, not a defect. A statement that
//! yields no edge is still a statement: the native law reports its reason.
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, SetExpr};

const TILE: u32 = 5;

// Relations.
const SUBJ: u32 = 0;
const OBJ: u32 = 1;
const MEMBER: u32 = 2;
const FROM: u32 = 3;
const TO: u32 = 4;
const GROUND_HGNC: u32 = 5;
const GROUND_UP: u32 = 6;
const ROLES: [u32; 5] = [SUBJ, OBJ, MEMBER, FROM, TO];

// Statements s1..s9.
const STMTS: [u32; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

// Agents.
const AG_A: u32 = 31;
const AG_B: u32 = 32;
const AG_C: u32 = 33;
const AG_D: u32 = 34;
const AG_UNG: u32 = 35; // no grounding at all
const AG_EMPTY: u32 = 36; // HGNC '' and UP P1

// Entities.
const HGNC_A: u32 = 41;
const HGNC_B: u32 = 42;
const HGNC_C: u32 = 43;
const HGNC_D: u32 = 44;
const HGNC_EMPTY: u32 = 45; // the node `HGNC:`
const UP_P1: u32 = 46;

/// Role incidences `(statement, agent)`, intake order; s1 is repeated as a
/// second row with the same id.
fn roles() -> [Vec<(u32, u32)>; 5] {
    [
        // SUBJ
        vec![
            (1, AG_A),
            (5, AG_A),
            (6, AG_A),
            (7, AG_A),
            (8, AG_EMPTY),
            (1, AG_A),
        ],
        // OBJ
        vec![(1, AG_B), (7, AG_UNG), (8, AG_B), (9, AG_B), (1, AG_B)],
        // MEMBER
        vec![
            (2, AG_A),
            (2, AG_B),
            (2, AG_C),
            (3, AG_A),
            (3, AG_A),
            (4, AG_A),
            (4, AG_B),
            (4, AG_C),
            (4, AG_D),
        ],
        // FROM
        vec![(5, AG_B)],
        // TO
        vec![(5, AG_C)],
    ]
}

fn groundings() -> [Vec<(u32, u32)>; 2] {
    [
        vec![
            (AG_A, HGNC_A),
            (AG_B, HGNC_B),
            (AG_C, HGNC_C),
            (AG_D, HGNC_D),
            (AG_EMPTY, HGNC_EMPTY),
        ],
        vec![(AG_EMPTY, UP_P1)],
    ]
}

const BINARY: [u32; 5] = [1, 6, 7, 8, 9];
const COMPLEX: [u32; 3] = [2, 3, 4];
const CONVERSION: [u32; 1] = [5];
const EMPTY_IDS: [u32; 1] = [HGNC_EMPTY];

// Stored sets: one per statement (index s - 1), then the kinds and the
// empty ids.
const SET_COMPLEX: u32 = 10;
const SET_CONVERSION: u32 = 11;
const SET_EMPTY: u32 = 12;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Law {
    /// Upstream: the first namespace present, empty or not; a Complex's
    /// pairs are over its member list positions.
    Upstream,
    /// Native: the first namespace with a non-empty id; a Complex's pairs
    /// are over its distinct member entities.
    Native,
}

struct Edges {
    t: MapTable,
    cube: Cube,
}

fn edges(reverse: bool) -> Edges {
    let mut ids: Vec<u64> = STMTS
        .iter()
        .chain(&[AG_A, AG_B, AG_C, AG_D, AG_UNG, AG_EMPTY])
        .chain(&[HGNC_A, HGNC_B, HGNC_C, HGNC_D, HGNC_EMPTY, UP_P1])
        .map(|&v| u64::from(v))
        .collect();
    ids.sort_unstable();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let [mut s, mut o, mut m, mut f, mut to] = roles();
    let [mut gh, mut gu] = groundings();
    if reverse {
        for r in [&mut s, &mut o, &mut m, &mut f, &mut to, &mut gh, &mut gu] {
            r.reverse();
        }
    }
    let rels: [&[(u32, u32)]; 7] = [&s, &o, &m, &f, &to, &gh, &gu];
    let mut cube = Cube::new(&t, &t.seal(), TILE, &rels).unwrap();
    for &st in &STMTS {
        cube.add_set(&t, &[st]).unwrap();
    }
    for set in [&BINARY[..], &COMPLEX, &CONVERSION, &EMPTY_IDS] {
        cube.add_set(&t, set).unwrap();
    }
    Edges { t, cube }
}

fn col(rel: u32, c: u8) -> SetExpr {
    SetExpr::column(rel, c)
}

/// The members of `x` a relation's column 0 holds, mapped to its column 1.
fn step(rel: u32, x: SetExpr) -> SetExpr {
    let held = SetExpr::and(x.clone(), col(rel, 0));
    SetExpr::and_not(SetExpr::reach(rel, held, col(rel, 1)), x)
}

/// The set of statement `s`.
fn stmt(s: u32) -> SetExpr {
    SetExpr::Set(s - 1)
}

/// The agents of statement `s` in role `rel`.
fn agents(s: u32, rel: u32) -> SetExpr {
    SetExpr::and_not(SetExpr::reach(rel, stmt(s), col(rel, 1)), stmt(s))
}

/// The agents of `x` whose HGNC grounding the law accepts.
fn hgnc_agents(law: Law, x: SetExpr) -> SetExpr {
    match law {
        Law::Upstream => SetExpr::and(x, col(GROUND_HGNC, 0)),
        Law::Native => {
            let ok = SetExpr::and_not(col(GROUND_HGNC, 1), SetExpr::Set(SET_EMPTY));
            SetExpr::and(x, SetExpr::reach_back(GROUND_HGNC, ok, col(GROUND_HGNC, 0)))
        }
    }
}

/// The entities the agents of `x` ground to under `law`: HGNC first, then UP
/// for the agents HGNC did not ground.
fn ground(law: Law, x: SetExpr) -> SetExpr {
    let h = hgnc_agents(law, x.clone());
    let rest = SetExpr::and_not(x, h.clone());
    SetExpr::or(step(GROUND_HGNC, h), step(GROUND_UP, rest))
}

/// The agents of `x` the law grounds to nothing.
fn ungrounded(law: Law, x: SetExpr) -> SetExpr {
    let h = hgnc_agents(law, x.clone());
    SetExpr::and_not(SetExpr::and_not(x, h), col(GROUND_UP, 0))
}

impl Edges {
    fn mask(&self, e: &SetExpr) -> Vec<u64> {
        self.cube.set_mask(&self.t, e).unwrap()
    }

    fn size(&self, e: &SetExpr) -> i64 {
        self.mask(e).iter().map(|w| i64::from(w.count_ones())).sum()
    }

    fn ids(&mut self, ids: &[u32]) -> Vec<u64> {
        let s = self.cube.add_set(&self.t, ids).unwrap();
        self.mask(&SetExpr::Set(s))
    }

    /// Role incidences of statement `s`, repeats counted.
    fn incidences(&mut self, s: u32, rel: u32) -> i64 {
        let scan = self.cube.scan(rel).unwrap();
        let b = self.cube.bind(&self.t, scan, 0, s).unwrap();
        self.cube.column_counts(&self.t, b, 1).unwrap().iter().sum()
    }

    fn is(&self, s: u32, kind: u32) -> bool {
        self.size(&SetExpr::and(stmt(s), SetExpr::Set(kind))) > 0
    }

    /// Why statement `s` projects no edge under `law`, if it does not.
    fn refused(&mut self, s: u32, law: Law, cap: i64) -> Option<NoEdge> {
        if self.is(s, SET_CONVERSION) {
            return Some(NoEdge::Conversion);
        }
        let n: i64 = ROLES.iter().map(|&r| self.incidences(s, r)).sum();
        if n < 2 {
            return Some(NoEdge::FewerThanTwoAgents);
        }
        let lost: i64 = ROLES
            .iter()
            .map(|&r| self.size(&ungrounded(law, agents(s, r))))
            .sum();
        if lost > 0 {
            return Some(NoEdge::Ungrounded);
        }
        if law == Law::Upstream && self.is(s, SET_COMPLEX) && self.incidences(s, MEMBER) > cap {
            return Some(NoEdge::OverCap);
        }
        None
    }

    /// The edges statement `s` projects under `law`.
    fn edge_count(&mut self, s: u32, law: Law, cap: i64) -> i64 {
        if self.refused(s, law, cap).is_some() {
            return 0;
        }
        if self.is(s, SET_COMPLEX) {
            return match law {
                Law::Upstream => {
                    let l = self.incidences(s, MEMBER);
                    l * (l - 1)
                }
                Law::Native => {
                    let k = self.size(&ground(law, agents(s, MEMBER)));
                    if k == 1 {
                        1
                    } else {
                        k * (k - 1)
                    }
                }
            };
        }
        let subj = self.size(&ground(law, agents(s, SUBJ)));
        let obj = self.size(&ground(law, agents(s, OBJ)));
        subj * obj
    }

    /// The endpoint entities of statement `s` in role `rel` under `law`.
    fn endpoint(&self, s: u32, rel: u32, law: Law) -> Vec<u64> {
        self.mask(&ground(law, agents(s, rel)))
    }
}

/// Why a statement projected no edge.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum NoEdge {
    Conversion,
    FewerThanTwoAgents,
    Ungrounded,
    OverCap,
}

/// Executed upstream edges per statement s1..s9 (ten in all).
const UPSTREAM_EXECUTED: [i64; 9] = [1, 6, 2, 0, 0, 0, 0, 1, 0];

fn counts(e: &mut Edges, law: Law, cap: i64) -> [i64; 9] {
    STMTS.map(|s| e.edge_count(s, law, cap))
}

#[test]
fn parity_adapter_reproduces_the_executed_edges() {
    let mut e = edges(false);
    assert_eq!(counts(&mut e, Law::Upstream, 3), UPSTREAM_EXECUTED);
    assert_eq!(UPSTREAM_EXECUTED.iter().sum::<i64>(), 10);
    // s8's executed edge is `HGNC:` -> B; s2's members are A, B and C on
    // both ends.
    let (empty, b) = (e.ids(&[HGNC_EMPTY]), e.ids(&[HGNC_B]));
    assert_eq!(e.endpoint(8, SUBJ, Law::Upstream), empty);
    assert_eq!(e.endpoint(8, OBJ, Law::Upstream), b);
    let abc = e.ids(&[HGNC_A, HGNC_B, HGNC_C]);
    assert_eq!(e.endpoint(2, MEMBER, Law::Upstream), abc);
}

#[test]
fn a_homodimer_yields_its_self_pair_once() {
    let mut e = edges(false);
    assert_eq!(e.edge_count(3, Law::Upstream, 3), 2);
    assert_eq!(e.edge_count(3, Law::Native, 3), 1);
    let a = e.ids(&[HGNC_A]);
    assert_eq!(e.endpoint(3, MEMBER, Law::Native), a);
}

#[test]
fn an_empty_id_is_skipped_by_native_grounding() {
    let mut e = edges(false);
    let up = e.ids(&[UP_P1]);
    assert_eq!(e.endpoint(8, SUBJ, Law::Native), up);
    assert_eq!(e.edge_count(8, Law::Native, 3), 1);
    // No native endpoint of any statement is an empty id.
    for s in STMTS {
        for r in ROLES {
            let hit = SetExpr::and(ground(Law::Native, agents(s, r)), SetExpr::Set(SET_EMPTY));
            assert_eq!(e.size(&hit), 0, "s{s} role {r}");
        }
    }
}

/// Without the cap, a four-member Complex projects its twelve ordered pairs;
/// with the cap the adapter drops it. Policy, asserted both ways.
#[test]
fn the_member_cap_is_a_parameter() {
    let mut e = edges(false);
    assert_eq!(e.edge_count(4, Law::Native, 3), 12);
    assert_eq!(e.edge_count(4, Law::Upstream, 3), 0);
    assert_eq!(e.refused(4, Law::Upstream, 3), Some(NoEdge::OverCap));
    assert_eq!(e.edge_count(4, Law::Upstream, 4), 12);
}

/// Statements without an edge are reported with a reason, not dropped
/// silently.
#[test]
fn statements_without_an_edge_are_reported() {
    let mut e = edges(false);
    let reasons = STMTS.map(|s| e.refused(s, Law::Native, 3));
    assert_eq!(
        reasons,
        [
            None,
            None,
            None,
            None,
            Some(NoEdge::Conversion),
            Some(NoEdge::FewerThanTwoAgents),
            Some(NoEdge::Ungrounded),
            None,
            Some(NoEdge::FewerThanTwoAgents),
        ]
    );
    for (s, r) in STMTS.iter().zip(reasons) {
        assert_eq!(r.is_some(), e.edge_count(*s, Law::Native, 3) == 0, "s{s}");
    }
}

/// Native and upstream agree everywhere the two readings coincide; a
/// repeated statement row is read once by both.
#[test]
fn native_agrees_with_upstream_off_the_two_findings() {
    let mut e = edges(false);
    let native = counts(&mut e, Law::Native, 3);
    let up = counts(&mut e, Law::Upstream, 3);
    for (i, s) in STMTS.iter().enumerate() {
        if ![3, 4].contains(s) {
            assert_eq!(native[i], up[i], "s{s}");
        }
    }
    assert_eq!((native[0], up[0]), (1, 1), "s1 is read once");
    assert_eq!(e.incidences(1, SUBJ), 2, "s1's row is held twice");
}

/// Every answer is independent of row order.
#[test]
fn edges_are_independent_of_row_order() {
    let mut a = edges(false);
    let mut b = edges(true);
    for law in [Law::Upstream, Law::Native] {
        assert_eq!(counts(&mut a, law, 3), counts(&mut b, law, 3));
        for s in STMTS {
            for r in ROLES {
                assert_eq!(a.endpoint(s, r, law), b.endpoint(s, r, law));
            }
        }
    }
}
