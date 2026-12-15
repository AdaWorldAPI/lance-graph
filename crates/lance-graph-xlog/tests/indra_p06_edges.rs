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
//! Executed on the fixture below (`ind_p06_edges.py`, the processor loaded
//! without the package `__init__`), upstream yields ten edges. Two of them
//! are read differently by the native law:
//! - the homodimer Complex(A, A) yields the self-edge A → A twice for one
//!   statement; native, a statement's pair view is a set, so once (the
//!   member multiplicity stays in the member rows);
//! - an agent with HGNC `''` and UP `P1` is grounded as HGNC with an empty id;
//!   native grounding skips an empty id, as INDRA's own `get_grounding` does
//!   (IND-P02 G06, executed), and gives UP:P1.
//!
//! The member cap of three is a parameter, not a defect: the parity adapter
//! uses it, the native law does not need it. Statements that yield no edge
//! are still statements: the native law keeps their role rows and reports
//! why no edge was projected.
//!
//! Distinct (statement, role, entity) rows are grouped on the cube; ordered
//! pairs are enumerated over each statement's grouped members. Nothing here
//! mints an entity, a classid or a registry entry.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 5;

// Roles.
const SUBJ: u32 = 201;
const OBJ: u32 = 202;
const MEMBER: u32 = 203;
const FROM: u32 = 204;
const TO: u32 = 205;

// Statement kinds.
const BINARY: u32 = 211;
const COMPLEX: u32 = 212;
const CONVERSION: u32 = 213;

// Namespace ranks in INDRA's default order.
const HGNC: u32 = 3;
const UP: u32 = 4;

/// An agent's groundings `(namespace rank, id)`; id `0` is an empty id.
/// An agent with no groundings is ungrounded.
#[derive(Clone)]
struct Agent(Vec<(u32, u32)>);

fn hgnc(id: u32) -> Agent {
    Agent(vec![(HGNC, id)])
}

/// One statement: kind and its (role, agent) incidences.
struct Stmt {
    id: u32,
    kind: u32,
    roles: Vec<(u32, Agent)>,
}

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const P1: u32 = 50;

/// The executed fixture: statement ids follow the oracle's s1..s9; s1 is
/// also repeated as a second row with the same id.
fn fixture() -> Vec<Stmt> {
    let s = |id, kind, roles: Vec<(u32, Agent)>| Stmt { id, kind, roles };
    let empty_hgnc = Agent(vec![(HGNC, 0), (UP, P1)]);
    vec![
        s(1, BINARY, vec![(SUBJ, hgnc(A)), (OBJ, hgnc(B))]),
        s(
            2,
            COMPLEX,
            vec![(MEMBER, hgnc(A)), (MEMBER, hgnc(B)), (MEMBER, hgnc(C))],
        ),
        s(3, COMPLEX, vec![(MEMBER, hgnc(A)), (MEMBER, hgnc(A))]),
        s(
            4,
            COMPLEX,
            vec![
                (MEMBER, hgnc(A)),
                (MEMBER, hgnc(B)),
                (MEMBER, hgnc(C)),
                (MEMBER, hgnc(D)),
            ],
        ),
        s(
            5,
            CONVERSION,
            vec![(SUBJ, hgnc(A)), (FROM, hgnc(B)), (TO, hgnc(C))],
        ),
        s(6, BINARY, vec![(SUBJ, hgnc(A))]),
        s(7, BINARY, vec![(SUBJ, hgnc(A)), (OBJ, Agent(vec![]))]),
        s(8, BINARY, vec![(SUBJ, empty_hgnc), (OBJ, hgnc(B))]),
        s(9, BINARY, vec![(OBJ, hgnc(B))]),
        s(1, BINARY, vec![(SUBJ, hgnc(A)), (OBJ, hgnc(B))]),
    ]
}

/// An edge `(statement, (ns, id) → (ns, id))`.
type Edge = (u32, (u32, u32), (u32, u32));

/// Upstream grounding walk: the first namespace present, empty or not.
fn ground_upstream(a: &Agent) -> Option<(u32, u32)> {
    a.0.iter().copied().min_by_key(|&(ns, _)| ns)
}

/// Native grounding: the first namespace with a non-empty id.
fn ground_native(a: &Agent) -> Option<(u32, u32)> {
    a.0.iter()
        .copied()
        .filter(|&(_, id)| id != 0)
        .min_by_key(|&(ns, _)| ns)
}

/// Group `rows` `[stmt, role, ns, id]` on the cube by all four columns;
/// returns the distinct rows in id order.
fn distinct(rows: &[[u32; 4]]) -> Vec<[u32; 4]> {
    if rows.is_empty() {
        return Vec::new();
    }
    let mut ids: Vec<u64> = rows.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 4, &refs).unwrap();
    let g = cube.nary_groups(&t, id, &[0, 1, 2, 3], 4).unwrap();
    (0..g.len())
        .map(|b| rows[g.bucket(b).unwrap().1[0] as usize])
        .collect()
}

/// Why a statement projected no edge.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum NoEdge {
    Conversion,
    FewerThanTwoAgents,
    Ungrounded,
    OverCap,
}

/// Upstream's reading, reproduced: the parity adapter.
fn upstream_edges(stmts: &[Stmt], cap: usize) -> Vec<Edge> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for s in stmts {
        if !seen.insert(s.id) || s.kind == CONVERSION {
            continue;
        }
        let g: Vec<Option<(u32, u32)>> = s.roles.iter().map(|(_, a)| ground_upstream(a)).collect();
        if g.len() < 2 || g.iter().any(Option::is_none) {
            continue;
        }
        let g: Vec<(u32, u32)> = g.into_iter().flatten().collect();
        if s.kind == COMPLEX {
            if g.len() > cap {
                continue;
            }
            for i in 0..g.len() {
                for j in 0..g.len() {
                    if i != j {
                        out.push((s.id, g[i], g[j]));
                    }
                }
            }
        } else if g.len() == 2 {
            out.push((s.id, g[0], g[1]));
        }
    }
    out
}

/// The native law: statements are role rows; the edge view is a set of
/// ordered pairs per statement, projected from grouped rows.
fn native_edges(stmts: &[Stmt]) -> (BTreeSet<Edge>, Vec<(u32, NoEdge)>) {
    let mut rows = Vec::new();
    let mut refused = BTreeSet::new();
    for s in stmts {
        for (role, a) in &s.roles {
            match ground_native(a) {
                Some((ns, id)) => rows.push([s.id, *role, ns, id]),
                None => {
                    refused.insert((s.id, NoEdge::Ungrounded));
                }
            }
        }
        if s.kind == CONVERSION {
            refused.insert((s.id, NoEdge::Conversion));
        } else if s.roles.len() < 2 {
            refused.insert((s.id, NoEdge::FewerThanTwoAgents));
        }
    }
    let rows = distinct(&rows);
    let kind = |id: u32| stmts.iter().find(|s| s.id == id).unwrap().kind;
    let refused_ids: BTreeSet<u32> = refused.iter().map(|(s, _)| *s).collect();
    let mut edges = BTreeSet::new();
    let ids: BTreeSet<u32> = rows.iter().map(|r| r[0]).collect();
    for sid in ids.difference(&refused_ids) {
        let at = |role: u32| -> Vec<(u32, u32)> {
            rows.iter()
                .filter(|r| r[0] == *sid && r[1] == role)
                .map(|r| (r[2], r[3]))
                .collect()
        };
        match kind(*sid) {
            COMPLEX => {
                let m = at(MEMBER);
                // A homodimer has one distinct member: its self-pair.
                if m.len() == 1 {
                    edges.insert((*sid, m[0], m[0]));
                }
                for x in &m {
                    for y in &m {
                        if x != y {
                            edges.insert((*sid, *x, *y));
                        }
                    }
                }
            }
            _ => {
                for s in at(SUBJ) {
                    for o in at(OBJ) {
                        edges.insert((*sid, s, o));
                    }
                }
            }
        }
    }
    (edges, refused.into_iter().collect())
}

fn e(s: u32, a: u32, b: u32) -> Edge {
    (s, (HGNC, a), (HGNC, b))
}

/// Executed upstream edges, in yield order.
fn upstream_executed() -> Vec<Edge> {
    vec![
        e(1, A, B),
        e(2, A, B),
        e(2, A, C),
        e(2, B, A),
        e(2, B, C),
        e(2, C, A),
        e(2, C, B),
        e(3, A, A),
        e(3, A, A),
        (8, (HGNC, 0), (HGNC, B)),
    ]
}

#[test]
fn parity_adapter_reproduces_the_executed_edges() {
    assert_eq!(upstream_edges(&fixture(), 3), upstream_executed());
}

#[test]
fn a_homodimer_yields_its_self_pair_once() {
    let (native, _) = native_edges(&fixture());
    let up = upstream_executed();
    assert_eq!(up.iter().filter(|x| **x == e(3, A, A)).count(), 2);
    assert_eq!(native.iter().filter(|x| **x == e(3, A, A)).count(), 1);
}

#[test]
fn an_empty_id_is_skipped_by_native_grounding() {
    let (native, _) = native_edges(&fixture());
    assert!(native.contains(&(8, (UP, P1), (HGNC, B))));
    assert!(!native.iter().any(|&(_, s, o)| s.1 == 0 || o.1 == 0));
    assert!(upstream_executed().contains(&(8, (HGNC, 0), (HGNC, B))));
}

/// Without the cap, a four-member Complex projects its twelve ordered pairs;
/// with the cap the adapter drops it. Policy, asserted both ways.
#[test]
fn the_member_cap_is_a_parameter() {
    let (native, _) = native_edges(&fixture());
    assert_eq!(native.iter().filter(|x| x.0 == 4).count(), 12);
    assert_eq!(
        upstream_edges(&fixture(), 3)
            .iter()
            .filter(|x| x.0 == 4)
            .count(),
        0
    );
    assert_eq!(
        upstream_edges(&fixture(), 4)
            .iter()
            .filter(|x| x.0 == 4)
            .count(),
        12
    );
}

/// Statements without an edge are reported with a reason, not dropped
/// silently.
#[test]
fn statements_without_an_edge_are_reported() {
    let (native, refused) = native_edges(&fixture());
    assert_eq!(
        refused,
        vec![
            (5, NoEdge::Conversion),
            (6, NoEdge::FewerThanTwoAgents),
            (7, NoEdge::Ungrounded),
            (9, NoEdge::FewerThanTwoAgents),
        ]
    );
    for sid in [5, 6, 7, 9] {
        assert!(!native.iter().any(|x| x.0 == sid));
    }
    // A statement that yields an edge is never in the refusals.
    assert!(!refused.iter().any(|(s, _)| [1, 2, 3, 4, 8].contains(s)));
}

/// Native and upstream agree everywhere the two readings coincide.
#[test]
fn native_agrees_with_upstream_off_the_two_findings() {
    let (native, _) = native_edges(&fixture());
    let up: BTreeSet<Edge> = upstream_executed()
        .into_iter()
        .filter(|x| x.0 != 8)
        .collect();
    let native_off: BTreeSet<Edge> = native
        .into_iter()
        .filter(|x| x.0 != 8 && x.0 != 4)
        .collect();
    assert_eq!(native_off, up);
}

/// The edge set is independent of row order.
#[test]
fn edges_are_independent_of_statement_order() {
    let mut f = fixture();
    let want = native_edges(&f);
    f.reverse();
    assert_eq!(native_edges(&f), want);
}
