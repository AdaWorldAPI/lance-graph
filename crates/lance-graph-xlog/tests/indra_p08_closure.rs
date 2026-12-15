//! IND-P08 (D-INDRA-POLYFILL-0): `isa`/`partof` closure under cycles.
//!
//! Three upstream readings of one ontology, executed (`ind_p08_closure.py`):
//! - INDRA `IndraOntology.get_parents` / `get_children`
//!   (`indra/ontology/ontology_graph.py:282-302`): a breadth-first walk that
//!   returns `visited - {source}`. Never reflexive, even on a cycle.
//! - INDRA `isa_or_partof(x, y)` (`:195-221`): without a prebuilt closure it
//!   runs `_check_path`, whose walk tests `child == target` before the
//!   visited set, so `x isa x` is true when x lies on a cycle. After
//!   `_build_transitive_closure` it is a lookup in a set built from
//!   `get_parents`, which never holds `(x, x)`: false. One method, two
//!   answers, depending on whether a cache was built.
//! - CoGEx `Neo4jClient.get_successors` / `get_predecessors`
//!   (`client/neo4j_client.py:769-848`, CoGEx `f642c1c`), run against a local
//!   Neo4j 5.26 server: `[:isa|partof*1..]` with `RETURN DISTINCT`. Cypher
//!   paths never reuse a relationship but may revisit a node, so a node on a
//!   cycle is its own ancestor. Without `DISTINCT` the same pattern is a bag
//!   with a node once per path.
//!
//! The native law is `Cube::closure` (`edge⁺`): reflexivity follows the data
//! and matches CoGEx's distinct reading. The irreflexive reading INDRA's walk
//! gives is a second, named reading (closure without its diagonal), not a
//! cache-dependent change of the first. Edges of another type (`xref`) are a
//! separate relation and never enter the closure.
//!
//! Fixture: A isa B, B isa C, C partof A (a cycle), D isa B and D isa A (two
//! parents, so paths branch), E isa E (a self-loop), D xref F. Nothing here mints an entity, a classid or a
//! registry entry.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Closure, Cube};

const TILE: u32 = 5;

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const E: u32 = 5;
const F: u32 = 6;
const NODES: [u32; 6] = [A, B, C, D, E, F];

const ISA: u8 = 0;
const PARTOF: u8 = 1;
const XREF: u8 = 2;

/// `(child, parent, type)`: edges point from the narrower term up.
fn edges() -> Vec<(u32, u32, u8)> {
    vec![
        (A, B, ISA),
        (B, C, ISA),
        (C, A, PARTOF),
        (D, B, ISA),
        (D, A, ISA),
        (E, E, ISA),
        (D, F, XREF),
    ]
}

/// `edge⁺` over the `isa`/`partof` edges, on the cube. Relation 0 is the
/// hierarchy; `xref` is relation 1 and never read here.
fn closure(edges: &[(u32, u32, u8)]) -> (MapTable, Closure) {
    let ids: Vec<u64> = NODES.iter().map(|&n| u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let hier: Vec<(u32, u32)> = edges
        .iter()
        .filter(|e| e.2 == ISA || e.2 == PARTOF)
        .map(|e| (e.0, e.1))
        .collect();
    let other: Vec<(u32, u32)> = edges
        .iter()
        .filter(|e| e.2 == XREF)
        .map(|e| (e.0, e.1))
        .collect();
    let cube = Cube::new(&t, &t.seal(), TILE, &[hier.as_slice(), other.as_slice()]).unwrap();
    let (c, _) = cube.closure(&t, 0).unwrap();
    (t, c)
}

/// Ids are 1..=6 and the map is sorted, so position = id - 1.
fn pos(n: u32) -> u8 {
    (n - 1) as u8
}

/// Native: everything `n` reaches upward.
fn up(c: &Closure, n: u32) -> BTreeSet<u32> {
    NODES
        .iter()
        .copied()
        .filter(|&m| c.contains(pos(n), pos(m)))
        .collect()
}

/// Native: everything that reaches `n`.
fn down(c: &Closure, n: u32) -> BTreeSet<u32> {
    NODES
        .iter()
        .copied()
        .filter(|&m| c.contains(pos(m), pos(n)))
        .collect()
}

/// The named irreflexive reading: the closure without its diagonal.
fn strict(set: BTreeSet<u32>, n: u32) -> BTreeSet<u32> {
    set.into_iter().filter(|&m| m != n).collect()
}

fn s(v: &[u32]) -> BTreeSet<u32> {
    v.iter().copied().collect()
}

/// Upstream INDRA walk, reproduced: breadth-first over `isa`/`partof`,
/// `visited - {source}`.
fn indra_parents(edges: &[(u32, u32, u8)], n: u32) -> BTreeSet<u32> {
    let mut visited = BTreeSet::from([n]);
    let mut queue = std::collections::VecDeque::from([n]);
    while let Some(x) = queue.pop_front() {
        for &(a, b, ty) in edges {
            if a == x && ty != XREF && visited.insert(b) {
                queue.push_back(b);
            }
        }
    }
    visited.remove(&n);
    visited
}

/// Upstream `isa_or_partof` without a closure, reproduced: the walk returns
/// as soon as a child equals the target, before the visited check.
fn indra_check_path(edges: &[(u32, u32, u8)], x: u32, y: u32) -> bool {
    let mut visited = BTreeSet::from([x]);
    let mut queue = std::collections::VecDeque::from([x]);
    while let Some(p) = queue.pop_front() {
        for &(a, b, ty) in edges {
            if a != p || ty == XREF {
                continue;
            }
            if b == y {
                return true;
            }
            if visited.insert(b) {
                queue.push_back(b);
            }
        }
    }
    false
}

/// Upstream `isa_or_partof` after `_build_transitive_closure`: membership in
/// the pairs `get_parents` yields.
fn indra_closure_lookup(edges: &[(u32, u32, u8)], x: u32, y: u32) -> bool {
    indra_parents(edges, x).contains(&y)
}

/// Upstream Cypher `[:isa|partof*1..]` without `DISTINCT`, reproduced: one
/// row per path that never reuses a relationship.
fn cypher_bag(edges: &[(u32, u32, u8)], n: u32) -> Vec<u32> {
    fn walk(edges: &[(u32, u32, u8)], at: u32, used: &mut Vec<bool>, out: &mut Vec<u32>) {
        for (i, &(a, b, ty)) in edges.iter().enumerate() {
            if a == at && ty != XREF && !used[i] {
                out.push(b);
                used[i] = true;
                walk(edges, b, used, out);
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    walk(edges, n, &mut vec![false; edges.len()], &mut out);
    out.sort_unstable();
    out
}

#[test]
fn native_closure_reproduces_the_executed_cypher_distinct_reading() {
    let (_, c) = closure(&edges());
    for n in [A, B, C] {
        assert_eq!(up(&c, n), s(&[A, B, C]), "successors of {n}");
        assert_eq!(down(&c, n), s(&[A, B, C, D]), "predecessors of {n}");
    }
    assert_eq!(up(&c, D), s(&[A, B, C]));
    assert!(down(&c, D).is_empty());
    assert_eq!((up(&c, E), down(&c, E)), (s(&[E]), s(&[E])));
}

#[test]
fn parity_adapters_reproduce_the_executed_indra_walk() {
    let e = edges();
    let executed = [
        (A, s(&[B, C])),
        (B, s(&[A, C])),
        (C, s(&[A, B])),
        (D, s(&[A, B, C])),
        (E, s(&[])),
    ];
    for (n, want) in executed {
        assert_eq!(indra_parents(&e, n), want, "parents of {n}");
    }
    // The closure INDRA builds from that walk has nine pairs.
    let pairs: usize = NODES.iter().map(|&n| indra_parents(&e, n).len()).sum();
    assert_eq!(pairs, 9);
}

/// The two INDRA modes disagree exactly on the diagonal of nodes that lie on
/// a cycle; the native law gives each reading once, by name.
#[test]
fn isa_or_partof_depends_on_whether_the_closure_was_built() {
    let e = edges();
    let (_, c) = closure(&e);
    let mut differ = BTreeSet::new();
    for &x in &NODES {
        for &y in &NODES {
            let walk = indra_check_path(&e, x, y);
            let cached = indra_closure_lookup(&e, x, y);
            // Executed values, both modes.
            assert_eq!(walk, c.contains(pos(x), pos(y)), "walk {x} {y}");
            assert_eq!(cached, strict(up(&c, x), x).contains(&y), "cache {x} {y}");
            if walk != cached {
                differ.insert((x, y));
            }
        }
    }
    assert_eq!(differ, BTreeSet::from([(A, A), (B, B), (C, C), (E, E)]));
}

/// Reflexivity follows the data: exactly the nodes on a cycle reach
/// themselves; D, which only points into the cycle, does not.
#[test]
fn a_node_reaches_itself_only_on_a_cycle() {
    let (_, c) = closure(&edges());
    let reflexive: BTreeSet<u32> = NODES
        .iter()
        .copied()
        .filter(|&n| c.contains(pos(n), pos(n)))
        .collect();
    assert_eq!(reflexive, s(&[A, B, C, E]));
    for n in [A, B, C, D, E] {
        assert!(!strict(up(&c, n), n).contains(&n));
    }
}

/// The bag reading counts paths: D has two parents on the cycle, and each
/// branch goes around it, revisiting nodes.
#[test]
fn the_bag_reading_counts_paths_not_nodes() {
    let e = edges();
    assert_eq!(cypher_bag(&e, D), vec![A, A, A, B, B, B, C, C]);
    let (_, c) = closure(&e);
    let distinct: BTreeSet<u32> = cypher_bag(&e, D).into_iter().collect();
    assert_eq!(distinct, up(&c, D));
}

/// `xref` is another relation: F is reached by nothing.
#[test]
fn edges_of_another_type_do_not_enter_the_closure() {
    let (_, c) = closure(&edges());
    assert!(down(&c, F).is_empty() && up(&c, F).is_empty());
    assert!(!indra_check_path(&edges(), D, F));
}

#[test]
fn the_closure_is_independent_of_edge_order() {
    let mut e = edges();
    let (_, want) = closure(&e);
    e.reverse();
    let (_, got) = closure(&e);
    assert_eq!(got.rows(), want.rows());
}
