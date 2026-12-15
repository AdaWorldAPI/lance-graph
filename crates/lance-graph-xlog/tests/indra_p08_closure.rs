//! IND-P08 (D-INDRA-POLYFILL-0): `isa`/`partof` closure under cycles.
//!
//! Three upstream readings of one ontology:
//! - INDRA `IndraOntology.get_parents` / `get_children`
//!   (`indra/ontology/ontology_graph.py:282-302`), executed in Python: a
//!   breadth-first walk that returns `visited - {source}`. Never reflexive,
//!   even on a cycle.
//! - INDRA `isa_or_partof(x, y)` (`:195-221`), executed in Python: without a
//!   prebuilt closure it runs `_check_path`, whose walk tests
//!   `child == target` before the visited set, so `x isa x` is true when x
//!   lies on a cycle. After `_build_transitive_closure` it is a lookup in a
//!   set built from `get_parents`, which never holds `(x, x)`: false. One
//!   method, two answers, depending on whether a cache was built.
//! - CoGEx `Neo4jClient.get_successors` / `get_predecessors`
//!   (`client/neo4j_client.py:769-848`, CoGEx `f642c1c`), transcribed from
//!   the Cypher text, not executed here: `[:isa|partof*1..]` with
//!   `RETURN DISTINCT`. Cypher paths never reuse a relationship but may
//!   revisit a node, so a node on a cycle is its own ancestor.
//!
//! Shape: the hierarchy is one relation, its reversed reading (child of)
//! a second, declared at intake; `xref` is a third and is never read here.
//! Every node is a stored set. The native law is `Cube::closure` (`edge⁺`),
//! whose rows are masks: reflexivity follows the data and matches CoGEx's
//! distinct reading. INDRA's walk is `reach` from a node minus the node,
//! exactly `visited - {source}`; it is the named irreflexive reading, never a
//! cache-dependent change of the first. Every answer is a mask compared with
//! an expected mask; nothing is decoded into rows.
//!
//! Without `DISTINCT` the Cypher pattern is a bag with one row per path.
//! Enumerating paths is not a fold, so that reading is not reproduced here.
//!
//! Fixture: A isa B, B isa C, C partof A (a cycle), D isa B and D isa A, E
//! isa E (a self-loop), D xref F. Nothing here mints an entity, a classid or
//! a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, SetExpr};

const TILE: u32 = 5;

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const E: u32 = 5;
const F: u32 = 6;
const NODES: [u32; 6] = [A, B, C, D, E, F];

// Relations.
const UP: u32 = 0;
const DOWN: u32 = 1;

// Stored sets: one per node (index id - 1), then every node.
const ALL: u32 = 6;

/// The `isa`/`partof` edges, child to parent.
const HIERARCHY: [(u32, u32); 6] = [(A, B), (B, C), (C, A), (D, B), (D, A), (E, E)];
/// Edges of another type.
const XREF: [(u32, u32); 1] = [(D, F)];

struct Onto {
    t: MapTable,
    cube: Cube,
}

fn onto(reverse: bool) -> Onto {
    let ids: Vec<u64> = NODES.iter().map(|&n| u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut up = HIERARCHY.to_vec();
    if reverse {
        up.reverse();
    }
    let down: Vec<(u32, u32)> = up.iter().map(|&(c, p)| (p, c)).collect();
    let rels: [&[(u32, u32)]; 3] = [&up, &down, &XREF];
    let mut cube = Cube::new(&t, &t.seal(), TILE, &rels).unwrap();
    for n in NODES {
        cube.add_set(&t, &[n]).unwrap();
    }
    cube.add_set(&t, &NODES).unwrap();
    Onto { t, cube }
}

/// Ids are 1..=6 and the map is sorted, so position = id - 1.
fn bits(ids: &[u32]) -> u64 {
    ids.iter().fold(0, |m, &n| m | 1 << (n - 1))
}

fn node(n: u32) -> SetExpr {
    SetExpr::Set(n - 1)
}

impl Onto {
    /// `edge⁺` row of `n` along `rel`: native, and CoGEx's distinct reading.
    fn closure(&self, rel: u32, n: u32) -> u64 {
        let (c, _) = self.cube.closure(&self.t, rel).unwrap();
        c.rows()[(n - 1) as usize]
    }

    /// INDRA's walk along `rel`: everything reached, minus the start.
    fn walk(&self, rel: u32, n: u32) -> u64 {
        let e = SetExpr::and_not(SetExpr::reach(rel, node(n), SetExpr::Set(ALL)), node(n));
        self.cube.set_mask(&self.t, &e).unwrap()[0]
    }
}

#[test]
fn native_closure_is_the_cypher_distinct_reading() {
    let o = onto(false);
    for n in [A, B, C] {
        assert_eq!(o.closure(UP, n), bits(&[A, B, C]), "successors of {n}");
        assert_eq!(
            o.closure(DOWN, n),
            bits(&[A, B, C, D]),
            "predecessors of {n}"
        );
    }
    assert_eq!(o.closure(UP, D), bits(&[A, B, C]));
    assert_eq!(o.closure(DOWN, D), 0);
    assert_eq!(
        (o.closure(UP, E), o.closure(DOWN, E)),
        (bits(&[E]), bits(&[E]))
    );
}

#[test]
fn the_walk_reproduces_the_executed_indra_parents_and_children() {
    let o = onto(false);
    let parents = [
        (A, bits(&[B, C])),
        (B, bits(&[A, C])),
        (C, bits(&[A, B])),
        (D, bits(&[A, B, C])),
        (E, 0),
    ];
    for (n, want) in parents {
        assert_eq!(o.walk(UP, n), want, "parents of {n}");
    }
    let children = [
        (A, bits(&[B, C, D])),
        (B, bits(&[A, C, D])),
        (C, bits(&[A, B, D])),
        (D, 0),
        (E, 0),
    ];
    for (n, want) in children {
        assert_eq!(o.walk(DOWN, n), want, "children of {n}");
    }
    // The closure INDRA builds from that walk has nine pairs.
    let pairs: u32 = NODES.iter().map(|&n| o.walk(UP, n).count_ones()).sum();
    assert_eq!(pairs, 9);
}

/// The two INDRA modes disagree exactly on the diagonal of nodes that lie on
/// a cycle: the uncached check is the closure, the cached lookup the walk.
#[test]
fn isa_or_partof_depends_on_whether_the_closure_was_built() {
    let o = onto(false);
    let mut differ = 0;
    for n in NODES {
        let d = o.closure(UP, n) ^ o.walk(UP, n);
        assert_eq!(d & !bits(&[n]), 0, "they differ only on {n} itself");
        differ |= d;
    }
    assert_eq!(differ, bits(&[A, B, C, E]));
    // Executed upstream values: `x isa x` true uncached, false cached.
    for n in [A, E] {
        assert_ne!(o.closure(UP, n) & bits(&[n]), 0);
        assert_eq!(o.walk(UP, n) & bits(&[n]), 0);
    }
    assert_eq!(o.closure(UP, D) & bits(&[D]), 0);
}

/// Reflexivity follows the data: exactly the nodes on a cycle reach
/// themselves; D, which only points into the cycle, does not.
#[test]
fn a_node_reaches_itself_only_on_a_cycle() {
    let o = onto(false);
    let reflexive = NODES
        .iter()
        .filter(|&&n| o.closure(UP, n) & bits(&[n]) != 0)
        .fold(0, |m, &n| m | bits(&[n]));
    assert_eq!(reflexive, bits(&[A, B, C, E]));
}

/// `xref` is another relation: F is reached by nothing.
#[test]
fn edges_of_another_type_do_not_enter_the_closure() {
    let o = onto(false);
    let reached = NODES.iter().fold(0, |m, &n| m | o.closure(UP, n));
    assert_eq!(reached & bits(&[F]), 0);
    assert_eq!(o.closure(UP, F) | o.closure(DOWN, F), 0);
}

#[test]
fn the_closure_is_independent_of_edge_order() {
    let (a, b) = (onto(false), onto(true));
    for rel in [UP, DOWN] {
        for n in NODES {
            assert_eq!(a.closure(rel, n), b.closure(rel, n));
            assert_eq!(a.walk(rel, n), b.walk(rel, n));
        }
    }
}
