//! IND-P07 (D-INDRA-POLYFILL-0): CoGEx induced subnetworks.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`, `client/subnetwork.py`):
//! - `indra_subnetwork` (`:25-52`, `:93-133`): every `indra_rel` edge whose
//!   two ends are both query nodes and differ, read back as statements
//!   deduplicated by hash.
//! - `indra_mediated_subnetwork` → `get_two_step_subnetwork` (`:243-286`):
//!   paths `n1 -> n3 -> n2` with both ends query nodes, `n1 <> n2`, and
//!   `NOT n3 IN [ids]`. That compares the node `n3` with id strings, so it is
//!   always true: the intermediate is never excluded, not even when it is a
//!   query node or the same node as an end.
//!
//! Executed (`ind_p07_subnetwork.py`) against a local Neo4j 5.26 server
//! loaded with the edges the real `DbProcessor` produces for eight
//! statements (the same edge construction as IND-P06): t1..t8 are 1..8.
//! Upstream returns the paths below as a bag; the intended form
//! (`NOT n3.id IN [ids]`, run on the same server) is reproduced too.
//!
//! The native law differs in two places, both stated, not inferred:
//! - the intermediate is not a query node (the documented intent);
//! - the two hops are two different statements. A three-member Complex is
//!   one statement; upstream expands it into ordered pairs, so a path
//!   through two of its edges reads one statement as mediating itself.
//!
//! `Complex(A, A)` yields the self-edge A → A twice, and upstream returns
//! every path over it twice. The edge set is grouped on the cube. The native
//! two-step result does not depend on that grouping: a path over a self-loop
//! has its loop node as intermediate and an end, so it is a query node and
//! the native law excludes it. A disable run (raw rows instead of the
//! grouped set) left every test green, which is why the native law reads
//! the raw rows and the test asserts the result has no repeated path.
//! Nothing here mints an entity, a classid or a registry entry.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 5;

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const X: u32 = 9;

/// An edge `[statement, source, target]`.
type Edge = [u32; 3];

/// A two-step path `(n1, n3, n2, statement of hop 1, statement of hop 2)`.
type Path = (u32, u32, u32, u32, u32);

/// The edges the real processor yields, as loaded into Neo4j: t1..t5 and
/// t8 are binary; t6 = Complex(A, B, C) as six ordered pairs; t7 =
/// Complex(A, A) as the self-edge twice.
fn executed_edges() -> Vec<Edge> {
    vec![
        [1, A, B],
        [2, B, C],
        [3, A, X],
        [4, X, C],
        [5, A, D],
        [6, A, B],
        [6, A, C],
        [6, B, A],
        [6, B, C],
        [6, C, A],
        [6, C, B],
        [7, A, A],
        [7, A, A],
        [8, C, A],
    ]
}

/// Group `edges` on the cube by all three columns; the distinct edges in id
/// order.
fn distinct(edges: &[Edge]) -> Vec<Edge> {
    let mut ids: Vec<u64> = edges.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let refs: Vec<&[u32]> = edges.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 3, &refs).unwrap();
    let g = cube.nary_groups(&t, id, &[0, 1, 2], 3).unwrap();
    (0..g.len())
        .map(|b| edges[g.bucket(b).unwrap().1[0] as usize])
        .collect()
}

/// One-hop induced subnetwork, upstream and native alike: statements with an
/// edge between two different query nodes.
fn one_hop(edges: &[Edge], q: &[u32]) -> BTreeSet<u32> {
    edges
        .iter()
        .filter(|[_, s, t]| s != t && q.contains(s) && q.contains(t))
        .map(|e| e[0])
        .collect()
}

/// Upstream two-step query, reproduced: a bag over edge instances; Cypher
/// never reuses one relationship in a path. `exclude_n3` is the intended
/// `NOT n3.id IN [ids]`; upstream's `NOT n3 IN [ids]` is `false` here.
fn cypher_two_step(edges: &[Edge], q: &[u32], exclude_n3: bool) -> Vec<Path> {
    let mut out = Vec::new();
    for (i, r1) in edges.iter().enumerate() {
        for (j, r2) in edges.iter().enumerate() {
            let (n1, n3, n2) = (r1[1], r1[2], r2[2]);
            if i == j || r2[1] != n3 {
                continue;
            }
            if !q.contains(&n1) || !q.contains(&n2) || n1 == n2 {
                continue;
            }
            if exclude_n3 && q.contains(&n3) {
                continue;
            }
            out.push((n1, n3, n2, r1[0], r2[0]));
        }
    }
    out.sort_unstable();
    out
}

/// The native law over the edge rows: an intermediate outside the query
/// set, two different statements. Returned as a bag so a repeat would show.
fn native_two_step(edges: &[Edge], q: &[u32]) -> Vec<Path> {
    let mut out = Vec::new();
    for r1 in edges {
        for r2 in edges {
            let (n1, n3, n2) = (r1[1], r1[2], r2[2]);
            if r2[1] != n3 || r1[0] == r2[0] {
                continue;
            }
            if q.contains(&n1) && q.contains(&n2) && n1 != n2 && !q.contains(&n3) {
                out.push((n1, n3, n2, r1[0], r2[0]));
            }
        }
    }
    out.sort_unstable();
    out
}

fn stmts<'a>(paths: impl IntoIterator<Item = &'a Path>) -> BTreeSet<u32> {
    paths.into_iter().flat_map(|p| [p.3, p.4]).collect()
}

fn rep(p: Path, n: usize) -> Vec<Path> {
    vec![p; n]
}

/// Executed upstream rows for query {A, C}, sorted.
fn upstream_ac() -> Vec<Path> {
    let mut v = Vec::new();
    v.extend(rep((A, A, C, 7, 6), 2));
    v.extend([
        (A, B, C, 1, 2),
        (A, B, C, 1, 6),
        (A, B, C, 6, 2),
        (A, B, C, 6, 6),
        (A, X, C, 3, 4),
    ]);
    v.extend(rep((C, A, A, 6, 7), 2));
    v.extend(rep((C, A, A, 8, 7), 2));
    v.push((C, B, A, 6, 6));
    v
}

/// Executed upstream rows for query {A, B, C}, sorted.
fn upstream_abc() -> Vec<Path> {
    let mut v = Vec::new();
    v.extend(rep((A, A, B, 7, 1), 2));
    v.extend(rep((A, A, B, 7, 6), 2));
    v.extend(rep((A, A, C, 7, 6), 2));
    v.extend([
        (A, B, C, 1, 2),
        (A, B, C, 1, 6),
        (A, B, C, 6, 2),
        (A, B, C, 6, 6),
        (A, C, B, 6, 6),
        (A, X, C, 3, 4),
    ]);
    v.extend(rep((B, A, A, 6, 7), 2));
    v.extend([
        (B, A, C, 6, 6),
        (B, C, A, 2, 6),
        (B, C, A, 2, 8),
        (B, C, A, 6, 6),
        (B, C, A, 6, 8),
    ]);
    v.extend(rep((C, A, A, 6, 7), 2));
    v.extend(rep((C, A, A, 8, 7), 2));
    v.extend([
        (C, A, B, 6, 1),
        (C, A, B, 6, 6),
        (C, A, B, 8, 1),
        (C, A, B, 8, 6),
        (C, B, A, 6, 6),
    ]);
    v
}

/// Executed intended rows (`NOT n3.id IN [ids]`) for query {A, C}.
fn intended_ac() -> Vec<Path> {
    vec![
        (A, B, C, 1, 2),
        (A, B, C, 1, 6),
        (A, B, C, 6, 2),
        (A, B, C, 6, 6),
        (A, X, C, 3, 4),
        (C, B, A, 6, 6),
    ]
}

#[test]
fn parity_adapter_reproduces_the_executed_one_hop_subnetwork() {
    let got = one_hop(&executed_edges(), &[A, B, C]);
    assert_eq!(got, BTreeSet::from([1, 2, 6, 8]));
    // The homodimer's self-edges are dropped by `n1 <> n2`.
    assert!(!got.contains(&7));
}

#[test]
fn parity_adapter_reproduces_the_executed_mediated_paths() {
    let e = executed_edges();
    assert_eq!(cypher_two_step(&e, &[A, C], false), upstream_ac());
    assert_eq!(cypher_two_step(&e, &[A, B, C], false), upstream_abc());
    assert_eq!(cypher_two_step(&e, &[A, C], true), intended_ac());
    assert_eq!(cypher_two_step(&e, &[A, B, C], true), vec![(A, X, C, 3, 4)]);
    // The statement sets the executed client returned.
    assert_eq!(stmts(&upstream_ac()), BTreeSet::from([1, 2, 3, 4, 6, 7, 8]));
    assert_eq!(stmts(&upstream_abc()), stmts(&upstream_ac()));
    assert_eq!(stmts(&intended_ac()), BTreeSet::from([1, 2, 3, 4, 6]));
}

/// Upstream's exclusion never fires: query nodes, including an end of the
/// path itself, serve as intermediates. Native never admits one.
#[test]
fn the_intermediate_exclusion_is_a_no_op_upstream() {
    for q in [&[A, C][..], &[A, B, C][..]] {
        let up = cypher_two_step(&executed_edges(), q, false);
        let leaked = up.iter().filter(|p| q.contains(&p.1)).count();
        assert!(
            leaked > 0 && leaked * 3 > up.len(),
            "{leaked} of {}",
            up.len()
        );
        assert!(native_two_step(&executed_edges(), q)
            .iter()
            .all(|p| !q.contains(&p.1)));
    }
    // {A, C}: B is not a query node, yet A mediates A -> C via its own
    // self-loop.
    assert!(upstream_ac().contains(&(A, A, C, 7, 6)));
}

/// One Complex expanded to ordered pairs mediates itself in the intended
/// form; natively the two hops are two statements.
#[test]
fn a_statement_does_not_mediate_itself() {
    let e = executed_edges();
    let intended = cypher_two_step(&e, &[A, C], true);
    let native = native_two_step(&e, &[A, C]);
    assert_eq!(intended.iter().filter(|p| p.3 == p.4).count(), 2);
    assert!(native.iter().all(|p| p.3 != p.4));
    assert_eq!(
        native,
        vec![
            (A, B, C, 1, 2),
            (A, B, C, 1, 6),
            (A, B, C, 6, 2),
            (A, X, C, 3, 4),
        ]
    );
    // Here the statement set happens to agree; the paths do not.
    assert_eq!(stmts(&native), stmts(&intended));
    assert_eq!(native_two_step(&e, &[A, B, C]), vec![(A, X, C, 3, 4)]);
}

/// The duplicated self-edge doubles every upstream path over it; native
/// edges and paths are sets.
#[test]
fn a_repeated_edge_is_read_once() {
    let e = executed_edges();
    assert_eq!(e.iter().filter(|x| **x == [7, A, A]).count(), 2);
    assert_eq!(distinct(&e).iter().filter(|x| **x == [7, A, A]).count(), 1);
    assert_eq!(distinct(&e).len(), e.len() - 1);
    let up = upstream_ac();
    let set: BTreeSet<Path> = up.iter().copied().collect();
    assert_eq!((up.len(), set.len()), (12, 9));
    // The native bag over the raw rows repeats nothing, for every query.
    for q in [&[A, C][..], &[A, B, C][..], &[A, X][..], &[B, C, X][..]] {
        let n = native_two_step(&e, q);
        let set: BTreeSet<Path> = n.iter().copied().collect();
        assert_eq!(n.len(), set.len(), "{q:?}");
    }
}

/// Off the two stated differences, native and the intended form agree.
#[test]
fn native_agrees_with_the_intended_form_off_self_mediation() {
    let e = executed_edges();
    for q in [&[A, C][..], &[A, B, C][..], &[A, X][..], &[B, C, X][..]] {
        let intended: BTreeSet<Path> = cypher_two_step(&e, q, true)
            .into_iter()
            .filter(|p| p.3 != p.4)
            .collect();
        let native: BTreeSet<Path> = native_two_step(&e, q).into_iter().collect();
        assert_eq!(native, intended, "{q:?}");
    }
}

#[test]
fn results_are_independent_of_edge_order() {
    let mut e = executed_edges();
    let want = (one_hop(&e, &[A, B, C]), native_two_step(&e, &[A, C]));
    e.reverse();
    assert_eq!(
        (one_hop(&e, &[A, B, C]), native_two_step(&e, &[A, C])),
        want
    );
}
