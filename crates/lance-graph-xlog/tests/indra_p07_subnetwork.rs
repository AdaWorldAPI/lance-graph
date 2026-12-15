//! IND-P07 (D-INDRA-POLYFILL-0): CoGEx induced subnetworks.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`, `client/subnetwork.py`),
//! transcribed from the Cypher text, not executed here:
//! - `indra_subnetwork` (`:25-52`, `:93-133`): every `indra_rel` edge whose
//!   two ends are both query nodes and differ, read back as statements
//!   deduplicated by hash.
//! - `indra_mediated_subnetwork` → `get_two_step_subnetwork` (`:243-286`):
//!   paths `n1 -> n3 -> n2` with both ends query nodes, `n1 <> n2`, and
//!   `NOT n3 IN [ids]`. That compares the node `n3` with id strings, so it is
//!   always true: the intermediate is never excluded, not even when it is a
//!   query node or the same node as an end. The intended form is
//!   `NOT n3.id IN [ids]`.
//!
//! The edges are the ones IND-P06's executed `DbProcessor` construction
//! yields for eight statements: t1 A→B, t2 B→C, t3 A→X, t4 X→C, t5 A→D,
//! t6 Complex(A, B, C) as six ordered pairs, t7 Complex(A, A) as the
//! self-edge A → A twice, t8 C→A. The path counts below follow from the
//! Cypher semantics read off the query text (paths never reuse a
//! relationship; the result is a bag of paths).
//!
//! The native law differs in two places, both stated, not inferred:
//! - the intermediate is not a query node (the documented intent);
//! - the two hops are two different statements. A three-member Complex is
//!   one statement; upstream expands it into ordered pairs, so a path
//!   through two of its edges reads one statement as mediating itself.
//!
//! Shape: each statement is its own binary relation over entities, on one
//! shared map; no row carries a statement id. The query is a stored set and
//! so is its complement. A one-hop answer is `Cube::column_counts` of a
//! statement restricted to the query on both columns, minus its diagonal; a
//! two-step answer is `Cube::join_size` of two statements' restricted views
//! joined on the intermediate, minus the paths whose ends coincide. Every
//! answer is a count or a statement bitmask. No path is built.
//!
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, SetId, View};

const TILE: u32 = 5;

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const X: u32 = 9;
const NODES: [u32; 5] = [A, B, C, D, X];

/// Statement t(i+1) is relation `i`; a statement set is a bitmask over them.
const STATEMENTS: usize = 8;

/// The edges of each statement, as the processor yields them.
fn statements() -> [Vec<(u32, u32)>; STATEMENTS] {
    [
        vec![(A, B)],
        vec![(B, C)],
        vec![(A, X)],
        vec![(X, C)],
        vec![(A, D)],
        vec![(A, B), (A, C), (B, A), (B, C), (C, A), (C, B)],
        vec![(A, A), (A, A)],
        vec![(C, A)],
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// `NOT n3 IN [ids]`: never excludes.
    Upstream,
    /// `NOT n3.id IN [ids]`.
    Intended,
    /// Intermediate outside the query, two different statements.
    Native,
}

struct Net {
    t: MapTable,
    cube: Cube,
    q: Vec<u32>,
    in_q: SetId,
    out_q: SetId,
}

fn net(q: &[u32], reverse: bool) -> Net {
    let ids: Vec<u64> = NODES.iter().map(|&n| u64::from(n)).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &sorted).unwrap()))],
    );
    let mut rels = statements();
    if reverse {
        rels.iter_mut().for_each(|r| r.reverse());
    }
    let refs: Vec<&[(u32, u32)]> = rels.iter().map(|r| r.as_slice()).collect();
    let mut cube = Cube::new(&t, &t.seal(), TILE, &refs).unwrap();
    let rest: Vec<u32> = NODES.iter().copied().filter(|n| !q.contains(n)).collect();
    let in_q = cube.add_set(&t, q).unwrap();
    let out_q = cube.add_set(&t, &rest).unwrap();
    Net {
        t,
        cube,
        q: q.to_vec(),
        in_q,
        out_q,
    }
}

impl Net {
    fn pos(n: u32) -> usize {
        let mut sorted = NODES;
        sorted.sort_unstable();
        sorted.iter().position(|&x| x == n).unwrap()
    }

    /// Edges of statement `s` with both ends in the query and the ends
    /// different.
    fn one_hop_edges(&mut self, s: u32) -> i64 {
        let scan = self.cube.scan(s).unwrap();
        let r = self.cube.restrict(scan, 0, self.in_q).unwrap();
        let r = self.cube.restrict(r, 1, self.in_q).unwrap();
        let inside: i64 = self.cube.column_counts(&self.t, r, 1).unwrap().iter().sum();
        let mut loops = 0;
        for q in self.q.clone() {
            let scan = self.cube.scan(s).unwrap();
            let b = self.cube.bind(&self.t, scan, 0, q).unwrap();
            loops += self.cube.column_counts(&self.t, b, 1).unwrap()[Self::pos(q)];
        }
        inside - loops
    }

    /// The one-hop induced subnetwork as a statement bitmask.
    fn one_hop(&mut self) -> u8 {
        (0..STATEMENTS as u32).fold(0, |m, s| {
            if self.one_hop_edges(s) > 0 {
                m | 1 << s
            } else {
                m
            }
        })
    }

    /// The first hop's view from `n1` (a query node, or all of them when
    /// `n1` is `None`), restricted on the intermediate by the form.
    fn first(&mut self, x: u32, n1: Option<u32>, form: Form) -> View {
        let scan = self.cube.scan(x).unwrap();
        let v = match n1 {
            Some(n) => self.cube.bind(&self.t, scan, 0, n).unwrap(),
            None => self.cube.restrict(scan, 0, self.in_q).unwrap(),
        };
        match form {
            Form::Upstream => v,
            Form::Intended | Form::Native => self.cube.restrict(v, 1, self.out_q).unwrap(),
        }
    }

    fn second(&mut self, y: u32, n2: Option<u32>) -> View {
        let scan = self.cube.scan(y).unwrap();
        match n2 {
            Some(n) => self.cube.bind(&self.t, scan, 1, n).unwrap(),
            None => self.cube.restrict(scan, 1, self.in_q).unwrap(),
        }
    }

    /// Paths `n1 -x-> n3 -y-> n2`, both ends query nodes and different, as a
    /// bag.
    fn paths(&mut self, x: u32, y: u32, form: Form) -> i64 {
        if form == Form::Native && x == y {
            return 0;
        }
        let (l, r) = (self.first(x, None, form), self.second(y, None));
        let j = self.cube.join(l, 1, r, 0).unwrap();
        let total = self.cube.join_size(&self.t, j).unwrap();
        let mut same_ends = 0;
        for q in self.q.clone() {
            let (l, r) = (self.first(x, Some(q), form), self.second(y, Some(q)));
            let j = self.cube.join(l, 1, r, 0).unwrap();
            same_ends += self.cube.join_size(&self.t, j).unwrap();
        }
        i64::try_from(total - same_ends).unwrap()
    }

    /// Every statement pair's path count, row-major `[x][y]`.
    fn path_counts(&mut self, form: Form) -> [[i64; STATEMENTS]; STATEMENTS] {
        let mut out = [[0; STATEMENTS]; STATEMENTS];
        for (x, row) in out.iter_mut().enumerate() {
            for (y, c) in row.iter_mut().enumerate() {
                *c = self.paths(x as u32, y as u32, form);
            }
        }
        out
    }

    /// Paths through a query node, which the intended form excludes.
    fn through_query(&mut self) -> i64 {
        let up = self.path_counts(Form::Upstream);
        let it = self.path_counts(Form::Intended);
        total(&up) - total(&it)
    }
}

fn total(p: &[[i64; STATEMENTS]; STATEMENTS]) -> i64 {
    p.iter().flatten().sum()
}

/// The statements on any path, as a bitmask.
fn stmts(p: &[[i64; STATEMENTS]; STATEMENTS]) -> u8 {
    let mut m = 0;
    for (x, row) in p.iter().enumerate() {
        for (y, &c) in row.iter().enumerate() {
            if c > 0 {
                m |= 1 << x | 1 << y;
            }
        }
    }
    m
}

/// A statement bitmask from statement numbers t1..t8.
fn t(ns: &[u32]) -> u8 {
    ns.iter().fold(0, |m, &n| m | 1 << (n - 1))
}

#[test]
fn one_hop_subnetwork_keeps_edges_between_different_query_nodes() {
    let mut n = net(&[A, B, C], false);
    assert_eq!(n.one_hop(), t(&[1, 2, 6, 8]));
    // The homodimer's self-edges are dropped by `n1 <> n2`.
    assert_eq!(n.one_hop_edges(6), 0, "t7 is relation 6");
}

#[test]
fn two_step_paths_follow_the_cypher_text() {
    let mut ac = net(&[A, C], false);
    let up = ac.path_counts(Form::Upstream);
    let it = ac.path_counts(Form::Intended);
    assert_eq!((total(&up), total(&it)), (12, 6));
    assert_eq!(stmts(&up), t(&[1, 2, 3, 4, 6, 7, 8]));
    assert_eq!(stmts(&it), t(&[1, 2, 3, 4, 6]));
    let mut abc = net(&[A, B, C], false);
    let up = abc.path_counts(Form::Upstream);
    let it = abc.path_counts(Form::Intended);
    assert_eq!((total(&up), total(&it)), (28, 1));
    assert_eq!(stmts(&up), stmts(&ac.path_counts(Form::Upstream)));
    assert_eq!(stmts(&it), t(&[3, 4]));
}

/// Upstream's exclusion never fires: query nodes, including an end of the
/// path itself, serve as intermediates. Native never admits one.
#[test]
fn the_intermediate_exclusion_is_a_no_op_upstream() {
    for (q, through, all) in [(&[A, C][..], 6, 12), (&[A, B, C][..], 27, 28)] {
        let mut n = net(q, false);
        assert_eq!(n.through_query(), through);
        // Anti-vacuity: most upstream paths run through a query node.
        assert!(through * 3 > all, "{through} of {all}");
        let native = n.path_counts(Form::Native);
        let intended = n.path_counts(Form::Intended);
        for x in 0..STATEMENTS {
            for y in 0..STATEMENTS {
                assert!(native[x][y] <= intended[x][y]);
            }
        }
    }
    // {A, C}: B is not a query node, yet A mediates A -> C over its own
    // self-loop: t7 then t6.
    let mut ac = net(&[A, C], false);
    assert_eq!(ac.paths(6, 5, Form::Upstream), 2);
    assert_eq!(ac.paths(6, 5, Form::Intended), 0);
}

/// One Complex expanded to ordered pairs mediates itself in the intended
/// form; natively the two hops are two statements.
#[test]
fn a_statement_does_not_mediate_itself() {
    let mut ac = net(&[A, C], false);
    let it = ac.path_counts(Form::Intended);
    let native = ac.path_counts(Form::Native);
    assert_eq!(it[5][5], 2, "A-B-C and C-B-A through t6 alone");
    assert_eq!((0..STATEMENTS).map(|s| native[s][s]).sum::<i64>(), 0);
    assert_eq!(total(&native), 4);
    // Here the statement set happens to agree; the paths do not.
    assert_eq!(stmts(&native), stmts(&it));
    let mut abc = net(&[A, B, C], false);
    let native = abc.path_counts(Form::Native);
    assert_eq!((total(&native), stmts(&native)), (1, t(&[3, 4])));
}

/// t7 holds the self-edge A → A twice, so upstream counts every path over it
/// twice.
#[test]
fn a_repeated_edge_doubles_every_upstream_path_over_it() {
    let mut ac = net(&[A, C], false);
    let scan = ac.cube.scan(6).unwrap();
    let rows: i64 = ac.cube.column_counts(&ac.t, scan, 0).unwrap().iter().sum();
    assert_eq!(rows, 2);
    let (c, _) = ac.cube.closure(&ac.t, 6).unwrap();
    assert_eq!(c.rows()[Net::pos(A)].count_ones(), 1, "one distinct edge");
    let up = ac.path_counts(Form::Upstream);
    assert_eq!((up[6][5], up[5][6], up[7][6]), (2, 2, 2));
}

/// Off the two stated differences, native and the intended form agree.
#[test]
fn native_agrees_with_the_intended_form_off_self_mediation() {
    for q in [&[A, C][..], &[A, B, C][..], &[A, X][..], &[B, C, X][..]] {
        let mut n = net(q, false);
        let it = n.path_counts(Form::Intended);
        let native = n.path_counts(Form::Native);
        for x in 0..STATEMENTS {
            for y in 0..STATEMENTS {
                let want = if x == y { 0 } else { it[x][y] };
                assert_eq!(native[x][y], want, "{q:?} {x} {y}");
            }
        }
    }
}

#[test]
fn results_are_independent_of_edge_order() {
    for q in [&[A, C][..], &[A, B, C][..]] {
        let (mut a, mut b) = (net(q, false), net(q, true));
        assert_eq!(a.one_hop(), b.one_hop());
        for form in [Form::Upstream, Form::Intended, Form::Native] {
            assert_eq!(a.path_counts(form), b.path_counts(form));
        }
    }
}
