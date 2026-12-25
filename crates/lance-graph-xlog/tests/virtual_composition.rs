//! D-VCOMP-0: an n-ary composition is a law over addresses, read through the
//! body recipe the cube already has. Tests only; existing public API only.
//!
//! Seven things, kept apart:
//!
//! | word | here |
//! |---|---|
//! | logical dimensionality | the variables of the recipe (`k`) |
//! | physical representation | binary role relations, one row per fact |
//! | address calculation | the walk binds one coordinate per variable; the `n^k` space is never built |
//! | presence | a role row exists or it does not; an absent role is no row, never coordinate 0 |
//! | multiplicity | the bindings of the statement variables, which are coordinates |
//! | provenance | one more atom of the recipe |
//! | projection | which variables a terminal is asked for |
//!
//! A statement is `identity[s]` with one value per role: `SUBJ(s, x)` and
//! `OBJ(s, x)`. The shared coordinate `s` carries the correlation, so binary
//! relations hold an n-ary fact without losing it. That is the register
//! contract's row, not a new type.
//!
//! An ordered walk and an unordered Complex are both n-ary and are declared
//! differently: a walk has two roles, a Complex has one membership relation
//! and is invariant under permutation of its member variables.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, BodyRefusal, Cube, CubeRefusal, Restrict, SetExpr, SetId};

const TILE: u32 = 5;

// Entities.
const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const E: u32 = 5;
const F: u32 = 6;
const X: u32 = 7;
const Y: u32 = 8;
// Statements: s1, s2 A->X (two statements of one edge), s3 X->C, s4 A->Y,
// s5 Y->C, s6 C->A.
const S: [u32; 6] = [21, 22, 23, 24, 25, 26];
// Complexes.
const K1: u32 = 31;
const K2: u32 = 32;
const K3: u32 = 33;
// Papers and source roots.
const P: [u32; 4] = [41, 42, 43, 44];
const R1: u32 = 51;
const R2: u32 = 52;
const R3: u32 = 53;

// Relations, in the order given to the cube.
const SUBJ: u32 = 0;
const OBJ: u32 = 1;
const MEM: u32 = 2;
const EV: u32 = 3;
const FROM: u32 = 4;
const BY: u32 = 5;

const EDGES: [(u32, u32); 6] = [(A, X), (A, X), (X, C), (A, Y), (Y, C), (C, A)];
/// Statement to root. s1 has two roots, s2 repeats one of them.
const EVIDENCE: [(u32, u32); 7] = [
    (S[0], R1),
    (S[0], R2),
    (S[1], R1),
    (S[2], R3),
    (S[3], R3),
    (S[4], R3),
    (S[5], R1),
];
/// The same links through a paper: statement to paper, paper to root.
const FROM_PAPER: [(u32, u32); 7] = [
    (S[0], P[0]),
    (S[0], P[1]),
    (S[1], P[0]),
    (S[2], P[2]),
    (S[3], P[2]),
    (S[4], P[3]),
    (S[5], P[0]),
];
const PAPER_ROOT: [(u32, u32); 4] = [(P[0], R1), (P[1], R2), (P[2], R3), (P[3], R3)];

fn atom(rel: u32, a: u8, b: u8) -> Atom {
    Atom { rel, vars: [a, b] }
}

fn table(ids: &[u64]) -> MapTable {
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, ids).unwrap()))],
    );
    t
}

struct World {
    t: MapTable,
    cube: Cube,
    ids: Vec<u64>,
}

fn world() -> World {
    let ids: Vec<u64> = (1..=60).collect();
    let t = table(&ids);
    let subj: Vec<_> = S.iter().zip(EDGES).map(|(&s, e)| (s, e.0)).collect();
    let obj: Vec<_> = S.iter().zip(EDGES).map(|(&s, e)| (s, e.1)).collect();
    // K3 is a homodimer: A is a member twice.
    let mem = [
        (K1, A),
        (K1, B),
        (K1, C),
        (K2, D),
        (K2, E),
        (K2, F),
        (K3, A),
        (K3, A),
    ];
    let cube = Cube::new(
        &t,
        &t.seal(),
        TILE,
        &[&subj, &obj, &mem, &EVIDENCE, &FROM_PAPER, &PAPER_ROOT],
    )
    .unwrap();
    World { t, cube, ids }
}

impl World {
    fn pos(&self, id: u32) -> usize {
        self.ids.binary_search(&u64::from(id)).unwrap()
    }
    fn set(&mut self, ids: &[u32]) -> SetId {
        self.cube.add_set(&self.t, ids).unwrap()
    }
    /// The mask of `ids`, the shape every support answer has.
    fn mask(&self, ids: &[u32]) -> Vec<u64> {
        let mut m = vec![0u64; self.ids.len().div_ceil(64)];
        for &i in ids {
            m[self.pos(i) / 64] |= 1 << (self.pos(i) % 64);
        }
        m
    }
    fn count(&self, atoms: &[Atom], k: usize, r: &[Restrict]) -> u64 {
        self.cube
            .body_answer_restricted(&self.t, atoms, k, r)
            .unwrap()
            .count
    }
    fn support(&self, atoms: &[Atom], k: usize, r: &[Restrict], v: usize) -> Vec<u64> {
        self.cube
            .body_answer_restricted(&self.t, atoms, k, r)
            .unwrap()
            .support
            .swap_remove(v)
    }
}

fn within(var: u8, set: SetId) -> Restrict {
    Restrict {
        var,
        set: SetExpr::Set(set),
    }
}

// The two-step walk `n1 -s1-> m -s2-> n2`: five logical dimensions, four
// atoms over two stored relations.
const N1: u8 = 0;
const S1: u8 = 1;
const M: u8 = 2;
const S2: u8 = 3;
const N2: u8 = 4;
fn walk() -> [Atom; 4] {
    [
        atom(SUBJ, S1, N1),
        atom(OBJ, S1, M),
        atom(SUBJ, S2, M),
        atom(OBJ, S2, N2),
    ]
}

/// Walks from `a` to `c` through `m`, counted over the statement ordinals.
fn walks(a: u32, m: u32, c: u32) -> u64 {
    let from = EDGES.iter().filter(|&&e| e == (a, m)).count();
    let to = EDGES.iter().filter(|&&e| e == (m, c)).count();
    (from * to) as u64
}

const ENTITIES: [u32; 8] = [A, B, C, D, E, F, X, Y];

/// FAILS IF: the Boolean, count and intermediate readings of one recipe
/// disagree with the statements, a repeated edge is lost from the count or
/// shows up in the Boolean reading, or a reading builds a row.
#[test]
fn boolean_count_and_track_are_readings_of_one_recipe() {
    let mut w = world();
    let single: Vec<SetId> = ENTITIES.iter().map(|&e| w.set(&[e])).collect();
    let ends = w.cube.body_pair(&w.t, &walk(), 5, &[], [N1, N2]).unwrap();
    let mut total = 0;
    for (i, &a) in ENTITIES.iter().enumerate() {
        for (j, &c) in ENTITIES.iter().enumerate() {
            let r = [within(N1, single[i]), within(N2, single[j])];
            let want: u64 = ENTITIES.iter().map(|&m| walks(a, m, c)).sum();
            assert_eq!(w.count(&walk(), 5, &r), want, "count {a}->{c}");
            assert_eq!(ends.contains(w.pos(a), w.pos(c)), want > 0, "bool {a}->{c}");
            let through: Vec<u32> = ENTITIES
                .into_iter()
                .filter(|&m| walks(a, m, c) > 0)
                .collect();
            assert_eq!(
                w.support(&walk(), 5, &r, usize::from(M)),
                w.mask(&through),
                "intermediates {a}->{c}"
            );
            total += want;
        }
    }
    assert_eq!(w.count(&walk(), 5, &[]), total);
    // A to C: two statements into X, one into Y. The three readings differ.
    let r = [within(N1, single[0]), within(N2, single[2])];
    assert_eq!(w.count(&walk(), 5, &r), 3);
    assert_eq!(w.support(&walk(), 5, &r, usize::from(M)), w.mask(&[X, Y]));
    // The multiplicity splits over the intermediates: nothing was folded away.
    let at = |m: usize| {
        w.count(
            &walk(),
            5,
            &[r[0].clone(), r[1].clone(), within(M, single[m])],
        )
    };
    assert_eq!((at(6), at(7)), (2, 1));
    assert_eq!(w.cube.stats().rows_materialized, 0);
}

/// FAILS IF: independent masks could stand for the relation: the per-variable
/// supports of the walk must claim combinations the recipe refuses.
#[test]
fn independent_supports_claim_walks_that_do_not_exist() {
    let mut w = world();
    let sup = |v: u8| {
        w.support(&walk(), 5, &[], usize::from(v))
            .iter()
            .map(|x| u64::from(x.count_ones()))
            .product::<u64>()
    };
    let product: u64 = [N1, S1, M, S2, N2].into_iter().map(sup).product();
    let real = w.count(&walk(), 5, &[]);
    assert!(real * 3 < product, "{real} walks, supports claim {product}");
    // One named fabrication: X is a source of walks and X is a target, both
    // supports hold it, and no walk X -> ? -> X exists.
    assert_ne!(w.support(&walk(), 5, &[], 0)[0] >> w.pos(X) & 1, 0);
    assert_ne!(w.support(&walk(), 5, &[], 4)[0] >> w.pos(X) & 1, 0);
    let x = w.set(&[X]);
    assert_eq!(w.count(&walk(), 5, &[within(N1, x), within(N2, x)]), 0);
}

/// Bindings of `[s, a, b, c]` with a, b, c pairwise different, from the
/// counts of the body under every identification of its variables. The count
/// terminal takes no distinctness pairs, so the law is stated here.
fn distinct_triples(w: &World, r: &[Restrict]) -> u64 {
    let c3 = w.count(&[atom(MEM, 0, 1), atom(MEM, 0, 2), atom(MEM, 0, 3)], 4, r);
    let c2 = w.count(&[atom(MEM, 0, 1), atom(MEM, 0, 2)], 3, r);
    let c1 = w.count(&[atom(MEM, 0, 1)], 2, r);
    c3 + 2 * c1 - 3 * c2
}

/// FAILS IF: a Complex is read as ordered pairs, a member of one Complex is
/// combined with a member of another, or the member order changes the answer.
/// The walk is the contrast: reversing it is another question.
#[test]
fn a_complex_is_symmetric_and_a_walk_is_not() {
    let mut w = world();
    // Two trimers: 3! orders each, one orbit each.
    let bindings = distinct_triples(&w, &[]);
    assert_eq!(bindings, 12);
    assert_eq!(bindings / 6, 2);
    let one = w.set(&[K1]);
    assert_eq!(distinct_triples(&w, &[within(0, one)]) / 6, 1);
    let pair = [atom(MEM, 0, 1), atom(MEM, 0, 2)];
    let ab = w.cube.body_pair(&w.t, &pair, 3, &[[1, 2]], [1, 2]).unwrap();
    let ba = w.cube.body_pair(&w.t, &pair, 3, &[[1, 2]], [2, 1]).unwrap();
    assert_eq!(
        ab.rows(),
        ba.rows(),
        "symmetric: the plane is its transpose"
    );
    assert_eq!(ab.pairs(), 12);
    assert!(ab.contains(w.pos(A), w.pos(C)));
    assert!(!ab.contains(w.pos(A), w.pos(D)), "A and D share no Complex");

    let fwd = w.cube.body_pair(&w.t, &walk(), 5, &[], [N1, N2]).unwrap();
    let back = w.cube.body_pair(&w.t, &walk(), 5, &[], [N2, N1]).unwrap();
    assert_ne!(
        fwd.rows(),
        back.rows(),
        "ordered: reversal is another plane"
    );
}

/// FAILS IF: a repeated member is thought to survive a body. A body is
/// Boolean per base relation; the bag reading keeps the repeat. Whoever needs
/// stoichiometry in a composed body gives each occurrence its own coordinate
/// at intake, as the walk does with statements.
#[test]
fn a_repeated_member_is_a_bag_fact_the_body_does_not_count() {
    let mut w = world();
    let k3 = w.set(&[K3]);
    assert_eq!(w.count(&[atom(MEM, 0, 1)], 2, &[within(0, k3)]), 1);
    let scan = w.cube.scan(MEM).unwrap();
    let members = w.cube.column_counts(&w.t, scan, 0).unwrap();
    assert_eq!(members[w.pos(K3)], 2);
    assert_eq!(members[w.pos(K1)], 3);
}

/// Provenance three ways: a stored axis, an addressable relation, and a
/// composition through papers that stores no statement-to-root link.
///
/// FAILS IF: the three disagree on the roots of an answer, or the relation
/// and the composition need a statement row more.
#[test]
fn provenance_needs_no_stored_axis() {
    let mut w = world();
    let (a, c) = (w.set(&[A]), w.set(&[C]));
    let ends = [within(N1, a), within(N2, c)];
    const R: u8 = 5;
    const PAPER: u8 = 6;
    let with = |extra: &[Atom]| [&walk()[..], extra].concat();
    // Roots of the first hop, then of the second, of every walk A -> C.
    for (s, want) in [(S1, vec![R1, R2, R3]), (S2, vec![R3])] {
        let direct = with(&[atom(EV, s, R)]);
        let composed = with(&[atom(FROM, s, PAPER), atom(BY, PAPER, R)]);
        let want = w.mask(&want);
        assert_eq!(w.support(&direct, 6, &ends, usize::from(R)), want);
        assert_eq!(w.support(&composed, 7, &ends, usize::from(R)), want);
    }
    // The root stays correlated with the track: through Y only R3.
    let direct = with(&[atom(EV, S1, R)]);
    let by_track = w.cube.body_pair(&w.t, &direct, 6, &[], [M, R]).unwrap();
    assert!(by_track.contains(w.pos(X), w.pos(R2)));
    assert!(!by_track.contains(w.pos(Y), w.pos(R2)));
    // Asking for roots multiplies the bindings, so the walk count is read
    // from the recipe without the provenance atom.
    assert_eq!(w.count(&walk(), 5, &ends), 3);
    assert_eq!(w.count(&direct, 6, &ends), 4);

    // The stored axis: one row per (statement, root), so s1 is stored twice.
    let rows: Vec<[u32; 4]> = EVIDENCE
        .iter()
        .map(|&(s, r)| {
            let e = EDGES[S.iter().position(|&x| x == s).unwrap()];
            [s, e.0, e.1, r]
        })
        .collect();
    let refs: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
    let id = w.cube.add_nary_relation(&w.t, 4, &refs).unwrap();
    assert_eq!(w.cube.nary_rows(id).unwrap(), EVIDENCE.len());
    assert!(EVIDENCE.len() > EDGES.len(), "the axis repeats statements");
    // Same roots for the edge A -> X, read at the prefix (subject, object,
    // root) of the axis and from the two-atom recipe.
    let g = w.cube.nary_groups(&w.t, id, &[1, 2, 3, 0], 3).unwrap();
    let edge = [atom(SUBJ, 0, 1), atom(OBJ, 0, 2), atom(EV, 0, 3)];
    let x = w.set(&[X]);
    let roots = w.support(&edge, 4, &[within(1, a), within(2, x)], 3);
    for r in [R1, R2, R3] {
        let n = w.ids.len() as u64;
        let key = [A, X, r].iter().fold(0, |k, &i| k * n + w.pos(i) as u64);
        let stored = !g.rows_at(key).is_empty();
        assert_eq!(roots[0] >> w.pos(r) & 1 == 1, stored, "root {r}");
    }
}

/// FAILS IF: a projection changes the relation it reads, a withdrawn root
/// changes the walks, or an absent role is read as some coordinate.
#[test]
fn readings_do_not_change_the_relation_and_absence_is_no_coordinate() {
    let mut w = world();
    let spaces = |w: &World| [SUBJ, OBJ, EV].map(|r| w.cube.rel_space(r));
    let before = (spaces(&w), w.count(&walk(), 5, &[]));
    for demand in [[N1, N2], [N1, M], [S1, S2], [M, N2]] {
        w.cube.body_pair(&w.t, &walk(), 5, &[], demand).unwrap();
    }
    assert_eq!((spaces(&w), w.count(&walk(), 5, &[])), before);

    let roots = [&walk()[..], &[atom(EV, S1, 5)]].concat();
    let r2 = w.mask(&[R2])[0];
    assert_ne!(w.support(&roots, 6, &[], 5)[0] & r2, 0);
    w.cube.retire_edge(&w.t, EV, S[0], R2).unwrap();
    assert_eq!(w.support(&roots, 6, &[], 5)[0] & r2, 0);
    assert_eq!(w.count(&walk(), 5, &[]), before.1, "walks need no root");

    // s2 keeps its place and R1 stays a root of s1: only the pair goes, which
    // no column projection can show.
    let pair = |w: &World, st: u32, r: u32| {
        let p = w.cube.body_pair(&w.t, &roots, 6, &[], [S1, 5]).unwrap();
        p.contains(w.pos(st), w.pos(r))
    };
    w.cube.add_edge(&w.t, EV, S[1], R3).unwrap();
    assert!(pair(&w, S[1], R1));
    w.cube.retire_edge(&w.t, EV, S[1], R1).unwrap();
    assert!(!pair(&w, S[1], R1));
    assert!(pair(&w, S[0], R1) && pair(&w, S[1], R3));

    // s3 (X -> C) loses its object. It leaves every walk; its missing role
    // is not local position 0, which is A.
    w.cube.retire_edge(&w.t, OBJ, S[2], C).unwrap();
    assert_eq!(w.pos(A), 0);
    let s3 = w.set(&[S[2]]);
    assert_eq!(w.count(&walk(), 5, &[within(S2, s3)]), 0);
    let (a, c) = (w.set(&[A]), w.set(&[C]));
    assert_eq!(w.count(&walk(), 5, &[within(N1, a), within(N2, c)]), 1);
    w.cube.add_edge(&w.t, OBJ, S[2], C).unwrap();
    assert_eq!(w.count(&walk(), 5, &[]), before.1);
}

/// `SUM(weight(v))` over the bindings of a recipe, from counts alone: bit `b`
/// of the weight is the stored set `bits[b]`, so
/// `SUM = sum over b of 2^b * count(recipe, v in bits[b])`.
fn sum(w: &World, atoms: &[Atom], k: usize, r: &[Restrict], v: u8, bits: &[SetId]) -> u64 {
    bits.iter()
        .enumerate()
        .map(|(b, &s)| w.count(atoms, k, &[r, &[within(v, s)]].concat()) << b)
        .sum()
}

fn bit_sets(w: &mut World, weights: &[(u32, u64)]) -> Vec<SetId> {
    (0..6)
        .map(|b| {
            let ids: Vec<u32> = weights
                .iter()
                .filter(|x| x.1 >> b & 1 == 1)
                .map(|x| x.0)
                .collect();
            w.set(&ids)
        })
        .collect()
}

/// EXO-507. `SUM` is a consumer reading of a composed relation: the issue's
/// own bag (positions 2, 0, 2, 1 over 15, 30, 20, 40) and a walk.
///
/// FAILS IF: a repeated occurrence is summed once, or the sum over a
/// composition needs more than the counts it already answers.
#[test]
fn sum_is_a_reading_of_the_composed_relation() {
    let ids: Vec<u64> = (1..=60).collect();
    let t = table(&ids);
    // Occurrence ordinal to row: the bag is a relation, its order a coordinate.
    let rows = [11u32, 12, 13, 14];
    let occ: Vec<(u32, u32)> = [2usize, 0, 2, 1]
        .iter()
        .enumerate()
        .map(|(o, &p)| (o as u32 + 1, rows[p]))
        .collect();
    let cube = Cube::new(&t, &t.seal(), TILE, &[&occ]).unwrap();
    let mut w = World { t, cube, ids };
    let values = [15u64, 30, 20, 40];
    let weights: Vec<(u32, u64)> = rows.into_iter().zip(values).collect();
    let bits = bit_sets(&mut w, &weights);
    let bag = [atom(0, 0, 1)];
    assert_eq!(sum(&w, &bag, 2, &[], 1, &bits), 85);
    // The same number as a dot product with the per-row counts.
    let scan = w.cube.scan(0).unwrap();
    let counts = w.cube.column_counts(&w.t, scan, 1).unwrap();
    let dot: i64 = weights
        .iter()
        .map(|&(r, v)| counts[w.pos(r)] * v as i64)
        .sum();
    assert_eq!(dot, 85);
    // The support answers another question.
    let present = w.support(&bag, 2, &[], 1);
    let set_sum: u64 = weights
        .iter()
        .filter(|&&(r, _)| present[0] >> w.pos(r) & 1 == 1)
        .map(|x| x.1)
        .sum();
    assert_eq!(set_sum, 65);

    // Over a composition: every walk A -> C pays the weight of its
    // intermediate, X = 10 twice and Y = 7 once.
    let mut w = world();
    let bits = bit_sets(&mut w, &[(X, 10), (Y, 7)]);
    let (a, c) = (w.set(&[A]), w.set(&[C]));
    let ends = [within(N1, a), within(N2, c)];
    assert_eq!(sum(&w, &walk(), 5, &ends, M, &bits), 27);
}

/// OPEN GAP, pinned: a body composes inside one tile only. Turns red when a
/// tiled cube answers a body.
#[test]
fn open_gap_a_body_refuses_a_cube_of_two_tiles() {
    let map = |lo: u64| {
        let ids: Vec<u64> = (lo..lo + 256).collect();
        Some(LocalMap::prepare(Width::W256, &ids).unwrap())
    };
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(0, map(0)), (1, map(256))]);
    let e: Vec<(u32, u32)> = (0..300).map(|x| (x, x + 1)).collect();
    let mut cube = Cube::new_tiled(&t, &t.seal(), &[0, 1], &[&e]).unwrap();
    let chain = [atom(0, 0, 1), atom(0, 1, 2)];
    assert!(matches!(
        cube.body_answer(&t, &chain, 3),
        Err(BodyRefusal::Cube(CubeRefusal::Tiled))
    ));
    // The two-relation join of the same cube does answer across tiles.
    let (l, r) = (cube.scan(0).unwrap(), cube.scan(0).unwrap());
    let j = cube.join(l, 1, r, 0).unwrap();
    assert_eq!(cube.join_size(&t, j).unwrap(), 299);
}
