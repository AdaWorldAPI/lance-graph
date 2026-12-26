//! A body operand read from a presence plane (`PresenceAtom`) instead of a
//! cube relation.
//!
//! The oracle is always the input pairs themselves, never the cube: a
//! presence operand taken from a relation must answer exactly as the
//! relation atom does, and a semi-naive fixpoint whose recursive operand is
//! the previous delta must equal a naive fixpoint over the pairs.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{Axis, LocalMap, MapTable, PairPlane, TileId, Width};
use lance_graph_dt64::relation::{RelNo, RelationSource};
use lance_graph_xlog::cube::{Atom, BodyRefusal, Cube, OperandPlane, PairAnswer, PresenceAtom};

const TILE: TileId = 3;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(n)) as u32
    }
}

/// Ids `1..=n` scattered by a stride, so a coordinate is never its id.
fn id(x: u32) -> u32 {
    1_000 + 7 * x
}

fn table(n: u32) -> MapTable {
    let ids: Vec<u64> = (0..n).map(|x| u64::from(id(x))).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    t
}

fn pairs(g: &mut Lcg, n: u32, len: u32) -> Vec<(u32, u32)> {
    (0..len).map(|_| (id(g.next(n)), id(g.next(n)))).collect()
}

/// The relation's own presence, as `body_pair` over its single atom.
fn plane_of(cube: &Cube, t: &MapTable, rel: u32) -> PairAnswer {
    cube.body_pair(t, &[Atom { rel, vars: [0, 1] }], 2, &[], [0, 1])
        .unwrap()
}

/// FAILS IF: a presence operand taken from a relation answers differently
/// from that relation's atom, in any position of a triangle body, for any
/// demand.
#[test]
fn a_presence_operand_answers_as_the_relation_it_was_taken_from() {
    let mut nonempty = 0;
    for seed in 0..40 {
        let mut g = Lcg(seed);
        let n = 4 + g.next(60);
        let (e1, e2, e3) = (
            pairs(&mut g, n, 3 * n),
            pairs(&mut g, n, 3 * n),
            pairs(&mut g, n, 3 * n),
        );
        let t = table(n);
        let cube = Cube::new(&t, &t.seal(), TILE, &[&e1, &e2, &e3]).unwrap();
        let atoms = [
            Atom {
                rel: 0,
                vars: [0, 1],
            },
            Atom {
                rel: 1,
                vars: [1, 2],
            },
            Atom {
                rel: 2,
                vars: [0, 2],
            },
        ];
        for at in 0..3 {
            let plane = plane_of(&cube, &t, atoms[at].rel);
            let rest: Vec<Atom> = (0..3).filter(|&i| i != at).map(|i| atoms[i]).collect();
            let p = [PresenceAtom {
                plane: (&plane).into(),
                vars: atoms[at].vars,
            }];
            for demand in [[0u8, 1], [0, 2], [1, 2], [2, 0]] {
                let want = cube.body_pair(&t, &atoms, 3, &[], demand).unwrap();
                let got = cube
                    .body_pair_over(&t, &rest, &p, 3, &[], &[], demand)
                    .unwrap();
                assert_eq!(
                    got.rows(),
                    want.rows(),
                    "seed {seed} at {at} demand {demand:?}"
                );
                nonempty += usize::from(!want.is_empty());
            }
            let want = cube.materialize_witnesses(&t, &atoms, 3).unwrap();
            let got = cube
                .materialize_witnesses_over(&t, &rest, &p, 3, &[], &[])
                .unwrap();
            assert_eq!(got, want, "seed {seed} at {at} witnesses");
        }
    }
    assert!(nonempty > 100, "the fixtures have triangles: {nonempty}");
}

/// FAILS IF: the operand is not actually read: a different plane in the
/// same position must change the answer.
#[test]
fn a_different_plane_changes_the_answer() {
    let mut g = Lcg(7);
    let n = 40;
    let (e1, e2, e3) = (
        pairs(&mut g, n, 120),
        pairs(&mut g, n, 120),
        pairs(&mut g, n, 120),
    );
    let t = table(n);
    let cube = Cube::new(&t, &t.seal(), TILE, &[&e1, &e2, &e3]).unwrap();
    let rest = [
        Atom {
            rel: 1,
            vars: [1, 2],
        },
        Atom {
            rel: 2,
            vars: [0, 2],
        },
    ];
    let a = plane_of(&cube, &t, 0);
    let b = plane_of(&cube, &t, 1);
    let with = |pl: &PairAnswer| {
        cube.body_pair_over(
            &t,
            &rest,
            &[PresenceAtom {
                plane: pl.into(),
                vars: [0, 1],
            }],
            3,
            &[],
            &[],
            [0, 2],
        )
        .unwrap()
    };
    assert_ne!(with(&a).rows(), with(&b).rows());
}

/// FAILS IF: a plane from another frame issue or over another extent is
/// read instead of refused.
#[test]
fn a_foreign_plane_is_refused() {
    let mut g = Lcg(3);
    let n = 20;
    let e = pairs(&mut g, n, 40);
    let t = table(n);
    let cube = Cube::new(&t, &t.seal(), TILE, &[&e]).unwrap();
    let rest = [Atom {
        rel: 0,
        vars: [1, 2],
    }];
    // Another table at the same extent and ids: another frame issue.
    let t_other = table(n);
    let other = Cube::new(&t_other, &t_other.seal(), TILE, &[&e]).unwrap();
    let foreign = plane_of(&other, &t_other, 0);
    let p = [PresenceAtom {
        plane: (&foreign).into(),
        vars: [0, 1],
    }];
    assert_eq!(
        cube.body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
            .unwrap_err(),
        BodyRefusal::ForeignAnswer
    );
    // Another extent.
    let t2 = table(n + 5);
    let wider = Cube::new(&t2, &t2.seal(), TILE, &[&e]).unwrap();
    let w = plane_of(&wider, &t2, 0);
    let p = [PresenceAtom {
        plane: (&w).into(),
        vars: [0, 1],
    }];
    assert_eq!(
        cube.body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
            .unwrap_err(),
        BodyRefusal::ForeignAnswer
    );
    // The cube's own plane is read.
    let own = plane_of(&cube, &t, 0);
    let p = [PresenceAtom {
        plane: (&own).into(),
        vars: [0, 1],
    }];
    assert!(cube
        .body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
        .is_ok());
}

/// FAILS IF: the plane difference is not `self ∧¬ other`, or emptiness is
/// misreported.
#[test]
fn andnot_is_the_pairs_not_in_the_other_plane() {
    let mut g = Lcg(11);
    let n = 50;
    let (a, b) = (pairs(&mut g, n, 150), pairs(&mut g, n, 150));
    let t = table(n);
    let cube = Cube::new(&t, &t.seal(), TILE, &[&a, &b]).unwrap();
    let pa = plane_of(&cube, &t, 0);
    let pb = plane_of(&cube, &t, 1);
    let mut d = pa.clone();
    d.andnot_assign(&pb).unwrap();
    let (sa, sb): (BTreeSet<_>, BTreeSet<_>) =
        (a.iter().copied().collect(), b.iter().copied().collect());
    let pos = |i: u32| ((i - 1_000) / 7) as usize;
    for x in 0..n as usize {
        for y in 0..n as usize {
            let k = (id(x as u32), id(y as u32));
            assert_eq!(d.contains(x, y), sa.contains(&k) && !sb.contains(&k));
        }
    }
    let _ = pos;
    assert!(!d.is_empty() && d.pairs() < pa.pairs());
    let mut z = pa.clone();
    z.andnot_assign(&pa).unwrap();
    assert!(z.is_empty());
}

/// The naive fixpoint of `e1(X,Y) :- seed(X,Y). e1(X,Y) :- e1(X,Z), e2(Z,Y), e3(X,Y).`
/// over the input pairs.
fn naive(seed: &[(u32, u32)], e2: &[(u32, u32)], e3: &[(u32, u32)]) -> BTreeSet<(u32, u32)> {
    let e3s: BTreeSet<_> = e3.iter().copied().collect();
    let mut e1: BTreeSet<(u32, u32)> = seed.iter().copied().collect();
    loop {
        let mut grew = false;
        for &(x, z) in e1.clone().iter() {
            for &(z2, y) in e2 {
                if z2 == z && e3s.contains(&(x, y)) {
                    grew |= e1.insert((x, y));
                }
            }
        }
        if !grew {
            return e1;
        }
    }
}

/// FAILS IF: a semi-naive fixpoint whose recursive operand is the previous
/// delta, kept as presence and never decoded, differs from the naive
/// fixpoint over the pairs; or a round decodes a row or adds a relation.
#[test]
fn a_semi_naive_fixpoint_over_presence_equals_the_naive_one() {
    let mut multi_round = 0;
    for s in 0..40 {
        let mut g = Lcg(100 + s);
        let n = 6 + g.next(40);
        let len = 1 + g.next(4);
        let seed = pairs(&mut g, n, len);
        // A successor chain in e2 makes the recursion walk; e3 dense enough
        // that most steps survive the restriction.
        let mut e2: Vec<(u32, u32)> = (0..n - 1).map(|z| (id(z), id(z + 1))).collect();
        e2.extend(pairs(&mut g, n, n / 4));
        let e3 = pairs(&mut g, n, n * n / 2);
        let t = table(n);
        let cube = Cube::new(&t, &t.seal(), TILE, &[&seed, &e2, &e3]).unwrap();
        let rest = [
            Atom {
                rel: 1,
                vars: [1, 2],
            },
            Atom {
                rel: 2,
                vars: [0, 2],
            },
        ];
        let mut full = plane_of(&cube, &t, 0);
        let mut delta = full.clone();
        let before = cube.stats();
        let mut rounds = 0;
        while !delta.is_empty() {
            rounds += 1;
            let p = [PresenceAtom {
                plane: (&delta).into(),
                vars: [0, 1],
            }];
            let mut next = cube
                .body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
                .unwrap();
            next.andnot_assign(&full).unwrap();
            full.or_assign(&next).unwrap();
            delta = next;
            assert!(
                rounds <= n as usize * n as usize,
                "bounded by the pair space"
            );
        }
        let after = cube.stats();
        assert_eq!(
            after.rows_materialized, before.rows_materialized,
            "seed {s}: a round decoded rows"
        );
        assert_eq!(
            after.relations_added, before.relations_added,
            "seed {s}: a round added a relation"
        );
        assert_eq!(
            after.operands_prepared - before.operands_prepared,
            rounds as u64
        );
        let want = naive(&seed, &e2, &e3);
        let mut got = BTreeSet::new();
        for x in 0..n as usize {
            for y in 0..n as usize {
                if full.contains(x, y) {
                    got.insert((id(x as u32), id(y as u32)));
                }
            }
        }
        assert_eq!(got, want, "seed {s}");
        multi_round += usize::from(rounds > 2);
    }
    assert!(multi_round > 5, "the fixtures recurse: {multi_round}");
}

// ---------------------------------------------------------------------------
// Coordinate domain: frame issue AND tile.
//
// One frame can hold several tiles of equal size. A plane's rows index one
// tile's local positions, so a plane from another tile of the same frame is
// another coordinate domain even though its frame and extent match.
// ---------------------------------------------------------------------------

const TILE_A: TileId = 0;
const TILE_B: TileId = 1;
const SIDE: u32 = 12;

/// Tile A's ids are `100 + x`, tile B's `9000 + 5x`: the same local
/// positions name different global identities.
fn id_a(x: u32) -> u32 {
    100 + x
}
fn id_b(x: u32) -> u32 {
    9000 + 5 * x
}

/// One frame over two tiles of `SIDE` positions each, and one cube on each
/// tile over the same local edge pattern `x -> x + 1`.
fn two_tiles() -> (MapTable, Cube, Cube) {
    let a: Vec<u64> = (0..SIDE).map(|x| u64::from(id_a(x))).collect();
    let b: Vec<u64> = (0..SIDE).map(|x| u64::from(id_b(x))).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![
            (TILE_A, Some(LocalMap::prepare(Width::W256, &a).unwrap())),
            (TILE_B, Some(LocalMap::prepare(Width::W256, &b).unwrap())),
        ],
    );
    let frame = t.seal();
    let ea: Vec<(u32, u32)> = (0..SIDE - 1).map(|x| (id_a(x), id_a(x + 1))).collect();
    let eb: Vec<(u32, u32)> = (0..SIDE - 1).map(|x| (id_b(x), id_b(x + 1))).collect();
    let ca = Cube::new(&t, &frame, TILE_A, &[&ea]).unwrap();
    let cb = Cube::new(&t, &frame, TILE_B, &[&eb]).unwrap();
    (t, ca, cb)
}

/// The fixture is what the tests below need it to be: one frame issue, equal
/// extents, the same local pattern, and different global identities.
#[test]
fn the_two_tile_fixture_shares_frame_extent_and_pattern_but_not_identity() {
    let (t, ca, cb) = two_tiles();
    let pa = plane_of(&ca, &t, 0);
    let pb = plane_of(&cb, &t, 0);
    assert_eq!(pa.positions(), pb.positions());
    assert_eq!(pa.rows(), pb.rows(), "same local pattern");
    assert_ne!(pa.tile(), pb.tile());
    let frame = t.seal();
    let ga = t.map(&frame, TILE_A).unwrap().globals().to_vec();
    let gb = t.map(&frame, TILE_B).unwrap().globals().to_vec();
    assert_eq!(ga.len(), gb.len());
    assert!(
        ga.iter().zip(&gb).all(|(a, b)| a != b),
        "local x names different ids"
    );
}

/// FAILS IF: a plane from another tile of the same frame, at equal extent and
/// with the same local pattern, is read as an operand or combined, instead of
/// refused before anything is read or changed.
#[test]
fn a_plane_from_another_tile_of_the_same_frame_is_refused() {
    let (t, ca, cb) = two_tiles();
    let rest = [Atom {
        rel: 0,
        vars: [1, 2],
    }];
    let own = plane_of(&ca, &t, 0);
    let foreign = plane_of(&cb, &t, 0);

    // Same tile and frame: admitted.
    let p = [PresenceAtom {
        plane: (&own).into(),
        vars: [0, 1],
    }];
    let ans = ca
        .body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
        .unwrap();
    assert!(!ans.is_empty(), "the admitted path answers something");
    assert!(ca
        .materialize_witnesses_over(&t, &rest, &p, 3, &[], &[])
        .is_ok());

    // Another tile: refused as an operand and at egress.
    let before = ca.stats().operands_prepared;
    let p = [PresenceAtom {
        plane: (&foreign).into(),
        vars: [0, 1],
    }];
    assert_eq!(
        ca.body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
            .unwrap_err(),
        BodyRefusal::ForeignAnswer
    );
    assert_eq!(
        ca.materialize_witnesses_over(&t, &rest, &p, 3, &[], &[])
            .unwrap_err(),
        BodyRefusal::ForeignAnswer
    );
    assert_eq!(
        ca.stats().operands_prepared,
        before,
        "refused before preparing"
    );

    // Another tile: refused by both plane updates, destination unchanged.
    let mut dst = own.clone();
    assert_eq!(dst.or_assign(&foreign), Err(BodyRefusal::ForeignAnswer));
    assert_eq!((dst.rows(), dst.pairs()), (own.rows(), own.pairs()));
    assert_eq!(dst.andnot_assign(&foreign), Err(BodyRefusal::ForeignAnswer));
    assert_eq!((dst.rows(), dst.pairs()), (own.rows(), own.pairs()));

    // Same tile: both updates admitted, and andnot actually clears.
    dst.andnot_assign(&own).unwrap();
    assert!(dst.is_empty());
    dst.or_assign(&own).unwrap();
    assert_eq!(dst.rows(), own.rows());
}

/// FAILS IF: a plane from another frame, or one taken before the cube was
/// rebased onto a newer frame, is combined or read; a refused update changes
/// its destination.
#[test]
fn foreign_and_stale_frames_are_refused_and_leave_the_destination_unchanged() {
    let (mut t, mut ca, _) = two_tiles();
    let rest = [Atom {
        rel: 0,
        vars: [1, 2],
    }];
    let own = plane_of(&ca, &t, 0);

    // Foreign frame: another table, same tile id and extent.
    let (t2, ca2, _) = two_tiles();
    let foreign = plane_of(&ca2, &t2, 0);
    let mut dst = own.clone();
    assert_eq!(dst.or_assign(&foreign), Err(BodyRefusal::ForeignAnswer));
    assert_eq!(dst.andnot_assign(&foreign), Err(BodyRefusal::ForeignAnswer));
    assert_eq!((dst.rows(), dst.pairs()), (own.rows(), own.pairs()));

    // Stale frame: the table re-seals, the cube rebases, the old plane is
    // refused by the rebased cube.
    t.advance(1, 1, vec![]);
    let fresh = t.seal();
    ca.rebase(&t, &fresh).unwrap();
    let p = [PresenceAtom {
        plane: (&own).into(),
        vars: [0, 1],
    }];
    assert_eq!(
        ca.body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
            .unwrap_err(),
        BodyRefusal::ForeignAnswer
    );
    let current = plane_of(&ca, &t, 0);
    let mut dst = current.clone();
    assert_eq!(dst.or_assign(&own), Err(BodyRefusal::ForeignAnswer));
    assert_eq!(dst.andnot_assign(&own), Err(BodyRefusal::ForeignAnswer));
    assert_eq!((dst.rows(), dst.pairs()), (current.rows(), current.pairs()));
    // The current plane is read.
    let p = [PresenceAtom {
        plane: (&current).into(),
        vars: [0, 1],
    }];
    assert!(ca
        .body_pair_over(&t, &rest, &p, 3, &[], &[], [0, 2])
        .is_ok());
}

/// The plane `cube` keeps for `rel`, lent.
fn lent(cube: &Cube, rel: u32) -> OperandPlane<'_> {
    let plane = cube.borrow_relation(RelNo::from(rel)).unwrap();
    OperandPlane::Lent { plane, tile: TILE }
}

/// `e0(0, 1), e1(1, 2), e2(0, 2)`, each atom either the relation, its answer
/// copied, or its plane lent, in every combination.
/// FAILS IF: a lent plane is read transposed, a copied operand after a lent one
/// takes the wrong copy, or a lent plane is copied.
#[test]
fn a_lent_plane_answers_as_the_relation_and_is_not_copied() {
    let atoms = [(0, [0, 1]), (1, [1, 2]), (2, [0, 2])].map(|(rel, vars)| Atom { rel, vars });
    let (mut nonempty, mut asymmetric) = (0, 0);
    for seed in 0..20 {
        let mut g = Lcg(seed);
        let n = 4 + g.next(60);
        let e = [0; 3].map(|_| pairs(&mut g, n, 3 * n));
        let t = table(n);
        let cube = Cube::new(&t, &t.seal(), TILE, &[&e[0], &e[1], &e[2]]).unwrap();
        let answers = [0, 1, 2].map(|rel| plane_of(&cube, &t, rel));
        for form in 0..27u32 {
            let (mut rest, mut over, mut copied) = (Vec::new(), Vec::new(), 0);
            for (i, a) in atoms.iter().enumerate() {
                let plane = match form / 3u32.pow(i as u32) % 3 {
                    0 => {
                        rest.push(*a);
                        continue;
                    }
                    1 => {
                        copied += 1;
                        (&answers[i]).into()
                    }
                    _ => lent(&cube, a.rel),
                };
                over.push(PresenceAtom {
                    plane,
                    vars: a.vars,
                });
            }
            let want = cube.body_pair(&t, &atoms, 3, &[], [2, 0]).unwrap();
            let before = cube.stats().operands_prepared;
            let got = cube
                .body_pair_over(&t, &rest, &over, 3, &[], &[], [2, 0])
                .unwrap();
            assert_eq!(got.rows(), want.rows(), "seed {seed} form {form}");
            assert_eq!(cube.stats().operands_prepared - before, copied);
            nonempty += usize::from(!want.is_empty());
        }
        let back = cube.body_pair(&t, &[atoms[0]], 2, &[], [1, 0]).unwrap();
        asymmetric += usize::from(back.rows() != answers[0].rows());
    }
    assert!(nonempty > 200 && asymmetric > 15, "{nonempty} {asymmetric}");
}

/// FAILS IF: a lent plane's pair past the cube's positions counts, or a plane
/// of another tile, frame issue or axis is read as this cube's.
#[test]
fn a_lent_plane_is_read_only_within_the_cubes_domain() {
    let t = table(10);
    let e: Vec<(u32, u32)> = (0..9).map(|x| (id(x), id(x + 1))).collect();
    let cube = Cube::new(&t, &t.seal(), TILE, &[&e]).unwrap();
    let hop = Atom {
        rel: 0,
        vars: [0, 1],
    };
    // `e(0, 1)` then the lent plane, by its two ends.
    let two = |plane: &PairPlane, tile| {
        let p = [PresenceAtom {
            plane: OperandPlane::Lent { plane, tile },
            vars: [1, 2],
        }];
        cube.body_pair_over(&t, &[hop], &p, 3, &[], &[], [0, 2])
    };
    let axis = Axis::new(Width::W256, 1);
    let built = |frame, src, dst| {
        let mut plane = PairPlane::new(frame, src, dst);
        for x in 0..9 {
            plane.insert(x, x + 1).unwrap();
        }
        plane
    };
    let mut plane = built(cube.frame(), axis, axis);
    let want = two(&plane, TILE).unwrap();
    assert_eq!(want.pairs(), 8);
    for (x, y) in [(3, 200), (200, 3), (200, 201), (9, 10), (10, 9)] {
        plane.insert(x, y).unwrap();
    }
    assert_eq!(two(&plane, TILE).unwrap().rows(), want.rows());

    let foreign = Err(BodyRefusal::ForeignAnswer);
    assert_eq!(two(&plane, TILE + 1).map(|a| a.pairs()), foreign);
    let wide = Axis::new(Width::W256, 2);
    let narrow = Axis::new(Width::W64, 4);
    for (src, dst) in [(wide, axis), (axis, wide), (narrow, axis)] {
        let other = built(cube.frame(), src, dst);
        assert_eq!(two(&other, TILE).map(|a| a.pairs()), foreign);
    }
    // The same map, issued by another table.
    let elsewhere = table(10);
    let there = Cube::new(&elsewhere, &elsewhere.seal(), TILE, &[&e]).unwrap();
    let theirs = there.borrow_relation(RelNo::from(0u32)).unwrap();
    assert_eq!(two(theirs, TILE).map(|a| a.pairs()), foreign);
}
