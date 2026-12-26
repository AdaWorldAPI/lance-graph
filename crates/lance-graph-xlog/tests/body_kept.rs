//! A body's rows over some of its variables (`Cube::materialize_kept_over`):
//! each row once, and work that follows the rows, not the witnesses. The
//! oracle is nested loops over the input pairs.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::{Atom, BodyRefusal, Cube, PresenceAtom, Restrict, SetExpr};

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

/// Ids scattered by a stride, so a coordinate is never its id.
fn id(x: u32) -> u32 {
    1_000 + 7 * x
}

fn table(n: u32) -> MapTable {
    let ids: Vec<u64> = (0..n).map(|x| u64::from(id(x))).collect();
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    t
}

fn atom(rel: u32, a: u8, b: u8) -> Atom {
    Atom { rel, vars: [a, b] }
}

/// Every choice and order of kept variables of a four-variable body with a
/// cycle, an inequality, a set and a presence operand gives the distinct
/// projection of its witnesses, and as many rows as that has.
#[test]
fn kept_variables_are_the_distinct_projection() {
    let keeps: Vec<Vec<u8>> = (1u32..16)
        .flat_map(|m| {
            let up: Vec<u8> = (0..4).filter(|v| m >> v & 1 == 1).collect();
            let down = up.iter().rev().copied().collect();
            [up, down]
        })
        .chain([vec![2, 0, 3], vec![1, 3, 0, 2]])
        .collect();
    let (mut fewer, mut empty) = (0, 0);
    for seed in 0..60 {
        let mut g = Lcg(seed);
        let n = 4 + g.next(9);
        let len = 2 * n + g.next(8);
        let mut pairs =
            || -> Vec<(u32, u32)> { (0..len).map(|_| (id(g.next(n)), id(g.next(n)))).collect() };
        let rels = [pairs(), pairs(), pairs(), pairs()];
        let t = table(n);
        let refs: Vec<&[(u32, u32)]> = rels.iter().map(Vec::as_slice).collect();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &refs).unwrap();
        let members: Vec<u32> = (0..n).filter(|x| x % 3 != 0).map(id).collect();
        let set = SetExpr::Set(cube.add_set(&t, &members).unwrap());
        // a(0,1), b(1,2), c(2,0), d(3,2) from a plane, 0 != 3, 1 in the set.
        let atoms = [atom(0, 0, 1), atom(1, 1, 2), atom(2, 2, 0)];
        let plane = cube
            .body_pair(&t, &[atom(3, 0, 1)], 2, &[], [0, 1])
            .unwrap();
        let presence = [PresenceAtom {
            plane: (&plane).into(),
            vars: [3, 2],
        }];
        let restrict = [Restrict { var: 1, set }];
        let mut all: BTreeSet<[u32; 4]> = BTreeSet::new();
        for &(x0, x1) in &rels[0] {
            for &(_, x2) in rels[1].iter().filter(|p| p.0 == x1) {
                for &(x3, _) in rels[3].iter().filter(|p| p.1 == x2) {
                    if rels[2].contains(&(x2, x0)) && x0 != x3 && members.contains(&x1) {
                        all.insert([x0, x1, x2, x3]);
                    }
                }
            }
        }
        for keep in &keeps {
            let before = cube.stats().rows_materialized;
            let flat = cube
                .materialize_kept_over(&t, &atoms, &presence, 4, &[[0, 3]], &restrict, keep)
                .unwrap();
            let got: Vec<Vec<u32>> = flat
                .chunks(keep.len())
                .map(|r| r.iter().map(|&g| g as u32).collect())
                .collect();
            let want: BTreeSet<Vec<u32>> = all
                .iter()
                .map(|w| keep.iter().map(|&v| w[usize::from(v)]).collect())
                .collect();
            assert_eq!(
                got.len(),
                want.len(),
                "seed {seed} keep {keep:?}: a row twice"
            );
            assert_eq!(got.into_iter().collect::<BTreeSet<_>>(), want);
            let built = cube.stats().rows_materialized - before;
            assert_eq!(built, want.len() as u64);
            fewer += usize::from(want.len() < all.len());
        }
        empty += usize::from(all.is_empty());
    }
    assert!(
        fewer > 300,
        "{fewer} projections with fewer rows than witnesses"
    );
    assert!(empty < 30, "{empty} empty bodies");
}

/// Three ends of a star with 200^5 bindings between them: 27 rows, and the
/// bindings are never walked. A walk that did would not finish.
#[test]
fn the_dropped_variables_are_not_enumerated() {
    let all: Vec<(u32, u32)> = (0..200)
        .flat_map(|x| (0..200).map(move |y| (id(x), id(y))))
        .collect();
    let ends: Vec<(u32, u32)> = (0..3)
        .flat_map(|x| (0..200).map(move |y| (id(x), id(y))))
        .collect();
    let t = table(200);
    let cube = Cube::new(&t, &t.seal(), TILE, &[&ends, &all]).unwrap();
    // 0, 6 and 7 are the ends; 1..=5 lie between them.
    let atoms = [
        atom(0, 0, 1),
        atom(1, 1, 2),
        atom(1, 2, 3),
        atom(1, 3, 4),
        atom(1, 4, 5),
        atom(0, 6, 3),
        atom(0, 7, 5),
    ];
    let keep = |keep: &[u8]| {
        cube.materialize_kept_over(&t, &atoms, &[], 8, &[], &[], keep)
            .unwrap()
    };
    assert_eq!(keep(&[0, 6, 7]).len(), 3 * 27);
    assert_eq!(keep(&[0]), [0, 1, 2].map(|x| u64::from(id(x))));
}

/// A kept prefix that leads nowhere is given up at once: the first five
/// variables alone fit 200^5 ways, and none of them has a row.
#[test]
fn a_prefix_without_a_row_is_not_extended() {
    let all: Vec<(u32, u32)> = (0..200)
        .flat_map(|x| (0..200).map(move |y| (id(x), id(y))))
        .collect();
    let t = table(200);
    // `b` starts where `c` never ends, so 6 and 7 meet nowhere.
    let cube = Cube::new(
        &t,
        &t.seal(),
        TILE,
        &[&all, &[(id(1), id(2))], &[(id(4), id(3))]],
    )
    .unwrap();
    let atoms = [
        atom(0, 0, 1),
        atom(0, 1, 2),
        atom(0, 2, 3),
        atom(0, 3, 4),
        atom(0, 4, 5),
        atom(1, 5, 6),
        atom(2, 7, 6),
    ];
    let rows = cube
        .materialize_kept_over(&t, &atoms, &[], 8, &[], &[], &[0, 1, 2, 3, 4, 5, 7])
        .unwrap();
    assert!(rows.is_empty());
}

/// What is refused: no kept variable, one twice, and one the body lacks.
#[test]
fn refusals() {
    let t = table(4);
    let e = [(id(0), id(1))];
    let cube = Cube::new(&t, &t.seal(), TILE, &[&e]).unwrap();
    let kept =
        |keep: &[u8]| cube.materialize_kept_over(&t, &[atom(0, 0, 1)], &[], 2, &[], &[], keep);
    assert_eq!(kept(&[]), Err(BodyRefusal::Arity(0)));
    assert_eq!(kept(&[1, 1]), Err(BodyRefusal::SameDemand));
    assert!(matches!(
        kept(&[0, 2]),
        Err(BodyRefusal::VarOutOfRange { var: 2, .. })
    ));
    assert_eq!(kept(&[1]), Ok(vec![u64::from(id(1))]));
}
