//! `Cube::materialize_view`: the cells of a single-relation view.
//!
//! The oracle is the input bag itself, never the cube: a scan answers the
//! relation's rows in row order, repeats kept; a bind answers the rows whose
//! column holds the value. The ids are scattered, so a coordinate is never
//! the id and an egress that skipped the decode would be caught.

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal};

const TILE: TileId = 2;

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

/// A bag of `len` pairs over `k` scattered ids, with repeats.
fn bag(seed: u64) -> Vec<(u32, u32)> {
    let mut g = Lcg(seed);
    let k = 2 + g.next(40);
    let len = 1 + g.next(80);
    (0..len)
        .map(|_| (7_919 * (1 + g.next(k)), 7_919 * (1 + g.next(k))))
        .collect()
}

fn table(ids: impl Iterator<Item = u32>) -> MapTable {
    let mut ids: Vec<u64> = ids.map(u64::from).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    t
}

fn wide(rows: &[(u32, u32)]) -> Vec<(u64, u64)> {
    rows.iter()
        .map(|&(a, b)| (u64::from(a), u64::from(b)))
        .collect()
}

#[test]
fn a_scan_answers_the_bag_in_row_order() {
    let mut repeats = 0;
    for seed in 0..50 {
        let rows = bag(seed);
        let t = table(rows.iter().flat_map(|&(a, b)| [a, b]));
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&rows]).unwrap();
        let scan = cube.scan(0).unwrap();
        assert_eq!(
            cube.materialize_view(&t, scan).unwrap(),
            wide(&rows),
            "seed {seed}"
        );
        let mut sorted = rows.clone();
        sorted.sort_unstable();
        sorted.dedup();
        repeats += usize::from(sorted.len() < rows.len());
    }
    // Anti-vacuity: the bags do repeat pairs, so a set-valued egress fails.
    assert!(repeats > 10, "only {repeats} of 50 bags repeat a pair");
}

#[test]
fn a_bind_answers_the_rows_holding_the_value() {
    for seed in 0..50 {
        let rows = bag(seed);
        let t = table(rows.iter().flat_map(|&(a, b)| [a, b]));
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&rows]).unwrap();
        for col in [0u8, 1] {
            for &(a, b) in &rows {
                let v = if col == 0 { a } else { b };
                let scan = cube.scan(0).unwrap();
                let bound = cube.bind(&t, scan, col, v).unwrap();
                let want: Vec<(u32, u32)> = rows
                    .iter()
                    .copied()
                    .filter(|&(x, y)| if col == 0 { x == v } else { y == v })
                    .collect();
                assert!(!want.is_empty());
                assert_eq!(
                    cube.materialize_view(&t, bound).unwrap(),
                    wide(&want),
                    "seed {seed}, column {col}, value {v}"
                );
            }
        }
    }
}

#[test]
fn a_bind_to_an_unmapped_id_answers_nothing() {
    let rows = bag(3);
    let t = table(rows.iter().flat_map(|&(a, b)| [a, b]));
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[&rows]).unwrap();
    let scan = cube.scan(0).unwrap();
    let bound = cube.bind(&t, scan, 0, 1).unwrap();
    assert_eq!(cube.materialize_view(&t, bound).unwrap(), Vec::new());
}

#[test]
fn a_tiled_scan_decodes_through_every_tile() {
    let mut g = Lcg(11);
    let ids: Vec<u64> = (0..300).map(|i| 1_000 + 13 * i).collect();
    let (first, second) = ids.split_at(200);
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![
            (4, Some(LocalMap::prepare(Width::W256, first).unwrap())),
            (5, Some(LocalMap::prepare(Width::W256, second).unwrap())),
        ],
    );
    let rows: Vec<(u32, u32)> = (0..120)
        .map(|_| {
            (
                ids[g.next(300) as usize] as u32,
                ids[g.next(300) as usize] as u32,
            )
        })
        .collect();
    let mut cube = Cube::new_tiled(&t, &t.seal(), &[4, 5], &[&rows]).unwrap();
    assert!(rows.iter().any(|&(a, _)| u64::from(a) >= second[0]));
    let scan = cube.scan(0).unwrap();
    assert_eq!(cube.materialize_view(&t, scan).unwrap(), wide(&rows));
}

#[test]
fn a_restricted_view_and_a_join_are_refused() {
    let rows = vec![(10, 20), (20, 30)];
    let t = table([10, 20, 30].into_iter());
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[&rows]).unwrap();
    let set = cube.add_set(&t, &[20]).unwrap();
    let scan = cube.scan(0).unwrap();
    let kept = cube.restrict(scan, 1, set).unwrap();
    assert_eq!(
        cube.materialize_view(&t, kept),
        Err(CubeRefusal::RestrictedMaterialize)
    );
    let (l, r) = (cube.scan(0).unwrap(), cube.scan(0).unwrap());
    let j = cube.join(l, 1, r, 0).unwrap();
    assert_eq!(cube.materialize_view(&t, j), Err(CubeRefusal::NotASide));
}
