//! Cost of building a tiled cube from one relation, and of staging one edge on
//! it: over stored maps and over a standing table with the same ids. Both cubes
//! are compared in `tests/standing_cube.rs`; the join size is compared here.
//!
//! `cargo run --release -p lance-graph-xlog --example place_cost`

use std::hint::black_box;
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::{Cube, EdgeOp};

fn stored(tiles: u32) -> MapTable {
    let maps = (0..tiles).map(|t| {
        let ids: Vec<u64> = (t * 256..(t + 1) * 256).map(u64::from).collect();
        (t, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
    });
    let mut table = MapTable::new(1, 1);
    table.advance(1, 1, maps.collect());
    table
}

fn standing(tiles: u32) -> MapTable {
    let mut table = MapTable::standing(1, 1, tiles.div_ceil(256)).unwrap();
    table.extend_to(1, 1, tiles * 256).unwrap();
    table
}

fn median(runs: usize, mut f: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_nanos() as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[runs / 2]
}

fn main() {
    println!("ids_from\ttiles\tids\ttuples\tbuild_ms\tstage_one_edge_us");
    for tiles in [16u32, 64, 256, 512] {
        let n = tiles * 256;
        let list: Vec<TileId> = (0..tiles).collect();
        // Every id once as a source, targets scattered over all tiles.
        let tuples: Vec<(u32, u32)> = (0..4 * n)
            .map(|i| (i % n, i.wrapping_mul(7_919).wrapping_add(i / n) % n))
            .collect();
        let mut sizes = Vec::new();
        for (kind, table) in [("stored", stored(tiles)), ("law", standing(tiles))] {
            let frame = table.seal();
            let build = || Cube::new_tiled(&table, &frame, &list, &[&tuples]).unwrap();
            let runs = if tiles > 64 { 3 } else { 9 };
            let ns = median(runs, || {
                black_box(build());
            });
            let mut cube = build();
            let op = [(0, EdgeOp::Add, 5, n - 1)];
            let one = median(101, || {
                black_box(cube.stage(&table, None, &op).unwrap());
            });
            let s = cube.scan(0).unwrap();
            let j = cube.join(s, 1, s, 0).unwrap();
            sizes.push(cube.join_size(&table, j).unwrap());
            println!(
                "{kind}\t{tiles}\t{n}\t{}\t{:.2}\t{:.2}",
                tuples.len(),
                ns / 1e6,
                one / 1e3
            );
        }
        assert_eq!(sizes[0], sizes[1], "{tiles} tiles");
    }
}
