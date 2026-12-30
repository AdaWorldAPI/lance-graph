//! Cost of building a tiled cube from one relation, per id placed. The
//! coordinates are checked by the unit test `a_large_batch_is_placed_as_one_id_at_a_time`.
//!
//! `cargo run --release -p lance-graph-xlog --example place_cost`

use std::hint::black_box;
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::Cube;

fn main() {
    println!("order\ttiles\tids\ttuples\tns_per_id\tms_total");
    for (order, turn, tiles) in [("rising", 1u32), ("dealt", 40_503)]
        .into_iter()
        .flat_map(|(o, m)| [2u32, 16, 64, 256].map(|t| (o, m, t)))
    {
        let n = tiles * 256;
        let list: Vec<TileId> = (0..tiles).collect();
        // Rising: each tile holds the next 256 ids. Dealt: every tile holds ids
        // from the whole range, so every tile has to be asked.
        let id = |at: u32| 1_000 + at.wrapping_mul(turn) % n;
        let maps = list
            .iter()
            .map(|&t| {
                let ids: Vec<u64> = (0..256).map(|l| u64::from(id(t * 256 + l))).collect();
                (t, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
            })
            .collect();
        let mut table = MapTable::new(1, 1);
        table.advance(1, 1, maps);
        let frame = table.seal();
        let tuples: Vec<(u32, u32)> = (0..4 * n)
            .map(|i| (id(i % n), id(i.wrapping_mul(7_919) % n)))
            .collect();
        let build = || Cube::new_tiled(&table, &frame, &list, &[&tuples]).unwrap();
        let runs = if tiles > 64 { 3 } else { 9 };
        let mut times: Vec<f64> = (0..runs)
            .map(|_| {
                let t = Instant::now();
                black_box(build());
                t.elapsed().as_nanos() as f64
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let ns = times[runs / 2];
        println!(
            "{order}\t{tiles}\t{n}\t{}\t{:.1}\t{:.2}",
            tuples.len(),
            ns / (2 * tuples.len()) as f64,
            ns / 1e6
        );
    }
}
