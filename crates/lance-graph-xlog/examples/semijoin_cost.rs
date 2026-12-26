//! Cost of a counted semijoin on one tile: the rows per join value whose free
//! column is in a set (`Cube::column_counts_into` over a restricted side).
//! `cargo run --release -p lance-graph-xlog --example semijoin_cost`.
//! Every answer is checked against a loop over the rows.

use std::hint::black_box;
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

fn main() {
    let ids: Vec<u64> = (0..256).collect();
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    t.advance(1, 1, vec![(0, Some(map))]);
    let mut s = 0x5E41_u64;
    let mut id = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 256) as u32
    };
    // Distinct pairs, each held `copies` times.
    println!("pairs  copies  col  first read us  next read ns (median of 201)");
    for (pairs, copies) in [
        (2000usize, 1usize),
        (2000, 3),
        (2000, 40),
        (20_000, 1),
        (20_000, 5),
    ] {
        let mut rows: Vec<(u32, u32)> = (0..pairs).map(|_| (id(), id())).collect();
        rows.sort_unstable();
        rows.dedup();
        let rows: Vec<_> = rows
            .iter()
            .flat_map(|&r| std::iter::repeat_n(r, copies))
            .collect();
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        let set = c
            .add_set(&t, &(0..256).step_by(2).collect::<Vec<_>>())
            .unwrap();
        for col in 0..2u8 {
            let scan = c.scan(0).unwrap();
            let side = c.restrict(scan, 1 - col, set).unwrap();
            let mut out = [0i64; 256];
            let t0 = Instant::now();
            c.column_counts_into(&t, side, col, &mut out).unwrap();
            let first = t0.elapsed().as_nanos() as f64 / 1e3;
            let mut want = [0i64; 256];
            for &(x, y) in &rows {
                let row = [x, y];
                if row[usize::from(1 - col)] % 2 == 0 {
                    want[row[usize::from(col)] as usize] += 1;
                }
            }
            let mut ns: Vec<u128> = (0..201)
                .map(|_| {
                    let t0 = Instant::now();
                    c.column_counts_into(&t, side, col, black_box(&mut out))
                        .unwrap();
                    t0.elapsed().as_nanos()
                })
                .collect();
            assert_eq!(out, want);
            ns.sort_unstable();
            println!("{pairs:<6} {copies:<7} {col:<4} {first:<14.1} {}", ns[100]);
        }
    }

    // A pair added and retired in turn, each change followed by one counted
    // semijoin.
    println!("rows    change and next read ns (median of 200)");
    for len in [2000usize, 20_000] {
        let rows: Vec<(u32, u32)> = (0..len).map(|_| (id(), id())).collect();
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        let all = c.add_set(&t, &(0..256).collect::<Vec<_>>()).unwrap();
        let scan = c.scan(0).unwrap();
        let side = c.restrict(scan, 1, all).unwrap();
        let mut out = [0i64; 256];
        c.column_counts_into(&t, side, 0, &mut out).unwrap();
        let mut ns: Vec<u128> = (0..200)
            .map(|i| {
                let t0 = Instant::now();
                if i % 2 == 0 {
                    c.add_edge(&t, 0, 9, 200).unwrap();
                } else {
                    c.retire_edge(&t, 0, 9, 200).unwrap();
                }
                c.column_counts_into(&t, side, 0, black_box(&mut out))
                    .unwrap();
                t0.elapsed().as_nanos()
            })
            .collect();
        assert_eq!(out.iter().sum::<i64>(), len as i64);
        ns.sort_unstable();
        println!("{len:<7} {}", ns[100]);
    }
}
