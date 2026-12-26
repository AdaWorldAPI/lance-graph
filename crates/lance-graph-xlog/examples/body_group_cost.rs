//! Cost of a body's count grouped by one variable
//! (`Cube::body_group_counts_into`) and by two
//! (`Cube::body_group_pair_counts`) on one tile of 256 positions.
//! `cargo run --release -p lance-graph-xlog --example body_group_cost`.
//! Every answer's sum is checked against the ungrouped count.

use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, Cube};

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
    let shapes: [(&str, usize, &[[u8; 2]]); 5] = [
        ("one atom", 2, &[[0, 1]]),
        ("star of 3 leaves", 4, &[[0, 1], [0, 2], [0, 3]]),
        ("chain of 4", 4, &[[0, 1], [1, 2], [2, 3]]),
        ("triangle", 3, &[[0, 1], [1, 2], [0, 2]]),
        ("triangle apart", 5, &[[0, 1], [2, 3], [3, 4], [2, 4]]),
    ];
    println!("pairs  body              us (median of 101)  by two, summed  bindings");
    for pairs in [500, 2000, 8000] {
        let rows: Vec<(u32, u32)> = (0..pairs).map(|_| (id(), id())).collect();
        let c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        for (name, k, vars) in shapes {
            let atoms: Vec<Atom> = vars.iter().map(|&vars| Atom { rel: 0, vars }).collect();
            let mut scratch = c.body_scratch(k, atoms.len(), 0, &[]);
            let mut out = [0u64; 256];
            let mut ns: Vec<u128> = (0..101)
                .map(|_| {
                    let at = Instant::now();
                    c.body_group_counts_into(
                        &t,
                        &atoms,
                        &[],
                        k,
                        &[],
                        &[],
                        0,
                        &mut scratch,
                        &mut out,
                    )
                    .unwrap();
                    at.elapsed().as_nanos()
                })
                .collect();
            ns.sort_unstable();
            let sum: u64 = out.iter().sum();
            assert_eq!(sum, c.body_answer(&t, &atoms, k).unwrap().count);
            // The second one's value is its position.
            let last = k as u8 - 1;
            let mut folded = [0u64; 256];
            let mut two: Vec<u128> = (0..101)
                .map(|_| {
                    folded.fill(0);
                    let at = Instant::now();
                    c.body_group_pair_counts(
                        &t,
                        &atoms,
                        &[],
                        k,
                        &[],
                        &[],
                        [0, last],
                        &mut scratch,
                        |g, v, count| folded[g] += v as u64 * count,
                    )
                    .unwrap();
                    at.elapsed().as_nanos()
                })
                .collect();
            two.sort_unstable();
            // A position is at most 255; read so the fold cannot be dropped.
            assert!(folded.iter().zip(&out).all(|(&s, &c)| s <= 255 * c));
            // The pairs' counts add up to each group's count.
            let mut left = out;
            c.body_group_pair_counts(
                &t,
                &atoms,
                &[],
                k,
                &[],
                &[],
                [0, last],
                &mut scratch,
                |g, _, count| left[g] -= count,
            )
            .unwrap();
            assert!(left.iter().all(|&x| x == 0));
            let two = two[two.len() / 2] as f64 / 1e3;
            let us = ns[ns.len() / 2] as f64 / 1e3;
            println!("{pairs:<6} {name:<17} {us:<19.1} {two:<15.1} {sum}");
        }
    }
}
