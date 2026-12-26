//! Cost of asking one prefix of a ternary relation: a row mask per bound
//! column against sorting the rows into groups first, and the fold after a
//! selection over the mask against the same fold over a list of row ordinals.
//! `cargo run --release -p lance-graph-xlog --example row_probe_cost`.
//! Every answer is checked against the other form.

use std::hint::black_box;
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

/// Median nanoseconds of 301 calls.
fn ns(mut f: impl FnMut()) -> u128 {
    let mut t: Vec<u128> = (0..301)
        .map(|_| {
            let at = Instant::now();
            f();
            at.elapsed().as_nanos()
        })
        .collect();
    t.sort_unstable();
    t[t.len() / 2]
}

fn main() {
    let ids: Vec<u64> = (0..256).collect();
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    t.advance(1, 1, vec![(0, Some(map))]);
    let mut s = 0x5E41_u64;
    let mut below = move |n: u32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % u64::from(n)) as u32
    };
    println!("prefix of two columns, then the third column's counts (ns, median of 301)");
    println!("rows    by masks  grouping all rows first");
    for n in [1000usize, 4000, 16_000, 64_000] {
        let rows: Vec<[u32; 3]> = (0..n).map(|_| [below(16), below(16), below(256)]).collect();
        let refs: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
        let mut c = Cube::new(&t, &t.seal(), 0, &[&[]]).unwrap();
        let rel = c.add_nary_relation(&t, 3, &refs).unwrap();
        let words = c.nary_row_words(rel).unwrap();
        let (mut a, mut b) = (vec![0u64; words], vec![0u64; words]);
        let (mut out, mut want) = ([0i64; 256], [0i64; 256]);
        let masks = ns(|| {
            c.nary_rows_at_into(&t, rel, 0, 3, None, &mut a).unwrap();
            c.nary_rows_at_into(&t, rel, 1, 5, Some(&a), &mut b)
                .unwrap();
            c.nary_counts_into(&t, rel, 2, &b, black_box(&mut out))
                .unwrap();
        });
        let groups = ns(|| {
            let g = c.nary_groups(&t, rel, &[0, 1, 2], 2).unwrap();
            want.fill(0);
            for &i in g.rows_at(3 * 256 + 5) {
                want[rows[i as usize][2] as usize] += 1;
            }
            black_box(&want);
        });
        assert_eq!(out, want);
        println!("{n:<7} {masks:<9} {groups}");
    }

    println!();
    println!("counts of a column over a selection of 16,000 rows (ns, median of 301)");
    println!("selected  by the mask  by a list written from the mask");
    let n = 16_000usize;
    let lane: Vec<u32> = (0..n).map(|_| below(256)).collect();
    let refs: Vec<[u32; 1]> = lane.iter().map(|&x| [x]).collect();
    let refs: Vec<&[u32]> = refs.iter().map(|r| &r[..]).collect();
    let mut c = Cube::new(&t, &t.seal(), 0, &[&[]]).unwrap();
    let rel = c.add_nary_relation(&t, 1, &refs).unwrap();
    let mut list = vec![0u32; n];
    for one_in in [2u32, 8, 64] {
        let mut rows = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            rows[i / 64] |= u64::from(below(one_in) == 0) << (i % 64);
        }
        let (mut out, mut want) = ([0i64; 256], [0i64; 256]);
        let mask = ns(|| {
            c.nary_counts_into(&t, rel, 0, &rows, black_box(&mut out))
                .unwrap()
        });
        let by_list = ns(|| {
            let mut len = 0;
            for (w, &word) in rows.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    list[len] = (w * 64) as u32 + bits.trailing_zeros();
                    len += 1;
                    bits &= bits - 1;
                }
            }
            want.fill(0);
            for &i in black_box(&list[..len]) {
                want[lane[i as usize] as usize] += 1;
            }
            black_box(&want);
        });
        assert_eq!(out, want);
        println!("1/{one_in:<7} {mask:<12} {by_list}");
    }
}
