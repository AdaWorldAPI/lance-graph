//! QUACK-01 §12: measured costs of the multiplicity arms. Reported, not
//! gated (cold terms in µs, folds in ns). WARM columns are medians of
//! ROUNDS; COLD columns are SINGLE SAMPLES (one timed call), and both
//! guarded columns time the SAME operation (`multiplicity_guarded`).
//!
//! Run: `cargo run -p quack-mult-lab --release --example mult_cost`

use std::time::Instant;

use lance_graph_dt64::dr::Width;
use quack_mult_lab::{bytes, scalar_three, table_over, Gen, Resident};

const TILE: u32 = 7;
const ROUNDS: usize = 201;

fn median(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

fn main() {
    println!("host: quack-mult-lab mult_cost; warm = medians of {ROUNDS}, cold = single samples, release");
    println!(
        "{:>6} {:>12} {:>12} {:>12} {:>14} {:>14} {:>14}",
        "n", "mask B", "sinks B", "dense B", "guard cold ns", "guard warm ns", "dense warm ns"
    );
    for n in [64u32, 128, 256] {
        let mut g = Gen::new(0xC057 + u64::from(n));
        let r = g.relation(n, n as usize * 3, 300);
        let s = g.relation(n, n as usize * 3, 300);
        let rels: [&[(u32, u32)]; 2] = [&r, &s];
        let table = table_over(Width::W256, TILE, &rels);
        let mut res = Resident::new(&table, TILE, &r, &s);
        let (a, y) = (n / 3, n / 5);
        let want = scalar_three(&r, &s, a, y);

        // Guarded: first call (view composition + two programs) vs warm.
        // The SAME operation as the warm arm; validation after the timer.
        let cold = {
            let t = Instant::now();
            let got = res.multiplicity_guarded(a, y);
            let dt = t.elapsed().as_nanos();
            assert_eq!(got, want.multiplicity, "guarded cold == oracle");
            dt
        };
        let warm_guarded = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(res.multiplicity_guarded(a, y));
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        // Dense: first call builds the n^2 table (OnceCell), then warm.
        let dense_cold = {
            let t = Instant::now();
            std::hint::black_box(res.multiplicity_via_dense(a, y).unwrap());
            t.elapsed().as_nanos()
        };
        let warm_dense = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(res.multiplicity_via_dense(a, y).unwrap());
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        println!(
            "{:>6} {:>12} {:>12} {:>12} {:>14} {:>14} {:>14}",
            n,
            bytes::mask(n as usize),
            bytes::degree_sinks(n as usize),
            bytes::dense_mults(n as usize),
            cold,
            median(warm_guarded),
            median(warm_dense),
        );
        println!("       (dense cold, single sample incl. the one n^2 build: {dense_cold} ns)");
    }
    println!("note: warm dense excludes the n^2 build; that is the cache's point.");
    println!("note: no row is materialized by any arm; outputs are 16 B scalars.");
}
