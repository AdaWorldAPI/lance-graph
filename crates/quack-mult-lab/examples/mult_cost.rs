//! QUACK-01 §12 / QUACK-02 §9: measured costs, strengthened after Ada's
//! review (PR #2447 at 50f6141 produced zero joined occurrences — the
//! random fixture rarely collided at the demanded pair). Every scenario
//! below PLANTS a controlled non-empty intersection, so the measured work
//! is the join, not the empty case.
//!
//! Phases are separated and allocations counted per phase:
//!   correspondence (MapTable build) → intake (Cube::new) → view
//!   composition (scan/bind/join; runs nothing) → preparation (first
//!   terminal per arm: guarded programs / dense n² build) → warm execution.
//!
//! Reported, not gated. Run:
//! `cargo run -p quack-mult-lab --release --example mult_cost`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, Scope, Width};
use lance_graph_xlog::cube::CubeLanes;
use quack_mult_lab::{
    bytes, guarded_degrees, scalar_three, FreeRestriction, Gen, Resident, Socket,
};

const TILE: u32 = 7;
const ROUNDS: usize = 201;

// ── Allocation accounting (per phase, single-threaded run) ─────────────────
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

struct Counting;

// SAFETY: forwards to `System` unchanged; it only adds atomic counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: the caller's `alloc` contract is passed to `System` unchanged.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` was allocated by `System` through this wrapper with `l`.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn counters() -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}
fn since(before: (u64, u64)) -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed) - before.0,
        BYTES.load(Ordering::Relaxed) - before.1,
    )
}

fn median(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

type Pair = Vec<(u32, u32)>;

/// A scenario with a PLANTED join at (a=1, y=2): `w` witness coordinates,
/// each planted `ml` times in R and `mr` times in S, plus random filler.
/// Relation cardinality is independent of the coordinate count.
fn scenario(
    n: u32,
    rows_r: usize,
    rows_s: usize,
    w: u32,
    ml: u32,
    mr: u32,
    seed: u64,
) -> (Pair, Pair) {
    let mut g = Gen::new(seed);
    let mut r: Vec<(u32, u32)> = Vec::new();
    let mut s: Vec<(u32, u32)> = Vec::new();
    for b in 0..w {
        for _ in 0..ml {
            r.push((1, b));
        }
        for _ in 0..mr {
            s.push((b, 2));
        }
    }
    while r.len() < rows_r {
        r.push((g.below(n), g.below(n)));
    }
    while s.len() < rows_s {
        s.push((g.below(n), g.below(n)));
    }
    (r, s)
}

fn table_over_ids(rels: &[&[(u32, u32)]]) -> MapTable {
    let mut all: Vec<u64> = rels
        .iter()
        .flat_map(|r| r.iter().flat_map(|&(a, b)| [u64::from(a), u64::from(b)]))
        .collect();
    all.sort_unstable();
    all.dedup();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    t
}

fn main() {
    println!("quack-mult-lab mult_cost (QUACK-02 strengthened), release;");
    println!("warm columns are medians of {ROUNDS}; cold/prep columns are SINGLE SAMPLES (one timed call)");
    println!("planted join at (a=1, y=2) in every scenario; allocations counted per phase");

    // (label, n_coords, rows_r, rows_s, witnesses, mult_l, mult_r)
    let scenarios = [
        ("sparse-uniform", 64, 192, 192, 2, 1, 1),
        ("sparse-high-mult", 64, 192, 192, 2, 8, 8),
        ("dense-skew", 256, 1024, 1024, 16, 4, 12),
        ("dense-high-mult", 256, 4096, 4096, 8, 32, 32),
    ];

    println!(
        "\n{:>16} {:>6} {:>7} {:>7} {:>12} {:>10} {:>10} {:>12} {:>12}",
        "scenario",
        "coords",
        "rows R",
        "rows S",
        "corresp. µs",
        "intake µs",
        "compose ns",
        "guard warm ns",
        "dense warm ns"
    );
    for (label, n, rr, rs, w, ml, mr) in scenarios {
        let (r, s) = scenario(n, rr, rs, w, ml, mr, 0xC057 + u64::from(n));
        let want = scalar_three(&r, &s, 1, 2);
        assert!(
            want.multiplicity > 0,
            "{label}: the planted join is non-empty"
        );

        let c0 = counters();
        let t0 = Instant::now();
        let table = table_over_ids(&[&r, &s]);
        let t_correspondence = t0.elapsed();
        let alloc_correspondence = since(c0);

        let c1 = counters();
        let t1 = Instant::now();
        let mut res = Resident::new(&table, TILE, &r, &s);
        let t_intake = t1.elapsed();
        let alloc_intake = since(c1);

        // View composition runs nothing; measure it once per round.
        let c_compose = counters();
        let compose = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                let l = res.cube.scan(0).unwrap();
                let l = res.cube.bind(&table, l, 0, 1).unwrap();
                let rr2 = res.cube.scan(1).unwrap();
                let rr2 = res.cube.bind(&table, rr2, 1, 2).unwrap();
                std::hint::black_box(res.cube.join(l, 1, rr2, 0).unwrap());
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();

        // Preparation: first terminal call of each arm. COLD = ONE timed
        // call (single sample, not a median), and both arms time the SAME
        // operation (multiplicity_guarded vs multiplicity_via_dense);
        // validation happens after the timer stops.
        let alloc_compose = since(c_compose);
        let c_guard_prep = counters();
        let t = Instant::now();
        let cold_got = res.multiplicity_guarded(1, 2);
        let guard_cold = t.elapsed().as_nanos();
        let alloc_guard_prep = since(c_guard_prep);
        assert_eq!(cold_got, want.multiplicity, "guarded cold == oracle");
        let c_dense_prep = counters();
        let t = Instant::now();
        let dense_got = res.multiplicity_via_dense(1, 2).unwrap();
        let dense_cold = t.elapsed().as_nanos();
        let alloc_dense_prep = since(c_dense_prep);
        assert_eq!(dense_got, want.multiplicity, "dense cold == oracle");

        let c2 = counters();
        let warm_g = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(res.multiplicity_guarded(1, 2));
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        let warm_d = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(res.multiplicity_via_dense(1, 2).unwrap());
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        let alloc_warm = since(c2);

        println!(
            "{:>16} {:>6} {:>7} {:>7} {:>12} {:>10} {:>10} {:>12} {:>12}",
            label,
            n,
            r.len(),
            s.len(),
            t_correspondence.as_micros(),
            t_intake.as_micros(),
            median(compose),
            median(warm_g),
            median(warm_d),
        );
        println!(
            "{:>16} prep (cold = single sample, same op both arms): guard {} ns, dense {} ns (n² build = {} B); allocs: corresp {} / {} B, intake {} / {} B, compose {} / {} B, guard prep {} / {} B, dense prep {} / {} B, warm {} / {} B",
            "",
            guard_cold,
            dense_cold,
            bytes::dense_mults(res_coords(&table)),
            alloc_correspondence.0, alloc_correspondence.1,
            alloc_intake.0, alloc_intake.1,
            alloc_compose.0, alloc_compose.1,
            alloc_guard_prep.0, alloc_guard_prep.1,
            alloc_dense_prep.0, alloc_dense_prep.1,
            alloc_warm.0, alloc_warm.1,
        );
    }

    // Set×set restriction: dense vs guarded, |A| = |Y| swept at n = 256.
    println!("\nset-restricted crossover, n = 256 coordinates, 1024+1024 rows:");
    println!(
        "{:>8} {:>14} {:>14} {:>14}",
        "|A|=|Y|", "dense warm ns", "guarded warm ns", "guarded prep ns"
    );
    let (r, s) = scenario(256, 1024, 1024, 8, 2, 2, 0x5E7);
    let table = table_over_ids(&[&r, &s]);
    let mut res = Resident::new(&table, TILE, &r, &s);
    let socket = Socket::new(0x7F0E_0202, 2, Scope { id: 9 });
    let n = table.map(&table.seal(), TILE).unwrap().len();
    let frame = table.seal();
    for k in [1usize, 4, 16, 64, 192] {
        let set_vals: Vec<u32> = (0..k as u32).collect();
        let map = table.map(&frame, TILE).unwrap();
        let members: Vec<u32> = set_vals
            .iter()
            .filter_map(|&v| map.local(u64::from(v)).ok().map(u32::from))
            .collect();
        let set_id = res.cube.add_set(&table, &set_vals).unwrap();

        // Dense arm (build once, then warm).
        let dense_once = {
            let l = res.cube.scan(0).unwrap();
            let l = res.cube.restrict(l, 0, set_id).unwrap();
            let t = Instant::now();
            std::hint::black_box(res.cube.column_counts(&table, l, 1).unwrap());
            t.elapsed().as_nanos()
        };
        let warm_d = (0..ROUNDS)
            .map(|_| {
                let l = res.cube.scan(0).unwrap();
                let l = res.cube.restrict(l, 0, set_id).unwrap();
                let t = Instant::now();
                std::hint::black_box(res.cube.column_counts(&table, l, 1).unwrap());
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        // Guarded arm over the lane socket.
        let src = CubeLanes::new(
            &res.cube,
            &table,
            0,
            socket.class,
            socket.rev,
            socket.basis(),
            socket.fields,
            socket.scope,
        );
        let (x, y, live) = socket.lent(&src, &table, &frame).unwrap();
        let guarded_once = {
            let t = Instant::now();
            std::hint::black_box(guarded_degrees(
                x,
                y,
                live,
                1,
                FreeRestriction::Set(&members),
                n,
            ));
            t.elapsed().as_nanos()
        };
        let warm_g = (0..ROUNDS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(guarded_degrees(
                    x,
                    y,
                    live,
                    1,
                    FreeRestriction::Set(&members),
                    n,
                ));
                t.elapsed().as_nanos()
            })
            .collect::<Vec<_>>();
        let _ = dense_once;
        println!(
            "{:>8} {:>14} {:>14} {:>14}",
            k,
            median(warm_d),
            median(warm_g),
            guarded_once,
        );
    }
    println!("\nno arm materializes rows; outputs are O(n) sinks or 16 B scalars.");
}

fn res_coords(table: &MapTable) -> usize {
    table.map(&table.seal(), TILE).unwrap().len()
}
