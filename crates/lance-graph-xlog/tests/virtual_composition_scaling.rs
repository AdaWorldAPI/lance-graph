//! D-VCOMP-0, scaling: the witnesses of a composition grow by powers while
//! the stored rows and the fold's memory do not. Existing public API only.
//!
//! Own test binary: it installs a byte-counting global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, Cube, Restrict, SetExpr};

struct Bytes;
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Bytes {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        BYTES.fetch_add(l.size() as u64, Relaxed);
        // SAFETY: the caller's contract is passed through to `System`.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Bytes = Bytes;

/// Eight layers of 32 ids fill one tile of 256 positions.
const LAYERS: u32 = 8;
const WIDTH: u32 = 32;

fn table() -> MapTable {
    let ids: Vec<u64> = (0..u64::from(LAYERS * WIDTH)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    t
}

fn id(layer: u32, i: u32) -> u32 {
    layer * WIDTH + i
}

/// The walk through the first `k` layers.
fn chain(k: u8) -> Vec<Atom> {
    (1..k)
        .map(|v| Atom {
            rel: 0,
            vars: [v - 1, v],
        })
        .collect()
}

/// The fold must start in layer 0: one relation holds every layer pair.
fn from_first(set: u32) -> [Restrict; 1] {
    [Restrict {
        var: 0,
        set: SetExpr::Set(set),
    }]
}

struct Ask {
    count: u64,
    support: u64,
    bytes: u64,
}

fn ask(t: &MapTable, edges: &[(u32, u32)], k: u8) -> Ask {
    let mut cube = Cube::new(t, &t.seal(), 0, &[edges]).unwrap();
    let first: Vec<u32> = (0..WIDTH).map(|i| id(0, i)).collect();
    let first = from_first(cube.add_set(t, &first).unwrap());
    let body = chain(k);
    let go = || {
        cube.body_answer_restricted(t, &body, usize::from(k), &first)
            .unwrap()
    };
    // Builds the lazily cached pair plane, so it is not counted below.
    go();
    let before = BYTES.load(Relaxed);
    let a = go();
    let bytes = BYTES.load(Relaxed) - before;
    assert_eq!(cube.stats().rows_materialized, 0);
    let ones = |m: &Vec<u64>| m.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
    Ask {
        count: a.count,
        support: a.support.iter().map(ones).product(),
        bytes,
    }
}

/// Every id of a layer to every id of the next, `width` ids per layer.
fn dense(width: u32) -> Vec<(u32, u32)> {
    (1..LAYERS)
        .flat_map(|l| {
            (0..width).flat_map(move |i| (0..width).map(move |j| (id(l - 1, i), id(l, j))))
        })
        .collect()
}

/// One test, because the counter is global and tests run on threads: a second
/// one would add its bytes to this one's readings.
///
/// FAILS IF: the fold's memory follows the witnesses or the `n^k` addresses,
/// the count is not exact, or a correlated relation is answered as the
/// product of its supports.
#[test]
fn witnesses_grow_by_powers_and_the_fold_does_not() {
    let t = table();

    // Density at k = 8: 1 to 32^8 witnesses over the same 256 positions.
    let base = ask(&t, &dense(1), 8);
    assert_eq!(base.count, 1);
    for width in [2u32, 4, 8, 16, 32] {
        let edges = dense(width);
        let a = ask(&t, &edges, 8);
        assert_eq!(a.count, u64::from(width).pow(8), "width {width}");
        assert_eq!(a.bytes, base.bytes, "width {width}");
        println!(
            "width {width:2}: {:4} rows, {:13} witnesses, {} bytes",
            edges.len(),
            a.count,
            a.bytes
        );
    }
    // Materialized, 32^8 witnesses of eight u32 are 32 TiB.
    assert!(u64::from(WIDTH).pow(8) * 32 > base.bytes * 1_000_000);

    // Dimensions at full density: 256^k addresses, 32^k witnesses.
    let edges = dense(WIDTH);
    for k in 2..=8u8 {
        let a = ask(&t, &edges, k);
        assert_eq!(a.count, u64::from(WIDTH).pow(u32::from(k)));
        // The memory is the planner's 4^k states, not the tile's 256^k.
        assert!(a.bytes < 64 * 4u64.pow(u32::from(k)) + (1 << 18), "k {k}");
        println!("k {k}: {} witnesses, {} bytes", a.count, a.bytes);
    }

    // Correlation at scale: 32 parallel tracks share every support with the
    // dense case and are 32 walks, not 32^8.
    let tracks: Vec<(u32, u32)> = (1..LAYERS)
        .flat_map(|l| (0..WIDTH).map(move |i| (id(l - 1, i), id(l, i))))
        .collect();
    let a = ask(&t, &tracks, 8);
    assert_eq!(a.count, u64::from(WIDTH));
    assert_eq!(
        a.support,
        u64::from(WIDTH).pow(8),
        "what the supports claim"
    );

    a_sum_over_all_walks_costs_one_count_per_weight_bit(&t);
}

/// `SUM` of a weight on the last station over all 32^8 walks, from five
/// counts (EXO-507).
///
/// FAILS IF: the sum needs the walks.
fn a_sum_over_all_walks_costs_one_count_per_weight_bit(t: &MapTable) {
    let mut cube = Cube::new(t, &t.seal(), 0, &[&dense(WIDTH)]).unwrap();
    let first: Vec<u32> = (0..WIDTH).map(|i| id(0, i)).collect();
    let first = cube.add_set(t, &first).unwrap();
    // Station `i` of the last layer weighs `i`.
    let mut sum = 0u64;
    for b in 0..5 {
        let ids: Vec<u32> = (0..WIDTH)
            .filter(|i| i >> b & 1 == 1)
            .map(|i| id(LAYERS - 1, i))
            .collect();
        let bit = cube.add_set(t, &ids).unwrap();
        let r = [first, bit]
            .into_iter()
            .zip([0, 7])
            .map(|(s, var)| Restrict {
                var,
                set: SetExpr::Set(s),
            })
            .collect::<Vec<_>>();
        sum += cube
            .body_answer_restricted(t, &chain(8), 8, &r)
            .unwrap()
            .count
            << b;
    }
    // 32^7 walks end at each station; the weights 0..32 add to 496.
    assert_eq!(sum, 32u64.pow(7) * 496);
    assert_eq!(cube.stats().rows_materialized, 0);
}
