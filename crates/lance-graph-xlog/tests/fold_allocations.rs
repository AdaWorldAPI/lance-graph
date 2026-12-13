//! A fold allocates per call, never per bound position.
//!
//! Own test binary: it installs a counting global allocator, which would
//! count every other test in a shared binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, Cube};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract is passed through to `System`.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Allocations of one triangle-body fold over `n` positions, the pair planes
/// already built.
fn fold_allocations(n: u32) -> u64 {
    let edges = |k: u32| -> Vec<(u32, u32)> { (0..n).map(|x| (x, (x + k) % n)).collect() };
    let (e1, e2, e3) = (edges(1), edges(2), edges(3));
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let cube = Cube::new(&t, &t.seal(), 0, &[&e1, &e2, &e3]).unwrap();
    let body = [
        Atom {
            rel: 0,
            vars: [0, 1],
        },
        Atom {
            rel: 1,
            vars: [1, 2],
        },
        Atom {
            rel: 2,
            vars: [0, 2],
        },
    ];
    // Builds the lazily cached pair planes, so they are not counted below.
    let warm = cube.body_pair(&t, &body, 3, &[], [0, 2]).unwrap();
    assert!(!warm.is_empty(), "every x has a triangle (x, x+1, x+3)");
    let before = ALLOCS.load(Relaxed);
    let ans = cube.body_pair(&t, &body, 3, &[], [0, 2]).unwrap();
    let after = ALLOCS.load(Relaxed);
    assert_eq!(ans.pairs(), u64::from(n), "one (x, x+3) per x");
    after - before
}

/// FAILS IF: the walk allocates per bound position: the allocations of one
/// fold grow with the number of positions it binds.
#[test]
fn a_fold_allocates_the_same_at_64_and_256_positions() {
    let small = fold_allocations(64);
    let large = fold_allocations(256);
    assert_eq!(
        small, large,
        "64 positions: {small}, 256 positions: {large}"
    );
}
