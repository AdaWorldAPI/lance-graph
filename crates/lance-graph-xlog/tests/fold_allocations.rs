//! A fold allocates per call, never per bound position; over buffers the
//! caller owns it allocates nothing.
//!
//! Own test binary: it installs a counting global allocator, which would
//! count every other test in a shared binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, Cube, PresenceAtom, Restrict, SetExpr};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
/// The counter is global, so only one test may measure at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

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
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let small = fold_allocations(64);
    let large = fold_allocations(256);
    assert_eq!(
        small, large,
        "64 positions: {small}, 256 positions: {large}"
    );
}

fn atom(rel: u32, a: u8, b: u8) -> Atom {
    Atom { rel, vars: [a, b] }
}

/// FAILS IF: a body terminal over lent buffers allocates on a second call:
/// a triangle with a semijoin whose set runs a relation column, a boolean
/// node and a reach; a chain of eight variables, which splits; and a
/// projection with a presence operand.
#[test]
fn a_body_over_lent_buffers_allocates_nothing() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let n = 256u32;
    let edges = |k: u32| -> Vec<(u32, u32)> { (0..n).map(|x| (x, (x + k) % n)).collect() };
    let (e1, e2, e3) = (edges(1), edges(2), edges(3));
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&e1, &e2, &e3]).unwrap();
    let low = cube.add_set(&t, &(0..100).collect::<Vec<_>>()).unwrap();
    let one = cube.add_set(&t, &[0]).unwrap();

    let triangle = [atom(0, 0, 1), atom(1, 1, 2), atom(2, 0, 2)];
    let chain: Vec<Atom> = (0..7).map(|i| atom(u32::from(i) % 3, i, i + 1)).collect();
    // Reached from 0 along +1 inside 0..100: all of 0..100.
    let reach = SetExpr::reach(0, SetExpr::Set(one), SetExpr::Set(low));
    let restrict = [Restrict {
        var: 0,
        set: SetExpr::and(SetExpr::column(1, 0), reach),
    }];
    // One scratch for all three bodies.
    let mut scratch = cube.body_scratch(8, 7, 1, &restrict);
    let mut operand = cube.pair_buffer().unwrap();
    let mut out = cube.pair_buffer().unwrap();
    cube.body_pair_into(
        &t,
        &triangle,
        &[],
        3,
        &[],
        &[],
        [0, 2],
        &mut scratch,
        &mut operand,
    )
    .unwrap();
    let (mut sup3, mut sup8) = ([0u64; 3 * 4], [0u64; 8 * 4]);
    for call in 0..2 {
        let before = ALLOCS.load(Relaxed);
        let tri = cube
            .body_answer_into(&t, &triangle, 3, &restrict, &mut scratch, &mut sup3)
            .unwrap();
        let after_tri = ALLOCS.load(Relaxed);
        let long = cube
            .body_answer_into(&t, &chain, 8, &[], &mut scratch, &mut sup8)
            .unwrap();
        let after_long = ALLOCS.load(Relaxed);
        let over = [PresenceAtom {
            plane: &operand,
            vars: [0, 1],
        }];
        cube.body_pair_into(
            &t,
            &[atom(0, 1, 2)],
            &over,
            3,
            &[[0, 2]],
            &[],
            [0, 2],
            &mut scratch,
            &mut out,
        )
        .unwrap();
        let after_pair = ALLOCS.load(Relaxed);
        assert_eq!((tri, long, out.pairs()), (100, 256, 256));
        assert!(out.contains(0, 4), "3 by the triangle, then 1");
        if call == 1 {
            assert_eq!(
                [
                    after_tri - before,
                    after_long - after_tri,
                    after_pair - after_long
                ],
                [0, 0, 0],
                "triangle, chain of 8, projection over a presence operand"
            );
        }
    }
}
