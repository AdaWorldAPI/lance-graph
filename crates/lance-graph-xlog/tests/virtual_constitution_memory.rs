//! D-VCOMP-1, memory: what each representation holds, builds and touches,
//! measured from before the relation exists.
//!
//! `virtual_composition_scaling.rs` ran its fold once before counting, so the
//! stored pairs and the pair plane were outside its figure. Nothing is warmed
//! outside a reading here.
//!
//! Own test binary with ONE test: the counters are global.

mod constitution;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

use constitution::*;
use lance_graph_contract::lane_law::{LawOp, LawProgram};
use lance_graph_xlog::cube::{Cube, Restrict, SetExpr};

struct Meter;
static CALLS: AtomicU64 = AtomicU64::new(0);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        TOTAL.fetch_add(l.size() as u64, Relaxed);
        let now = LIVE.fetch_add(l.size() as i64, Relaxed) + l.size() as i64;
        PEAK.fetch_max(now, Relaxed);
        // SAFETY: the caller's contract is passed through to `System`.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as i64, Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Meter = Meter;

/// One phase: allocator calls, bytes requested, bytes still held afterwards,
/// and the highest level above the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reading {
    calls: u64,
    total: u64,
    kept: i64,
    peak: i64,
}

fn meter<T>(f: impl FnOnce() -> T) -> (T, Reading) {
    let (calls, total, live) = (CALLS.load(Relaxed), TOTAL.load(Relaxed), LIVE.load(Relaxed));
    PEAK.store(live, Relaxed);
    let out = f();
    let r = Reading {
        calls: CALLS.load(Relaxed) - calls,
        total: TOTAL.load(Relaxed) - total,
        kept: LIVE.load(Relaxed) - live,
        peak: PEAK.load(Relaxed) - live,
    };
    (out, r)
}

fn show(what: &str, r: Reading) {
    println!(
        "  {what:26} {:4} allocations {:9} bytes requested {:8} kept {:9} peak",
        r.calls, r.total, r.kept, r.peak
    );
}

const LAYERS: usize = 8;

fn next() -> Step<'static> {
    Step::Laws {
        hi: LawProgram::identity(0).then(LawOp::add(1)).unwrap(),
        lo: LawProgram::identity(0),
    }
}

/// A's three phases: load the pairs, first question (builds the pair plane),
/// second question.
fn arm_a(m: &Members, width: usize) -> [Reading; 3] {
    let t = table(256);
    let first: Vec<u32> = (0..width as u32).collect();
    let ((cube, set), load) = meter(|| {
        let rows = explicit(m, LAYERS, 1, &next());
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        let s = c.add_set(&t, &first).unwrap();
        (c, s)
    });
    let body = chain(8);
    let r = [Restrict {
        var: 0,
        set: SetExpr::Set(set),
    }];
    let ask = || cube.body_answer_restricted(&t, &body, 8, &r).unwrap().count;
    let (n, cold) = meter(ask);
    assert_eq!(n, (width as u64).pow(8));
    let (_, warm) = meter(ask);
    // The counter that reads 0 throughout: it does not see the pairs or the
    // plane, which is why it proves nothing about them.
    assert_eq!(cube.stats().rows_materialized, 0);
    [load, cold, warm]
}

/// C's three phases: write the property table, bind and size the fold, ask.
fn arm_c(w: &World, width: usize) -> [Reading; 3] {
    let (m, load) = meter(|| members(width));
    let ((b, ids, mut fold), prepare) = meter(|| {
        let mut b = bind(w, &m).unwrap();
        let hi = LawProgram::identity(0).then(LawOp::add(1)).unwrap();
        let ids = [
            b.bind_law(LAYER, hi).unwrap(),
            b.bind_law(TRACK, LawProgram::identity(0)).unwrap(),
        ];
        (b, ids, Fold::new(8, LAYERS, 1, m.len()))
    });
    let (n, ask) = meter(|| {
        let lent = lend(w, &b, &m).unwrap();
        let step = laws(w, &b, &m, ids).unwrap();
        fold.walk(&lent, &step, Some(0))
    });
    assert_eq!(n, (width as u64).pow(8));
    [load, prepare, ask]
}

/// B's three phases, as C's; the seven group edges are loaded with the table.
fn arm_b(w: &World, width: usize) -> [Reading; 3] {
    let ((m, coarse), load) = meter(|| {
        let line: Vec<(u32, u32)> = (1..LAYERS as u32).map(|g| (g - 1, g)).collect();
        (members(width), Coarse::new(LAYERS as u32, &line))
    });
    let ((b, source, cb, mut fold), prepare) = meter(|| {
        let source = coarse.lanes();
        let cb = coarse.bind(w, &source);
        let b = bind(w, &m).unwrap();
        (b, source, cb, Fold::new(8, LAYERS, 1, m.len()))
    });
    let (n, ask) = meter(|| {
        let lent = lend(w, &b, &m).unwrap();
        fold.walk(&lent, &edges(w, &coarse, &source, &cb), Some(0))
    });
    assert_eq!(n, (width as u64).pow(8));
    [load, prepare, ask]
}

fn members(width: usize) -> Members {
    Members::new(LAYERS * width, |i| ((i / width) as u32, (i % width) as u32))
}

/// FAILS IF: the property arm allocates while answering, its preparation
/// follows the number of related pairs, or the pair arm turns out not to have
/// paid for its relation before the reading of D-VCOMP-0 began.
#[test]
fn what_is_built_before_the_first_answer() {
    let w = world();
    let mut seen = Vec::new();
    for width in [1usize, 8, 32] {
        let m = members(width);
        let a = arm_a(&m, width);
        let b = arm_b(&w, width);
        let c = arm_c(&w, width);
        println!(
            "width {width}: {} members, {} pairs",
            8 * width,
            7 * width * width
        );
        show("A load pairs", a[0]);
        show("A first question", a[1]);
        show("A next question", a[2]);
        show("B load property and edges", b[0]);
        show("B bind, size the fold", b[1]);
        show("B question", b[2]);
        show("C load property", c[0]);
        show("C bind, size the fold", c[1]);
        show("C question", c[2]);

        // B and C answer their FIRST question without an allocation.
        assert_eq!(b[2].calls, 0, "width {width}");
        assert_eq!(c[2].calls, 0, "width {width}");
        // A's first question leaves the 256 x 256 plane behind, both ways.
        assert!(a[1].kept >= 2 * 8192, "width {width}");
        assert_eq!(a[2].kept, 0);
        // A's stored pairs: two u32 lanes at least.
        assert!(a[0].kept >= (7 * width * width * 8) as i64);
        seen.push((a, c));
    }
    // C's fold is per group, plus one mask bit per member: 8 against 256
    // members is three more words. Nothing in it follows the pairs.
    let (small, large) = (seen[0].1[1], seen[2].1[1]);
    assert_eq!(small.calls, large.calls);
    assert_eq!(large.kept - small.kept, 3 * 8);
    // What a pair costs A is width squared; C's table is width.
    let ((a, c), pairs) = (seen[2], 7168);
    let prior = a[0].kept + (a[1].kept - a[2].kept);
    println!("A holds {prior} bytes for {pairs} derivable pairs before its warm reading");
    let resident_c = c[0].kept + c[1].kept;
    assert!(prior > 10 * resident_c, "{prior} against {resident_c}");

    // A's warm reading is the body's buffers, reserved per call. It does not
    // follow the relation, and it holds no table of the planner's 4^k states
    // (65,536 here), only its 2^k sets.
    let warm = a[2];
    assert!(warm.total < 20_000, "{warm:?}");
    assert_eq!(warm.total, seen[0].0[2].total);
}
