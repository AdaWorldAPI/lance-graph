//! D-CAUSE-0, memory: every byte between "nothing exists" and the answers, for
//! 8, 16 and 32 diamonds (2^8, 2^16 and 2^32 derivations).
//!
//! Own test binary with ONE test: the counters are global. Every input is
//! built inside a reading.

mod causes;
mod constitution;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

use causes::*;

struct Meter;
static CALLS: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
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

#[derive(Clone, Copy, Debug)]
struct Reading {
    calls: u64,
    kept: i64,
    peak: i64,
}

fn meter<T>(what: &str, f: impl FnOnce() -> T) -> (T, Reading) {
    let (calls, live) = (CALLS.load(Relaxed), LIVE.load(Relaxed));
    PEAK.store(live, Relaxed);
    let out = f();
    let r = Reading {
        calls: CALLS.load(Relaxed) - calls,
        kept: LIVE.load(Relaxed) - live,
        peak: PEAK.load(Relaxed) - live,
    };
    println!(
        "  {what:34} {:5} allocations {:8} kept {:8} peak",
        r.calls, r.kept, r.peak
    );
    (out, r)
}

/// FAILS IF: any phase grows faster than the edges while the derivations grow
/// by powers, the lab fold allocates while answering, or
/// interventions accumulate anything.
#[test]
fn nothing_grows_with_the_derivations() {
    let mut seen = Vec::new();
    for d in [8usize, 16, 32] {
        println!("{d} diamonds, {} edges, 2^{d} derivations", 4 * d);
        let (mut t, table) = meter("load the causes", || {
            Causes::new((0..4 * d as u32).map(plain))
        });
        let (w, register) = meter("register the count method", || {
            world(vec![method(1, Ask::Count, 0, d)])
        });

        let (plan, prepare) = meter("prepare the method", || {
            w.plan(&t.frames, &w.method(1)).unwrap()
        });
        let (r, run) = meter("run the method", || w.run(&t.lent(&w), &plan).unwrap());
        assert_eq!(constitution::call::answer(&r), 1 << d);
        drop(r);

        let source = t.lent(&w);
        let ((b, mut fold), bind) = meter("bind, size the fold", || {
            (
                w.bind(&source, &all_fields()).unwrap(),
                Rebuild::new(d, t.len()),
            )
        });
        let (o, ask) = meter("read and observe, six answers", || {
            fold.read(&w, &b, &source, &t.frames).unwrap();
            fold.observe()
        });
        assert_eq!(o.count, 1 << d);
        assert_eq!(ask.calls, 0);
        drop(source);
        let ((), cut) = meter("intervene", || t.set_present(3, false));
        assert!(cut.kept <= 64);
        // A write replaces the frame's one issue record; nothing accumulates.
        let ((), many) = meter("1,000 interventions", || {
            (0..1000).for_each(|i| t.set_present(3, i % 2 == 0));
        });
        assert_eq!(many.kept, 0);

        assert!(table.kept as usize >= t.resident_bytes());
        seen.push([table, register, prepare, run, bind]);
    }
    // Twice the edges: at most a little over twice the bytes, in each phase.
    for pair in seen.windows(2) {
        for (small, large) in pair[0].iter().zip(&pair[1]) {
            assert!(large.peak <= small.peak * 5 / 2, "{small:?} {large:?}");
        }
    }
}
