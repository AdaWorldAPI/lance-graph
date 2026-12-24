//! Law L1: `execute` never allocates. A counting global allocator measures
//! 1000 executes of a six-op program; the delta must be zero bytes. The
//! can-it-fire half proves the counter itself moves.
//!
//! The allocator counts only allocations made by a thread inside `measure`.
//! libtest's own threads (result reporting, output capture) run outside the
//! `SERIAL` lock and can allocate during a measured window — a sibling test
//! finishing and printing its result was observed to add 790 bytes once.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_graph_mask_risc::exec::{execute, Scratch};
use lance_graph_mask_risc::{LaneRef, MaskOp, Operand, Planes, Pred, Program, Terminal, Value};

struct Counting;

static BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    // `const` init and a `Drop`-free type: access never allocates and never
    // registers a destructor, so it is safe to read from inside `alloc`.
    static MEASURING: Cell<bool> = const { Cell::new(false) };
}

// SAFETY: a pure pass-through to `System`; the counter is the only addition.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // `try_with`: during thread teardown the slot may be gone; such
        // allocations are by definition not on a measuring thread.
        if MEASURING.try_with(Cell::get).unwrap_or(false) {
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: same layout, same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Tests in this file each run one measured window and must not overlap
/// windows on the shared `BYTES` counter, so every test holds this lock.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `f` with the current thread marked as measuring and returns the
/// bytes it allocated. Allocations on any other thread are not counted.
fn measure(f: impl FnOnce()) -> usize {
    let before = BYTES.load(Ordering::Relaxed);
    MEASURING.with(|m| m.set(true));
    f();
    MEASURING.with(|m| m.set(false));
    BYTES.load(Ordering::Relaxed) - before
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 11
}

/// FAILS IF: any op, terminal, or the validation path allocates — or the
/// allocator counter is inert (the second assertion).
#[test]
fn a_thousand_executes_allocate_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = 65_536;
    let words = n / 64;
    let mut seed = 7u64;
    let lane: Vec<i32> = (0..n)
        .map(|_| (lcg(&mut seed) % 2000) as i32 - 1000)
        .collect();
    let alpha: Vec<u64> = (0..words)
        .map(|_| lcg(&mut seed) & lcg(&mut seed))
        .collect();
    let masks: [&[u64]; 1] = [&alpha];
    let lanes = [LaneRef::I32(&lane)];
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let p = Program::new(
        vec![
            MaskOp::Pred {
                pred: Pred::GtI32 { lane: 0, t: 600 },
                under: None,
                dst: 0,
            },
            MaskOp::Pred {
                pred: Pred::LeI32 { lane: 0, t: 900 },
                under: Some(Operand::Scratch(0)),
                dst: 1,
            },
            MaskOp::And {
                a: Operand::Scratch(0),
                b: Operand::Scratch(1),
                dst: 2,
            },
            MaskOp::Ternlog {
                imm: 0x80,
                a: Operand::Plane(0),
                b: Operand::Scratch(2),
                c: Operand::Scratch(1),
                dst: 3,
            },
            MaskOp::Not {
                a: Operand::Scratch(3),
                dst: 4,
            },
            MaskOp::Or {
                a: Operand::Scratch(4),
                b: Operand::Scratch(2),
                dst: 5,
            },
        ],
        Terminal::Count {
            mask: Operand::Scratch(5),
        },
    );
    let mut scratch = Scratch::for_program(&p, n).expect("addressable");
    let warm = execute(&p, &planes, &mut scratch, None);
    assert!(matches!(warm, Ok(Value::Count(_))));

    let bytes = measure(|| {
        for _ in 0..1000 {
            let v = execute(&p, &planes, &mut scratch, None);
            assert_eq!(v, warm);
        }
    });
    assert_eq!(bytes, 0, "execute allocated {bytes} bytes over 1000 runs");

    // can-it-fire: the counter must see a real allocation
    let mut probe = Vec::new();
    let fired = measure(|| probe = vec![0u8; 4096]);
    assert!(fired >= probe.len());
}

/// FAILS IF: a gated comparison of two lanes allocates.
#[test]
fn comparing_two_lanes_allocates_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = 65_536;
    let mut seed = 11u64;
    let mut lane = || -> Vec<i32> { (0..n).map(|_| (lcg(&mut seed) % 9) as i32).collect() };
    let (a, b) = (lane(), lane());
    let gate = vec![0x7777_7777_7777_7777u64; n / 64];
    let (masks, lanes) = ([&gate[..]], [LaneRef::I32(&a), LaneRef::I32(&b)]);
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let p = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::GtI32Lanes { a: 0, b: 1 },
            under: Some(plane(0)),
            dst: 0,
        }],
        Terminal::Count { mask: slot(0) },
    );
    let mut scratch = Scratch::for_program(&p, n).expect("addressable");
    let want = (0..n).filter(|i| i % 4 != 3 && a[*i] > b[*i]).count();
    let bytes = measure(|| {
        for _ in 0..100 {
            let got = execute(&p, &planes, &mut scratch, None);
            assert_eq!(got, Ok(Value::Count(want)));
        }
    });
    assert_eq!(bytes, 0);
}

/// FAILS IF: an allocation on another thread is counted against the
/// measuring thread's window — the libtest-noise this filter exists to
/// exclude. The foreign allocation runs strictly inside the window (two
/// barrier rendezvous), and its own `Vec` proves it really happened.
#[test]
fn allocations_on_other_threads_are_not_counted() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|s| {
        let foreign = s.spawn(|| {
            barrier.wait();
            let v = vec![0u8; 4096];
            barrier.wait();
            v.len()
        });
        let bytes = measure(|| {
            barrier.wait();
            barrier.wait();
        });
        assert_eq!(foreign.join().unwrap(), 4096);
        assert_eq!(bytes, 0, "a foreign thread's {bytes} bytes were counted");
    });
}

fn plane(i: u16) -> Operand {
    Operand::Plane(i)
}
fn slot(i: u16) -> Operand {
    Operand::Scratch(i)
}

/// Six-input majority over six distinct planes. It reads six planes, so the
/// Tern3 recognizer runs in full — every balanced split and all 21 outer-set
/// candidates — before declining to Tiled. That is the worst case for
/// recognition cost, and it runs inside every `compile()`.
fn six_input_majority() -> Program {
    let t = |imm, a, b, c, dst| MaskOp::Ternlog { imm, a, b, c, dst };
    Program::new(
        vec![
            t(0x96, plane(0), plane(1), plane(2), 0),
            t(0xE8, plane(0), plane(1), plane(2), 1),
            t(0x96, plane(3), plane(4), plane(5), 2),
            t(0xE8, plane(3), plane(4), plane(5), 3),
            MaskOp::And {
                a: slot(1),
                b: slot(3),
                dst: 4,
            },
            MaskOp::Or {
                a: slot(1),
                b: slot(3),
                dst: 5,
            },
            t(0x80, slot(5), slot(0), slot(2), 5),
            MaskOp::Or {
                a: slot(4),
                b: slot(5),
                dst: 6,
            },
        ],
        Terminal::Count { mask: slot(6) },
    )
}

/// FAILS IF: six-plane recognition allocates (it runs on every `compile()`,
/// so an allocation there is an allocation per execute) — or the program
/// silently stops reaching the Tern3 recognizer (the first assertion).
#[test]
fn six_plane_recognition_allocates_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = six_input_majority();
    assert!(
        p.fused_tern3().is_none(),
        "the fixture must reach Tern3 recognition and decline"
    );
    let bytes = measure(|| {
        for _ in 0..100 {
            assert!(p.fused_tern3().is_none());
            let _ = p.lowering();
        }
    });
    assert_eq!(
        bytes, 0,
        "six-plane recognition allocated {bytes} bytes over 100 runs"
    );
}
