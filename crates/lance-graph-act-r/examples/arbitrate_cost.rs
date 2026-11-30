//! Cost and allocations of `arbitrate` at 1, 8, 32 and 63 W lanes.
//!
//! `cargo run --release --example arbitrate_cost`
//!
//! Every lane in the range is a candidate, eligible and evaluated, with finite
//! scores, so each run takes the full path: the two mask checks, scoring and
//! selection. Allocations are counted by a global counting allocator across
//! the timed loop. Times are the median of 15 runs of 200 000 calls, in
//! nanoseconds per call, on whatever host runs it: reported, not gates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lance_graph_act_r::{LANES, Lanes, Snapshot, arbitrate};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call to the system allocator unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: same layout contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const STATE: Snapshot = Snapshot {
    thought_address: 42,
    witness_version: 7,
};

fn main() {
    const CALLS: u32 = 200_000;
    let mut utility = [0f32; LANES];
    let mut activation = [0f32; LANES];
    for w in 0..LANES {
        utility[w] = ((w * 37) % 11) as f32 / 10.0;
        activation[w] = ((w * 13) % 7) as f32 / 10.0;
    }
    println!("lanes\tns/call\tallocations in timed loop");
    for n in [1u32, 8, 32, 63] {
        let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let lanes = Lanes {
            present: mask,
            eligible: mask,
            evaluated_at: STATE,
            evaluated: mask,
            utility: &utility,
            activation: &activation,
        };
        let mut samples = Vec::with_capacity(15);
        let mut allocs = 0;
        for _ in 0..15 {
            let before = ALLOCS.load(Ordering::Relaxed);
            let start = Instant::now();
            for _ in 0..CALLS {
                let decision = arbitrate(black_box(STATE), black_box(&lanes));
                assert!(black_box(decision).is_ok());
            }
            let elapsed = start.elapsed();
            allocs += ALLOCS.load(Ordering::Relaxed) - before;
            samples.push(elapsed.as_nanos() as f64 / f64::from(CALLS));
        }
        samples.sort_by(f64::total_cmp);
        println!("{n}\t{:.1}\t{allocs}", samples[samples.len() / 2]);
    }
}
