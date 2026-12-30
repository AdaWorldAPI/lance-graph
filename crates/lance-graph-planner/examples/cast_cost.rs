//! What the batch writer itself costs: one cast per mailbox, then the read the
//! cycle driver makes of every drained cast (owner and moves).
//!
//! `cargo run --release -p lance-graph-planner --example cast_cost`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
use std::time::Instant;

use lance_graph_planner::batch_writer::BatchWriter;

struct Counting;
static HELD: AtomicI64 = AtomicI64::new(0);

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        HELD.fetch_add(l.size() as i64, Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size() as i64, Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

fn main() {
    println!("casts\tcast_ns\tread_ns\tbytes_held_per_cast");
    for n in [1_024u32, 65_536] {
        let mut runs: Vec<(f64, f64, f64)> = (0..21)
            .map(|_| {
                let before = HELD.load(Relaxed);
                let mut w: BatchWriter<u32> = BatchWriter::new();
                let t = Instant::now();
                for mailbox in 0..n {
                    black_box(w.cast(mailbox, Vec::new(), mailbox));
                }
                let cast = t.elapsed().as_nanos() as f64 / f64::from(n);
                let held = (HELD.load(Relaxed) - before) as f64 / f64::from(n);
                let t = Instant::now();
                let drained: Vec<_> = w.drain_pending_payloads().collect();
                for &(id, payload) in &drained {
                    assert_eq!(w.on_behalf_of(id), Some(payload));
                    assert_eq!(w.intent_moves(id).map(<[_]>::len), Some(0));
                }
                let read = t.elapsed().as_nanos() as f64 / f64::from(n);
                (cast, read, held)
            })
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (cast, _, held) = runs[10];
        runs.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!("{n}\t{cast:.1}\t{:.1}\t{held:.0}", runs[10].1);
    }
}
