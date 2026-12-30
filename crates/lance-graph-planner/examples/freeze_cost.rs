//! What sealing costs before the store is called: freezing one cycle, and
//! reading its final image into one flat column as the Lance writer does.
//!
//! `cargo run --release -p lance-graph-planner --example freeze_cost`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_planner::persist_sink::{CycleFrame, CycleId, DetachedCycleBatch, SweepSlot};

struct Counting;
static HELD: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        let now = HELD.fetch_add(l.size() as u64, Relaxed) + l.size() as u64;
        PEAK.fetch_max(now, Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size() as u64, Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

const ROW: usize = 512;

/// `n` casts over `rows` rows; the rows arrive in ascending or scattered order.
fn casts(n: u64, rows: u64, scattered: bool) -> Vec<SweepSlot> {
    (0..n)
        .map(|i| SweepSlot {
            cycle: CycleId(1),
            stream_position: i,
            owner: (i % rows) as u32,
            row: if scattered {
                i * 40_503 % rows
            } else {
                i % rows
            },
            paired_move: None,
            payload: (0..ROW).map(|b| (i as usize + b) as u8).collect(),
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    println!("rows_arrive\tcasts\trows\tfreeze_ms\timage_ms\tallocs\textra_peak_MiB\timage_check");
    for (n, rows, scattered) in [
        (4_096, 4_096, false),
        (65_536, 65_536, false),
        (65_536, 65_536, true),
        (65_536, 4_096, true),
    ] {
        let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
        let (mut freeze, mut read) = (vec![], vec![]);
        let (mut calls, mut peak, mut check) = (0, 0, 0u64);
        for _ in 0..11 {
            let input = casts(n, rows, scattered);
            let mut column: Vec<u8> = Vec::with_capacity(rows as usize * ROW);
            let (c0, h0) = (CALLS.load(Relaxed), HELD.load(Relaxed));
            PEAK.store(h0, Relaxed);
            let t = Instant::now();
            let batch = DetachedCycleBatch::freeze(frame, black_box(input));
            freeze.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            for (_, payload) in batch.image() {
                column.extend_from_slice(payload);
            }
            read.push(t.elapsed().as_secs_f64() * 1e3);
            calls = CALLS.load(Relaxed) - c0;
            peak = PEAK.load(Relaxed) - h0;
            assert_eq!(column.len(), rows as usize * ROW);
            check = column.iter().fold(0u64, |h, &b| {
                h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b)
            });
        }
        println!(
            "{}\t{n}\t{rows}\t{:.1}\t{:.1}\t{calls}\t{:.1}\t{check:016x}",
            if scattered { "scattered" } else { "ascending" },
            median(freeze),
            median(read),
            peak as f64 / 1_048_576.0,
        );
    }
}
