//! What one seal of 65,536 casts costs around the sink: time, heap calls and
//! peak heap of `seal_cycle_with_casts`, with a sink that reads one byte of
//! every payload and keeps nothing. The caller reads the sealed payloads
//! afterwards, as the flow board does.
//!
//! `cargo run --release -p lance-graph-supervisor --features cycle-driver --example seal_cost`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot,
    SweepSlot, WalSink, WriteFailed,
};
use lance_graph_supervisor::cycle_driver::seal_cycle_with_casts;

struct Heap;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}
#[global_allocator]
static HEAP: Heap = Heap;

struct Reader(u64);
impl WalSink for Reader {
    async fn commit_cycle(
        &mut self,
        batch: &DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        for s in &batch.landings {
            self.0 += u64::from(s.payload[0]);
        }
        Ok(CommitOutcome::Committed {
            version: DatasetVersion(1),
            cycle: batch.frame.cycle,
            batch_hash: batch.batch_hash,
        })
    }
    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for len in [32usize, 512] {
        let (mut ms, mut calls, mut peak) = (Vec::new(), 0, 0);
        for _ in 0..15 {
            let casts: Vec<SweepSlot> = (0..65_536u64)
                .map(|i| SweepSlot {
                    cycle: CycleId(1),
                    stream_position: i,
                    owner: i as u32,
                    row: i,
                    paired_move: None,
                    payload: vec![i as u8; len],
                })
                .collect();
            let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
            let (before, base) = (CALLS.load(Relaxed), LIVE.load(Relaxed));
            PEAK.store(base, Relaxed);
            let t = Instant::now();
            let sealed = rt.block_on(seal_cycle_with_casts(&mut Reader(0), frame, casts));
            let rows: Vec<(u64, Vec<u8>)> = sealed
                .unwrap()
                .1
                .into_iter()
                .map(|s| (s.row, s.payload))
                .collect();
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            calls = CALLS.load(Relaxed) - before;
            peak = PEAK.load(Relaxed) - base;
            black_box(rows);
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "{len:>3} B: {:.1} ms (min {:.1}, max {:.1}), {calls} heap calls, peak +{:.1} MiB",
            ms[7],
            ms[0],
            ms[14],
            peak as f64 / 1_048_576.0
        );
    }
}
