//! Cost of reading one row as N resident thoughts see it, N = 1, 8, 32, 63:
//! `read` (copy, allocates on a written row) against `view` (borrowed), and
//! the row's W word (`changed_lanes`, one call per row, not per thought).
//!
//! `cargo run --release -p lance-graph-thought-git --example resident_view_cost`
//!
//! Each thought owns a table and has written three slots of the row, so every
//! read takes the delta path. Times are the median of 15 runs, nanoseconds
//! per thought read, on whatever host runs it: reported, not gates.
//! Allocations are counted across each timed loop.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{Placement, SLOT, ThoughtTables, row_bytes};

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

fn measure(thoughts: &[Slot], calls: u32, mut f: impl FnMut(Slot)) -> (f64, u64) {
    let mut samples = Vec::with_capacity(15);
    let mut allocs = 0;
    for _ in 0..15 {
        let before = ALLOCS.load(Ordering::Relaxed);
        let start = Instant::now();
        for _ in 0..calls {
            for &t in thoughts {
                f(t);
            }
        }
        let elapsed = start.elapsed().as_nanos() as f64;
        allocs += ALLOCS.load(Ordering::Relaxed) - before;
        samples.push(elapsed / f64::from(calls) / thoughts.len() as f64);
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], allocs)
}

fn main() {
    let rows: Vec<NodeRow> = (0..4u32)
        .map(|i| NodeRow {
            key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
            edges: EdgeBlock::default(),
            value: [i as u8; 480],
        })
        .collect();
    let alloc = AlphaAllocation::over(&rows);
    let addr = rows[1].key;
    println!(
        "thoughts\tread ns\tread allocs\tview+copy_to ns\tview+copy_to allocs\tview+1 slot ns\tview+1 slot allocs\trow W word ns\trow W word allocs"
    );
    for n in [1u8, 8, 32, 63] {
        let mut tt = ThoughtTables::over(&alloc, 1);
        let thoughts: Vec<Slot> = (1..=n)
            .map(|index| Slot {
                index,
                generation: 0,
            })
            .collect();
        for &t in &thoughts {
            let table = tt.open_table().unwrap();
            tt.place(t, Placement::Table(table)).unwrap();
            let mut row = row_bytes(&rows[1]);
            for s in [3usize, 9, 20] {
                row[s * SLOT] ^= t.index;
            }
            tt.write(t, addr, 1, &row).unwrap();
        }
        let calls = 200_000 / u32::from(n);
        let (read_ns, read_a) = measure(&thoughts, calls, |t| {
            black_box(tt.read(black_box(t), addr).unwrap());
        });
        let (copy_ns, copy_a) = measure(&thoughts, calls, |t| {
            let mut out = [0u8; 512];
            tt.view(black_box(t), addr).unwrap().copy_to(&mut out);
            black_box(out);
        });
        let (slot_ns, slot_a) = measure(&thoughts, calls, |t| {
            black_box(tt.view(black_box(t), addr).unwrap().slot(9));
        });
        let (word_ns, word_a) = measure(&thoughts[..1], calls * u32::from(n), |_| {
            black_box(tt.changed_lanes(black_box(addr)).unwrap());
        });
        println!(
            "{n}\t{read_ns:.1}\t{read_a}\t{copy_ns:.1}\t{copy_a}\t{slot_ns:.1}\t{slot_a}\t{word_ns:.1}\t{word_a}"
        );
    }
}
