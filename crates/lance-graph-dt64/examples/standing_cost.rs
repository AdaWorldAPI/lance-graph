//! What a dimension of ids costs when its maps are stored, and when its
//! positions follow from the ids: heap held, heap calls, time to make it, time
//! per lookup, and time to add 100 ids.
//!
//! `cargo run --release -p lance-graph-dt64 --example standing_cost`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};

struct Counting;
static HELD: AtomicI64 = AtomicI64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        HELD.fetch_add(l.size() as i64, Relaxed);
        CALLS.fetch_add(1, Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size() as i64, Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

fn map(t: u32, stop: u32) -> (TileId, Option<LocalMap>) {
    let ids: Vec<u64> = (t * 256..stop.min((t + 1) * 256)).map(u64::from).collect();
    (t, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
}

fn main() {
    println!("ids_from\tids\theap_bytes\theap_calls\tmake_us\tlocate_ns\tgrow_100_us");
    for tiles in [1u32, 16, 256, 512] {
        // The last tile is left open for the 100 ids added later.
        let stop = tiles * 256 - 100;
        let list: Vec<TileId> = (0..tiles).collect();
        for kind in ["stored", "law"] {
            let (held, calls) = (HELD.load(Relaxed), CALLS.load(Relaxed));
            let t = Instant::now();
            let mut table = if kind == "stored" {
                let mut table = MapTable::new(1, 1);
                table.advance(1, 1, (0..tiles).map(|t| map(t, stop)).collect());
                table
            } else {
                let mut table = MapTable::standing(1, 1, tiles.div_ceil(256)).unwrap();
                table.extend_to(1, 1, stop).unwrap();
                table
            };
            let make = t.elapsed().as_nanos() as f64 / 1e3;
            let held = HELD.load(Relaxed) - held;
            let calls = CALLS.load(Relaxed) - calls;

            // Ids in a scattered order; the count is fixed, not the time.
            let frame = table.seal();
            let ids: Vec<u64> = (0..20_000u32)
                .map(|i| u64::from(i.wrapping_mul(40_503) % stop))
                .collect();
            let mut runs: Vec<f64> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    for &id in &ids {
                        let (o, l) = table.locate(&frame, &list, black_box(id)).unwrap();
                        assert_eq!(u64::from(o) * 256 + u64::from(l), id);
                    }
                    t.elapsed().as_nanos() as f64 / ids.len() as f64
                })
                .collect();
            runs.sort_by(f64::total_cmp);

            let t = Instant::now();
            if kind == "stored" {
                table.advance(2, 1, vec![map(tiles - 1, stop + 100)]);
            } else {
                table.extend_to(2, 1, stop + 100).unwrap();
            }
            let grow = t.elapsed().as_nanos() as f64 / 1e3;
            println!(
                "{kind}\t{stop}\t{held}\t{calls}\t{make:.1}\t{:.1}\t{grow:.2}",
                runs[2]
            );
        }
    }
}
