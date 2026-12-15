//! Heap behaviour of one `Prepared::infer` call, for any decoded model.
//!
//! Model-agnostic research measurement, reported, not gated. A counting global
//! allocator wraps the system allocator and keeps four distinct quantities:
//!
//! - **allocation count**: `alloc` + `realloc` calls during the call;
//! - **cumulative bytes**: bytes requested by those calls (allocation traffic);
//! - **peak live**: the highest live heap above the pre-call baseline;
//! - **retained**: live heap after the call minus before it (what the call
//!   leaves behind once its outputs are dropped).
//!
//! An observing [`Hook`] attributes count and bytes to the operator type that
//! was running (the delta between consecutive `observe` calls; the first
//! operator also carries the interpreter's set-up allocations).
//!
//! Inputs: the main subgraph's f32 inputs filled with 0.5, other types refused.
//! Each model is run once to warm up, then measured on a second call.
//!
//! ```text
//! PREPARED_ALLOC_MODELS=<a.tflite>,<b.tflite> \
//!   cargo test --release --test prepared_alloc -- --ignored --nocapture
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

use lance_graph_tflite::exec::{Hook, Prepared, Reference, Site};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::model::{decode, DType, Op};
use lance_graph_tflite::value::{Data, Value};

struct Counting;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

fn grow(by: isize) {
    let now = LIVE.fetch_add(by, Relaxed) + by;
    PEAK.fetch_max(now, Relaxed);
}

// Forwards every call to `System`; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size(), Relaxed);
        grow(l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n, Relaxed);
        grow(n as isize - l.size() as isize);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Attributes allocation deltas to operator types between `observe` calls.
#[derive(Default)]
struct ByOp {
    last: (usize, usize),
    per: BTreeMap<String, (usize, usize, usize)>, // sites, allocations, bytes
}

impl Hook for ByOp {
    fn observe(&mut self, _site: Site, op: &Op, _outs: &[Value]) {
        let now = (CALLS.load(Relaxed), BYTES.load(Relaxed));
        let e = self.per.entry(format!("{:?}", op.op)).or_default();
        e.0 += 1;
        e.1 += now.0 - self.last.0;
        e.2 += now.1 - self.last.1;
        self.last = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    }
}

fn mb(b: usize) -> f64 {
    b as f64 / 1e6
}

#[test]
#[ignore = "needs model files (PREPARED_ALLOC_MODELS)"]
fn report_heap_behaviour_of_one_infer() {
    let paths = std::env::var("PREPARED_ALLOC_MODELS").expect("PREPARED_ALLOC_MODELS");
    for path in paths.split(',') {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let model = decode(&bytes).expect("decode");
        let p = Prepared::new(&model, Config::parity(Rounding::Double)).expect("prepare");
        let g = &model.subgraphs[0];
        let inputs = || -> Vec<Value> {
            g.inputs
                .iter()
                .map(|&t| {
                    let t = &g.tensors[t as usize];
                    assert_eq!(t.dtype, DType::F32, "only f32 inputs are filled");
                    let shape: Vec<usize> = t.shape.iter().map(|&d| d.max(1) as usize).collect();
                    let n = shape.iter().product();
                    Value {
                        shape,
                        data: Data::F32(vec![0.5; n]),
                    }
                })
                .collect()
        };
        // warm-up
        drop(p.infer(inputs(), &mut ByOp::default()).expect("infer"));
        // Retained, in its own pass with the non-allocating `Reference` hook (the
        // attributing hook's map would otherwise count as retained). Measured from
        // before the inputs exist: `infer` consumes and frees them (data, shape
        // vectors and the outer `Vec`), so live heap after the call minus this
        // baseline is what the call leaves behind.
        let l_pre = LIVE.load(Relaxed);
        drop(p.infer(inputs(), &mut Reference).expect("infer"));
        let retained = LIVE.load(Relaxed) - l_pre;
        let ins = inputs(); // built outside the traffic and peak window
        let mut hook = ByOp::default();
        let (c0, b0, l0) = (CALLS.load(Relaxed), BYTES.load(Relaxed), LIVE.load(Relaxed));
        PEAK.store(l0, Relaxed);
        hook.last = (c0, b0);
        let outs = p.infer(ins, &mut hook).expect("infer");
        let peak = PEAK.load(Relaxed) - l0;
        drop(outs);
        let (c1, b1) = (CALLS.load(Relaxed), BYTES.load(Relaxed));
        let name = std::path::Path::new(path)
            .file_name()
            .unwrap()
            .to_string_lossy();
        println!(
            "{name}: {} operators | allocations {} | cumulative {:.1} MB | peak live {:.1} MB | \
             retained {} bytes",
            g.ops.len(),
            c1 - c0,
            mb(b1 - b0),
            mb(peak.max(0) as usize),
            retained
        );
        let mut rows: Vec<_> = hook.per.into_iter().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1 .2));
        for (op, (sites, n, by)) in rows {
            println!(
                "  {op:<18} {sites:>4} sites  {n:>6} allocations  {:>8.2} MB",
                mb(by)
            );
        }
    }
}
