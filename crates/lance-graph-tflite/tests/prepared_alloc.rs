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
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

use lance_graph_tflite::exec::{Hook, Prepared, Reference, Site};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::model::{decode, Builtin, DType, Op};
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
///
/// Counters in a fixed register indexed by the builtin's position (its
/// declaration index, the order of `Builtin::ALL`): no map, no name keys, no
/// allocation. A name is read only when the register is printed.
struct ByOp {
    last: (usize, usize),
    sites: [usize; Builtin::ALL.len()],
    allocs: [usize; Builtin::ALL.len()],
    bytes: [usize; Builtin::ALL.len()],
}

impl ByOp {
    fn new(c0: usize, b0: usize) -> Self {
        ByOp {
            last: (c0, b0),
            sites: [0; Builtin::ALL.len()],
            allocs: [0; Builtin::ALL.len()],
            bytes: [0; Builtin::ALL.len()],
        }
    }
}

impl Hook for ByOp {
    fn observe(&mut self, _site: Site, op: &Op, _outs: &[Value]) {
        let now = (CALLS.load(Relaxed), BYTES.load(Relaxed));
        let i = op.op as usize;
        self.sites[i] += 1;
        self.allocs[i] += now.0 - self.last.0;
        self.bytes[i] += now.1 - self.last.1;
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
        drop(p.infer(inputs(), &mut Reference).expect("infer"));
        // Retained is measured from before the inputs exist: `infer` consumes and
        // frees them (data, shape vectors and the outer `Vec`), so live heap after
        // the call minus this baseline is what the call leaves behind. The hook's
        // register lives on the stack, so it allocates nothing and is not counted.
        let l_pre = LIVE.load(Relaxed);
        let ins = inputs(); // built outside the traffic and peak window
        let (c0, b0, l0) = (CALLS.load(Relaxed), BYTES.load(Relaxed), LIVE.load(Relaxed));
        let mut hook = ByOp::new(c0, b0);
        PEAK.store(l0, Relaxed);
        let outs = p.infer(ins, &mut hook).expect("infer");
        let peak = PEAK.load(Relaxed) - l0;
        drop(outs);
        let (c1, b1, l1) = (CALLS.load(Relaxed), BYTES.load(Relaxed), LIVE.load(Relaxed));
        let retained = l1 - l_pre;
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
        // Read the register in its own order; the name is resolved here only.
        for (i, op) in Builtin::ALL.iter().enumerate() {
            if hook.sites[i] == 0 {
                continue;
            }
            println!(
                "  {:<18} {:>4} sites  {:>6} allocations  {:>8.2} MB",
                format!("{op:?}"),
                hook.sites[i],
                hook.allocs[i],
                mb(hook.bytes[i])
            );
        }
    }
}
