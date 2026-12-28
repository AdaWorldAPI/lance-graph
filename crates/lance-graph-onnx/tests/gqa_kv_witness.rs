//! Test-only allocation and timing witness for physical KV sharing in GQA.
//! Run serially (single test function, one thread) so counters are isolated.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use lance_graph_onnx::attention::{attention_f32, AttnMask, MaskData};

struct Witness;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CUMULATIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TRACK: AtomicBool = AtomicBool::new(false);

fn bump_live(new_live: usize) {
    LIVE.store(new_live, Ordering::SeqCst);
    if TRACK.load(Ordering::SeqCst) {
        let mut pk = PEAK.load(Ordering::SeqCst);
        while new_live > pk {
            match PEAK.compare_exchange(pk, new_live, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => break,
                Err(cur) => pk = cur,
            }
        }
    }
}

unsafe impl GlobalAlloc for Witness {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            let cur = LIVE.load(Ordering::SeqCst) + l.size();
            bump_live(cur);
            if TRACK.load(Ordering::SeqCst) {
                CUMULATIVE_BYTES.fetch_add(l.size(), Ordering::SeqCst);
                ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            let cur = LIVE.load(Ordering::SeqCst) + l.size();
            bump_live(cur);
            if TRACK.load(Ordering::SeqCst) {
                CUMULATIVE_BYTES.fetch_add(l.size(), Ordering::SeqCst);
                ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let q = System.realloc(p, l, new_size);
        if !q.is_null() {
            let cur = if new_size >= l.size() {
                LIVE.load(Ordering::SeqCst) + (new_size - l.size())
            } else {
                LIVE.load(Ordering::SeqCst) - (l.size() - new_size)
            };
            bump_live(cur);
            if TRACK.load(Ordering::SeqCst) {
                CUMULATIVE_BYTES.fetch_add(new_size, Ordering::SeqCst);
                ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Witness = Witness;

#[test]
fn gqa_auxiliary_memory_is_independent_of_group_factor() {
    let (b, hkv, sq, skv, dk, dv) = (1usize, 8usize, 16usize, 256usize, 64usize, 64usize);
    let source_kv_bytes = b * hkv * skv * (dk + dv) * 4;
    // Bounded upper bound for auxiliary KV packing: one physical K^T and one V
    // per physical KV head (the kernel packs nothing on the heap).
    let kv_pack_bound = hkv * skv * (dk + dv) * 4;

    let mut json_rows = Vec::new();
    let mut prev_aux_bound: Option<usize> = None;
    for g in [1usize, 2, 4, 8, 16, 32] {
        let hq = hkv * g;
        let q: Vec<f32> = (0..b * hq * sq * dk)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.02)
            .collect();
        let k: Vec<f32> = (0..b * hkv * skv * dk)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..b * hkv * skv * dv)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let fmask = vec![0.0f32; b * hq * sq * skv];

        // Warm-up outside the measured window (also warms instruction cache).
        let (warm, _) = attention_f32(
            &q,
            &[b, hq, sq, dk],
            &k,
            &[b, hkv, skv, dk],
            &v,
            &[b, hkv, skv, dv],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(warm.len(), b * hq * sq * dv);
        drop(warm);

        let l0 = LIVE.load(Ordering::SeqCst);
        PEAK.store(l0, Ordering::SeqCst);
        CUMULATIVE_BYTES.store(0, Ordering::SeqCst);
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACK.store(true, Ordering::SeqCst);
        let t0 = Instant::now();
        let mut best_ns = u128::MAX;
        let mut reps = 0u32;
        while reps < 3 {
            let t1 = Instant::now();
            let (out, sh) = attention_f32(
                &q,
                &[b, hq, sq, dk],
                &k,
                &[b, hkv, skv, dk],
                &v,
                &[b, hkv, skv, dv],
                None,
                None,
                None,
                false,
                Some(AttnMask {
                    data: MaskData::Float(&fmask),
                    shape: &[b, hq, sq, skv],
                }),
            )
            .unwrap();
            let dt = t1.elapsed().as_nanos();
            assert_eq!(sh, vec![b, hq, sq, dv]);
            std::hint::black_box(&out);
            // Output Vec is dropped BEFORE measurement ends so `out` bytes are
            // observed live inside PEAK but excluded from residual live bytes.
            drop(out);
            best_ns = best_ns.min(dt);
            reps += 1;
        }
        let elapsed = t0.elapsed();
        TRACK.store(false, Ordering::SeqCst);
        let peak_delta = PEAK.load(Ordering::SeqCst).saturating_sub(l0);
        let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
        let cum_bytes = CUMULATIVE_BYTES.load(Ordering::SeqCst);
        let out_bytes = b * hq * sq * dv * 4;
        // Non-output peak upper bound: peak simultaneous live bytes minus the
        // mandatory output tensor population. Includes q/score scratch too.
        let aux_peak_upper = peak_delta.saturating_sub(out_bytes);
        assert!(
            aux_peak_upper <= kv_pack_bound + 2 * sq * skv * 4 + sq * (dk + dv) * 4 + 65536,
            "aux peak {aux_peak_upper} too large at G={g}"
        );
        // Peak live bytes must not grow with G (allow 4 KiB jitter margin).
        if let Some(prev) = prev_aux_bound {
            assert!(
                aux_peak_upper <= prev + 4096,
                "aux peak grew with G: {prev} -> {aux_peak_upper}"
            );
        }
        prev_aux_bound = Some(aux_peak_upper);
        // KV expansion that the old per-query-head expansion materialized:
        // G-fold extra copies of K and V beyond the physical KV population.
        let avoidable_kv_expansion = (g - 1) * source_kv_bytes;
        json_rows.push(format!(
            "{{\"G\":{g},\"Hq\":{hq},\"source_kv_bytes\":{source_kv_bytes},\"avoidable_kv_expansion_bytes\":{avoidable_kv_expansion},\"output_bytes\":{out_bytes},\"peak_live_delta_bytes\":{peak_delta},\"aux_peak_upper_bytes\":{aux_peak_upper},\"alloc_count\":{allocs},\"cum_alloc_bytes\":{cum_bytes},\"best_warm_ns\":{best_ns},\"total_{reps}_ns\":{}}}",
            elapsed.as_nanos()
        ));
        println!(
            "GQA_WITNESS G={g} out_bytes={out_bytes} peak_delta={peak_delta} aux_peak_upper={aux_peak_upper} allocs={allocs} cum_bytes={cum_bytes} best_warm_us={}",
            best_ns / 1000
        );
    }
    if let Ok(path) = std::env::var("GQA_WITNESS_JSON") {
        std::fs::write(path, format!("[\n{}\n]\n", json_rows.join(",\n"))).unwrap();
    }
}
