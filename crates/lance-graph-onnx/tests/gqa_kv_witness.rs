//! Test-only allocation and timing witness for physical KV sharing in GQA.
//! Run serially (single test function, one thread) so counters are isolated.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::time::Instant;

use lance_graph_onnx::attention::{attention_f32, AttnMask, MaskData};

struct Witness;

const MAX_EV: usize = 1 << 16;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CUMULATIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TRACK: AtomicBool = AtomicBool::new(false);
static EV_PTR: [AtomicUsize; MAX_EV] = [const { AtomicUsize::new(0) }; MAX_EV];
static EV_DELTA: [AtomicIsize; MAX_EV] = [const { AtomicIsize::new(0) }; MAX_EV];
static EV_N: AtomicUsize = AtomicUsize::new(0);

fn log_ev(ptr: usize, delta: isize) {
    if TRACK.load(Ordering::SeqCst) {
        let i = EV_N.fetch_add(1, Ordering::SeqCst);
        if i < MAX_EV {
            EV_PTR[i].store(ptr, Ordering::SeqCst);
            EV_DELTA[i].store(delta, Ordering::SeqCst);
        }
    }
}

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
            log_ev(p as usize, l.size() as isize);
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
            log_ev(p as usize, l.size() as isize);
            if TRACK.load(Ordering::SeqCst) {
                CUMULATIVE_BYTES.fetch_add(l.size(), Ordering::SeqCst);
                ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        log_ev(p as usize, -(l.size() as isize));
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
            log_ev(p as usize, -(l.size() as isize));
            log_ev(q as usize, new_size as isize);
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

/// Run `f` inside the tracking window and compute the exact peak of live
/// bytes excluding ONLY the returned output Vec's own allocation, replaying
/// the allocation log so pre-output transients are measured while they are
/// alive rather than hidden by subtracting output bytes from a later peak.
fn measure_aux(f: impl FnOnce() -> Vec<f32>) -> (usize, usize, usize, usize, usize) {
    EV_N.store(0, Ordering::SeqCst);
    let l0 = LIVE.load(Ordering::SeqCst);
    PEAK.store(l0, Ordering::SeqCst);
    CUMULATIVE_BYTES.store(0, Ordering::SeqCst);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK.store(true, Ordering::SeqCst);
    let out = f();
    TRACK.store(false, Ordering::SeqCst);
    let peak_delta = PEAK.load(Ordering::SeqCst).saturating_sub(l0);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let cum = CUMULATIVE_BYTES.load(Ordering::SeqCst);
    let out_ptr = out.as_ptr() as usize;
    let out_bytes = out.len() * 4;
    let n = EV_N.load(Ordering::SeqCst).min(MAX_EV);
    let mut cur = 0isize;
    // The output Vec's own allocation is the LAST positive event for out_ptr:
    // earlier events at the same address can be freed transients the allocator
    // reused a block for.
    let out_idx = (0..n)
        .rfind(|&i| {
            EV_PTR[i].load(Ordering::SeqCst) == out_ptr && EV_DELTA[i].load(Ordering::SeqCst) > 0
        })
        .unwrap_or(usize::MAX);
    let mut aux_peak = 0isize;
    for (i, slot) in EV_DELTA.iter().enumerate().take(n) {
        let d = slot.load(Ordering::SeqCst);
        cur += d;
        let out_seen = i >= out_idx;
        let aux_now = cur - if out_seen { out_bytes as isize } else { 0 };
        if aux_now > aux_peak {
            aux_peak = aux_now;
        }
    }
    (aux_peak.max(0) as usize, peak_delta, allocs, cum, out_bytes)
}

#[test]
fn gqa_auxiliary_memory_is_independent_of_group_factor() {
    let (b, hkv, sq, skv, dk, dv) = (1usize, 8usize, 16usize, 256usize, 64usize, 64usize);
    let source_kv_bytes = b * hkv * skv * (dk + dv) * 4;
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

        let run = || {
            attention_f32(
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
            .unwrap()
        };
        // Warm-up outside the measured window.
        let (warm, _) = run();
        assert_eq!(warm.len(), b * hq * sq * dv);
        drop(warm);

        let (aux_peak, peak_delta, allocs, cum_bytes, out_bytes) = measure_aux(|| run().0);
        assert_eq!(out_bytes, b * hq * sq * dv * 4);
        assert!(
            allocs <= 16,
            "expected few fixed Vec allocations at G={g}, got {allocs}"
        );

        // Pure timing outside the allocation-tracking window.
        let t0 = Instant::now();
        let mut best_ns = u128::MAX;
        for _ in 0..3 {
            let t1 = Instant::now();
            let (out, sh) = run();
            let dt = t1.elapsed().as_nanos();
            assert_eq!(sh, vec![b, hq, sq, dv]);
            std::hint::black_box(&out);
            drop(out);
            best_ns = best_ns.min(dt);
        }
        let elapsed = t0.elapsed();

        assert!(
            aux_peak <= kv_pack_bound + 2 * sq * skv * 4 + sq * (dk + dv) * 4 + 65536,
            "aux peak {aux_peak} too large at G={g}"
        );
        if let Some(prev) = prev_aux_bound {
            assert!(
                aux_peak <= prev + 4096,
                "aux peak grew with G: {prev} -> {aux_peak}"
            );
        }
        prev_aux_bound = Some(aux_peak);
        let avoidable_kv_expansion = (g - 1) * source_kv_bytes;
        json_rows.push(format!(
            "{{\"G\":{g},\"Hq\":{hq},\"source_kv_bytes\":{source_kv_bytes},\"avoidable_kv_expansion_bytes\":{avoidable_kv_expansion},\"output_bytes\":{out_bytes},\"peak_live_delta_bytes\":{peak_delta},\"aux_peak_upper_bytes\":{aux_peak},\"alloc_count\":{allocs},\"cum_alloc_bytes\":{cum_bytes},\"best_warm_ns\":{best_ns},\"total_3_ns\":{}}}",
            elapsed.as_nanos()
        ));
        println!(
            "GQA_WITNESS G={g} out_bytes={out_bytes} peak_delta={peak_delta} aux_peak={aux_peak} allocs={allocs} cum_bytes={cum_bytes} best_warm_us={}",
            best_ns / 1000
        );
    }

    // Can-it-fire falsifier: an output-sized G-dependent transient allocated and
    // freed BEFORE the output exists must be caught by measure_aux (whereas
    // peak - out_bytes would subtract the later output from an earlier peak).
    let fake_out_bytes = b * (hkv * 32) * sq * dv * 4;
    let (fake_aux, fake_peak, _, _, _) = measure_aux(|| {
        let transient = vec![0.0f32; fake_out_bytes / 4];
        std::hint::black_box(&transient);
        drop(transient);
        vec![0.0f32; fake_out_bytes / 4]
    });
    assert!(
        fake_aux >= fake_out_bytes && fake_peak >= fake_out_bytes,
        "falsifier failed to detect pre-output transient: aux={fake_aux} out={fake_out_bytes}"
    );
    println!("GQA_WITNESS_FALSIFIER pre_output_transient_bytes={fake_out_bytes} measured_aux={fake_aux} DETECTED");

    if let Ok(path) = std::env::var("GQA_WITNESS_JSON") {
        std::fs::write(path, format!("[\n{}\n]\n", json_rows.join(",\n"))).unwrap();
    }
}
