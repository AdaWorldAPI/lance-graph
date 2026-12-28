//! Test-only allocation and timing witness for borrowed-coordinate Resize
//! strategies A/B/C/D (isolated binary, one test thread for counter isolation).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::time::Instant;

use lance_graph_onnx::resample::{resize_f32, ResizeExecution, ResizeRecipe};

struct Witness;
const MAX_EV: usize = 1 << 16;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CUM: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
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
            bump_live(LIVE.load(Ordering::SeqCst) + l.size());
            log_ev(p as usize, l.size() as isize);
            if TRACK.load(Ordering::SeqCst) {
                CUM.fetch_add(l.size(), Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            bump_live(LIVE.load(Ordering::SeqCst) + l.size());
            log_ev(p as usize, l.size() as isize);
            if TRACK.load(Ordering::SeqCst) {
                CUM.fetch_add(l.size(), Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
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
                CUM.fetch_add(new_size, Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Witness = Witness;

#[derive(Debug)]
struct Mem {
    aux_peak: usize,
    aux_cum: usize,
    allocs: usize,
    out_bytes: usize,
}

/// Measure one call, excluding only the returned Vec's own allocation from
/// the replayed live-byte peak and cumulative positive-byte sum.
fn measure_mem(f: impl FnOnce() -> Vec<f32>) -> Mem {
    EV_N.store(0, Ordering::SeqCst);
    let l0 = LIVE.load(Ordering::SeqCst);
    PEAK.store(l0, Ordering::SeqCst);
    CUM.store(0, Ordering::SeqCst);
    ALLOCS.store(0, Ordering::SeqCst);
    TRACK.store(true, Ordering::SeqCst);
    let out = f();
    TRACK.store(false, Ordering::SeqCst);
    let out_ptr = out.as_ptr() as usize;
    let out_bytes = out.len() * 4;
    let n = EV_N.load(Ordering::SeqCst).min(MAX_EV);
    let out_idx = (0..n)
        .rfind(|&i| {
            EV_PTR[i].load(Ordering::SeqCst) == out_ptr && EV_DELTA[i].load(Ordering::SeqCst) > 0
        })
        .unwrap_or(usize::MAX);
    let mut cur = 0isize;
    let mut aux_peak = 0isize;
    let mut aux_cum = 0usize;
    for (i, slot) in EV_DELTA.iter().enumerate().take(n) {
        let d = slot.load(Ordering::SeqCst);
        cur += d;
        if d > 0 && i != out_idx {
            aux_cum += d as usize;
        }
        let aux_now = cur - if i >= out_idx { out_bytes as isize } else { 0 };
        if aux_now > aux_peak {
            aux_peak = aux_now;
        }
    }
    Mem {
        aux_peak: aux_peak.max(0) as usize,
        aux_cum,
        allocs: ALLOCS.load(Ordering::SeqCst),
        out_bytes,
    }
}

fn median_ns(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

#[test]
fn resize_abcd_and_borrowed_coordinate_recipe_witness() {
    let mut json_rows = Vec::new();
    let mut prep_rows = Vec::new();

    // 1. Borrowed coordinate recipe preparation measured separately from
    // execution (coordinate composition / table build cost).
    for (label, dims, sizes, mode) in [
        (
            "prepare_nearest_1x3x64x96",
            vec![1usize, 3, 64, 96],
            vec![1i64, 3, 128, 192],
            "nearest",
        ),
        (
            "prepare_linear_512x1024",
            vec![512usize, 1024],
            vec![512i64, 1024],
            "linear",
        ),
    ] {
        let sc: Option<&[f32]> = None;
        let sz: Option<&[i64]> = Some(&sizes);
        let mut ts = Vec::new();
        for _ in 0..25 {
            let t0 = Instant::now();
            let r = ResizeRecipe::prepare(&dims, sc, sz, mode, "half_pixel", "round_prefer_floor")
                .unwrap();
            ts.push(t0.elapsed().as_nanos());
            std::hint::black_box(&r);
        }
        let med = median_ns(ts);
        let peak_total = {
            // Measure full live peak including recipe lifetime with no dummy Vec.
            let l0 = LIVE.load(Ordering::SeqCst);
            PEAK.store(l0, Ordering::SeqCst);
            TRACK.store(true, Ordering::SeqCst);
            let r = ResizeRecipe::prepare(&dims, sc, sz, mode, "half_pixel", "round_prefer_floor")
                .unwrap();
            TRACK.store(false, Ordering::SeqCst);
            let pk = PEAK.load(Ordering::SeqCst).saturating_sub(l0);
            drop(r);
            pk
        };
        println!("RESIZE_PREP label={label} median_ns={med} peak_live_bytes={peak_total}");
        prep_rows.push(format!(
            "{{\"label\":\"{label}\",\"median_prepare_ns\":{med},\"peak_live_bytes_incl_recipe\":{peak_total}}}"
        ));
    }

    // 2. Nearest: production borrowed coordinate read vs conventional A.
    for (label, dims, sz) in [
        (
            "nearest_up_1x3x128x128_to_256x192",
            vec![1usize, 3, 128, 128],
            vec![1i64, 3, 256, 192],
        ),
        (
            "nearest_id_1x3x128x128",
            vec![1usize, 3, 128, 128],
            vec![1i64, 3, 128, 128],
        ),
    ] {
        let x: Vec<f32> = (0..dims.iter().product())
            .map(|i| (i % 17) as f32 - 0.0)
            .collect();
        let recipe = ResizeRecipe::prepare(
            &dims,
            None,
            Some(&sz),
            "nearest",
            "half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        let a_out = recipe
            .execute(&x, ResizeExecution::ConventionalMaterialized)
            .unwrap();
        let b_out = resize_f32(
            &x,
            &dims,
            None,
            Some(&sz),
            "nearest",
            "half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(a_out.0, b_out.0);
        let ma = measure_mem(|| {
            recipe
                .execute(&x, ResizeExecution::ConventionalMaterialized)
                .unwrap()
                .0
        });
        let mb = measure_mem(|| {
            resize_f32(
                &x,
                &dims,
                None,
                Some(&sz),
                "nearest",
                "half_pixel",
                "round_prefer_floor",
            )
            .unwrap()
            .0
        });
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        for _ in 0..25 {
            let t0 = Instant::now();
            let ya = recipe
                .execute(&x, ResizeExecution::ConventionalMaterialized)
                .unwrap();
            ta.push(t0.elapsed().as_nanos());
            std::hint::black_box(&ya);
            drop(ya);
            let t1 = Instant::now();
            let yb = resize_f32(
                &x,
                &dims,
                None,
                Some(&sz),
                "nearest",
                "half_pixel",
                "round_prefer_floor",
            )
            .unwrap();
            tb.push(t1.elapsed().as_nanos());
            std::hint::black_box(&yb);
            drop(yb);
        }
        assert!(
            mb.aux_peak < ma.aux_peak && mb.aux_peak < 32 * 1024,
            "{label}: borrowed nearest aux {} vs A {}",
            mb.aux_peak,
            ma.aux_peak
        );
        let med_a = median_ns(ta);
        let med_b = median_ns(tb);
        println!("RESIZE_NEAREST label={label} A_peak={} B_peak={} A_cum={} B_cum={} med_A_ns={med_a} med_B_ns={med_b}", ma.aux_peak, mb.aux_peak, ma.aux_cum, mb.aux_cum);
        json_rows.push(format!(
            "{{\"case\":\"{label}\",\"kind\":\"nearest\",\"strategy\":\"A_vs_borrowed_production\",\"A_aux_peak_bytes\":{},\"B_aux_peak_bytes\":{},\"A_aux_cum_bytes\":{},\"B_aux_cum_bytes\":{},\"A_aux_allocs\":{},\"B_aux_allocs\":{},\"A_median_ns\":{med_a},\"B_median_ns\":{med_b},\"out_bytes\":{},\"fallback\":false}}",
            ma.aux_peak, mb.aux_peak, ma.aux_cum, mb.aux_cum, ma.allocs, mb.allocs, ma.out_bytes
        ));
    }

    // 3. Linear rank-2 A/B/C/D economic sweep across last-axis demand selectivity.
    for (label, dims, sz) in [
        (
            "lin_down_last_256x4096_to_64",
            vec![256usize, 4096],
            vec![256i64, 64],
        ),
        (
            "lin_mild_down_512x1024_to_512x600",
            vec![512usize, 1024],
            vec![512i64, 600],
        ),
        (
            "lin_ratio_375_512x1024_to_384",
            vec![512usize, 1024],
            vec![512i64, 384],
        ),
        (
            "lin_ratio_25_512x1024_to_256",
            vec![512usize, 1024],
            vec![512i64, 256],
        ),
        (
            "lin_ratio_125_512x1024_to_128",
            vec![512usize, 1024],
            vec![512i64, 128],
        ),
        ("lin_id_512x1024", vec![512usize, 1024], vec![512i64, 1024]),
        (
            "lin_up_256x64_to_256x1024",
            vec![256usize, 64],
            vec![256i64, 1024],
        ),
        (
            "lin_mild_up_512x1024_to_512x1536",
            vec![512usize, 1024],
            vec![512i64, 1536],
        ),
    ] {
        let x: Vec<f32> = (0..dims.iter().product())
            .map(|i| ((i * 37) % 101) as f32 * 0.125)
            .collect();
        let recipe = ResizeRecipe::prepare(
            &dims,
            None,
            Some(&sz),
            "linear",
            "half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        let reference = recipe
            .execute(&x, ResizeExecution::ConventionalMaterialized)
            .unwrap();
        let prod = resize_f32(
            &x,
            &dims,
            None,
            Some(&sz),
            "linear",
            "half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(reference.0.len(), prod.0.len());
        for (a, b) in reference.0.iter().zip(prod.0.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for st in [
            ResizeExecution::ConventionalMaterialized,
            ResizeExecution::BorrowedConventional,
            ResizeExecution::BoundedRowRetention,
            ResizeExecution::DemandRecomputation,
        ] {
            assert!(!recipe.is_fallback(st));
            let r = recipe.execute(&x, st).unwrap();
            for (u, v) in r.0.iter().zip(reference.0.iter()) {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "strategy {st:?} not bitwise {label}"
                );
            }
            drop(r);
            let m = measure_mem(|| recipe.execute(&x, st).unwrap().0);
            let mut ts = Vec::new();
            for _ in 0..25 {
                let t0 = Instant::now();
                let y = recipe.execute(&x, st).unwrap();
                ts.push(t0.elapsed().as_nanos());
                std::hint::black_box(&y);
                drop(y);
            }
            let med = median_ns(ts);
            // O(1) intermediate scratch for D: at most the small out_dims Vec.
            if st == ResizeExecution::DemandRecomputation {
                assert!(
                    m.aux_cum <= 64 && m.aux_peak <= 64,
                    "D allocated intermediate data buffer: {label} {m:?}"
                );
            }
            if st == ResizeExecution::BoundedRowRetention {
                let in_w = dims[1];
                assert!(
                    m.aux_cum >= in_w * 4 && m.aux_cum <= in_w * 4 + 64,
                    "C row retention bytes unexpected: {label} {m:?}"
                );
            }
            let sname = match st {
                ResizeExecution::ConventionalMaterialized => "A",
                ResizeExecution::BorrowedConventional => "B",
                ResizeExecution::BoundedRowRetention => "C",
                ResizeExecution::DemandRecomputation => "D",
            };
            println!("RESIZE_ABCD label={label} st={sname} aux_peak={} aux_cum={} allocs={} med_ns={med} out={}", m.aux_peak, m.aux_cum, m.allocs, m.out_bytes);
            json_rows.push(format!(
                "{{\"case\":\"{label}\",\"kind\":\"linear\",\"strategy\":\"{sname}\",\"aux_peak_bytes\":{},\"aux_cum_bytes\":{},\"aux_allocs\":{},\"median_ns\":{med},\"out_bytes\":{},\"out_last\":{},\"in_last\":{},\"fallback\":false}}",
                m.aux_peak, m.aux_cum, m.allocs, m.out_bytes, sz[1], dims[1]
            ));
        }
    }

    // 4. Rank-1 linear direct-to-output and rank-4 explicit C/D fallback to B.
    let x1 = vec![0.5f32; 256];
    let r1 =
        ResizeRecipe::prepare(&[256], None, Some(&[384]), "linear", "half_pixel", "floor").unwrap();
    assert_eq!(r1.out_dims(), &[384]);
    let m1 = measure_mem(|| {
        resize_f32(
            &x1,
            &[256],
            None,
            Some(&[384]),
            "linear",
            "half_pixel",
            "floor",
        )
        .unwrap()
        .0
    });
    assert!(m1.aux_peak <= 16 * 1024);
    println!(
        "RESIZE_LINEAR_RANK1 aux_peak={} aux_cum={} allocs={}",
        m1.aux_peak, m1.aux_cum, m1.allocs
    );

    let d4 = [1usize, 3, 32, 40];
    let s4 = [1i64, 3, 64, 80];
    let x4 = vec![0.25f32; d4.iter().product()];
    let r4 = ResizeRecipe::prepare(&d4, None, Some(&s4), "linear", "half_pixel", "floor").unwrap();
    assert!(r4.is_fallback(ResizeExecution::BoundedRowRetention));
    assert!(r4.is_fallback(ResizeExecution::DemandRecomputation));
    let rb = r4
        .execute(&x4, ResizeExecution::BorrowedConventional)
        .unwrap();
    let rc = r4
        .execute(&x4, ResizeExecution::BoundedRowRetention)
        .unwrap();
    let rd = r4
        .execute(&x4, ResizeExecution::DemandRecomputation)
        .unwrap();
    assert_eq!(rb, rc);
    assert_eq!(rb, rd);
    println!("RESIZE_RANK4_FALLBACK C_and_D_fallback_to_B_verified=true");

    if let Ok(path) = std::env::var("RESIZE_WITNESS_JSON") {
        std::fs::write(
            path,
            format!(
                "{{\"prepare\":[{}],\"runs\":[{}]}}\n",
                prep_rows.join(","),
                json_rows.join(",")
            ),
        )
        .unwrap();
    }
}
