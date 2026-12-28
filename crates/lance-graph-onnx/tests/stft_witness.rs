//! Test-only allocation witness for ordinal STFT addressing (isolated binary).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use lance_graph_onnx::signal::stft_f32;

struct Witness;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CUM_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static TRACK: AtomicBool = AtomicBool::new(false);

fn bump(new_live: usize) {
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
            bump(LIVE.load(Ordering::SeqCst) + l.size());
            if TRACK.load(Ordering::SeqCst) {
                CUM_BYTES.fetch_add(l.size(), Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            bump(LIVE.load(Ordering::SeqCst) + l.size());
            if TRACK.load(Ordering::SeqCst) {
                CUM_BYTES.fetch_add(l.size(), Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, ns: usize) -> *mut u8 {
        let q = System.realloc(p, l, ns);
        if !q.is_null() {
            let cur = if ns >= l.size() {
                LIVE.load(Ordering::SeqCst) + (ns - l.size())
            } else {
                LIVE.load(Ordering::SeqCst) - (l.size() - ns)
            };
            bump(cur);
            if TRACK.load(Ordering::SeqCst) {
                CUM_BYTES.fetch_add(ns, Ordering::SeqCst);
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Witness = Witness;

fn measure(t: usize, f: usize, h: usize, win: bool) -> (usize, usize, usize, usize, u128) {
    let sig: Vec<f32> = (0..t).map(|i| ((i % 101) as f32 - 50.0) * 0.02).collect();
    let wvec = vec![0.5f32; f];
    let wref = if win { Some(wvec.as_slice()) } else { None };
    let (warm, _) = stft_f32(&sig, [1, t, 1], h, wref, Some(f), true).unwrap();
    drop(warm);
    let l0 = LIVE.load(Ordering::SeqCst);
    PEAK.store(l0, Ordering::SeqCst);
    CUM_BYTES.store(0, Ordering::SeqCst);
    ALLOCS.store(0, Ordering::SeqCst);
    TRACK.store(true, Ordering::SeqCst);
    let t0 = Instant::now();
    let (out, sh) = stft_f32(&sig, [1, t, 1], h, wref, Some(f), true).unwrap();
    let dt = t0.elapsed().as_nanos();
    TRACK.store(false, Ordering::SeqCst);
    let out_bytes = out.len() * 4;
    std::hint::black_box((&out, sh));
    drop(out);
    let peak_delta = PEAK.load(Ordering::SeqCst).saturating_sub(l0);
    (
        peak_delta,
        peak_delta.saturating_sub(out_bytes),
        ALLOCS.load(Ordering::SeqCst),
        CUM_BYTES.load(Ordering::SeqCst),
        dt,
    )
}

#[test]
fn stft_frames_intermediate_eliminated_and_zero_per_frame_heap_alloc() {
    let (t_big, f, h) = (480_000usize, 1024usize, 256usize);
    let n_frames = 1 + (t_big - f) / h;
    let avoided_frames_bytes = n_frames * f * 4;
    assert_eq!(n_frames, 1872);
    assert_eq!(avoided_frames_bytes, 7_667_712);

    let big = measure(t_big, f, h, false);
    let small = measure(48_000, f, h, false);
    // Allocation count after workspace preparation is zero per frame: whole call
    // performs exactly 5 Vec allocations (output + returned dims Vec + input/buf/out workspace), for
    // BOTH N=184 and N=1872.
    assert_eq!(big.2, 5, "expected 4 total allocations, got {big:?}");
    assert_eq!(small.2, 5);
    assert_eq!(
        big.1, small.1,
        "non-output peak must be N-independent: {big:?} vs {small:?}"
    );
    assert_eq!(
        big.1, 49_184,
        "expected 3 O(F) workspace vectors (48 KiB) + 32 B dims = 49,184 B, got {big:?}"
    );
    // Cumulative auxiliary allocated bytes independent of N.
    assert_eq!(
        big.3 - (1872 * (f / 2 + 1) * 2 * 4),
        small.3 - (184 * (f / 2 + 1) * 2 * 4)
    );
    println!(
        "STFT_WITNESS big={big:?} small={small:?} avoided_frames_bytes={avoided_frames_bytes}"
    );

    // Borrowed non-rectangular window: also no window copy and no per-frame alloc.
    let with_win = measure(t_big, f, h, true);
    assert_eq!(with_win.2, 5);
    assert_eq!(with_win.1, 49_184);

    // Non-power-of-two direct DFT path: F=96, two frame counts -> same alloc count
    // and constant O(F) auxiliary peak (5 workspace Vecs + 1 output? still 4).
    let np_small = measure(9_600, 96, 24, true);
    let np_big = measure(48_000, 96, 24, true);
    assert_eq!(np_small.2, np_big.2);
    assert_eq!(np_small.1, np_big.1);
    println!("STFT_WITNESS nonpow2 np_small={np_small:?} np_big={np_big:?}");
}
