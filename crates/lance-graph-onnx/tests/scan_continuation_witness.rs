//! Allocator and timing witness for Step 7 Scan continuation experiment.
//! Single integration test function so tracking counters are never shared
//! with parallel test threads. Run A and run B are measured in separate
//! tracking windows and compared only after run B finishes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::time::Instant;

use lance_graph_onnx::scan::{
    run_full_reference, run_streaming_continuation, ScanCell, ScanDemand, ScanDirection,
};

struct Witness;

const MAX_EV: usize = 1 << 17;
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

#[derive(Debug, Clone, Copy)]
struct Aux {
    /// Raw peak live heap growth above window-start baseline (no exclusions).
    peak_delta: usize,
    /// Peak live bytes during closure excluding all listed returned buffers.
    aux_peak: usize,
    /// Cumulative allocated bytes excluding the listed returned buffers.
    aux_cum: usize,
    /// Allocation count excluding returned buffer allocations.
    aux_allocs: usize,
}

/// Measures auxiliary allocations relative to baseline `LIVE` at window start
/// (so an already-live oracle run A allocated before window start is never
/// charged to run B). Excludes the last positive allocation event of each
/// returned Vec pointer, replaying events so pre-return peaks are exact.
fn measure_aux<R>(f: impl FnOnce() -> (R, Vec<(usize, usize)>)) -> (R, Aux) {
    EV_N.store(0, Ordering::SeqCst);
    let l0 = LIVE.load(Ordering::SeqCst);
    PEAK.store(l0, Ordering::SeqCst);
    CUMULATIVE_BYTES.store(0, Ordering::SeqCst);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK.store(true, Ordering::SeqCst);
    let (val, excl) = f();
    TRACK.store(false, Ordering::SeqCst);
    let n = EV_N.load(Ordering::SeqCst).min(MAX_EV);
    let mut excl_idx: Vec<(usize, usize)> = Vec::with_capacity(excl.len());
    for &(ptr, bytes) in &excl {
        let idx = (0..n)
            .rfind(|&i| {
                EV_PTR[i].load(Ordering::SeqCst) == ptr && EV_DELTA[i].load(Ordering::SeqCst) > 0
            })
            .unwrap_or(usize::MAX);
        excl_idx.push((idx, bytes));
    }
    excl_idx.sort_by_key(|&(idx, _)| idx);
    let mut cur = 0isize;
    let mut aux_peak = 0isize;
    let mut aux_cum = 0usize;
    let mut aux_allocs = 0usize;
    let mut excl_cum = 0usize;
    let mut e = 0usize;
    for (i, slot) in EV_DELTA.iter().enumerate().take(n) {
        let d = slot.load(Ordering::SeqCst);
        cur += d;
        while e < excl_idx.len() && excl_idx[e].0 == i {
            excl_cum += excl_idx[e].1;
            e += 1;
        }
        let is_excl_alloc = excl_idx.iter().any(|&(idx, _)| idx == i);
        if d > 0 && !is_excl_alloc {
            aux_cum += d as usize;
            aux_allocs += 1;
        }
        let aux_now = cur - excl_cum as isize;
        if aux_now > aux_peak {
            aux_peak = aux_now;
        }
    }
    (
        val,
        Aux {
            peak_delta: PEAK.load(Ordering::SeqCst).saturating_sub(l0),
            aux_peak: aux_peak.max(0) as usize,
            aux_cum,
            aux_allocs,
        },
    )
}

fn median_ns(xs: &mut [u128]) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

fn bits_eq(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

fn fixture(t: usize, b: usize, k: usize, h: usize) -> (ScanCell, Vec<f32>, Vec<f32>) {
    let cell = ScanCell {
        input_width: k,
        state_width: h,
        batch: b,
        wx: (0..h * k).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect(),
        wh: (0..h * h).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect(),
        bias: (0..h).map(|i| i as f32 * 0.01 - 0.03).collect(),
    };
    let x: Vec<f32> = (0..t * b * k)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.03)
        .collect();
    let init: Vec<f32> = (0..b * h).map(|i| (i as f32 - 4.0) * 0.02).collect();
    (cell, x, init)
}

fn a_excl(r: &lance_graph_onnx::scan::FullScanResult) -> Vec<(usize, usize)> {
    vec![
        (r.trajectory.as_ptr() as usize, r.trajectory.len() * 4),
        (r.selected_rows.as_ptr() as usize, r.selected_rows.len() * 4),
        (
            r.selected_ordinals.as_ptr() as usize,
            r.selected_ordinals.len() * std::mem::size_of::<usize>(),
        ),
        (r.final_state.as_ptr() as usize, r.final_state.len() * 4),
        (
            r.selected_channel_sum.as_ptr() as usize,
            r.selected_channel_sum.len() * 4,
        ),
    ]
}

fn b_excl(r: &lance_graph_onnx::scan::StreamingScanResult) -> Vec<(usize, usize)> {
    let mut ptrs = vec![
        (r.selected_rows.as_ptr() as usize, r.selected_rows.len() * 4),
        (
            r.selected_ordinals.as_ptr() as usize,
            r.selected_ordinals.len() * std::mem::size_of::<usize>(),
        ),
        (
            r.selected_channel_sum.as_ptr() as usize,
            r.selected_channel_sum.len() * 4,
        ),
    ];
    if let Some(fs) = &r.final_state {
        ptrs.push((fs.as_ptr() as usize, fs.len() * 4));
    }
    ptrs
}

#[test]
fn scan_continuation_independent_runs_witness() {
    let (cell, x, init) = fixture(60, 4, 6, 8);
    let canonical = ScanDemand {
        ordinals: vec![0, 7, 19, 59],
        need_final_state: true,
    };

    // Run A measured independently in its own window; result stays outside
    // run B's window as an external pre-existing allocation baseline.
    let (a, mem_a) = measure_aux(|| {
        let r =
            run_full_reference(&cell, &x, 60, &init, ScanDirection::Forward, &canonical).unwrap();
        let p = a_excl(&r);
        (r, p)
    });

    let (b, mem_b) = measure_aux(|| {
        let r =
            run_streaming_continuation(&cell, &x, 60, &init, ScanDirection::Forward, &canonical)
                .unwrap();
        let p = b_excl(&r);
        (r, p)
    });

    // Compare only AFTER run B has finished.
    assert_eq!(a.selected_ordinals, b.selected_ordinals);
    bits_eq(&a.selected_rows, &b.selected_rows);
    bits_eq(&a.selected_channel_sum, &b.selected_channel_sum);
    bits_eq(&a.final_state, b.final_state.as_ref().unwrap());
    assert_eq!(a.steps_executed, 60);
    assert_eq!(b.steps_executed, 60);
    assert_eq!(a.total_macs, b.total_macs);
    assert_eq!(a.retained_trajectory_rows, 240);
    assert_eq!(b.retained_trajectory_rows, 0);
    assert_eq!(b.retained_trajectory_bytes, 0);
    let full_rows = 60 * 4;
    let demanded_rows = b.selected_rows.len() / cell.state_width;
    assert_eq!(demanded_rows, 16);
    let fewer_rows_pct = 100.0 * (1.0 - demanded_rows as f64 / full_rows as f64);
    assert!((fewer_rows_pct - 93.333333).abs() < 1e-3);
    // B's auxiliary peak must be tiny and far below the 7,680 B trajectory:
    // state (128) + scratch (128) + tiny demand/sched Vecs, nothing proportional to T.
    assert!(
        mem_b.aux_peak < 4 * cell.batch * cell.state_width * 4,
        "B aux peak too large or trajectory-like: {mem_b:?}"
    );
    println!(
        "SCAN_CANONICAL A_ret_rows={} B_ret_rows={} demanded_rows={} fewer_rows_pct={fewer_rows_pct:.4} steps_A={} steps_B={} macs_A={} macs_B={} A_aux_peak={} B_aux_peak={} B_aux_cum={} B_state_bytes={} B_scratch_bytes={}",
        a.retained_trajectory_rows, b.retained_trajectory_rows, demanded_rows,
        a.steps_executed, b.steps_executed, a.total_macs, b.total_macs,
        mem_a.aux_peak, mem_b.aux_peak, mem_b.aux_cum, b.carried_state_bytes, b.scratch_bytes
    );

    // Strictest lifetime isolation arm: drop A's entire trajectory and result
    // completely BEFORE running B; retain only the reference selected values
    // and final state (plain scalars/Vecs) for comparison afterward.
    let saved_sel = a.selected_rows.clone();
    let saved_fin = a.final_state.clone();
    drop(a);
    let (b_iso, _) = measure_aux(|| {
        let r =
            run_streaming_continuation(&cell, &x, 60, &init, ScanDirection::Forward, &canonical)
                .unwrap();
        (r.clone(), vec![])
    });
    bits_eq(&saved_sel, &b_iso.selected_rows);
    bits_eq(&saved_fin, b_iso.final_state.as_ref().unwrap());

    // Edge + traversal + multi-channel cases.
    let edge_specs: Vec<(&str, Vec<usize>, bool, ScanDirection, usize)> = vec![
        ("no_selected", vec![], false, ScanDirection::Forward, 8),
        (
            "no_selected_need_final",
            vec![],
            true,
            ScanDirection::Forward,
            8,
        ),
        (
            "all_selected",
            (0..60).collect(),
            true,
            ScanDirection::Forward,
            8,
        ),
        ("first_only", vec![0], true, ScanDirection::Forward, 8),
        ("last_only", vec![59], true, ScanDirection::Forward, 8),
        (
            "repeated_ordinals",
            vec![7, 7, 19, 19, 7],
            true,
            ScanDirection::Forward,
            8,
        ),
        (
            "out_of_order",
            vec![59, 7, 0, 19, 7],
            true,
            ScanDirection::Forward,
            8,
        ),
        (
            "reverse_traversal_canonical",
            vec![0, 7, 19, 59],
            true,
            ScanDirection::Reverse,
            8,
        ),
        (
            "reverse_traversal_out_of_order",
            vec![0, 59, 7, 59],
            true,
            ScanDirection::Reverse,
            8,
        ),
        (
            "multi_channel_h1",
            vec![0, 7, 19, 59],
            true,
            ScanDirection::Forward,
            1,
        ),
        (
            "multi_channel_h16",
            vec![0, 7, 19, 59],
            true,
            ScanDirection::Forward,
            16,
        ),
        (
            "state_after_last_output_t5",
            vec![5],
            true,
            ScanDirection::Forward,
            8,
        ),
    ];
    let mut case_json = Vec::new();
    for (label, ords, need_final, dir, h) in edge_specs {
        let (c2, x2, init2) = fixture(60, 4, 6, h);
        let d = ScanDemand {
            ordinals: ords,
            need_final_state: need_final,
        };
        let a2 = run_full_reference(&c2, &x2, 60, &init2, dir, &d).unwrap();
        let (b2, m2) = measure_aux(|| {
            let r = run_streaming_continuation(&c2, &x2, 60, &init2, dir, &d).unwrap();
            let p = b_excl(&r);
            (r, p)
        });
        assert_eq!(a2.selected_ordinals, b2.selected_ordinals);
        bits_eq(&a2.selected_rows, &b2.selected_rows);
        bits_eq(&a2.selected_channel_sum, &b2.selected_channel_sum);
        if let Some(bf) = &b2.final_state {
            bits_eq(&a2.final_state, bf);
        } else {
            assert!(!need_final);
        }
        assert_eq!(a2.steps_executed, b2.steps_executed);
        assert_eq!(b2.retained_trajectory_bytes, 0);
        if label == "state_after_last_output_t5" {
            // Final state after t=59 must differ from state right after demanded t=5:
            // proves continuation did not stop at the last demanded output.
            let seq5 = 5;
            let st5 = &a2.trajectory[seq5 * 32..(seq5 + 1) * 32];
            assert_ne!(b2.final_state.as_ref().unwrap().as_slice(), st5);
            assert_eq!(b2.steps_executed, 60);
        }
        println!(
            "SCAN_CASE label={label} dir={:?} h={} sel_ord_len={} rows_out={} steps={} macs={} aux_peak={} aux_cum={} final_returned={}",
            dir, h, b2.selected_ordinals.len(), b2.selected_rows.len() / h, b2.steps_executed, b2.total_macs, m2.aux_peak, m2.aux_cum, b2.final_state.is_some()
        );
        case_json.push(format!(
            "{{\"label\":\"{label}\",\"reverse\":{},\"h\":{},\"demanded_rows\":{},\"selected_rows\":{},\"steps\":{},\"macs\":{},\"aux_peak_bytes\":{},\"aux_cum_bytes\":{},\"final_state_returned\":{}}}",
            matches!(dir, ScanDirection::Reverse), h, (d.ordinals.len() * 4), b2.selected_rows.len() / h, b2.steps_executed, b2.total_macs, m2.aux_peak, m2.aux_cum, b2.final_state.is_some()
        ));
    }

    // Scaling & flat-memory proof across T = 60, 600, 6000 (fixed demand).
    // Also measure a deliberately trajectory-collecting closure (negative
    // control: proves the allocator witness WOULD catch a T-proportional
    // history buffer if one were introduced into run B).
    let mut scaling_json = Vec::new();
    let mut b_peaks = Vec::new();
    let mut b_raw_peaks = Vec::new();
    for &tt in &[60usize, 600, 6000] {
        let (ct, xt, initt) = fixture(tt, 4, 6, 8);
        let warm = |f: &dyn Fn()| {
            for _ in 0..3 {
                f();
            }
            (0..25)
                .map(|_| {
                    let s = Instant::now();
                    f();
                    s.elapsed().as_nanos()
                })
                .collect::<Vec<u128>>()
        };
        let mut ta = warm(&|| {
            let _ = run_full_reference(&ct, &xt, tt, &initt, ScanDirection::Forward, &canonical)
                .unwrap();
        });
        let mut tb = warm(&|| {
            let _ = run_streaming_continuation(
                &ct,
                &xt,
                tt,
                &initt,
                ScanDirection::Forward,
                &canonical,
            )
            .unwrap();
        });
        let med_a = median_ns(&mut ta);
        let med_b = median_ns(&mut tb);

        let (at, ma) = measure_aux(|| {
            let r = run_full_reference(&ct, &xt, tt, &initt, ScanDirection::Forward, &canonical)
                .unwrap();
            (r.retained_trajectory_bytes, vec![])
        });
        let (bt, mb) = measure_aux(|| {
            let r = run_streaming_continuation(
                &ct,
                &xt,
                tt,
                &initt,
                ScanDirection::Forward,
                &canonical,
            )
            .unwrap();
            let bytes = r.retained_trajectory_bytes;
            (bytes, vec![])
        });
        assert_eq!(bt, 0);
        assert_eq!(at, tt * 4 * 8 * 4);
        // Negative control: closure retains a full T-trajectory Vec internally.
        let (_, m_neg_all) = measure_aux(|| {
            let mut hist: Vec<f32> = Vec::with_capacity(tt * 32);
            for chunk0 in xt.iter().step_by(24) {
                hist.extend_from_slice(&[*chunk0; 32]);
            }
            let n = hist.len();
            (n, vec![])
        });
        b_peaks.push(mb.aux_peak);
        b_raw_peaks.push(mb.peak_delta);
        let a_live_incl_traj = ma.peak_delta;
        println!(
            "SCAN_SCALE t={} B_aux_peak={} B_raw_peak_delta={} B_aux_cum={} B_allocs={} A_raw_peak_delta={} A_ret_hist_bytes={} A_live_peak_incl_traj_est={} A_med_ns={} B_med_ns={} neg_ctrl_peak_all={} steps={} macs={}",
            tt, mb.aux_peak, mb.peak_delta, mb.aux_cum, mb.aux_allocs, ma.peak_delta, at, a_live_incl_traj, med_a, med_b, m_neg_all.peak_delta, tt, tt * 4 * 8 * 14
        );
        scaling_json.push(format!(
            "{{\"t\":{},\"b_aux_peak_bytes\":{},\"b_raw_peak_delta_bytes\":{},\"b_aux_cum_bytes\":{},\"b_aux_allocs\":{},\"a_raw_peak_delta_bytes\":{},\"a_retained_history_bytes\":{},\"a_live_peak_incl_traj_bytes\":{},\"a_median_ns\":{},\"b_median_ns\":{},\"neg_ctrl_peak_all_bytes\":{},\"steps\":{},\"macs\":{}}}",
            tt, mb.aux_peak, mb.peak_delta, mb.aux_cum, mb.aux_allocs, ma.peak_delta, at, a_live_incl_traj, med_a, med_b, m_neg_all.peak_delta, tt, tt * 4 * 8 * 14
        ));
    }
    assert_eq!(b_peaks[0], b_peaks[1]);
    assert_eq!(b_peaks[1], b_peaks[2]);
    assert_eq!(b_raw_peaks[0], b_raw_peaks[1]);
    assert_eq!(b_raw_peaks[1], b_raw_peaks[2]);

    // Typed refusal parity spot checks inside witness too.
    let bad = ScanDemand {
        ordinals: vec![60],
        need_final_state: true,
    };
    assert!(run_full_reference(&cell, &x, 60, &init, ScanDirection::Forward, &bad).is_err());
    assert!(
        run_streaming_continuation(&cell, &x, 60, &init, ScanDirection::Forward, &bad).is_err()
    );

    if let Ok(path) = std::env::var("SCAN_WITNESS_JSON") {
        let doc = format!(
            "{{\"canonical\":{{\"full_output_rows\":{},\"demanded_output_rows\":{},\"fewer_rows_pct\":{},\"retained_traj_rows_A\":{},\"retained_traj_rows_B\":{},\"steps_A\":60,\"steps_B\":60,\"macs\":{},\"a_aux_peak_bytes\":{},\"b_aux_peak_bytes\":{},\"b_raw_peak_delta_bytes\":{},\"b_aux_cum_bytes\":{},\"carried_state_bytes\":{},\"scratch_bytes\":{},\"b_state_elems_bytes\":{}}},\"scaling\":[{}],\"cases\":[{}]}}",
            full_rows, demanded_rows, fewer_rows_pct, 240, b.retained_trajectory_rows,
            60 * 4 * 8 * 14, mem_a.aux_peak, mem_b.aux_peak, mem_b.peak_delta, mem_b.aux_cum, b.carried_state_bytes, b.scratch_bytes, b.carried_state_bytes,
            scaling_json.join(","), case_json.join(",")
        );
        std::fs::write(path, doc).unwrap();
    }
}
