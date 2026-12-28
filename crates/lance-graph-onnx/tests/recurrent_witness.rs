//! Test-only allocation witness for recurrent workspace & demand (isolated).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lance_graph_onnx::recurrent::{lstm_f32, lstm_f32_demand, RecurrentDemand};

struct Witness;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static TRACK: AtomicBool = AtomicBool::new(false);

fn bump(v: usize) {
    LIVE.store(v, Ordering::SeqCst);
    if TRACK.load(Ordering::SeqCst) {
        let mut pk = PEAK.load(Ordering::SeqCst);
        while v > pk {
            match PEAK.compare_exchange(pk, v, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => break,
                Err(c) => pk = c,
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
                ALLOCS.fetch_add(1, Ordering::SeqCst);
            }
        }
        q
    }
}
#[global_allocator]
static GLOBAL: Witness = Witness;

#[test]
fn recurrent_aux_memory_and_alloc_count_flat_in_s_for_final_demand() {
    let (b, input, hd, nd) = (2usize, 8usize, 16usize, 2usize); // bidirectional
    let w = vec![0.05f32; nd * 4 * hd * input];
    let r = vec![0.03f32; nd * 4 * hd * hd];
    let mut report = Vec::new();
    let mut prev_final_aux = None;
    let mut prev_full_aux = None;
    let mut prev_final_allocs = None;
    for s in [1usize, 2, 7, 31, 60, 256, 1024] {
        let x = vec![0.1f32; s * b * input];
        // Warm full + final
        drop(
            lstm_f32(
                &x,
                &[s, b, input],
                &w,
                &[nd, 4 * hd, input],
                &r,
                &[nd, 4 * hd, hd],
                None,
                None,
                None,
                None,
                Some(hd),
                "bidirectional",
                None,
            )
            .unwrap(),
        );
        drop(
            lstm_f32_demand(
                &x,
                &[s, b, input],
                &w,
                &[nd, 4 * hd, input],
                &r,
                &[nd, 4 * hd, hd],
                None,
                None,
                None,
                None,
                Some(hd),
                "bidirectional",
                None,
                RecurrentDemand {
                    sequence: false,
                    final_hidden: true,
                    final_cell: false,
                },
            )
            .unwrap(),
        );

        // Final hidden only
        let l0 = LIVE.load(Ordering::SeqCst);
        PEAK.store(l0, Ordering::SeqCst);
        ALLOCS.store(0, Ordering::SeqCst);
        TRACK.store(true, Ordering::SeqCst);
        let p = lstm_f32_demand(
            &x,
            &[s, b, input],
            &w,
            &[nd, 4 * hd, input],
            &r,
            &[nd, 4 * hd, hd],
            None,
            None,
            None,
            None,
            Some(hd),
            "bidirectional",
            None,
            RecurrentDemand {
                sequence: false,
                final_hidden: true,
                final_cell: false,
            },
        )
        .unwrap();
        TRACK.store(false, Ordering::SeqCst);
        let out_b = p.final_hidden.as_ref().unwrap().0.len() * 4;
        assert!(p.sequence.is_none());
        drop(p);
        let final_aux = PEAK.load(Ordering::SeqCst) - l0 - out_b;
        let final_allocs = ALLOCS.load(Ordering::SeqCst);

        // Full output
        let l0f = LIVE.load(Ordering::SeqCst);
        PEAK.store(l0f, Ordering::SeqCst);
        ALLOCS.store(0, Ordering::SeqCst);
        TRACK.store(true, Ordering::SeqCst);
        let full = lstm_f32(
            &x,
            &[s, b, input],
            &w,
            &[nd, 4 * hd, input],
            &r,
            &[nd, 4 * hd, hd],
            None,
            None,
            None,
            None,
            Some(hd),
            "bidirectional",
            None,
        )
        .unwrap();
        TRACK.store(false, Ordering::SeqCst);
        let y_bytes = full[0].0.len() * 4;
        assert_eq!(y_bytes, s * nd * b * hd * 4);
        drop(full);
        let full_aux = PEAK.load(Ordering::SeqCst) - l0f - (y_bytes + nd * b * hd * 4 * 2); // subtract Y + Y_h + Y_c
        if let Some(pa) = prev_final_allocs {
            assert_eq!(
                final_allocs, pa,
                "final-only alloc count must not grow with S: {final_allocs} vs {pa}"
            );
        }
        prev_final_allocs = Some(final_allocs);
        if let Some(pa) = prev_final_aux {
            assert_eq!(
                final_aux, pa,
                "final-only aux peak must be S-independent at S={s}"
            );
        }
        if let Some(pa) = prev_full_aux {
            assert_eq!(
                full_aux, pa,
                "full-output aux peak (excl outputs) must be S-independent at S={s}"
            );
        }
        prev_final_aux = Some(final_aux);
        prev_full_aux = Some(full_aux);
        report.push(format!("{{\"S\":{s},\"y_bytes\":{y_bytes},\"final_only_aux_peak_bytes\":{final_aux},\"final_only_alloc_count\":{final_allocs},\"full_aux_peak_excl_outputs_bytes\":{full_aux}}}"));
    }
    if let Ok(path) = std::env::var("REC_WITNESS_JSON") {
        std::fs::write(path, format!("[\n{}\n]\n", report.join(",\n"))).unwrap();
    }
    println!("REC_WITNESS {}", report.join(" "));
}
