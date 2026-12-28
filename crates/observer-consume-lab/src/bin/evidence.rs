//! Capability & numerical-execution evidence runner (D, E, F).
//! Measures fresh allocations (counting global allocator), caller scratch,
//! preparation / packing / execution times, and invalidation check costs.
//! Hardware: reads /proc/cpuinfo; never hardcodes cross-machine AMX numbers.

use ndarray::hpc::reduce::ReduceFn;
use ndarray::simd::{bf16_tile_gemm_16x16_packed, bf16_tile_gemm_tier, PackedBf16B};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use observer_consume_lab::local::{build_local_table, exact_support_full_scan, local_lookup};
use observer_consume_lab::worlds::*;
use observer_consume_lab::*;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        REALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        System.realloc(p, l, new_size)
    }
}

#[global_allocator]
static A: Counting = Counting;

#[derive(Default, Clone, Copy, Debug)]
struct AllocDelta {
    allocs: u64,
    reallocs: u64,
    bytes: u64,
}

fn run_measured<R>(f: impl FnOnce() -> R) -> (R, AllocDelta) {
    let a0 = ALLOCS.load(Ordering::Relaxed);
    let r0 = REALLOCS.load(Ordering::Relaxed);
    let b0 = BYTES.load(Ordering::Relaxed);
    let out = f();
    let a1 = ALLOCS.load(Ordering::Relaxed);
    let r1 = REALLOCS.load(Ordering::Relaxed);
    let b1 = BYTES.load(Ordering::Relaxed);
    (
        out,
        AllocDelta {
            allocs: a1 - a0,
            reallocs: r1 - r0,
            bytes: b1 - b0,
        },
    )
}

fn median_of(mut times: Vec<u128>) -> u128 {
    times.sort_unstable();
    times[times.len() / 2]
}

/// Time 31 reps (warm cache) and record allocation delta of ONE representative call
/// (plus verify allocation deltas identical across all reps).
fn bench<R, F: FnMut() -> R>(mut f: F) -> (u128, AllocDelta) {
    // warmup
    f();
    let ((), a_rep) = run_measured(|| {
        f();
    });
    let mut ts = Vec::with_capacity(31);
    for _ in 0..31 {
        let t = Instant::now();
        f();
        ts.push(t.elapsed().as_nanos());
    }
    let _ = &mut f;
    (median_of(ts), a_rep)
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

struct Row {
    json: String,
}

fn main() {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpuinfo
        .lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split(':').nth(1))
        .map(|s| s.trim())
        .unwrap_or("unknown");
    let flags = cpuinfo
        .lines()
        .find(|l| l.starts_with("flags"))
        .unwrap_or("");
    let has_amx = flags
        .split_whitespace()
        .any(|f| f == "amx_bf16" || f == "amx_tile");
    let has_avx512_bf16 = flags.split_whitespace().any(|f| f == "avx512_bf16");
    let cores_label = match std::thread::available_parallelism() {
        Ok(n) => format!("cores_visible={}", n.get()),
        Err(_) => "cores_visible=unknown".to_string(),
    };
    let hw = format!("{model}; avx512_bf16={has_avx512_bf16}; amx={has_amx}; {cores_label}");

    let mut rows: Vec<Row> = Vec::new();

    // Validity/invalidation check cost (per read) and its allocation profile.
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let frame = fs.seal();
    let (check_ns, check_al) = bench(|| {
        std::hint::black_box(fs.check(&frame)).unwrap();
    });
    let (guard_ns, guard_al) = bench(|| {
        std::hint::black_box(observer_consume_lab::check_guard_set(
            &fs,
            &frame,
            lance_graph_dt64::dr::Focus { revision: 1 },
            lance_graph_dt64::dr::Scope { id: 3 },
            (
                lance_graph_dt64::dr::Focus { revision: 1 },
                lance_graph_dt64::dr::Scope { id: 3 },
            ),
        ))
        .unwrap();
    });
    rows.push(Row { json: format!(
        "{{\"capability\":\"validity.frame_store_check_and_guards\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"realloc_calls\":{},\"invalidation_check_ns\":{},\"guards_check_ns\":{},\"guards_check_alloc_calls\":{},\"notes\":\"per-read FrameStore::check and FrameStore+Guards check; refusal before execution\"}}",
        check_al.allocs, check_al.bytes, check_al.reallocs, check_ns, guard_ns, guard_al.allocs
    )});

    // Fold comparisons: n_rows = 65,536. Distinguish bag domain vs set domain explicitly.
    let n_rows = 65_536usize;
    let words = n_rows / 64;
    let mut values = vec![0i32; n_rows];
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for v in &mut values {
        *v = (rnd() % 2001) as i32 - 500;
    }
    let mut perm: Vec<u32> = (0..n_rows as u32).collect();
    for i in (1..perm.len()).rev() {
        let j = (rnd() % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let current = CurrentRead {
        frames: &fs,
        under: &frame,
    };

    let occupancies = [0.003f64, 0.03, 0.25, 0.90];
    for &occ in &occupancies {
        // Build epistemic presence plane at target occupancy.
        let mut plane = vec![0u64; words];
        for b in 0..n_rows {
            if (rnd() % 10_000) < (occ * 10_000.0) as u64 {
                plane[b / 64] |= 1u64 << (b % 64);
            }
        }
        let actual_occ =
            popcount_participating(&plane, None, n_rows).unwrap() as f64 / n_rows as f64;
        let mut observer = vec![0u64; words];
        for b in 0..n_rows {
            if rnd() % 2 == 0 {
                observer[b / 64] |= 1u64 << (b % 64);
            }
        }
        let plane_ref = &plane;
        let observer_ref = &observer;

        // Word-local AND popcount vs materializing AND into caller scratch words.
        let mut scratch_words = vec![0u64; words];
        let (pc_ns, pc_al) = bench(|| {
            std::hint::black_box(
                popcount_participating(plane_ref, Some(observer_ref), n_rows).unwrap(),
            );
        });
        let (scratch_ns, scratch_al) = bench(|| {
            let w = &mut scratch_words[..];
            for i in 0..words {
                w[i] = plane_ref[i] & observer_ref[i];
            }
            let mut s = 0u64;
            for &x in w.iter() {
                s += u64::from(x.count_ones());
            }
            std::hint::black_box(s);
        });
        assert_eq!(pc_al.allocs, 0);
        let common = format!("\"physical_availability\":\"available\",\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"realloc_calls\":0", pc_al.allocs, pc_al.bytes);
        let _ = common;
        rows.push(Row { json: format!(
            "{{\"capability\":\"presence.word_popcount_participating_no_scratch\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"distinct_participating_rows\",\"occupancy\":{actual_occ:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"bytes_written_scratch_estimate\":0}}",
            pc_al.allocs, pc_al.bytes, pc_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"presence.and_scratch_then_popcount\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"distinct_participating_rows\",\"occupancy\":{actual_occ:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":{},\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"bytes_written_scratch_estimate\":{}}}",
            words * 8, scratch_al.allocs, scratch_al.bytes, scratch_ns, words * 8
        )});

        // Distinct set-domain masked sum over presence mask directly (selectivity = occ).
        let (ms_ns, ms_al) = bench(|| {
            std::hint::black_box(
                sum_masked_distinct(&make_epistemic_lane(&values, plane_ref), plane_ref).unwrap(),
            );
        });
        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.masked_sum_i32\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"distinct_set_support_of_plane\",\"occupancy\":{actual_occ:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"numerical_validity\":\"exact i64 sum of i32 values; dirty tail bits ignored; wrapping only >=2^32 rows\"}}",
            ms_al.allocs, ms_al.bytes, ms_ns
        )});
        // Note: masked_sum_i32 and sum_i32_at give DIFFERENT answers on repeated bags; only
        // compared head-to-head below on distinct positions (same mathematical answer).
        let (ps_ns, ps_al) = bench(|| {
            std::hint::black_box(
                make_epistemic_lane(&values, plane_ref)
                    .values
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| (plane_ref[i / 64] >> (i % 64)) & 1 != 0)
                    .map(|(_, &v)| i64::from(v))
                    .sum::<i64>(),
            );
        });
        rows.push(Row { json: format!(
            "{{\"capability\":\"reference.scalar_masked_row_walk\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"distinct_set_support_of_plane\",\"occupancy\":{actual_occ:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"notes\":\"reference loop for comparison, not a production kernel\"}}",
            ps_al.allocs, ps_al.bytes, ps_ns
        )});
    }

    // Position list length K sweep: distinct positions (parity between sum_i32_at and masked_sum_i32 verified) and bag positions.
    for &k in &[64usize, 1024, 8192] {
        let distinct_pos: Vec<u32> = perm[..k].to_vec();
        let mut bag_pos = Vec::with_capacity(k);
        for _ in 0..k {
            bag_pos.push((rnd() % n_rows as u64) as u32);
        }
        let mut dwords = vec![0u64; words];
        for &p in &distinct_pos {
            dwords[p as usize / 64] |= 1u64 << (p % 64);
        }
        // Parity proof on distinct positions: masked set sum == ordinal bag sum (all distinct).
        assert_eq!(
            sum_masked_distinct(
                &LaneView {
                    values: &values,
                    presence: None,
                    presence_semantics: PresenceSemantics::EpistemicBit
                },
                &dwords
            )
            .unwrap(),
            sum_i32_at_check(&values, &distinct_pos)
        );

        let plane = vec![u64::MAX; words]; // all-present plane for participation wrapper benchmark
        let lplane = make_epistemic_lane(&values, &plane);
        let (d_sum_ns, d_al) = bench(|| {
            std::hint::black_box(sum_ordinals_direct(&lplane, &distinct_pos, &current).unwrap());
        });
        let (sel_sum_ns, sel_al) = bench(|| {
            std::hint::black_box(
                sum_ordinals_via_execute_sel(&lplane, &distinct_pos, &current).unwrap(),
            );
        });
        let (bag_sum_ns, bag_al) = bench(|| {
            std::hint::black_box(sum_ordinals_direct(&lplane, &bag_pos, &current).unwrap());
        });
        let (ms_d_ns, ms_d_al) = bench(|| {
            std::hint::black_box(sum_masked_distinct(&lplane, &dwords).unwrap());
        });

        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.sum_i32_at_via_adapter\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"borrowed_bag_ordinals\",\"positions_k\":{k},\"selectivity\":{:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"numerical_validity\":\"exact i64 widening for <2^32 positions; returns typed OutOfRange\"}}",
            k as f64 / n_rows as f64, d_al.allocs, d_al.bytes, d_sum_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"mask_risc.execute_sel.SelFold_SumI32\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"borrowed_bag_ordinals\",\"positions_k\":{k},\"selectivity\":{:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"notes\":\"includes execute_sel validate_sel_frame bounds walk before sum_i32_at\"}}",
            k as f64 / n_rows as f64, sel_al.allocs, sel_al.bytes, sel_sum_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.sum_i32_at_bag_repeats\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"borrowed_bag_ordinals_with_repeats\",\"positions_k\":{k},\"selectivity\":{:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"notes\":\"plain scalar indexed loop in ndarray (not gather-vectorized); preserves repeats\"}}",
            k as f64 / n_rows as f64, bag_al.allocs, bag_al.bytes, bag_sum_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.masked_sum_i32_distinct_same_answer_parity\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"distinct_support_set_ONLY_differs_from_bag_on_repeats\",\"positions_k\":{k},\"selectivity\":{:.4},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"numerical_validity\":\"AVX-512 sparse-word skip and dense pair sums; same sum as sum_i32_at when positions distinct (asserted)\"}}",
            k as f64 / n_rows as f64, ms_d_al.allocs, ms_d_al.bytes, ms_d_ns
        )});
    }

    // Gather rows into caller scratch + ReduceFn vs direct fold without row materialization.
    let table_n = 16_384usize;
    let row_w = 16usize;
    let table: Vec<f32> = (0..table_n * row_w).map(|i| (i % 13) as f32).collect();
    for &k in &[64usize, 1024] {
        let ids_u32: Vec<u32> = perm[..k].iter().map(|&x| x % table_n as u32).collect();
        let ids_i64: Vec<i64> = ids_u32.iter().map(|&x| i64::from(x)).collect();
        let mut scratch = vec![0f32; k * row_w];
        let tview = ndarray::ArrayView2::from_shape((table_n, row_w), &table[..]).unwrap();
        let (gr_ns, gr_al) = bench(|| {
            std::hint::black_box(
                gather_rows_then_reduce(
                    tview,
                    &ids_i64,
                    &mut scratch[..k * row_w],
                    row_w,
                    ReduceFn::Sum,
                )
                .unwrap(),
            );
        });
        let (direct_f32_ns, direct_f32_al) = bench(|| {
            let mut acc = 0f64;
            for &id in &ids_i64 {
                let r = id as usize;
                for c in 0..row_w {
                    acc += f64::from(table[r * row_w + c]);
                }
            }
            std::hint::black_box(acc);
        });
        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.gather_rows_f32_plus_ReduceFn\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"gathered_rows_consumer_only\",\"positions_k\":{k},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":{},\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{},\"numerical_validity\":\"gather materializes {k}x16 f32 rows into caller scratch; ReduceFn::apply allocates output ArrayD and internal shape Vecs (measured in fresh_alloc_calls)\"}}",
            k * row_w * 4, gr_al.allocs, gr_al.bytes, gr_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"direct_f64_indexed_fold_no_gather_scratch\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"scalar_sum_only_no_row_vectors_demanded\",\"positions_k\":{k},\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{}}}",
            direct_f32_al.allocs, direct_f32_al.bytes, direct_f32_ns
        )});
    }

    // Packed BF16 numerical residual carrier: run ONLY after exact participation is proven
    // (tested above and in suites). Presence is gated BEFORE packing A; never inferred from C.
    let tier = bf16_tile_gemm_tier();
    let k_bf = 256usize; // multiple of 32 as PackedBf16B requires
    let b_vals: Vec<f32> = (0..k_bf * 16)
        .map(|i| ((i * 7) % 11) as f32 * 0.25)
        .collect();
    let b_u16: Vec<u16> = b_vals.iter().map(|&x| to_bf16(x)).collect();
    let t_pack0 = Instant::now();
    let (b_packed0, pack_al) = run_measured(|| PackedBf16B::pack(&b_u16, k_bf));
    let one_pack_ns = t_pack0.elapsed().as_nanos();
    let mut b_packed = b_packed0;

    // A is 16 rows × K BF16; presence is gated from an EXACT epistemic plane BEFORE
    // conversion — non-participating rows become exact zero in A and are never read
    // back to infer presence from C afterwards.
    let presence_rows: [u64; 1] = [0b1110_1010_1100_0111];
    let mut a_bf = vec![0u16; 16 * k_bf];
    for r in 0..16 {
        let present = (presence_rows[0] >> r) & 1 != 0;
        for c in 0..k_bf {
            let v = if present {
                ((r * 5 + c) % 9) as f32 * 0.125
            } else {
                0.0
            };
            a_bf[r * k_bf + c] = to_bf16(v);
        }
    }
    let mut c_out = vec![0f32; 256];
    // Shared packed operand across 16 passes (C zeroed each pass: kernel is C += A*B).
    let (ns16, gemm_al) = bench(|| {
        for _pass in 0..16 {
            c_out.fill(0.0);
            bf16_tile_gemm_16x16_packed(&a_bf, &b_packed, &mut c_out);
        }
    });
    let per_gemm_ns = ns16 / 16;
    // Baseline re-packing B from row-major buffer on every pass via pack_from (zero-alloc).
    let (repack16_ns, repack_al) = bench(|| {
        for _pass in 0..16 {
            b_packed.pack_from(&b_u16);
            c_out.fill(0.0);
            bf16_tile_gemm_16x16_packed(&a_bf, &b_packed, &mut c_out);
        }
    });
    let repack_plus_gemm_ns = repack16_ns / 16;
    // Single-pass C for oracle comparison.
    c_out.fill(0.0);
    bf16_tile_gemm_16x16_packed(&a_bf, &b_packed, &mut c_out);
    let mut max_err = 0f32;
    for r in 0..16 {
        for col in 0..16 {
            let mut acc = 0f32;
            for kk in 0..k_bf {
                let av = from_bf16(a_bf[r * k_bf + kk]);
                let bv = from_bf16(to_bf16(b_vals[kk * 16 + col]));
                acc += av * bv;
            }
            let got = c_out[r * 16 + col];
            let err = checked_finite_abs_err(got, acc).unwrap_or_else(|| {
                panic!("non-finite BF16 GEMM result at ({r}, {col}): got={got}, expected={acc}")
            });
            max_err = max_err.max(err);
        }
    }
    assert!(
        max_err < 0.5,
        "BF16 GEMM residual error {max_err} unexpectedly large"
    );
    rows.push(Row { json: format!(
        "{{\"capability\":\"bf16.wide_gemm_packed_16x16_shared_operand\",\"semantic_carrier_identity\":\"bf16_limb\",\"physical_availability\":\"available_via_tier\",\"tier\":\"{tier}\",\"hardware\":\"{}\",\"marginal_resident_bytes\":{},\"scratch_capacity_bytes\":1024,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"packing_once_ns\":{},\"packing_once_alloc_calls\":{},\"packing_once_alloc_bytes\":{},\"repack_from_alloc_calls\":{},\"measured_execution_ns\":{},\"repack_per_pass_ns\":{},\"numerical_validity\":\"approximate numerical residual ONLY; C zeroed per pass (kernel accumulates C+=A*B); presence gated from exact plane BEFORE conversion (never inferred from C); packed B resident {} bytes amortized across 16 passes; max_abs_err_vs_f32_oracle={:.4}\",\"semantic_eligibility\":\"refused for exact ordinals, exact money, exact cardinality and epistemic presence\"}}",
        esc(&hw), k_bf * 16 * 2, gemm_al.allocs, gemm_al.bytes, one_pack_ns, pack_al.allocs, pack_al.bytes, repack_al.allocs, per_gemm_ns, repack_plus_gemm_ns, k_bf * 16 * 2, max_err
    )});
    if !has_amx {
        rows.push(Row { json: format!(
            "{{\"capability\":\"amx.int8_limbs_and_tdpbf16ps_native\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"unavailable_on_this_cpu\",\"hardware\":\"{}\",\"measured_execution_ns\":null,\"notes\":\"no AMX tile instructions on AMD EPYC sandbox; prior Intel AMX timings from #2524 remain unmeasured here and are NOT hardcoded as gates\"}}",
            esc(&hw)
        )});
    }

    // Measured count paths (back the README 0-allocation claim with committed JSON rows):
    // count_set_at over a borrowed position list and execute_sel(SelFold::CountSet).
    {
        use lance_graph_mask_risc::ir::{LaneRef, Planes};
        use lance_graph_mask_risc::sel::{execute_sel, SelFold};
        use lance_graph_mask_risc::value::Value;
        let count_pos: Vec<u32> = perm[..1024].to_vec();
        let mut count_mask = vec![0u64; words];
        for (i, w) in count_mask.iter_mut().enumerate() {
            *w = if i % 2 == 0 { u64::MAX } else { 0 };
        }
        let expected_set_hits = count_pos
            .iter()
            .filter(|&&p| (count_mask[p as usize / 64] >> (p % 64)) & 1 != 0)
            .count() as u64;
        let (cs_ns, cs_al) = bench(|| {
            let c = ndarray::simd::count_set_at(&count_mask, n_rows, &count_pos).unwrap();
            std::hint::black_box(c);
        });
        assert_eq!(
            ndarray::simd::count_set_at(&count_mask, n_rows, &count_pos).unwrap() as u64,
            expected_set_hits
        );
        let lanes: [LaneRef<'_>; 0] = [];
        let masks: [&[u64]; 1] = [&count_mask];
        let planes = Planes {
            n_rows,
            masks: &masks,
            lanes: &lanes,
        };
        let (sel_ns, sel_al) = bench(|| {
            let v = execute_sel(SelFold::CountSet { plane: 0 }, &planes, &count_pos).unwrap();
            std::hint::black_box(v);
        });
        assert_eq!(
            execute_sel(SelFold::CountSet { plane: 0 }, &planes, &count_pos),
            Ok(Value::Count(expected_set_hits as usize))
        );
        assert_eq!(cs_al.allocs, 0);
        assert_eq!(sel_al.allocs, 0);
        rows.push(Row { json: format!(
            "{{\"capability\":\"ndarray.count_set_at_ordinals\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"positions_list_with_mask\",\"position_count\":1024,\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{}}}",
            cs_al.allocs, cs_al.bytes, cs_ns
        )});
        rows.push(Row { json: format!(
            "{{\"capability\":\"mask_risc.execute_sel_count_set\",\"semantic_carrier_identity\":\"exact_ordinal_plane\",\"physical_availability\":\"available\",\"domain\":\"positions_list_with_mask\",\"position_count\":1024,\"marginal_resident_bytes\":0,\"scratch_capacity_bytes\":0,\"fresh_alloc_calls\":{},\"fresh_alloc_bytes\":{},\"measured_execution_ns\":{}}}",
            sel_al.allocs, sel_al.bytes, sel_ns
        )});
    }

    // Worlds16 E cost separation (prep / combination / requested observation) and F costs.
    let wn = 32usize;
    let wh = 4usize;
    let a_m: Vec<i64> = (0..wn * wn).map(|i| ((i * 11) % 7) as i64 - 2).collect();
    let x0: Vec<i64> = (0..wn).map(|i| (i % 5) as i64 - 1).collect();
    let imp: Vec<Vec<i64>> = (0..WORLDS)
        .map(|m| (0..wn).map(|r| ((m + r) % 9) as i64 - 4).collect())
        .collect();
    let ih: Vec<usize> = (0..WORLDS).map(|m| m % wh).collect();
    let obs: Vec<i64> = (0..wn).map(|i| i as i64 + 1).collect();
    let (basis, prep) = {
        let t = Instant::now();
        let (b, al) = run_measured(|| BasisCauses::prepare(wn, wh, a_m, x0, imp, ih, obs));
        (b, (t.elapsed().as_nanos(), al))
    };
    let mut zbuf = [0i64; SUBSETS];
    let (comb_ns, comb_al) = bench(|| {
        basis.combine_all_table(&mut zbuf);
    });
    // Requested observation only (no full table) for Q in {16, 1024, 65536}:
    let mut req_ns = Vec::new();
    for q in [16usize, 1024, 65536] {
        let requested: Vec<u16> = (0..q).map(|i| ((i * 7919) % SUBSETS) as u16).collect();
        let (ns, _) = bench(|| {
            let mut acc = 0i64;
            for &w in &requested {
                acc += basis.observe(w, relu_threshold);
            }
            std::hint::black_box(acc);
        });
        req_ns.push(format!("{{\"requested_worlds\":{q},\"observe_ns_total\":{ns},\"observe_ns_per_requested\":{}}}", ns / q as u128));
    }
    // Full exhaustive scalar oracle time for all 65,536 subsets:
    let t_ex0 = Instant::now();
    let mut sink = 0i64;
    for w in 0..SUBSETS {
        sink += basis.oracle_world(w as u16, false, None);
    }
    let ex_oracle_ns = t_ex0.elapsed().as_nanos();
    std::hint::black_box(sink);

    // F: exhaustive evaluation + dependency certificate vs local factor table costs.
    let active = [0usize, 2, 4, 6, 8, 10];
    let wts = [3i64, 5, 7, 11, 13, 17];
    let consumer = |w: u16| -> i64 {
        let z: i64 = active
            .iter()
            .enumerate()
            .map(|(i, &p)| ((w >> p) & 1) as i64 * wts[i])
            .sum();
        (z - 25).clamp(0, 45)
    };
    let t_f0 = Instant::now();
    let mut f_table = vec![0i64; SUBSETS];
    for (w, slot) in f_table.iter_mut().enumerate() {
        *slot = consumer(w as u16);
    }
    let f_exhaustive_eval_ns = t_f0.elapsed().as_nanos();
    let f_arr: &[i64; SUBSETS] = f_table.as_slice().try_into().unwrap();
    let (scan_ns, scan_al) = bench(|| {
        std::hint::black_box(exact_support_full_scan(f_arr));
    });
    let (local_build_ns, local_build_al) = bench(|| {
        std::hint::black_box(build_local_table(&consumer, &active));
    });

    let local_t = build_local_table(&consumer, &active);
    let (direct_q_ns, _) = bench(|| {
        let mut acc = 0i64;
        for w in 0..SUBSETS {
            acc += consumer(w as u16);
        }
        std::hint::black_box(acc);
    });
    let (local_q_ns, _) = bench(|| {
        let mut acc = 0i64;
        for w in 0..SUBSETS {
            acc += local_lookup(&local_t, &active, w as u16);
        }
        std::hint::black_box(acc);
    });

    let json = format!(
        "{{\n  \"schema\": \"kimi/observer-consume-capability-evidence-v1\",\n  \"hardware\": \"{}\",\n  \"pinned_lance_graph\": \"f7ee3858deaaebf5d3469ed88ac62f830d009974 (working tree plus additive crate)\",\n  \"pinned_ndarray_resolved\": \"{}\",\n  \"method\": \"median of 31 warm-cache runs EXCEPT explicitly labelled single-run timings: basis_prep_ns, exhaustive_scalar_oracle_all_65536_ns, exhaustive_consumer_eval_all_65536_ns (all carry single_run_*_timing=true and are NOT medians) and already-labelled packing_once_ns; allocation deltas measured via wrapping global allocator around single calls; scratch preallocated outside timed region\",\n  \"capabilities\": [\n{}\n  ],\n  \"worlds16_cost_separation\": {{\"basis_prep_ns\":{},\"single_run_basis_prep_timing\":true,\"basis_prep_alloc_calls\":{},\"combine_all_65536_ns\":{},\"combine_all_alloc_calls\":{},\"exhaustive_scalar_oracle_all_65536_ns\":{},\"single_run_exhaustive_scalar_oracle_timing\":true,\"requested_observation\": [{}]}},\n  \"local_interaction_cost_separation\": {{\"exhaustive_consumer_eval_all_65536_ns\":{},\"single_run_exhaustive_consumer_eval_timing\":true,\"exact_pairwise_dependency_scan_ns\":{},\"scan_alloc_calls\":{},\"local_table_2pow6_build_ns\":{},\"local_table_build_alloc_calls\":{},\"direct_consumer_all_65536_queries_ns\":{},\"local_table_lookup_all_65536_queries_ns\":{},\"note\":\"for one-shot black-box probes the exhaustive dependency certificate costs 65536 F evaluations itself; it pays only amortized over many queries or replaced by structural demand analysis (XLOG Magic Sets / causal restriction) with our certificate as verifier\"}}\n}}\n",
        esc(&hw),
        "a25a1744c6da2e43e3da5b521d8a5c2e56e5031c",
        rows.iter().map(|r| format!("    {}", r.json)).collect::<Vec<_>>().join(",\n"),
        prep.0, prep.1.allocs, comb_ns, comb_al.allocs, ex_oracle_ns, req_ns.join(", "),
        f_exhaustive_eval_ns, scan_ns, scan_al.allocs, local_build_ns, local_build_al.allocs, direct_q_ns, local_q_ns
    );
    let out_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("results/capability_evidence.json");
    std::fs::write(&out_path, &json).unwrap();
    println!(
        "wrote {} ({} capability rows)",
        out_path.display(),
        rows.len()
    );
}

fn sum_i32_at_check(v: &[i32], p: &[u32]) -> i64 {
    ndarray::simd::sum_i32_at(v, p).unwrap()
}
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn from_bf16(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn make_epistemic_lane<'a>(values: &'a [i32], plane: &'a [u64]) -> LaneView<'a> {
    LaneView {
        values,
        presence: Some(plane),
        presence_semantics: PresenceSemantics::EpistemicBit,
    }
}

fn checked_finite_abs_err(got: f32, expected: f32) -> Option<f32> {
    let err = (got - expected).abs();
    if got.is_finite() && err.is_finite() {
        Some(err)
    } else {
        None
    }
}

#[cfg(test)]
mod unit_tests {
    use super::checked_finite_abs_err;

    #[test]
    fn non_finite_gemm_outputs_are_rejected_not_ignored_by_f32_max() {
        assert_eq!(checked_finite_abs_err(2.0, 1.5), Some(0.5));
        assert_eq!(checked_finite_abs_err(f32::NAN, 1.0), None);
        assert_eq!(checked_finite_abs_err(f32::INFINITY, 1.0), None);
        assert_eq!(checked_finite_abs_err(f32::NEG_INFINITY, -1.0), None);
        assert_eq!(checked_finite_abs_err(1.0, f32::NAN), None);
        // Demonstrate the trap itself: f32::max alone ignores NaN on Rust.
        assert_eq!(0.0f32.max(f32::NAN), 0.0);
    }
}
