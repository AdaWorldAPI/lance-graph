// Witnesses for ECHOLOT numerical kernels (reference oracles + negative controls).

use ndarray::hpc::codec8::*;
use ndarray::hpc::codec9::*;
use ndarray::hpc::fpu9::*;
use observer_consume_lab::echolot::stream::*;

fn approx(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a}, expected {b}, tol {tol}, diff {}",
        (a - b).abs()
    );
}

fn reference_effect(logits: &[f64], values: &[f64], v_len: usize) -> Vec<f64> {
    let mut w = vec![0.0; logits.len()];
    softmax_oracle(logits, &mut w);
    let mut out = vec![0.0; v_len];
    for (i, &wi) in w.iter().enumerate() {
        for d in 0..v_len {
            out[d] += wi * values[i * v_len + d];
        }
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        // `f64::max` would drop a NaN.
        .inspect(|d| assert!(d.is_finite(), "{a:?} vs {b:?}"))
        .fold(0.0, f64::max)
}

// ============================================================================
// Section 6 — Streaming (m, Z, N) attention and carrier admission
// ============================================================================

#[test]
fn stream_online_matches_oracle_bag_ordinals_and_zero_alloc_contract() {
    // Row-major value table: 12 rows x 4 value dims.
    let v_len = 4;
    let n_rows = 12;
    let values: Vec<f64> = (0..(n_rows * v_len))
        .map(|k| ((k * 37 % 41) as f64 - 20.0) * 0.13)
        .collect();
    let scores: Vec<f64> = (0..n_rows).map(|p| (p as f64 * 0.9).sin() * 3.0).collect();
    // Bag positions with REPEATED ordinal 5 (multiplicity = addressing).
    let positions: Vec<u32> = vec![5, 2, 5, 9, 0, 7];
    let mut buf = vec![0.0; v_len];
    let mut st = OnlineState::new(&mut buf);
    let mut calls = 0u64;
    let sc = fold_positions(&positions, n_rows, &values, v_len, &mut st, |p| {
        // Factorized logit on read (score + bias lane), never materialized.
        scores[p as usize] + 0.25
    })
    .unwrap();
    calls += sc;
    assert_eq!(calls, positions.len() as u64);
    assert_eq!(st.count, 6);
    let mut got = vec![0.0; v_len];
    st.write_effect(&mut got).unwrap();
    let oracle_logits: Vec<f64> = positions
        .iter()
        .map(|&p| scores[p as usize] + 0.25)
        .collect();
    let oracle_vals: Vec<f64> = positions
        .iter()
        .flat_map(|&p| values[p as usize * v_len..(p as usize + 1) * v_len].to_vec())
        .collect();
    let want = reference_effect(&oracle_logits, &oracle_vals, v_len);
    assert!(
        max_abs_diff(&got, &want) < 1e-12,
        "bag ordinal online vs oracle diff {}",
        max_abs_diff(&got, &want)
    );

    // State size and resident footprint independent of sequence length L.
    assert!(std::mem::size_of::<OnlineState<'_>>() < 64);

    // Empty participation -> typed error and finite zeros (never NaN / uniform).
    let mut empty_buf = vec![1.0; v_len];
    let empty_st = OnlineState::new(&mut empty_buf);
    let mut out_e = vec![99.0; v_len];
    assert_eq!(
        empty_st.write_effect(&mut out_e),
        Err(StreamRefusal::EmptyParticipation)
    );
    assert!(out_e.iter().all(|&x| x == 0.0));

    // Block merge & reduction order: 4 blocks merged vs sequential vs oracle,
    // tolerance-based (not bitwise); reorder changes result by <= 1e-13.
    let all_pos: Vec<u32> = (0..12).collect();
    let mut seq_buf = vec![0.0; v_len];
    let mut seq = OnlineState::new(&mut seq_buf);
    fold_positions(&all_pos, n_rows, &values, v_len, &mut seq, |p| {
        scores[p as usize]
    })
    .unwrap();
    let mut merged_buf = vec![0.0; v_len];
    let mut merged = OnlineState::new(&mut merged_buf);
    for chunk in all_pos.chunks(3) {
        let mut part_buf = vec![0.0; v_len];
        let mut part = OnlineState::new(&mut part_buf);
        fold_positions(chunk, n_rows, &values, v_len, &mut part, |p| {
            scores[p as usize]
        })
        .unwrap();
        merged.merge(&part).unwrap();
    }
    let mut o1 = vec![0.0; v_len];
    let mut o2 = vec![0.0; v_len];
    seq.write_effect(&mut o1).unwrap();
    merged.write_effect(&mut o2).unwrap();
    assert!(max_abs_diff(&o1, &o2) < 1e-13);

    let rev_pos: Vec<u32> = (0..12).rev().collect();
    let mut rev_buf = vec![0.0; v_len];
    let mut rev = OnlineState::new(&mut rev_buf);
    fold_positions(&rev_pos, n_rows, &values, v_len, &mut rev, |p| {
        scores[p as usize]
    })
    .unwrap();
    let mut o_rev = vec![0.0; v_len];
    rev.write_effect(&mut o_rev).unwrap();
    assert!(max_abs_diff(&o1, &o_rev) < 1e-13 && max_abs_diff(&o1, &o_rev) >= 0.0);
}

#[test]
fn stream_homogeneous_and_shift_invariance_and_changing_query_boundary() {
    let logits = [0.4, 1.7, -0.3, 2.2, 0.9];
    let vals = [0.5, -1.2, 3.1, 0.4, -0.7, 0.2, 1.1, -2.3, 0.8, 0.6];
    let v_len = 2;
    let mut b1 = [0.0; 2];
    let mut s1 = OnlineState::new(&mut b1);
    for i in 0..5 {
        s1.push(logits[i], &vals[i * v_len..(i + 1) * v_len])
            .unwrap();
    }
    // Homogeneous v_extended = (v, 1): extra component equals Z/Z = 1.
    let mut b2 = [0.0; 3];
    let mut s2 = OnlineState::new(&mut b2);
    for i in 0..5 {
        let ve = [vals[2 * i], vals[2 * i + 1], 1.0];
        s2.push(logits[i], &ve).unwrap();
    }
    approx(s1.z, s2.z, 1e-14, "homogeneous Z matches");
    let mut out_h = [0.0; 3];
    s2.write_effect(&mut out_h).unwrap();
    approx(out_h[2], 1.0, 1e-14, "homogeneous effect coordinate = 1");

    // Query shift s + c*1 leaves output invariant and Z unchanged, m shifted.
    let mut bs = [0.0; 2];
    let mut shifted = OnlineState::new(&mut bs);
    for i in 0..5 {
        shifted
            .push(logits[i] + 137.25, &vals[i * v_len..(i + 1) * v_len])
            .unwrap();
    }
    approx(shifted.m - s1.m, 137.25, 1e-12, "m shifts by c");
    approx(shifted.z, s1.z, 1e-12, "Z invariant under common shift");
    let mut out_s = [0.0; 2];
    shifted.write_effect(&mut out_s).unwrap();
    let mut out_orig = [0.0; 2];
    s1.write_effect(&mut out_orig).unwrap();
    assert!(max_abs_diff(&out_orig, &out_s) < 1e-13);

    // Changing query: state computed for query A does NOT close for query B.
    // Query A scores above; query B reverses preference.
    let logits_b: Vec<f64> = logits.iter().map(|s| -1.5 * s).collect();
    let mut bq = [0.0; 2];
    let mut state_q = OnlineState::new(&mut bq);
    fold_positions(&[0, 1, 2, 3, 4], 5, &vals, 2, &mut state_q, |p| {
        logits[p as usize]
    })
    .unwrap();
    let mut out_qa = [0.0; 2];
    state_q.write_effect(&mut out_qa).unwrap();
    let want_qb = reference_effect(&logits_b, &vals, 2);
    assert!(
        max_abs_diff(&out_qa, &want_qb) > 0.2,
        "changing-query state provably not closed for new query"
    );
}

#[test]
fn stream_withdrawal_nonmax_max_cancellation_and_reanchor() {
    let logits = [0.0, -1.0, -2.0, -3.0, -0.5];
    let vals = [
        1.0, 0.2, -0.4, 2.1, 0.7, -1.3, 3.0, 0.5, -2.2, 1.1, 0.4, 2.8, -1.0, 0.3,
    ];
    let v_len = 2;

    // (1) Non-max withdrawal at unchanged reference m: exact and keeps tight m.
    let mut b = [0.0; 2];
    let mut st = OnlineState::new(&mut b);
    for (i, &s) in logits.iter().enumerate() {
        st.push(s, &vals[2 * i..2 * i + 2]).unwrap();
    }
    st.withdraw_at_reference(logits[1], &vals[2..4]).unwrap();
    let mut out_w = [0.0; 2];
    st.write_effect(&mut out_w).unwrap();
    let rest_idx = [0usize, 2, 3, 4];
    let rest_logits: Vec<f64> = rest_idx.iter().map(|&i| logits[i]).collect();
    let rest_vals: Vec<f64> = rest_idx
        .iter()
        .flat_map(|&i| vals[2 * i..2 * i + 2].to_vec())
        .collect();
    let want_w = reference_effect(&rest_logits, &rest_vals, v_len);
    approx(st.m, 0.0, 1e-15, "non-max removal keeps true max m");
    assert!(
        max_abs_diff(&out_w, &want_w) < 1e-13,
        "non-max withdrawal exact, err {}",
        max_abs_diff(&out_w, &want_w)
    );

    // (2) Non-dominant MAX removal: N'/Z' at stale reference m still equals the
    // fresh softmax ratio, even though state.m is a stale upper bound; later
    // pushes still stay consistent (rescaling handles larger future logits).
    let mut b2 = [0.0; 2];
    let mut st2 = OnlineState::new(&mut b2);
    for (i, &s) in logits.iter().enumerate() {
        st2.push(s, &vals[2 * i..2 * i + 2]).unwrap();
    }
    st2.withdraw_at_reference(0.0, &vals[0..2]).unwrap();
    assert_eq!(st2.m, 0.0, "m is stale upper bound after max removal");
    let mut out_m = [0.0; 2];
    st2.write_effect(&mut out_m).unwrap();
    let rest_idx2 = [1usize, 2, 3, 4];
    let rest_logits2: Vec<f64> = rest_idx2.iter().map(|&i| logits[i]).collect();
    let rest_vals2: Vec<f64> = rest_idx2
        .iter()
        .flat_map(|&i| vals[2 * i..2 * i + 2].to_vec())
        .collect();
    let want_m = reference_effect(&rest_logits2, &rest_vals2, v_len);
    assert!(
        max_abs_diff(&out_m, &want_m) < 1e-13,
        "stale reference ratio still exact: {}",
        max_abs_diff(&out_m, &want_m)
    );
    st2.push(0.7, &[0.1, 0.9]).unwrap();
    st2.write_effect(&mut out_m).unwrap();
    let mut logits_after = rest_logits2.clone();
    logits_after.push(0.7);
    let mut vals_after = rest_vals2.clone();
    vals_after.extend_from_slice(&[0.1, 0.9]);
    let want_after = reference_effect(&logits_after, &vals_after, v_len);
    assert!(
        max_abs_diff(&out_m, &want_after) < 1e-13,
        "subsequent push after stale-m stays exact"
    );

    // (3) Dominant max removal: Z_old rounds to exactly 1.0 so raw subtraction
    // gives 0.0 (catastrophic cancellation). Kernel refuses and stays intact,
    // and re-anchoring replay over surviving ordinals recovers exact state.
    let dom_logits = [0.0, -40.0, -41.0, -42.0];
    let dom_vals: Vec<f64> = (0..8).map(|k| 0.3 * k as f64 - 0.7).collect();
    let mut zb: [f64; 2] = [0.0; 2];
    let mut dom = OnlineState::new(&mut zb);
    for (i, &s) in dom_logits.iter().enumerate() {
        dom.push(s, &dom_vals[2 * i..2 * i + 2]).unwrap();
    }
    let z_before = dom.z;
    assert_eq!(z_before, 1.0, "exp(-40) below f64 eps -> Z_old == 1.0");
    assert_eq!(
        z_before - 1.0,
        0.0,
        "raw Z - w_max collapses to exactly zero"
    );
    assert_eq!(
        dom.withdraw_at_reference(0.0, &dom_vals[0..2]),
        Err(StreamRefusal::WithdrawalNeedsReanchor)
    );
    assert_eq!(dom.z, z_before, "refusal is atomic: state unchanged");
    // Re-anchor pass over surviving ordinals [1,2,3] recomputes logits on read.
    let mut rb = [0.0; 2];
    let mut reanchored = OnlineState::new(&mut rb);
    fold_positions(&[1u32, 2, 3], 4, &dom_vals, 2, &mut reanchored, |p| {
        dom_logits[p as usize]
    })
    .unwrap();
    let mut out_re = [0.0; 2];
    reanchored.write_effect(&mut out_re).unwrap();
    let want_re = reference_effect(&dom_logits[1..], &dom_vals[2..], 2);
    assert!(max_abs_diff(&out_re, &want_re) < 1e-14);

    // (4) Intermediate cancellation (gap 18): subtraction succeeds past guard
    // but loses precision (~1e-8 error vs 1e-14 non-max) — measured tradeoff.
    let gap_logits = [0.0, -18.0, -18.5];
    let mut gb = [0.0; 2];
    let mut gst = OnlineState::new(&mut gb);
    for (i, &s) in gap_logits.iter().enumerate() {
        gst.push(s, &dom_vals[2 * i..2 * i + 2]).unwrap();
    }
    gst.withdraw_at_reference(0.0, &dom_vals[0..2]).unwrap();
    let mut out_g = [0.0; 2];
    gst.write_effect(&mut out_g).unwrap();
    let want_g = reference_effect(&gap_logits[1..], &dom_vals[2..6], 2);
    let err_gap = max_abs_diff(&out_g, &want_g);
    println!("WITHDRAWAL gap18 output error = {err_gap:.3e}");
    assert!(
        err_gap > 1e-11 && err_gap < 1e-4,
        "intermediate cancellation error {err_gap}"
    );

    // (5) Stale Z loses mass equal to withdrawn mass (XLOG req 2 check).
    let full_logits = [0.5, 1.2, -0.4, 2.0];
    let mut w_full = [0.0; 4];
    softmax_oracle(&full_logits, &mut w_full);
    let kept = [0usize, 2, 3]; // drop index 1
    let stale_mass: f64 = kept.iter().map(|&i| w_full[i]).sum();
    approx(
        stale_mass,
        1.0 - w_full[1],
        1e-14,
        "stale denominator loses dropped mass",
    );
    assert!(1.0 - stale_mass > 0.1);
}

#[test]
fn stream_nonfinite_underflow_signed_zero_and_carrier_semantics() {
    let mut b = [0.0; 2];
    let mut st = OnlineState::new(&mut b);
    assert_eq!(
        st.push(f64::NAN, &[1.0, 2.0]),
        Err(StreamRefusal::NonFiniteLogit { ordinal: u32::MAX })
    );
    assert_eq!(
        st.push(f64::INFINITY, &[1.0, 2.0]),
        Err(StreamRefusal::NonFiniteLogit { ordinal: u32::MAX })
    );
    assert_eq!(
        st.push(1.0, &[1.0, f64::NAN]),
        Err(StreamRefusal::NonFiniteValue { ordinal: u32::MAX })
    );
    assert_eq!(
        st.count, 0,
        "refused pushes do not advance participation count"
    );

    // Extreme negative logit gap underflows harmlessly to weight 0, output = max item.
    st.push(0.0, &[3.0, -4.0]).unwrap();
    st.push(-1000.0, &[99.0, 99.0]).unwrap();
    let mut out = [0.0; 2];
    st.write_effect(&mut out).unwrap();
    approx(out[0], 3.0, 1e-14, "gap 1000 dominated by max");
    approx(out[1], -4.0, 1e-14, "gap 1000 value");

    // Signed zero value does NOT mean absent: two zero-valued participants
    // contribute count=2 and positive Z.
    let mut bz = [0.0; 2];
    let mut zst = OnlineState::new(&mut bz);
    zst.push(0.1, &[-0.0, 0.0]).unwrap();
    zst.push(0.2, &[0.0, -0.0]).unwrap();
    assert_eq!(zst.count, 2);
    assert!(zst.z > 0.0);

    // Codec9 contracts: never_touched (M=0,P=0) vs touched +0 (M=0,P=1) vs
    // negative lane polarity bit (`presence()` is polarity P, NOT touchedness!).
    let rt = Codec9Runtime::<TiesEven>::new(1.0 / 128.0).unwrap();
    let never = EpiLane9::NEVER_TOUCHED;
    assert!(never.never_touched());
    assert!(rt.decode(never).is_nan());
    let pos_zero = rt.encode_touched(0.0).unwrap();
    let neg_val = rt.encode_touched(-1.0).unwrap();
    assert!(!pos_zero.never_touched() && rt.decode(pos_zero) == 0.0);
    assert!(neg_val.magnitude() > 0);
    assert!(
        !neg_val.presence(),
        "negative Codec9 value has polarity P=0"
    );
    assert!(
        !neg_val.never_touched(),
        "negative value is still epistemically touched"
    );

    // FPU9 K9P9 finite uniform grid step 1/128 and canonical zero vs NaN code.
    approx(
        K9P9::from_f64(1.0, Saturation::Finite).to_f64(),
        1.0,
        1e-15,
        "K9P9 exact 1.0",
    );
    approx(
        K9P9::from_f64(0.5 / 128.0, Saturation::Finite).to_f64(),
        0.0,
        1e-15,
        "K9P9 round half grid",
    );
    assert!(K9P9::from_f64(0.0, Saturation::Finite).is_zero());
    assert!(!K9P9::ZERO.is_nan());
    assert!(K9P9::from_f64(f64::NAN, Saturation::Finite).is_nan());
}

#[test]
fn stream_top_k_pruning_l1_identity_and_exact_structural_exclusion() {
    let logits: Vec<f64> = (0..32).map(|i| (i as f64 * 0.37).sin() * 4.0).collect();
    let mut w_pruned = vec![0.0; 32];
    let mut exact = vec![0.0; 32];
    let mut keep = vec![0usize; 8];
    let (l1, dropped) = prune_top_k_l1(&logits, 8, &mut keep, &mut w_pruned, &mut exact);
    assert!(
        (l1 - 2.0 * dropped).abs() < 1e-12,
        "L1 = 2*dropped_mass identity: l1={l1} dropped={dropped}"
    );
    // Independent direct L1 from renormalizing oracle top-k set in test.
    softmax_oracle(&logits, &mut exact);
    let mut top8: Vec<usize> = (0..32).collect();
    top8.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    top8.truncate(8);
    let mass: f64 = top8.iter().map(|&i| exact[i]).sum();
    let mut ref_w = vec![0.0; 32];
    for &i in &top8 {
        ref_w[i] = exact[i] / mass;
    }
    let direct_l1: f64 = ref_w
        .iter()
        .zip(w_pruned.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        direct_l1 < 1e-14,
        "pruned weights match direct top-k renormalization: {direct_l1}"
    );

    // Exact structural exclusion: removing an ordinal from positions yields
    // EXACT subset fold vs oracle over surviving ordinals (0 approximation budget).
    let n_rows = 32;
    let vals: Vec<f64> = (0..64)
        .map(|k| ((k * 13 % 19) as f64 - 9.0) * 0.2)
        .collect();
    let positions: Vec<u32> = (0..32u32).filter(|&p| p % 3 == 0).collect();
    let mut b = [0.0; 2];
    let mut st = OnlineState::new(&mut b);
    fold_positions(&positions, n_rows, &vals, 2, &mut st, |p| {
        logits[p as usize]
    })
    .unwrap();
    let mut out = [0.0; 2];
    st.write_effect(&mut out).unwrap();
    let ol: Vec<f64> = positions.iter().map(|&p| logits[p as usize]).collect();
    let ov: Vec<f64> = positions
        .iter()
        .flat_map(|&p| vals[2 * p as usize..2 * p as usize + 2].to_vec())
        .collect();
    assert!(max_abs_diff(&out, &reference_effect(&ol, &ov, 2)) < 1e-13);

    // Zero top-K budget with non-empty logits must not underflow `k_eff - 1`;
    // explicit empty-selection pair (1.0, 1.0) and zeroed weights.
    let mut keep0 = [0usize; 1];
    let mut w0 = [7.0f64; 32];
    let mut ex0 = [0.0f64; 32];
    let (l1_0, drop_0) = prune_top_k_l1(&logits, 0, &mut keep0, &mut w0, &mut ex0);
    assert_eq!((l1_0, drop_0), (1.0, 1.0));
    assert!(w0.iter().all(|&x| x == 0.0));
}

#[test]
fn stream_carrier_admission_budgets_saturation_and_cancellation_kappa() {
    let n_rows = 16usize;
    let v_len = 4usize;
    let logits: Vec<f64> = (0..n_rows).map(|i| (i as f64 * 0.21).sin() * 1.2).collect();
    let positions: Vec<u32> = (0..n_rows as u32).collect();

    // Smooth same-sign values (cancellation condition number kappa ~ 1).
    let smooth: Vec<f64> = (0..(n_rows * v_len))
        .map(|k| 1.0 + 0.05 * ((k * 7 % 11) as f64 - 5.0))
        .collect();
    // Cancellation-heavy values: alternating +- around small net numerator.
    let cancel: Vec<f64> = (0..(n_rows * v_len))
        .map(|k| {
            if (k / v_len).is_multiple_of(2) {
                1.0 + 0.02 * (k % 3) as f64
            } else {
                -1.0 + 0.02 * (k % 3) as f64
            }
        })
        .collect();

    let run_with = |vals: &[f64],
                    carrier: ValueCarrier,
                    codec: Option<&Codec9Runtime<TiesEven>>|
     -> (Vec<f64>, u64) {
        let mut qb = vec![0.0; v_len];
        let mut nb = vec![0.0; v_len];
        let mut st = OnlineState::new(&mut nb);
        let sat = fold_positions_carrier(
            &positions,
            n_rows,
            vals,
            v_len,
            carrier,
            &mut qb,
            codec,
            &mut st,
            |p| logits[p as usize],
        )
        .unwrap();
        let mut out = vec![0.0; v_len];
        st.write_effect(&mut out).unwrap();
        (out, sat)
    };

    let (out_s_exact, _) = run_with(&smooth, ValueCarrier::F64Exact, None);
    let (out_s_bf16, _) = run_with(&smooth, ValueCarrier::Bf16, None);
    let (out_s_k9, _) = run_with(&smooth, ValueCarrier::Fpu9K9P9, None);
    let rt = Codec9Runtime::<TiesEven>::new(1.0 / 128.0).unwrap();
    let (out_s_c9, sat_c9) = run_with(
        &smooth,
        ValueCarrier::Codec9 { scale: 1.0 / 128.0 },
        Some(&rt),
    );
    assert_eq!(
        sat_c9, 0,
        "smooth values in [-1,1] do not saturate Codec9 1/128"
    );
    assert!(max_abs_diff(&out_s_bf16, &out_s_exact) < 0.01);
    assert!(max_abs_diff(&out_s_k9, &out_s_exact) < 0.01);
    assert!(max_abs_diff(&out_s_c9, &out_s_exact) < 0.01);

    // Cancellation kappa comparison (sum |N_weighted_abs| / |N|).
    let kappa = |vals: &[f64]| -> f64 {
        let mut w = [0.0f64; 16];
        softmax_oracle(&logits, &mut w);
        let mut num_abs = 0.0;
        let mut den_abs = 0.0;
        for d in 0..v_len {
            let mut an = 0.0;
            let mut sn = 0.0;
            for i in 0..n_rows {
                let v = vals[i * v_len + d];
                an += w[i] * v.abs();
                sn += w[i] * v;
            }
            num_abs += an;
            den_abs += sn.abs().max(1e-6);
        }
        num_abs / den_abs
    };
    let ks = kappa(&smooth);
    let kc = kappa(&cancel);
    assert!(kc > 5.0 * ks, "kappa cancel {kc} vs smooth {ks}");

    let (out_c_exact, _) = run_with(&cancel, ValueCarrier::F64Exact, None);
    let (out_c_k9, _) = run_with(&cancel, ValueCarrier::Fpu9K9P9, None);
    let abs_err_c = max_abs_diff(&out_c_k9, &out_c_exact);
    let max_mag_c = out_c_exact.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let rel_err_c = abs_err_c / max_mag_c.max(1e-12);
    println!("CARRIER kappa_smooth={ks:.2} kappa_cancel={kc:.2} abs_err={abs_err_c:.4e} rel_err={rel_err_c:.4e}");
    // Under cancellation: ABSOLUTE budget passes, RELATIVE budget REFUSES.
    assert!(abs_err_c < 0.01, "absolute budget on carrier error");
    assert!(rel_err_c > 0.01, "strict 0.01 relative budget must refuse heavy-cancellation K9P9 values while loose 0.05 admits: rel={rel_err_c}");

    // Codec9 saturation negative control: large outlier values saturate to
    // magnitude 255 rail at scale 1/128, causing large REFUSED error.
    let mut outlier = smooth.clone();
    outlier[..v_len].fill(8.0); // 8 / (1/128) = 1024 >> 255 -> rail
    let (out_o_c9, sat_o) = run_with(
        &outlier,
        ValueCarrier::Codec9 { scale: 1.0 / 128.0 },
        Some(&rt),
    );
    let (out_o_ex, _) = run_with(&outlier, ValueCarrier::F64Exact, None);
    assert!(sat_o >= v_len as u64, "Codec9 rail saturation counted");
    assert!(
        max_abs_diff(&out_o_c9, &out_o_ex) > 0.1,
        "saturated Codec9 violates 0.01 budget -> REFUSED"
    );
}

#[test]
fn stream_two_pass_nonmaterializing_matches_online_and_oracle() {
    let v_len = 4;
    let n_rows = 16;
    let values: Vec<f64> = (0..(n_rows * v_len))
        .map(|k| ((k * 19 % 31) as f64 - 15.0) * 0.1)
        .collect();
    let positions = [4u32, 2, 4, 11, 0, 7, 15, 2];
    let logit = |p: u32| (p as f64 * 0.43).sin() * 2.5 - 0.3;
    let mut online_b = [0.0; 4];
    let mut online = OnlineState::new(&mut online_b);
    fold_positions(&positions, n_rows, &values, v_len, &mut online, logit).unwrap();
    let mut tp_b = [0.0; 4];
    let (m_tp, z_tp, calls) =
        fold_positions_two_pass(&positions, n_rows, &values, v_len, &mut tp_b, logit).unwrap();
    assert_eq!(calls, 2 * positions.len() as u64);
    approx(m_tp, online.m, 1e-14, "two-pass m equals online m");
    approx(z_tp, online.z, 1e-12, "two-pass Z equals online Z");
    let mut o_on = [0.0; 4];
    let mut o_tp = [0.0; 4];
    online.write_effect(&mut o_on).unwrap();
    write_normalized(&tp_b, z_tp, &mut o_tp).unwrap();
    assert!(
        max_abs_diff(&o_on, &o_tp) < 1e-14,
        "online vs two-pass non-materializing output diff {}",
        max_abs_diff(&o_on, &o_tp)
    );
    let mut empty_b = [1.0; 4];
    assert_eq!(
        fold_positions_two_pass(&[], n_rows, &values, v_len, &mut empty_b, logit),
        Err(StreamRefusal::EmptyParticipation)
    );
}
