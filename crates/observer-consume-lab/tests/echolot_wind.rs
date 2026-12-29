// Witnesses for ECHOLOT numerical kernels (reference oracles + negative controls).

use observer_consume_lab::echolot::echolot_c::*;
use observer_consume_lab::echolot::motion::*;
use observer_consume_lab::echolot::wind::*;

fn approx(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a}, expected {b}, tol {tol}, diff {}",
        (a - b).abs()
    );
}

// ============================================================================
// Section 9 — Twelve deterministic synthetic wind fields
// ============================================================================

#[test]
fn wind_12_cases_ground_truth_map_and_determinism() {
    assert_eq!(WindCase::ALL.len(), 12);
    for case in WindCase::ALL {
        let mut f0 = vec![0.0; WIND_W * WIND_H];
        let mut f0_again = vec![0.0; WIND_W * WIND_H];
        generate_frame(case, 7, &mut f0);
        generate_frame(case, 7, &mut f0_again);
        assert!(f0.iter().all(|v| v.is_finite()), "case {case:?} finite");
        assert_eq!(f0, f0_again, "case {case:?} deterministic");

        if matches!(
            case,
            WindCase::UniformTranslation
                | WindCase::RotatingVortex
                | WindCase::ExpandingVortex
                | WindCase::TranslatingAsymmetricCyclone
                | WindCase::LayeredShearFlow
        ) {
            // Ground-truth parcel map transports pattern: F(p', t+1) == F(p, t).
            for y in (6..26).step_by(5) {
                for x in (6..26).step_by(5) {
                    let (u, v) = ground_truth_velocity(case, x as f64, y as f64, 5);
                    let f_next = field_at(case, x as f64 + u, y as f64 + v, 6);
                    let f_now = field_at(case, x as f64, y as f64, 5);
                    approx(
                        f_next,
                        f_now,
                        1e-9,
                        "ground-truth velocity advects pattern exactly",
                    );
                }
            }
        }
    }
}

struct CaseMotionSummary {
    case: WindCase,
    vel_rmse: f64,
    gt_rms: f64,
    residual_ratio: f64,
    fcst_persistence_rmse: f64,
    fcst_global_flow_rmse: f64,
    fcst_local_flow_rmse: f64,
    mv_payload_bytes: usize,
}

fn run_wind_motion_case(case: WindCase) -> CaseMotionSummary {
    let (w, h) = (WIND_W, WIND_H);
    let bs = 4usize;
    let nbf = (w / bs) * (h / bs);
    let mut prev = vec![0.0; w * h];
    let mut curr = vec![0.0; w * h];
    generate_frame(case, 0, &mut prev);
    let mut prev_present = vec![true; w * h];
    let mut curr_present = vec![true; w * h];
    generate_presence(case, 0, &mut prev_present);
    let mut sum_vel_e = 0.0;
    let mut sum_gt_e = 0.0;
    let mut nb_vel = 0usize;
    let mut sum_ratio = 0.0;
    let mut n_pairs = 0usize;
    let mut mv_bytes = 0usize;

    // Forecast accumulators on chronological held-out frames t = 24..39.
    let mut se_persist = 0.0;
    let mut se_global = 0.0;
    let mut se_local = 0.0;
    let mut n_fcst = 0.0;

    for t in 1..WIND_FRAMES {
        generate_frame(case, t, &mut curr);
        generate_presence(case, t, &mut curr_present);
        let mut uv = vec![0.0; 2 * nbf];
        estimate_blocks_sad_masked(
            &prev,
            &curr,
            &prev_present,
            &curr_present,
            w,
            h,
            bs,
            3,
            None,
            true,
            &mut uv,
        )
        .unwrap();
        let mut ux = vec![0.0; w * h];
        let mut uy = vec![0.0; w * h];
        mv_bytes = expand_mvs(
            &uv,
            w,
            h,
            bs,
            MvInterpolation::BilinearBlockCenters,
            &mut ux,
            &mut uy,
        );
        let mut gt_u = vec![0.0; w * h];
        let mut gt_v = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let (gu, gv) = ground_truth_arrival_velocity(case, x as f64, y as f64, t - 1);
                gt_u[y * w + x] = gu;
                gt_v[y * w + x] = gv;
            }
        }
        let (ve, ge) = velocity_error(&uv, &gt_u, &gt_v, w, h, bs, 4);
        sum_vel_e += ve * ve;
        sum_gt_e += ge * ge;
        nb_vel += 1;

        let mut r = vec![0.0; w * h];
        residual_field(&prev, &curr, &ux, &uy, w, h, &mut r).unwrap();
        // Both residuals are compared on the cells where both are observed.
        let valid: Vec<bool> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64 - ux[i], (i / w) as f64 - uy[i]);
                curr_present[i] && prev_present[i] && bilinear_present(&prev_present, w, h, x, y)
            })
            .collect();
        let cmp = compare_residuals_masked(&prev, &curr, &r, &valid, w, h, 4, bs, 0.01);
        sum_ratio += cmp.ratio_motion_over_eulerian;
        n_pairs += 1;

        // Next-frame prediction from `curr` advected by estimated current MVs.
        if t >= 24 && t + 1 < WIND_FRAMES {
            let mut next = vec![0.0; w * h];
            generate_frame(case, t + 1, &mut next);
            let mut next_present = vec![true; w * h];
            generate_presence(case, t + 1, &mut next_present);
            let mean_u: f64 = uv.iter().step_by(2).sum::<f64>() / nbf as f64;
            let mean_v: f64 = uv.iter().skip(1).step_by(2).sum::<f64>() / nbf as f64;
            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    let i = y * w + x;
                    // The three forecasts are scored on the same observed cells.
                    let seen = |dx, dy| {
                        bilinear_present(&curr_present, w, h, x as f64 - dx, y as f64 - dy)
                    };
                    if !(next_present[i]
                        && curr_present[i]
                        && seen(ux[i], uy[i])
                        && seen(mean_u, mean_v))
                    {
                        continue;
                    }
                    let pred_local = bilinear(&curr, w, h, x as f64 - ux[i], y as f64 - uy[i]);
                    let pred_global = bilinear(&curr, w, h, x as f64 - mean_u, y as f64 - mean_v);
                    se_local += (next[i] - pred_local).powi(2);
                    se_global += (next[i] - pred_global).powi(2);
                    se_persist += (next[i] - curr[i]).powi(2);
                    n_fcst += 1.0;
                }
            }
        }
        prev.copy_from_slice(&curr);
        prev_present.copy_from_slice(&curr_present);
    }

    CaseMotionSummary {
        case,
        vel_rmse: (sum_vel_e / nb_vel as f64).sqrt(),
        gt_rms: (sum_gt_e / nb_vel as f64).sqrt(),
        residual_ratio: sum_ratio / n_pairs as f64,
        fcst_persistence_rmse: (se_persist / n_fcst).sqrt(),
        fcst_global_flow_rmse: (se_global / n_fcst).sqrt(),
        fcst_local_flow_rmse: (se_local / n_fcst).sqrt(),
        mv_payload_bytes: mv_bytes,
    }
}

#[test]
fn wind_motion_residual_and_forecast_metrics_all_12_cases() {
    let mut summaries = Vec::new();
    for case in WindCase::ALL {
        let s = run_wind_motion_case(case);
        println!(
            "WIND case={:?} vel_rmse={:.4} gt_rms={:.4} resid_ratio={:.4} fcst_pers={:.4} fcst_glob={:.4} fcst_loc={:.4} mv_bytes={}",
            s.case, s.vel_rmse, s.gt_rms, s.residual_ratio, s.fcst_persistence_rmse, s.fcst_global_flow_rmse, s.fcst_local_flow_rmse, s.mv_payload_bytes
        );
        assert!(s.residual_ratio.is_finite() && s.residual_ratio > 0.0);
        assert!(s.fcst_local_flow_rmse.is_finite() && s.mv_payload_bytes == 64 * 8);
        summaries.push(s);
    }
    // Pure uniform translation: fractional motion compensation strongly reduces
    // residual and forecast error relative to Eulerian/persistence.
    let c1 = &summaries[0];
    // Raw per-block MVs on smooth blobs carry aperture scatter (vel_rmse < gt_rms
    // but not subpixel), while residual and advection forecast skill are strong.
    assert!(
        c1.vel_rmse < c1.gt_rms,
        "case 1 block MV rmse {} vs zero-motion {}",
        c1.vel_rmse,
        c1.gt_rms
    );
    assert!(
        c1.residual_ratio < 0.2,
        "case 1 residual ratio {}",
        c1.residual_ratio
    );
    assert!(c1.fcst_local_flow_rmse < c1.fcst_persistence_rmse * 0.2);
    assert!(
        c1.fcst_local_flow_rmse < c1.fcst_global_flow_rmse * 1.15,
        "uniform translation local ~ global"
    );

    // Layered shear (non-uniform velocity): local advection beats a single
    // global translation vector, even where both beat persistence.
    let c6 = &summaries[5];
    assert!(
        c6.fcst_local_flow_rmse < c6.fcst_global_flow_rmse,
        "shear local beats global flow"
    );
}

/// Solve 3x3 linear system (Gaussian elimination with partial pivot) for
/// fitting the equal-lag AR(3) chain opponent on chronological training data.
#[allow(clippy::needless_range_loop)]
fn solve3(mut a: [[f64; 4]; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        a.swap(col, piv);
        let d = a[col][col];
        for c in col..4 {
            a[col][c] /= d;
        }
        for r in 0..3 {
            if r != col {
                let f = a[r][col];
                for c in col..4 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    [a[0][3], a[1][3], a[2][3]]
}

#[derive(Debug)]
struct CausalConfusion {
    tp: usize,
    fp: usize,
    fn_: usize,
    inferred: usize,
    delay_abs_err_best_pair: Option<i32>,
}

fn passive_causal_confusion(case: WindCase, rule_directed_asym: bool) -> CausalConfusion {
    let n_t = 640usize;
    let lags: Vec<i32> = (-12..=12).collect();
    let present = vec![true; n_t];
    let series: Vec<Vec<ComplexSample>> = (0..N_STATIONS)
        .map(|s| {
            (0..n_t)
                .map(|t| ComplexSample {
                    re: station_value(case, s, t),
                    im: 0.0,
                })
                .collect()
        })
        .collect();
    // For complex lag correlation of real signals, imag part is 0 (formula handles it).
    let gt_directed: Vec<(usize, usize)> = forcing_ground_truth(case)
        .unwrap_or(&[])
        .iter()
        .map(|&(a, b, _)| (a, b))
        .collect();
    let gt_undirected: Vec<(usize, usize)> = gt_directed
        .iter()
        .map(|&(a, b)| (a.min(b), a.max(b)))
        .collect();

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut inferred = 0usize;
    let mut delay_err = None;

    if rule_directed_asym {
        for i in 0..N_STATIONS {
            for j in 0..N_STATIONS {
                if i == j {
                    continue;
                }
                let mut out = vec![LagCoherence::default(); lags.len()];
                let _ = lagged_coherence(&series[i], &series[j], &present, &lags, 64, 3, &mut out)
                    .unwrap();
                // Positive-lag directional rule among already tested lags 1..10.
                let mut best_pos = (0i32, 0.0f64);
                for (idx, &tau) in lags.iter().enumerate() {
                    if (1..=10).contains(&tau) && out[idx].valid && out[idx].mag > best_pos.1 {
                        best_pos = (tau, out[idx].mag);
                    }
                }
                let neg_of_best: f64 = lags
                    .iter()
                    .enumerate()
                    .find(|&(_, &tau)| tau == -best_pos.0)
                    .map(|(idx, _)| out[idx].mag)
                    .unwrap_or(0.0);
                let flagged = best_pos.1 >= 0.85 && (best_pos.1 - neg_of_best) > 0.1;
                if flagged {
                    inferred += 1;
                    if gt_directed.contains(&(i, j)) {
                        tp += 1;
                        if let Some(&(_, _, expected_lag)) = forcing_ground_truth(case)
                            .unwrap()
                            .iter()
                            .find(|&&(a, b, _)| a == i && b == j)
                        {
                            let e = (best_pos.0 - expected_lag).abs();
                            delay_err = Some(delay_err.map_or(e, |old: i32| old.min(e)));
                        }
                    } else {
                        fp += 1;
                    }
                }
            }
        }
    } else {
        // Undirected naive coherence rule: ANY strong peak |C| in lags -12..12.
        for i in 0..N_STATIONS {
            for j in (i + 1)..N_STATIONS {
                let mut out = vec![LagCoherence::default(); lags.len()];
                let _ = lagged_coherence(&series[i], &series[j], &present, &lags, 64, 3, &mut out)
                    .unwrap();
                let max_mag = out.iter().map(|e| e.mag).fold(0.0, f64::max);
                if max_mag >= 0.85 {
                    inferred += 1;
                    if gt_undirected.contains(&(i, j)) {
                        tp += 1;
                    } else {
                        fp += 1;
                    }
                }
            }
        }
    }
    let fn_ = (if rule_directed_asym {
        gt_directed.len()
    } else {
        gt_undirected.len()
    })
    .saturating_sub(tp);
    CausalConfusion {
        tp,
        fp,
        fn_,
        inferred,
        delay_abs_err_best_pair: delay_err,
    }
}

#[test]
fn wind_causal_metrics_and_passive_coherence_falsification() {
    // Case 8: true delayed edge (0 -> 1) at lag 5. Directional passive rule
    // tested for precision/recall and propagation-delay error.
    let c8 = passive_causal_confusion(WindCase::DelayedResponse, true);
    println!(
        "CAUSAL case8 directed tp={} fp={} fn={} inferred={} delay_err={:?}",
        c8.tp, c8.fp, c8.fn_, c8.inferred, c8.delay_abs_err_best_pair
    );
    assert_eq!(c8.tp, 1);
    assert_eq!(c8.delay_abs_err_best_pair, Some(0));

    // Case 7 (common driver) and Case 9 (hidden forcing): ground-truth direct
    // causal edges AMONG observed stations = EMPTY. Naive coherence threshold
    // still infers links: every inferred link is a false causal attribution
    // (precision 0, false discovery rate 1.0). Labels: FALSIFIED hypothesis
    // "passive phase/lag coherence alone identifies causal edges".
    for case in [WindCase::CommonDriverOscillation, WindCase::HiddenForcing] {
        let naive = passive_causal_confusion(case, false);
        let dir = passive_causal_confusion(case, true);
        println!("CAUSAL NEG case={case:?} naive_tp={} naive_fp={} naive_inferred={} | dir_tp={} dir_fp={}", naive.tp, naive.fp, naive.inferred, dir.tp, dir.fp);
        assert_eq!(naive.tp, 0);
        assert!(
            naive.inferred > 0 && naive.fp == naive.inferred,
            "false discovery rate = 1.0 on {case:?}"
        );
        assert_eq!(dir.tp, 0);
    }

    // Cases without defined exogenous forcing graph return None (metric refused
    // rather than inventing a ground-truth causal label for advection).
    for case in [
        WindCase::UniformTranslation,
        WindCase::RotatingVortex,
        WindCase::StandingWave,
    ] {
        assert!(
            forcing_ground_truth(case).is_none(),
            "no fabricated causal ground truth on {case:?}"
        );
    }
}

#[test]
fn wind_ketchup_release_vs_equal_lag_chain_model_scoped() {
    // Pre-registered model constants in wind::release_state (never modified).
    // Chronological split: train t = 6..23, test t = 24..39. Predict q(t+1).
    let q_series: Vec<f64> = (0..WIND_FRAMES).map(|t| release_state(t).1).collect();
    let p_series: Vec<f64> = (0..WIND_FRAMES).map(|t| release_state(t).0).collect();

    // Fair lag-chain opponent: linear model on last two equal lags plus intercept
    // fitted by least squares on chronological training window only.
    let mut aug = [[0.0f64; 4]; 3];
    for t in 6..24usize {
        let row = [1.0, q_series[t], q_series[t - 1]];
        for r in 0..3 {
            aug[r][3] += row[r] * q_series[t + 1];
            for c in 0..3 {
                aug[r][c] += row[r] * row[c];
            }
        }
    }
    let coef = solve3(aug);

    // Threshold-release predictor: estimate release threshold p* from training
    // frames preceding releases (p(t) before release > threshold), then predict
    // next release `0.62*(p_next)` gated by p(t) + mean_inflow vs p*.
    let inflow_est = 1.35; // model mean inflow known from setup
    let mut p_pre_sum = 0.0;
    let mut n_pre = 0usize;
    for t in 1..24usize {
        if q_series[t] > 0.0 {
            p_pre_sum += p_series[t - 1];
            n_pre += 1;
        }
    }
    let p_star = if n_pre > 0 {
        p_pre_sum / n_pre as f64
    } else {
        11.0
    };
    let mut se_chain = 0.0;
    let mut se_rule = 0.0;
    let mut se_mean = 0.0;
    let mean_train_q: f64 = q_series[6..24].iter().sum::<f64>() / 18.0;
    for t in 24..(WIND_FRAMES - 1) {
        let pred_chain = coef[0] + coef[1] * q_series[t] + coef[2] * q_series[t - 1];
        let p_next_est = 0.93 * p_series[t] + inflow_est;
        let pred_rule = if p_next_est > p_star {
            0.62 * p_next_est
        } else {
            0.0
        };
        let actual = q_series[t + 1];
        se_chain += (actual - pred_chain).powi(2);
        se_rule += (actual - pred_rule).powi(2);
        se_mean += (actual - mean_train_q).powi(2);
    }
    let n_test = (WIND_FRAMES - 1 - 24) as f64;
    let rmse_chain = (se_chain / n_test).sqrt();
    let rmse_rule = (se_rule / n_test).sqrt();
    let rmse_mean = (se_mean / n_test).sqrt();
    let supported = rmse_rule < rmse_chain;
    println!("KETCHUP_MODEL_SCOPED rmse_threshold_rule={rmse_rule:.5} rmse_fitted_equal_lag_chain={rmse_chain:.5} rmse_train_mean={rmse_mean:.5} threshold_est={p_star:.3} rule_beats_chain={supported}");
    assert!(
        rmse_chain < rmse_mean,
        "fair fitted lag chain beats trivial train-mean baseline"
    );
}
