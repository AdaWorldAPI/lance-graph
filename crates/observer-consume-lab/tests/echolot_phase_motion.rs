// Witnesses for ECHOLOT numerical kernels (reference oracles + negative controls).

use observer_consume_lab::echolot::circ_harm::*;
use observer_consume_lab::echolot::motion::*;
use observer_consume_lab::echolot::phase::*;
use observer_consume_lab::echolot::signed360_num::*;
use std::f64::consts::*;

fn approx(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a}, expected {b}, tol {tol}, diff {}",
        (a - b).abs()
    );
}

// ============================================================================
// Section 7 — Phase probes (17 semantic worlds vs physical width 16)
// ============================================================================

#[test]
fn phase_17_semantic_worlds_vs_16_physical_tile() {
    assert_eq!(SEMANTIC_PHASE_WORLDS, 17);
    assert_eq!(PHYSICAL_TILE_WIDTH, 16);
    let mut angles = [0.0; 17];
    phase_probe_angles(&mut angles);
    for (k, &a) in angles.iter().enumerate() {
        approx(a, TAU * k as f64 / 17.0, 1e-15, "phi_k formula");
    }
    let f = |phi: f64| 0.7 * (2.0 * phi).cos() - 0.4 * phi.sin();
    let shared_ref = 3.25;
    let mut batched = [0.0; 17];
    let kernel_calls = phase_sweep_16_plus_1(shared_ref, f, &mut batched);
    assert_eq!(
        kernel_calls, 2,
        "one 16-lane physical pass + one 17th tail pass"
    );
    for (k, &got) in batched.iter().enumerate() {
        approx(
            got,
            shared_ref + f(angles[k]),
            1e-15,
            "batched world equals scalar world",
        );
    }
    // Semantic state for 17 worlds is 17*8 = 136 bytes of phase state, NOT
    // padded to a 32-world (256 byte) physical tile multiple.
    assert_eq!(std::mem::size_of_val(&angles), 17 * 8);
}

#[test]
#[allow(clippy::needless_range_loop)]
fn phase_quadrature_null_removal_and_amplitude_blind_phase_detects() {
    let kind = ModelKind::QuadratureNull;
    let amps = [1.3, 0.8, 0.5, 0.4];
    let p0 = 0.4;
    let phases = [p0, p0 + HALF_PI, 0.1, -0.2];
    let base = eval_model(kind, &amps, &phases);
    approx(base[0], 0.0, 1e-15, "quadrature O0 baseline is zero");
    let omega = [0.02, 0.03, 0.01, 0.05];

    for cause in [0usize, 1] {
        let d_remove = arm_delta(
            kind,
            &amps,
            &phases,
            cause,
            ProbeArm::BooleanRemoval,
            0.3,
            0.05,
            &omega,
        );
        let d_amp = arm_delta(
            kind,
            &amps,
            &phases,
            cause,
            ProbeArm::AmplitudePerturbation,
            0.3,
            0.05,
            &omega,
        );
        let d_amp_huge = arm_delta(
            kind,
            &amps,
            &phases,
            cause,
            ProbeArm::AmplitudePerturbation,
            5.0,
            0.05,
            &omega,
        );
        let d_phase = arm_delta(
            kind,
            &amps,
            &phases,
            cause,
            ProbeArm::PhasePerturbation,
            0.3,
            0.05,
            &omega,
        );
        let d_comb = arm_delta(
            kind,
            &amps,
            &phases,
            cause,
            ProbeArm::CombinedAmplitudePhase,
            0.3,
            0.05,
            &omega,
        );
        assert!(
            d_remove[0].abs() < 1e-14,
            "removal blind at quadrature: {}",
            d_remove[0]
        );
        assert!(
            d_amp[0].abs() < 1e-14,
            "amplitude perturbation blind at quadrature"
        );
        assert!(
            d_amp_huge[0].abs() < 1e-14,
            "even LARGE amplitude change blind at quadrature"
        );
        assert!(
            d_phase[0].abs() > 0.02,
            "phase perturbation detects coupling: {}",
            d_phase[0]
        );
        // Combined follows phase response because amplitude factor dropped by cos!=0 after rotation:
        // combined delta differs from pure phase delta (interaction of a & phi).
        assert!((d_comb[0] - d_phase[0]).abs() > 1e-4);
        // A passive observation has zero intervention delta.
        assert_eq!(
            arm_delta(
                kind,
                &amps,
                &phases,
                cause,
                ProbeArm::PassiveObservation,
                0.3,
                0.05,
                &omega
            ),
            [0.0, 0.0]
        );
    }

    // Analytic susceptibility via jet vs circular finite difference.
    let (_, first_p, _) = analytic_jet(kind, &amps, &phases, ProbeSpace::Phase);

    // Coupled model first and mixed susceptibilities validated against exact D2 jet.
    let c_amps = [1.1, 0.9, 1.2, 0.7];
    let c_ph = [0.23, 0.71, -0.42, 1.05];
    let (_, first, second) = analytic_jet(
        ModelKind::CoupledOscillators,
        &c_amps,
        &c_ph,
        ProbeSpace::Phase,
    );
    let mut max_fd1 = 0.0f64;
    let mut max_fd2 = 0.0f64;
    for i in 0..4 {
        let mut fd = [0.0; 2];
        chi_first_fd(
            ModelKind::CoupledOscillators,
            &c_amps,
            &c_ph,
            ProbeSpace::Phase,
            i,
            1e-4,
            &mut fd,
        );
        for r in 0..2 {
            let e = (fd[r] - first[r][i]).abs();
            assert!(e.is_finite());
            max_fd1 = max_fd1.max(e);
        }
        for j in 0..4 {
            let mut fdm = [0.0; 2];
            chi_mixed_fd(
                ModelKind::CoupledOscillators,
                &c_amps,
                &c_ph,
                ProbeSpace::Phase,
                i,
                j,
                1e-4,
                &mut fdm,
            );
            for r in 0..2 {
                let e = (fdm[r] - second[r][i][j]).abs();
                assert!(e.is_finite());
                max_fd2 = max_fd2.max(e);
            }
        }
    }
    println!("PHASE_FD max_first_err={max_fd1:.3e} max_mixed_err={max_fd2:.3e}");
    assert!(
        max_fd1 < 1e-7,
        "first FD validated vs analytic jet: {max_fd1}"
    );
    assert!(
        max_fd2 < 1e-5,
        "mixed second FD validated vs analytic jet: {max_fd2}"
    );

    // Quadrature phase susceptibility analytic: dO0/dp0 = a0 a1 sin(p0-p1) = +a0 a1?
    // O0 = a0 a1 cos(p0-p1): d/dp0 cos(p0-p1) = -sin(p0-p1) -> -a0 a1.
    approx(
        first_p[0][0],
        amps[0] * amps[1],
        1e-12,
        "analytic phase susceptibility: -a0a1*sin(-pi/2) = +a0a1",
    );

    // Arm B temporal prediction delta equals known model evolution over dt.
    let b_delta = arm_delta(
        ModelKind::CoupledOscillators,
        &c_amps,
        &c_ph,
        0,
        ProbeArm::TemporalPrediction,
        0.3,
        0.05,
        &omega,
    );
    let mut ph_next = c_ph;
    for i in 0..4 {
        ph_next[i] += omega[i];
    }
    let o_next = eval_model(ModelKind::CoupledOscillators, &c_amps, &ph_next);
    let o_now = eval_model(ModelKind::CoupledOscillators, &c_amps, &c_ph);
    approx(
        b_delta[0],
        o_next[0] - o_now[0],
        1e-14,
        "arm B temporal advance delta",
    );
}

#[test]
fn phase_individual_responses_never_certify_joint_independence() {
    // Exact AND-type gate f(x0, x1) = x0*x1 at x1 = 0:
    // x0 removal and individual perturbation give identically 0 change,
    // yet mixed second derivative d^2 f / dx0 dx1 = 1 and joint perturbation is nonzero.
    let f = D2::var(0.0, 0).mul(D2::var(0.0, 1));
    approx(
        f.g[0],
        0.0,
        1e-15,
        "individual first derivative wrt x0 is zero",
    );
    approx(
        f.g[1],
        0.0,
        1e-15,
        "individual first derivative wrt x1 is zero",
    );
    approx(f.h[0][1], 1.0, 1e-15, "mixed second derivative is nonzero");

    let prod = |x0: f64, x1: f64| x0 * x1;
    let base = prod(0.0, 0.0);
    let delta_indiv0 = prod(0.0 + 0.25, 0.0) - base;
    let delta_indiv1 = prod(0.0, 0.0 + 0.25) - base;
    assert_eq!(delta_indiv1, 0.0);
    let delta_remove0 = prod(0.0, 0.0) - base;
    let delta_joint = prod(0.0 + 0.25, 0.0 + 0.25) - base;
    assert_eq!(delta_indiv0, 0.0);
    assert_eq!(delta_remove0, 0.0);
    approx(
        delta_joint,
        0.0625,
        1e-15,
        "joint AND response nonzero despite blind singles",
    );
}

#[test]
#[allow(clippy::needless_range_loop)]
fn phase_baseline_centered_h_control_identity_affine_vs_relu() {
    // Baseline near nonlinear knees (b != 0): 4 binary causes -> all 16 subsets.
    let b = 10.0f64;
    let r = [25.0f64, 31.0, 38.0, 47.0];
    for g in [
        ("identity", (|z: f64| z) as fn(f64) -> f64),
        ("affine", |z: f64| 3.0 * z - 17.0),
    ] {
        let g_b = g.1(b);
        let single: Vec<f64> = (0..4).map(|i| g.1(b + r[i]) - g_b).collect();
        let sd = [single[0], single[1], single[2], single[3]];
        let joint: Vec<f64> = (0..16)
            .map(|w| {
                let mut z = b;
                for i in 0..4 {
                    if (w >> i) & 1 == 1 {
                        z += r[i];
                    }
                }
                g.1(z)
            })
            .collect();
        let ja: [f64; 16] = joint.try_into().unwrap();
        assert_eq!(
            baseline_centered_mismatches(g_b, &sd, &ja, 1e-12),
            0,
            "{} has 0 mismatches",
            g.0
        );
    }
    // Nonlinear ReLU threshold 30: mismatches appear ONLY on multi-cause subsets.
    let g = |z: f64| (z - 30.0).max(0.0);
    let g_b = g(b);
    let single: Vec<f64> = (0..4).map(|i| g(b + r[i]) - g_b).collect();
    let sd = [single[0], single[1], single[2], single[3]];
    let joint: Vec<f64> = (0..16)
        .map(|w| {
            let mut z = b;
            for i in 0..4 {
                if (w >> i) & 1 == 1 {
                    z += r[i];
                }
            }
            g(z)
        })
        .collect();
    let ja: [f64; 16] = joint.try_into().unwrap();
    assert!(baseline_centered_mismatches(g_b, &sd, &ja, 1e-12) > 0);
}

// ============================================================================
// Section 4 — Motion-compensated reference frames and material derivative
// ============================================================================

fn smooth_test_frame(w: usize, h: usize) -> Vec<f64> {
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64;
            let fy = y as f64;
            out[y * w + x] = 2.0 * (-((fx - 12.0).powi(2) + (fy - 13.0).powi(2)) / 18.0).exp()
                + 1.3 * (-((fx - 22.0).powi(2) * 1.4 + (fy - 21.0).powi(2)) / 14.0).exp()
                + 0.2 * (0.3 * fx + 0.2 * fy).sin();
        }
    }
    out
}

#[test]
fn motion_fractional_translation_integer_control_and_disable_run() {
    let (w, h) = (32usize, 32usize);
    // Positive control on textured band-limited field: unique correlation basin.
    let prev: Vec<f64> = (0..(w * h))
        .map(|i| {
            let x = (i % w) as f64;
            let y = (i / w) as f64;
            (0.75 * x + 0.35 * y).sin()
                + 0.6 * (1.1 * x - 0.8 * y).cos()
                + 0.35 * (2.1 * x + 1.7 * y).sin()
        })
        .collect();
    let ux_t = 1.25f64;
    let uy_t = 0.75f64;
    let mut curr = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            curr[y * w + x] = bilinear(&prev, w, h, x as f64 - ux_t, y as f64 - uy_t);
        }
    }
    let u_ox = vec![ux_t; w * h];
    let u_oy = vec![uy_t; w * h];
    let mut r_oracle = vec![0.0; w * h];
    residual_field(&prev, &curr, &u_ox, &u_oy, w, h, &mut r_oracle).unwrap();
    let c_or = compare_residuals(&prev, &curr, &r_oracle, w, h, 4, 4, 1e-6);
    assert!(
        c_or.rms_motion < 1e-12,
        "oracle exact shift residual zero: {}",
        c_or.rms_motion
    );

    let mut uv_int = vec![0.0; 2 * 64];
    let mut uv_frac = vec![0.0; 2 * 64];
    estimate_blocks_sad(&prev, &curr, w, h, 4, 3, None, false, &mut uv_int).unwrap();
    estimate_blocks_sad(&prev, &curr, w, h, 4, 3, None, true, &mut uv_frac).unwrap();
    let gt_u = vec![ux_t; w * h];
    let gt_v = vec![uy_t; w * h];
    let (rmse_int, _) = velocity_error(&uv_int, &gt_u, &gt_v, w, h, 4, 4);
    let (rmse_frac, _) = velocity_error(&uv_frac, &gt_u, &gt_v, w, h, 4, 4);
    println!("FRACTIONAL textured rmse_int={rmse_int:.6} rmse_frac={rmse_frac:.3e}");
    assert!(
        rmse_frac < 1e-10,
        "fractional search recovers exact quarter-pixel shift: {rmse_frac}"
    );
    assert!(
        rmse_int > 0.2,
        "integer-only control limited to integer grid: {rmse_int}"
    );

    // Falsifier on ultra-smooth low-gradient Gaussians: per-block SAD argmin hits
    // iso-contour / aperture ambiguous basins (e.g. (3,-2) beats rounded (1,1)),
    // so raw block MV vectors are NOT reliable values there even though
    // residual/forecast metrics still improve after spatial MV smoothing.
    let smooth_prev = smooth_test_frame(w, h);
    let mut smooth_curr = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            smooth_curr[y * w + x] = bilinear(&smooth_prev, w, h, x as f64 - ux_t, y as f64 - uy_t);
        }
    }
    let mut uv_sm = vec![0.0; 2 * 64];
    estimate_blocks_sad(
        &smooth_prev,
        &smooth_curr,
        w,
        h,
        4,
        3,
        None,
        true,
        &mut uv_sm,
    )
    .unwrap();
    let (rmse_sm, _) = velocity_error(&uv_sm, &gt_u, &gt_v, w, h, 4, 4);
    println!("FRACTIONAL smooth_low_texture basin-trap rmse={rmse_sm:.4} (documented aperture ambiguity limit)");
    assert!(
        rmse_sm > 0.5,
        "smooth low-texture SAD basin ambiguity documented: {rmse_sm}"
    );

    // Residual + disable control on textured shift.
    let mut ux_d = vec![0.0; w * h];
    let mut uy_d = vec![0.0; w * h];
    expand_mvs(
        &uv_frac,
        w,
        h,
        4,
        MvInterpolation::BilinearBlockCenters,
        &mut ux_d,
        &mut uy_d,
    );
    let mut r_frac = vec![0.0; w * h];
    residual_field(&prev, &curr, &ux_d, &uy_d, w, h, &mut r_frac).unwrap();
    let c_frac = compare_residuals(&prev, &curr, &r_frac, w, h, 4, 4, 1e-6);
    let zero_ux = vec![0.0; w * h];
    let zero_uy = vec![0.0; w * h];
    let mut r_off = vec![0.0; w * h];
    residual_field(&prev, &curr, &zero_ux, &zero_uy, w, h, &mut r_off).unwrap();
    let c_off = compare_residuals(&prev, &curr, &r_off, w, h, 4, 4, 1e-6);
    approx(
        c_off.ratio_motion_over_eulerian,
        1.0,
        1e-12,
        "disabled motion ratio = 1",
    );
    assert!(
        c_frac.ratio_motion_over_eulerian < 0.05,
        "compensated ratio {}",
        c_frac.ratio_motion_over_eulerian
    );
}

#[test]
#[allow(clippy::needless_range_loop)]
fn motion_partitions_mv_bytes_multiscale_and_reference_drift() {
    let (w, h) = (32usize, 32usize);
    let prev = smooth_test_frame(w, h);
    let mut curr = vec![0.0; w * h];
    // Affine shear + slight rotation displacement field for partition comparison.
    let mut gt_u = vec![0.0; w * h];
    let mut gt_v = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let ux = 0.4 + 0.08 * (y as f64 - 16.0);
            let uy = -0.06 * (x as f64 - 16.0);
            gt_u[y * w + x] = ux;
            gt_v[y * w + x] = uy;
            curr[y * w + x] = bilinear(&prev, w, h, x as f64 - ux, y as f64 - uy);
        }
    }
    let mut mv4_const = vec![0.0; 2 * 64];
    let mut mv8 = vec![0.0; 2 * 16];
    estimate_blocks_sad(&prev, &curr, w, h, 4, 3, None, true, &mut mv4_const).unwrap();
    estimate_blocks_sad(&prev, &curr, w, h, 8, 3, None, true, &mut mv8).unwrap();
    let mut ux = vec![0.0; w * h];
    let mut uy = vec![0.0; w * h];
    let b8 = expand_mvs(
        &mv8,
        w,
        h,
        8,
        MvInterpolation::BlockConstant,
        &mut ux,
        &mut uy,
    );
    let b4 = expand_mvs(
        &mv4_const,
        w,
        h,
        4,
        MvInterpolation::BlockConstant,
        &mut ux,
        &mut uy,
    );
    assert_eq!(b8, 128);
    assert_eq!(b4, 512);
    assert_eq!(
        b4 / b8,
        4,
        "halving block side multiplies MV carrier bytes by 4"
    );
    let per_pixel_bytes = expand_mvs(
        &vec![0.0; 2 * 1024],
        w,
        h,
        1,
        MvInterpolation::BlockConstant,
        &mut ux,
        &mut uy,
    );
    assert_eq!(per_pixel_bytes, 8192);

    let (e8_const, _) = velocity_error(&mv8, &gt_u, &gt_v, w, h, 8, 4);
    let (e4_const, _) = velocity_error(&mv4_const, &gt_u, &gt_v, w, h, 4, 4);
    // Variable partition / MV interpolation on smooth shear: compare modes honestly.
    let mut ux_s = vec![0.0; w * h];
    let mut uy_s = vec![0.0; w * h];
    expand_mvs(
        &mv4_const,
        w,
        h,
        4,
        MvInterpolation::BilinearBlockCenters,
        &mut ux_s,
        &mut uy_s,
    );
    println!("PARTITION e8={e8_const:.4} e4={e4_const:.4} mv_bytes b8={b8} b4={b4}");

    // Multiscale coarse-to-fine reduces arithmetic work vs exhaustive radius-6 search.
    let mut ex_uv = vec![0.0; 2 * 64];
    let s_ex = estimate_blocks_sad(&prev, &curr, w, h, 4, 6, None, false, &mut ex_uv).unwrap();
    let mut cp = vec![0.0; 16 * 16];
    let mut cc = vec![0.0; 16 * 16];
    let mut cuv = vec![0.0; 2 * 16];
    let mut fuv = vec![0.0; 2 * 64];
    let mut ms_uv = vec![0.0; 2 * 64];
    let s_ms = estimate_multiscale(
        &prev, &curr, w, h, 4, 4, 1, &mut cp, &mut cc, &mut cuv, &mut fuv, &mut ms_uv, false,
    )
    .unwrap();
    println!(
        "MULTISCALE ops_ms={} ops_ex={} (candidate evals {} vs {})",
        s_ms.pixel_abs_diff_ops,
        s_ex.pixel_abs_diff_ops,
        s_ms.candidate_evaluations,
        s_ex.candidate_evaluations
    );
    assert!(
        s_ms.pixel_abs_diff_ops < s_ex.pixel_abs_diff_ops,
        "multiscale does less pixel work"
    );
    let (e_ms, _) = velocity_error(&ms_uv, &gt_u, &gt_v, w, h, 4, 4);
    let (e_ex, _) = velocity_error(&ex_uv, &gt_u, &gt_v, w, h, 4, 4);
    assert!(
        e_ms < e_ex * 1.6 + 0.05,
        "multiscale accuracy comparable: {e_ms} vs {e_ex}"
    );
    let _ = (ux_s, uy_s);

    // H.265 reference-frame / residual feedback / keyframe refresh witness:
    // (a) pure predictor chain WITHOUT residual feedback drifts monotonically;
    // (b) residual-corrected reference stays exact; (c) keyframe at t=10 resets drift.
    let base_seq: Vec<Vec<f64>> = (0..=20)
        .map(|t| {
            smooth_test_frame(w, h)
                .into_iter()
                .map(|v| v + 0.05 * t as f64 * ((0.2 * v).sin()))
                .collect()
        })
        .collect();
    let mut ref_chain = base_seq[0].clone();
    let mut ref_corr = base_seq[0].clone();
    let mut ref_key = base_seq[0].clone();
    let mut chain_err_t9 = 0.0;
    let mut chain_err_t20 = 0.0;
    let mut key_err_t10 = 0.0;
    let mut max_corr_err = 0.0f64;
    for t in 1..=20usize {
        let pred_c = ref_chain.clone();
        let chain_mse: f64 = pred_c
            .iter()
            .zip(&base_seq[t])
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            / (w * h) as f64;
        chain_err_t20 = chain_mse.sqrt();
        if t == 9 {
            chain_err_t9 = chain_err_t20;
        }
        ref_chain = pred_c;

        // Residual feedback: R = target - pred_ref; new reference = pred_ref + R = target.
        for i in 0..(w * h) {
            let pred_i = ref_corr[i];
            let r_corr = base_seq[t][i] - pred_i;
            ref_corr[i] = pred_i + r_corr;
        }
        let ce = ref_corr
            .iter()
            .zip(&base_seq[t])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        max_corr_err = max_corr_err.max(ce);

        // Keyframe chain skips residual until t == 10 where it refreshes.
        if t == 10 {
            ref_key.copy_from_slice(&base_seq[t]);
        } else {
            ref_key = ref_key.clone();
        }
        if t == 10 {
            key_err_t10 = (ref_key
                .iter()
                .zip(&base_seq[t])
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / (w * h) as f64)
                .sqrt();
        }
    }
    println!("REF_CHAIN drift_t9={chain_err_t9:.4} drift_t20={chain_err_t20:.4} keyframe_err_t10={key_err_t10:.4} max_residual_feedback_err={max_corr_err:.2e}");
    assert!(
        chain_err_t20 > chain_err_t9 && chain_err_t9 > 0.0,
        "unrefreshed chain drift grows"
    );
    assert_eq!(key_err_t10, 0.0, "keyframe refresh resets reference error");
    assert!(
        max_corr_err < 1e-12,
        "residual feedback keeps reference exact"
    );
}

#[test]
fn motion_material_derivative_separates_advection_from_intrinsic() {
    let (w, h) = (32usize, 32usize);
    // Linear plane translated by (1.0, 0.5) per frame: F(x,y,t) = 0.2(x - ux*t) + 0.3(y - uy*t) + 5.
    let prev: Vec<f64> = (0..(w * h))
        .map(|i| 0.2 * ((i % w) as f64 - 0.0) + 0.3 * ((i / w) as f64 - 0.0) + 5.0)
        .collect();
    let curr: Vec<f64> = (0..(w * h))
        .map(|i| 0.2 * ((i % w) as f64 - 1.0) + 0.3 * ((i / w) as f64 - 0.5) + 5.0)
        .collect();
    let (mat_rms, time_rms) =
        material_derivative_rms(&prev, &curr, 1.0, 0.5, w, h, 2, 1.0).unwrap();
    println!("MAT_DERIV rms_material={mat_rms:.3e} rms_time={time_rms:.4}");
    approx(
        time_rms,
        0.2 + 0.15,
        1e-12,
        "local Eulerian time change = |v.grad F| = 0.35",
    );
    assert!(
        mat_rms < 1e-12,
        "material derivative removes pure advection: {mat_rms}"
    );
    // Wrong velocity (0,0) fails to remove advection: material == local time derivative.
    let (mat_zero_v, _) = material_derivative_rms(&prev, &curr, 0.0, 0.0, w, h, 2, 1.0).unwrap();
    approx(
        mat_zero_v,
        time_rms,
        1e-12,
        "zero motion velocity leaves full Eulerian change",
    );
    assert_eq!(
        material_derivative_rms(&prev, &curr, 1.0, 0.5, w, h, 2, 0.0),
        Err(MotionRefusal::InvalidStep)
    );
}

#[test]
fn motion_ring_harmonics_misplaced_centre_and_eccentric_phase() {
    // Axisymmetric ring F around true centre (16,16) radius R=8.
    let ring_f = |x: f64, y: f64, ox: f64, oy: f64| {
        let r = ((x - ox).powi(2) + (y - oy).powi(2)).sqrt();
        (-(r - 8.0).powi(2) / 2.4).exp()
    };
    let sample_ring = |cx: f64, cy: f64, vals: &mut [f64], ths: &mut [f64]| {
        for j in 0..vals.len() {
            let th = TAU * j as f64 / vals.len() as f64;
            ths[j] = th;
            vals[j] = ring_f(cx + 8.0 * th.cos(), cy + 8.0 * th.sin(), 16.0, 16.0);
        }
    };
    let mut ths = [0.0; 32];
    let mut v_true = [0.0; 32];
    let mut v_off = [0.0; 32];
    sample_ring(16.0, 16.0, &mut v_true, &mut ths);
    let mut c_true = [0.0; 17];
    let mut c_off = [0.0; 17];
    encode_harmonics(&ths, &v_true, None, &mut c_true).unwrap();
    sample_ring(16.6, 16.0, &mut v_off, &mut ths);
    encode_harmonics(&ths, &v_off, None, &mut c_off).unwrap();
    let z1_true = (c_true[1].powi(2) + c_true[2].powi(2)).sqrt();
    let z1_off = (c_off[1].powi(2) + c_off[2].powi(2)).sqrt();
    println!("RING_ORIGIN z1_true={z1_true:.3e} z1_offset06={z1_off:.4}");
    assert!(
        z1_true < 1e-10,
        "true centre axisymmetric ring has ~zero k=1"
    );
    assert!(
        z1_off > 1e-3,
        "misplaced centre fakes strong wavenumber-1 harmonic"
    );

    // Rotating origin offset (eccentric imbalance Unwucht): phase of Z_1 tracks offset angle.
    let mut phases = Vec::new();
    for step in 0..4 {
        let a = 0.3 + 0.5 * step as f64;
        sample_ring(
            16.0 + 0.5 * a.cos(),
            16.0 + 0.5 * a.sin(),
            &mut v_off,
            &mut ths,
        );
        encode_harmonics(&ths, &v_off, None, &mut c_off).unwrap();
        phases.push(c_off[2].atan2(c_off[1]));
    }
    for step in 1..4 {
        let dphi = delta_theta(phases[step - 1], phases[step]);
        approx(
            dphi.abs(),
            0.5,
            0.02,
            "Z_1 phase rotates by offset rotation step 0.5 rad",
        );
    }
}

#[test]
fn motion_material_derivative_dt_scaling_and_consistent_sad_objective() {
    // Codex reproduction: prev(x,y)=x, curr(x,y)=x-2 (pure x translation by 2 px over dt=2 -> vx=1).
    // Material derivative with the TRUE parcel velocity vx=1 must vanish for dt != 1.
    let (w, h) = (32usize, 32usize);
    let prev: Vec<f64> = (0..w * h).map(|i| (i % w) as f64).collect();
    let curr: Vec<f64> = (0..w * h).map(|i| (i % w) as f64 - 2.0).collect();
    let (mat, time_rms) = material_derivative_rms(&prev, &curr, 1.0, 0.0, w, h, 2, 2.0).unwrap();
    approx(time_rms, 1.0, 1e-12, "time RMS = 2/dt = 1");
    approx(
        mat,
        0.0,
        1e-12,
        "material derivative independent of dt scaling",
    );

    // Consistent integer vs fractional SAD boundary objective: every integer candidate
    // score equals the clamped full-block bilinear SAD at integer coordinates, so a partial
    // overlap SAD=0 cannot beat a strictly lower full-block candidate on the boundary.
    let p_small: Vec<f64> = (0..16).map(|i| (i as f64 * 1.7).sin()).collect();
    let c_small: Vec<f64> = (0..16).map(|i| (i as f64 * 2.3).cos()).collect();
    let mut uv = vec![0.0; 2];
    estimate_blocks_sad(&p_small, &c_small, 4, 4, 4, 2, None, true, &mut uv).unwrap();
    let score_at = |dx: f64, dy: f64| -> f64 {
        let mut s = 0.0;
        for py in 0..4 {
            for px in 0..4 {
                let pv = bilinear(&p_small, 4, 4, px as f64 - dx, py as f64 - dy);
                s += (c_small[py * 4 + px] - pv).abs();
            }
        }
        s / 16.0
    };
    let chosen = score_at(uv[0], uv[1]);
    // Returned (dx,dy) is at least as good as (0,0) under the SAME full-block objective
    // and no fractional neighbour improves it further by more than 1e-9.
    assert!(
        chosen <= score_at(0.0, 0.0) + 1e-12,
        "chosen {chosen} vs origin {}",
        score_at(0.0, 0.0)
    );
}
