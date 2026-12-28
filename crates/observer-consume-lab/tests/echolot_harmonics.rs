// Witnesses for ECHOLOT numerical kernels (reference oracles + negative controls).

use observer_consume_lab::echolot::circ_harm::*;
use observer_consume_lab::echolot::signed360_num::*;
use observer_consume_lab::echolot::stream::*;
use std::f64::consts::*;

fn approx(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a}, expected {b}, tol {tol}, diff {}",
        (a - b).abs()
    );
}

// ============================================================================
// Section 5 — 17-real circular harmonics and sampling
// ============================================================================

fn rich_bandlimited_terms() -> Vec<(usize, f64, f64)> {
    (1..=8)
        .map(|k| {
            (
                k,
                0.3 / k as f64 + 0.05 * k as f64,
                -0.2 / k as f64 + 0.04 * k as f64,
            )
        })
        .collect()
}

#[test]
fn harmonic_exact_17_coefficients_at_17_samples() {
    let terms = rich_bandlimited_terms();
    let truth = analytic_coeffs(1.25, &terms);
    let field = |th: f64| {
        let mut v = 1.25;
        for &(k, a, b) in &terms {
            v += a * (k as f64 * th).cos() + b * (k as f64 * th).sin();
        }
        v
    };
    let m = 17;
    let thetas: Vec<f64> = (0..m).map(|j| TAU * j as f64 / m as f64).collect();
    let vals: Vec<f64> = thetas.iter().map(|&t| field(t)).collect();
    let mut c = [0.0; 17];
    encode_harmonics(&thetas, &vals, None, &mut c).unwrap();
    assert_eq!(std::mem::size_of_val(&c), 136);
    assert!(
        coeffs_l2_diff(&c, &truth) < 1e-12,
        "coeff diff {}",
        coeffs_l2_diff(&c, &truth)
    );
    assert!(max_reconstruction_err(&c, 721, field) < 1e-11);

    // Zero coefficients = exact uniform DC field; encode cost 0-alloc check lives in binary.
    let uniform = vec![3.5; 17];
    encode_harmonics(&thetas, &uniform, None, &mut c).unwrap();
    approx(c[0], 3.5, 1e-14, "DC");
    assert!(c[1..].iter().all(|x| x.abs() < 1e-14));
}

#[test]
fn harmonic_aliasing_and_high_frequency_truncation() {
    // M=8 uniform samples of a pure k=9 harmonic: 9 == 1 (mod 8) -> aliases into Z_1.
    let m = 8;
    let thetas: Vec<f64> = (0..m).map(|j| TAU * j as f64 / m as f64).collect();
    let k9: Vec<f64> = thetas.iter().map(|&t| (9.0 * t).cos()).collect();
    let mut c = [0.0; 17];
    encode_harmonics(&thetas, &k9, None, &mut c).unwrap();
    approx(c[1], 0.5, 1e-12, "k=9 aliases to Z_1 real = 0.5 at M=8");
    approx(c[2], 0.0, 1e-12, "aliased imag");

    // Nyquist M=16 k=8 folds positive and negative frequencies (amplitude doubling).
    let t16: Vec<f64> = (0..16).map(|j| TAU * j as f64 / 16.0).collect();
    let k8: Vec<f64> = t16.iter().map(|&t| (8.0 * t).cos()).collect();
    encode_harmonics(&t16, &k8, None, &mut c).unwrap();
    approx(c[15], 1.0, 1e-12, "Nyquist Z_8 real folds to 1.0");

    // High-frequency k=12 outside 8-harmonic basis: truncation error is real.
    let field_k12 = |t: f64| 1.5 * (12.0 * t).cos();
    let t64: Vec<f64> = (0..64).map(|j| TAU * j as f64 / 64.0).collect();
    let v64: Vec<f64> = t64.iter().map(|&t| field_k12(t)).collect();
    encode_harmonics(&t64, &v64, None, &mut c).unwrap();
    assert!(coeffs_l2_diff(&c, &[0.0; 17]) < 1e-11);
    let trunc_err = max_reconstruction_err(&c, 720, field_k12);
    approx(
        trunc_err,
        1.5,
        1e-9,
        "k=12 truncation residual amplitude = 1.5",
    );
}

#[test]
#[allow(clippy::needless_range_loop)]
fn harmonic_rotation_origin_rebase_and_phase_continuity() {
    let terms = rich_bandlimited_terms();
    let thetas: Vec<f64> = (0..34).map(|j| TAU * j as f64 / 34.0).collect();
    let field = |t: f64| {
        0.7 + terms
            .iter()
            .map(|&(k, a, b)| a * (k as f64 * t).cos() + b * (k as f64 * t).sin())
            .sum::<f64>()
    };
    let vals: Vec<f64> = thetas.iter().map(|&t| field(t)).collect();
    let mut c0 = [0.0; 17];
    encode_harmonics(&thetas, &vals, None, &mut c0).unwrap();
    for &t0 in &[0.0, 0.37, -1.9, 2.9, TAU - 1e-9] {
        let cr = rotate_coeffs(&c0, t0);
        for j in 0..200 {
            let th = TAU * j as f64 / 200.0 - PI;
            approx(
                reconstruct(th, &cr),
                reconstruct(th - t0, &c0),
                1e-12,
                "rotation equivariance",
            );
        }
        // Z_1 phase shift equals -t0 wrapped continuously across branch cut.
        let z1_old = (c0[2], c0[1]);
        let z1_new = (cr[2], cr[1]);
        let ph_old = z1_old.0.atan2(z1_old.1);
        let ph_new = z1_new.0.atan2(z1_new.1);
        approx(
            delta_theta(ph_old, ph_new),
            delta_theta(0.0, -t0),
            1e-10,
            "wrapped phase continuity of Z_1",
        );
    }

    // Direct re-encode after rotating field origin matches rotate_coeffs.
    let t0 = 0.83;
    let vals_shift: Vec<f64> = thetas.iter().map(|&t| field(t - t0)).collect();
    let mut c_direct = [0.0; 17];
    encode_harmonics(&thetas, &vals_shift, None, &mut c_direct).unwrap();
    assert!(coeffs_l2_diff(&c_direct, &rotate_coeffs(&c0, t0)) < 1e-12);
}

#[test]
fn harmonic_repeated_drift_signed_cancellation_and_weak_channel() {
    // 100 encode/decode cycles at M=34 uniform angles: error stays bounded
    // (non-amplifying map), NOT a chaining tolerance explosion.
    let terms = rich_bandlimited_terms();
    let field = |t: f64| {
        1.1 + terms
            .iter()
            .map(|&(k, a, b)| a * (k as f64 * t).cos() + b * (k as f64 * t).sin())
            .sum::<f64>()
    };
    let thetas: Vec<f64> = (0..34).map(|j| TAU * j as f64 / 34.0).collect();
    let vals0: Vec<f64> = thetas.iter().map(|&t| field(t)).collect();
    let mut c = [0.0; 17];
    encode_harmonics(&thetas, &vals0, None, &mut c).unwrap();
    let truth = c;
    let mut cur_vals = vals0.clone();
    for _ in 0..100 {
        encode_harmonics(&thetas, &cur_vals, None, &mut c).unwrap();
        for (v, &t) in cur_vals.iter_mut().zip(thetas.iter()) {
            *v = reconstruct(t, &c);
        }
    }
    let mut c_final = [0.0; 17];
    encode_harmonics(&thetas, &cur_vals, None, &mut c_final).unwrap();
    let drift = coeffs_l2_diff(&c_final, &truth);
    assert!(drift < 1e-9, "100-cycle harmonic drift {drift}");

    // Signed cancellation: cos(theta) has zero DC mean yet strong signed lobes.
    let th17: Vec<f64> = (0..17).map(|j| TAU * j as f64 / 17.0).collect();
    let cos_t: Vec<f64> = th17.iter().map(|&t| t.cos()).collect();
    encode_harmonics(&th17, &cos_t, None, &mut c).unwrap();
    assert!(c[0].abs() < 1e-13, "scalar mean is zero");
    assert!(
        coeffs_l2_diff(&c, &analytic_coeffs(0.0, &[(1, 1.0, 0.0)])) < 1e-12,
        "harmonic preserves lobe"
    );

    // Weak channel (0.002 amplitude on DC=10) under THREE carriers:
    // (a) f64 samples, (b) BF16-rounded samples, (c) BF16-rounded 17 harmonic
    // coefficients (own coefficient lane). Compare recovery of weak cos(2t).
    let weak = |t: f64| 10.0 + 0.002 * (2.0 * t).cos();
    let tw: Vec<f64> = (0..34).map(|j| TAU * j as f64 / 34.0).collect();
    let vw: Vec<f64> = tw.iter().map(|&t| weak(t)).collect();
    let vw_bf16: Vec<f64> = vw.iter().map(|&x| bf16_round_f64(x)).collect();
    let mut c_f64 = [0.0; 17];
    let mut c_from_bf16 = [0.0; 17];
    encode_harmonics(&tw, &vw, None, &mut c_f64).unwrap();
    encode_harmonics(&tw, &vw_bf16, None, &mut c_from_bf16).unwrap();
    let mut c_bf16_lane = c_f64;
    for x in &mut c_bf16_lane {
        *x = bf16_round_f64(*x);
    }
    // Measure residual error after subtracting the true DC mean 10.0.
    let rmse_residual = |cc: &[f64; 17]| {
        let mut se = 0.0;
        for j in 0..360 {
            let t = TAU * j as f64 / 360.0;
            let est = reconstruct(t, cc) - c_f64[0]; // subtract true DC
            let true_res = 0.002 * (2.0 * t).cos();
            se += (est - true_res).powi(2);
        }
        (se / 360.0).sqrt()
    };
    let err_f64 = rmse_residual(&c_f64);
    let err_bf16_samples = rmse_residual(&c_from_bf16);
    let err_bf16_lane = rmse_residual(&c_bf16_lane);
    println!("WEAK_CHANNEL rmse f64={err_f64:.3e} bf16_samples={err_bf16_samples:.3e} bf16_coeff_lane={err_bf16_lane:.3e}");
    assert!(err_f64 < 1e-12);
    assert!(
        err_bf16_samples > 1e-5,
        "absolute BF16 samples destroy 0.002 weak channel on DC=10: {err_bf16_samples}"
    );
    // Own-lane harmonic BF16 coefficients preserve the weak channel far better
    // than BF16 quantization of DC-offset samples (mirrors NF weak-channel lesson).
    assert!(
        err_bf16_lane < err_bf16_samples * 0.25,
        "own coefficient lane {err_bf16_lane} vs sample bf16 {err_bf16_samples}"
    );
}

#[test]
fn harmonic_sampling_uniform_sunflower_logpolar_cartesian() {
    let terms: Vec<(usize, f64, f64)> = vec![
        (1, 0.9, -0.4),
        (2, -0.6, 0.5),
        (3, 0.45, 0.3),
        (5, -0.3, 0.2),
    ];
    let field = |t: f64| {
        0.4 + terms
            .iter()
            .map(|&(k, a, b)| a * (k as f64 * t).cos() + b * (k as f64 * t).sin())
            .sum::<f64>()
    };
    let truth = analytic_coeffs(0.4, &terms);
    let mut report = Vec::new();
    for m in [64usize, 256] {
        for scheme in [
            SamplingScheme::UniformCircular,
            SamplingScheme::SunflowerAngle,
            SamplingScheme::LogPolarSpiral,
            SamplingScheme::CartesianShell,
        ] {
            let mut th = vec![0.0; m];
            fill_sampling_angles(scheme, &mut th);
            let vals: Vec<f64> = th.iter().map(|&t| field(t)).collect();
            let mut c_u = [0.0; 17];
            encode_harmonics(&th, &vals, None, &mut c_u).unwrap();
            let mut w = vec![0.0; m];
            let mut order = vec![0usize; m];
            let vor = voronoi_periodic_weights_noalloc(&th, &mut w, &mut order);
            let err_v = if scheme == SamplingScheme::CartesianShell {
                // Square lattice shells contain collinear points (k,k) mapping
                // to identical polar angles -> Voronoi node quadrature REFUSES
                // coincident angles with typed DuplicateAngle (repeated angular
                // addressing vs distinct quadrature nodes!).
                assert_eq!(vor, Err(HarmRefusal::DuplicateAngle));
                f64::NAN
            } else {
                vor.unwrap();
                approx(w.iter().sum(), TAU, 1e-9, "Voronoi weights sum to 2PI");
                let mut c_v = [0.0; 17];
                encode_harmonics(&th, &vals, Some(&w), &mut c_v).unwrap();
                coeffs_l2_diff(&c_v, &truth)
            };
            let err_u = coeffs_l2_diff(&c_u, &truth);
            println!(
                "SAMPLING m={m} scheme={scheme:?} err_uniform={err_u:.4e} err_voronoi={err_v:.4e}"
            );
            report.push((scheme, err_u, err_v));
        }
        let u = report
            .iter()
            .find(|r| r.0 == SamplingScheme::UniformCircular)
            .unwrap()
            .1;
        let sun = report
            .iter()
            .find(|r| r.0 == SamplingScheme::SunflowerAngle)
            .unwrap()
            .1;
        let logp = report
            .iter()
            .find(|r| r.0 == SamplingScheme::LogPolarSpiral)
            .unwrap()
            .1;
        // Honest expectations: uniform circular trapezoidal rule is spectrally
        // accurate for bandlimited periodic fields and beats sunflower; sunflower
        // low-discrepancy beats naive unweighted Cartesian-shell clustering.
        assert!(u < 1e-11, "uniform trapezoidal exactness {u}");
        assert!(
            sun > u * 100.0,
            "sunflower NOT superior for 1D periodic Fourier quadrature: sun={sun} u={u}"
        );
        assert!(
            logp > sun,
            "unweighted clustered log-polar error exceeds sunflower"
        );
        report.clear();
    }
}
