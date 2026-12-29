// Witnesses for ECHOLOT numerical kernels (reference oracles + negative controls).

use observer_consume_lab::echolot::circ_harm::*;
use observer_consume_lab::echolot::echolot_c::*;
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
// Section 2 — virtual circular receptive field
// ============================================================================

#[test]
fn signed360_wraparound_and_non_360_sparse_lanes() {
    approx(delta_theta(0.0, TAU), 0.0, 1e-14, "0 vs 360 deg");
    approx(delta_theta(0.0, 0.0), 0.0, 1e-15, "0 vs 0");
    let deg = PI / 180.0;
    approx(
        delta_theta(179.0 * deg, -179.0 * deg),
        2.0 * deg,
        1e-12,
        "179 to -179 (=181) is +2 deg",
    );
    approx(
        delta_theta(-179.0 * deg, 179.0 * deg),
        -2.0 * deg,
        1e-12,
        "-179 to 179 is -2 deg",
    );
    assert!(delta_theta(0.0, PI) > 0.0);

    // Irregular non-360 lane geometry (23 lanes, not 360).
    let n = 23;
    let theta: Vec<f64> = (0..n)
        .map(|k| wrap_angle(0.17 * (k as f64) + 0.013 * (k * k) as f64))
        .collect();
    let s_in: Vec<f64> = (0..n).map(|k| (0.7 * k as f64).sin()).collect();
    let s_out: Vec<f64> = (0..n).map(|k| (0.3 * k as f64 + 0.4).cos()).collect();
    let missing = vec![false; n];
    let mut ai = vec![0.0; n];
    let mut ao = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut t = vec![0.0; n];
    let sum = compute_receptive(
        &theta, &s_in, &s_out, &missing, 2.0, 2.0, 7, 7, false, &mut ai, &mut ao, &mut d, &mut t,
    )
    .unwrap();
    assert_eq!(sum.lanes, 23);
    approx(
        ai.iter().sum::<f64>(),
        1.0,
        1e-13,
        "A_in sums to 1 over present",
    );
    approx(ao.iter().sum::<f64>(), 1.0, 1e-13, "A_out sums to 1");
    approx(
        sum.sum_d,
        0.0,
        1e-12,
        "sum(D) = m_in - m_out = 0 for equal masses",
    );
    approx(sum.sum_t, 4.0, 1e-12, "sum(T) = m_in + m_out");
}

#[test]
fn signed360_silence_vs_balanced_share_d_but_differ_t() {
    let n = 12;
    let theta: Vec<f64> = (0..n).map(|k| TAU * k as f64 / n as f64).collect();
    let s = vec![0.3; n];
    let missing = vec![false; n];
    let mut ai = vec![0.0; n];
    let mut ao = vec![0.0; n];
    let mut d1 = vec![0.0; n];
    let mut t1 = vec![0.0; n];
    let silence = compute_receptive(
        &theta, &s, &s, &missing, 1e-4, 1e-4, 1, 1, false, &mut ai, &mut ao, &mut d1, &mut t1,
    )
    .unwrap();
    let mut d2 = vec![0.0; n];
    let mut t2 = vec![0.0; n];
    let balanced = compute_receptive(
        &theta, &s, &s, &missing, 50.0, 50.0, 1, 1, false, &mut ai, &mut ao, &mut d2, &mut t2,
    )
    .unwrap();
    // D is identical (zero vector), yet T and regimes differ fundamentally.
    approx(silence.l1_d, balanced.l1_d, 1e-12, "identical zero D");
    assert!(silence.sum_t < 1e-3);
    assert!(balanced.sum_t > 99.0);
    assert_eq!(silence.classify(1e-3, 1e-6), CircularRegime::Silence);
    assert_eq!(
        balanced.classify(1e-3, 1e-6),
        CircularRegime::BalancedHighExchange
    );
}

#[test]
fn signed360_opposing_dominance_missing_and_unit_gates() {
    let deg = PI / 180.0;
    let theta: Vec<f64> = (0..36).map(|k| k as f64 * 10.0 * deg).collect();
    let missing = vec![false; 36];
    let mut ai = vec![0.0; 36];
    let mut ao = vec![0.0; 36];
    let mut d = vec![0.0; 36];
    let mut t = vec![0.0; 36];
    // Opposing displaced lobes: A_in peaked at 0 deg, A_out peaked at 180 deg.
    let s_in: Vec<f64> = theta.iter().map(|&th| 5.0 * th.cos()).collect();
    let s_out: Vec<f64> = theta.iter().map(|&th| -5.0 * th.cos()).collect();
    let opp = compute_receptive(
        &theta, &s_in, &s_out, &missing, 3.0, 3.0, 9, 9, false, &mut ai, &mut ao, &mut d, &mut t,
    )
    .unwrap();
    assert_eq!(
        opp.classify(1e-6, 1e-3),
        CircularRegime::OpposingDisplacedLobes
    );
    assert!(opp.l1_d > 1.0 && opp.sum_d.abs() < 1e-12);

    // Incoming dominance when m_in > m_out with same shape.
    let inc = compute_receptive(
        &theta, &s_in, &s_in, &missing, 5.0, 1.0, 9, 9, false, &mut ai, &mut ao, &mut d, &mut t,
    )
    .unwrap();
    assert_eq!(inc.classify(1e-6, 1e-3), CircularRegime::IncomingDominance);
    let out = compute_receptive(
        &theta, &s_in, &s_in, &missing, 1.0, 5.0, 9, 9, false, &mut ai, &mut ao, &mut d, &mut t,
    )
    .unwrap();
    assert_eq!(out.classify(1e-6, 1e-3), CircularRegime::OutgoingDominance);

    // Incomparable mass units refused before subtraction.
    let refusal = compute_receptive(
        &theta, &s_in, &s_in, &missing, 1.0, 1.0, 9, 10, false, &mut ai, &mut ao, &mut d, &mut t,
    );
    assert_eq!(refusal, Err(ReceptiveRefusal::IncomparableMassUnits));

    // Missing observations: strict mode refuses; partial mode flags Incomplete.
    let mut miss = missing.clone();
    miss[3] = true;
    miss[7] = true;
    assert_eq!(
        compute_receptive(
            &theta, &s_in, &s_out, &miss, 1.0, 1.0, 9, 9, false, &mut ai, &mut ao, &mut d, &mut t
        ),
        Err(ReceptiveRefusal::MissingObservations { missing: 2 })
    );
    let partial = compute_receptive(
        &theta, &s_in, &s_out, &miss, 1.0, 1.0, 9, 9, true, &mut ai, &mut ao, &mut d, &mut t,
    )
    .unwrap();
    assert_eq!(partial.missing, 2);
    assert_eq!(
        partial.classify(1e-6, 1e-3),
        CircularRegime::IncompleteMissingObservations
    );
    assert_eq!(ai[3], 0.0);
    assert!(partial.sum_d.is_finite());
}

#[test]
fn signed360_resultant_rotation_wrap_tracking() {
    let mk = |centre: f64| {
        let theta: Vec<f64> = (0..24)
            .map(|k| wrap_angle(centre - 0.3 + 0.6 * k as f64 / 23.0))
            .collect();
        let s = vec![0.0; 24];
        let missing = vec![false; 24];
        let mut ai = vec![0.0; 24];
        let mut ao = vec![0.0; 24];
        let mut d = vec![0.0; 24];
        let mut t = vec![0.0; 24];
        compute_receptive(
            &theta, &s, &s, &missing, 1.0, 1.0, 1, 1, false, &mut ai, &mut ao, &mut d, &mut t,
        )
        .unwrap()
    };
    let prev = mk(3.05);
    let next = mk(3.05 + 0.4); // crosses PI wrap
    let (rot_in, _) = resultant_rotation_delta(&prev, &next);
    approx(
        rot_in,
        0.4,
        1e-12,
        "wrapped rotation delta stays +0.4 not -5.88",
    );
}

// ============================================================================
// Section 3 — Echolot lagged coherence
// ============================================================================

/// Deterministic broadband complex signal (sum of 5 incommensurate tones).
fn broadband_z(t: usize) -> ComplexSample {
    let mut re = 0.0;
    let mut im = 0.0;
    for (k, w) in [0.173, 0.311, 0.507, 0.893, 1.271].iter().enumerate() {
        let phase = w * t as f64 + 0.37 * k as f64;
        re += (1.0 / (1 + k) as f64) * phase.cos();
        im += (1.0 / (1 + k) as f64) * phase.sin();
    }
    ComplexSample { re, im }
}

#[test]
fn echolot_broadband_delay_and_roundtrip_mode_gate() {
    let n = 1024;
    let delay = 7usize;
    let x: Vec<ComplexSample> = (0..n).map(broadband_z).collect();
    let y: Vec<ComplexSample> = (0..n)
        .map(|t| {
            if t >= delay {
                broadband_z(t - delay)
            } else {
                ComplexSample::default()
            }
        })
        .collect();
    let mut present = vec![true; n];
    for p in present.iter_mut().take(delay) {
        *p = false;
    }
    let lags: Vec<i32> = (-30..=30).collect();
    let mut out = vec![LagCoherence::default(); lags.len()];
    let summary = lagged_coherence(&x, &y, &present, &lags, 64, 8, &mut out).unwrap();
    assert_eq!(summary.best_tau, 7);
    assert!(summary.best_mag > 0.98, "best mag {}", summary.best_mag);
    assert!(summary.unexplained_energy < 0.05);
    assert!(
        summary.directional_asymmetry > 0.25,
        "mirror-lag asymmetry {}",
        summary.directional_asymmetry
    );
    assert!(summary.half_window_lag_diff < 0.5);
    assert!(
        summary.peak_to_competitor_ratio > 1.05,
        "broadband peak ratio {}",
        summary.peak_to_competitor_ratio
    );

    // Distance = v*tau/2 ONLY in active round-trip mode.
    let v = 340.0;
    let delay_s = 7.0 / 1000.0;
    approx(
        round_trip_distance(EchoMode::ActiveProbeRoundTrip, v, delay_s).unwrap(),
        1.19,
        1e-12,
        "round trip",
    );
    for m in [
        EchoMode::PassiveAmbient,
        EchoMode::KnownExternalExcitation,
        EchoMode::CounterfactualComputation,
    ] {
        assert_eq!(
            round_trip_distance(m, v, delay_s),
            Err(EchoRefusal::RoundTripRequiresActiveProbe)
        );
    }

    // Negative control: independent sources have low coherence.
    let x2: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample::from_polar(1.0, 0.231 * t as f64 + (0.71 * t as f64).sin() * 2.0))
        .collect();
    let y2: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample::from_polar(1.0, 0.619 * t as f64 + (1.13 * t as f64).sin() * 1.7))
        .collect();
    let s_ind = lagged_coherence(&x2, &y2, &vec![true; n], &lags, 64, 4, &mut out).unwrap();
    assert!(
        s_ind.best_mag < 0.25,
        "independent sources best mag {}",
        s_ind.best_mag
    );
}

#[test]
fn echolot_zero_energy_missing_and_overlap_contracts() {
    let n = 256;
    let x_zero = vec![ComplexSample::default(); n];
    let y: Vec<ComplexSample> = (0..n).map(broadband_z).collect();
    let all_present = vec![true; n];
    let lags = [-10, -5, 0, 5, 10, 200];
    let mut out = vec![LagCoherence::default(); lags.len()];
    let s = lagged_coherence(&x_zero, &y, &all_present, &lags, 64, 2, &mut out).unwrap();
    assert_eq!(s.best_mag, 0.0);
    assert!(s.zero_energy_lags > 0 && s.insufficient_overlap_lags > 0);
    for e in &out {
        assert!(e.mag.is_finite() && e.phase_rad.is_finite());
        assert!(e.mag <= 1.0);
    }

    // Missing samples reduce overlap; NaN at missing positions is ignored.
    let mut present = all_present.clone();
    let mut x_nan_missing = y.clone();
    for t in (0..n).step_by(4) {
        present[t] = false;
        x_nan_missing[t] = ComplexSample {
            re: f64::NAN,
            im: f64::NAN,
        };
    }
    let s_miss = lagged_coherence(
        &x_nan_missing,
        &y,
        &present,
        &lags[..5],
        10,
        2,
        &mut out[..5],
    )
    .unwrap();
    assert!(s_miss.best_mag.is_finite() && s_miss.best_mag <= 1.0 + 1e-12);
    assert!(out.iter().any(|e| e.overlap < n));

    // Non-finite PRESENT sample refused with typed error.
    present[12] = true;
    assert_eq!(
        lagged_coherence(
            &x_nan_missing,
            &y,
            &present,
            &lags[..5],
            10,
            2,
            &mut out[..5]
        ),
        Err(EchoRefusal::NonFiniteSample { index: 12 })
    );
}

#[test]
fn echolot_tone_periodic_ambiguity_vs_broadband() {
    let n = 2048;
    let period = 12.0;
    let omega = TAU / period;
    let tone: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample::from_polar(1.0, omega * t as f64))
        .collect();
    let delayed_tone: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample::from_polar(1.0, omega * (t as f64 - 3.0)))
        .collect();
    let lags: Vec<i32> = (-48..=48).collect();
    let mut out_tone = vec![LagCoherence::default(); lags.len()];
    let st = lagged_coherence(
        &tone,
        &delayed_tone,
        &vec![true; n],
        &lags,
        64,
        8,
        &mut out_tone,
    )
    .unwrap();
    // Pure tone peaks every period: competing peak has essentially equal magnitude.
    assert!(
        (st.peak_to_competitor_ratio - 1.0).abs() < 1e-3,
        "tone competitor ratio {}",
        st.peak_to_competitor_ratio
    );

    let bx: Vec<ComplexSample> = (0..n).map(broadband_z).collect();
    let by: Vec<ComplexSample> = (0..n)
        .map(|t| {
            if t >= 3 {
                broadband_z(t - 3)
            } else {
                ComplexSample::default()
            }
        })
        .collect();
    let mut out_bb = vec![LagCoherence::default(); lags.len()];
    let sb = lagged_coherence(&bx, &by, &vec![true; n], &lags, 64, 8, &mut out_bb).unwrap();
    assert_eq!(sb.best_tau, 3);
    println!(
        "TONE_VS_BB tone_ratio={} bb_ratio={}",
        st.peak_to_competitor_ratio, sb.peak_to_competitor_ratio
    );
    assert!(sb.peak_to_competitor_ratio > st.peak_to_competitor_ratio * 1.05);
}

#[test]
fn echolot_negative_controls_falsify_coherence_as_causality() {
    let n = 1500;
    let all = vec![true; n];
    let lags: Vec<i32> = (-40..=40).collect();
    let mut out = vec![LagCoherence::default(); lags.len()];

    // 1. Common hidden driver u drives x and y; no causal edge x -> y exists,
    // yet naive peak-|C| positive-lag rule infers one.
    let x_common: Vec<ComplexSample> = (0..n).map(broadband_z).collect();
    let y_common: Vec<ComplexSample> = (0..n)
        .map(|t| {
            if t >= 4 {
                broadband_z(t - 4)
            } else {
                ComplexSample::default()
            }
        })
        .collect();
    let present_from4: Vec<bool> = (0..n).map(|t| t >= 4).collect();
    let s_cd =
        lagged_coherence(&x_common, &y_common, &present_from4, &lags, 64, 4, &mut out).unwrap();
    let naive_detector_says_causal = s_cd.best_mag > 0.85 && s_cd.best_tau > 0;
    assert!(
        naive_detector_says_causal,
        "common-driver false attribution demonstrated"
    );
    assert_eq!(s_cd.best_tau, 4);

    // 2. Standing wave across a node: equal shape, pi phase flip, |C|=1 at lag 0,
    // directional lag asymmetry ~0 (no propagation).
    let x_sw: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample {
            re: (0.37 * t as f64).cos(),
            im: 0.0,
        })
        .collect();
    let y_sw: Vec<ComplexSample> = (0..n)
        .map(|t| ComplexSample {
            re: -0.8 * (0.37 * t as f64).cos(),
            im: 0.0,
        })
        .collect();
    let s_sw = lagged_coherence(&x_sw, &y_sw, &all, &lags, 64, 3, &mut out).unwrap();
    assert!(s_sw.best_mag > 0.999);
    assert!(
        s_sw.best_tau.abs() <= 1
            || (s_sw.rel_phase.abs() - PI).abs() < 1e-3
            || s_sw.rel_phase.abs() < 1e-3
    );
    assert!(
        s_sw.directional_asymmetry.abs() < 1e-6,
        "standing wave directional asymmetry {}",
        s_sw.directional_asymmetry
    );
    // Opposite sign lobes have relative phase PI at lag 0.
    let entry_lag0 = out[lags.iter().position(|&l| l == 0).unwrap()];
    approx(entry_lag0.mag, 1.0, 1e-12, "anti-phase |C|=1 at lag 0");
    approx(
        entry_lag0.phase_rad.abs(),
        PI,
        1e-9,
        "anti-phase relative phase PI",
    );

    // 3. Reversed label propagation: swapping x,y flips best lag sign.
    let s_rev =
        lagged_coherence(&y_common, &x_common, &present_from4, &lags, 64, 4, &mut out).unwrap();
    assert_eq!(
        s_rev.best_tau, -4,
        "swapping lanes reverses correlation lag sign"
    );

    // 4. Delayed feedback loop: x(t) = u(t) + 0.7 y(t-3), y(t) = x(t-2) (with
    // exogenous u). Closed-form scalar series -> complex real signals.
    let mut xs = vec![0.0f64; n];
    let mut ys = vec![0.0f64; n];
    for t in 0..n {
        let u = broadband_z(t).re * 0.4 + (0.83 * t as f64).sin();
        let y_prev = if t >= 3 { ys[t - 3] } else { 0.0 };
        let x_prev_y = if t >= 2 { xs[t - 2] } else { 0.0 };
        xs[t] = u + 0.6 * y_prev;
        ys[t] = 0.8 * x_prev_y;
    }
    let xc: Vec<ComplexSample> = xs
        .iter()
        .map(|&r| ComplexSample { re: r, im: 0.0 })
        .collect();
    let yc: Vec<ComplexSample> = ys
        .iter()
        .map(|&r| ComplexSample { re: r, im: 0.0 })
        .collect();
    let lags_fb: Vec<i32> = (-30..=30).collect();
    let mut out_fb = vec![LagCoherence::default(); lags_fb.len()];
    let s_fb = lagged_coherence(&xc, &yc, &all, &lags_fb, 128, 3, &mut out_fb).unwrap();
    let strong_lags = out_fb.iter().filter(|e| e.valid && e.mag > 0.7).count();
    assert!(
        strong_lags >= 2 || s_fb.peak_to_competitor_ratio < 2.0,
        "feedback produces multiple coherent lag peaks: count={strong_lags} ratio={}",
        s_fb.peak_to_competitor_ratio
    );
}
