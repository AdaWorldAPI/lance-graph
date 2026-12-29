//! Lagged complex cross-correlation (`Echolot`) kernels over borrowed signal
//! slices and caller scratch, with explicit missing-sample, zero-energy and
//! observation-mode separation.

/// A complex sample (`z = a * exp(i*phi)`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ComplexSample {
    pub re: f64,
    pub im: f64,
}

impl ComplexSample {
    #[must_use]
    pub fn from_polar(a: f64, phi: f64) -> Self {
        Self {
            re: a * phi.cos(),
            im: a * phi.sin(),
        }
    }

    #[must_use]
    pub fn conj_mul(self, other: Self) -> (f64, f64) {
        // conj(x) * y = (xr*yr + xi*yi, xr*yi - xi*yr)
        (
            self.re * other.re + self.im * other.im,
            self.re * other.im - self.im * other.re,
        )
    }

    #[must_use]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Four observation modes that must never be conflated. Only active emitted
/// round-trip probes license the `distance = velocity * delay / 2` formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EchoMode {
    PassiveAmbient,
    KnownExternalExcitation,
    ActiveProbeRoundTrip,
    CounterfactualComputation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EchoRefusal {
    LengthMismatch,
    NonFiniteSample { index: usize },
    OutputLengthTooShort { needed: usize, got: usize },
    NonPositiveMinOverlap,
    RoundTripRequiresActiveProbe,
    InvalidVelocityOrDelay,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagCoherence {
    pub tau: i32,
    pub mag: f64,
    pub phase_rad: f64,
    pub overlap: usize,
    pub valid: bool,
}

impl Default for LagCoherence {
    fn default() -> Self {
        Self {
            tau: 0,
            mag: 0.0,
            phase_rad: 0.0,
            overlap: 0,
            valid: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoherenceSummary {
    pub best_tau: i32,
    pub best_mag: f64,
    pub rel_phase: f64,
    /// Coherence magnitude at best lag `tau*` minus magnitude at mirror lag
    /// `-tau*` (`0` when `tau* == 0`). Contrast with max-over-all-positive vs
    /// max-over-all-negative lags, which picks up unrelated side-lobes.
    pub directional_asymmetry: f64,
    pub unexplained_energy: f64,
    /// Ratio of best magnitude to the strongest competing peak outside
    /// `guard_samples` of the best lag (1.0 = pure periodic ambiguity).
    pub peak_to_competitor_ratio: f64,
    pub competitor_tau: i32,
    /// Absolute difference in best lag estimated on first vs second half
    /// of the overlapping time window (window stability measure), or `-1.0`
    /// when either half has no valid lag.
    pub half_window_lag_diff: f64,
    pub zero_energy_lags: usize,
    pub insufficient_overlap_lags: usize,
}

#[inline]
fn present_at(present: &[bool], idx: isize, n: usize) -> Option<usize> {
    if idx < 0 || idx >= n as isize {
        return None;
    }
    let u = idx as usize;
    if present[u] {
        Some(u)
    } else {
        None
    }
}

/// The power of two that brings `largest` into `[1, 2)`. Scaling by it rounds
/// nothing (subnormal results aside) and keeps the squared sums in range;
/// coherence does not depend on it.
fn unit_scale(largest: f64) -> f64 {
    if largest == 0.0 {
        return 1.0;
    }
    // Within the exponents whose reciprocal is finite and normal.
    2f64.powi(-(largest.log2().floor() as i32).clamp(-1000, 1000))
}

/// `(re, im, magnitude)` of the coherence at `tau`, with the overlap. `None`
/// when no pair is shared or one side has no energy there. Only the pairs of
/// this overlap set the scale, so a large sample outside it has no effect.
fn coherence_at(
    x: &[ComplexSample],
    y: &[ComplexSample],
    present: &[bool],
    tau: i32,
) -> (Option<(f64, f64, f64)>, usize) {
    let n = x.len();
    let pairs = || {
        (0..n as isize).filter_map(|t| {
            let i0 = present_at(present, t, n)?;
            let i1 = present_at(present, t + tau as isize, n)?;
            Some((x[i0], y[i1]))
        })
    };
    let larger = |m: f64, z: ComplexSample| m.max(z.re.abs()).max(z.im.abs());
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    let mut overlap = 0usize;
    for (xs, ys) in pairs() {
        max_x = larger(max_x, xs);
        max_y = larger(max_y, ys);
        overlap += 1;
    }
    let (kx, ky) = (unit_scale(max_x), unit_scale(max_y));
    let by = |z: ComplexSample, k: f64| ComplexSample {
        re: z.re * k,
        im: z.im * k,
    };
    let (mut s_re, mut s_im, mut ex, mut ey) = (0.0, 0.0, 0.0, 0.0);
    for (xs, ys) in pairs() {
        let (xs, ys) = (by(xs, kx), by(ys, ky));
        let (cr, ci) = xs.conj_mul(ys);
        s_re += cr;
        s_im += ci;
        ex += xs.norm_sq();
        ey += ys.norm_sq();
    }
    if overlap == 0 || ex == 0.0 || ey == 0.0 {
        return (None, overlap);
    }
    let denom = (ex * ey).sqrt();
    let mag = (s_re * s_re + s_im * s_im).sqrt() / denom;
    (Some((s_re / denom, s_im / denom, mag)), overlap)
}

/// The lag with the largest magnitude, if any lag has enough overlap and energy.
fn best_lag_in_range(
    x: &[ComplexSample],
    y: &[ComplexSample],
    present: &[bool],
    lags: &[i32],
    min_overlap: usize,
) -> Option<i32> {
    let mut best: Option<(i32, f64)> = None;
    for &tau in lags {
        let (Some((_, _, mag)), overlap) = coherence_at(x, y, present, tau) else {
            continue;
        };
        if overlap >= min_overlap && best.is_none_or(|(_, m)| mag > m) {
            best = Some((tau, mag));
        }
    }
    best.map(|(tau, _)| tau)
}

/// Compute `C_ij(tau)` for each requested lag into caller-owned `out`.
///
/// Overlapping pairs require BOTH endpoints present (`present[t]` and
/// `present[t + tau]`). Cauchy-Schwarz over the shared overlap guarantees
/// `mag <= 1`. Zero-energy or insufficient-overlap lags are marked
/// `valid = false` with `mag = 0` (never NaN and never treated as evidence of
/// independence). Pure phase coherence at a peak is correlation only.
pub fn lagged_coherence(
    x: &[ComplexSample],
    y: &[ComplexSample],
    present: &[bool],
    lags: &[i32],
    min_overlap: usize,
    guard_samples: i32,
    out: &mut [LagCoherence],
) -> Result<CoherenceSummary, EchoRefusal> {
    if x.len() != y.len() || x.len() != present.len() {
        return Err(EchoRefusal::LengthMismatch);
    }
    if out.len() < lags.len() {
        return Err(EchoRefusal::OutputLengthTooShort {
            needed: lags.len(),
            got: out.len(),
        });
    }
    if min_overlap == 0 {
        return Err(EchoRefusal::NonPositiveMinOverlap);
    }
    for (i, &p) in present.iter().enumerate() {
        if p && (!x[i].re.is_finite()
            || !x[i].im.is_finite()
            || !y[i].re.is_finite()
            || !y[i].im.is_finite())
        {
            return Err(EchoRefusal::NonFiniteSample { index: i });
        }
    }

    let mut best_idx: Option<usize> = None;
    let mut best_mag = -1.0f64;
    let mut pos_best = 0.0f64;
    let mut neg_best = 0.0f64;
    let mut zero_energy_lags = 0usize;
    let mut insufficient = 0usize;

    for (idx, &tau) in lags.iter().enumerate() {
        let (coherence, overlap) = coherence_at(x, y, present, tau);
        let valid_overlap = overlap >= min_overlap;
        let is_valid = valid_overlap && coherence.is_some();
        let (cr, ci, mag) = coherence.unwrap_or_default();
        if !valid_overlap {
            insufficient += 1;
        } else if !is_valid {
            zero_energy_lags += 1;
        }
        out[idx] = LagCoherence {
            tau,
            mag: if is_valid { mag } else { 0.0 },
            phase_rad: if is_valid { ci.atan2(cr) } else { 0.0 },
            overlap,
            valid: is_valid,
        };
        if is_valid {
            if tau > 0 {
                pos_best = pos_best.max(mag);
            } else if tau < 0 {
                neg_best = neg_best.max(mag);
            }
            if mag > best_mag {
                best_mag = mag;
                best_idx = Some(idx);
            }
        }
    }

    let Some(bi) = best_idx else {
        return Ok(CoherenceSummary {
            best_tau: 0,
            best_mag: 0.0,
            rel_phase: 0.0,
            directional_asymmetry: pos_best - neg_best,
            unexplained_energy: 1.0,
            peak_to_competitor_ratio: 0.0,
            competitor_tau: 0,
            half_window_lag_diff: -1.0,
            zero_energy_lags,
            insufficient_overlap_lags: insufficient,
        });
    };

    let best_tau = out[bi].tau;
    let mut comp_mag = 0.0f64;
    let mut comp_tau = best_tau;
    for entry in out.iter().take(lags.len()) {
        if entry.valid && (entry.tau - best_tau).abs() > guard_samples && entry.mag > comp_mag {
            comp_mag = entry.mag;
            comp_tau = entry.tau;
        }
    }
    let peak_ratio = if comp_mag > 0.0 {
        out[bi].mag / comp_mag
    } else {
        f64::INFINITY
    };

    // Window-split stability: compare best lag on each half of the samples.
    let n = x.len();
    let half = n / 2;
    let lag_diff = if half >= min_overlap && n - half >= min_overlap {
        let best = |r: std::ops::Range<usize>| {
            best_lag_in_range(&x[r.clone()], &y[r.clone()], &present[r], lags, min_overlap)
        };
        match (best(0..half), best(half..n)) {
            (Some(t1), Some(t2)) => f64::from((t1 - t2).unsigned_abs()),
            _ => -1.0,
        }
    } else {
        -1.0
    };

    Ok(CoherenceSummary {
        best_tau,
        best_mag: out[bi].mag,
        rel_phase: out[bi].phase_rad,
        directional_asymmetry: if best_tau == 0 {
            0.0
        } else {
            let mirror = coherence_at(x, y, present, -best_tau).0;
            out[bi].mag - mirror.map_or(0.0, |(_, _, mag)| mag)
        },
        unexplained_energy: (1.0 - out[bi].mag * out[bi].mag).max(0.0),
        peak_to_competitor_ratio: peak_ratio,
        competitor_tau: comp_tau,
        half_window_lag_diff: lag_diff,
        zero_energy_lags,
        insufficient_overlap_lags: insufficient,
    })
}

/// Compute range ONLY for an active emitted round-trip probe:
/// `distance = velocity * delay_s / 2`. Passive, externally-driven and
/// counterfactual modes are explicitly refused.
pub fn round_trip_distance(
    mode: EchoMode,
    velocity: f64,
    delay_s: f64,
) -> Result<f64, EchoRefusal> {
    if mode != EchoMode::ActiveProbeRoundTrip {
        return Err(EchoRefusal::RoundTripRequiresActiveProbe);
    }
    if !velocity.is_finite() || velocity <= 0.0 || !delay_s.is_finite() || delay_s <= 0.0 {
        return Err(EchoRefusal::InvalidVelocityOrDelay);
    }
    Ok(velocity * delay_s / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(n: usize, amp: f64) -> Vec<ComplexSample> {
        (0..n)
            .map(|t| ComplexSample::from_polar(amp, 0.3 * (t * t) as f64))
            .collect()
    }

    /// The summary and the entry at the best lag, over lags -3..=3.
    fn run(x: &[ComplexSample], y: &[ComplexSample]) -> (CoherenceSummary, Vec<LagCoherence>) {
        let lags: Vec<i32> = (-3..=3).collect();
        let mut out = vec![LagCoherence::default(); lags.len()];
        let s = lagged_coherence(x, y, &vec![true; x.len()], &lags, 4, 0, &mut out).unwrap();
        (s, out)
    }

    #[test]
    fn coherence_does_not_depend_on_the_amplitude() {
        let (x, y) = (tone(32, 1.0), tone(32, 1.0));
        let want = run(&x, &y);
        assert_eq!(want.0.best_tau, 0);
        assert!((want.0.best_mag - 1.0).abs() < 1e-12);
        // Powers of two scale the samples exactly, so the results are equal.
        for e in [-900, -300, 300, 900] {
            let by = |z: &[ComplexSample], k: f64| -> Vec<ComplexSample> {
                z.iter()
                    .map(|s| ComplexSample {
                        re: s.re * k,
                        im: s.im * k,
                    })
                    .collect()
            };
            assert_eq!(
                run(&by(&x, 2f64.powi(e)), &by(&y, 2f64.powi(-e))),
                want,
                "2^{e}"
            );
        }
    }

    #[test]
    fn a_large_sample_outside_the_overlap_has_no_effect() {
        let mut x = [ComplexSample { re: 1.0, im: 0.0 }; 8];
        let mut y = x;
        x[7].re = 1e100;
        y[0].re = 1e100;
        let mut out = [LagCoherence::default()];
        let s = lagged_coherence(&x, &y, &[true; 8], &[1], 2, 0, &mut out).unwrap();
        assert!(out[0].valid);
        assert_eq!((s.best_tau, s.best_mag, s.rel_phase), (1, 1.0, 0.0));
    }

    #[test]
    fn a_half_without_a_valid_lag_gives_no_stability() {
        let z = [ComplexSample { re: 1.0, im: 0.0 }; 8];
        let diff = |lag: i32| {
            let mut out = [LagCoherence::default()];
            let s = lagged_coherence(&z, &z, &[true; 8], &[lag], 2, 0, &mut out).unwrap();
            assert!(out[0].valid);
            s.half_window_lag_diff
        };
        assert_eq!(diff(4), -1.0); // four samples per half share no pair at lag 4
        assert_eq!(diff(1), 0.0);
        // Enough overlap, but no energy in the second half.
        let mut half = z;
        half[4..].fill(ComplexSample::default());
        let mut out = [LagCoherence::default()];
        let s = lagged_coherence(&half, &half, &[true; 8], &[0], 2, 0, &mut out).unwrap();
        assert_eq!((s.best_tau, s.half_window_lag_diff), (0, -1.0));
    }
}
