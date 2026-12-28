//! Circular harmonic representation with 17 real coefficients:
//! 1 real DC coefficient plus 8 complex harmonic coefficients `Z_1..Z_8`
//! (16 reals). This mathematical representation is independent of the
//! physical BGZ17 `Base17` fixed-point octave-mean codec and of a buffer of
//! 17 raw angular samples.

use std::f64::consts::{PI, TAU};

pub const N_HARMONICS: usize = 8;
pub const N_REAL_COEFFS: usize = 17;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmRefusal {
    LengthMismatch,
    EmptyInput,
    NonFiniteInput { index: usize },
    NonPositiveOrZeroTotalWeight,
    DuplicateAngle,
}

/// `Z_k = sum_j w_j D(theta_j) exp(-i k theta_j) / sum_j w_j`.
///
/// Layout of `out`: `out[0] = Re Z_0`, and for `k = 1..=8`,
/// `out[2k - 1] = Re Z_k`, `out[2k] = Im Z_k`. With uniform weights on
/// `M >= 2k + 1` evenly spaced angles, `Z_k` is exact for a band-limited
/// trig polynomial of degree `<= k`.
pub fn encode_harmonics(
    thetas: &[f64],
    values: &[f64],
    weights: Option<&[f64]>,
    out: &mut [f64; N_REAL_COEFFS],
) -> Result<(), HarmRefusal> {
    let n = thetas.len();
    if n == 0 {
        return Err(HarmRefusal::EmptyInput);
    }
    if values.len() != n || weights.is_some_and(|w| w.len() != n) {
        return Err(HarmRefusal::LengthMismatch);
    }
    for i in 0..n {
        if !thetas[i].is_finite()
            || !values[i].is_finite()
            || weights.is_some_and(|w| !w[i].is_finite())
        {
            return Err(HarmRefusal::NonFiniteInput { index: i });
        }
    }
    let sum_w: f64 = match weights {
        Some(w) => w.iter().sum(),
        None => n as f64,
    };
    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(HarmRefusal::NonPositiveOrZeroTotalWeight);
    }
    let mut zr = [0.0f64; N_HARMONICS + 1];
    let mut zi = [0.0f64; N_HARMONICS + 1];
    for i in 0..n {
        let w = match weights {
            Some(ws) => ws[i] / sum_w,
            None => 1.0 / sum_w,
        };
        zr[0] += w * values[i];
        for k in 1..=N_HARMONICS {
            let ang = k as f64 * thetas[i];
            zr[k] += w * values[i] * ang.cos();
            zi[k] -= w * values[i] * ang.sin();
        }
    }
    out[0] = zr[0];
    for k in 1..=N_HARMONICS {
        out[2 * k - 1] = zr[k];
        out[2 * k] = zi[k];
    }
    Ok(())
}

/// Reconstruct `D(theta) = Z_0 + 2 * sum_{k=1..8} Re(Z_k exp(i k theta))`.
#[must_use]
pub fn reconstruct(theta: f64, coeffs: &[f64; N_REAL_COEFFS]) -> f64 {
    let mut acc = coeffs[0];
    for k in 1..=N_HARMONICS {
        let zr = coeffs[2 * k - 1];
        let zi = coeffs[2 * k];
        let ang = k as f64 * theta;
        acc += 2.0 * (zr * ang.cos() - zi * ang.sin());
    }
    acc
}

/// Rotate coefficients so that `reconstruct(theta, rotate_coeffs(c, t0))`
/// equals `reconstruct(theta - t0, c)` (origin shift by `t0`).
#[must_use]
pub fn rotate_coeffs(coeffs: &[f64; N_REAL_COEFFS], theta0: f64) -> [f64; N_REAL_COEFFS] {
    let mut out = *coeffs;
    for k in 1..=N_HARMONICS {
        let ang = k as f64 * theta0;
        let (cos_a, sin_a) = (ang.cos(), ang.sin());
        let zr = coeffs[2 * k - 1];
        let zi = coeffs[2 * k];
        out[2 * k - 1] = zr * cos_a + zi * sin_a;
        out[2 * k] = zi * cos_a - zr * sin_a;
    }
    out
}

#[must_use]
pub fn wrap_angle(x: f64) -> f64 {
    let r = x % TAU;
    if r < 0.0 {
        r + TAU
    } else {
        r
    }
}

/// Periodic Voronoi quadrature weights for non-uniformly spaced angles with
/// zero heap allocations. `order_scratch` (length >= n) holds an index
/// permutation sorted by wrapped angle. Weights sum to `2*PI`; a single angle
/// gets all of it.
pub fn voronoi_periodic_weights_noalloc(
    thetas: &[f64],
    weights_out: &mut [f64],
    order_scratch: &mut [usize],
) -> Result<(), HarmRefusal> {
    let n = thetas.len();
    if n == 0 {
        return Err(HarmRefusal::EmptyInput);
    }
    if weights_out.len() != n || order_scratch.len() < n {
        return Err(HarmRefusal::LengthMismatch);
    }
    for (i, &t) in thetas.iter().enumerate() {
        if !t.is_finite() {
            return Err(HarmRefusal::NonFiniteInput { index: i });
        }
        order_scratch[i] = i;
    }
    order_scratch[..n].sort_unstable_by(|&a, &b| {
        wrap_angle(thetas[a])
            .partial_cmp(&wrap_angle(thetas[b]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if n == 1 {
        weights_out[0] = TAU;
        return Ok(());
    }
    let ang = |pos: usize| -> f64 { wrap_angle(thetas[order_scratch[pos]]) };
    for pos in 0..n {
        let next = (pos + 1) % n;
        let mut gap = ang(next) - ang(pos);
        if gap < 0.0 {
            gap += TAU;
        }
        if gap <= 1e-13 {
            return Err(HarmRefusal::DuplicateAngle);
        }
    }
    for pos in 0..n {
        let prev = (pos + n - 1) % n;
        let next = (pos + 1) % n;
        let mut g_next = ang(next) - ang(pos);
        if g_next < 0.0 {
            g_next += TAU;
        }
        let mut g_prev = ang(pos) - ang(prev);
        if g_prev < 0.0 {
            g_prev += TAU;
        }
        weights_out[order_scratch[pos]] = 0.5 * (g_prev + g_next);
    }
    Ok(())
}

/// Angle sampling schemes for quadrature comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingScheme {
    UniformCircular,
    SunflowerAngle,
    LogPolarSpiral,
    CartesianShell,
}

#[must_use]
pub fn golden_angle_exact() -> f64 {
    PI * (3.0 - 5.0f64.sqrt())
}

/// Fill `out` with angles in `[0, TAU)` according to `scheme`.
pub fn fill_sampling_angles(scheme: SamplingScheme, out: &mut [f64]) {
    let n = out.len();
    match scheme {
        SamplingScheme::UniformCircular => {
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = TAU * (j as f64) / (n as f64);
            }
        }
        SamplingScheme::SunflowerAngle => {
            let alpha = golden_angle_exact();
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = wrap_angle((j as f64 + 1.0) * alpha);
            }
        }
        SamplingScheme::LogPolarSpiral => {
            // Quadratic angular compression theta_j = 0.85*TAU*(j/n)^2:
            // strictly inside [0, 0.85*TAU) (never wraps, so no duplicate
            // angles) with density clustered toward theta = 0, mimicking
            // non-uniform log-polar ring projection onto the angular circle.
            for (j, slot) in out.iter_mut().enumerate() {
                let frac = (j as f64) / (n as f64);
                *slot = 0.85 * TAU * frac * frac;
            }
        }
        SamplingScheme::CartesianShell => {
            let mut written = 0usize;
            let mut shell = 1i32;
            while written < n {
                let s = shell;
                for x in -s..s {
                    if written < n {
                        out[written] = wrap_angle((-s as f64).atan2(x as f64));
                        written += 1;
                    }
                }
                for y in -s..s {
                    if written < n {
                        out[written] = wrap_angle((y as f64).atan2(s as f64));
                        written += 1;
                    }
                }
                for x in (-s + 1..=s).rev() {
                    if written < n {
                        out[written] = wrap_angle((s as f64).atan2(x as f64));
                        written += 1;
                    }
                }
                for y in (-s + 1..=s).rev() {
                    if written < n {
                        out[written] = wrap_angle((y as f64).atan2(-s as f64));
                        written += 1;
                    }
                }
                shell += 1;
            }
        }
    }
}

/// Exact `Z_k` layout for a field built from `dc + sum [a_k cos(k theta) + b_k sin(k theta)]`.
/// Terms with the same `k` add up.
pub fn analytic_coeffs(dc: f64, terms: &[(usize, f64, f64)]) -> [f64; N_REAL_COEFFS] {
    let mut c = [0.0f64; N_REAL_COEFFS];
    c[0] = dc;
    for &(k, a, b) in terms {
        if (1..=N_HARMONICS).contains(&k) {
            c[2 * k - 1] += 0.5 * a;
            c[2 * k] -= 0.5 * b;
        }
    }
    c
}

#[must_use]
pub fn coeffs_l2_diff(a: &[f64; N_REAL_COEFFS], b: &[f64; N_REAL_COEFFS]) -> f64 {
    let mut s = 0.0;
    for i in 0..N_REAL_COEFFS {
        s += (a[i] - b[i]) * (a[i] - b[i]);
    }
    s.sqrt()
}

/// Max absolute reconstruction error of `coeffs` vs an arbitrary reference
/// evaluator on a dense uniform test ring (test/evaluation helper). NaN if any
/// error is NaN, so that no accuracy bound accepts it.
pub fn max_reconstruction_err<F: Fn(f64) -> f64>(
    coeffs: &[f64; N_REAL_COEFFS],
    grid: usize,
    field: F,
) -> f64 {
    let mut worst = 0.0f64;
    for j in 0..grid {
        let t = TAU * (j as f64) / (grid as f64);
        let e = (reconstruct(t, coeffs) - field(t)).abs();
        if e.is_nan() {
            return f64::NAN;
        }
        if e > worst {
            worst = e;
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_sign_of_the_total_weight_matters() {
        let th: [f64; 17] = std::array::from_fn(|j| TAU * j as f64 / 17.0);
        let v = th.map(|t| 2.0 + t.cos());
        let encode = |w: f64| {
            let mut out = [0.0; N_REAL_COEFFS];
            encode_harmonics(&th, &v, Some(&[w; 17]), &mut out).map(|()| out)
        };
        let one = encode(1.0).unwrap();
        for w in [1e-18, 1e-300, 1e18] {
            assert!(coeffs_l2_diff(&encode(w).unwrap(), &one) < 1e-14, "{w}");
        }
        for w in [0.0, -1.0] {
            assert_eq!(encode(w), Err(HarmRefusal::NonPositiveOrZeroTotalWeight));
        }
    }

    #[test]
    fn one_node_gets_the_whole_circle_and_two_equal_ones_are_refused() {
        let mut w = [0.0];
        voronoi_periodic_weights_noalloc(&[1.0], &mut w, &mut [0]).unwrap();
        assert_eq!(w, [TAU]);
        let r = voronoi_periodic_weights_noalloc(&[1.0, 1.0 + TAU], &mut [0.0; 2], &mut [0; 2]);
        assert_eq!(r, Err(HarmRefusal::DuplicateAngle));
    }

    #[test]
    fn repeated_terms_add_up() {
        let two = analytic_coeffs(0.5, &[(1, 1.0, 4.0), (1, 2.0, -1.0), (3, 1.0, 0.0)]);
        assert_eq!(two, analytic_coeffs(0.5, &[(1, 3.0, 3.0), (3, 1.0, 0.0)]));
        assert_eq!(two[1..3], [1.5, -1.5]);
    }

    #[test]
    fn a_nan_error_is_not_reported_as_zero() {
        let zero = [0.0; N_REAL_COEFFS];
        assert!(max_reconstruction_err(&zero, 8, |_| f64::NAN).is_nan());
        assert!(
            max_reconstruction_err(&zero, 8, |t| if t > 3.0 { f64::NAN } else { 1.0 }).is_nan()
        );
        assert_eq!(max_reconstruction_err(&zero, 8, |_| -1.0), 1.0);
    }
}
