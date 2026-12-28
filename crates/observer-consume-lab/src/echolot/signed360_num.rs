//! Numerical bidirectional circular receptive-field fold (`A_in`, `A_out`,
//! `D`, `T`) over a virtual angular coordinate, distinct from any fixed-size
//! wire encoding and from sparse physical lane counts.

use std::f64::consts::{PI, TAU};

/// Why a circular receptive-field fold refused to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceptiveRefusal {
    LengthMismatch,
    NonFiniteInput {
        lane: usize,
    },
    /// Incoming and outgoing mass scales do not share a comparable unit tag.
    IncomparableMassUnits,
    NonPositiveMassScale,
    MissingObservations {
        missing: usize,
    },
}

/// Angular separation `atan2(sin(b - a), cos(b - a))` in `(-PI, PI]`.
///
/// Wraps across `+/-PI` and `0`/`2PI` without discontinuity.
pub fn delta_theta(a: f64, b: f64) -> f64 {
    let d = b - a;
    d.sin().atan2(d.cos())
}

/// Classification of a circular exchange regime. Missing observations
/// suppress a hard classification unless partial evaluation was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircularRegime {
    Silence,
    BalancedHighExchange,
    IncomingDominance,
    OutgoingDominance,
    OpposingDisplacedLobes,
    AngularlyShiftedExchange,
    IncompleteMissingObservations,
}

/// Summary that retains total exchange mass `sum(T)` and unnormalized
/// per-direction mass summaries alongside `sum(D)`, so regimes that share
/// the same `D` vector remain distinguishable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReceptiveSummary {
    pub lanes: usize,
    pub missing: usize,
    pub m_in: f64,
    pub m_out: f64,
    pub l1_d: f64,
    pub sum_d: f64,
    pub sum_t: f64,
    pub resultant_phase_in: f64,
    pub resultant_phase_out: f64,
    pub resultant_mag_in: f64,
    pub resultant_mag_out: f64,
}

impl ReceptiveSummary {
    /// Relative net imbalance `|sum(D)| / sum(T)` and relative cancellation
    /// `l1_d / sum(T)` (0 = pure overlap, large = displaced/opposing lobes).
    pub fn relative_imbalance(&self) -> f64 {
        if self.sum_t > 0.0 {
            self.sum_d.abs() / self.sum_t
        } else {
            0.0
        }
    }

    pub fn relative_l1_d(&self) -> f64 {
        if self.sum_t > 0.0 {
            self.l1_d / self.sum_t
        } else {
            0.0
        }
    }

    /// Classify with explicit thresholds: `silence_tol` on absolute `sum(T)`
    /// (in declared mass units) and `rel_tol` on relative ratios.
    ///
    /// Without a net imbalance, `l1_d / sum(T)` decides: up to `rel_tol` the
    /// lobes overlap (`BalancedHighExchange`), up to twice that they are
    /// `AngularlyShiftedExchange`, beyond it `OpposingDisplacedLobes`.
    pub fn classify(&self, silence_tol: f64, rel_tol: f64) -> CircularRegime {
        if self.missing > 0 {
            return CircularRegime::IncompleteMissingObservations;
        }
        if self.sum_t <= silence_tol {
            return CircularRegime::Silence;
        }
        let imb = self.relative_imbalance();
        let l1_rel = self.relative_l1_d();
        if l1_rel <= rel_tol && imb <= rel_tol {
            return CircularRegime::BalancedHighExchange;
        }
        if l1_rel > 2.0 * rel_tol && imb <= rel_tol {
            return CircularRegime::OpposingDisplacedLobes;
        }
        if imb > rel_tol {
            return if self.sum_d > 0.0 {
                CircularRegime::IncomingDominance
            } else {
                CircularRegime::OutgoingDominance
            };
        }
        CircularRegime::AngularlyShiftedExchange
    }
}

/// Compute `A_in`, `A_out` by stable softmax over non-missing lanes only,
/// then `D_k = m_in*A_in[k] - m_out*A_out[k]` and `T_k = m_in*A_in[k] + m_out*A_out[k]`.
///
/// `m_in` and `m_out` are explicit mass scales in comparable units
/// (`unit_in == unit_out` is required). Even when units match, `D` is a
/// difference of normalized weighted masses in the declared model units,
/// NOT a measured physical net flux. Missing lanes receive `d = 0, t = 0`
/// in the output buffers and are counted in `summary.missing`; set
/// `allow_partial = false` to refuse whenever any lane is missing.
#[allow(clippy::too_many_arguments)]
pub fn compute_receptive(
    theta: &[f64],
    s_in: &[f64],
    s_out: &[f64],
    missing: &[bool],
    m_in: f64,
    m_out: f64,
    unit_in: u32,
    unit_out: u32,
    allow_partial: bool,
    a_in_out: &mut [f64],
    a_out_out: &mut [f64],
    d_out: &mut [f64],
    t_out: &mut [f64],
) -> Result<ReceptiveSummary, ReceptiveRefusal> {
    let n = theta.len();
    if s_in.len() != n
        || s_out.len() != n
        || missing.len() != n
        || a_in_out.len() != n
        || a_out_out.len() != n
        || d_out.len() != n
        || t_out.len() != n
    {
        return Err(ReceptiveRefusal::LengthMismatch);
    }
    if unit_in != unit_out {
        return Err(ReceptiveRefusal::IncomparableMassUnits);
    }
    if !m_in.is_finite() || !m_out.is_finite() || m_in <= 0.0 || m_out <= 0.0 {
        return Err(ReceptiveRefusal::NonPositiveMassScale);
    }
    for i in 0..n {
        if !theta[i].is_finite() {
            return Err(ReceptiveRefusal::NonFiniteInput { lane: i });
        }
        if !missing[i] && (!s_in[i].is_finite() || !s_out[i].is_finite()) {
            return Err(ReceptiveRefusal::NonFiniteInput { lane: i });
        }
    }
    let missing_count = missing.iter().filter(|&&m| m).count();
    if missing_count == n {
        return Err(ReceptiveRefusal::MissingObservations {
            missing: missing_count,
        });
    }
    if missing_count > 0 && !allow_partial {
        return Err(ReceptiveRefusal::MissingObservations {
            missing: missing_count,
        });
    }

    let mut max_in = f64::NEG_INFINITY;
    let mut max_out = f64::NEG_INFINITY;
    for i in 0..n {
        if !missing[i] {
            max_in = max_in.max(s_in[i]);
            max_out = max_out.max(s_out[i]);
        }
    }
    let mut z_in = 0.0;
    let mut z_out = 0.0;
    for i in 0..n {
        if missing[i] {
            a_in_out[i] = 0.0;
            a_out_out[i] = 0.0;
        } else {
            a_in_out[i] = (s_in[i] - max_in).exp();
            a_out_out[i] = (s_out[i] - max_out).exp();
            z_in += a_in_out[i];
            z_out += a_out_out[i];
        }
    }

    let mut l1_d = 0.0;
    let mut sum_d = 0.0;
    let mut sum_t = 0.0;
    let mut ri_re = 0.0;
    let mut ri_im = 0.0;
    let mut ro_re = 0.0;
    let mut ro_im = 0.0;
    for i in 0..n {
        if missing[i] {
            d_out[i] = 0.0;
            t_out[i] = 0.0;
            continue;
        }
        a_in_out[i] /= z_in;
        a_out_out[i] /= z_out;
        let ai = m_in * a_in_out[i];
        let ao = m_out * a_out_out[i];
        d_out[i] = ai - ao;
        t_out[i] = ai + ao;
        l1_d += d_out[i].abs();
        sum_d += d_out[i];
        sum_t += t_out[i];
        ri_re += a_in_out[i] * theta[i].cos();
        ri_im += a_in_out[i] * theta[i].sin();
        ro_re += a_out_out[i] * theta[i].cos();
        ro_im += a_out_out[i] * theta[i].sin();
    }

    Ok(ReceptiveSummary {
        lanes: n,
        missing: missing_count,
        m_in,
        m_out,
        l1_d,
        sum_d,
        sum_t,
        resultant_phase_in: ri_im.atan2(ri_re),
        resultant_phase_out: ro_im.atan2(ro_re),
        resultant_mag_in: (ri_re * ri_re + ri_im * ri_im).sqrt(),
        resultant_mag_out: (ro_re * ro_re + ro_im * ro_im).sqrt(),
    })
}

/// Track angular displacement of the incoming/outgoing resultant direction
/// between two time-adjacent summaries (uses wrapped `delta_theta`).
pub fn resultant_rotation_delta(prev: &ReceptiveSummary, next: &ReceptiveSummary) -> (f64, f64) {
    (
        delta_theta(prev.resultant_phase_in, next.resultant_phase_in),
        delta_theta(prev.resultant_phase_out, next.resultant_phase_out),
    )
}

/// Wrap radians to `[0, 2*PI)`.
pub fn wrap_tau(x: f64) -> f64 {
    let r = x % TAU;
    if r < 0.0 {
        r + TAU
    } else {
        r
    }
}

/// Half of `PI` helper used in fixtures.
pub const HALF_PI: f64 = PI * 0.5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_bands_have_one_label_each() {
        let label = |l1_rel: f64, imbalance: f64| {
            ReceptiveSummary {
                lanes: 4,
                missing: 0,
                m_in: 1.0,
                m_out: 1.0,
                l1_d: 2.0 * l1_rel,
                sum_d: 2.0 * imbalance,
                sum_t: 2.0,
                resultant_phase_in: 0.0,
                resultant_phase_out: 0.0,
                resultant_mag_in: 0.0,
                resultant_mag_out: 0.0,
            }
            .classify(1e-9, 0.125)
        };
        assert_eq!(label(0.125, 0.0), CircularRegime::BalancedHighExchange);
        assert_eq!(label(0.1875, 0.0), CircularRegime::AngularlyShiftedExchange);
        assert_eq!(label(0.25, 0.0), CircularRegime::AngularlyShiftedExchange);
        assert_eq!(label(0.26, 0.0), CircularRegime::OpposingDisplacedLobes);
        assert_eq!(label(0.1875, 0.1875), CircularRegime::IncomingDominance);
        assert_eq!(label(0.1875, -0.1875), CircularRegime::OutgoingDominance);
    }
}
