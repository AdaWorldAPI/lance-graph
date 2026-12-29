//! Selectable motor coordination primitives (part of coordination state C).
//! n-lag exponential chain ported from the public Face session offer (comment 3b85046a)
//! plus the four equal-rise gestures and lead times of `musica_motor.py`.
//! All rise times are explicit violin-side parameters (e.g. 0.02–0.16 s); no facial
//! time constants are imported and there are no runtime dependencies.

pub const MAX_CURVE_STAGES: usize = 4;

/// (10%, 50%, 90%) reach times in units of one lag's time constant tau (verbatim 5-decimal table from the offer).
#[allow(clippy::approx_constant)]
pub const REACH: [(f64, f64, f64); 4] = [
    (0.10536, 0.69315, 2.30259),
    (0.53181, 1.67835, 3.88972),
    (1.10207, 2.67406, 5.32232),
    (1.74477, 3.67206, 6.68078),
];

const FACT: [f64; 4] = [1.0, 1.0, 2.0, 6.0];

pub fn tau_for(rise_s: f64, n_stages: usize) -> f64 {
    let n = n_stages.clamp(1, MAX_CURVE_STAGES);
    let (r10, _, r90) = REACH[n - 1];
    rise_s / (r90 - r10)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curve {
    pub goal: f64,
    pub gap: [f64; MAX_CURVE_STAGES],
    pub t0: f64,
    pub tau: f64,
    pub n_stages: usize,
}

impl Curve {
    pub fn new(at: f64, n_stages: usize, rise_s: f64) -> Self {
        let n = n_stages.clamp(1, MAX_CURVE_STAGES);
        Self {
            goal: at,
            gap: [0.0; MAX_CURVE_STAGES],
            t0: 0.0,
            tau: tau_for(rise_s, n),
            n_stages: n,
        }
    }

    pub fn gaps(&self, t: f64) -> [f64; MAX_CURVE_STAGES] {
        let a = ((t - self.t0).max(0.0)) / self.tau.max(1e-9);
        if a > 100.0 {
            return [0.0; MAX_CURVE_STAGES];
        }
        let ea = (-a).exp();
        let mut out = [0.0; MAX_CURVE_STAGES];
        for m in 0..self.n_stages {
            let mut acc = 0.0;
            for k in 0..=m {
                acc += self.gap[m - k] * a.powi(k as i32) / FACT[k];
            }
            out[m] = ea * acc;
        }
        out
    }

    pub fn at(&self, t: f64) -> f64 {
        let g = self.gaps(t);
        self.goal + g[self.n_stages - 1]
    }

    pub fn go(&mut self, goal: f64, t: f64, attack_s: f64, release_s: f64) {
        let here_gaps = self.gaps(t);
        let mut here = [self.goal; MAX_CURVE_STAGES];
        for m in 0..self.n_stages {
            here[m] = self.goal + here_gaps[m];
        }
        if goal != self.goal {
            let prev = here[self.n_stages - 1];
            let rise = if goal > prev { attack_s } else { release_s };
            self.tau = tau_for(rise, self.n_stages);
        }
        for m in 0..self.n_stages {
            self.gap[m] = here[m] - goal;
        }
        for m in self.n_stages..MAX_CURVE_STAGES {
            self.gap[m] = 0.0;
        }
        self.goal = goal;
        self.t0 = t;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GestureKind {
    Jump,
    OneLag,
    FourLag,
    MinJerk,
}

/// Minimum-jerk normalized 10% and 90% times (from musica_motor.py).
pub const MJ10: f64 = 0.246642;
pub const MJ90: f64 = 0.753358;

pub fn gesture_value(kind: GestureKind, rise_s: f64, t: f64) -> f64 {
    match kind {
        GestureKind::Jump => {
            if t >= 0.0 {
                1.0
            } else {
                0.0
            }
        }
        GestureKind::OneLag | GestureKind::FourLag => {
            let n = if kind == GestureKind::OneLag { 1 } else { 4 };
            let a = t.max(0.0) / tau_for(rise_s, n);
            if a > 100.0 {
                1.0
            } else {
                let ea = (-a).exp();
                if n == 1 {
                    1.0 - ea
                } else {
                    1.0 - ea * (1.0 + a + a * a / 2.0 + a * a * a / 6.0)
                }
            }
        }
        GestureKind::MinJerk => {
            let u = (t * (MJ90 - MJ10) / rise_s).clamp(0.0, 1.0);
            u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        }
    }
}

/// Lead time from command to 90% so every gesture arrives at the same moment.
pub fn gesture_lead_s(kind: GestureKind, rise_s: f64) -> f64 {
    match kind {
        GestureKind::Jump => 0.0,
        GestureKind::MinJerk => rise_s * MJ90 / (MJ90 - MJ10),
        GestureKind::OneLag | GestureKind::FourLag => {
            let (r10, _, r90) = if kind == GestureKind::OneLag {
                REACH[0]
            } else {
                REACH[3]
            };
            rise_s * r90 / (r90 - r10)
        }
    }
}

/// Reduced motor record for coordination state C (96+ bytes, includes finger travel time).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorCoordinationRecord {
    pub net_drive: [f32; 4],
    pub prev_drive: [f32; 4],
    pub predicted_limb: [f32; 4],
    pub prediction_variance: [f32; 4],
    pub co_contraction: [f32; 2],
    pub leads_s: [f32; 2],
    pub finger_travel_time_s: f32,
    pub valid_mask: u32,
    pub epoch: u64,
    pub sample_index: u64,
}

/// Reduced §6 two-history model response (HYPOTHESIZED coordination mechanism):
/// equal net drive produces identical nominal output while string-crossing disturbance
/// is zero; on a crossing disturbance, co-contraction stiffness modulates transmission.
pub fn crossing_disturbance_response(rec: &MotorCoordinationRecord, disturbance: f64) -> f64 {
    let nominal = rec.net_drive[0] as f64;
    let stiffness = rec.co_contraction[0] as f64 + rec.co_contraction[1] as f64;
    nominal + disturbance * (1.0 - 0.6 * stiffness.min(1.5))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotorRefKind {
    Direct,
    CurveChain,
}

/// Selectable n-lag motor reference inside coordination C.
/// Uses equal attack/release rise on reversals to avoid the asymmetric speed kink,
/// accounts for finger travel distance in target position, and handles signed bow
/// reversal via `signed_bow_dir`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveMotorRef {
    pub kind: MotorRefKind,
    pub curve: Curve,
    pub attack_s: f64,
    pub release_s: f64,
    pub finger_goal: f64,
    pub signed_bow_dir: f64,
    pub finger_pos: f64,
}

impl CurveMotorRef {
    pub fn direct() -> Self {
        Self {
            kind: MotorRefKind::Direct,
            curve: Curve::new(0.0, 4, 0.08),
            attack_s: 0.08,
            release_s: 0.08,
            finger_goal: 0.0,
            signed_bow_dir: 1.0,
            finger_pos: 0.0,
        }
    }

    pub fn enable_curve(
        &mut self,
        n_stages: usize,
        rise_s: f64,
        finger_start: f64,
        finger_goal: f64,
        now_s: f64,
    ) {
        self.kind = MotorRefKind::CurveChain;
        self.attack_s = rise_s;
        self.release_s = rise_s;
        self.finger_pos = finger_start;
        self.finger_goal = finger_goal;
        self.curve = Curve::new(finger_start, n_stages, rise_s);
        self.curve.go(finger_goal, now_s, rise_s, rise_s);
    }

    /// Advance motor reference to block time `now_s` given current bow speed magnitude.
    /// Returns `(signed_bow_speed_factor, finger_position, finger_velocity_per_s)`.
    pub fn step(&mut self, now_s: f64, block_dt_s: f64, base_bow_mag: f64) -> (f64, f64, f64) {
        if self.kind == MotorRefKind::Direct {
            return (self.signed_bow_dir * base_bow_mag, self.finger_pos, 0.0);
        }
        // `go` moves the curve origin to `now_s`, so the previous position is read first.
        let prev = self.curve.at(now_s - block_dt_s);
        // Re-issuing the same goal every block must match issuing it once.
        self.curve
            .go(self.finger_goal, now_s, self.attack_s, self.release_s);
        let pos = self.curve.at(now_s);
        let vel = (pos - prev) / block_dt_s.max(1e-9);
        self.finger_pos = pos;
        // Distance-aware feed modulation: fraction of finger travel from origin scales bow speed.
        let travel_frac = pos / (pos.abs() + 0.5);
        let mag = base_bow_mag * (1.0 + 0.25 * travel_frac);
        (self.signed_bow_dir * mag, pos, vel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each reported velocity is the difference of two reported positions.
    #[test]
    fn step_velocity_is_the_change_in_position() {
        let dt = 0.005;
        let mut motor = CurveMotorRef::direct();
        motor.enable_curve(4, 0.06, 0.2, 1.0, 0.0);
        let mut last = 0.2;
        let mut fastest = 0.0_f64;
        for k in 0..60 {
            let (_, pos, vel) = motor.step(k as f64 * dt, dt, 0.3);
            assert!((vel - (pos - last) / dt).abs() < 1e-9, "block {k}: {vel}");
            fastest = fastest.max(vel);
            last = pos;
        }
        assert!(fastest > 1.0, "the finger must move, got {fastest}");
        assert!((last - 1.0).abs() < 1e-3);
    }
}
