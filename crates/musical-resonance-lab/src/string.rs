//! Modal bowed-string model (DERIVED approximation of a dispersive waveguide).
//! Each partial is an independent damped oscillator with exact modal frequency
//! and decay rate; bow-point velocity and bridge force are separate observables.
//!
//! Contact coordinate `contact_point` (`beta`) is the normalized distance from
//! the bridge (`beta = x / L`, bridge at 0, finger termination at 1; ordinary bowing
//! uses `0 < beta < 0.5`, and ideal-string reflection symmetry maps `beta` to `1-beta`).
//! Mode shapes at the contact point are `phi_k = sin(pi * k * beta)` and are used
//! reciprocally for both friction force injection and contact-velocity pickup.

pub const MAX_MODES: usize = 24;

/// Modal force gain per unit friction force (kept identical to the legacy stepper).
pub const MODAL_FORCE_GAIN: f64 = 2500.0;

#[derive(Clone, Copy, Debug)]
pub struct StringParams {
    pub fundamental_hz: f64,
    pub sample_rate: f64,
    pub modes: usize,
    /// Decay rate factor (1/s per harmonic unit); higher = faster damping.
    pub damping_base: f64,
    pub inharmonicity_b: f64,
    /// Normalized bow position from bridge (`x / L`, in `(0, 1)`).
    pub contact_point: f64,
    /// Residual mechanical admittance (velocity per unit force, dt-independent)
    /// of string response above the retained modal bandwidth at the contact point.
    pub residual_admittance: f64,
}

impl Default for StringParams {
    fn default() -> Self {
        Self {
            fundamental_hz: 220.0,
            sample_rate: 48000.0,
            modes: 24,
            damping_base: 1.8,
            inharmonicity_b: 0.00018,
            contact_point: 0.13,
            residual_admittance: 0.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StringState {
    pub pos: [f64; MAX_MODES],
    pub vel: [f64; MAX_MODES],
    pub bow_point_velocity: f64,
    pub bridge_force: f64,
    pub energy: f64,
}

impl Default for StringState {
    fn default() -> Self {
        Self {
            pos: [0.0; MAX_MODES],
            vel: [0.0; MAX_MODES],
            bow_point_velocity: 0.0,
            bridge_force: 0.0,
            energy: 0.0,
        }
    }
}

/// Precomputed linear coefficients of one implicit modal step `v_next = free_vel + b_vel * F`.
#[derive(Clone, Copy, Debug)]
pub struct ImplicitModalPlan {
    pub free_vel: [f64; MAX_MODES],
    pub b_vel: [f64; MAX_MODES],
    pub dt: f64,
    /// Modal contact-point velocity when friction force is zero this step.
    pub v_free_contact: f64,
    /// Change in modal contact-point velocity per unit friction force.
    pub y_modal_contact: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BowedString {
    pub params: StringParams,
    pub state: StringState,
    omega: [f64; MAX_MODES],
    decay: [f64; MAX_MODES],
    shape: [f64; MAX_MODES],
}

impl BowedString {
    pub fn new(params: StringParams) -> Self {
        let mut omega = [0.0; MAX_MODES];
        let mut decay = [0.0; MAX_MODES];
        for k in 1..=MAX_MODES {
            let kk = k as f64;
            let fk = params.fundamental_hz * kk * (1.0 + params.inharmonicity_b * kk * kk).sqrt();
            omega[k - 1] = 2.0 * std::f64::consts::PI * fk;
            decay[k - 1] = params.damping_base * (0.6 + 0.4 * kk);
        }
        let mut s = Self {
            params,
            state: StringState::default(),
            omega,
            decay,
            shape: [0.0; MAX_MODES],
        };
        s.rebuild_shapes();
        s
    }

    fn rebuild_shapes(&mut self) {
        let beta = self.params.contact_point;
        for k in 1..=MAX_MODES {
            self.shape[k - 1] = (std::f64::consts::PI * (k as f64) * beta).sin();
        }
    }

    pub fn set_fundamental_hz(&mut self, f0: f64) {
        self.params.fundamental_hz = f0;
        for k in 1..=MAX_MODES {
            let kk = k as f64;
            let fk = f0 * kk * (1.0 + self.params.inharmonicity_b * kk * kk).sqrt();
            self.omega[k - 1] = 2.0 * std::f64::consts::PI * fk;
        }
    }

    pub fn set_contact_point(&mut self, beta: f64) {
        self.params.contact_point = beta;
        self.rebuild_shapes();
    }

    pub fn mode_shapes(&self) -> &[f64; MAX_MODES] {
        &self.shape
    }

    pub fn snapshot(&self) -> StringState {
        self.state
    }

    pub fn restore(&mut self, s: StringState) {
        self.state = s;
    }

    pub fn reset(&mut self) {
        self.state = StringState::default();
    }

    /// Legacy semi-implicit Euler step per mode (exact `74dd6b1` behavior for beta = 0.13).
    pub fn step(&mut self, bow_force: f64, bow_speed: f64) -> f64 {
        let dt = 1.0 / self.params.sample_rate;
        let n = self.params.modes.min(MAX_MODES);
        let mut v_at_bow = 0.0;
        for k in 0..n {
            let w = self.omega[k];
            let drive = bow_force * self.shape[k] * MODAL_FORCE_GAIN;
            let accel = drive - w * w * self.state.pos[k] - self.decay[k] * self.state.vel[k];
            self.state.vel[k] += accel * dt;
            self.state.vel[k] = self.state.vel[k].clamp(-200.0, 200.0);
            self.state.pos[k] = (self.state.pos[k] + self.state.vel[k] * dt).clamp(-2.0, 2.0);
            v_at_bow += self.state.vel[k] * self.shape[k] * 0.08;
        }
        let _ = bow_speed;
        self.state.bow_point_velocity = v_at_bow;
        self.recompute_observables(n);
        self.state.bridge_force
    }

    /// Prepare one trapezoidal (2nd-order) implicit modal step with reciprocal
    /// contact coupling and piecewise-constant friction force over the step.
    pub fn prepare_implicit(&self, dt: f64) -> ImplicitModalPlan {
        let n = self.params.modes.min(MAX_MODES);
        let mut free_vel = [0.0; MAX_MODES];
        let mut b_vel = [0.0; MAX_MODES];
        let mut v_free_c = 0.0;
        let mut y_modal = 0.0;
        for k in 0..n {
            let w = self.omega[k];
            let w2 = w * w;
            let d = self.decay[k];
            let den = 1.0 + 0.5 * dt * d + 0.25 * dt * dt * w2;
            let fv = (self.state.vel[k] * (1.0 - 0.5 * dt * d - 0.25 * dt * dt * w2)
                - dt * w2 * self.state.pos[k])
                / den;
            let bv = dt * MODAL_FORCE_GAIN * self.shape[k] / den;
            free_vel[k] = fv;
            b_vel[k] = bv;
            v_free_c += self.shape[k] * fv;
            y_modal += self.shape[k] * bv;
        }
        ImplicitModalPlan {
            free_vel,
            b_vel,
            dt,
            v_free_contact: v_free_c,
            y_modal_contact: y_modal,
        }
    }

    /// Complete an implicit modal step for a solved friction force.
    /// Returns bridge force; modal bow-point velocity is `sum phi_k * v_k`.
    pub fn finish_implicit(&mut self, plan: &ImplicitModalPlan, friction_force: f64) -> f64 {
        let n = self.params.modes.min(MAX_MODES);
        for k in 0..n {
            let v_old = self.state.vel[k];
            let v_new = (plan.free_vel[k] + plan.b_vel[k] * friction_force).clamp(-200.0, 200.0);
            self.state.vel[k] = v_new;
            self.state.pos[k] =
                (self.state.pos[k] + 0.5 * plan.dt * (v_old + v_new)).clamp(-2.0, 2.0);
        }
        let mut v_modal_bow = 0.0;
        for k in 0..n {
            v_modal_bow += self.state.vel[k] * self.shape[k];
        }
        self.state.bow_point_velocity = v_modal_bow;
        self.recompute_observables(n);
        self.state.bridge_force
    }

    fn recompute_observables(&mut self, n: usize) {
        let mut bridge = 0.0;
        let mut energy = 0.0;
        for k in 0..n {
            let w = self.omega[k];
            bridge += self.state.pos[k] * (k as f64 + 1.0) * 200.0;
            energy += 0.5
                * (self.state.vel[k] * self.state.vel[k]
                    + (w * self.state.pos[k]) * (w * self.state.pos[k]));
        }
        self.state.bridge_force = bridge;
        self.state.energy = energy;
    }

    pub fn total_energy(&self) -> f64 {
        self.state.energy
    }
}
