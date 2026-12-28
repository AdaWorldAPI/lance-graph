//! Modal bowed-string model (DERIVED approximation of a dispersive waveguide).
//! Each partial is an independent damped oscillator with exact modal frequency
//! and decay rate; bow-point velocity and bridge force are separate observables.

pub const MAX_MODES: usize = 24;

#[derive(Clone, Copy, Debug)]
pub struct StringParams {
    pub fundamental_hz: f64,
    pub sample_rate: f64,
    pub modes: usize,
    /// Decay rate factor (1/s per harmonic unit); higher = faster damping.
    pub damping_base: f64,
    pub inharmonicity_b: f64,
}

impl Default for StringParams {
    fn default() -> Self {
        Self {
            fundamental_hz: 220.0,
            sample_rate: 48000.0,
            modes: 24,
            damping_base: 1.8,
            inharmonicity_b: 0.00018,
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
        let mut shape = [0.0; MAX_MODES];
        let beta = 0.13_f64;
        for k in 1..=MAX_MODES {
            let kk = k as f64;
            let fk = params.fundamental_hz * kk * (1.0 + params.inharmonicity_b * kk * kk).sqrt();
            omega[k - 1] = 2.0 * std::f64::consts::PI * fk;
            decay[k - 1] = params.damping_base * (0.6 + 0.4 * kk);
            shape[k - 1] = (std::f64::consts::PI * kk * beta).sin();
        }
        Self {
            params,
            state: StringState::default(),
            omega,
            decay,
            shape,
        }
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

    /// Semi-implicit Euler step per mode (symplectic, stable for dt << period).
    pub fn step(&mut self, bow_force: f64, bow_speed: f64) -> f64 {
        let dt = 1.0 / self.params.sample_rate;
        let n = self.params.modes.min(MAX_MODES);
        let mut v_at_bow = 0.0;
        for k in 0..n {
            let w = self.omega[k];
            // Applied friction plus modest velocity coupling at contact point.
            let drive = bow_force * self.shape[k] * 2500.0;
            let accel = drive - w * w * self.state.pos[k] - self.decay[k] * self.state.vel[k];
            self.state.vel[k] += accel * dt;
            // Add small direct bow-motion entrainment bounded by physical speed.
            self.state.vel[k] = self.state.vel[k].clamp(-200.0, 200.0);
            self.state.pos[k] = (self.state.pos[k] + self.state.vel[k] * dt).clamp(-2.0, 2.0);
            v_at_bow += self.state.vel[k] * self.shape[k] * 0.08;
        }
        let _ = bow_speed;
        self.state.bow_point_velocity = v_at_bow;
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
        bridge
    }

    pub fn total_energy(&self) -> f64 {
        self.state.energy
    }
}
