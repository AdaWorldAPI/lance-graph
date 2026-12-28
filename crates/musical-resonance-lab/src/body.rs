//! Resonant violin-body surrogate: bank of biquad modes with independent state.

pub const BODY_MODES: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyState {
    pub s1: [f64; BODY_MODES],
    pub s2: [f64; BODY_MODES],
    pub last_out: f64,
    pub accumulated_energy: f64,
}

impl Default for BodyState {
    fn default() -> Self {
        Self {
            s1: [0.0; BODY_MODES],
            s2: [0.0; BODY_MODES],
            last_out: 0.0,
            accumulated_energy: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ResonantBody {
    pub freqs: [f64; BODY_MODES],
    pub qs: [f64; BODY_MODES],
    pub gains: [f64; BODY_MODES],
    b: [[f64; 3]; BODY_MODES],
    a: [[f64; 3]; BODY_MODES],
    pub state: BodyState,
}

impl ResonantBody {
    pub fn new(sample_rate: f64) -> Self {
        let freqs = [285.0, 510.0, 730.0, 1120.0, 1780.0, 2450.0];
        let qs = [11.0, 13.0, 10.0, 9.0, 7.0, 6.0];
        let gains = [0.55, 0.7, 0.6, 0.45, 0.32, 0.22];
        let mut b = [[0.0; 3]; BODY_MODES];
        let mut a = [[0.0; 3]; BODY_MODES];
        for i in 0..BODY_MODES {
            let w0 = 2.0 * std::f64::consts::PI * freqs[i] / sample_rate;
            let alpha = w0.sin() / (2.0 * qs[i]);
            let a0 = 1.0 + alpha;
            // Bandpass with unit peak gain.
            b[i] = [alpha / a0, 0.0, -alpha / a0];
            a[i] = [1.0, -2.0 * w0.cos() / a0, (1.0 - alpha) / a0];
        }
        Self {
            freqs,
            qs,
            gains,
            b,
            a,
            state: BodyState::default(),
        }
    }

    pub fn snapshot(&self) -> BodyState {
        self.state
    }

    pub fn restore(&mut self, s: BodyState) {
        self.state = s;
    }

    pub fn reset(&mut self) {
        self.state = BodyState::default();
    }

    pub fn step(&mut self, bridge_input: f64) -> f64 {
        let mut out = 0.0;
        for i in 0..BODY_MODES {
            let x = bridge_input;
            let y = self.b[i][0] * x + self.state.s1[i];
            self.state.s1[i] = self.b[i][1] * x - self.a[i][1] * y + self.state.s2[i];
            self.state.s2[i] = self.b[i][2] * x - self.a[i][2] * y;
            if !y.is_finite() {
                self.state.s1[i] = 0.0;
                self.state.s2[i] = 0.0;
            }
            out += self.gains[i] * y;
        }
        let clean = out * 0.9;
        self.state.last_out = clean;
        self.state.accumulated_energy = 0.9 * self.state.accumulated_energy + clean * clean;
        clean
    }
}
