//! Causal auditory filter-bank observation baseline plus waveform/STFT reference.
//! Complex band states are exposed BEFORE rectification. Raw band energies and
//! envelopes are referenced to a fixed `level_reference` (1.0); adaptation state
//! is reported alongside and NEVER used to normalize away level changes.
//! No lookahead: output at sample index n depends only on samples <= n.

pub const N_BANDS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObserverPathLabel {
    DigitalTap,
    MicrophoneRoom,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverFrame {
    pub center_freqs: [f64; N_BANDS],
    pub band_energy: [f64; N_BANDS],
    /// Performer-internal adapted band power (bounded adaptation gain applied to raw power).
    /// Raw `band_energy` is unchanged and reserved for the fixed judge.
    pub adapted_band_energy: [f64; N_BANDS],
    pub complex_re: [f64; N_BANDS],
    pub complex_im: [f64; N_BANDS],
    pub envelope: [f64; N_BANDS],
    pub onset: [f64; N_BANDS],
    pub adaptation_state: [f64; N_BANDS],
    pub valid_mask: u32,
    pub level_reference: f64,
    pub sample_index: u64,
    pub path: ObserverPathLabel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverState {
    pub re: [f64; N_BANDS],
    pub im: [f64; N_BANDS],
    pub envelope: [f64; N_BANDS],
    pub prev_envelope: [f64; N_BANDS],
    pub adaptation: [f64; N_BANDS],
    pub samples_since_reset: u64,
}

impl Default for ObserverState {
    fn default() -> Self {
        Self {
            re: [0.0; N_BANDS],
            im: [0.0; N_BANDS],
            envelope: [0.0; N_BANDS],
            prev_envelope: [0.0; N_BANDS],
            adaptation: [0.0; N_BANDS],
            samples_since_reset: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AuditoryObserver {
    pub sample_rate: f64,
    pub q: f64,
    pub level_reference: f64,
    /// Slow adaptation time constant in seconds (1.2 s default is HYPOTHESIZED; 0.06 s public control).
    pub adaptation_tau_s: f64,
    center_freqs: [f64; N_BANDS],
    cos_w: [f64; N_BANDS],
    sin_w: [f64; N_BANDS],
    radius: [f64; N_BANDS],
    settle_samples: [u64; N_BANDS],
    pub state: ObserverState,
}

impl AuditoryObserver {
    pub fn new(sample_rate: f64) -> Self {
        let q = 10.0;
        let mut center_freqs = [0.0; N_BANDS];
        let mut cos_w = [0.0; N_BANDS];
        let mut sin_w = [0.0; N_BANDS];
        let mut radius = [0.0; N_BANDS];
        let mut settle_samples = [0u64; N_BANDS];
        let f_min = 80.0_f64;
        let f_max = 8000.0_f64;
        for i in 0..N_BANDS {
            let frac = i as f64 / (N_BANDS - 1) as f64;
            let f = f_min * (f_max / f_min).powf(frac);
            let w = 2.0 * std::f64::consts::PI * f / sample_rate;
            let r = (-std::f64::consts::PI * f / (q * sample_rate)).exp();
            center_freqs[i] = f;
            cos_w[i] = w.cos();
            sin_w[i] = w.sin();
            radius[i] = r;
            settle_samples[i] = ((2.0 / (1.0 - r)) as u64).min(24000);
        }
        Self {
            sample_rate,
            q,
            level_reference: 1.0,
            adaptation_tau_s: 1.2,
            center_freqs,
            cos_w,
            sin_w,
            radius,
            settle_samples,
            state: ObserverState::default(),
        }
    }

    pub fn snapshot(&self) -> ObserverState {
        self.state
    }

    pub fn restore(&mut self, s: ObserverState) {
        self.state = s;
    }

    pub fn reset(&mut self) {
        self.state = ObserverState::default();
    }

    /// Reset only hearing adaptation to its silence-adapted equilibrium (0).
    /// Filter complex ring-down `re/im` and envelope followers are left untouched.
    pub fn reset_adaptation(&mut self) {
        self.state.adaptation = [0.0; N_BANDS];
    }

    /// Reset only filter ring-down state (resonators and envelope followers),
    /// leaving hearing adaptation `adaptation` untouched.
    pub fn reset_filter_ringing(&mut self) {
        self.state.re = [0.0; N_BANDS];
        self.state.im = [0.0; N_BANDS];
        self.state.envelope = [0.0; N_BANDS];
        self.state.prev_envelope = [0.0; N_BANDS];
        self.state.samples_since_reset = 0;
    }

    pub fn snapshot_adaptation(&self) -> [f64; N_BANDS] {
        self.state.adaptation
    }

    pub fn restore_adaptation(&mut self, a: [f64; N_BANDS]) {
        self.state.adaptation = a;
    }

    pub fn center_freqs(&self) -> &[f64; N_BANDS] {
        &self.center_freqs
    }

    pub fn settle_samples(&self) -> &[u64; N_BANDS] {
        &self.settle_samples
    }

    /// Causal complex resonator step: z <- r e^{j w} z + (1 - r) x.
    /// Steady-state gain at resonance is 1; re/im are the pre-rectification quadratures.
    pub fn step(
        &mut self,
        pcm_sample: f64,
        sample_index: u64,
        path: ObserverPathLabel,
    ) -> ObserverFrame {
        let mut frame = ObserverFrame {
            center_freqs: self.center_freqs,
            band_energy: [0.0; N_BANDS],
            adapted_band_energy: [0.0; N_BANDS],
            complex_re: [0.0; N_BANDS],
            complex_im: [0.0; N_BANDS],
            envelope: [0.0; N_BANDS],
            onset: [0.0; N_BANDS],
            adaptation_state: [0.0; N_BANDS],
            valid_mask: 0,
            level_reference: self.level_reference,
            sample_index,
            path,
        };
        for i in 0..N_BANDS {
            let r = self.radius[i];
            let cr = r * self.cos_w[i];
            let ci = r * self.sin_w[i];
            let re = self.state.re[i];
            let im = self.state.im[i];
            let nre = cr * re - ci * im + (1.0 - r) * pcm_sample;
            let nim = ci * re + cr * im;
            self.state.re[i] = nre;
            self.state.im[i] = nim;
            let power = (nre * nre + nim * nim).max(0.0);
            // Envelope follower (~8 ms) tracks amplitude, adaptation tracks slow context (~1.2 s).
            let env_coeff = 1.0 - (-1.0 / (0.008 * self.sample_rate)).exp();
            let adapt_coeff =
                1.0 - (-1.0 / (self.adaptation_tau_s.max(1e-4) * self.sample_rate)).exp();
            self.state.prev_envelope[i] = self.state.envelope[i];
            self.state.envelope[i] += env_coeff * (power.sqrt() - self.state.envelope[i]);
            self.state.adaptation[i] +=
                adapt_coeff * (self.state.envelope[i] - self.state.adaptation[i]);
            frame.complex_re[i] = nre;
            frame.complex_im[i] = nim;
            frame.band_energy[i] = power; // raw energy referenced to level_reference, never adapted-normalized
                                          // Bounded adaptation gain in [0.25, 1.0]: adapted hearing state reduces the
                                          // performer's internal copy of band sensitivity without erasing level in raw bands.
            let ratio = if self.state.envelope[i] + self.state.adaptation[i] > 1e-12 {
                (self.state.envelope[i] / (self.state.envelope[i] + self.state.adaptation[i]))
                    .clamp(0.5, 1.0)
            } else {
                1.0
            };
            frame.adapted_band_energy[i] = power * ratio * ratio;
            frame.envelope[i] = self.state.envelope[i];
            frame.onset[i] = (self.state.envelope[i] - self.state.prev_envelope[i]).max(0.0);
            frame.adaptation_state[i] = self.state.adaptation[i];
            if self.state.samples_since_reset >= self.settle_samples[i] {
                frame.valid_mask |= 1u32 << i;
            }
        }
        self.state.samples_since_reset += 1;
        frame
    }
}

/// Waveform / causal STFT baseline consuming the exact same PCM stream.
/// Fixed ring buffer of 2048 samples; compute frame features on demand outside callback.
pub struct WaveformBaseline {
    pub window: usize,
    pub sample_rate: f64,
    buf: Vec<f64>,
    pos: usize,
    count: usize,
}

impl WaveformBaseline {
    pub fn new(sample_rate: f64, window: usize) -> Self {
        Self {
            window,
            sample_rate,
            buf: vec![0.0; window],
            pos: 0,
            count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.count = 0;
    }

    pub fn push_block(&mut self, pcm: &[f64]) {
        for &x in pcm {
            self.buf[self.pos] = x;
            self.pos = (self.pos + 1) % self.window;
            self.count = (self.count + 1).min(self.window);
        }
    }

    pub fn features_at(&self, freqs: &[f64; N_BANDS]) -> (f64, f64, usize, [f64; N_BANDS]) {
        let mut energy = 0.0;
        let mut peak = 0.0_f64;
        let mut zc = 0usize;
        for i in 0..self.count {
            let idx = (self.pos + self.window - self.count + i) % self.window;
            let v = self.buf[idx];
            energy += v * v;
            peak = peak.max(v.abs());
            if i > 0 {
                let pidx = (self.pos + self.window - self.count + i - 1) % self.window;
                if (self.buf[pidx] < 0.0) != (v < 0.0) {
                    zc += 1;
                }
            }
        }
        let rms = if self.count > 0 {
            (energy / self.count as f64).sqrt()
        } else {
            0.0
        };
        let mut mags = [0.0; N_BANDS];
        if self.count == self.window {
            let norm = 2.0 / self.window as f64;
            for (b, &f) in freqs.iter().enumerate() {
                let w = 2.0 * std::f64::consts::PI * f / self.sample_rate;
                let mut re = 0.0;
                let mut im = 0.0;
                for i in 0..self.window {
                    let idx = (self.pos + i) % self.window;
                    let x = self.buf[idx];
                    let ph = w * i as f64;
                    re += x * ph.cos();
                    im -= x * ph.sin();
                }
                mags[b] = (re * re + im * im).sqrt() * norm;
            }
        }
        (rms, peak, zc, mags)
    }
}
