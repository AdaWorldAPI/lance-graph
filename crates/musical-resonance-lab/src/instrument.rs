//! Aggregate physical instrument with per-subsystem snapshot, restore and reset.
//! Playback tap and microphone room paths are separate observation provenances.

use crate::body::{BodyState, ResonantBody};
use crate::observer::{AuditoryObserver, ObserverFrame, ObserverPathLabel, ObserverState};
use crate::room::{PathKind, PathProvenance, RoomPath, RoomState};
use crate::rosin::{ContactSolver, FrictionModel, RosinContact, RosinParams, RosinState};
use crate::string::{BowedString, StringParams, StringState};

#[derive(Clone, Copy, Debug)]
pub struct SubsystemSnapshots {
    pub rosin: RosinState,
    pub string: StringState,
    pub body: BodyState,
    pub room: RoomState,
    pub observer: ObserverState,
    pub clock_sample: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StrokeCommand {
    pub duration_samples: usize,
    pub attack_samples: usize,
    pub release_samples: usize,
    pub bow_speed: f64,
    pub pressure_scale: f64,
}

impl Default for StrokeCommand {
    fn default() -> Self {
        Self {
            duration_samples: 48000,
            attack_samples: 960,
            release_samples: 4800,
            bow_speed: 0.32,
            pressure_scale: 1.0,
        }
    }
}

pub struct Instrument {
    pub rosin: RosinContact,
    pub string: BowedString,
    pub body: ResonantBody,
    pub room: RoomPath,
    pub observer: AuditoryObserver,
    pub clock_sample: u64,
    pub sample_rate: f64,
    pub solver: ContactSolver,
    pub friction_model: FrictionModel,
    pub last_bow_point_speed: f64,
}

/// The explicit solver has one built-in friction curve and would ignore any other choice.
fn assert_contact_config(solver: ContactSolver, friction_model: FrictionModel) {
    assert!(
        solver != ContactSolver::ExplicitSignSwitch
            || friction_model == FrictionModel::LegacyScalarGain,
        "ExplicitSignSwitch only implements LegacyScalarGain, not {friction_model:?}"
    );
}

impl Instrument {
    /// Default public candidate instrument: implicit static-bound contact solver
    /// and shape-changing friction hypothesis (memoryless and scalar-gain models
    /// remain selectable controls via `with_contact_config`).
    pub fn new(sample_rate: f64) -> Self {
        Self::with_contact_config(
            sample_rate,
            ContactSolver::ImplicitFrictionBound,
            FrictionModel::ShapeChanging,
        )
    }

    /// Exact `74dd6b1` mechanics configuration (explicit sign switch, scalar gain).
    pub fn legacy(sample_rate: f64) -> Self {
        Self::with_contact_config(
            sample_rate,
            ContactSolver::ExplicitSignSwitch,
            FrictionModel::LegacyScalarGain,
        )
    }

    /// # Panics
    /// If `solver` cannot run `friction_model`: the explicit sign switch only
    /// implements `LegacyScalarGain`.
    pub fn with_contact_config(
        sample_rate: f64,
        solver: ContactSolver,
        friction_model: FrictionModel,
    ) -> Self {
        assert_contact_config(solver, friction_model);
        let rosin = RosinContact::new(RosinParams::default());
        let beta = rosin.params.contact_point;
        Self {
            rosin,
            string: BowedString::new(StringParams {
                sample_rate,
                contact_point: beta,
                ..StringParams::default()
            }),
            body: ResonantBody::new(sample_rate),
            room: RoomPath::new(sample_rate),
            observer: AuditoryObserver::new(sample_rate),
            clock_sample: 0,
            sample_rate,
            solver,
            friction_model,
            last_bow_point_speed: 0.0,
        }
    }

    pub fn set_contact_point(&mut self, beta: f64) {
        self.rosin.params.contact_point = beta;
        self.string.set_contact_point(beta);
    }

    pub fn snapshot_subsystems(&self) -> SubsystemSnapshots {
        SubsystemSnapshots {
            rosin: self.rosin.snapshot(),
            string: self.string.snapshot(),
            body: self.body.snapshot(),
            room: self.room.snapshot(),
            observer: self.observer.snapshot(),
            clock_sample: self.clock_sample,
        }
    }

    pub fn restore_subsystems(&mut self, s: &SubsystemSnapshots) {
        self.rosin.restore(s.rosin);
        self.string.restore(s.string);
        self.body.restore(s.body);
        self.room.restore(s.room);
        self.observer.restore(s.observer);
        self.clock_sample = s.clock_sample;
    }

    pub fn reset_rosin(&mut self) {
        self.rosin.reset();
    }
    pub fn reset_string(&mut self) {
        self.string.reset();
    }
    pub fn reset_body(&mut self) {
        self.body.reset();
    }
    pub fn reset_room(&mut self) {
        self.room.reset();
    }
    pub fn reset_observer(&mut self) {
        self.observer.reset();
    }

    pub fn reset_all_mechanical(&mut self) {
        self.reset_rosin();
        self.reset_string();
        self.reset_body();
        self.reset_room();
    }

    pub fn reset_everything(&mut self) {
        self.reset_all_mechanical();
        self.reset_observer();
        self.clock_sample = 0;
    }

    pub fn bow_envelope(&self, i: usize, cmd: &StrokeCommand) -> f64 {
        let n = cmd.duration_samples.max(1);
        let t = i.min(n - 1);
        if t < cmd.attack_samples && cmd.attack_samples > 0 {
            0.5 - 0.5 * (std::f64::consts::PI * t as f64 / cmd.attack_samples as f64).cos()
        } else if t + cmd.release_samples >= n && cmd.release_samples > 0 {
            let rem = (n - 1 - t) as f64 / cmd.release_samples as f64;
            0.5 - 0.5 * (std::f64::consts::PI * rem).cos()
        } else {
            1.0
        }
    }

    /// One mechanical step returning the observed PCM sample BEFORE the auditory observer.
    pub fn step_mechanical(
        &mut self,
        bow_speed_cmd: f64,
        pressure_scale: f64,
        path: PathKind,
    ) -> (f64, f64) {
        let dt = 1.0 / self.sample_rate;
        let (friction, bridge) = match self.solver {
            ContactSolver::ExplicitSignSwitch => {
                // Both fields are public, so a later assignment is checked here too.
                assert_contact_config(self.solver, self.friction_model);
                let f = self.rosin.step(
                    bow_speed_cmd,
                    self.string.state.bow_point_velocity,
                    pressure_scale,
                    dt,
                );
                let b = self.string.step(f, bow_speed_cmd);
                self.last_bow_point_speed = self.string.state.bow_point_velocity;
                (f, b)
            }
            ContactSolver::ImplicitFrictionBound => {
                if self.string.params.contact_point.to_bits()
                    != self.rosin.params.contact_point.to_bits()
                {
                    self.string
                        .set_contact_point(self.rosin.params.contact_point);
                }
                let plan = self.string.prepare_implicit(dt);
                let y_total = plan.y_modal_contact + self.string.params.residual_admittance;
                let out = self.rosin.solve_implicit(
                    bow_speed_cmd,
                    plan.v_free_contact,
                    y_total,
                    pressure_scale,
                    dt,
                    self.friction_model,
                );
                let b = self.string.finish_implicit(&plan, out.friction_force);
                self.last_bow_point_speed = bow_speed_cmd - out.slip_velocity;
                (out.friction_force, b)
            }
        };
        let body_out = self.body.step(bridge);
        let (pcm, _prov) = self.room.observe(body_out, path);
        (pcm, friction)
    }

    /// Render a complete stroke into caller-owned storage (offline driver, never inside audio callback).
    pub fn render_stroke_into(
        &mut self,
        cmd: &StrokeCommand,
        path: PathKind,
        out_pcm: &mut [f64],
        out_force: &mut [f64],
    ) {
        let n = cmd.duration_samples.min(out_pcm.len());
        for i in 0..n {
            let env = self.bow_envelope(i, cmd);
            let (pcm, force) = self.step_mechanical(
                cmd.bow_speed * env,
                cmd.pressure_scale * env.max(0.05),
                path,
            );
            out_pcm[i] = pcm;
            out_force[i] = force;
            self.clock_sample += 1;
        }
    }

    pub fn observe_pcm_block(
        &mut self,
        pcm: &[f64],
        start_sample_index: u64,
        path: PathKind,
        frames: &mut Vec<ObserverFrame>,
    ) {
        let label = match path {
            PathKind::DigitalPlaybackTap => ObserverPathLabel::DigitalTap,
            PathKind::MicrophoneRoom => ObserverPathLabel::MicrophoneRoom,
        };
        for (k, &x) in pcm.iter().enumerate() {
            let idx = start_sample_index + k as u64;
            let f = self.observer.step(x, idx, label);
            frames.push(f);
        }
    }

    pub fn provenance_of(path: PathKind) -> PathProvenance {
        match path {
            PathKind::DigitalPlaybackTap => PathProvenance {
                kind: path,
                room_reflections: false,
                mic_transducer_lowpass: false,
                position_id: 0,
            },
            PathKind::MicrophoneRoom => PathProvenance {
                kind: path,
                room_reflections: true,
                mic_transducer_lowpass: true,
                position_id: 1,
            },
        }
    }
}

use crate::observer::N_BANDS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSummary {
    pub band_energy_mean: [f64; N_BANDS],
    pub adapted_band_energy_mean: [f64; N_BANDS],
    /// Bands whose filter had settled for every sample of the block.
    pub valid_mask: u32,
    pub band_envelope_mean: [f64; N_BANDS],
    pub rms: f64,
    pub first_strong_onset_offset: i64,
}

impl Instrument {
    /// Allocation-free block step through mechanics + room/tap + auditory observer.
    /// Observer state advances inline; caller supplies `pcm_scratch` of length `n`.
    pub fn process_dsp_block(
        &mut self,
        cmd: &StrokeCommand,
        block_start_idx: usize,
        n: usize,
        path: PathKind,
        pcm_scratch: &mut [f64],
    ) -> BlockSummary {
        let label = match path {
            PathKind::DigitalPlaybackTap => ObserverPathLabel::DigitalTap,
            PathKind::MicrophoneRoom => ObserverPathLabel::MicrophoneRoom,
        };
        let mut band_e = [0.0; N_BANDS];
        let mut adapt_e = [0.0; N_BANDS];
        let mut valid_mask = u32::MAX;
        let mut env_e = [0.0; N_BANDS];
        let mut sq = 0.0;

        let count = n.min(pcm_scratch.len());
        for (i, slot) in pcm_scratch[..count].iter_mut().enumerate() {
            let idx = block_start_idx + i;
            let env = self.bow_envelope(idx, cmd);
            let (pcm, _) = self.step_mechanical(
                cmd.bow_speed * env,
                cmd.pressure_scale * env.max(0.05),
                path,
            );
            *slot = pcm;
            sq += pcm * pcm;
            let f = self.observer.step(pcm, self.clock_sample, label);
            for b in 0..N_BANDS {
                band_e[b] += f.band_energy[b];
                adapt_e[b] += f.adapted_band_energy[b];
                env_e[b] += f.envelope[b];
            }
            valid_mask &= f.valid_mask;
            self.clock_sample += 1;
        }
        let mut peak = 0.0_f64;
        for &x in &pcm_scratch[..count] {
            peak = peak.max(x.abs());
        }
        let mut first_onset = -1i64;
        if peak > 1e-6 {
            for (i, &x) in pcm_scratch[..count].iter().enumerate() {
                if x.abs() >= 0.25 * peak {
                    first_onset = i as i64;
                    break;
                }
            }
        }
        let inv = if count > 0 { 1.0 / count as f64 } else { 0.0 };
        for b in 0..N_BANDS {
            band_e[b] *= inv;
            adapt_e[b] *= inv;
            env_e[b] *= inv;
        }
        BlockSummary {
            band_energy_mean: band_e,
            adapted_band_energy_mean: adapt_e,
            valid_mask: if count > 0 { valid_mask } else { 0 },
            band_envelope_mean: env_e,
            rms: (sq * inv).sqrt(),
            first_strong_onset_offset: first_onset,
        }
    }
}
