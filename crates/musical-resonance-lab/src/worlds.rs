//! Worlds16 state separation and M x P cross harness (simulation statements only).
//! World index `w = M + 2P + 4C + 8Q` (bit 1 = retained, 0 = reset).
//! R (string, body, room and performer filter ringing) is restored from one common
//! snapshot at the start of every branch. Coordination C and interpretation Q have
//! separate snapshots. The performer observer carries adaptation state P; a second
//! fixed judge observer is reset before every branch and reads only raw band energy.

use crate::body::BodyState;
use crate::curve::{Curve, MotorCoordinationRecord};
use crate::instrument::{Instrument, StrokeCommand};
use crate::observer::{ObserverState, N_BANDS};
use crate::predict::{NextResponsePredictor, BOW_FEATURE_SCALE};
use crate::room::{PathKind, RoomState};
use crate::rosin::{FrictionModel, RosinState};
use crate::string::StringState;

pub const JUDGE_TAU_CONTROL_S: f64 = 0.06;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerformerHearingSnapshot {
    pub adaptation: [f64; N_BANDS],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterRingingSnapshot {
    pub re: [f64; N_BANDS],
    pub im: [f64; N_BANDS],
    pub envelope: [f64; N_BANDS],
    pub prev_envelope: [f64; N_BANDS],
    pub samples_since_reset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingingSnapshot {
    pub string: StringState,
    pub body: BodyState,
    pub room: RoomState,
    pub filter: FilterRingingSnapshot,
}

impl RingingSnapshot {
    pub fn from_instrument(inst: &Instrument) -> Self {
        let o: ObserverState = inst.observer.snapshot();
        Self {
            string: inst.string.snapshot(),
            body: inst.body.snapshot(),
            room: inst.room.snapshot(),
            filter: FilterRingingSnapshot {
                re: o.re,
                im: o.im,
                envelope: o.envelope,
                prev_envelope: o.prev_envelope,
                samples_since_reset: o.samples_since_reset,
            },
        }
    }

    pub fn restore_into(&self, inst: &mut Instrument, keep_adaptation: [f64; N_BANDS]) {
        inst.string.restore(self.string);
        inst.body.restore(self.body);
        inst.room.restore(self.room);
        inst.observer.restore(ObserverState {
            re: self.filter.re,
            im: self.filter.im,
            envelope: self.filter.envelope,
            prev_envelope: self.filter.prev_envelope,
            adaptation: keep_adaptation,
            samples_since_reset: self.filter.samples_since_reset,
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordinationSnapshot {
    pub predictor: NextResponsePredictor,
    pub curve: Curve,
    pub motor_record: MotorCoordinationRecord,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpretationSnapshot {
    pub target_bands: [f64; N_BANDS],
    pub base_bow_speed: f64,
    pub feed_tilt: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldBranchConfig {
    pub world: usize,
    pub n_blocks: usize,
    pub block_samples: usize,
    /// Number of initial blocks during which correction is forced to zero (loop delay).
    pub correction_delay_blocks: usize,
    pub closed_loop: bool,
    pub friction_model: FrictionModel,
    pub sham_disconnected: bool,
    pub adaptation_tau_s: f64,
    pub correction_clamp: f64,
    /// Optional explicit M (contact) and P (hearing) overrides for pure M x P subtests.
    pub override_contact: Option<RosinState>,
    pub override_adaptation: Option<[f64; N_BANDS]>,
    /// Log per-sample trace at the 48 kHz sample clock (only enabled for diagnostic runs).
    pub log_per_sample: bool,
}

#[derive(Clone, Debug)]
pub struct SampleLogRow {
    pub sample_index_48k: u64,
    pub motor_command: f64,
    pub available_history_blocks: u64,
    pub adapted_observation: f64,
    pub intended_quality: f64,
    pub prediction: f64,
    pub residual: f64,
    pub applied_correction: f64,
}

#[derive(Clone, Debug)]
pub struct BranchOutcome {
    pub pcm_f32: Vec<f32>,
    pub pcm_f64: Vec<f64>,
    pub loss: f64,
    pub signed_observable: f64,
    pub first_correction_sample: u64,
    pub first_changed_pcm_sample: Option<u64>,
    pub max_abs_correction: f64,
    pub saturated_blocks: usize,
    pub mean_judge_band_energy: [f64; N_BANDS],
    pub mean_adapted_band_energy: [f64; N_BANDS],
    /// Mean absolute difference between each block's prediction and what was heard.
    pub mean_adapted_prediction_error: f64,
    pub mean_quality_distance: f64,
    pub logs_48k: Vec<SampleLogRow>,
}

impl WorldRunner {
    fn restore_branch_state(&mut self, cfg: &WorldBranchConfig) {
        let w = cfg.world;
        let m_state =
            cfg.override_contact
                .unwrap_or(if w & 1 != 0 { self.m_warm } else { self.m_cold });
        let p_state = cfg.override_adaptation.unwrap_or(if w & 2 != 0 {
            self.p_warm.adaptation
        } else {
            self.p_silence.adaptation
        });
        self.r_snapshot.restore_into(&mut self.inst, p_state);
        self.inst.rosin.restore(m_state);
        self.inst.friction_model = cfg.friction_model;
        self.inst.solver = crate::rosin::ContactSolver::ImplicitFrictionBound;
        self.judge.reset();
        self.inst.observer.adaptation_tau_s = cfg.adaptation_tau_s;
    }

    fn coordination_and_q_for(&self, w: usize) -> (CoordinationSnapshot, InterpretationSnapshot) {
        let cs = if w & 4 != 0 {
            self.c_retained
        } else {
            self.c_reset
        };
        let qs = if w & 8 != 0 {
            self.q_retained
        } else {
            self.q_reset
        };
        (cs, qs)
    }
}

pub struct WorldRunner {
    pub inst: Instrument,
    pub judge: crate::observer::AuditoryObserver,
    pub r_snapshot: RingingSnapshot,
    pub m_cold: RosinState,
    pub m_warm: RosinState,
    pub p_silence: PerformerHearingSnapshot,
    pub p_warm: PerformerHearingSnapshot,
    pub c_reset: CoordinationSnapshot,
    pub c_retained: CoordinationSnapshot,
    pub q_reset: InterpretationSnapshot,
    pub q_retained: InterpretationSnapshot,
    pub target_raw_judge: [f64; N_BANDS],
}

impl WorldRunner {
    pub fn run_branch(
        &mut self,
        cfg: &WorldBranchConfig,
        partner_pcm_f32: Option<&[f32]>,
    ) -> BranchOutcome {
        self.restore_branch_state(cfg);
        let (mut cs, qs) = self.coordination_and_q_for(cfg.world);

        let n_samples = cfg.n_blocks * cfg.block_samples;
        let mut pcm_f64 = Vec::with_capacity(n_samples);
        let mut pcm_f32 = Vec::with_capacity(n_samples);
        let mut logs_48k = if cfg.log_per_sample {
            Vec::with_capacity(n_samples)
        } else {
            Vec::new()
        };
        let mut adapted_sum: [f64; N_BANDS] = [0.0; N_BANDS];
        let mut abs_residual_sum = 0.0;
        let mut prev_adapted_obs = [0.0; N_BANDS];
        let mut block_adapted_sum = [0.0; N_BANDS];
        let mut bow_correction: f64 = 0.0;
        let mut max_abs_corr = 0.0_f64;
        let mut saturated_blocks = 0usize;

        for k in 0..cfg.n_blocks {
            let corr_active =
                cfg.closed_loop && !cfg.sham_disconnected && k >= cfg.correction_delay_blocks;
            if cfg.sham_disconnected && k >= cfg.correction_delay_blocks {
                // Sham computes the same internal correction but disconnects the actuator path.
                let _sham_actuator = bow_correction;
            }
            let effective_corr = if corr_active { bow_correction } else { 0.0 };
            max_abs_corr = max_abs_corr.max(effective_corr.abs());
            if effective_corr.abs() >= cfg.correction_clamp - 1e-12 {
                saturated_blocks += 1;
            }
            let phrase = 1.0 + 0.08 * (0.31 * (k as f64)).sin();
            let bow_cmd =
                (qs.base_bow_speed * (1.0 + qs.feed_tilt * 0.1) * phrase * (1.0 + effective_corr))
                    .max(0.0);
            let pressure_cmd = qs.base_bow_speed * 3.0 * (1.0 + 0.05 * qs.feed_tilt);
            let curve_t = k as f64 * (cfg.block_samples as f64 / 48000.0);
            let finger_pos = cs.curve.at(curve_t);
            cs.motor_record.net_drive =
                [bow_cmd as f32, pressure_cmd as f32, 0.13, finger_pos as f32];
            cs.motor_record.sample_index = (k * cfg.block_samples) as u64;

            // Prediction at block start uses only history available before block start.
            let motor_feat = [bow_cmd, pressure_cmd, 0.13];
            let predicted = cs.predictor.predict(&prev_adapted_obs, &motor_feat);
            let intended_q = qs.base_bow_speed * (1.0 + effective_corr);

            for j in 0..cfg.block_samples {
                let idx = (k * cfg.block_samples + j) as u64;
                // Note: instrument.clock_sample also advances globally; observer sample
                // timestamps use a branch-local monotonic sample clock for deterministic repeats.
                self.inst.clock_sample = idx;
                let (pcm, _) =
                    self.inst
                        .step_mechanical(bow_cmd, pressure_cmd, PathKind::DigitalPlaybackTap);
                self.inst.clock_sample = idx + 1;
                let frame = self.inst.observer.step(
                    pcm,
                    idx,
                    crate::observer::ObserverPathLabel::DigitalTap,
                );
                for b in 0..N_BANDS {
                    block_adapted_sum[b] += frame.adapted_band_energy[b];
                }
                pcm_f64.push(pcm);
                pcm_f32.push(pcm as f32);
                if cfg.log_per_sample {
                    let resid = predicted[10] - frame.adapted_band_energy[10];
                    logs_48k.push(SampleLogRow {
                        sample_index_48k: idx,
                        motor_command: bow_cmd,
                        available_history_blocks: k as u64,
                        adapted_observation: frame.adapted_band_energy[10],
                        intended_quality: intended_q,
                        prediction: predicted[10],
                        residual: resid,
                        applied_correction: effective_corr,
                    });
                }
            }

            let inv_n = 1.0 / cfg.block_samples as f64;
            let mut block_mean = [0.0; N_BANDS];
            for b in 0..N_BANDS {
                block_mean[b] = block_adapted_sum[b] * inv_n;
                block_adapted_sum[b] = 0.0;
            }
            // Residual between prediction and observed adapted performer band (used for model learning).
            let mut residual = [0.0; N_BANDS];
            for b in 0..N_BANDS {
                residual[b] = block_mean[b] - predicted[b];
                abs_residual_sum += residual[b].abs();
            }
            let features = NextResponsePredictor::features(&prev_adapted_obs, &motor_feat);
            if cfg.closed_loop {
                self.c_pred_update(&mut cs, &features, &residual);
            }
            // Performer correction for NEXT block computed from adapted performer residual and target:
            // bounded residual integral along mean band mismatch plus model-based bow column.
            let mut num = 0.0;
            let mut den = 1e-9;
            for b in 0..N_BANDS {
                // Expected change of the band per unit of bow speed.
                let s = cs.predictor.weights[b][N_BANDS] * BOW_FEATURE_SCALE;
                num += (qs.target_bands[b] - block_mean[b]) * s;
                den += s * s;
            }
            let rel_step = (0.03 * num / den) / qs.base_bow_speed;
            let raw_corr = rel_step.clamp(-cfg.correction_clamp, cfg.correction_clamp);
            if k + 1 >= cfg.correction_delay_blocks {
                bow_correction = raw_corr;
            }
            prev_adapted_obs = block_mean;
            adapted_sum
                .iter_mut()
                .zip(block_mean.iter())
                .for_each(|(a, &v)| *a += v);
        }

        // Fixed independent judge reset before every branch, reading raw PCM waveform only.
        self.judge.reset();
        let mut judge_band: [f64; N_BANDS] = [0.0; N_BANDS];
        for (i, &x) in pcm_f64.iter().enumerate() {
            let fr = self
                .judge
                .step(x, i as u64, crate::observer::ObserverPathLabel::DigitalTap);
            for b in 0..N_BANDS {
                judge_band[b] += fr.band_energy[b];
            }
        }
        for v in &mut judge_band {
            *v /= n_samples as f64;
        }
        let mut loss = 0.0;
        let mut signed = 0.0_f64;
        for b in 0..N_BANDS {
            let d = (judge_band[b] - self.target_raw_judge[b]) / (self.target_raw_judge[b] + 1e-9);
            loss += d * d;
            signed += (judge_band[b].max(1e-12)).ln() - (self.target_raw_judge[b].max(1e-12)).ln();
        }
        loss = (loss / N_BANDS as f64).sqrt();
        signed /= N_BANDS as f64;

        let first_changed = partner_pcm_f32.and_then(|p| {
            if p.len() != pcm_f32.len() {
                Some(1u64)
            } else {
                pcm_f32
                    .iter()
                    .zip(p.iter())
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                    .map(|i| i as u64)
            }
        });

        // Restore M state untouched check support: M snapshot stored in rosin at end.
        let blocks = cfg.n_blocks.max(1) as f64;

        BranchOutcome {
            pcm_f32,
            pcm_f64,
            loss,
            signed_observable: signed,
            first_correction_sample: (cfg.correction_delay_blocks * cfg.block_samples) as u64,
            first_changed_pcm_sample: first_changed.map(|i| i + 1),
            max_abs_correction: max_abs_corr,
            saturated_blocks,
            mean_judge_band_energy: judge_band,
            mean_adapted_band_energy: adapted_sum.map(|v| v / blocks),
            mean_adapted_prediction_error: abs_residual_sum / (blocks * N_BANDS as f64),
            mean_quality_distance: loss,
            logs_48k,
        }
    }

    fn c_pred_update(
        &self,
        cs: &mut CoordinationSnapshot,
        features: &[f64; 35],
        residual: &[f64; N_BANDS],
    ) {
        cs.predictor.online_update(features, residual, 0.02, 0.03);
    }
}

impl WorldRunner {
    /// Build a deterministic baseline fixture with non-trivial R ringing, distinct
    /// cold/warm M contact states, silence-adapted vs context-adapted P hearing states,
    /// two non-zero competent C coordination checkpoints and two Q interpretations.
    pub fn baseline() -> Self {
        // Warm contact preconditioning on a separate instrument, then capture M only.
        let mut warm_inst = Instrument::new(48000.0);
        let pre = StrokeCommand {
            duration_samples: 96000,
            attack_samples: 960,
            release_samples: 4800,
            bow_speed: 0.34,
            pressure_scale: 1.05,
        };
        let mut pcm = vec![0.0; pre.duration_samples];
        let mut ff = vec![0.0; pre.duration_samples];
        warm_inst.render_stroke_into(&pre, PathKind::DigitalPlaybackTap, &mut pcm, &mut ff);
        let m_warm = warm_inst.rosin.snapshot();

        // Common R ringing baseline: resonant mechanical/observer state after a medium stroke,
        // with string/body/room/filter state identical at every branch start.
        let mut base_inst = Instrument::new(48000.0);
        base_inst.set_contact_point(0.13);
        let mid = StrokeCommand {
            duration_samples: 24000,
            attack_samples: 1200,
            release_samples: 3600,
            bow_speed: 0.30,
            pressure_scale: 1.0,
        };
        base_inst.render_stroke_into(
            &mid,
            PathKind::DigitalPlaybackTap,
            &mut pcm[..24000],
            &mut ff[..24000],
        );
        let r_snapshot = RingingSnapshot::from_instrument(&base_inst);

        // P warm adaptation from context-adapted observer envelope mean history.
        let mut p_warm_arr = [0.0; N_BANDS];
        for (i, &v) in base_inst.observer.snapshot().adaptation.iter().enumerate() {
            p_warm_arr[i] = v.max(1e-4);
        }
        // Ensure P warm is meaningfully non-zero even if filter warmup is young:
        for (i, slot) in p_warm_arr.iter_mut().enumerate() {
            *slot = slot.max(0.05 * (1.0 - (i as f64) / 40.0));
        }

        // Estimate bow-speed sensitivity of performer adapted bands by finite difference
        // on two reference bow speeds (competent non-zero initial weights, never zero).
        let lo_a = measure_adapted(0.30);
        let hi_a = measure_adapted(0.34);
        let mid_a = measure_adapted(0.32);
        let mut predictor = NextResponsePredictor {
            weights: [[0.0; crate::predict::FEATURE_DIM]; N_BANDS],
            bias: [0.0; N_BANDS],
            revision: 0,
        };
        for b in 0..N_BANDS {
            let s_b = (hi_a[b] - lo_a[b]) / 0.04;
            predictor.weights[b][N_BANDS] = s_b / BOW_FEATURE_SCALE;
            // May be negative; `predict` clamps its output, not the intercept.
            predictor.bias[b] = mid_a[b] - s_b * 0.32;
        }
        let mut retained_pred = predictor;
        for w_row in &mut retained_pred.weights {
            w_row[0] = 0.0024;
        }
        let target_bands = [0.0004; N_BANDS];
        let neutral_q = InterpretationSnapshot {
            target_bands,
            base_bow_speed: 0.32,
            feed_tilt: 0.0,
        };
        let retained_q = InterpretationSnapshot {
            target_bands,
            base_bow_speed: 0.32,
            feed_tilt: 0.4,
        };
        let c_reset = CoordinationSnapshot {
            predictor,
            curve: Curve::new(0.2, 4, 0.08),
            motor_record: MotorCoordinationRecord {
                net_drive: [0.0; 4],
                prev_drive: [0.0; 4],
                predicted_limb: [0.0; 4],
                prediction_variance: [0.0; 4],
                co_contraction: [0.1, 0.1],
                leads_s: [0.108, 0.108],
                finger_travel_time_s: 0.108,
                valid_mask: 0xFFFF,
                epoch: 0,
                sample_index: 0,
            },
        };
        let mut c_retained = c_reset;
        c_retained.predictor = retained_pred;
        c_retained.co_contraction_tweak();

        let mut runner = Self {
            inst: base_inst,
            judge: crate::observer::AuditoryObserver::new(48000.0),
            r_snapshot,
            m_cold: RosinState::default(),
            m_warm,
            p_silence: PerformerHearingSnapshot {
                adaptation: [0.0; N_BANDS],
            },
            p_warm: PerformerHearingSnapshot {
                adaptation: p_warm_arr,
            },
            c_reset,
            c_retained,
            q_reset: neutral_q,
            q_retained: retained_q,
            target_raw_judge: [0.0; N_BANDS],
        };
        // Fixed target raw judge profile from a reference neutral stroke run once.
        let ref_out = runner.run_branch(
            &WorldBranchConfig {
                world: 0,
                n_blocks: 32,
                block_samples: 240,
                correction_delay_blocks: 3,
                closed_loop: false,
                friction_model: FrictionModel::Memoryless,
                sham_disconnected: false,
                adaptation_tau_s: 1.2,
                correction_clamp: 0.03,
                override_contact: Some(RosinState::default()),
                override_adaptation: None,
                log_per_sample: false,
            },
            None,
        );
        runner.target_raw_judge = ref_out.mean_judge_band_energy;
        // Scale default C/Q targets to the reference judge band level so residuals are meaningful.
        runner.q_reset.target_bands = ref_out.mean_adapted_band_energy.map(|x| x * 1.08);
        runner.q_retained.target_bands = ref_out.mean_adapted_band_energy.map(|x| x * 0.92);
        runner.inst.clock_sample = 0;
        runner
    }

    pub fn m_warm_state(&self) -> RosinState {
        self.m_warm
    }
}

/// Mean adapted band energy of a memoryless instrument bowed steadily at `bow_speed`.
fn measure_adapted(bow_speed: f64) -> [f64; N_BANDS] {
    let mut ri = Instrument::new(48000.0);
    ri.friction_model = FrictionModel::Memoryless;
    let mut scratch = vec![0.0; 240];
    let mut acc = [0.0; N_BANDS];
    let cmd = StrokeCommand {
        bow_speed,
        duration_samples: 1_000_000_000,
        attack_samples: 0,
        release_samples: 0,
        pressure_scale: 1.0,
    };
    for b in 0..32 {
        let s = ri.process_dsp_block(
            &cmd,
            b * 240,
            240,
            PathKind::DigitalPlaybackTap,
            &mut scratch,
        );
        for k in 0..N_BANDS {
            acc[k] += s.adapted_band_energy_mean[k] / 32.0;
        }
    }
    acc
}

impl CoordinationSnapshot {
    fn co_contraction_tweak(&mut self) {
        self.motor_record.epoch = 1;
    }
}

/// Result of silent rehearsal audit with explicit activity counters and M-state checks.
#[derive(Clone, Copy, Debug)]
pub struct RehearsalStats {
    pub updates: u32,
    pub real_seconds: f64,
    pub instrument_calls: u64,
    pub samples_written: u64,
    pub contact_updates: u64,
    pub first_stroke_loss: f64,
    pub m_state_bit_unchanged_during_silent: bool,
}

/// One simulated player: a bow force within 1% of nominal and a place in the phrase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitVariation {
    pub normal_force: f64,
    pub phase: f64,
}

/// The variation that belongs to unit `seed`. Equal seeds give equal units.
pub fn unit_variation(seed: u64) -> UnitVariation {
    // SplitMix64, so that neighbouring seeds are unrelated.
    let draw = |step: u64| -> f64 {
        let mut z = seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    UnitVariation {
        normal_force: 0.9 * (1.0 + 0.01 * (2.0 * draw(1) - 1.0)),
        phase: std::f64::consts::TAU * draw(2),
    }
}

/// Motor command and hearing history of silent rehearsal step `u`.
fn rehearsal_context(u: u32, phase: f64) -> ([f64; 3], [f64; N_BANDS]) {
    let s = (u as f64 * 0.37 + phase).sin();
    (
        [0.32 + 0.03 * s, 1.0, 0.13],
        [0.0003 + 0.00002 * s; N_BANDS],
    )
}

/// The step whose answer the scrambled arm hears at step `u`: every answer is used
/// once and, from two steps on, never with its own question.
fn scrambled_partner(u: u32, budget: u32) -> u32 {
    (u + budget / 2) % budget
}

/// Run one arm of a matched-budget rehearsal comparison on unit `seed`, which sets the
/// practice phase and the bow force of the practised and the tested instrument.
/// Silent arms never call the instrument and never modify contact M state.
pub fn run_rehearsal_arm(arm: &str, updates_budget: u32, seed: u64) -> RehearsalStats {
    let mut runner = WorldRunner::baseline();
    let mut learner = runner.c_reset.predictor;
    let teacher = runner.c_retained.predictor;
    let m_before = runner.inst.rosin.snapshot();
    let mut inst_calls = 0u64;
    let mut samples_written = 0u64;
    let mut contact_updates = 0u64;
    let mut real_seconds = 0.0;
    let unit = unit_variation(seed);
    runner.inst.rosin.params.normal_force = unit.normal_force;

    match arm {
        "no_practice" => {}
        "silent_forward" | "silent_scrambled" => {
            for u in 0..updates_budget {
                let (motor, hist) = rehearsal_context(u, unit.phase);
                let feats = NextResponsePredictor::features(&hist, &motor);
                // Both arms ask the same questions and hear the same set of answers.
                let answer_step = if arm == "silent_scrambled" {
                    scrambled_partner(u, updates_budget)
                } else {
                    u
                };
                let (answer_motor, answer_hist) = rehearsal_context(answer_step, unit.phase);
                let target_next = teacher.predict(&answer_hist, &answer_motor);
                let pred = learner.predict(&hist, &motor);
                let residual: [f64; N_BANDS] = std::array::from_fn(|i| target_next[i] - pred[i]);
                learner.online_update(&feats, &residual, 0.05, 0.02);
            }
        }
        "real_practice" => {
            for u in 0..updates_budget {
                let (motor, _) = rehearsal_context(u, unit.phase);
                runner.inst.clock_sample = (u as u64) * 64;
                let mut band_sum = [0.0; N_BANDS];
                for j in 0..64u64 {
                    let (pcm, _) = runner.inst.step_mechanical(
                        motor[0],
                        motor[1],
                        PathKind::DigitalPlaybackTap,
                    );
                    let fr = runner.inst.observer.step(
                        pcm,
                        j,
                        crate::observer::ObserverPathLabel::DigitalTap,
                    );
                    for b in 0..N_BANDS {
                        band_sum[b] += fr.adapted_band_energy[b];
                    }
                    samples_written += 1;
                }
                inst_calls += 1;
                contact_updates += 1;
                real_seconds += 64.0 / 48000.0;
                let obs = band_sum.map(|v| v / 64.0);
                let hist = [0.0003; N_BANDS];
                let pred = learner.predict(&hist, &motor);
                let feats = NextResponsePredictor::features(&hist, &motor);
                let residual: [f64; N_BANDS] = std::array::from_fn(|i| obs[i] - pred[i]);
                learner.online_update(&feats, &residual, 0.05, 0.02);
            }
        }
        _ => panic!("unknown rehearsal arm"),
    }

    // Check M state untouched DURING silent phase before resetting for post-reset probe.
    let m_end_of_training = runner.inst.rosin.snapshot();
    // First test stroke AFTER rehearsal, BEFORE any further adaptation: fresh instrument state below.
    runner.inst.observer.reset_adaptation();
    let _ = runner.r_snapshot;
    let mut eval_inst = Instrument::new(48000.0);
    eval_inst.friction_model = FrictionModel::Memoryless;
    eval_inst.rosin.params.normal_force = unit.normal_force;
    let mut prev = [0.0; N_BANDS];
    let mut err = 0.0;
    for b in 0..12usize {
        let motor = [0.32, 1.0, 0.13];
        let pred = learner.predict(&prev, &motor);
        eval_inst.clock_sample = (b * 240) as u64;
        let mut s = [0.0; N_BANDS];
        for j in 0..240u64 {
            let (pcm, _) =
                eval_inst.step_mechanical(motor[0], motor[1], PathKind::DigitalPlaybackTap);
            let fr =
                eval_inst
                    .observer
                    .step(pcm, j, crate::observer::ObserverPathLabel::DigitalTap);
            for k in 0..N_BANDS {
                s[k] += fr.adapted_band_energy[k] / 240.0;
            }
        }
        for k in 0..N_BANDS {
            err += (pred[k] - s[k]).abs() / N_BANDS as f64;
        }
        prev = s;
    }
    let silent = arm.starts_with("silent");
    RehearsalStats {
        updates: if arm == "no_practice" {
            0
        } else {
            updates_budget
        },
        real_seconds: if silent { 0.0 } else { real_seconds },
        instrument_calls: if silent { 0 } else { inst_calls },
        samples_written: if silent { 0 } else { samples_written },
        contact_updates: if silent { 0 } else { contact_updates },
        first_stroke_loss: err / 12.0,
        m_state_bit_unchanged_during_silent: m_before.excess_temperature.to_bits()
            == m_end_of_training.excess_temperature.to_bits()
            && m_before.shear_work.to_bits() == m_end_of_training.shear_work.to_bits(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> WorldBranchConfig {
        WorldBranchConfig {
            world: 0,
            n_blocks: 6,
            block_samples: 240,
            correction_delay_blocks: 3,
            closed_loop: false,
            friction_model: FrictionModel::Memoryless,
            sham_disconnected: false,
            adaptation_tau_s: 1.2,
            correction_clamp: 0.05,
            override_contact: None,
            override_adaptation: None,
            log_per_sample: false,
        }
    }

    #[test]
    fn the_baseline_predictor_reproduces_its_calibration() {
        let predictor = WorldRunner::baseline().c_reset.predictor;
        let mid = measure_adapted(0.32);
        let at = |bow| predictor.predict(&[0.0; N_BANDS], &[bow, 1.0, 0.13]);
        let slope = |b: usize| (measure_adapted(0.34)[b] - measure_adapted(0.30)[b]) / 0.04;
        let loudest = (0..N_BANDS)
            .max_by(|&a, &b| mid[a].total_cmp(&mid[b]))
            .unwrap();
        for (b, (got, want)) in at(0.32).iter().zip(mid.iter()).enumerate() {
            assert!((got - want).abs() < 1e-15, "band {b}");
        }
        let got = (at(0.33)[loudest] - at(0.32)[loudest]) / 0.01;
        assert!((got / slope(loudest) - 1.0).abs() < 1e-9);
    }

    /// The first correction is `0.03 * gap / slope`, relative to the bow speed, with the
    /// slope counted per unit of bow speed as the baseline measures it.
    #[test]
    fn the_correction_reads_the_slope_per_bow_speed() {
        let slope = 0.01;
        let mut r = WorldRunner::baseline();
        r.c_reset.predictor = NextResponsePredictor::default();
        r.c_reset.predictor.bias = [-slope * 0.32; N_BANDS]; // predicts silence at 0.32
        for row in &mut r.c_reset.predictor.weights {
            row[N_BANDS] = slope / BOW_FEATURE_SCALE;
        }
        r.q_reset.target_bands = [0.0005; N_BANDS];
        let mut c = cfg();
        c.n_blocks = 2;
        c.correction_delay_blocks = 1;
        c.closed_loop = true;
        c.log_per_sample = true;
        let got = r.run_branch(&c, None).logs_48k[240].applied_correction;
        let want = 0.03 * 0.0005 / slope / 0.32;
        assert!((got / want - 1.0).abs() < 0.02, "{got} instead of {want}");
    }

    /// Learning a pressure weight changes the prediction by the pressure that is rendered.
    #[test]
    fn the_predictor_sees_the_rendered_pressure() {
        let mut r = WorldRunner::baseline();
        r.c_reset.predictor = NextResponsePredictor::default();
        for row in &mut r.c_reset.predictor.weights {
            row[N_BANDS + 1] = 0.5; // the pressure feature is twice the pressure
        }
        let mut c = cfg();
        c.n_blocks = 1;
        c.log_per_sample = true;
        let out = r.run_branch(&c, None);
        assert!((out.logs_48k[0].prediction - 0.32 * 3.0).abs() < 1e-12);
    }

    #[test]
    fn the_prediction_error_belongs_to_the_predictor() {
        let mut r = WorldRunner::baseline();
        r.c_reset.predictor = NextResponsePredictor::default();
        let silent = r.run_branch(&cfg(), None);
        // A predictor that always says zero is wrong by exactly what was heard.
        let heard = silent.mean_adapted_band_energy.iter().sum::<f64>() / N_BANDS as f64;
        assert!(heard > 0.0);
        assert!((silent.mean_adapted_prediction_error / heard - 1.0).abs() < 1e-12);
        r.c_reset.predictor.bias = [1.0; N_BANDS];
        let loud = r.run_branch(&cfg(), None);
        assert_eq!(silent.pcm_f32, loud.pcm_f32);
        assert!(loud.mean_adapted_prediction_error > 0.9);
    }

    #[test]
    fn scrambling_uses_every_answer_once_and_never_its_own() {
        for budget in [2u32, 7, 100] {
            let mut used = vec![0u32; budget as usize];
            for u in 0..budget {
                let partner = scrambled_partner(u, budget);
                assert_ne!(partner, u);
                assert_ne!(rehearsal_context(partner, 0.4), rehearsal_context(u, 0.4));
                used[partner as usize] += 1;
            }
            assert!(used.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn units_are_distinct_runs_and_repeat_by_seed() {
        for arm in [
            "no_practice",
            "silent_forward",
            "silent_scrambled",
            "real_practice",
        ] {
            let loss = |seed| run_rehearsal_arm(arm, 20, seed).first_stroke_loss;
            assert_eq!(loss(1000).to_bits(), loss(1000).to_bits(), "{arm}");
            assert_ne!(loss(1000).to_bits(), loss(1037).to_bits(), "{arm}");
        }
        let loss = |arm| run_rehearsal_arm(arm, 20, 1000).first_stroke_loss;
        assert_ne!(loss("silent_forward"), loss("silent_scrambled"));
        for seed in 0..200 {
            assert!((unit_variation(seed).normal_force / 0.9 - 1.0).abs() <= 0.01);
        }
    }
}
