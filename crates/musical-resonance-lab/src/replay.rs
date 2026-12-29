//! Replayable motor-prediction loop.
//! At block start t we record motor command, context id and predicted performer
//! band response over [t, t + delay) using ONLY history available at block start.
//! At t + delay we compare against observed performer-adapted band energy over the
//! exact same interval. Raw band energies remain available for the independent
//! judge. Sensory prediction error, last-value baseline error (computed on the
//! SAME recorded stream), dB error per valid band, level and quality-proxy distance
//! are reported separately. Updates happen only at block boundaries outside DSP.

use crate::curve::CurveMotorRef;
use crate::instrument::{Instrument, StrokeCommand, SubsystemSnapshots};
use crate::observer::N_BANDS;
use crate::predict::{NextResponsePredictor, MOTOR_DIM};
use crate::room::PathKind;

pub const REPLAY_CAP: usize = 64;
pub const SHUFFLE_DELAY_BLOCKS: usize = 5;
pub const RESET_PERIOD_BLOCKS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    TrueFeedback,
    Frozen,
    OpenLoop,
    /// Direct non-model error-integral feedback (zero predictor weight updates).
    Direct,
    ShuffledFeedback,
    /// Online updates every block on a matched budget, periodic restore to a
    /// competent baseline checkpoint (never zero weights).
    ResetMemory,
    /// Alias of open loop retained for compatibility; NOT silent rehearsal.
    SilentMemory,
}

impl LoopMode {
    fn learns(self) -> bool {
        matches!(
            self,
            LoopMode::TrueFeedback | LoopMode::ShuffledFeedback | LoopMode::ResetMemory
        )
    }

    fn corrects(self) -> bool {
        !matches!(self, LoopMode::OpenLoop | LoopMode::SilentMemory)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayRecord {
    pub start_sample: u64,
    pub end_sample: u64,
    pub motor: [f64; MOTOR_DIM],
    pub context_id: u64,
    pub predicted: [f64; N_BANDS],
    pub observed: [f64; N_BANDS],
    pub raw_observed: [f64; N_BANDS],
    /// Last-value predictor on the exact same recorded stream (`prev observed`).
    pub last_value_pred: [f64; N_BANDS],
    pub sensory_error: f64,
    pub quality_distance: f64,
    pub model_revision: u64,
    pub seed: u64,
}

impl Default for ReplayRecord {
    fn default() -> Self {
        Self {
            start_sample: 0,
            end_sample: 0,
            motor: [0.0; MOTOR_DIM],
            context_id: 0,
            predicted: [0.0; N_BANDS],
            observed: [0.0; N_BANDS],
            raw_observed: [0.0; N_BANDS],
            last_value_pred: [0.0; N_BANDS],
            sensory_error: 0.0,
            quality_distance: 0.0,
            model_revision: 0,
            seed: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct LoopCheckpoint {
    pub instrument: SubsystemSnapshots,
    pub predictor: NextResponsePredictor,
    /// Baseline that `ResetMemory` restores.
    pub competent_model: NextResponsePredictor,
    pub bow_correction: f64,
    pub prev_band_energy: [f64; N_BANDS],
    pub block_idx: usize,
    pub elapsed_samples: u64,
    pub context_id: u64,
    pub history_count: usize,
    pub updates_done: usize,
    pub history: [ReplayRecord; REPLAY_CAP],
    pub curve_ref: CurveMotorRef,
}

#[derive(Clone, Copy, Debug)]
pub struct LoopParams {
    pub base_cmd: StrokeCommand,
    pub mode: LoopMode,
    pub intended_quality: [f64; 4],
    pub path: PathKind,
    pub block_samples: usize,
    pub n_blocks: usize,
    pub learning_rate: f64,
    pub target_bands: [f64; N_BANDS],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopSummary {
    pub mean_sensory_error: f64,
    pub final_sensory_error: f64,
    pub tail_relative_rmse: f64,
    pub tail_last_value_relative_rmse: f64,
    pub mean_db_error_valid: f64,
    pub mean_last_value_db_error_valid: f64,
    pub mean_quality_distance: f64,
    pub mean_output_rms: f64,
    pub rms_ratio_to_open_loop: f64,
    pub mean_bow_correction: f64,
    pub mean_onset_offset: f64,
    pub weight_updates: usize,
    pub parameter_count: usize,
}

pub struct ClosedLoop {
    pub predictor: NextResponsePredictor,
    pub competent_model: NextResponsePredictor,
    pub history: [ReplayRecord; REPLAY_CAP],
    pub history_count: usize,
    pub context_id: u64,
    pub block_idx: usize,
    /// Samples rendered by this loop, whatever the block sizes were.
    pub elapsed_samples: u64,
    pub prev_band_energy: [f64; N_BANDS],
    pub bow_correction: f64,
    pub updates_done: usize,
    pub curve_ref: CurveMotorRef,
    pub seed: u64,
}

impl ClosedLoop {
    pub fn new(predictor: NextResponsePredictor, seed: u64) -> Self {
        Self {
            predictor,
            competent_model: predictor,
            history: [ReplayRecord::default(); REPLAY_CAP],
            history_count: 0,
            context_id: 0,
            block_idx: 0,
            elapsed_samples: 0,
            prev_band_energy: [0.0; N_BANDS],
            bow_correction: 0.0,
            updates_done: 0,
            curve_ref: CurveMotorRef::direct(),
            seed,
        }
    }

    pub fn checkpoint(&self, inst: &Instrument) -> LoopCheckpoint {
        LoopCheckpoint {
            instrument: inst.snapshot_subsystems(),
            predictor: self.predictor.snapshot(),
            competent_model: self.competent_model.snapshot(),
            bow_correction: self.bow_correction,
            prev_band_energy: self.prev_band_energy,
            block_idx: self.block_idx,
            elapsed_samples: self.elapsed_samples,
            context_id: self.context_id,
            history_count: self.history_count,
            updates_done: self.updates_done,
            history: self.history,
            curve_ref: self.curve_ref,
        }
    }

    pub fn restore_checkpoint(&mut self, inst: &mut Instrument, cp: &LoopCheckpoint) {
        inst.restore_subsystems(&cp.instrument);
        self.predictor.restore(&cp.predictor);
        self.competent_model.restore(&cp.competent_model);
        self.block_idx = cp.block_idx;
        self.elapsed_samples = cp.elapsed_samples;
        self.context_id = cp.context_id;
        self.history_count = cp.history_count;
        self.history = cp.history;
        self.bow_correction = cp.bow_correction;
        self.prev_band_energy = cp.prev_band_energy;
        self.updates_done = cp.updates_done;
        self.curve_ref = cp.curve_ref;
    }

    pub fn recompute_record_error(rec: &ReplayRecord) -> f64 {
        sensory_error(&rec.predicted, &rec.observed)
    }

    /// Runs blocks continuing from persistent continuation state (previous adapted
    /// band energy, bow correction, global block index and context id). `context_id`
    /// is a phrase/context identifier and is NEVER advanced per block inside run:
    /// the phrase phase advances strictly by `block_idx` (+1 per block, ~11.8 Hz),
    /// matching training and avoiding the earlier 4x (~47 Hz) rate drift.
    /// Splitting the same blocks over several calls gives the same trajectory.
    pub fn run(
        &mut self,
        inst: &mut Instrument,
        params: &LoopParams,
    ) -> (Vec<ReplayRecord>, LoopSummary) {
        let base_cmd = params.base_cmd;
        let mode = params.mode;
        let intended_quality = params.intended_quality;
        let path = params.path;
        let block_samples = params.block_samples;
        let n_blocks = params.n_blocks;
        let learning_rate = params.learning_rate;
        let target_bands = params.target_bands;
        let mut pcm_scratch = vec![0.0; block_samples];
        let mut records = Vec::with_capacity(n_blocks);
        let mut sum_err = 0.0;
        let mut sum_q = 0.0;
        let mut sum_rms = 0.0;
        let mut sum_corr = 0.0;
        let mut sum_db = 0.0;
        let mut sum_lv_db = 0.0;
        let mut sum_onset = 0.0;
        let mut onset_cnt = 0usize;

        for _ in 0..n_blocks {
            let global_step = self.block_idx;
            let correction = if mode.corrects() {
                self.bow_correction
            } else {
                0.0
            };
            let applied_bow = (base_cmd.bow_speed * (1.0 + correction)).max(0.0);
            let phrase =
                1.0 + 0.12 * (0.37 * (global_step as f64 + self.context_id as f64 * 3.0)).sin();
            let block_dt_s = block_samples as f64 / inst.sample_rate;
            let (ref_bow, finger_pos, _) = self.curve_ref.step(
                self.elapsed_samples as f64 / inst.sample_rate,
                block_dt_s,
                applied_bow * phrase,
            );
            let pressure_cmd = if self.curve_ref.kind == crate::curve::MotorRefKind::CurveChain {
                (base_cmd.pressure_scale * (1.0 + 0.1 * (finger_pos - 0.2))).max(0.05)
            } else {
                base_cmd.pressure_scale
            };
            // The predictor, the learner and the record see the command that is rendered.
            let motor = [ref_bow, pressure_cmd, inst.rosin.params.contact_point];
            let band_env_input = self.prev_band_energy;
            let last_value_pred = band_env_input;
            let predicted = self.predictor.predict(&band_env_input, &motor);

            let start_sample = inst.clock_sample;
            // Loop blocks run under sustained bowing (envelope = 1) so the phrase
            // contour and learned correction are the only motor modulations; the
            // elapsed-sample clock is continuous without release-tail clamping.
            let block_cmd = StrokeCommand {
                bow_speed: motor[0],
                pressure_scale: motor[1],
                duration_samples: 1_000_000_000,
                attack_samples: 0,
                release_samples: 0,
            };
            let summary = inst.process_dsp_block(
                &block_cmd,
                self.elapsed_samples as usize,
                block_samples,
                path,
                &mut pcm_scratch,
            );
            let end_sample = inst.clock_sample;

            let observed = summary.adapted_band_energy_mean;
            self.prev_band_energy = observed;
            let err = sensory_error(&predicted, &observed);
            let db_e = db_error_valid(&predicted, &observed, summary.valid_mask);
            let lv_db_e = db_error_valid(&last_value_pred, &observed, summary.valid_mask);
            let proxy = quality_proxy(&summary);
            let qdist = l2(&proxy, &intended_quality);
            sum_err += err;
            sum_q += qdist;
            sum_rms += summary.rms;
            sum_corr += correction;
            sum_db += db_e;
            sum_lv_db += lv_db_e;
            if summary.first_strong_onset_offset >= 0 {
                sum_onset += summary.first_strong_onset_offset as f64;
                onset_cnt += 1;
            }

            let rec = ReplayRecord {
                start_sample,
                end_sample,
                motor,
                context_id: self.context_id,
                predicted,
                observed,
                raw_observed: summary.band_energy_mean,
                last_value_pred,
                sensory_error: err,
                quality_distance: qdist,
                model_revision: self.predictor.revision,
                seed: self.seed,
            };

            if mode.learns() {
                let residual: [f64; N_BANDS] = match mode {
                    LoopMode::ShuffledFeedback => {
                        let donor_idx =
                            (self.block_idx + REPLAY_CAP - SHUFFLE_DELAY_BLOCKS) % REPLAY_CAP;
                        let donor = &self.history[donor_idx];
                        std::array::from_fn(|i| donor.observed[i] - donor.predicted[i])
                    }
                    _ => std::array::from_fn(|i| rec.observed[i] - rec.predicted[i]),
                };
                let features = NextResponsePredictor::features(&band_env_input, &motor);
                self.predictor
                    .online_update(&features, &residual, learning_rate, 0.05);
                self.updates_done += 1;
                if mode == LoopMode::ResetMemory
                    && (self.block_idx + 1).is_multiple_of(RESET_PERIOD_BLOCKS)
                {
                    self.predictor.restore(&self.competent_model.snapshot());
                }
            }

            if mode.corrects() {
                self.bow_correction = match mode {
                    LoopMode::Direct => {
                        let mut me = 0.0;
                        let mut ma = 1e-12;
                        for b in 0..N_BANDS {
                            me += target_bands[b] - observed[b];
                            ma += target_bands[b].abs();
                        }
                        (self.bow_correction + 0.05 * (me / ma)).clamp(-0.03, 0.03)
                    }
                    _ => {
                        motor_correction_for_target(&self.predictor, &rec.predicted, &target_bands)
                    }
                };
            } else {
                self.bow_correction = 0.0;
            }

            let slot = self.block_idx % REPLAY_CAP;
            self.history[slot] = rec;
            self.history_count = (self.history_count + 1).min(REPLAY_CAP);
            self.block_idx += 1;
            self.elapsed_samples += block_samples as u64;
            records.push(rec);
        }
        let nb = n_blocks.max(1) as f64;
        let final_err = err_mean_tail(&records);
        let (tail_rel, lv_tail_rel) = tail_relative_errors(&records);
        (
            records,
            LoopSummary {
                mean_sensory_error: sum_err / nb,
                final_sensory_error: final_err,
                tail_relative_rmse: tail_rel,
                tail_last_value_relative_rmse: lv_tail_rel,
                mean_db_error_valid: sum_db / nb,
                mean_last_value_db_error_valid: sum_lv_db / nb,
                mean_quality_distance: sum_q / nb,
                mean_output_rms: sum_rms / nb,
                rms_ratio_to_open_loop: 1.0,
                mean_bow_correction: sum_corr / nb,
                mean_onset_offset: if onset_cnt > 0 {
                    sum_onset / onset_cnt as f64
                } else {
                    -1.0
                },
                weight_updates: self.updates_done,
                parameter_count: self.predictor.weights.len() * self.predictor.weights[0].len()
                    + self.predictor.bias.len(),
            },
        )
    }
}

pub fn sensory_error(pred: &[f64; N_BANDS], obs: &[f64; N_BANDS]) -> f64 {
    let mut s = 0.0;
    for i in 0..N_BANDS {
        let d = pred[i] - obs[i];
        s += d * d;
    }
    (s / N_BANDS as f64).sqrt()
}

/// Mean absolute decibel error over valid bands (floors prevent log(0)).
pub fn db_error_valid(pred: &[f64; N_BANDS], obs: &[f64; N_BANDS], valid_mask: u32) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for i in 0..N_BANDS {
        if (valid_mask >> i) & 1 == 1 {
            let db = 10.0 * ((pred[i].max(1e-12)) / (obs[i].max(1e-12))).log10();
            sum += db.abs();
            n += 1;
        }
    }
    if n > 0 {
        sum / n as f64
    } else {
        0.0
    }
}

/// DERIVED acoustic quality correlates: [low-band share, mid-band share, high-band share, log RMS].
pub fn quality_proxy(summary: &crate::instrument::BlockSummary) -> [f64; 4] {
    let mut low = 0.0;
    let mut mid = 0.0;
    let mut high = 0.0;
    for (i, &e) in summary.band_energy_mean.iter().enumerate() {
        if i < 11 {
            low += e;
        } else if i < 23 {
            mid += e;
        } else {
            high += e;
        }
    }
    let tot = (low + mid + high).max(1e-12);
    [
        low / tot,
        mid / tot,
        high / tot,
        (summary.rms.max(1e-12)).ln(),
    ]
}

fn l2(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let mut s = 0.0;
    for i in 0..4 {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

fn motor_correction_for_target(
    model: &NextResponsePredictor,
    predicted: &[f64; N_BANDS],
    target: &[f64; N_BANDS],
) -> f64 {
    let mut num = 0.0;
    let mut den = 1e-9;
    for b in 0..N_BANDS {
        let s = model.weights[b][N_BANDS];
        num += (target[b] - predicted[b]) * s;
        den += s * s;
    }
    (0.4 * num / den).clamp(-0.03, 0.03)
}

fn err_mean_tail(records: &[ReplayRecord]) -> f64 {
    if records.is_empty() {
        return 0.0;
    }
    let tail = records.len().min(8);
    records[records.len() - tail..]
        .iter()
        .map(|r| r.sensory_error)
        .sum::<f64>()
        / tail as f64
}

fn tail_relative_errors(records: &[ReplayRecord]) -> (f64, f64) {
    if records.is_empty() {
        return (0.0, 0.0);
    }
    let tail_n = records.len().min(40);
    let tail = &records[records.len() - tail_n..];
    let mut se = 0.0;
    let mut se_lv = 0.0;
    let mut so = 0.0;
    for r in tail {
        se += r
            .predicted
            .iter()
            .zip(r.observed.iter())
            .map(|(p, o)| (p - o) * (p - o))
            .sum::<f64>()
            / N_BANDS as f64;
        se_lv += r
            .last_value_pred
            .iter()
            .zip(r.observed.iter())
            .map(|(p, o)| (p - o) * (p - o))
            .sum::<f64>()
            / N_BANDS as f64;
        so += r.observed.iter().map(|v| v * v).sum::<f64>() / N_BANDS as f64;
    }
    ((se / so.max(1e-30)).sqrt(), (se_lv / so.max(1e-30)).sqrt())
}
