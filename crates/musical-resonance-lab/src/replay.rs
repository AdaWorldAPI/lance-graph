//! Replayable motor-prediction loop.
//! At block start t we record motor command, context id and predicted auditory
//! band energy over [t, t + delay). At t + delay we compare against observed
//! band energy accumulated over the exact same interval. Sensory prediction
//! error is kept strictly separate from distance to intended acoustic-quality
//! proxies. Updates happen only at block boundaries outside DSP stepping.

use crate::instrument::{Instrument, StrokeCommand, SubsystemSnapshots};
use crate::observer::N_BANDS;
use crate::predict::{NextResponsePredictor, MOTOR_DIM};
use crate::room::PathKind;

pub const REPLAY_CAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    TrueFeedback,
    Frozen,
    OpenLoop,
    ShuffledFeedback,
    ResetMemory,
    SilentMemory,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayRecord {
    pub start_sample: u64,
    pub end_sample: u64,
    pub motor: [f64; MOTOR_DIM],
    pub context_id: u64,
    pub predicted: [f64; N_BANDS],
    pub observed: [f64; N_BANDS],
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
    pub bow_correction: f64,
    pub prev_band_energy: [f64; N_BANDS],
    pub block_idx: usize,
    pub context_id: u64,
    pub history_count: usize,
    pub history: [ReplayRecord; REPLAY_CAP],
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
    pub mean_quality_distance: f64,
    pub mean_output_rms: f64,
    pub rms_ratio_to_open_loop: f64,
    pub mean_bow_correction: f64,
    pub mean_onset_offset: f64,
}

pub struct ClosedLoop {
    pub predictor: NextResponsePredictor,
    pub history: [ReplayRecord; REPLAY_CAP],
    pub history_count: usize,
    pub context_id: u64,
    pub block_idx: usize,
    pub prev_band_energy: [f64; N_BANDS],
    pub bow_correction: f64,
    pub seed: u64,
}

impl ClosedLoop {
    pub fn new(predictor: NextResponsePredictor, seed: u64) -> Self {
        Self {
            predictor,
            history: [ReplayRecord::default(); REPLAY_CAP],
            history_count: 0,
            context_id: 0,
            block_idx: 0,
            prev_band_energy: [0.0; N_BANDS],
            bow_correction: 0.0,
            seed,
        }
    }

    pub fn checkpoint(&self, inst: &Instrument) -> LoopCheckpoint {
        LoopCheckpoint {
            instrument: inst.snapshot_subsystems(),
            predictor: self.predictor.snapshot(),
            bow_correction: self.bow_correction,
            prev_band_energy: self.prev_band_energy,
            block_idx: self.block_idx,
            context_id: self.context_id,
            history_count: self.history_count,
            history: self.history,
        }
    }

    pub fn restore_checkpoint(&mut self, inst: &mut Instrument, cp: &LoopCheckpoint) {
        inst.restore_subsystems(&cp.instrument);
        self.predictor.restore(&cp.predictor);
        self.block_idx = cp.block_idx;
        self.context_id = cp.context_id;
        self.history_count = cp.history_count;
        self.history = cp.history;
        self.bow_correction = cp.bow_correction;
        self.prev_band_energy = cp.prev_band_energy;
    }

    /// Replay log integrity: recompute sensory error from stored predicted/observed pairs.
    pub fn recompute_record_error(rec: &ReplayRecord) -> f64 {
        sensory_error(&rec.predicted, &rec.observed)
    }

    /// Runs blocks continuing from this loop's persistent continuation state (previous
    /// band energy, bow correction, global block index). Checkpoints capture that same state.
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
        let mut sum_onset = 0.0;
        let mut onset_cnt = 0usize;

        for _ in 0..n_blocks {
            let global_step = self.block_idx;
            if mode == LoopMode::ResetMemory && global_step.is_multiple_of(8) {
                self.predictor.reset();
            }
            // Motor command at block start t: bow speed, pressure, contact point, plus bounded correction.
            let correction = match mode {
                LoopMode::OpenLoop => 0.0,
                _ => self.bow_correction,
            };
            let applied_bow = (base_cmd.bow_speed * (1.0 + correction)).max(0.0);
            let phrase =
                1.0 + 0.12 * (0.37 * (global_step as f64 + self.context_id as f64 * 3.0)).sin();
            let motor = [
                applied_bow * phrase,
                base_cmd.pressure_scale,
                inst.rosin.params.contact_point,
            ];
            let band_env_input = self.prev_band_energy;
            let predicted = self.predictor.predict(&band_env_input, &motor);

            let start_sample = inst.clock_sample;
            let block_cmd = StrokeCommand {
                bow_speed: motor[0],
                ..base_cmd
            };
            let summary = inst.process_dsp_block(
                &block_cmd,
                global_step * block_samples,
                block_samples,
                path,
                &mut pcm_scratch,
            );
            let end_sample = inst.clock_sample;

            self.prev_band_energy = summary.band_energy_mean;
            let err = sensory_error(&predicted, &summary.band_energy_mean);
            let proxy = quality_proxy(&summary);
            let qdist = l2(&proxy, &intended_quality);
            sum_err += err;
            sum_q += qdist;
            sum_rms += summary.rms;
            sum_corr += correction;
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
                observed: summary.band_energy_mean,
                sensory_error: err,
                quality_distance: qdist,
                model_revision: self.predictor.revision,
                seed: self.seed,
            };

            // Choose feedback residual at boundary t + delay (outside audio DSP callback).
            match mode {
                LoopMode::OpenLoop => {}
                LoopMode::Frozen => {
                    // Weights frozen, but bounded motor correction toward target profile still runs.
                    self.bow_correction =
                        motor_correction_for_target(&self.predictor, &rec.predicted, &target_bands);
                }
                LoopMode::TrueFeedback | LoopMode::ResetMemory => {
                    let residual: [f64; N_BANDS] =
                        std::array::from_fn(|i| rec.observed[i] - rec.predicted[i]);
                    let features = NextResponsePredictor::features(&band_env_input, &motor);
                    self.predictor
                        .online_update(&features, &residual, learning_rate, 0.05);
                    self.bow_correction =
                        motor_correction_for_target(&self.predictor, &rec.predicted, &target_bands);
                }
                LoopMode::ShuffledFeedback => {
                    // Equal delay and equal update budget, but residual paired from a permuted prior block.
                    if self.history_count > 1 {
                        let idx =
                            (self.block_idx.wrapping_mul(17).wrapping_add(5)) % self.history_count;
                        let donor = &self.history[idx];
                        let residual: [f64; N_BANDS] =
                            std::array::from_fn(|i| donor.observed[i] - donor.predicted[i]);
                        let features = NextResponsePredictor::features(&band_env_input, &motor);
                        self.predictor
                            .online_update(&features, &residual, learning_rate, 0.05);
                        self.bow_correction = motor_correction_for_target(
                            &self.predictor,
                            &rec.predicted,
                            &target_bands,
                        );
                    }
                }
                LoopMode::SilentMemory => {
                    // Memory advances (history written) but carries zero effective residual.
                    self.bow_correction = 0.0;
                }
            }

            let slot = self.block_idx % REPLAY_CAP;
            self.history[slot] = rec;
            self.history_count = (self.history_count + 1).min(REPLAY_CAP);
            self.block_idx += 1;
            self.context_id += 1;
            records.push(rec);
        }
        let nb = n_blocks.max(1) as f64;
        let final_err = err_mean_tail(&records);
        (
            records,
            LoopSummary {
                mean_sensory_error: sum_err / nb,
                final_sensory_error: final_err,
                mean_quality_distance: sum_q / nb,
                mean_output_rms: sum_rms / nb,
                rms_ratio_to_open_loop: 1.0,
                mean_bow_correction: sum_corr / nb,
                mean_onset_offset: if onset_cnt > 0 {
                    sum_onset / onset_cnt as f64
                } else {
                    -1.0
                },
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

/// DERIVED acoustic quality correlates: [low-band share, mid-band share, high-band share, log RMS].
/// These are signal descriptors, NOT measurements of human feeling.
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
    // Bounded Gauss-Newton step along the model's bow-speed sensitivity column.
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
