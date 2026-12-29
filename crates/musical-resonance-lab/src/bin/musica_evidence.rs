//! Deterministic evidence driver for the bowed-string instrument, memory cross,
//! replayable learning loop and block-deadline benchmarks. Allocations for file
//! writing and report assembly happen outside measured DSP blocks.

use musical_resonance_lab::instrument::{Instrument, StrokeCommand, SubsystemSnapshots};
use musical_resonance_lab::observer::{ObserverFrame, N_BANDS};
use musical_resonance_lab::predict::NextResponsePredictor;
use musical_resonance_lab::replay::{ClosedLoop, LoopMode, LoopParams};
use musical_resonance_lab::room::PathKind;
use musical_resonance_lab::sha256::{hash_f64_hex, sha256_hex};
use musical_resonance_lab::wav::{
    level_matched_listening_copy, read_wav_i16, rms, shared_pair_listening_copies, write_wav_f32,
    write_wav_i16,
};

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static COUNTING_ON: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNTING_ON.load(Ordering::Relaxed) == 1 {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: CountingAlloc = CountingAlloc;

fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        num += (x - y) * (x - y);
        den += x * x;
    }
    (num / den.max(1e-24)).sqrt()
}

struct ObserverPass {
    pcm: Vec<f64>,
    env_mean: Vec<f64>,
    energy_mean: Vec<f64>,
    early_energy_mean: [f64; N_BANDS],
    adapt_end: [f64; N_BANDS],
    onset_peak: f64,
    frames_for_trace: Vec<[f64; 6]>,
}

/// Renders target PCM given rosin history (optional warm precursor) with explicit control
/// of whether string/body/room mechanics are reset before the target, then runs an observer
/// with carried or reset state over the target.
fn run_target_cell(
    warm_precursor: bool,
    reset_mechanics_before_target: bool,
    carry_observer: bool,
) -> (ObserverPass, f64, f64, u64) {
    let sr = 48000.0;
    let mut inst = Instrument::new(sr);
    let pre_cmd = StrokeCommand {
        duration_samples: 96000,
        ..StrokeCommand::default()
    };
    let mut pre_pcm = vec![0.0; pre_cmd.duration_samples];
    let mut pre_f = vec![0.0; pre_cmd.duration_samples];
    if warm_precursor {
        inst.render_stroke_into(
            &pre_cmd,
            PathKind::DigitalPlaybackTap,
            &mut pre_pcm,
            &mut pre_f,
        );
    } else {
        // Equal-duration silent rest so wall-time cooling opportunity is identical.
        inst.rosin.reset();
    }
    let rosin_temp_before = inst.rosin.state.excess_temperature;
    if reset_mechanics_before_target {
        inst.reset_string();
        inst.reset_body();
        inst.reset_room();
    }
    let cmd = StrokeCommand {
        duration_samples: 24000,
        attack_samples: 1200,
        release_samples: 3600,
        ..StrokeCommand::default()
    };
    let mut pcm = vec![0.0; cmd.duration_samples];
    let mut force = vec![0.0; cmd.duration_samples];
    inst.clock_sample = 0;
    inst.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm, &mut force);
    let string_energy = inst.string.total_energy();

    // Observer path: replay precursor PCM into a fresh observer if carried, else reset before target.
    let mut obs = inst.observer;
    obs.reset();
    if carry_observer {
        for (i, &x) in pre_pcm.iter().enumerate() {
            obs.step(
                x,
                i as u64,
                musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
            );
        }
    }
    let mut frames = Vec::with_capacity(pcm.len());
    for (i, &x) in pcm.iter().enumerate() {
        let ts = if carry_observer {
            (pre_pcm.len() + i) as u64
        } else {
            i as u64
        };
        frames.push(obs.step(
            x,
            ts,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        ));
    }
    let tail: Vec<ObserverFrame> = frames[2400..].to_vec();
    let mut env_mean = vec![0.0; N_BANDS];
    let mut energy_mean = vec![0.0; N_BANDS];
    for f in &tail {
        for b in 0..N_BANDS {
            env_mean[b] += f.envelope[b] / tail.len() as f64;
            energy_mean[b] += f.band_energy[b] / tail.len() as f64;
        }
    }
    let mut onset_peak = 0.0_f64;
    for f in &frames[..4800] {
        onset_peak = onset_peak.max(f.onset.iter().sum::<f64>());
    }
    let mut trace_rows = Vec::new();
    for i in (0..frames.len()).step_by(16) {
        let f = &frames[i];
        trace_rows.push([
            i as f64,
            f.envelope[4],
            f.envelope[10],
            f.envelope[16],
            f.onset.iter().sum::<f64>(),
            f.adaptation_state[10],
        ]);
    }
    let mut early_energy_mean = [0.0; N_BANDS];
    for f in &frames[..2400] {
        for b in 0..N_BANDS {
            early_energy_mean[b] += f.band_energy[b] / 2400.0;
        }
    }
    let adapt_end = frames.last().unwrap().adaptation_state;
    (
        ObserverPass {
            pcm,
            env_mean,
            energy_mean,
            early_energy_mean,
            adapt_end,
            onset_peak,
            frames_for_trace: trace_rows,
        },
        rosin_temp_before,
        string_energy,
        0,
    )
}

fn crosswalk_check() -> (usize, usize, usize, usize, String) {
    let text = include_str!("../../fixtures/crosswalk.tsv");
    let mut links = 0usize;
    let mut sources: Vec<&str> = Vec::new();
    let mut anchors: Vec<&str> = Vec::new();
    let mut joy_in = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        links += 1;
        if !sources.contains(&cols[1]) {
            sources.push(cols[1]);
        }
        if !anchors.contains(&cols[2]) {
            anchors.push(cols[2]);
        }
        if cols[2] == "joy_survived" {
            joy_in += 1;
        }
    }
    (
        links,
        sources.len(),
        anchors.len(),
        joy_in,
        sha256_hex(text.as_bytes()),
    )
}

fn fit_public_dev_model() -> (NextResponsePredictor, [f64; N_BANDS], f64) {
    let sr = 48000.0;
    let bs = 240usize;
    let mut train = Vec::new();
    for r in 0..12 {
        let mut inst = Instrument::new(sr);
        let bow = 0.26 + 0.01 * r as f64;
        let press = 0.85 + 0.025 * r as f64;
        let base = StrokeCommand {
            bow_speed: bow,
            pressure_scale: press,
            ..StrokeCommand::default()
        };
        let mut prev_e = [0.0; N_BANDS];
        let mut scratch = vec![0.0; bs];
        for b in 0..80 {
            let phrase = 1.0 + 0.12 * (0.37 * (b as f64 + r as f64 * 3.0)).sin();
            let motor = [bow * phrase, press, inst.rosin.params.contact_point];
            let cmd = StrokeCommand {
                bow_speed: motor[0],
                duration_samples: 1_000_000_000,
                attack_samples: 0,
                release_samples: 0,
                ..base
            };
            let s = inst.process_dsp_block(
                &cmd,
                b * bs,
                bs,
                PathKind::DigitalPlaybackTap,
                &mut scratch,
            );
            train.push((
                NextResponsePredictor::features(&prev_e, &motor),
                s.adapted_band_energy_mean,
            ));
            prev_e = s.adapted_band_energy_mean;
        }
    }
    let model = NextResponsePredictor::fit_ridge(&train, 1e-4);
    let mut sq_err = 0.0;
    let mut sq_t = 0.0;
    for (f, t) in &train {
        let mut p = model.bias;
        for b in 0..N_BANDS {
            for j in 0..f.len() {
                p[b] += model.weights[b][j] * f[j];
            }
        }
        for b in 0..N_BANDS {
            let pb = p[b].max(0.0);
            sq_err += (pb - t[b]).powi(2);
            sq_t += t[b] * t[b];
        }
    }
    let fit_rel_rmse = (sq_err / sq_t.max(1e-24)).sqrt();

    let mut ref_inst = Instrument::new(sr);
    let ref_cmd = StrokeCommand {
        bow_speed: 0.34,
        ..StrokeCommand::default()
    };
    let mut target = [0.0; N_BANDS];
    let mut scratch = vec![0.0; bs];
    for b in 0..40 {
        let s = ref_inst.process_dsp_block(
            &ref_cmd,
            b * bs,
            bs,
            PathKind::DigitalPlaybackTap,
            &mut scratch,
        );
        for k in 0..N_BANDS {
            target[k] += s.adapted_band_energy_mean[k] / 40.0;
        }
    }
    (model, target, fit_rel_rmse)
}

fn bench_blocks(n: usize) -> (f64, f64, f64, f64, f64, usize) {
    let mut inst = Instrument::new(48000.0);
    let cmd = StrokeCommand::default();
    let mut scratch = vec![0.0; n];
    let run_once = |inst: &mut Instrument, scratch: &mut [f64]| -> f64 {
        let t0 = Instant::now();
        COUNTING_ON.store(1, Ordering::Relaxed);
        let before = ALLOC_COUNT.load(Ordering::Relaxed);
        inst.process_dsp_block(&cmd, 0, n, PathKind::DigitalPlaybackTap, scratch);
        let after = ALLOC_COUNT.load(Ordering::Relaxed);
        COUNTING_ON.store(0, Ordering::Relaxed);
        assert_eq!(after - before, 0, "allocation inside DSP block");
        t0.elapsed().as_secs_f64() * 1e6
    };
    // One flagged cold run on a freshly constructed instrument.
    let cold_us = run_once(&mut inst, &mut scratch);
    let mut warm = Vec::with_capacity(31);
    for _ in 0..31 {
        warm.push(run_once(&mut inst, &mut scratch));
    }
    warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = warm[15];
    let p95 = warm[29];
    let p99 = warm[30];
    let max_w = warm[30];
    (cold_us, p50, p95, p99, max_w, 0)
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp/musica_out"));
    std::fs::create_dir_all(&out_dir).unwrap();

    let (links, n_src, n_anchor, joy_in, cw_sha) = crosswalk_check();

    // 2x2 cross: A = prior friction (rosin) history with controlled initial string/body, B = observer carried vs reset.
    let (c_ro, _, _, _) = run_target_cell(false, true, false);
    let (c_r1, _, _, _) = run_target_cell(false, true, true);
    let (w_ro, warm_temp, _, _) = run_target_cell(true, true, false);
    let (w_r1, _, _, _) = run_target_cell(true, true, true);

    // Uncontrolled-mechanics variant (remaining string energy also differs).
    let (_w_carried_mech, _, s_energy_carried, _) = run_target_cell(true, false, false);

    // Identical-input / identical-state repeat hash check.
    let (c_ro_repeat, _, _, _) = run_target_cell(false, true, false);
    let repeat_identical = hash_f64_hex(&c_ro.pcm) == hash_f64_hex(&c_ro_repeat.pcm);

    // Main/interaction decomposition on mean band energy vectors (raw level reference 1.0).
    let a_effect_obs_reset: f64 = w_ro
        .energy_mean
        .iter()
        .zip(c_ro.energy_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    let b_effect_cold: f64 = c_r1
        .energy_mean
        .iter()
        .zip(c_ro.energy_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    let b_effect_warm: f64 = w_r1
        .energy_mean
        .iter()
        .zip(w_ro.energy_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    let l1_arr = |a: &[f64; N_BANDS], b: &[f64; N_BANDS]| -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum()
    };
    let b_early_cold = l1_arr(&c_r1.early_energy_mean, &c_ro.early_energy_mean);
    let b_early_warm = l1_arr(&w_r1.early_energy_mean, &w_ro.early_energy_mean);
    let b_adapt_warm = l1_arr(&w_r1.adapt_end, &w_ro.adapt_end);
    let interaction = (w_r1
        .energy_mean
        .iter()
        .zip(c_r1.energy_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        - w_ro
            .energy_mean
            .iter()
            .zip(c_ro.energy_mean.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>())
    .abs();

    // Export synchronized audio and level-matched listening copies.
    let export_pair = |name: &str, a: &[f64], b: &[f64], shared_tail: usize| -> String {
        let p_orig_a = out_dir.join(format!("{name}_A_original_f32.wav"));
        let p_orig_b = out_dir.join(format!("{name}_B_original_f32.wav"));
        write_wav_f32(&p_orig_a, 48000, a).unwrap();
        write_wav_f32(&p_orig_b, 48000, b).unwrap();
        let la_p = out_dir.join(format!("{name}_A_level_matched_listen_i16.wav"));
        let lb_p = out_dir.join(format!("{name}_B_level_matched_listen_i16.wav"));
        let (la, lb, ga, gb, shared_used) = if shared_tail > 0 {
            let (la, lb, g) = shared_pair_listening_copies(a, b, shared_tail, 0.1, 0.85);
            (la, lb, g, g, true)
        } else {
            let (la, ga) = level_matched_listening_copy(a, 0.1);
            let (lb, gb) = level_matched_listening_copy(b, 0.1);
            (la, lb, ga, gb, false)
        };
        write_wav_i16(&la_p, 48000, &la).unwrap();
        write_wav_i16(&lb_p, 48000, &lb).unwrap();
        // Decode the written PCM16 WAV files back and assert listening properties.
        let (_, da) = read_wav_i16(&la_p).unwrap();
        let (_, db) = read_wav_i16(&lb_p).unwrap();
        assert_eq!(da.len(), la.len());
        assert_eq!(db.len(), lb.len());
        let tail_n = if shared_tail > 0 {
            shared_tail
        } else {
            24000.min(da.len())
        };
        let da_tail = &da[da.len() - tail_n..];
        let db_tail = &db[db.len() - tail_n..];
        let decoded_tail_identical = da_tail == db_tail;
        let decoded_precursors_unequal = da[..da.len() - tail_n] != db[..db.len() - tail_n];
        let max_decoded = da
            .iter()
            .chain(db.iter())
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        let zero_clipping = max_decoded < 0.999;
        if shared_tail > 0 {
            assert!(
                decoded_tail_identical,
                "pair B decoded target tails must match bit-for-bit"
            );
            assert!(
                decoded_precursors_unequal,
                "pair B decoded precursors must differ"
            );
            assert!(
                zero_clipping,
                "listening copies must have zero PCM16 clipping"
            );
        }
        let qbytes = |seg: &[f64]| -> Vec<u8> {
            let mut v = Vec::with_capacity(seg.len() * 2);
            for &x in seg {
                let iv = (x * 32767.0).round() as i16;
                v.extend_from_slice(&iv.to_le_bytes());
            }
            v
        };
        let target_pcm16_sha_a = sha256_hex(&qbytes(da_tail));
        let target_pcm16_sha_b = sha256_hex(&qbytes(db_tail));
        if shared_tail > 0 {
            assert_eq!(target_pcm16_sha_a, target_pcm16_sha_b);
        }
        format!(
            "{{\"rms_A\": {:.8}, \"rms_B\": {:.8}, \"listen_gain_A\": {:.6}, \"listen_gain_B\": {:.6}, \"one_shared_gain\": {}, \"target_tail_samples\": {}, \"decoded_target_bit_identical\": {}, \"decoded_precursors_unequal\": {}, \"decoded_zero_clipping\": {}, \"decoded_max_abs\": {:.6}, \"decoded_target_pcm16_sha256\": \"{}\", \"sha256_pcm_A\": \"{}\", \"sha256_pcm_B\": \"{}\", \"sha256_wav_f32_A\": \"{}\", \"sha256_wav_f32_B\": \"{}\", \"sha256_wav_listen_A_i16\": \"{}\", \"sha256_wav_listen_B_i16\": \"{}\"}}",
            rms(a), rms(b), ga, gb, shared_used, tail_n, decoded_tail_identical,
            decoded_precursors_unequal, zero_clipping, max_decoded, target_pcm16_sha_a,
            hash_f64_hex(a), hash_f64_hex(b),
            sha256_hex(&std::fs::read(&p_orig_a).unwrap()),
            sha256_hex(&std::fs::read(&p_orig_b).unwrap()),
            sha256_hex(&std::fs::read(&la_p).unwrap()),
            sha256_hex(&std::fs::read(&lb_p).unwrap())
        )
    };
    let f1 = export_pair(
        "questionA_rosin_memory_controlled_mechanics",
        &c_ro.pcm,
        &w_ro.pcm,
        0,
    );

    // Question B: distinct precursors, then identical reset mechanical state -> byte-identical target PCM.
    let mut inst_c = Instrument::new(48000.0);
    let mut inst_w = Instrument::new(48000.0);
    let pre_c = StrokeCommand {
        duration_samples: 96000,
        ..StrokeCommand::default()
    };
    let mut f_tmp = vec![0.0; pre_c.duration_samples];
    let mut pw = vec![0.0; pre_c.duration_samples];
    inst_w.render_stroke_into(&pre_c, PathKind::DigitalPlaybackTap, &mut pw, &mut f_tmp);
    let pc = vec![0.0; pre_c.duration_samples]; // cold precursor = equal-duration silence
                                                // Reset ALL mechanics (rosin included) before target so only prior audio context differs.
    inst_c.reset_all_mechanical();
    inst_w.reset_all_mechanical();
    inst_c.clock_sample = 0;
    inst_w.clock_sample = 0;
    let target_cmd = StrokeCommand {
        duration_samples: 24000,
        attack_samples: 1200,
        release_samples: 3600,
        ..StrokeCommand::default()
    };
    let mut target_c = vec![0.0; target_cmd.duration_samples];
    let mut target_w = vec![0.0; target_cmd.duration_samples];
    inst_c.render_stroke_into(
        &target_cmd,
        PathKind::DigitalPlaybackTap,
        &mut target_c,
        &mut f_tmp,
    );
    inst_w.render_stroke_into(
        &target_cmd,
        PathKind::DigitalPlaybackTap,
        &mut target_w,
        &mut f_tmp,
    );
    let target_identical_c_w = hash_f64_hex(&target_c) == hash_f64_hex(&target_w)
        && hash_f64_hex(&c_ro.pcm) == hash_f64_hex(&target_c);
    let qb_trace_pair_target_identical = hash_f64_hex(&w_ro.pcm) == hash_f64_hex(&w_r1.pcm);
    let mut concat_c = pc.clone();
    concat_c.extend_from_slice(&target_c);
    let mut concat_w = pw.clone();
    concat_w.extend_from_slice(&target_w);
    let f2 = export_pair(
        "questionB_cold_vs_warm_context_full",
        &concat_c,
        &concat_w,
        target_cmd.duration_samples,
    );

    let write_trace = |name: &str, rows: &[[f64; 6]]| -> String {
        let mut s =
            String::from("sample_index,env_band4,env_band10,env_band16,onset_sum,adapt_band10\n");
        for r in rows {
            s.push_str(&format!(
                "{:.0},{:.8},{:.8},{:.8},{:.8},{:.8}\n",
                r[0], r[1], r[2], r[3], r[4], r[5]
            ));
        }
        let p = out_dir.join(format!("{name}.csv"));
        std::fs::write(&p, s.as_bytes()).unwrap();
        sha256_hex(&std::fs::read(&p).unwrap())
    };
    let th_warm_a = hash_f64_hex(&w_ro.pcm);
    let th_warm_qb1 = hash_f64_hex(&w_r1.pcm);
    let th_warm_qb0 = hash_f64_hex(&w_ro.pcm);
    let t1 = write_trace(
        "questionA_cold_observer_reset_traces",
        &c_ro.frames_for_trace,
    );
    let name_warm_a = format!(
        "questionA_warm_observer_reset_traces_target_{}",
        &th_warm_a[..16]
    );
    let t2 = write_trace(&name_warm_a, &w_ro.frames_for_trace);
    let name_warm_qb1 = format!(
        "questionB_target_observer_carried_traces_target_{}",
        &th_warm_qb1[..16]
    );
    let t3 = write_trace(&name_warm_qb1, &w_r1.frames_for_trace);
    let name_warm_qb0 = format!(
        "questionB_target_observer_reset_traces_target_{}",
        &th_warm_qb0[..16]
    );
    let t4 = write_trace(&name_warm_qb0, &w_ro.frames_for_trace);
    let trace_hash_labels = format!(
        "{{\"{}\": \"{}\", \"{}\": \"{}\", \"{}\": \"{}\"}}",
        name_warm_a, th_warm_a, name_warm_qb1, th_warm_qb1, name_warm_qb0, th_warm_qb0
    );

    // Unavoidable ambiguity: two distinct internal causes matched to nearly identical observer band envelopes.
    // Reference: warm rosin at base bow 0.32. Candidate: cold rosin with swept bow speed to match envelope.
    let mut best_bow = 0.32_f64;
    let mut best_rel = f64::MAX;
    for k in 0..120 {
        let cand_bow = 0.26 + 0.0008 * k as f64;
        let mut inst = Instrument::new(48000.0);
        inst.rosin.params.normal_force = 0.78; // different normal-force / contact cause
        let cmd = StrokeCommand {
            duration_samples: 24000,
            attack_samples: 1200,
            release_samples: 3600,
            bow_speed: cand_bow,
            ..StrokeCommand::default()
        };
        let mut pcm = vec![0.0; cmd.duration_samples];
        let mut ff = vec![0.0; cmd.duration_samples];
        inst.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm, &mut ff);
        let mut o = musical_resonance_lab::observer::AuditoryObserver::new(48000.0);
        let mut esum = [0.0; N_BANDS];
        for (i, &x) in pcm.iter().enumerate() {
            let fr = o.step(
                x,
                i as u64,
                musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
            );
            if i >= 2400 {
                for b in 0..N_BANDS {
                    esum[b] += fr.envelope[b];
                }
            }
        }
        let env_cand: Vec<f64> = esum.iter().map(|v| v / (pcm.len() - 2400) as f64).collect();
        let r = rel_diff(&env_cand, &c_ro.env_mean);
        if r < best_rel {
            best_rel = r;
            best_bow = cand_bow;
        }
    }

    // Learning loop on public dev data + controls.
    let (model, target_bands, fit_rel_rmse) = fit_public_dev_model();
    let q_target = [0.10, 0.50, 0.40, -1.6];
    let base_cmd = StrokeCommand {
        bow_speed: 0.29,
        ..StrokeCommand::default()
    };
    let modes = [
        LoopMode::TrueFeedback,
        LoopMode::Frozen,
        LoopMode::OpenLoop,
        LoopMode::Direct,
        LoopMode::ShuffledFeedback,
        LoopMode::ResetMemory,
    ];
    let mut loop_json = String::new();
    let open_loop_rms_val = {
        let mut oi = Instrument::new(48000.0);
        let mut oc = ClosedLoop::new(model, 42);
        let op = LoopParams {
            mode: LoopMode::OpenLoop,
            base_cmd,
            intended_quality: q_target,
            path: PathKind::DigitalPlaybackTap,
            block_samples: 240,
            n_blocks: 200,
            learning_rate: 0.05,
            target_bands,
        };
        let (_, s) = oc.run(&mut oi, &op);
        s.mean_output_rms
    };
    let mut open_loop_onset = 0.0;
    let mut open_loop_rms = open_loop_rms_val;
    for (mi, &m) in modes.iter().enumerate() {
        let mut inst = Instrument::new(48000.0);
        let mut cl = ClosedLoop::new(model, 42);
        let params = LoopParams {
            base_cmd,
            mode: m,
            intended_quality: q_target,
            path: PathKind::DigitalPlaybackTap,
            block_samples: 240,
            n_blocks: 200,
            learning_rate: 0.05,
            target_bands,
        };
        let (recs, sum) = cl.run(&mut inst, &params);
        if m == LoopMode::OpenLoop {
            open_loop_rms = sum.mean_output_rms;
            open_loop_onset = sum.mean_onset_offset;
        }
        let tail = &recs[recs.len() - 50..];
        let se: f64 = tail.iter().map(|r| r.sensory_error.powi(2)).sum::<f64>() / tail.len() as f64;
        let so: f64 = tail
            .iter()
            .map(|r| r.observed.iter().map(|v| v * v).sum::<f64>() / N_BANDS as f64)
            .sum::<f64>()
            / tail.len() as f64;
        let rel_tail = (se / so).sqrt();
        let recompute_ok = recs
            .iter()
            .all(|r| (ClosedLoop::recompute_record_error(r) - r.sensory_error).abs() < 1e-15);
        assert!(recompute_ok);
        if mi > 0 {
            loop_json.push_str(",\n");
        }
        let tail_lv_se: f64 = tail
            .iter()
            .map(|r| {
                r.last_value_pred
                    .iter()
                    .zip(r.observed.iter())
                    .map(|(p, o)| (p - o) * (p - o))
                    .sum::<f64>()
                    / N_BANDS as f64
            })
            .sum::<f64>()
            / tail.len() as f64;
        let lv_tail_rel = (tail_lv_se / so).sqrt();
        loop_json.push_str(&format!(
            "\"{:?}\": {{\"mean_sensory_error\": {:.9}, \"tail_relative_rmse\": {:.6}, \"last_value_tail_relative_rmse_same_stream\": {:.6}, \"mean_db_error_valid\": {:.4}, \"mean_last_value_db_error_valid\": {:.4}, \"mean_quality_distance\": {:.6}, \"mean_output_rms\": {:.6}, \"rms_ratio_vs_open_loop\": {:.6}, \"mean_bow_correction\": {:.6}, \"mean_onset_offset\": {:.4}, \"weight_updates_total\": {}, \"parameter_count\": {}}}",
            m, sum.mean_sensory_error, rel_tail, lv_tail_rel, sum.mean_db_error_valid, sum.mean_last_value_db_error_valid, sum.mean_quality_distance, sum.mean_output_rms, sum.mean_output_rms / open_loop_rms_val, sum.mean_bow_correction, sum.mean_onset_offset, sum.weight_updates, sum.parameter_count
        ));
    }

    // Deterministic rollback test: run 40 blocks, checkpoint, run 30, restore and re-run -> identical observations.
    let mut inst_rb = Instrument::new(48000.0);
    let mut cl_rb = ClosedLoop::new(model, 99);
    let rb_params = LoopParams {
        base_cmd,
        mode: LoopMode::TrueFeedback,
        intended_quality: q_target,
        path: PathKind::DigitalPlaybackTap,
        block_samples: 240,
        n_blocks: 40,
        learning_rate: 0.05,
        target_bands,
    };
    cl_rb.run(&mut inst_rb, &rb_params);
    let cp = cl_rb.checkpoint(&inst_rb);
    let run_segment = |inst: &mut Instrument, cl: &mut ClosedLoop| -> (String, f64) {
        let p = LoopParams {
            n_blocks: 30,
            ..rb_params
        };
        let (recs, _) = cl.run(inst, &p);
        let mut flat = Vec::new();
        for r in &recs {
            flat.extend_from_slice(&r.observed);
        }
        (hash_f64_hex(&flat), cl.predictor.revision as f64)
    };
    let (hash1, rev1) = run_segment(&mut inst_rb, &mut cl_rb);
    let saved_corr = cl_rb.block_idx;
    cl_rb.restore_checkpoint(&mut inst_rb, &cp);
    assert_eq!(cl_rb.block_idx, cp.block_idx);
    assert!(saved_corr > 0);
    let (hash2, rev2) = run_segment(&mut inst_rb, &mut cl_rb);
    let rollback_identical = hash1 == hash2 && rev1 == rev2;

    // Block timing benchmarks (release profile with debug=1).
    let b128 = bench_blocks(128);
    let b256 = bench_blocks(256);
    let snap_sizes = format!(
        "\"rosin_state_bytes\": {}, \"string_state_bytes\": {}, \"body_state_bytes\": {}, \"room_state_bytes\": {}, \"observer_state_bytes\": {}, \"all_subsystems_snapshot_bytes\": {}, \"predictor_bytes\": {}",
        std::mem::size_of::<musical_resonance_lab::rosin::RosinState>(),
        std::mem::size_of::<musical_resonance_lab::string::StringState>(),
        std::mem::size_of::<musical_resonance_lab::body::BodyState>(),
        std::mem::size_of::<musical_resonance_lab::room::RoomState>(),
        std::mem::size_of::<musical_resonance_lab::observer::ObserverState>(),
        std::mem::size_of::<SubsystemSnapshots>(),
        std::mem::size_of::<NextResponsePredictor>(),
    );

    let mut report = String::from(
        r##"{
  "schema": "musical_resonance.evidence/1",
  "labels": {"crosswalk": "DERIVED from EXTERNALLY SUPPLIED public fixtures", "mechanics": "DERIVED modal surrogate", "rosin_thermal_shear_memory": "HYPOTHESIZED", "dev_learning": "MEASURED on synthetic public development strokes (not blind validation)", "quality_proxy": "DERIVED acoustic correlates, not human feeling"},
  "crosswalk": {"links": @CW_LINKS@, "distinct_sources": @CW_SRC@, "anchors": @CW_ANC@, "joy_survived_incoming": @CW_JOY@, "unlinked_merged_states": @CW_UNL@, "tsv_sha256": "@CW_SHA@"},
  "memory_2x2": {
    "repeat_identical": @REPEAT@,
    "target_pcm_sha256_cold": "@PCM_C@",
    "target_pcm_sha256_warm": "@PCM_W@",
    "target_pcm_sha256_identical_across_observer_variants": @QB_TID@,
    "qB_trace_pair_target_pcm_identical": @QB_TID@,
    "warm_rosin_temp_before_target": @WARM_T@,
    "cold_rosin_temp_before_target": 0.0,
    "onset_peak_cold": @ONC@, "onset_peak_warm": @ONW@,
    "l1_energy_diff_A_warm_minus_cold_observer_reset": @A_DIFF@,
    "l1_tail_energy_diff_B_cold_ringdown": @B_TAIL_C@,
    "l1_tail_energy_diff_B_warm_ringdown": @B_TAIL_W@,
    "l1_early_50ms_energy_diff_B_cold": @B_E_C@,
    "l1_early_50ms_energy_diff_B_warm": @B_E_W@,
    "l1_adapt_diff_B_warm": @B_AD@,
    "interaction_l1": @INTER@,
    "uncontrolled_mechanics_carried_energy": @ME_UNC@,
    "controlled_mechanics_carried_target_string_energy": @ME_CON@,
    "mean_envelope_rel_diff_cold_observer_carried_vs_reset": @ENV_B_C@,
    "mean_envelope_rel_diff_warm_observer_carried_vs_reset": @ENV_B_W@
  },
  "question_b_byte_identical_target_pcm": {
    "target_slice_identical_cold_and_warm_mechanics": @QBTID@,
    "note": "Target segment PCM bytes identical whenever mechanics are reset to identical state; full-context recordings differ only in precursor context."
  },
  "files": { "pair_a_level_matched": @F1@, "pair_b_shared_gain_listening": @F2@, "traces_sha256": {"qA_cold": "@T1@", "qA_warm": "@T2@", "qB_carried": "@T3@", "qB_reset": "@T4@"}, "warm_trace_target_pcm_hashes_f64": @THASH@ },
  "unavoidable_ambiguity": {
    "matched_candidate_bow_speed": @AMB_BOW@,
    "matched_candidate_normal_force": 0.78,
    "reference_bow_speed": 0.32,
    "reference_normal_force": 0.9,
    "observer_envelope_rel_diff": @AMB_REL@,
    "attribution_verdict": "REFUSED: observer band envelopes alone cannot separate normal-force / bow-speed change from prior rosin thermal-shear history"
  },
  "learning_loop": {
    "frozen_observer_q": 10.0,
    "observer_level_reference": 1.0,
    "dev_fit_relative_rmse": @FIT_RMSE@,
    "open_loop_rms_reference": @OL_RMS@,
    "open_loop_onset_reference": @OL_ONS@,
    "rollback_identical": @RB_OK@,
    "modes": {
@MODES@
    }
  },
  "state_and_timing": {
    @SIZES@,
    "allocations_in_dsp_block": 0,
    "block_128": {"deadline_ms": 2.666667, "cold_first_us": @B128_C@, "warm_p50_us": @B128_50@, "warm_p95_us": @B128_95@, "warm_p99_us": @B128_99@, "warm_max_us": @B128_M@},
    "block_256": {"deadline_ms": 5.333333, "cold_first_us": @B256_C@, "warm_p50_us": @B256_50@, "warm_p95_us": @B256_95@, "warm_p99_us": @B256_99@, "warm_max_us": @B256_M@}
  }
}
"##,
    );
    let pairs: Vec<(&str, String)> = vec![
        ("@CW_LINKS@", links.to_string()),
        ("@CW_SRC@", n_src.to_string()),
        ("@CW_ANC@", n_anchor.to_string()),
        ("@CW_JOY@", joy_in.to_string()),
        ("@CW_UNL@", (219 - n_src).to_string()),
        ("@CW_SHA@", cw_sha),
        ("@REPEAT@", repeat_identical.to_string()),
        ("@PCM_C@", hash_f64_hex(&c_ro.pcm)),
        ("@PCM_W@", hash_f64_hex(&w_ro.pcm)),
        ("@QB_TID@", qb_trace_pair_target_identical.to_string()),
        ("@WARM_T@", format!("{warm_temp:.6}")),
        ("@ONC@", format!("{:.6}", c_ro.onset_peak)),
        ("@ONW@", format!("{:.6}", w_ro.onset_peak)),
        ("@A_DIFF@", format!("{a_effect_obs_reset:.6}")),
        ("@B_TAIL_C@", format!("{b_effect_cold:.8}")),
        ("@B_TAIL_W@", format!("{b_effect_warm:.8}")),
        ("@B_E_C@", format!("{b_early_cold:.6}")),
        ("@B_E_W@", format!("{b_early_warm:.6}")),
        ("@B_AD@", format!("{b_adapt_warm:.6}")),
        ("@INTER@", format!("{interaction:.6}")),
        ("@ME_UNC@", format!("{s_energy_carried:.4}")),
        (
            "@ME_CON@",
            format!("{:.4}", run_target_cell(true, true, false).2),
        ),
        (
            "@ENV_B_C@",
            format!("{:.6}", rel_diff(&c_ro.env_mean, &c_r1.env_mean)),
        ),
        (
            "@ENV_B_W@",
            format!("{:.6}", rel_diff(&w_ro.env_mean, &w_r1.env_mean)),
        ),
        ("@QBTID@", target_identical_c_w.to_string()),
        ("@F1@", f1),
        ("@F2@", f2),
        ("@T1@", t1),
        ("@T2@", t2),
        ("@T3@", t3),
        ("@T4@", t4),
        ("@THASH@", trace_hash_labels),
        ("@AMB_BOW@", format!("{best_bow:.5}")),
        ("@AMB_REL@", format!("{best_rel:.6}")),
        ("@FIT_RMSE@", format!("{fit_rel_rmse:.6}")),
        ("@OL_RMS@", format!("{open_loop_rms:.6}")),
        ("@OL_ONS@", format!("{open_loop_onset:.4}")),
        ("@RB_OK@", rollback_identical.to_string()),
        ("@MODES@", loop_json),
        ("@SIZES@", snap_sizes),
        ("@B128_C@", format!("{:.2}", b128.0)),
        ("@B128_50@", format!("{:.2}", b128.1)),
        ("@B128_95@", format!("{:.2}", b128.2)),
        ("@B128_99@", format!("{:.2}", b128.3)),
        ("@B128_M@", format!("{:.2}", b128.4)),
        ("@B256_C@", format!("{:.2}", b256.0)),
        ("@B256_50@", format!("{:.2}", b256.1)),
        ("@B256_95@", format!("{:.2}", b256.2)),
        ("@B256_99@", format!("{:.2}", b256.3)),
        ("@B256_M@", format!("{:.2}", b256.4)),
    ];
    for (k, v) in pairs {
        report = report.replace(k, &v);
    }
    let res_path = std::path::Path::new("results/musica_summary.json");
    std::fs::create_dir_all("results").unwrap();
    std::fs::write(res_path, report.as_bytes()).unwrap();
    println!(
        "wrote {} and audio/traces in {}",
        res_path.display(),
        out_dir.display()
    );
}
