//! Export Worlds16 samples, M x P cross, 48 kHz logs and rehearsal/learning audit CSVs
//! in the public contract-2 formats for `musica_score.py` checks. Writes outside git
//! into the caller-supplied directory.
use musical_resonance_lab::curve::{
    crossing_disturbance_response, gesture_lead_s, gesture_value, GestureKind,
    MotorCoordinationRecord,
};
use musical_resonance_lab::observer::{AuditoryObserver, ObserverPathLabel};
use musical_resonance_lab::rosin::{FrictionModel, RosinState};
use musical_resonance_lab::sha256::sha256_hex;
use musical_resonance_lab::worlds::{
    run_rehearsal_arm, unit_variation, WorldBranchConfig, WorldRunner,
};

type StoredBranch = (String, bool, usize, usize, usize, Vec<f32>, u64);

fn default_cfg(world: usize, closed: bool) -> WorldBranchConfig {
    WorldBranchConfig {
        world,
        n_blocks: 32,
        block_samples: 240,
        correction_delay_blocks: 3,
        closed_loop: closed,
        friction_model: FrictionModel::ShapeChanging,
        sham_disconnected: false,
        adaptation_tau_s: 1.2,
        correction_clamp: 0.05,
        override_contact: None,
        override_adaptation: None,
        log_per_sample: false,
    }
}

fn write_f32_file(path: &std::path::Path, x: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(x.len() * 4);
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &b).unwrap();
    b
}

fn run_tau_cross(tau: f64) -> (String, [f64; 4]) {
    // Returns JSON cells and [mean M signed effect, mean P signed effect, signed diff-of-diffs, mean loss diff-of-diffs]
    let mut sum_s = [[0.0; 2]; 2]; // [m][p]
    let mut sum_l = [[0.0; 2]; 2];
    let mut ss_s = [[0.0; 2]; 2];
    let nvar = 32usize;
    for v in 0..nvar {
        for m in 0..2usize {
            for p in 0..2usize {
                let mut r = WorldRunner::baseline();
                let nf = 0.9 * (1.0 + 0.01 * (v as f64 / 15.5 - 1.0));
                r.inst.rosin.params.normal_force = nf;
                let mut cfg = default_cfg(m + 2 * p, true);
                cfg.adaptation_tau_s = tau;
                cfg.correction_clamp = 0.08;
                // Pin C and Q restoration to the identical reset snapshots explicitly.
                let c_fixed = r.c_reset;
                let q_fixed = r.q_reset;
                r.c_retained = c_fixed;
                r.q_retained = q_fixed;
                cfg.override_contact = Some(if m == 1 {
                    r.m_warm_state()
                } else {
                    RosinState::default()
                });
                cfg.override_adaptation = Some(if p == 1 {
                    r.p_warm.adaptation
                } else {
                    [0.0; 32]
                });
                let out = r.run_branch(&cfg, None);
                sum_s[m][p] += out.signed_observable / nvar as f64;
                sum_l[m][p] += out.loss / nvar as f64;
                ss_s[m][p] += out.signed_observable * out.signed_observable;
            }
        }
    }
    let _ = ss_s;
    let m_eff = 0.5 * ((sum_s[1][0] - sum_s[0][0]) + (sum_s[1][1] - sum_s[0][1]));
    let p_eff = 0.5 * ((sum_s[0][1] - sum_s[0][0]) + (sum_s[1][1] - sum_s[1][0]));
    let dod_s = (sum_s[1][1] - sum_s[0][1]) - (sum_s[1][0] - sum_s[0][0]);
    let dod_l = (sum_l[1][1] - sum_l[0][1]) - (sum_l[1][0] - sum_l[0][0]);
    let json = format!("{{\"m_main_signed\": {m_eff:.8}, \"p_main_signed\": {p_eff:.8}, \"mp_signed_diff_of_diffs\": {dod_s:.8}, \"mp_loss_diff_of_diffs\": {dod_l:.8}, \"s00\": {:.8}, \"s01\": {:.8}, \"s10\": {:.8}, \"s11\": {:.8}}}", sum_s[0][0], sum_s[0][1], sum_s[1][0], sum_s[1][1]);
    (json, [m_eff, p_eff, dod_s, dod_l])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(&args[1]);
    let sdir = out.join("samples");
    std::fs::create_dir_all(&sdir).unwrap();

    // 1. Samples for musica_score.py samples (32 force variants, 16 worlds, open/closed, repeats).
    let mut r_open = WorldRunner::baseline();
    let mut r_closed = WorldRunner::baseline();
    let mut keys_csv =
        String::from("id,arm,unit,group,block,loop,replicate,world,repeat,force,ambiguous\n");
    let mut events_csv = String::from("id,first_correction_sample,sha256\n");
    let mut open_pairs_checked = 0usize;
    let mut open_pair_failures = 0usize;
    let mut repeat_checked = 0usize;
    let mut repeat_failures = 0usize;
    let mut closed_prefix_checked = 0usize;
    let mut closed_prefix_failures = 0usize;
    let mut store: Vec<StoredBranch> = Vec::new();

    for v in 0..32usize {
        let nf = 0.9 * (1.0 + 0.01 * (v as f64 / 15.5 - 1.0));
        for (loop_name, closed, runner) in [
            ("open", false, &mut r_open),
            ("closed", true, &mut r_closed),
        ] {
            for w in 0..16usize {
                let mut cfg = default_cfg(w, closed);
                cfg.correction_clamp = 0.08;
                runner.inst.rosin.params.normal_force = nf;
                let out_b = runner.run_branch(&cfg, None);
                let id = sha256_hex(format!("worlds05-v{v}-{loop_name}-w{w}-r0").as_bytes());
                let id_short = id[..32].to_string();
                let bytes = write_f32_file(&sdir.join(format!("{id_short}.f32")), &out_b.pcm_f32);
                keys_csv.push_str(&format!("{id_short},internal_model,u{v:02},g{:02},main,{loop_name},{v},{w},0,{nf:.8},\n", v % 12));
                events_csv.push_str(&format!(
                    "{id_short},{},{}\n",
                    out_b.first_correction_sample,
                    sha256_hex(&bytes)
                ));
                store.push((
                    id_short,
                    closed,
                    w,
                    v,
                    0,
                    out_b.pcm_f32.clone(),
                    out_b.first_correction_sample,
                ));

                if v == 0 {
                    // Exact repeat executed fresh from baseline restoration.
                    let mut fresh = WorldRunner::baseline();
                    fresh.inst.rosin.params.normal_force = nf;
                    let rep_b = fresh.run_branch(&cfg, None);
                    repeat_checked += 1;
                    if rep_b.pcm_f32 != out_b.pcm_f32 {
                        repeat_failures += 1;
                    }
                    let rid = sha256_hex(format!("worlds05-v{v}-{loop_name}-w{w}-r1").as_bytes());
                    let rid_short = rid[..32].to_string();
                    let rbytes =
                        write_f32_file(&sdir.join(format!("{rid_short}.f32")), &rep_b.pcm_f32);
                    keys_csv.push_str(&format!("{rid_short},internal_model,u{v:02},g{:02},main,{loop_name},{v},{w},1,{nf:.8},\n", v % 12));
                    events_csv.push_str(&format!(
                        "{rid_short},{},{}\n",
                        rep_b.first_correction_sample,
                        sha256_hex(&rbytes)
                    ));
                }
            }
        }
    }
    // Local checks on stored open-loop P pairs and closed-loop prefix equality.
    for i in 0..store.len() {
        let (ref id_i, closed_i, w_i, v_i, rep_i, pcm_i, fc_i) = (
            &store[i].0,
            store[i].1,
            store[i].2,
            store[i].3,
            store[i].4,
            &store[i].5,
            store[i].6,
        );
        if rep_i == 0 && (w_i & 2) == 0 {
            if let Some(partner) = store
                .iter()
                .find(|s| s.1 == closed_i && s.2 == w_i | 2 && s.3 == v_i && s.4 == 0)
            {
                if !closed_i {
                    open_pairs_checked += 1;
                    if partner.5 != *pcm_i {
                        open_pair_failures += 1;
                    }
                } else {
                    closed_prefix_checked += 1;
                    let n = (fc_i as usize).min(partner.6 as usize);
                    if pcm_i.len() != partner.5.len() || pcm_i[..n] != partner.5[..n] {
                        closed_prefix_failures += 1;
                    }
                }
            }
            let _ = id_i;
        }
    }

    // 2. Explicit M x P cross (C and Q restored identically, R fixed) at 1.2 s vs 60 ms control,
    // plus memoryless M=0 exact-zero control and unsaturated / sham checks.
    let (cross_12_json, m12) = run_tau_cross(1.2);
    let (cross_06_json, m06) = run_tau_cross(0.06);

    let mut r_mem = WorldRunner::baseline();
    let mut cfg_m0 = default_cfg(0, true);
    cfg_m0.friction_model = FrictionModel::Memoryless;
    cfg_m0.override_contact = Some(RosinState::default());
    let mem_cold = r_mem.run_branch(&cfg_m0, None);
    let mut cfg_m1 = cfg_m0;
    cfg_m1.world = 1;
    cfg_m1.override_contact = Some(r_mem.m_warm_state());
    let mem_warm = r_mem.run_branch(&cfg_m1, None);
    let memoryless_m_max_diff = mem_cold
        .pcm_f64
        .iter()
        .zip(mem_warm.pcm_f64.iter())
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));

    // Sensitive unsaturated closed-loop pair P=1 vs P=0 and disconnected sham.
    let mut rs = WorldRunner::baseline();
    let mut cfg_p0 = default_cfg(0, true);
    cfg_p0.correction_clamp = 0.08;
    let p0_closed = rs.run_branch(&cfg_p0, None);
    let mut cfg_p1 = default_cfg(2, true);
    cfg_p1.correction_clamp = 0.08;
    cfg_p1.log_per_sample = true;
    let p1_closed = rs.run_branch(&cfg_p1, Some(&p0_closed.pcm_f32));
    // Also log P=0 partner 48k per-sample for side-by-side file.
    let mut cfg_p0_log = cfg_p0;
    cfg_p0_log.log_per_sample = true;
    let p0_closed_log = rs.run_branch(&cfg_p0_log, Some(&p1_closed.pcm_f32));

    let mut sham0 = default_cfg(0, true);
    sham0.sham_disconnected = true;
    sham0.correction_clamp = 0.08;
    let sham_p0 = rs.run_branch(&sham0, None);
    let mut sham1 = default_cfg(2, true);
    sham1.sham_disconnected = true;
    sham1.correction_clamp = 0.08;
    let sham_p1 = rs.run_branch(&sham1, None);
    let sham_pcm_identical = sham_p0.pcm_f32 == sham_p1.pcm_f32;

    // 48 kHz log CSV with first changed sample metadata column in summary JSON.
    let mut log_csv = String::from("pair,world,sample_index_48k,motor_command,available_history_blocks,adapted_observation,intended_quality,prediction,residual,applied_correction\n");
    for row in &p1_closed.logs_48k {
        log_csv.push_str(&format!(
            "P1_closed,2,{},{:.9},{},{:.9},{:.9},{:.9},{:.9},{:.9}\n",
            row.sample_index_48k,
            row.motor_command,
            row.available_history_blocks,
            row.adapted_observation,
            row.intended_quality,
            row.prediction,
            row.residual,
            row.applied_correction
        ));
    }
    for row in &p0_closed_log.logs_48k {
        log_csv.push_str(&format!(
            "P0_closed,0,{},{:.9},{},{:.9},{:.9},{:.9},{:.9},{:.9}\n",
            row.sample_index_48k,
            row.motor_command,
            row.available_history_blocks,
            row.adapted_observation,
            row.intended_quality,
            row.prediction,
            row.residual,
            row.applied_correction
        ));
    }
    // Causality check on log: available history blocks * block_samples <= sample_index.
    let causality_ok = p1_closed
        .logs_48k
        .iter()
        .all(|r| r.available_history_blocks * 240 <= r.sample_index_48k);

    // Same-waveform judge check (fresh reset judge on identical PCM gives identical score).
    let mut j_a = AuditoryObserver::new(48000.0);
    let mut j_b = AuditoryObserver::new(48000.0);
    let mut ja_e = [0.0; 32];
    let mut jb_e = [0.0; 32];
    for (i, &x) in p1_closed.pcm_f64.iter().enumerate() {
        let fa = j_a.step(x, i as u64, ObserverPathLabel::DigitalTap);
        let fb = j_b.step(x, i as u64, ObserverPathLabel::DigitalTap);
        for k in 0..32 {
            ja_e[k] += fa.band_energy[k];
            jb_e[k] += fb.band_energy[k];
        }
    }
    j_a.reset();
    j_b.reset();
    let same_waveform_score_identical = ja_e == jb_e;

    // Two-history §6 counterexample and curve byte counts.
    let rec_a = MotorCoordinationRecord {
        net_drive: [0.32, 0.9, 0.13, 0.2],
        prev_drive: [0.32, 0.9, 0.13, 0.2],
        predicted_limb: [0.32, 0.9, 0.13, 0.2],
        prediction_variance: [0.0; 4],
        co_contraction: [0.05, 0.05],
        leads_s: [0.108, 0.108],
        finger_travel_time_s: 0.108,
        valid_mask: 0xFFFF,
        epoch: 1,
        sample_index: 0,
    };
    let mut rec_b = rec_a;
    rec_b.co_contraction = [0.9, 0.9];
    let nominal_same =
        crossing_disturbance_response(&rec_a, 0.0) == crossing_disturbance_response(&rec_b, 0.0);
    let cross_resp_a = crossing_disturbance_response(&rec_a, 1.0);
    let cross_resp_b = crossing_disturbance_response(&rec_b, 1.0);
    let curve_bytes = std::mem::size_of::<musical_resonance_lab::curve::Curve>();
    let motor_record_bytes = std::mem::size_of::<MotorCoordinationRecord>();

    // 3. Silent rehearsal CSV + learn CSV for musica_score.py.
    let mut rehearse_csv = String::from("unit,group,arm,updates,real_seconds,instrument_calls,samples_written,contact_updates,first_stroke_loss\n");
    let mut silent_m_unchanged_all = true;
    for u in 0..12usize {
        for arm in [
            "no_practice",
            "silent_forward",
            "silent_scrambled",
            "real_practice",
        ] {
            let st = run_rehearsal_arm(arm, 100, 1000 + u as u64 * 37);
            if !st.m_state_bit_unchanged_during_silent && arm.starts_with("silent") {
                silent_m_unchanged_all = false;
            }
            rehearse_csv.push_str(&format!(
                "u{u},g{u},{arm},{},{:.6},{},{},{},{:.9}\n",
                st.updates,
                st.real_seconds,
                st.instrument_calls,
                st.samples_written,
                st.contact_updates,
                st.first_stroke_loss
            ));
        }
    }

    let (model, target_bands, _f) = fit_small_model();
    let base_cmd = musical_resonance_lab::instrument::StrokeCommand {
        bow_speed: 0.29,
        ..Default::default()
    };
    let mut learn_lines: Vec<String> = vec![
        "unit,group,arm,trajectory,block,observed,predicted,last_value,target,expression"
            .to_string(),
    ];
    let arm_specs = [
        (
            "equal_budget",
            musical_resonance_lab::replay::LoopMode::TrueFeedback,
        ),
        ("frozen", musical_resonance_lab::replay::LoopMode::Frozen),
        ("open", musical_resonance_lab::replay::LoopMode::OpenLoop),
        ("direct", musical_resonance_lab::replay::LoopMode::Direct),
        (
            "last_value_arm",
            musical_resonance_lab::replay::LoopMode::OpenLoop,
        ),
    ];
    // Unit `g` has the same bow force and phrase position in every arm.
    for (arm_name, mode) in arm_specs {
        for g in 0..12usize {
            let mut inst = musical_resonance_lab::instrument::Instrument::new(48000.0);
            inst.rosin.params.normal_force = unit_variation(1000 + g as u64 * 37).normal_force;
            let mut cl = musical_resonance_lab::replay::ClosedLoop::new(model, 42 + g as u64);
            cl.context_id = g as u64;
            let lp = musical_resonance_lab::replay::LoopParams {
                base_cmd,
                mode,
                intended_quality: [0.1, 0.5, 0.4, -1.6],
                path: musical_resonance_lab::room::PathKind::DigitalPlaybackTap,
                block_samples: 240,
                n_blocks: 40,
                learning_rate: 0.05,
                target_bands,
            };
            let (recs, _) = cl.run(&mut inst, &lp);
            for (b, r) in recs.iter().enumerate() {
                let obs = r.observed[10];
                let lv = r.last_value_pred[10];
                let pred = if arm_name == "last_value_arm" {
                    lv
                } else {
                    r.predicted[10]
                };
                learn_lines.push(format!(
                    "u{g},g{g},{arm_name},tr{g}_{b},{b},{obs:.9},{pred:.9},{lv:.9},{:.9},{:.6}",
                    target_bands[10], r.quality_distance
                ));
            }
        }
    }
    let learn_csv = learn_lines.join("\n") + "\n";

    // Curve 1 kHz grid export for cross-check against musica_motor.py.
    let mut curve_csv = String::from("gesture,rise_ms,t_ms,value\n");
    for (gname, kind) in [
        ("jump", GestureKind::Jump),
        ("one_lag", GestureKind::OneLag),
        ("four_lag", GestureKind::FourLag),
        ("min_jerk", GestureKind::MinJerk),
    ] {
        for rise in [0.02_f64, 0.04, 0.08, 0.16] {
            for ms in -50..=1200 {
                let t = ms as f64 / 1000.0;
                curve_csv.push_str(&format!(
                    "{gname},{:.0},{ms},{:.9}\n",
                    rise * 1000.0,
                    gesture_value(kind, rise, t)
                ));
            }
            let _ = gesture_lead_s(kind, rise);
        }
    }

    std::fs::write(out.join("keys.csv"), &keys_csv).unwrap();
    std::fs::write(out.join("events.csv"), &events_csv).unwrap();
    std::fs::write(out.join("m_p_48k_log.csv"), &log_csv).unwrap();
    std::fs::write(out.join("rehearse.csv"), &rehearse_csv).unwrap();
    std::fs::write(out.join("learn.csv"), &learn_csv).unwrap();
    std::fs::write(out.join("curve_1khz.csv"), &curve_csv).unwrap();

    let first_changed_minus_delay = p1_closed
        .first_changed_pcm_sample
        .map(|x| x as i64 - p1_closed.first_correction_sample as i64);
    let summary = format!("{{
  \"labels\": \"MEASURED (simulation checks, exploratory pre-freeze); null or non-significant outcomes valid\",
  \"open_loop_p_pairs_checked\": {open_pairs_checked},
  \"open_loop_p_pair_failures\": {open_pair_failures},
  \"closed_loop_p_prefix_pairs_checked\": {closed_prefix_checked},
  \"closed_loop_p_prefix_failures\": {closed_prefix_failures},
  \"exact_repeats_checked\": {repeat_checked},
  \"exact_repeat_failures\": {repeat_failures},
  \"memoryless_M_max_pcm_diff\": {memoryless_m_max_diff:.6},
  \"closed_loop_P_pair_first_changed_pcm_sample_1based\": {},
  \"closed_loop_first_correction_sample_count\": {},
  \"closed_loop_first_changed_offset_from_correction_onset_samples\": {},
  \"closed_loop_P_pair_max_abs_correction\": {:.6},
  \"closed_loop_P_pair_saturated_blocks\": {},
  \"sham_disconnected_pcm_bit_identical\": {sham_pcm_identical},
  \"same_waveform_judge_identical\": {same_waveform_score_identical},
  \"log_48k_causality_ok\": {causality_ok},
  \"log_48k_rows_per_branch\": {},
  \"silent_M_state_unchanged_all\": {silent_m_unchanged_all},
  \"cross_tau_1_2s_hypothesized\": {cross_12_json},
  \"cross_tau_60ms_public_control\": {cross_06_json},
  \"cross_metrics_summary\": {{\"tau12_m_p_dod\": {}, \"tau06_m_p_dod\": {}}},
  \"curve_bytes\": {curve_bytes},
  \"motor_coordination_record_bytes\": {motor_record_bytes},
  \"two_history_nominal_identical\": {nominal_same},
  \"two_history_crossing_response_a\": {cross_resp_a:.6},
  \"two_history_crossing_response_b\": {cross_resp_b:.6},
  \"two_history_diverged\": {}
}}",
        p1_closed.first_changed_pcm_sample.map(|v| v.to_string()).unwrap_or_else(|| "null".into()), p1_closed.first_correction_sample, first_changed_minus_delay.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        p1_closed.max_abs_correction, p1_closed.saturated_blocks,
        p1_closed.logs_48k.len(), m12[2], m06[2], (cross_resp_a - cross_resp_b).abs() > 1e-3);
    std::fs::write(out.join("worlds_summary.json"), &summary).unwrap();
    println!("{summary}");
}

fn fit_small_model() -> (
    musical_resonance_lab::predict::NextResponsePredictor,
    [f64; 32],
    f64,
) {
    use musical_resonance_lab::predict::NextResponsePredictor;
    let mut train = Vec::new();
    let bs = 240usize;
    for r in 0..12 {
        let mut inst = musical_resonance_lab::instrument::Instrument::new(48000.0);
        let bow = 0.26 + 0.01 * r as f64;
        let press = 0.85 + 0.025 * r as f64;
        let base = musical_resonance_lab::instrument::StrokeCommand {
            bow_speed: bow,
            pressure_scale: press,
            duration_samples: 1_000_000_000,
            attack_samples: 0,
            release_samples: 0,
        };
        let mut prev = [0.0; 32];
        let mut sc = vec![0.0; bs];
        for b in 0..80 {
            let phrase = 1.0 + 0.12 * (0.37 * (b as f64 + r as f64 * 3.0)).sin();
            let motor = [bow * phrase, press, 0.13];
            let s = inst.process_dsp_block(
                &musical_resonance_lab::instrument::StrokeCommand {
                    bow_speed: motor[0],
                    ..base
                },
                b * bs,
                bs,
                musical_resonance_lab::room::PathKind::DigitalPlaybackTap,
                &mut sc,
            );
            train.push((
                NextResponsePredictor::features(&prev, &motor),
                s.adapted_band_energy_mean,
            ));
            prev = s.adapted_band_energy_mean;
        }
    }
    let m = NextResponsePredictor::fit_ridge(&train, 1e-4);
    let mut target = [0.0; 32];
    let mut ri = musical_resonance_lab::instrument::Instrument::new(48000.0);
    let mut sc = vec![0.0; bs];
    for b in 0..40 {
        let s = ri.process_dsp_block(
            &musical_resonance_lab::instrument::StrokeCommand {
                bow_speed: 0.34,
                duration_samples: 1_000_000_000,
                attack_samples: 0,
                release_samples: 0,
                ..Default::default()
            },
            b * bs,
            bs,
            musical_resonance_lab::room::PathKind::DigitalPlaybackTap,
            &mut sc,
        );
        for k in 0..32 {
            target[k] += s.adapted_band_energy_mean[k] / 40.0;
        }
    }
    (m, target, 0.0)
}
