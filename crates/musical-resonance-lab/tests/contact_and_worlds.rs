//! Public-gate regression tests for implicit contact solve, contact point wiring,
//! friction memory models, observer adaptation separation, Worlds16 integrity,
//! curve motor reference and shared-gain listening pair export.

use musical_resonance_lab::curve::{
    crossing_disturbance_response, gesture_lead_s, gesture_value, Curve, CurveMotorRef,
    GestureKind, MotorCoordinationRecord,
};
use musical_resonance_lab::instrument::{Instrument, StrokeCommand};
use musical_resonance_lab::observer::{AuditoryObserver, ObserverPathLabel, N_BANDS};
use musical_resonance_lab::replay::{ClosedLoop, LoopMode, LoopParams};
use musical_resonance_lab::room::PathKind;
use musical_resonance_lab::rosin::{ContactSolver, FrictionModel, RosinContact, RosinParams};
use musical_resonance_lab::wav::{read_wav_i16, shared_pair_listening_copies, write_wav_i16};
use musical_resonance_lab::worlds::{WorldBranchConfig, WorldRunner};

#[test]
fn legacy_solver_preserves_reference_behavior() {
    let mut inst = Instrument::legacy(48000.0);
    let cmd = StrokeCommand {
        duration_samples: 144000,
        attack_samples: 960,
        release_samples: 4800,
        bow_speed: 0.32,
        pressure_scale: 1.0,
    };
    let mut prev_s = false;
    let (mut rel, mut stick, mut n) = (0usize, 0usize, 0usize);
    for i in 0..cmd.duration_samples {
        let env = inst.bow_envelope(i, &cmd);
        inst.step_mechanical(
            cmd.bow_speed * env,
            cmd.pressure_scale * env.max(0.05),
            PathKind::DigitalPlaybackTap,
        );
        if (96000..134400).contains(&i) {
            n += 1;
            let s = inst.rosin.state.stick_fraction > 0.5;
            if s {
                stick += 1;
            }
            if !s && prev_s {
                rel += 1;
            }
            prev_s = s;
        }
    }
    let periods = (n as f64 / 48000.0) * 220.0;
    let rate = rel as f64 / periods;
    assert!((rate - 27.773).abs() < 0.01, "legacy rate {rate}");
    assert!((stick as f64 / n as f64 - 0.1897).abs() < 0.001);
}

#[test]
fn implicit_contact_solve_matches_independent_newton_and_static_bound() {
    let mut seed = 1234567u64;
    let mut next_u = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..400 {
        let bow_v = (next_u() - 0.4) * 1.6;
        let v_free = (next_u() - 0.5) * 2.0;
        let y_c = 0.05 + next_u() * 0.8;
        let ps = 0.3 + next_u() * 1.4;
        let model = if next_u() > 0.5 {
            FrictionModel::Memoryless
        } else {
            FrictionModel::ShapeChanging
        };
        let mut a = RosinContact::new(RosinParams {
            normal_force: 0.2 + next_u() * 1.5,
            ..Default::default()
        });
        a.state.excess_temperature = next_u() * 4.0;
        a.state.shear_work = next_u() * 3.0;
        let mut b = a;
        let out = a.solve_implicit(bow_v, v_free, y_c, ps, 1.0 / 48000.0, model);
        let load = out.normal_load;
        let fmax = b.friction_bound(load, model);
        assert!(
            out.friction_force.abs() <= fmax + 1e-12,
            "static cone bound violated"
        );
        let rhs = bow_v - v_free;
        if out.stuck {
            assert!(rhs.abs() / y_c <= fmax + 1e-12);
            assert_eq!(out.slip_velocity, 0.0);
            assert!((out.friction_force - rhs / y_c).abs() < 1e-9);
        } else {
            // Independent Newton root solve on g(s) = s + y*mu(s)*N - |rhs|.
            let mut s_n = rhs.abs() * 0.5;
            for _ in 0..40 {
                let mu = b.kinetic_mu(s_n, model);
                let g = s_n + y_c * mu * load - rhs.abs();
                let h = 1e-7;
                let gp = ((s_n + h) + y_c * b.kinetic_mu(s_n + h, model) * load
                    - rhs.abs()
                    - ((s_n - h).max(0.0) + y_c * b.kinetic_mu((s_n - h).max(0.0), model) * load
                        - rhs.abs()))
                    / (2.0 * h.min(s_n.max(1e-7)));
                let step = if gp.abs() > 1e-9 { g / gp } else { g };
                s_n = (s_n - step).clamp(0.0, rhs.abs());
            }
            assert!(
                (s_n - out.slip_velocity.abs()).abs() < 1e-7,
                "bisection {s_n} vs newton {}",
                out.slip_velocity.abs()
            );
            // Physical velocity consistency: v_next = v_free + y*F and slip = bow - v_next.
            let v_next = v_free + y_c * out.friction_force;
            assert!((bow_v - v_next - out.slip_velocity).abs() < 1e-8);
            assert!(out.friction_force.signum() == rhs.signum());
        }
        // Deterministic identical state repeat.
        let out2 = b.solve_implicit(bow_v, v_free, y_c, ps, 1.0 / 48000.0, model);
        assert_eq!(out, out2);
    }
}

#[test]
fn contact_point_changes_modal_shapes_and_rendered_sound() {
    let mut a = Instrument::new(48000.0);
    let mut b = Instrument::new(48000.0);
    a.set_contact_point(0.13);
    b.set_contact_point(0.05);
    assert_ne!(a.string.mode_shapes(), b.string.mode_shapes());
    let expected_ratio =
        (std::f64::consts::PI * 0.05_f64).sin() / (std::f64::consts::PI * 0.13_f64).sin();
    assert!(
        (a.string.mode_shapes()[0] / b.string.mode_shapes()[0] - 1.0 / expected_ratio).abs()
            < 1e-12
    );
    let cmd = StrokeCommand {
        duration_samples: 24000,
        ..Default::default()
    };
    let (mut pa, mut pb) = (vec![0.0; 24000], vec![0.0; 24000]);
    let (mut fa, mut fb) = (vec![0.0; 24000], vec![0.0; 24000]);
    a.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pa, &mut fa);
    b.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pb, &mut fb);
    assert_ne!(
        musical_resonance_lab::sha256::hash_f64_hex(&pa),
        musical_resonance_lab::sha256::hash_f64_hex(&pb)
    );
}

#[test]
fn friction_memory_models_separate_scalar_gain_from_shape_change() {
    let mut cold = RosinContact::new(RosinParams::default());
    cold.params.memory_enabled = true;
    let mut warm = cold;
    warm.state.excess_temperature = 5.0;
    warm.state.shear_work = 3.0;
    // ScalarGain: warm/cold ratio is constant across slip speeds (pure force rescaling).
    let r1 = warm.kinetic_mu(0.05, FrictionModel::ScalarGain)
        / cold.kinetic_mu(0.05, FrictionModel::ScalarGain);
    let r2 = warm.kinetic_mu(0.4, FrictionModel::ScalarGain)
        / cold.kinetic_mu(0.4, FrictionModel::ScalarGain);
    assert!((r1 - r2).abs() < 1e-12);
    // ShapeChanging: relative curve shape mu(v1)/mu(v2) changes with memory while absolute curve bounds remain finite.
    let s1 = warm.kinetic_mu(0.05, FrictionModel::ShapeChanging)
        / warm.kinetic_mu(0.4, FrictionModel::ShapeChanging);
    let s0 = cold.kinetic_mu(0.05, FrictionModel::ShapeChanging)
        / cold.kinetic_mu(0.4, FrictionModel::ShapeChanging);
    assert!(
        (s1 - s0).abs() > 1e-3,
        "shape change must alter velocity-dependence ratio"
    );
}

fn base_world_cfg(world: usize, closed: bool) -> WorldBranchConfig {
    WorldBranchConfig {
        world,
        n_blocks: 24,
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

#[test]
fn worlds_m_p_integrity_and_sham_and_unsaturated_loop() {
    let mut r = WorldRunner::baseline();
    // Exact repeat.
    let a1 = r.run_branch(&base_world_cfg(3, false), None);
    let a2 = r.run_branch(&base_world_cfg(3, false), None);
    assert_eq!(a1.pcm_f32, a2.pcm_f32);

    // All 8 open-loop P pairs bit-identical.
    for base_w in [0usize, 1, 4, 5, 8, 9, 12, 13] {
        let p0 = r.run_branch(&base_world_cfg(base_w, false), None);
        let p1 = r.run_branch(&base_world_cfg(base_w | 2, false), Some(&p0.pcm_f32));
        assert_eq!(p0.pcm_f32, p1.pcm_f32);
        assert_eq!(p1.first_changed_pcm_sample, None);
    }

    // Closed loop: unsaturated sensitive case, exact before-correction equality, P effect after.
    let mut c0 = r.run_branch(&base_world_cfg(0, true), None);
    let mut c1 = r.run_branch(&base_world_cfg(2, true), Some(&c0.pcm_f32));
    let _ = (&mut c0, &mut c1);
    assert_eq!(c0.saturated_blocks, 0);
    assert!(c0.max_abs_correction < 0.8 * 0.05);
    let n0 = c0.first_correction_sample as usize;
    assert_eq!(c0.pcm_f32[..n0], c1.pcm_f32[..n0]);
    assert!(c0.pcm_f32[n0..] != c1.pcm_f32[n0..]);
    let first_diff = c1.first_changed_pcm_sample.unwrap();
    assert!(first_diff as usize > n0);

    // Disconnected sham: closed loop with actuator disconnected gives bit-identical PCM.
    let mut s0cfg = base_world_cfg(0, true);
    s0cfg.sham_disconnected = true;
    let s0 = r.run_branch(&s0cfg, None);
    let mut s1cfg = base_world_cfg(2, true);
    s1cfg.sham_disconnected = true;
    let s1 = r.run_branch(&s1cfg, Some(&s0.pcm_f32));
    assert_eq!(s0.pcm_f32, s1.pcm_f32);

    // Memoryless friction with damped R -> M effect exactly zero.
    let mut mcfg0 = base_world_cfg(0, true);
    mcfg0.friction_model = FrictionModel::Memoryless;
    mcfg0.override_contact = Some(musical_resonance_lab::rosin::RosinState::default());
    let m0 = r.run_branch(&mcfg0, None);
    let mut mcfg1 = mcfg0;
    mcfg1.world = 1;
    mcfg1.override_contact = Some(r.m_warm_state());
    let m1 = r.run_branch(&mcfg1, None);
    assert_eq!(m0.pcm_f32, m1.pcm_f32);
}

#[test]
fn observer_adaptation_acts_and_separate_resets_and_two_instances() {
    let mut o1 = AuditoryObserver::new(48000.0);
    let mut o2 = AuditoryObserver::new(48000.0);
    o2.restore_adaptation([0.05; N_BANDS]);
    let mut diff_raw = false;
    let mut diff_adapt = false;
    for i in 0..2000u64 {
        let x = (0.2 * (i as f64 * 0.05).sin()) + 0.1;
        let f1 = o1.step(x, i, ObserverPathLabel::DigitalTap);
        let f2 = o2.step(x, i, ObserverPathLabel::DigitalTap);
        if f1.band_energy != f2.band_energy {
            diff_raw = true;
        }
        if f1.adapted_band_energy != f2.adapted_band_energy {
            diff_adapt = true;
        }
    }
    assert!(
        !diff_raw,
        "raw bands must never be normalized by adaptation"
    );
    assert!(
        diff_adapt,
        "adaptation must affect performer's adapted observation"
    );

    // Separate resets: reset_adaptation preserves filter ringing; reset_filter_ringing preserves adaptation.
    o2.reset_adaptation();
    let s_after_a = o2.snapshot();
    assert!(s_after_a.adaptation.iter().all(|&v| v == 0.0));
    assert_ne!(
        s_after_a.re, [0.0; N_BANDS],
        "filter ringing must survive adaptation reset"
    );
    let before_ring_reset = o2.snapshot().adaptation;
    o1.restore_adaptation([0.03; N_BANDS]);
    o1.reset_filter_ringing();
    assert_eq!(o1.snapshot().adaptation, [0.03; N_BANDS]);
    assert_eq!(o1.snapshot().re, [0.0; N_BANDS]);
    let _ = before_ring_reset;

    // Parameterized adaptation time: 60 ms adapts faster than 1.2 s on same sustained input.
    let mut slow = AuditoryObserver::new(48000.0);
    let mut fast = AuditoryObserver::new(48000.0);
    fast.adaptation_tau_s = 0.06;
    let mut a_s = 0.0;
    let mut a_f = 0.0;
    for i in 0..4800u64 {
        let s = slow.step(0.3, i, ObserverPathLabel::DigitalTap);
        let f = fast.step(0.3, i, ObserverPathLabel::DigitalTap);
        a_s = s.adaptation_state[10];
        a_f = f.adaptation_state[10];
    }
    assert!(
        a_f > a_s * 2.0,
        "60 ms adaptation ({a_f}) should exceed 1.2 s adaptation ({a_s}) at 100 ms"
    );
}

#[test]
fn curve_reference_blocks_checkpoint_and_two_history() {
    // Told every block vs once equivalence.
    let mut c_every = Curve::new(0.0, 4, 0.08);
    c_every.go(1.0, 0.0, 0.08, 0.08);
    let mut c_once = Curve::new(0.0, 4, 0.08);
    c_once.go(1.0, 0.0, 0.08, 0.08);
    for k in 1..200 {
        let t = k as f64 * 0.005;
        c_every.go(1.0, t, 0.08, 0.08);
        assert!((c_every.at(t) - c_once.at(t)).abs() < 1e-12);
    }
    assert_eq!(std::mem::size_of::<Curve>(), 64);
    assert!(std::mem::size_of::<MotorCoordinationRecord>() >= 96);

    // Selectable curve reference in C with checkpoint continuation and signed bow reversal.
    let mut inst_a = Instrument::new(48000.0);
    let mut cl_full = ClosedLoop::new(
        musical_resonance_lab::predict::NextResponsePredictor::default(),
        7,
    );
    cl_full.curve_ref = CurveMotorRef::direct();
    cl_full.curve_ref.enable_curve(4, 0.06, 0.0, 1.0, 0.0);
    cl_full.curve_ref.signed_bow_dir = -1.0;
    let lp = LoopParams {
        base_cmd: StrokeCommand {
            bow_speed: 0.32,
            ..Default::default()
        },
        mode: LoopMode::OpenLoop,
        intended_quality: [0.1, 0.5, 0.4, -1.6],
        path: PathKind::DigitalPlaybackTap,
        block_samples: 240,
        n_blocks: 40,
        learning_rate: 0.0,
        target_bands: [0.0; N_BANDS],
    };
    let (full_recs, _) = cl_full.run(&mut inst_a, &lp);
    assert!(
        full_recs.iter().all(|r| r.motor[0] < 0.0),
        "signed bow reversal must produce negative bow speed"
    );

    let mut inst_s = Instrument::new(48000.0);
    let mut cl_split = ClosedLoop::new(
        musical_resonance_lab::predict::NextResponsePredictor::default(),
        7,
    );
    cl_split.curve_ref = CurveMotorRef::direct();
    cl_split.curve_ref.enable_curve(4, 0.06, 0.0, 1.0, 0.0);
    cl_split.curve_ref.signed_bow_dir = -1.0;
    let mut lp1 = lp;
    lp1.n_blocks = 20;
    let (p1, _) = cl_split.run(&mut inst_s, &lp1);
    let cp = cl_split.checkpoint(&inst_s);
    let mut lp2 = lp;
    lp2.n_blocks = 20;
    let (p2, _) = cl_split.run(&mut inst_s, &lp2);
    cl_split.restore_checkpoint(&mut inst_s, &cp);
    let (p2b, _) = cl_split.run(&mut inst_s, &lp2);
    assert_eq!(p2, p2b);
    let joined: Vec<_> = p1.into_iter().chain(p2).collect();
    assert_eq!(joined.len(), full_recs.len());
    for (x, y) in joined.iter().zip(full_recs.iter()) {
        assert_eq!(x.motor, y.motor);
    }

    // Two-history counterexample.
    let rec_a = MotorCoordinationRecord {
        net_drive: [0.32, 0.9, 0.13, 0.2],
        prev_drive: [0.32; 4],
        predicted_limb: [0.32; 4],
        prediction_variance: [0.0; 4],
        co_contraction: [0.05, 0.05],
        leads_s: [0.108, 0.108],
        finger_travel_time_s: 0.108,
        valid_mask: 1,
        epoch: 0,
        sample_index: 0,
    };
    let mut rec_b = rec_a;
    rec_b.co_contraction = [0.9, 0.9];
    assert_eq!(
        crossing_disturbance_response(&rec_a, 0.0),
        crossing_disturbance_response(&rec_b, 0.0)
    );
    assert!(
        (crossing_disturbance_response(&rec_a, 1.0) - crossing_disturbance_response(&rec_b, 1.0))
            .abs()
            > 0.5
    );

    // Equal leads of four-lag and gesture sanity.
    assert!((gesture_lead_s(GestureKind::FourLag, 0.08) - 0.108).abs() < 0.001);
    let t_half =
        0.08 * 0.5 / (musical_resonance_lab::curve::MJ90 - musical_resonance_lab::curve::MJ10);
    assert!((gesture_value(GestureKind::MinJerk, 0.08, t_half) - 0.5).abs() < 1e-9);
}

#[test]
fn pair_shared_gain_decode_assertions() {
    let mut a = vec![0.001_f64; 48000];
    let mut b = vec![0.3_f64; 48000];
    for i in 0..48000 {
        a[i] += 0.01 * (i as f64 * 0.1).sin();
        b[i] += 0.05 * (i as f64 * 0.13).sin();
    }
    // Identical last 24000 samples.
    b[24000..].copy_from_slice(&a[24000..]);
    let (la, lb, g) = shared_pair_listening_copies(&a, &b, 24000, 0.05, 0.85);
    assert!(g.is_finite() && g > 0.0);
    let dir = std::env::temp_dir();
    let pa = dir.join(format!("musica_test_pair_a_{}.wav", std::process::id()));
    let pb = dir.join(format!("musica_test_pair_b_{}.wav", std::process::id()));
    write_wav_i16(&pa, 48000, &la).unwrap();
    write_wav_i16(&pb, 48000, &lb).unwrap();
    let (_, da) = read_wav_i16(&pa).unwrap();
    let (_, db) = read_wav_i16(&pb).unwrap();
    std::fs::remove_file(&pa).ok();
    std::fs::remove_file(&pb).ok();
    assert_eq!(da[da.len() - 24000..], db[db.len() - 24000..]);
    assert_ne!(da[..da.len() - 24000], db[..db.len() - 24000]);
    assert!(da.iter().chain(db.iter()).all(|x| x.abs() < 0.98));
}

#[test]
fn implicit_solver_converges_regular_motion_across_rates_on_state() {
    // Native-rate check of contact state convergence (pre-threshold reference, not Science's gate).
    let mut rates_stick = Vec::new();
    for sr in [48000.0_f64, 96000.0, 192000.0] {
        let mut inst = Instrument::with_contact_config(
            sr,
            ContactSolver::ImplicitFrictionBound,
            FrictionModel::ShapeChanging,
        );
        let cmd = StrokeCommand {
            bow_speed: 0.32,
            ..Default::default()
        };
        let n = (2.4 * sr) as usize;
        let w0 = (2.0 * sr) as usize;
        let mut stuck = 0usize;
        for i in 0..n {
            let (vb, ps) = (cmd.bow_speed, 1.0);
            let dt = 1.0 / sr;
            let plan = inst.string.prepare_implicit(dt);
            let y = plan.y_modal_contact + inst.string.params.residual_admittance;
            let out =
                inst.rosin
                    .solve_implicit(vb, plan.v_free_contact, y, ps, dt, inst.friction_model);
            inst.string.finish_implicit(&plan, out.friction_force);
            if i >= w0 && out.stuck {
                stuck += 1;
            }
        }
        rates_stick.push(stuck as f64 / (n - w0) as f64);
    }
    for s in &rates_stick {
        assert!(*s > 0.65 && *s < 0.92, "unexpected stick share {s}");
    }
    assert!((rates_stick[0] - rates_stick[2]).abs() < 0.1);
    // Legacy type still selectable.
    assert_ne!(
        ContactSolver::ExplicitSignSwitch,
        ContactSolver::ImplicitFrictionBound
    );
}

fn curve_params(block_samples: usize, n_blocks: usize) -> LoopParams {
    LoopParams {
        base_cmd: StrokeCommand::default(),
        mode: LoopMode::OpenLoop,
        intended_quality: [0.1, 0.5, 0.4, -1.6],
        path: PathKind::DigitalPlaybackTap,
        block_samples,
        n_blocks,
        learning_rate: 0.0,
        target_bands: [0.0; N_BANDS],
    }
}

fn curve_loop() -> ClosedLoop {
    let mut cl = ClosedLoop::new(
        musical_resonance_lab::predict::NextResponsePredictor::default(),
        7,
    );
    cl.curve_ref.enable_curve(4, 0.06, 0.0, 1.0, 0.0);
    cl
}

/// The finger moves in seconds, whatever the sample rate and the block sizes are.
#[test]
fn curve_time_follows_the_rendered_samples() {
    // Finger position after 30 ms, in the middle of the movement.
    let after_30_ms = |sample_rate: f64, blocks: &[(usize, usize)]| {
        let mut inst = Instrument::new(sample_rate);
        let mut cl = curve_loop();
        for &(block_samples, n) in blocks {
            cl.run(&mut inst, &curve_params(block_samples, n));
        }
        // One more block reads the reference at the elapsed time.
        cl.run(&mut inst, &curve_params(16, 1));
        cl.curve_ref.finger_pos
    };
    let want = after_30_ms(48000.0, &[(240, 6)]);
    assert!(want > 0.05 && want < 0.95, "mid-movement, got {want}");
    for got in [
        after_30_ms(96000.0, &[(240, 12)]),
        after_30_ms(48000.0, &[(240, 2), (120, 8)]),
        after_30_ms(48000.0, &[(480, 3)]),
    ] {
        assert!((got - want).abs() < 1e-9, "{got} instead of {want}");
    }
}

/// The record carries the pressure that the string felt.
#[test]
fn the_recorded_pressure_is_the_rendered_one() {
    let mut inst = Instrument::new(48000.0);
    let mut cl = curve_loop();
    cl.curve_ref.enable_curve(4, 0.06, 0.8, 0.8, 0.0);
    let (recs, _) = cl.run(&mut inst, &curve_params(240, 4));
    assert!((recs[0].motor[1] - 1.06).abs() < 1e-12);

    let mut direct = Instrument::new(48000.0);
    let mut scratch = vec![0.0; 240];
    for (b, rec) in recs.iter().enumerate() {
        let block = direct.process_dsp_block(
            &StrokeCommand {
                bow_speed: rec.motor[0],
                pressure_scale: rec.motor[1],
                duration_samples: 1_000_000_000,
                attack_samples: 0,
                release_samples: 0,
            },
            b * 240,
            240,
            PathKind::DigitalPlaybackTap,
            &mut scratch,
        );
        assert_eq!(block.adapted_band_energy_mean, rec.observed, "block {b}");
    }
}

#[test]
#[should_panic(expected = "only implements LegacyScalarGain")]
fn the_explicit_solver_refuses_a_friction_model_it_would_ignore() {
    Instrument::with_contact_config(
        48000.0,
        ContactSolver::ExplicitSignSwitch,
        FrictionModel::Memoryless,
    );
}

#[test]
#[should_panic(expected = "only implements LegacyScalarGain")]
fn a_friction_model_assigned_later_is_refused_too() {
    let mut inst = Instrument::legacy(48000.0);
    inst.friction_model = FrictionModel::ShapeChanging;
    inst.step_mechanical(0.3, 1.0, PathKind::DigitalPlaybackTap);
}
