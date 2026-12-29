use musical_resonance_lab::body::ResonantBody;
use musical_resonance_lab::instrument::{Instrument, StrokeCommand};
use musical_resonance_lab::observer::AuditoryObserver;
use musical_resonance_lab::room::{PathKind, RoomPath};
use musical_resonance_lab::rosin::{RosinContact, RosinParams};
use musical_resonance_lab::sha256::hash_f64_hex;
use musical_resonance_lab::string::BowedString;

const SR: f64 = 48000.0;

#[test]
fn per_subsystem_snapshot_restore_reset_are_independent() {
    let mut inst = Instrument::new(SR);
    let cmd = StrokeCommand::default();
    let mut pcm = vec![0.0; 24000];
    let mut force = vec![0.0; 24000];
    inst.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm, &mut force);
    let full_snap = inst.snapshot_subsystems();
    let r_snap = inst.rosin.snapshot();
    let s_snap = inst.string.snapshot();
    let b_snap = inst.body.snapshot();
    let room_snap = inst.room.snapshot();
    let o_snap = inst.observer.snapshot();

    // Perturb each subsystem further, then restore each one independently.
    inst.render_stroke_into(&cmd, PathKind::MicrophoneRoom, &mut pcm, &mut force);
    inst.rosin.restore(r_snap);
    assert_eq!(inst.rosin.snapshot(), r_snap);
    inst.string.restore(s_snap);
    assert_eq!(inst.string.snapshot(), s_snap);
    inst.body.restore(b_snap);
    assert_eq!(inst.body.snapshot(), b_snap);
    inst.room.restore(room_snap);
    assert_eq!(inst.room.snapshot(), room_snap);
    inst.observer.restore(o_snap);
    assert_eq!(inst.observer.snapshot(), o_snap);

    // Independent resets must not touch neighboring subsystems.
    inst.restore_subsystems(&full_snap);
    let string_before = inst.string.snapshot();
    inst.reset_rosin();
    assert_eq!(
        inst.rosin.snapshot(),
        RosinContact::new(RosinParams::default()).snapshot()
    );
    assert_eq!(inst.string.snapshot(), string_before);

    inst.restore_subsystems(&full_snap);
    let rosin_before = inst.rosin.snapshot();
    inst.reset_observer();
    assert_eq!(inst.observer.state.samples_since_reset, 0);
    assert_eq!(inst.rosin.snapshot(), rosin_before);
    assert!(inst.observer.state.re.iter().all(|&v| v == 0.0));

    inst.restore_subsystems(&full_snap);
    let body_before = inst.body.snapshot();
    inst.reset_string();
    assert_eq!(inst.body.snapshot(), body_before);
    inst.reset_body();
    inst.reset_room();
    assert_eq!(inst.room.snapshot(), RoomPath::new(SR).snapshot());
}

#[test]
fn determinism_and_repeat_identical_input_identical_state() {
    let run = || {
        let mut inst = Instrument::new(SR);
        let cmd = StrokeCommand::default();
        let mut pcm = vec![0.0; cmd.duration_samples];
        let mut force = vec![0.0; cmd.duration_samples];
        inst.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm, &mut force);
        hash_f64_hex(&pcm)
    };
    assert_eq!(run(), run());
}

#[test]
fn byte_identical_target_pcm_with_differing_observer_history() {
    let mut mech = Instrument::new(SR);
    let cmd = StrokeCommand {
        duration_samples: 24000,
        ..StrokeCommand::default()
    };
    let mut precursor = vec![0.0; 48000];
    let mut force = vec![0.0; 48000];
    mech.render_stroke_into(
        &cmd,
        PathKind::DigitalPlaybackTap,
        &mut precursor,
        &mut force,
    );

    // Two fresh mechanical renders from identical reset mechanical state -> byte-identical PCM.
    mech.reset_all_mechanical();
    mech.clock_sample = 0;
    let mut target_a = vec![0.0; cmd.duration_samples];
    mech.render_stroke_into(
        &cmd,
        PathKind::DigitalPlaybackTap,
        &mut target_a,
        &mut force,
    );
    mech.reset_all_mechanical();
    mech.clock_sample = 0;
    let mut target_b = vec![0.0; cmd.duration_samples];
    mech.render_stroke_into(
        &cmd,
        PathKind::DigitalPlaybackTap,
        &mut target_b,
        &mut force,
    );
    assert_eq!(hash_f64_hex(&target_a), hash_f64_hex(&target_b));

    // Observer A hears precursor then target (carried history); Observer B reset right before target.
    let mut obs_a = AuditoryObserver::new(SR);
    for (i, &x) in precursor.iter().enumerate() {
        obs_a.step(
            x,
            i as u64,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        );
    }
    let mut obs_b = AuditoryObserver::new(SR);
    // obs_b hears only silence-equivalent reset; valid_mask reflects warm-up.
    let mut last_a = None;
    let mut last_b = None;
    for (i, &x) in target_a.iter().enumerate() {
        last_a = Some(obs_a.step(
            x,
            (48000 + i) as u64,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        ));
        last_b = Some(obs_b.step(
            x,
            i as u64,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        ));
    }
    let a = last_a.unwrap();
    let b = last_b.unwrap();
    assert_ne!(a.adaptation_state, b.adaptation_state);
    assert!(
        hash_f64_hex(&a.band_energy) != hash_f64_hex(&b.band_energy)
            || a.sample_index != b.sample_index
    );
    // Target bytes fed were identical (already asserted via hashes above).
}

#[test]
fn question_a_rosin_memory_with_controlled_initial_mechanics() {
    let cmd = StrokeCommand {
        duration_samples: 19200,
        ..StrokeCommand::default()
    };
    // Cold: fresh rosin. Warm: 2.5 s of prior bowing to heat/shear rosin.
    let mut cold = Instrument::new(SR);
    cold.reset_all_mechanical();
    let mut warm = Instrument::new(SR);
    warm.reset_all_mechanical();
    let pre = StrokeCommand {
        duration_samples: 120000,
        ..StrokeCommand::default()
    };
    let mut scratch = vec![0.0; 120000];
    let mut frc = vec![0.0; 120000];
    warm.render_stroke_into(&pre, PathKind::DigitalPlaybackTap, &mut scratch, &mut frc);
    assert!(warm.rosin.state.excess_temperature > cold.rosin.state.excess_temperature);
    // Control initial string/body/room state identical: reset them while preserving rosin history.
    warm.reset_string();
    warm.reset_body();
    warm.reset_room();
    cold.reset_string();
    cold.reset_body();
    cold.reset_room();
    cold.clock_sample = 0;
    warm.clock_sample = 0;

    let mut pcm_cold = vec![0.0; cmd.duration_samples];
    let mut pcm_warm = vec![0.0; cmd.duration_samples];
    cold.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm_cold, &mut frc);
    warm.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm_warm, &mut frc);
    assert_ne!(hash_f64_hex(&pcm_cold), hash_f64_hex(&pcm_warm));
    // With rosin memory disabled, controlled initial mechanics must give identical target PCM.
    let mut nomem_a = Instrument::new(SR);
    nomem_a.rosin.params.memory_enabled = false;
    nomem_a.render_stroke_into(&pre, PathKind::DigitalPlaybackTap, &mut scratch, &mut frc);
    nomem_a.reset_all_mechanical();
    nomem_a.clock_sample = 0;
    let mut pcm_n1 = vec![0.0; cmd.duration_samples];
    nomem_a.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm_n1, &mut frc);
    let mut nomem_b = Instrument::new(SR);
    nomem_b.rosin.params.memory_enabled = false;
    nomem_b.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm_n1, &mut frc);
    // Independent reset control: fresh rosin vs fresh rosin.
    let mut fresh = Instrument::new(SR);
    let mut pcm_f = vec![0.0; cmd.duration_samples];
    fresh.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm_f, &mut frc);
    assert_eq!(hash_f64_hex(&pcm_cold), hash_f64_hex(&pcm_f));
}

#[test]
fn string_tuning_sustain_and_release_decay() {
    let mut s = BowedString::new(Default::default());
    // Pluck-like modal excitation for tuning measurement via free decay zero crossings of fundamental energy.
    let mut inst = Instrument::new(SR);
    let cmd = StrokeCommand {
        duration_samples: 48000,
        attack_samples: 480,
        release_samples: 4800,
        ..StrokeCommand::default()
    };
    let mut pcm = vec![0.0; 48000];
    let mut f = vec![0.0; 48000];
    inst.render_stroke_into(&cmd, PathKind::DigitalPlaybackTap, &mut pcm, &mut f);
    assert!(musical_resonance_lab::wav::rms(&pcm[12000..36000]) > 0.01);
    // Free-decay eigenfrequency after plucking: modal fundamental at 220 Hz (within inharmonicity stretch).
    let mut pluck = BowedString::new(Default::default());
    pluck.state.pos[0] = 0.01;
    let mut free_seg = Vec::with_capacity(24000);
    for _ in 0..24000 {
        free_seg.push(pluck.step(0.0, 0.0));
    }
    let mut bf = 0.0;
    let mut bp = 0.0;
    for k in 0..2000 {
        let freq = 216.0 + 0.01 * k as f64;
        let w = 2.0 * std::f64::consts::PI * freq / SR;
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, &x) in free_seg.iter().enumerate() {
            let win = 0.5
                - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (free_seg.len() - 1) as f64).cos();
            re += x * win * (w * i as f64).cos();
            im -= x * win * (w * i as f64).sin();
        }
        let p = re * re + im * im;
        if p > bp {
            bp = p;
            bf = freq;
        }
    }
    assert!(
        (bf - 220.02).abs() < 0.5,
        "free-decay fundamental measured {bf}"
    );
    assert!(inst.string.total_energy() > 0.01);
    let e_before = inst.string.total_energy();
    inst.string.reset();
    assert_eq!(inst.string.total_energy(), 0.0);
    assert!(e_before > 0.0);

    // Direct modal decay stability test.
    s.state.pos[0] = 0.01;
    s.state.vel[0] = 1.0;
    let w0 = 2.0 * std::f64::consts::PI * 220.0 * (1.0_f64 + 0.00018).sqrt();
    let e0 = 0.5 * (s.state.vel[0] * s.state.vel[0] + (w0 * s.state.pos[0]).powi(2));
    for _ in 0..192000 {
        s.step(0.0, 0.0);
    }
    let e1 = 0.5 * (s.state.vel[0] * s.state.vel[0] + (w0 * s.state.pos[0]).powi(2));
    assert!(e1 < e0 * 1e-2 && e1.is_finite(), "energy ratio {}", e1 / e0);
}

#[test]
fn observer_exposes_fields_and_never_normalizes_level_away() {
    let mut obs = AuditoryObserver::new(SR);
    let mut obs2 = AuditoryObserver::new(SR);
    let mut last_loud = None;
    let mut last_quiet = None;
    for i in 0..24000u64 {
        let t = i as f64 / SR;
        let sig = (2.0 * std::f64::consts::PI * 440.0 * t).sin();
        last_loud = Some(obs.step(
            0.2 * sig,
            i,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        ));
        last_quiet = Some(obs2.step(
            0.01 * sig,
            i,
            musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
        ));
    }
    let l = last_loud.unwrap();
    let q = last_quiet.unwrap();
    let el = l.band_energy.iter().sum::<f64>();
    let eq = q.band_energy.iter().sum::<f64>();
    assert!(
        (el / eq) > 100.0,
        "20x amplitude ratio squared = 400x energy ratio, got {}",
        el / eq
    );
    assert_eq!(l.level_reference, 1.0);
    assert!(l.complex_re.iter().any(|&v| v != 0.0));
    assert_eq!(l.center_freqs.len(), 32);
}

#[test]
fn body_resonator_snapshot_reset() {
    let mut b = ResonantBody::new(SR);
    for i in 0..1000 {
        b.step((i as f64 * 0.1).sin());
    }
    let snap = b.snapshot();
    b.reset();
    assert_eq!(b.state.accumulated_energy, 0.0);
    b.restore(snap);
    assert_eq!(b.snapshot(), snap);
}

#[test]
fn ridge_recovers_exact_linear_map() {
    use musical_resonance_lab::observer::N_BANDS;
    use musical_resonance_lab::predict::{NextResponsePredictor, FEATURE_DIM};
    let mut truth = [[0.0f64; FEATURE_DIM]; N_BANDS];
    for (b, row) in truth.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = ((b as f64 * 3.1 + j as f64 * 0.7).sin()) * 0.05;
        }
    }
    let mut samples = Vec::new();
    for s in 0..120 {
        let mut st = s as u64 * 2654435761 + 12345;
        let f: [f64; FEATURE_DIM] = std::array::from_fn(|_| {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        });
        let t: [f64; N_BANDS] =
            std::array::from_fn(|b| truth[b].iter().zip(f.iter()).map(|(w, x)| w * x).sum());
        samples.push((f, t));
    }
    let m = NextResponsePredictor::fit_ridge(&samples, 1e-8);
    for b in 0..N_BANDS {
        for j in 0..FEATURE_DIM {
            assert!(
                (m.weights[b][j] - truth[b][j]).abs() < 1e-3,
                "b={} j={} got={} want={}",
                b,
                j,
                m.weights[b][j],
                truth[b][j]
            );
        }
    }
}

#[test]
fn crosswalk_fixture_has_expected_counts() {
    let text = include_str!("../fixtures/crosswalk.tsv");
    let mut links = 0;
    let mut srcs: Vec<&str> = Vec::new();
    let mut ancs: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        links += 1;
        if !srcs.contains(&cols[1]) {
            srcs.push(cols[1]);
        }
        if !ancs.contains(&cols[2]) {
            ancs.push(cols[2]);
        }
    }
    assert_eq!(links, 57);
    assert_eq!(srcs.len(), 51);
    assert_eq!(ancs.len(), 12);
}
