use musical_resonance_lab::instrument::{Instrument, StrokeCommand};
use musical_resonance_lab::predict::NextResponsePredictor;
use musical_resonance_lab::replay::{ClosedLoop, LoopMode, LoopParams};
use musical_resonance_lab::room::PathKind;

fn public_dev_setup() -> (NextResponsePredictor, [f64; 32]) {
    let bs = 240;
    let mut train = Vec::new();
    for r in 0..8 {
        let mut inst = Instrument::new(48000.0);
        let bow = 0.27 + 0.015 * r as f64;
        let base = StrokeCommand {
            bow_speed: bow,
            pressure_scale: 1.0,
            ..StrokeCommand::default()
        };
        let mut prev = [0.0f64; 32];
        let mut sc = vec![0.0; bs];
        for b in 0..60 {
            let motor = [
                bow * (1.0 + 0.12 * (0.37 * (b as f64 + r as f64 * 3.0)).sin()),
                1.0,
                0.13,
            ];
            let s = inst.process_dsp_block(
                &StrokeCommand {
                    bow_speed: motor[0],
                    duration_samples: 1_000_000_000,
                    attack_samples: 0,
                    release_samples: 0,
                    ..base
                },
                b * bs,
                bs,
                PathKind::DigitalPlaybackTap,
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
    let mut ri = Instrument::new(48000.0);
    let rc = StrokeCommand {
        bow_speed: 0.34,
        ..StrokeCommand::default()
    };
    let mut sc = vec![0.0; bs];
    for b in 0..40 {
        let s = ri.process_dsp_block(&rc, b * bs, bs, PathKind::DigitalPlaybackTap, &mut sc);
        for k in 0..32 {
            target[k] += s.adapted_band_energy_mean[k] / 40.0;
        }
    }
    (m, target)
}

fn tail_rel(recs: &[musical_resonance_lab::replay::ReplayRecord]) -> f64 {
    let tail = &recs[recs.len() - 40..];
    let se: f64 = tail.iter().map(|r| r.sensory_error.powi(2)).sum::<f64>() / tail.len() as f64;
    let so: f64 = tail
        .iter()
        .map(|r| r.observed.iter().map(|v| v * v).sum::<f64>() / 32.0)
        .sum::<f64>()
        / tail.len() as f64;
    (se / so).sqrt()
}

#[test]
fn learning_controls_report_last_value_and_respect_bounds_and_budgets() {
    let (model, target) = public_dev_setup();
    let run_mode = |m: LoopMode| {
        let mut inst = Instrument::new(48000.0);
        let mut cl = ClosedLoop::new(model, 5);
        let p = LoopParams {
            base_cmd: StrokeCommand {
                bow_speed: 0.29,
                ..StrokeCommand::default()
            },
            mode: m,
            intended_quality: [0.1, 0.5, 0.4, -1.6],
            path: PathKind::DigitalPlaybackTap,
            block_samples: 240,
            n_blocks: 160,
            learning_rate: 0.05,
            target_bands: target,
        };
        cl.run(&mut inst, &p)
    };
    let (r_true, s_true) = run_mode(LoopMode::TrueFeedback);
    let (r_open, s_open) = run_mode(LoopMode::OpenLoop);
    let (r_shuf, s_shuf) = run_mode(LoopMode::ShuffledFeedback);
    let (r_frozen, s_frozen) = run_mode(LoopMode::Frozen);
    for r in &r_true {
        assert_eq!(
            r.end_sample - r.start_sample,
            240,
            "comparison interval must equal prediction horizon"
        );
    }
    let e_true = tail_rel(&r_true);
    let e_open = tail_rel(&r_open);
    let e_shuf = tail_rel(&r_shuf);
    let e_frozen = tail_rel(&r_frozen);
    assert!(e_true.is_finite() && e_open.is_finite() && e_shuf.is_finite() && e_frozen.is_finite());
    // Last-value baseline is computed on every arm's own recorded stream and is finite.
    assert!(s_true.tail_last_value_relative_rmse.is_finite());
    assert!(s_open.tail_last_value_relative_rmse.is_finite());
    assert!(s_true.mean_db_error_valid >= 0.0 && s_true.mean_last_value_db_error_valid >= 0.0);
    // Matched update budgets across learning arms; frozen/open have zero updates.
    assert_eq!(s_true.weight_updates, r_true.len());
    assert_eq!(s_shuf.weight_updates, r_shuf.len());
    assert_eq!(s_open.weight_updates, 0);
    assert_eq!(s_frozen.weight_updates, 0);
    let ratio = s_true.mean_output_rms / s_open.mean_output_rms;
    assert!(
        ratio.is_finite() && ratio > 0.0,
        "level constraint ratio {ratio}"
    );
    assert!(s_true.mean_bow_correction.abs() <= 0.03 + 1e-12);
    assert!(s_true.mean_quality_distance.is_finite() && s_open.mean_quality_distance.is_finite());
}

#[test]
fn split_runs_and_checkpoint_resume_match_contiguous_run() {
    let (model, target) = public_dev_setup();
    let params = |n_blocks: usize| LoopParams {
        base_cmd: StrokeCommand {
            bow_speed: 0.29,
            ..StrokeCommand::default()
        },
        mode: LoopMode::TrueFeedback,
        intended_quality: [0.1, 0.5, 0.4, -1.6],
        path: PathKind::DigitalPlaybackTap,
        block_samples: 240,
        n_blocks,
        learning_rate: 0.05,
        target_bands: target,
    };
    let mut inst_full = Instrument::new(48000.0);
    let mut cl_full = ClosedLoop::new(model, 11);
    let (full_recs, _) = cl_full.run(&mut inst_full, &params(80));

    let mut inst_split = Instrument::new(48000.0);
    let mut cl_split = ClosedLoop::new(model, 11);
    let (a_recs, _) = cl_split.run(&mut inst_split, &params(40));
    let cp = cl_split.checkpoint(&inst_split);
    let (b_recs, _) = cl_split.run(&mut inst_split, &params(40));

    assert_eq!(a_recs.len() + b_recs.len(), full_recs.len());
    for (i, (a, b)) in a_recs
        .iter()
        .chain(b_recs.iter())
        .zip(full_recs.iter())
        .enumerate()
    {
        assert_eq!(a.motor, b.motor, "motor mismatch at block {i}");
        assert_eq!(
            a.observed, b.observed,
            "observed band energy mismatch at block {i}"
        );
        assert_eq!(a.predicted, b.predicted, "predicted mismatch at block {i}");
    }
    assert_eq!(cl_split.predictor, cl_full.predictor);

    // Rollback from the post-run state back to mid checkpoint must reproduce b_recs exactly.
    let discarded = cl_split.run(&mut inst_split, &params(30)).0;
    assert!(!discarded.is_empty());
    cl_split.restore_checkpoint(&mut inst_split, &cp);
    let (b2_recs, _) = cl_split.run(&mut inst_split, &params(40));
    for (x, y) in b_recs.iter().zip(b2_recs.iter()) {
        assert_eq!(x.observed, y.observed);
        assert_eq!(x.motor, y.motor);
    }
}

fn reset_params(target: [f64; 32], block_samples: usize, n_blocks: usize) -> LoopParams {
    LoopParams {
        base_cmd: StrokeCommand {
            bow_speed: 0.29,
            ..StrokeCommand::default()
        },
        mode: LoopMode::ResetMemory,
        intended_quality: [0.1, 0.5, 0.4, -1.6],
        path: PathKind::DigitalPlaybackTap,
        block_samples,
        n_blocks,
        learning_rate: 0.05,
        target_bands: target,
    }
}

/// The periodic reset counts blocks of the loop, not of one call.
#[test]
fn reset_memory_does_not_depend_on_how_the_run_is_split() {
    let (model, target) = public_dev_setup();
    let run = |parts: &[usize]| {
        let mut inst = Instrument::new(48000.0);
        let mut cl = ClosedLoop::new(model, 3);
        let mut recs = Vec::new();
        for &n in parts {
            recs.extend(cl.run(&mut inst, &reset_params(target, 240, n)).0);
        }
        (recs, cl.predictor)
    };
    let whole = run(&[20]);
    assert_eq!(run(&[5, 5, 10]), whole);
    assert_eq!(run(&[7, 13]), whole);
    // The reset is really there: the block after it runs the baseline again.
    assert_ne!(whole.0[7].model_revision, model.revision);
    assert_eq!(whole.0[8].model_revision, model.revision);
}

/// A checkpoint brings its own baseline into a loop built with another one.
#[test]
fn a_checkpoint_carries_the_baseline_it_resets_to() {
    let (model, target) = public_dev_setup();
    let mut inst = Instrument::new(48000.0);
    let mut cl = ClosedLoop::new(model, 3);
    cl.run(&mut inst, &reset_params(target, 240, 5));
    let cp = cl.checkpoint(&inst);
    let want = cl.run(&mut inst, &reset_params(target, 240, 12)).0;

    let mut other_inst = Instrument::new(48000.0);
    let mut other = ClosedLoop::new(NextResponsePredictor::default(), 3);
    other.restore_checkpoint(&mut other_inst, &cp);
    let got = other.run(&mut other_inst, &reset_params(target, 240, 12)).0;
    assert_eq!(got, want);
}

/// A band counts as settled only if it was settled for the whole averaged block.
#[test]
fn a_block_is_valid_only_after_its_first_sample_is() {
    let mut inst = Instrument::new(48000.0);
    let mut probe = Instrument::new(48000.0);
    let cmd = StrokeCommand::default();
    let mut scratch = vec![0.0; 240];
    let mut split_blocks = 0;
    for b in 0..200usize {
        let block = inst.process_dsp_block(
            &cmd,
            b * 240,
            240,
            PathKind::DigitalPlaybackTap,
            &mut scratch,
        );
        let mut first = 0;
        let mut last = 0;
        for (i, &x) in scratch.iter().enumerate() {
            let frame = probe.observer.step(
                x,
                (b * 240 + i) as u64,
                musical_resonance_lab::observer::ObserverPathLabel::DigitalTap,
            );
            if i == 0 {
                first = frame.valid_mask;
            }
            last = frame.valid_mask;
        }
        assert_eq!(block.valid_mask, first, "block {b}");
        split_blocks += usize::from(first != last);
    }
    assert!(split_blocks > 0, "some band must settle inside a block");
    assert_eq!(
        inst.process_dsp_block(&cmd, 0, 0, PathKind::DigitalPlaybackTap, &mut scratch)
            .valid_mask,
        0
    );
}
