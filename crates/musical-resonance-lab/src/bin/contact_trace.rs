//! Contact solver diagnostic: legacy vs implicit solver, detector agreement and regime convergence.
use musical_resonance_lab::body::ResonantBody;
use musical_resonance_lab::instrument::{Instrument, StrokeCommand};
use musical_resonance_lab::room::{PathKind, RoomPath};
use musical_resonance_lab::rosin::{ContactSolver, FrictionModel};

struct RunOut {
    rel_det_per_period: f64,
    stick_share_48k: f64,
    level_db: f64,
    min_vc: f64,
    max_vc: f64,
    stick_runs_ge_32: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    sr_internal: f64,
    legacy: bool,
    beta: f64,
    bow_fn: impl Fn(f64, usize) -> (f64, f64),
    normal_force: f64,
    w0_s: f64,
    w1_s: f64,
) -> RunOut {
    let ratio = (sr_internal / 48000.0).round() as usize;
    let mut inst = Instrument::with_contact_config(
        sr_internal,
        if legacy {
            ContactSolver::ExplicitSignSwitch
        } else {
            ContactSolver::ImplicitFrictionBound
        },
        if legacy {
            FrictionModel::LegacyScalarGain
        } else {
            FrictionModel::ShapeChanging
        },
    );
    inst.rosin.params.normal_force = normal_force;
    inst.set_contact_point(beta);
    let mut body48 = ResonantBody::new(48000.0);
    let mut room48 = RoomPath::new(48000.0);
    let total_internal = (3.2 * sr_internal) as usize;
    let start_out = (w0_s * 48000.0) as usize;
    let end_out = (w1_s * 48000.0) as usize;
    let n_out = (3.2 * 48000.0) as usize;
    let mut pcm48 = vec![0.0_f64; n_out];
    let mut stuck48 = vec![false; n_out];
    let mut vc48 = vec![0.0_f64; n_out];
    let mut bridge_acc = 0.0;
    let mut sub = 0usize;
    let mut out_idx = 0usize;
    let mut prev_contact_stuck = false;
    let mut rel_contact_native = 0usize;

    for i in 0..total_internal {
        let t = i as f64 / sr_internal;
        let (vb, ps) = bow_fn(t, i);
        if legacy {
            let _ = inst.step_mechanical(vb, ps, PathKind::DigitalPlaybackTap);
        } else {
            let dt = 1.0 / sr_internal;
            let plan = inst.string.prepare_implicit(dt);
            let y_tot = plan.y_modal_contact + inst.string.params.residual_admittance;
            let out = inst.rosin.solve_implicit(
                vb,
                plan.v_free_contact,
                y_tot,
                ps,
                dt,
                inst.friction_model,
            );
            inst.string.finish_implicit(&plan, out.friction_force);
            let vc_now = vb - out.slip_velocity;
            if i as f64 >= w0_s * sr_internal && (i as f64) < w1_s * sr_internal {
                if !out.stuck && prev_contact_stuck {
                    rel_contact_native += 1;
                }
                prev_contact_stuck = out.stuck;
            }
            let _ = vc_now;
        }
        bridge_acc += inst.string.state.bridge_force;
        sub += 1;
        if sub == ratio {
            let b_avg = bridge_acc / ratio as f64;
            bridge_acc = 0.0;
            sub = 0;
            if out_idx < n_out {
                let body_o = body48.step(b_avg);
                let (pcm, _) = room48.observe(body_o, PathKind::DigitalPlaybackTap);
                pcm48[out_idx] = pcm;
                stuck48[out_idx] = inst.rosin.state.contact_stuck;
                vc48[out_idx] = vb - inst.rosin.state.slip_velocity;
            }
            out_idx += 1;
        }
    }

    // Detector on 48 kHz output clock using stick_fraction > 0.5 equivalent = stuck48
    let n_win = end_out - start_out;
    let periods = (n_win as f64 / 48000.0) * 220.0;
    let mut rel_det = 0usize;
    let mut stick_cnt = 0usize;
    let mut prev_sf = stuck48[start_out - 1];
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut run_len = 0usize;
    let mut runs_ge_32 = 0usize;
    let mut sq = 0.0;
    for i in start_out..end_out {
        let st = stuck48[i];
        if st {
            stick_cnt += 1;
            run_len += 1;
        } else {
            if run_len >= 32 {
                runs_ge_32 += 1;
            }
            run_len = 0;
        }
        if !st && prev_sf {
            rel_det += 1;
        }
        prev_sf = st;
        // relative-velocity sign (vb - vc): compute from vc48 vs bow instantaneous? approximate using slip sign of stuck transitions separately
        vmin = vmin.min(vc48[i]);
        vmax = vmax.max(vc48[i]);
        sq += pcm48[i] * pcm48[i];
    }
    let _ = rel_contact_native;
    let rms = (sq / n_win as f64).sqrt();
    RunOut {
        rel_det_per_period: rel_det as f64 / periods,
        stick_share_48k: stick_cnt as f64 / n_win as f64,
        level_db: 20.0 * (rms + 1e-15).log10(),
        min_vc: vmin,
        max_vc: vmax,
        stick_runs_ge_32: runs_ge_32,
    }
}

fn legacy_exact_repro() {
    // Exact Science review_checks_a window on 48 kHz: native stick_fraction from pre-step slip.
    let mut inst = Instrument::legacy(48000.0);
    let cmd = StrokeCommand {
        duration_samples: 144000,
        attack_samples: 960,
        release_samples: 4800,
        bow_speed: 0.32,
        pressure_scale: 1.0,
    };
    let mut prev_s = false;
    let mut rel = 0usize;
    let mut stick = 0usize;
    let mut n = 0usize;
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
    println!(
        "legacy check exact: releases/period {:.3}, stick share {:.4} (expected 27.77 and 0.19)",
        rel as f64 / periods,
        stick as f64 / n as f64
    );
}

fn main() {
    legacy_exact_repro();
    let sustained = |_t: f64, _i: usize| (0.32, 1.0);
    println!("=== sustained 0.32 N=0.9 window [2.0,2.8)s, 48 kHz output clock ===");
    println!("solver,sr_internal,beta,rel_per_period_48k,stuck_share_48k,level_db,vc_min,vc_max,stick_runs_ge_32");
    for legacy in [true, false] {
        for beta in [0.13, 0.05] {
            if legacy && beta == 0.05 { /* still runs legacy with 0.05 shape */ }
            for sr in [48000.0, 96000.0, 192000.0, 384000.0] {
                let r = run_case(sr, legacy, beta, sustained, 0.9, 2.0, 2.8);
                println!(
                    "{},{},{:.2},{:.4},{:.4},{:.3},{:.4},{:.4},{}",
                    if legacy {
                        "legacy_explicit"
                    } else {
                        "implicit_bound"
                    },
                    sr as u32,
                    beta,
                    r.rel_det_per_period,
                    r.stick_share_48k,
                    r.level_db,
                    r.min_vc,
                    r.max_vc,
                    r.stick_runs_ge_32
                );
            }
        }
    }

    println!("=== implicit solver regimes (beta=0.13, 48 kHz output clock) ===");
    type RegimeFn = Box<dyn Fn(f64, usize) -> (f64, f64)>;
    let regimes: Vec<(&str, f64, f64, f64, f64, RegimeFn)> = vec![
        (
            "regular_sustained",
            0.9,
            2.0,
            2.8,
            0.0,
            Box::new(|_, _| (0.32, 1.0)),
        ),
        (
            "onset",
            0.9,
            0.05,
            0.45,
            0.0,
            Box::new(|t, _| (0.32 * (t / 0.15).min(1.0), 1.0)),
        ),
        (
            "reversal",
            0.9,
            2.05,
            2.65,
            0.0,
            Box::new(|t, _| (if t < 2.0 { 0.32 } else { -0.32 }, 1.0)),
        ),
        (
            "bow_lift_release",
            0.9,
            2.05,
            2.65,
            0.0,
            Box::new(|t, _| {
                (
                    if t < 2.0 { 0.32 } else { 0.0 },
                    if t < 2.0 { 1.0 } else { 0.0 },
                )
            }),
        ),
        (
            "genuine_multi_slip_candidate",
            2.2,
            2.0,
            2.8,
            0.0,
            Box::new(|t, _| {
                (
                    0.12,
                    1.0 + 0.4 * (2.0 * std::f64::consts::PI * 55.0 * t).sin(),
                )
            }),
        ),
        (
            "failed_capture_low_load",
            0.03,
            2.0,
            2.8,
            0.0,
            Box::new(|_, _| (0.32, 1.0)),
        ),
    ];
    for (name, nf, w0, w1, _, f) in &regimes {
        print!("regime {name}:");
        for sr in [48000.0, 96000.0, 192000.0, 384000.0] {
            let r = run_case(sr, false, 0.13, &**f, *nf, *w0, *w1);
            let periods = (*w1 - *w0) * 220.0;
            print!(
                "  [{}: rel/p {:.3} stick {:.3} lvl {:.2}dB]",
                sr as u32, r.rel_det_per_period, r.stick_share_48k, r.level_db
            );
            let _ = periods;
        }
        println!();
    }
}
