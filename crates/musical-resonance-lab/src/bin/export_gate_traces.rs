//! Export 5-column interleaved f64 traces for measurement protocol 2.0.
//! Usage: export_gate_traces OUT_DIR MODEL [F_BASE] [BOW_SPEED] [BETA]
//! MODEL is `memoryless` (default), `shape`, `scalar` or `legacy`.
use musical_resonance_lab::instrument::Instrument;
use musical_resonance_lab::room::PathKind;
use musical_resonance_lab::rosin::{ContactSolver, FrictionModel};
use std::io::Write;

fn friction_model(name: &str) -> Option<FrictionModel> {
    match name {
        "memoryless" => Some(FrictionModel::Memoryless),
        "shape" => Some(FrictionModel::ShapeChanging),
        "scalar" => Some(FrictionModel::ScalarGain),
        "legacy" => Some(FrictionModel::LegacyScalarGain),
        _ => None,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let name = args.get(2).map(|s| s.as_str()).unwrap_or("memoryless");
    // The files do not name their model, so a wrong name must not produce any.
    let Some(model) = friction_model(name) else {
        eprintln!("unknown MODEL {name:?}: use memoryless, shape, scalar or legacy");
        std::process::exit(2);
    };
    let solver = if model == FrictionModel::LegacyScalarGain {
        ContactSolver::ExplicitSignSwitch
    } else {
        ContactSolver::ImplicitFrictionBound
    };
    let f_base: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.9);
    let bow: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.32);
    let beta: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.13);
    std::fs::create_dir_all(dir).unwrap();
    for sr in [48000u32, 96000, 192000, 384000] {
        for v in 0..32usize {
            let nf = f_base * (1.0 + 0.01 * (v as f64 / 15.5 - 1.0));
            let mut inst = Instrument::with_contact_config(sr as f64, solver, model);
            inst.rosin.params.normal_force = nf;
            inst.set_contact_point(beta);
            let mut buf = Vec::with_capacity((3.0 * sr as f64) as usize * 5 * 8);
            for _i in 0..(3.0 * sr as f64) as usize {
                let (pcm, f) = inst.step_mechanical(bow, 1.0, PathKind::DigitalPlaybackTap);

                let cols = [
                    bow,
                    inst.last_bow_point_speed,
                    f,
                    pcm,
                    inst.string.state.bridge_force,
                ];
                for c in cols {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            let mut fh = std::fs::File::create(format!("{dir}/r{sr}_v{v}.f64")).unwrap();
            fh.write_all(&buf).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_documented_names_select_a_model() {
        let known = ["memoryless", "shape", "scalar", "legacy"].map(|n| friction_model(n).unwrap());
        for (i, a) in known.iter().enumerate() {
            assert!(known[i + 1..].iter().all(|b| a != b));
        }
        for name in ["shpae", "Shape", ""] {
            assert_eq!(friction_model(name), None);
        }
    }
}
