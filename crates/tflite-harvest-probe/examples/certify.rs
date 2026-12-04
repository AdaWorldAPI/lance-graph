//! Certify the EasyOCR recognizer per operator site and print the registers.
//!
//!   cargo run --release --example certify
//!
//! Needs `fixtures/easyocr/recognizer.tflite` and oracle dumps (tools/oracle.py).

use std::path::Path;

use lance_graph_contract::epistemic_state5::Certification3;
use tflite_harvest_probe::certify::{certify_sites, graph_output, intervene, plan, run_plan};
use tflite_harvest_probe::exec::Prepared;
use tflite_harvest_probe::fixtures::{load_stratum, strata_dirs};
use tflite_harvest_probe::kernels::{Config, Rounding};
use tflite_harvest_probe::lanes::Lane;
use tflite_harvest_probe::model::decode;

fn short(c: Option<Certification3>) -> &'static str {
    match c {
        None => "  -  ",
        Some(Certification3::Open) => "open ",
        Some(Certification3::Associated) => "assoc",
        Some(Certification3::Related) => "relat",
        Some(Certification3::Supports) => "SUPP ",
        Some(Certification3::CausalCandidate) => "cand ",
        Some(Certification3::Causes) => "CAUSE",
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/easyocr");
    let bytes = std::fs::read(root.join("recognizer.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(
        &model,
        Config {
            rounding: Rounding::Double,
        },
    )
    .expect("prepare");
    let n = model.subgraphs[0].tensors.len();
    let dirs = strata_dirs(&root);
    let strata: Vec<_> = dirs.iter().map(|d| load_stratum(d, n).1).collect();
    println!(
        "strata: {}",
        dirs.iter()
            .map(|d| d.file_name().unwrap().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(", ")
    );

    let mut regs = certify_sites(&p, &strata).expect("certify");
    let choice = plan(&regs);
    let complete: Option<Vec<Lane>> = choice.iter().copied().collect();
    let chosen = complete.expect("every site needs an exact lane");
    let promoted = intervene(&p, &mut regs, &chosen, &strata).expect("intervene");

    println!("site op               topo           W1 double      W2 single      W3 lut         W4 simd-fc     W5 lut9        plan");
    for r in &regs {
        let cell = |l: Lane| match r.tally(l) {
            None => format!("{:<14}", short(None)),
            Some(t) => format!(
                "{} {:>8}",
                short(r.level(l)),
                if t.equal == t.total {
                    "all".to_string()
                } else {
                    format!("{}/{}", t.equal, t.total)
                }
            ),
        };
        println!(
            "{:>4} {:<16} {:<14} {:<14} {:<14} {:<14} {:<14} {:<14} W{}",
            r.site,
            format!("{:?}", r.op),
            format!("{:?}", r.topology),
            cell(Lane::Double),
            cell(Lane::Single),
            cell(Lane::Lut),
            cell(Lane::SimdFc),
            cell(Lane::Lut9),
            chosen[r.site].w()
        );
    }
    println!("interventions that changed the end-to-end output (Causes): sites {promoted:?}");
    let (tables, odd, refused) = regs.iter().fold((0, 0, 0), |a, r| {
        (
            a.0 + r.lut.tables,
            a.1 + r.lut.lut9_eligible,
            a.2 + r.lut.lut9_refused,
        )
    });
    println!("LUT lane: {tables} table evaluations; lut9 (odd sign-magnitude) eligible {odd}, refused {refused}");

    let out = graph_output(&p);
    for (d, s) in dirs.iter().zip(&strata) {
        let input = s.tensors[model.subgraphs[0].inputs[0] as usize]
            .clone()
            .unwrap();
        let vals = run_plan(&p, &chosen, input).expect("run plan");
        let mut diff = 0;
        let mut cells = 0;
        for (ti, want) in s.tensors.iter().enumerate() {
            let (Some(want), Some(got)) = (want, vals[ti].as_ref()) else {
                continue;
            };
            let observable = model.subgraphs[0].ops.iter().enumerate().any(|(oi, o)| {
                o.outputs.contains(&(ti as i32))
                    && tflite_harvest_probe::certify::observable_outputs(&p, oi).contains(&ti)
            }) || model.subgraphs[0].inputs.contains(&(ti as i32))
                || model.constant(&model.subgraphs[0].tensors[ti]).is_some();
            if !observable {
                continue;
            }
            let c = tflite_harvest_probe::certify::compare(got, want);
            diff += c.total - c.equal;
            cells += c.total;
        }
        let end = tflite_harvest_probe::certify::compare(
            vals[out].as_ref().unwrap(),
            s.tensors[out].as_ref().unwrap(),
        );
        println!(
            "{:<8} plan vs reference: {diff} differing of {cells} observable cells; output {}/{}",
            d.file_name().unwrap().to_string_lossy(),
            end.equal,
            end.total
        );
    }
}
