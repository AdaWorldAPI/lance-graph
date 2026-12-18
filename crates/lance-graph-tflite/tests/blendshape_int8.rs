//! The closed int8 Blendshape V2 export (`face_blendshapes_int8_closed.tflite`,
//! SHA-256 `f296d92d…7ffebcd2`; every op int8 in and out) against the LiteRT
//! v2.3.0 reference kernels: the int8 MEAN, SUM, SQUARED_DIFFERENCE, DIV, SQRT,
//! RSQRT and LOGISTIC of `kernels_i8` (EXO-631).
//!
//! Needs `fixtures/blendshape_int8/` written by `tools/blendshape_int8_oracle.py`
//! (the model, the 67-row corpus quantized to int8 with its LiteRT outputs, and
//! four strata of every main-graph tensor), so the tests are `#[ignore]`d:
//!
//! ```text
//! python3 -I tools/blendshape_int8_oracle.py <face_blendshapes_int8_closed.tflite> \
//!     <myth>/tests/fixtures/blendshape-v2-oracle fixtures/blendshape_int8
//! cargo test --release --test blendshape_int8 -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lance_graph_tflite::certify::{certify_sites, plan};
use lance_graph_tflite::exec::{Prepared, Reference};
use lance_graph_tflite::fixtures::{load_stratum, strata_dirs};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::lanes::{Lane, LaneHook};
use lance_graph_tflite::model::{decode, Builtin};
use lance_graph_tflite::value::{Data, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/blendshape_int8")
}

fn i8s(p: &Path) -> Vec<i8> {
    std::fs::read(p)
        .expect("corpus file")
        .into_iter()
        .map(|b| b as i8)
        .collect()
}

const CFG: Config = Config::parity(Rounding::Double);

#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn every_operator_site_is_exact_against_the_reference_kernels() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("the int8 graph is admitted");
    let g = &model.subgraphs[0];
    assert_eq!(g.ops.len(), 133);
    let p = Prepared::new(&model, CFG).expect("prepare");
    let dirs = strata_dirs(&root());
    assert_eq!(dirs.len(), 4, "strata s00, s41, s65, s66");
    let strata: Vec<_> = dirs
        .iter()
        .map(|d| load_stratum(d, g.tensors.len()).1)
        .collect();
    let regs = certify_sites(&p, &strata).expect("certify");
    let choice = plan(&regs);
    let mut per_op: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (r, c) in regs.iter().zip(&choice) {
        let e = per_op.entry(format!("{:?}", r.op)).or_default();
        e.0 += 1;
        if c.is_some() {
            e.1 += 1;
        }
    }
    for (op, (sites, exact)) in &per_op {
        println!("{op:<18} {exact:>3}/{sites:<3} sites exact");
    }
    let missing: Vec<_> = regs
        .iter()
        .zip(&choice)
        .filter(|(_, c)| c.is_none())
        .map(|(r, _)| (r.site, r.op))
        .collect();
    assert!(missing.is_empty(), "sites with no exact lane: {missing:?}");
    // Every one of the seven new int8 kernels is exercised by the graph.
    for b in [
        Builtin::Mean,
        Builtin::Sum,
        Builtin::SquaredDifference,
        Builtin::Div,
        Builtin::Sqrt,
        Builtin::Rsqrt,
        Builtin::Logistic,
    ] {
        assert!(per_op.contains_key(&format!("{b:?}")), "{b:?} has a site");
    }
}

#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn the_whole_graph_reproduces_every_reference_tensor() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let g = &model.subgraphs[0];
    let p = Prepared::new(&model, CFG).expect("prepare");
    for dir in strata_dirs(&root()) {
        let (_, s) = load_stratum(&dir, g.tensors.len());
        let input = s.tensors[g.inputs[0] as usize].clone().expect("input");
        let (_, vals) = p.run(vec![input], &mut Reference).expect("run");
        let mut compared = 0;
        for (i, want) in s.tensors.iter().enumerate() {
            let (Some(want), Some(ours)) = (want, &vals[i]) else {
                continue;
            };
            assert_eq!(
                ours,
                want,
                "{}: tensor {i} ({})",
                dir.display(),
                g.tensors[i].name
            );
            compared += 1;
        }
        println!("{}: {compared} tensors bit-identical", dir.display());
        assert_eq!(compared, g.tensors.len());
    }
}

/// The 67-row corpus on the reference lane and on the resident Codec9 lane:
/// both equal LiteRT's int8 outputs code for code.
#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn the_67_input_corpus_is_exact_on_the_reference_and_resident_lanes() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(&model, CFG).expect("prepare");
    let x = i8s(&root().join("inputs_67x146x2.i8"));
    let want = i8s(&root().join("litert_67x52.i8"));
    assert_eq!((x.len(), want.len()), (67 * 292, 67 * 52));
    let (mut exact_ref, mut exact_res) = (0, 0);
    for i in 0..67 {
        let v = Value {
            shape: vec![1, 146, 2],
            data: Data::I8(x[i * 292..(i + 1) * 292].to_vec()),
        };
        let w = &want[i * 52..(i + 1) * 52];
        let (outs, _) = p
            .run(vec![v.clone()], &mut Reference)
            .expect("reference run");
        exact_ref += outs[0]
            .i8()
            .expect("i8")
            .iter()
            .zip(w)
            .filter(|(a, b)| a == b)
            .count();
        let mut hook = LaneHook::new(Lane::ResidentDouble);
        let (outs, _) = p.run(vec![v], &mut hook).expect("resident run");
        // The last op (LOGISTIC) has no resident realization: its output is
        // plain int8 codes; a resident output would be a Codec9 lane.
        let y = outs[0].decoded().unwrap_or_else(|| outs[0].clone());
        exact_res += y
            .i8()
            .expect("i8")
            .iter()
            .zip(w)
            .filter(|(a, b)| a == b)
            .count();
    }
    println!(
        "reference lane: {exact_ref}/3484, resident lane: {exact_res}/3484 codes equal LiteRT"
    );
    assert_eq!((exact_ref, exact_res), (67 * 52, 67 * 52));
}
