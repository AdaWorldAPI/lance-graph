//! MediaPipe Blendshape V2 (`face_blendshapes.tflite`, face_landmarker
//! float16/1, SHA-256 `4f36dded…2d2082`) against the LiteRT reference
//! kernels: the float-graph intake added for EXO-628.
//!
//! Needs `fixtures/blendshape_v2/` written by `tools/blendshape_oracle.py`
//! (the model, the 67×146×2 corpus with its LiteRT outputs, and four strata
//! of every main-graph tensor), so the tests are `#[ignore]`d:
//!
//! ```text
//! python3 -I tools/blendshape_oracle.py <face_blendshapes.tflite> \
//!     <myth>/tests/fixtures/blendshape-v2-oracle fixtures/blendshape_v2
//! cargo test --release --test blendshape_v2 -- --ignored --nocapture
//! ```

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lance_graph_tflite::certify::{certify_sites, plan};
use lance_graph_tflite::exec::{Prepared, Reference};
use lance_graph_tflite::fixtures::{load_stratum, strata_dirs};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::lanes::Lane;
use lance_graph_tflite::model::{decode, Builtin, DType};
use lance_graph_tflite::value::{Data, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/blendshape_v2")
}

fn f32s(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .expect("corpus file")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

const CFG: Config = Config::parity(Rounding::Double);

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn every_operator_site_is_exact_against_the_reference_kernels() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("the float graph is admitted");
    let g = &model.subgraphs[0];
    assert_eq!(g.ops.len(), 182);
    let p = Prepared::new(&model, CFG).expect("prepare");
    let dirs = strata_dirs(&root());
    assert_eq!(dirs.len(), 4, "strata s00, s41, s65, s66");
    let strata: Vec<_> = dirs
        .iter()
        .map(|d| load_stratum(d, g.tensors.len()).1)
        .collect();

    // Each site runs on the reference's own inputs and is compared bit for
    // bit with the reference's output: an operator oracle per site.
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
    // The float graph has no int8 tensor, so only the reference lanes judge it.
    assert!(choice.iter().all(|c| matches!(c, Some(Lane::Double))));
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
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

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn the_67_input_corpus_is_bit_exact() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(&model, CFG).expect("prepare");
    let x = f32s(&root().join("inputs_67x146x2.f32"));
    let want = f32s(&root().join("litert_67x52.f32"));
    assert_eq!((x.len(), want.len()), (67 * 292, 67 * 52));
    let mut exact = 0;
    for i in 0..67 {
        let v = Value {
            shape: vec![1, 146, 2],
            data: Data::F32(x[i * 292..(i + 1) * 292].to_vec()),
        };
        let (outs, _) = p.run(vec![v], &mut Reference).expect("run");
        assert_eq!(outs[0].shape, vec![52]);
        let y = outs[0].f32().expect("f32");
        exact += y
            .iter()
            .zip(&want[i * 52..(i + 1) * 52])
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
    }
    println!("bit-exact outputs: {exact}/3484");
    assert_eq!(exact, 67 * 52);
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn the_norm_epsilon_is_the_stored_float16_constant() {
    // Tensor 61 holds the eight norms' epsilon as float16 bits 0x0011
    // (1.0132789611816406e-6), not 1e-6; DEQUANTIZE widens it exactly.
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let g = &model.subgraphs[0];
    let t = &g.tensors[61];
    assert_eq!(t.dtype, DType::F16);
    assert_eq!(model.constant(t), Some(&[0x11u8, 0x00][..]));
    let p = Prepared::new(&model, CFG).expect("prepare");
    let (_, s) = load_stratum(&strata_dirs(&root())[0], g.tensors.len());
    let input = s.tensors[g.inputs[0] as usize].clone().expect("input");
    let (_, vals) = p.run(vec![input], &mut Reference).expect("run");
    let deq = g
        .ops
        .iter()
        .find(|o| o.op == Builtin::Dequantize && o.inputs == [61])
        .expect("dequantize of tensor 61");
    let eps = vals[deq.outputs[0] as usize]
        .as_ref()
        .expect("eps")
        .f32()
        .expect("f32")[0];
    assert_ne!(eps, 1e-6);
    assert_eq!(f64::from(eps), 1.013_278_961_181_640_6e-6);
    let adds = g
        .ops
        .iter()
        .filter(|o| o.op == Builtin::Add && o.inputs.contains(&deq.outputs[0]))
        .count();
    assert_eq!(adds, 8);
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn every_site_is_admitted_by_the_registered_f32_lens() {
    use lance_graph_tflite::registered::RegisteredF32;
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let words = RegisteredF32::new()
        .expect("lens declares")
        .admit_model(&model)
        .expect("all sites admit");
    assert_eq!(words.len(), 182);
    let mut per_word: BTreeMap<u8, usize> = BTreeMap::new();
    for w in &words {
        *per_word.entry(w.word).or_default() += 1;
    }
    for (word, n) in &per_word {
        let code = lance_graph_dt64::tflite::TFLITE_F32_WORDS[usize::from(*word)];
        println!("word {word:>2} {:<20} {n:>3} sites", code.aliases[0]);
    }
    println!(
        "admitted: {}/182 sites, {} words",
        words.len(),
        per_word.len()
    );
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn the_registered_path_is_bit_exact_on_the_corpus() {
    use lance_graph_tflite::registered::RegisteredF32;
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(&model, CFG).expect("prepare");
    let reg = RegisteredF32::new().expect("lens declares");
    let x = f32s(&root().join("inputs_67x146x2.f32"));
    let want = f32s(&root().join("litert_67x52.f32"));
    let mut exact = 0;
    for i in 0..67 {
        let v = Value {
            shape: vec![1, 146, 2],
            data: Data::F32(x[i * 292..(i + 1) * 292].to_vec()),
        };
        let (outs, _) = reg
            .run(&p, vec![v])
            .expect("every site admitted")
            .expect("run");
        let y = outs[0].f32().expect("f32");
        assert_eq!(y.len(), 52, "row {i}: 52 scores, no more, no fewer");
        exact += y
            .iter()
            .zip(&want[i * 52..(i + 1) * 52])
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
    }
    println!("registered path bit-exact outputs: {exact}/3484");
    assert_eq!(exact, 67 * 52);
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 (tools/blendshape_oracle.py)"]
fn the_registered_path_refuses_what_the_lens_does_not_hold() {
    use lance_graph_tflite::model::{Op, Options};
    use lance_graph_tflite::registered::{RegisteredF32, RegisteredRefusal};
    let reg = RegisteredF32::new().expect("lens declares");
    let mk = |b, inputs: Vec<i32>| Op {
        op: b,
        version: 1,
        inputs,
        outputs: vec![0],
        options: Options::None,
    };
    assert_eq!(
        reg.admit_site(&mk(Builtin::MaxPool2d, vec![0])),
        Err(RegisteredRefusal::Unregistered {
            builtin: Builtin::MaxPool2d
        })
    );
    assert_eq!(
        reg.admit_site(&mk(Builtin::Tanh, vec![0])),
        Err(RegisteredRefusal::Unregistered {
            builtin: Builtin::Tanh
        })
    );
    assert!(matches!(
        reg.admit_site(&mk(Builtin::Add, vec![0, 1, 2])),
        Err(RegisteredRefusal::ArityMismatch { found: 3, .. })
    ));
}

#[test]
#[ignore = "needs fixtures/blendshape_v2 incl. truth_67x52.f64 (tools/face_models_oracle.py blendshape)"]
fn improved_lane_passes_the_accuracy_gate_against_float64_truth() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    // The improved lane forwards every DEQUANTIZE of an FP16 constant at
    // prepare time: none of them runs.
    let p = Prepared::new(
        &model,
        common::cfg(lance_graph_tflite::kernels::Math::Improved),
    )
    .expect("prepare");
    assert_eq!(p.skipped_ops(), 49, "49 FP16 constants are forwarded");
    let x = f32s(&root().join("inputs_67x146x2.f32"));
    let litert = vec![f32s(&root().join("litert_67x52.f32"))];
    let truth = vec![common::f64s(&root().join("truth_67x52.f64"))];
    let rows = common::gate("blendshape_v2", &model, &[1, 146, 2], &x, &litert, &truth);
    for r in &rows {
        r.print();
        assert_eq!(
            r.parity_bit_exact,
            (67 * 52, 67 * 52),
            "parity lane is 3484/3484 bit-exact"
        );
        assert!(r.pass(), "accuracy gate");
    }
}
