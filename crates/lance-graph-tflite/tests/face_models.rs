//! MediaPipe face detector (`b4578f35…`, 128x128x3) and FaceMesh V2
//! landmarks (`c7d54204…`, 256x256x3) from the face_landmarker float16/1
//! bundle: decode and run every operator site, bit-exact parity lane against
//! LiteRT `BUILTIN_REF`, and the accuracy gate against a float64 evaluation of
//! the same graph (independent numpy oracle, `tools/face_models_oracle.py`).
//!
//! ```text
//! python3 -I tools/face_models_oracle.py detector  <face_detector.tflite> fixtures/face_detector
//! python3 -I tools/face_models_oracle.py landmarks <face_landmarks_detector.tflite> fixtures/face_landmarks
//! cargo test --release --test face_models -- --ignored --nocapture
//! ```

mod common;

use std::path::{Path, PathBuf};

use common::{f32s, f64s, gate};
use lance_graph_tflite::model::{decode, Builtin};

fn root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name)
}

struct Fx {
    bytes: Vec<u8>,
    inputs: Vec<f32>,
    litert: Vec<Vec<f32>>,
    truth: Vec<Vec<f64>>,
}

fn load(name: &str) -> Fx {
    let r = root(name);
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(r.join("meta.json")).expect("meta.json"))
            .expect("json");
    let n = meta["outputs"].as_array().expect("outputs").len();
    Fx {
        bytes: std::fs::read(r.join("model.tflite")).expect("model"),
        inputs: f32s(&r.join("inputs.f32")),
        litert: (0..n)
            .map(|j| f32s(&r.join(format!("litert_o{j}.f32"))))
            .collect(),
        truth: (0..n)
            .map(|j| f64s(&r.join(format!("truth_o{j}.f64"))))
            .collect(),
    }
}

fn run(name: &str, ops: usize, in_shape: [usize; 4], exact_ops: &[Builtin]) {
    let fx = load(name);
    let model = decode(&fx.bytes).expect("every site decodes");
    assert_eq!(model.subgraphs[0].ops.len(), ops);
    for b in exact_ops {
        assert!(
            model.subgraphs[0].ops.iter().any(|o| o.op == *b),
            "{b:?} present"
        );
    }
    let rows = gate(name, &model, &in_shape, &fx.inputs, &fx.litert, &fx.truth);
    let mut failed = Vec::new();
    for r in &rows {
        r.print();
        // The parity lane is the LiteRT kernels bit for bit.
        assert_eq!(
            r.parity_bit_exact.0, r.parity_bit_exact.1,
            "{}: parity lane differs from LiteRT BUILTIN_REF",
            r.name
        );
        if !r.pass() {
            failed.push(r.name.clone());
        }
    }
    assert!(failed.is_empty(), "accuracy gate failed for {failed:?}");
}

#[test]
#[ignore = "needs fixtures/face_detector (tools/face_models_oracle.py)"]
fn face_detector_decodes_runs_and_passes_the_accuracy_gate() {
    run(
        "face_detector",
        164,
        [1, 128, 128, 3],
        &[
            Builtin::Relu,
            Builtin::DepthwiseConv2d,
            Builtin::Pad,
            Builtin::MaxPool2d,
        ],
    );
}

#[test]
#[ignore = "needs fixtures/face_landmarks (tools/face_models_oracle.py)"]
fn face_landmarks_decodes_runs_and_passes_the_accuracy_gate() {
    run(
        "face_landmarks",
        471,
        [1, 256, 256, 3],
        &[Builtin::Prelu, Builtin::DepthwiseConv2d, Builtin::Pad],
    );
}
