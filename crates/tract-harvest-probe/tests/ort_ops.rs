//! Whole layers through `resolve` and `run`, against ONNX Runtime's outputs
//! (`tools/gen_ops.py`). The folds are compared with the single nodes in
//! `row_fold.rs`; this is for a mistake both would share.

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value as Json;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions};
use tract_harvest_probe::registry::registry;
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/ops");

fn tensor(v: &Json) -> ArrayD<f32> {
    let ints = |k: &str| -> Vec<u64> {
        let v = v[k].as_array().unwrap();
        v.iter().map(|x| x.as_u64().unwrap()).collect()
    };
    let shape: Vec<usize> = ints("shape").iter().map(|&d| d as usize).collect();
    let data = ints("bits")
        .iter()
        .map(|&b| f32::from_bits(b as u32))
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).unwrap()
}

/// Nodes per fold, and the largest difference to ONNX Runtime relative to the
/// largest output.
fn run(name: &str) -> (Vec<usize>, f32) {
    let manifest = std::fs::read_to_string(format!("{DIR}/ort.json")).unwrap();
    let case = &serde_json::from_str::<Json>(&manifest).unwrap()["cases"][name];
    let bytes = std::fs::read(format!("{DIR}/{name}.onnx")).unwrap();
    let src = SourceInventory::from_bytes(&bytes).unwrap();
    let g = OnnxGraph::build(&src, &tract_facts(&bytes, &[]).unwrap()).unwrap();
    let reg = registry();
    let store = FrameStore::new(revisions(&src, &reg, &g));
    let p = resolve(&src, g, &reg, &store).unwrap();
    let inputs: Vec<(&str, Value)> = case["inputs"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.as_str(), Value::F32(tensor(v))))
        .collect();
    let out = p.run(&store, &inputs).unwrap();
    let Value::F32(got) = &out["y"] else {
        panic!("y is not f32")
    };
    let want = tensor(&case["y"]);
    assert_eq!(got.shape(), want.shape(), "{name}");
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let off = got
        .iter()
        .zip(&want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{name}: largest difference {off:e} of {size}");
    let folds = p.row_folds.iter().map(|f| f.nodes().count()).collect();
    (folds, off / size)
}

/// The pins are about twice what was measured; ONNX Runtime rounds at every
/// f32 step of a sum, so it is not exact either.
#[test]
fn layers_match_onnx_runtime() {
    for (name, folds, pin) in [
        ("layer_norm", vec![9], 2.5e-7),
        ("layer_norm_18", vec![9], 1e-7),
        ("gelu", vec![5], 1.6e-7),
        ("gemm", vec![], 1.7e-7),
        ("gemm_all", vec![], 4e-8),
        ("einsum_attention", vec![], 2.1e-7),
        ("einsum_ellipsis", vec![], 1.4e-7),
        ("einsum_diagonal", vec![], 1e-7),
        ("einsum_three", vec![], 1.1e-7),
    ] {
        let (got, off) = run(name);
        assert_eq!(got, folds, "{name}");
        assert!(off <= pin, "{name}: {off:e}");
    }
}
