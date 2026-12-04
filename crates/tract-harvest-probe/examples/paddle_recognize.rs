//! Run the PaddleOCR line recognizer through the polyfill on many lines.
//!
//!   cargo run --release --example paddle_recognize -- <jobs.tsv>
//!
//! `jobs.tsv` has one line per image: `stem<TAB>model.onnx<TAB>input.f32<TAB>width<TAB>out.f32`.
//! The model must be pinned to `[1, 3, 48, width]` (`tools/three_lanes.py`
//! writes one per width). Each job's logits are written to `out.f32`; the
//! decoding and the ORT comparison happen in the driver.

use std::collections::HashMap;

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use prost::Message;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions, Plan};
use tract_harvest_probe::registry::{registry, Registry};
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;
use tract_onnx::pb;
use tract_onnx::prelude::*;

fn io_names(bytes: &[u8]) -> (String, String) {
    let m = pb::ModelProto::decode(bytes).expect("onnx");
    let g = m.graph.expect("graph");
    let inits: std::collections::HashSet<&str> =
        g.initializer.iter().map(|t| t.name.as_str()).collect();
    let input = g
        .input
        .iter()
        .find(|i| !inits.contains(i.name.as_str()))
        .expect("input")
        .name
        .clone();
    (input, g.output[0].name.clone())
}

struct Compiled<'r> {
    store: FrameStore,
    plan: Plan<'r>,
    input: String,
    output: String,
}

fn compile<'r>(bytes: &[u8], width: usize, reg: &'r Registry) -> Compiled<'r> {
    let src = SourceInventory::from_bytes(bytes).expect("source");
    let facts = tract_facts(bytes, &[(0, DatumType::F32, vec![1, 3, 48, width])]).expect("facts");
    let g = OnnxGraph::build(&src, &facts).expect("graph");
    let store = FrameStore::new(revisions(&src, reg, &g));
    let plan = resolve(&src, g, reg, &store).unwrap_or_else(|e| panic!("refusal: {e:?}"));
    let (input, output) = io_names(bytes);
    Compiled {
        store,
        plan,
        input,
        output,
    }
}

fn main() {
    let jobs =
        std::fs::read_to_string(std::env::args().nth(1).expect("jobs.tsv")).expect("read jobs");
    let reg = registry();
    let mut models: HashMap<String, (Vec<u8>, usize)> = HashMap::new();
    let mut compiled: HashMap<String, Compiled> = HashMap::new();
    for line in jobs.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        let [_, model, _, width, _] = f[..] else {
            panic!("bad job line {line:?}")
        };
        let width: usize = width.parse().expect("width");
        models
            .entry(model.to_string())
            .or_insert_with(|| (std::fs::read(model).expect("model"), width));
    }
    for (path, (bytes, width)) in &models {
        compiled.insert(path.clone(), compile(bytes, *width, &reg));
    }
    for line in jobs.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        let [stem, model, input, width, out] = f[..] else {
            unreachable!()
        };
        let width: usize = width.parse().expect("width");
        let c = &compiled[model];
        let raw = std::fs::read(input).expect("input.f32");
        let x: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 3, 48, width]), x).expect("shape");
        let res = c
            .plan
            .run(&c.store, &[(c.input.as_str(), Value::F32(x))])
            .expect("run");
        let Value::F32(y) = &res[&c.output] else {
            panic!("{stem}: non-f32 output")
        };
        let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).expect("write logits");
        println!("{stem}\t{:?}", y.shape());
    }
}
