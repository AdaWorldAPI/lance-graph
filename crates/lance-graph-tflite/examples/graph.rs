//! Print the main subgraph: per site, operator, input/output dtype, zero
//! point and shape, and which sites consume each output.
//!
//!   cargo run --release --example graph
use std::path::Path;

use lance_graph_tflite::model::decode;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/easyocr");
    let bytes = std::fs::read(root.join("recognizer.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let g = &model.subgraphs[0];
    let desc = |ti: i32| -> String {
        if ti < 0 {
            return "-".into();
        }
        let t = &g.tensors[ti as usize];
        let zp = t
            .quant
            .as_ref()
            .map(|q| format!("zp{}", q.zero_point[0]))
            .unwrap_or_default();
        let c = if model.constant(t).is_some() { "c" } else { "" };
        format!("t{ti}{c}:{:?}{zp}{:?}", t.dtype, t.shape)
    };
    for (oi, op) in g.ops.iter().enumerate() {
        let ins: Vec<String> = op.inputs.iter().map(|&i| desc(i)).collect();
        let outs: Vec<String> = op.outputs.iter().map(|&i| desc(i)).collect();
        let users: Vec<usize> = op
            .outputs
            .iter()
            .flat_map(|&t| {
                g.ops
                    .iter()
                    .enumerate()
                    .filter(move |(_, o)| o.inputs.contains(&t))
                    .map(|(j, _)| j)
            })
            .collect();
        println!(
            "{oi:>3} {:?} in[{}] out[{}] -> {users:?}",
            op.op,
            ins.join(" "),
            outs.join(" ")
        );
    }
}
