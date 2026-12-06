//! Activation retrieval as a read-only consumer of resident Codec9 buffers.
//!
//! The recognizer runs on the resident plan; afterwards this program reads,
//! in place, the resident CNN feature tensor that feeds the BiLSTMs
//! (`[columns, 1, 256]`, the RESHAPE output before the first DEQUANTIZE). A
//! column is a key of 256 Codec9 lanes, loaded as four `Pm` blocks and scored
//! with `ndarray`'s exact `PmMac` dot. Nothing is decoded, copied into a new
//! representation, centred, or mapped to TurboVec9 centroid IDs: the lanes
//! are `q − zp`, the value the quantization contract defines.
//!
//! The question: for each column of one line, does its nearest column among
//! the other lines (cosine over the lanes) carry the same class the
//! recognizer itself assigned (argmax of the model output for that column)?
//! Reported against the chance agreement of the two class distributions.
//!
//!   cargo run --release --example retrieve_resident
//!
//! Needs `fixtures/easyocr` (tools/oracle.py).

use std::path::Path;
use std::time::Instant;

use lance_graph_tflite::certify::{graph_output, run_plan_counted};
use lance_graph_tflite::exec::Prepared;
use lance_graph_tflite::fixtures::{load_stratum, strata_dirs};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::lanes::Lane;
use lance_graph_tflite::model::{decode, Builtin};
use lance_graph_tflite::resident::Resident9;
use lance_graph_tflite::value::Data;
use ndarray::hpc::abakus::pm::{Pm, PmMac};

/// One column: its four 64-lane blocks and its squared norm.
struct Key {
    blocks: [Pm; 4],
    norm2: i64,
    class: usize,
    line: usize,
}

fn dot(a: &[Pm; 4], b: &[Pm; 4]) -> i64 {
    PmMac::new(1.0).fold(a, b).finish().total().unwrap_or(0)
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
    let g = &model.subgraphs[0];
    // The feature tensor: the RESHAPE whose output a DEQUANTIZE reads first.
    let feat = g
        .ops
        .iter()
        .find(|o| {
            o.op == Builtin::Reshape
                && g.ops
                    .iter()
                    .any(|c| c.op == Builtin::Dequantize && c.inputs[0] == o.outputs[0])
        })
        .map(|o| o.outputs[0] as usize)
        .expect("feature tensor");
    let plan: Vec<Lane> = g
        .ops
        .iter()
        .enumerate()
        .map(|(oi, o)| match o.op {
            Builtin::FullyConnected => Lane::ResidentSingle,
            Builtin::Quantize if oi > 0 => Lane::ResidentDouble,
            Builtin::Conv2d
            | Builtin::MaxPool2d
            | Builtin::AveragePool2d
            | Builtin::Transpose
            | Builtin::Reshape
            | Builtin::Dequantize => Lane::ResidentDouble,
            _ => Lane::Double,
        })
        .collect();
    let out = graph_output(&p);
    let dirs = strata_dirs(&root);
    // Leave-one-line-out needs another line to search: with one stratum
    // every candidate is skipped and there is no nearest neighbour.
    assert!(
        dirs.len() >= 2,
        "retrieval needs at least two strata; found {}",
        dirs.len()
    );
    let mut keys: Vec<Key> = Vec::new();
    let mut classes = 0;
    for (line, d) in dirs.iter().enumerate() {
        let s = load_stratum(d, g.tensors.len()).1;
        let x = s.tensors[g.inputs[0] as usize].clone().unwrap();
        let (vals, _) = run_plan_counted(&p, &plan, x).expect("resident run");
        let fv = vals[feat].as_ref().unwrap();
        let Data::C9(r) = &fv.data else {
            panic!("the feature tensor is not resident")
        };
        let ov = vals[out].as_ref().unwrap();
        let logits = ov.u8().expect("u8 output");
        let width = *ov.shape.last().unwrap();
        classes = width;
        let cols = fv.shape[0];
        let dim = r.len() / cols;
        assert_eq!(dim, 256, "a column is 256 lanes");
        for c in 0..cols {
            let blocks: [Pm; 4] = core::array::from_fn(|k| r.pm(c * dim + 64 * k, 64));
            let row = &logits[c * width..(c + 1) * width];
            let class = (0..width)
                .max_by_key(|&k| (row[k], std::cmp::Reverse(k)))
                .unwrap();
            keys.push(Key {
                norm2: dot(&blocks, &blocks),
                blocks,
                class,
                line,
            });
        }
        // The dot is exact: check one column against the lane values.
        let want: i64 = (0..dim).map(|i| i64::from(lane_value(r, i)).pow(2)).sum();
        assert_eq!(keys[keys.len() - cols].norm2, want, "PmMac dot is exact");
    }
    let lines = dirs.len();
    // Leave one line out: the nearest column in any other line.
    let start = Instant::now();
    let mut dots = 0u64;
    let (mut hit, mut n, mut hit_nd, mut n_nd) = (0u64, 0u64, 0u64, 0u64);
    let mut hist = vec![0u64; classes];
    keys.iter().for_each(|k| hist[k.class] += 1);
    let dominant = (0..classes).max_by_key(|&c| hist[c]).unwrap();
    let (mut chance, mut chance_nd) = (0f64, 0f64);
    for a in &keys {
        let mut best = (f64::NEG_INFINITY, usize::MAX);
        let mut other = vec![0u64; classes];
        for (j, b) in keys.iter().enumerate() {
            if b.line == a.line {
                continue;
            }
            other[b.class] += 1;
            let den = ((a.norm2 as f64) * (b.norm2 as f64)).sqrt();
            let cos = if den > 0.0 {
                dot(&a.blocks, &b.blocks) as f64 / den
            } else {
                0.0
            };
            dots += 1;
            if cos > best.0 {
                best = (cos, j);
            }
        }
        let total: u64 = other.iter().sum();
        chance += other[a.class] as f64 / total as f64;
        let same = keys[best.1].class == a.class;
        hit += u64::from(same);
        n += 1;
        if a.class != dominant {
            hit_nd += u64::from(same);
            n_nd += 1;
            chance_nd += other[a.class] as f64 / total as f64;
        }
    }
    let ns_per_dot = start.elapsed().as_nanos() as f64 / dots as f64;
    println!("lines {lines}, columns {}, classes {classes}", keys.len());
    println!(
        "dominant class {dominant}: {} of {} columns ({:.1} %)",
        hist[dominant],
        keys.len(),
        100.0 * hist[dominant] as f64 / keys.len() as f64
    );
    println!(
        "nearest column in another line has the same class: {hit}/{n} ({:.1} %); chance {:.1} %",
        100.0 * hit as f64 / n as f64,
        100.0 * chance / n as f64
    );
    println!(
        "  columns not of the dominant class: {hit_nd}/{n_nd} ({:.1} %); chance {:.1} %",
        100.0 * hit_nd as f64 / n_nd.max(1) as f64,
        100.0 * chance_nd / n_nd.max(1) as f64
    );
    println!("{dots} exact 256-lane dots, {ns_per_dot:.1} ns per dot including the cosine");
}

fn lane_value(r: &Resident9, i: usize) -> i32 {
    r.value(i).expect("a computed lane is touched")
}
