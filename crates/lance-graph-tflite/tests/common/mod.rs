//! Shared helpers for the float-graph fixture tests: reading the oracle dumps
//! and the accuracy gate against the float64 ground truth.
#![allow(dead_code)]

use std::path::Path;

use lance_graph_tflite::exec::{Prepared, Reference};
use lance_graph_tflite::kernels::{Config, Math, Rounding};
use lance_graph_tflite::model::Model;
use lance_graph_tflite::value::{Data, Value};

pub fn f32s(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub fn f64s(p: &Path) -> Vec<f64> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

pub const LANES: [(&str, Math); 3] = [
    ("parity", Math::LiteRtParity),
    ("improved", Math::Improved),
    ("improved-seqsum", Math::ImprovedSequentialSum),
];

pub fn cfg(math: Math) -> Config {
    Config {
        rounding: Rounding::Double,
        math,
    }
}

/// Max and mean absolute error of `ours` against `truth` (float64).
pub fn abs_err(ours: &[f32], truth: &[f64]) -> (f64, f64) {
    assert_eq!(ours.len(), truth.len());
    let mut max = 0f64;
    let mut sum = 0f64;
    for (&a, &t) in ours.iter().zip(truth) {
        let e = (f64::from(a) - t).abs();
        max = max.max(e);
        sum += e;
    }
    (max, sum / ours.len() as f64)
}

/// Run `model` on every input row; returns, per output tensor, the
/// concatenated f32 outputs of all rows.
pub fn run_all(model: &Model<'_>, math: Math, in_shape: &[usize], inputs: &[f32]) -> Vec<Vec<f32>> {
    let p = Prepared::new(model, cfg(math)).expect("prepare");
    let row: usize = in_shape.iter().product();
    let mut outs: Vec<Vec<f32>> = Vec::new();
    for x in inputs.chunks(row) {
        let v = Value {
            shape: in_shape.to_vec(),
            data: Data::F32(x.to_vec()),
        };
        let o = p.infer(vec![v], &mut Reference).expect("infer");
        if outs.is_empty() {
            outs = vec![Vec::new(); o.len()];
        }
        for (acc, o) in outs.iter_mut().zip(&o) {
            acc.extend_from_slice(o.f32().expect("f32 output"));
        }
    }
    outs
}

/// One gate row: `(max, mean)` per lane for LiteRT, parity and improved.
pub struct GateRow {
    pub name: String,
    pub litert: (f64, f64),
    pub parity: (f64, f64),
    pub improved: (f64, f64),
    pub seqsum: (f64, f64),
    pub parity_bit_exact: (usize, usize),
}

impl GateRow {
    pub fn pass(&self) -> bool {
        self.improved.0 <= self.litert.0 && self.improved.1 < self.litert.1
    }

    pub fn print(&self) {
        println!(
            "{:<14} LiteRT max {:.3e} mean {:.3e} | parity max {:.3e} mean {:.3e} ({}/{} bit-exact) | improved max {:.3e} mean {:.3e} | seqsum max {:.3e} mean {:.3e} | gate {}",
            self.name,
            self.litert.0,
            self.litert.1,
            self.parity.0,
            self.parity.1,
            self.parity_bit_exact.0,
            self.parity_bit_exact.1,
            self.improved.0,
            self.improved.1,
            self.seqsum.0,
            self.seqsum.1,
            if self.pass() { "PASS" } else { "FAIL" },
        );
    }
}

pub fn gate(
    name: &str,
    model: &Model<'_>,
    in_shape: &[usize],
    inputs: &[f32],
    litert: &[Vec<f32>],
    truth: &[Vec<f64>],
) -> Vec<GateRow> {
    let by = |m| run_all(model, m, in_shape, inputs);
    let (parity, improved, seq) = (
        by(Math::LiteRtParity),
        by(Math::Improved),
        by(Math::ImprovedSequentialSum),
    );
    (0..truth.len())
        .map(|j| GateRow {
            name: format!("{name}/o{j}"),
            litert: abs_err(&litert[j], &truth[j]),
            parity: abs_err(&parity[j], &truth[j]),
            improved: abs_err(&improved[j], &truth[j]),
            seqsum: abs_err(&seq[j], &truth[j]),
            parity_bit_exact: (
                parity[j]
                    .iter()
                    .zip(&litert[j])
                    .filter(|(a, b)| a.to_bits() == b.to_bits())
                    .count(),
                litert[j].len(),
            ),
        })
        .collect()
}
