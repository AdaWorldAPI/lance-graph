//! Loading the oracle dumps written by `tools/oracle.py`.

use std::path::Path;

use crate::certify::Stratum;
use crate::value::{Data, Value};

/// Load one stratum: `index.json` plus `<tensor index>.bin` per tensor.
/// Returns the reference text and the tensors indexed by main-graph index.
///
/// # Panics
/// On a missing or malformed dump (lab fixture loader).
#[must_use]
pub fn load_stratum(dir: &Path, tensors: usize) -> (String, Stratum) {
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("index.json")).expect("index.json"))
            .expect("json");
    let text = index["text"].as_str().expect("text").to_string();
    let mut out = vec![None; tensors];
    for t in index["tensors"].as_array().expect("tensors") {
        let i = t["index"].as_u64().expect("index") as usize;
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|d| d.as_u64().expect("dim") as usize)
            .collect();
        let bytes = std::fs::read(dir.join(format!("{i}.bin"))).expect("tensor bytes");
        let le4 = |c: &[u8; 4]| u32::from_le_bytes(*c);
        let data = match t["dtype"].as_str().expect("dtype") {
            "float32" => Data::F32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(le4(c)))
                    .collect(),
            ),
            "int32" => Data::I32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| le4(c) as i32)
                    .collect(),
            ),
            "float16" => Data::F16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
            "int8" => Data::I8(bytes.iter().map(|&b| b as i8).collect()),
            "uint8" => Data::U8(bytes),
            "bool" => Data::Bool(bytes.iter().map(|&b| b != 0).collect()),
            d => panic!("dtype {d}"),
        };
        out[i] = Some(Value { shape, data });
    }
    (text, Stratum { tensors: out })
}

/// The stratum directories under `root` (each holds an `index.json`), sorted.
#[must_use]
pub fn strata_dirs(root: &Path) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .map(|r| {
            r.filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.join("index.json").is_file())
                .collect()
        })
        .unwrap_or_default();
    dirs.sort();
    dirs
}
