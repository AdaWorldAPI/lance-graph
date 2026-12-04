//! The PaddleOCR `latin_PP-OCRv5_mobile_rec` line recognizer (Apache-2.0),
//! converted to opset 13 with its input pinned to `[1, 3, 48, W]`, run as a
//! DR#3 graph through the registry and compared with ONNX Runtime. The data
//! is never committed; fetch it first, then run the ignored tests:
//!
//! ```text
//! python3 tools/fetch_paddle_rec.py <line-image.png>
//! cargo test --test paddle_rec -- --ignored --nocapture
//! ```
//!
//! `fixtures/paddle_rec/meta.json` carries the pinned width `W` and the number
//! of output time steps `T`; the shapes below are read from it, not assumed.
//! The output is `[1, T, C]`, with `C` read from the dictionary: index 0 is the
//! CTC blank, indices `1..=C-2` are the dictionary lines and `C-1` is a space.
//!
//! The tests are `#[ignore]` so a fresh clone reports them as not run instead
//! of passing on missing data.

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use prost::Message;
use serde_json::Value as Json;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions, Plan};
use tract_harvest_probe::registry::{registry, Numeric, Refusal, Registry};
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;
use tract_onnx::pb;
use tract_onnx::prelude::*;

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/paddle_rec");
const IGNORE: &str = "needs fixtures/paddle_rec: python3 tools/fetch_paddle_rec.py";

fn meta() -> Json {
    let s = std::fs::read_to_string(format!("{FIX}/meta.json"))
        .unwrap_or_else(|e| panic!("meta.json: {e} ({IGNORE})"));
    serde_json::from_str(&s).unwrap()
}

fn meta_usize(key: &str) -> usize {
    meta()[key]
        .as_u64()
        .unwrap_or_else(|| panic!("meta.json has no integer {key:?}")) as usize
}

fn input_shape() -> Vec<usize> {
    vec![1, 3, 48, meta_usize("width")]
}

fn read_f32(name: &str) -> Vec<f32> {
    let b =
        std::fs::read(format!("{FIX}/{name}")).unwrap_or_else(|e| panic!("{name}: {e} ({IGNORE})"));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn model_bytes() -> Vec<u8> {
    std::fs::read(format!("{FIX}/model.onnx"))
        .unwrap_or_else(|e| panic!("model.onnx: {e} ({IGNORE})"))
}

/// The graph's first real input and first output, by name.
fn io_names(bytes: &[u8]) -> (String, String) {
    let m = pb::ModelProto::decode(bytes).unwrap();
    let g = m.graph.unwrap();
    let inits: std::collections::HashSet<&str> =
        g.initializer.iter().map(|t| t.name.as_str()).collect();
    let input = g
        .input
        .iter()
        .find(|i| !inits.contains(i.name.as_str()))
        .expect("a graph input")
        .name
        .clone();
    (input, g.output[0].name.clone())
}

/// Distance in units in the last place between two finite f32 of either sign.
fn ulp(a: f32, b: f32) -> u32 {
    let key = |v: f32| {
        let i = v.to_bits() as i32;
        if i < 0 {
            i32::MIN.wrapping_sub(i)
        } else {
            i
        }
    };
    (i64::from(key(a)) - i64::from(key(b))).unsigned_abs() as u32
}

fn plan_of<'r>(bytes: &[u8], reg: &'r Registry) -> (FrameStore, Result<Plan<'r>, Refusal>) {
    let src = SourceInventory::from_bytes(bytes).unwrap();
    let facts = match tract_facts(bytes, &[(0, DatumType::F32, input_shape())]) {
        Ok(f) => f,
        Err(e) => {
            return (
                FrameStore::new(dr_math_binding_probe::FrameRevisions {
                    source: 0,
                    relation_map: 0,
                    coordinates: 0,
                }),
                Err(e),
            )
        }
    };
    let g = OnnxGraph::build(&src, &facts).unwrap();
    let store = FrameStore::new(revisions(&src, reg, &g));
    let p = resolve(&src, g, reg, &store);
    (store, p)
}

/// Run the plan on the fixture input and return its output values.
fn run_model(reg: &Registry) -> Vec<f32> {
    let bytes = model_bytes();
    let (store, p) = plan_of(&bytes, reg);
    let p = p.unwrap_or_else(|e| panic!("refusal: {e:?}"));
    let (input, output) = io_names(&bytes);
    let x = ArrayD::from_shape_vec(IxDyn(&input_shape()), read_f32("input.f32")).unwrap();
    let out = p.run(&store, &[(input.as_str(), Value::F32(x))]).unwrap();
    match &out[&output] {
        Value::F32(a) => a.iter().copied().collect(),
        other => panic!("{output}: {other:?}"),
    }
}

/// Every node of the model binds to a registered signature and its WHEN is
/// TRUE; nothing is refused.
#[test]
#[ignore = "needs fixtures/paddle_rec: python3 tools/fetch_paddle_rec.py"]
fn paddle_rec_resolves_every_node() {
    let reg = registry();
    let bytes = model_bytes();
    let (_store, p) = plan_of(&bytes, &reg);
    match p {
        Ok(p) => {
            let bounded = p
                .steps
                .iter()
                .filter(|s| matches!(s.numeric, Numeric::Bounded(_)))
                .count();
            eprintln!(
                "resolved: {} steps ({bounded} Bounded), {} folded",
                p.steps.len(),
                p.folded.len()
            );
            assert!(!p.steps.is_empty());
        }
        Err(e) => panic!("refusal: {e:?}"),
    }
}

/// The logits against ONNX Runtime with graph optimisation disabled: the
/// exact count and the largest ULP gap are reported, and the gate is a
/// maximum absolute difference of 1e-4 with the same argmax at every step.
#[test]
#[ignore = "needs fixtures/paddle_rec: python3 tools/fetch_paddle_rec.py"]
fn paddle_rec_logits_against_ort() {
    let reg = registry();
    let ours = run_model(&reg);
    let ort = read_f32("ort_out.f32");
    let steps = meta_usize("steps");
    assert_eq!(ours.len(), ort.len(), "output element count");
    assert_eq!(ort.len() % steps, 0, "output is [1, {steps}, C]");
    let classes = ort.len() / steps;
    // `f32::max` and the `>` in argmax both skip NaN, so a NaN in a losing
    // class would otherwise pass both gates.
    assert_finite("ours", &ours);
    assert_finite("ORT", &ort);
    let exact = ours
        .iter()
        .zip(&ort)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let max_ulp = ours
        .iter()
        .zip(&ort)
        .map(|(a, b)| ulp(*a, *b))
        .max()
        .unwrap_or(0);
    let max_abs = ours
        .iter()
        .zip(&ort)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |best, (i, &v)| if v > best.1 { (i, v) } else { best },
            )
            .0
    };
    let same = ours
        .chunks_exact(classes)
        .zip(ort.chunks_exact(classes))
        .filter(|(a, b)| argmax(a) == argmax(b))
        .count();
    eprintln!(
        "logits vs ORT: {exact}/{} exact, max {max_ulp} ulp",
        ours.len()
    );
    eprintln!("logits vs ORT: max abs difference {max_abs:e}");
    eprintln!("argmax equal at {same}/{steps} time steps");
    assert!(max_abs <= 1e-4, "max abs difference {max_abs:e}");
    assert_eq!(same, steps, "argmax differs at {} steps", steps - same);
}

fn assert_finite(name: &str, values: &[f32]) {
    if let Some(i) = values.iter().position(|v| !v.is_finite()) {
        panic!("{name} output[{i}] is {} (not finite)", values[i]);
    }
}

#[test]
fn assert_finite_rejects_a_nan_in_a_losing_class() {
    assert_finite("ok", &[0.1, 0.2, 0.8]);
    let caught = std::panic::catch_unwind(|| assert_finite("bad", &[0.1, f32::NAN, 0.8]));
    assert!(caught.is_err(), "a NaN must fail the gate");
    let caught = std::panic::catch_unwind(|| assert_finite("bad", &[0.1, f32::INFINITY]));
    assert!(caught.is_err(), "an infinity must fail the gate");
}

/// Greedy CTC: argmax per step, collapse repeats, drop the blank (index 0).
/// Index `i` in `1..=C-2` is dictionary line `i - 1`; index `C-1` is a space.
fn greedy_ctc(logits: &[f32], steps: usize, dict: &[String]) -> String {
    let classes = logits.len() / steps;
    assert_eq!(
        classes,
        dict.len() + 2,
        "classes = blank + dictionary + space"
    );
    let mut text = String::new();
    let mut prev = 0usize;
    for row in logits.chunks_exact(classes) {
        let best = row
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |b, (i, &v)| if v > b.1 { (i, v) } else { b },
            )
            .0;
        if best != prev && best != 0 {
            if best == classes - 1 {
                text.push(' ');
            } else {
                text.push_str(&dict[best - 1]);
            }
        }
        prev = best;
    }
    text
}

fn dictionary() -> Vec<String> {
    let s = std::fs::read_to_string(format!("{FIX}/dict.txt"))
        .unwrap_or_else(|e| panic!("dict.txt: {e} ({IGNORE})"));
    let mut lines: Vec<String> = s
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines
}

/// The text our logits decode to equals the text ONNX Runtime's decode to.
#[test]
#[ignore = "needs fixtures/paddle_rec: python3 tools/fetch_paddle_rec.py"]
fn paddle_rec_greedy_ctc_text_matches_ort() {
    let reg = registry();
    let ours = run_model(&reg);
    let dict = dictionary();
    let text = greedy_ctc(&ours, meta_usize("steps"), &dict);
    let expected = std::fs::read_to_string(format!("{FIX}/expected.txt"))
        .unwrap_or_else(|e| panic!("expected.txt: {e} ({IGNORE})"));
    let expected = expected.strip_suffix('\n').unwrap_or(&expected);
    eprintln!("ours:     {text:?}");
    eprintln!("ORT:      {expected:?}");
    assert!(!expected.is_empty(), "the oracle read some text");
    assert_eq!(text, expected);
}
