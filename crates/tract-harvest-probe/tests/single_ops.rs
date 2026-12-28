//! Every field of `cheap_ops` through `resolve` and `run`, one node at a time,
//! against ONNX Runtime (`tools/gen_single_ops.py`).

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value as Json;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions};
use tract_harvest_probe::registry::{registry, Numeric, Refusal};
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;

/// The first field of registry version 12 (version 13 only appends fields).
const FIRST: u16 = 82;

fn manifest() -> Vec<Json> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/ops/single.json");
    let v: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn value(v: &Json) -> Value {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let ints = || -> Vec<i64> {
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    };
    let arr = |vals: Vec<i64>| ArrayD::from_shape_vec(IxDyn(&shape), vals).unwrap();
    match v["type"].as_str().unwrap() {
        "f32" => Value::F32(arr(ints()).mapv(|v| f32::from_bits(v as u32))),
        "i64" => Value::I64(arr(ints())),
        "i32" => Value::I32(arr(ints()).mapv(|v| v as i32)),
        "u8" => Value::U8(arr(ints()).mapv(|v| v as u8)),
        "i8" => Value::I8(arr(ints()).mapv(|v| v as i8)),
        "u32" => Value::U32(arr(ints()).mapv(|v| v as u32)),
        "u64" => {
            // Decode straight to u64: values above i64::MAX have no i64 form.
            let vals: Vec<u64> = v["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap())
                .collect();
            Value::U64(ArrayD::from_shape_vec(IxDyn(&shape), vals).unwrap())
        }
        "bool" => {
            let x = arr(ints());
            let mut words = vec![0; x.len().div_ceil(64)];
            for (i, &v) in x.iter().enumerate() {
                words[i / 64] |= (v as u64) << (i % 64);
            }
            Value::Bool { shape, words }
        }
        t => panic!("type {t}"),
    }
}

#[test]
fn u64_fixture_values_above_i64_max_decode_without_signed_cast() {
    let raw = format!(
        "{{\"type\":\"u64\",\"shape\":[3],\"data\":[{}, {}, {}]}}",
        i64::MAX,
        (i64::MAX as u64) + 1,
        u64::MAX
    );
    let j: Json = serde_json::from_str(&raw).unwrap();
    match value(&j) {
        Value::U64(a) => assert_eq!(
            a.iter().copied().collect::<Vec<_>>(),
            vec![i64::MAX as u64, (i64::MAX as u64) + 1, u64::MAX]
        ),
        other => panic!("expected u64, got {other:?}"),
    }
    // The signed i64 path still accepts i64::MAX.
    let js: Json = serde_json::json!({"type": "i64", "shape": [1], "data": [i64::MAX]});
    assert_eq!(
        value(&js),
        Value::I64(ArrayD::from_elem(IxDyn(&[1]), i64::MAX))
    );
}

fn model(case: &Json) -> Vec<u8> {
    let hex = case["model"].as_str().unwrap();
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// What one field gave: its ordinal, its numeric class and the outputs.
struct Ran {
    field: u16,
    numeric: Numeric,
    out: Vec<(String, Value)>,
}

fn run(bytes: &[u8], inputs: &Json) -> Result<Ran, Refusal> {
    let src = SourceInventory::from_bytes(bytes).unwrap();
    let facts = tract_facts(bytes, &[]).map_err(|e| Refusal::Frontend(format!("{e:?}")))?;
    let g = OnnxGraph::build(&src, &facts)?;
    let reg = registry();
    let store = FrameStore::new(revisions(&src, &reg, &g));
    let p = resolve(&src, g, &reg, &store)?;
    let inputs: Vec<(&str, Value)> = inputs
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.as_str(), value(v)))
        .collect();
    let out = p.run(&store, &inputs)?;
    let step = p.steps.last().unwrap();
    Ok(Ran {
        field: step.key.ordinal,
        numeric: step.numeric,
        out: out
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    })
}

/// Units in the last place between two f32; NaN equals NaN.
fn ulps(a: f32, b: f32) -> u32 {
    let line = |v: f32| {
        let b = v.to_bits() as i32;
        if b < 0 {
            i32::MIN.wrapping_sub(b)
        } else {
            b
        }
    };
    if a.is_nan() && b.is_nan() {
        0
    } else if a.is_nan() != b.is_nan() {
        u32::MAX
    } else {
        line(a).abs_diff(line(b))
    }
}

/// An `Exact` field gives ONNX Runtime's bits. A `Bounded` one is within 4 ULP
/// or 1.2e-7: near 0 ONNX Runtime returns 0 for results such as
/// `Elu(-1e-20)` or `Swish(-20)`, and `LogSoftmax` cancels.
#[test]
fn every_operator_matches_onnx_runtime() {
    let mut bad = vec![];
    let mut seen = vec![false; registry().regs.len()];
    for case in manifest().iter().filter(|c| c["oracle"] != "refused") {
        let name = case["name"].as_str().unwrap();
        let ran = match run(&model(case), &case["inputs"]) {
            Ok(r) => r,
            Err(e) => {
                bad.push(format!("{name}: {e:?}"));
                continue;
            }
        };
        seen[usize::from(ran.field)] = true;
        // Here ONNX Runtime is up to 1.5e-6 from the exact value.
        let coarse = name == "Gelu tanh" || name.starts_with("Swish");
        // Here -0.387 (scaled) and 0.5 (bias) cancel: 4 ULP of the 0.5.
        let cancels = name == "GroupNormalization opset 21 per channel";
        let off = match (coarse, cancels) {
            (true, _) => 1.5e-6,
            (_, true) => 2.4e-7,
            _ => 1.2e-7,
        };
        let close = |g: f32, w: f32| match ran.numeric {
            Numeric::Exact => ulps(g, w) == 0,
            Numeric::Bounded(_) => ulps(g, w) <= 4 || (g - w).abs() <= off,
        };
        for (k, want) in case["outputs"].as_object().unwrap() {
            let want = value(want);
            let got = &ran.out.iter().find(|(n, _)| n == k).unwrap().1;
            match (got, &want) {
                (Value::F32(g), Value::F32(w)) if g.shape() == w.shape() => {
                    let off = g.iter().zip(w).find(|(&g, &w)| !close(g, w));
                    bad.extend(off.map(|(g, w)| format!("{name}: {g:e} for {w:e}")));
                }
                (g, w) if g == w => {}
                _ => bad.push(
                    format!("{name}: {got:?} for {want:?}")
                        .chars()
                        .take(300)
                        .collect(),
                ),
            }
        }
    }
    // Every field of versions 12 and 13 took part.
    let fields = FIRST..registry().regs.len() as u16;
    let unseen: Vec<_> = fields.filter(|f| !seen[usize::from(*f)]).collect();
    for f in unseen {
        let r = &registry().regs[usize::from(f)];
        bad.push(format!("field {f}, {} {:?}: no case", r.op_type, r.dtype));
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

/// Valid ONNX the fields do not cover, by attribute, dtype, constant or value.
#[test]
fn what_is_not_covered_is_refused() {
    let all = manifest();
    let cases: Vec<_> = all.iter().filter(|c| c["oracle"] == "refused").collect();
    // 87 rather than 88: "LSTM missing Y_c output refused" was converted to
    // the positive case "LSTM Y and Y_h without Y_c" now that ONNX optional
    // output omission (["Y", "Y_h"]) is admitted per schema. No other refusal
    // was removed or relaxed (sequence_lens, layout, dtype etc. all remain).
    // Plus one: packed Attention whose KV heads do not divide the query heads.
    assert_eq!(cases.len(), 88);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        match run(&model(case), &case["inputs"]) {
            Ok(r) => panic!("{name}: field {} ran", r.field),
            Err(e) => eprintln!("{name}: {e:?}"),
        }
    }
}
