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

/// The first field of registry version 12 (later versions only append fields).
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
        // Here ONNX Runtime is that far from the exact value.
        let off = match name.split(' ').next() {
            _ if name == "Gelu tanh" => 1.5e-6,
            Some("Swish") => 1.5e-6,
            Some("GroupQueryAttention" | "MultiHeadAttention") => 5e-7,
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
    // Every field since version 12 took part.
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
    // Plus two: DynamicQuantizeLinear ranges whose scale is 0 or infinite in f32.
    // Plus one: MatMulInteger with a vector.
    // Minus nine that opset 19 and newer now cover, plus seven it does not.
    // Plus two: QLinearMatMul with parameters of another shape.
    // Plus three: Gather outside the axis (twice) and a mean of no elements.
    // Minus the four with auto_pad, plus two paddings that contradict ONNX or itself.
    // Plus one: a convolution over four spatial axes.
    // Plus seventeen: what the contributed operators do not take.
    assert_eq!(cases.len(), 110);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        match run(&model(case), &case["inputs"]) {
            Ok(r) => panic!("{name}: field {} ran", r.field),
            Err(e) => eprintln!("{name}: {e:?}"),
        }
    }
}

/// A newer opset number changes nothing for a model that uses nothing new:
/// Tract's front end still reads it and the same field gives the same bits.
/// That ONNX means the same by it is `tools/check_newer_opsets.py`.
#[test]
fn every_operator_gives_the_same_at_newer_opsets() {
    use prost::Message;
    use tract_onnx::pb::ModelProto;
    let mut bad = vec![];
    let (mut same, mut invalid) = (0, 0);
    for case in manifest().iter().filter(|c| c["oracle"] != "refused") {
        let name = case["name"].as_str().unwrap();
        let base = run(&model(case), &case["inputs"]).unwrap();
        let mut m = ModelProto::decode(&*model(case)).unwrap();
        // Shapes and types in the file came from the older version.
        let made = m.opset_import[0].version;
        // From 18 on a reduction takes its axes as an input only.
        let node = &m.graph.as_ref().unwrap().node[0];
        let old = node.op_type.starts_with("Reduce")
            && node.op_type != "ReduceSum"
            && node.attribute.iter().any(|a| a.name == "axes");
        let ends = match node.op_type.as_str() {
            "DFT" => 19,
            "Scatter" => 10,
            _ => 28,
        };
        // The versions at which most operators were registered again.
        for opset in [18, 19, 21, 23, 25, 28].into_iter().filter(|&v| v > made) {
            m.opset_import[0].version = opset;
            match run(&m.encode_to_vec(), &case["inputs"]) {
                Err(Refusal::Frontend(_)) if old => invalid += 1,
                Ok(r)
                    if opset <= ends
                        && !old
                        && r.field == base.field
                        && same_bits(&r.out, &base.out) =>
                {
                    same += 1
                }
                Ok(r) => bad.push(format!("{name} at {opset}: field {}", r.field)),
                Err(Refusal::Opset { .. }) if opset > ends => {}
                Err(e) => bad.push(format!("{name} at {opset}: {e:?}")),
            }
        }
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
    assert!(same > 2500 && invalid > 0, "{same} same, {invalid} invalid");
}

fn same_bits(a: &[(String, Value)], b: &[(String, Value)]) -> bool {
    // A plan gives its outputs in no fixed order.
    let named = |n: &str| b.iter().find(|(m, _)| m == n).map(|(_, v)| v);
    a.len() == b.len()
        && a.iter().all(|(n, x)| match (x, named(n)) {
            (Value::F32(x), Some(Value::F32(y))) => {
                x.shape() == y.shape() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (x, y) => Some(x) == y,
        })
}

/// The integer convolutions run without knowing the spatial size in advance.
#[test]
fn an_integer_convolution_takes_a_size_known_only_at_run_time() {
    use prost::Message;
    use tract_onnx::pb::{tensor_shape_proto::dimension, type_proto, ModelProto};
    let cases = manifest();
    for name in [
        "ConvInteger 1-D zero points",
        "ConvInteger 3-D zero points",
        "QLinearConv 1-D per channel, bias",
        "ConvInteger SAME_UPPER",
    ] {
        let case = cases.iter().find(|c| c["name"] == name).unwrap();
        let base = run(&model(case), &case["inputs"]).unwrap();
        let mut m = ModelProto::decode(&*model(case)).unwrap();
        let graph = m.graph.as_mut().unwrap();
        let input = graph.input[0].r#type.as_mut().unwrap();
        let Some(type_proto::Value::TensorType(t)) = &mut input.value else {
            panic!("{name}: no tensor type");
        };
        let last = t.shape.as_mut().unwrap().dim.last_mut().unwrap();
        last.value = Some(dimension::Value::DimParam("L".into()));
        // Shapes inferred from the fixed size.
        graph.value_info.clear();
        let out = graph.output[0].r#type.as_mut().unwrap();
        if let Some(type_proto::Value::TensorType(t)) = &mut out.value {
            t.shape = None;
        }
        let got =
            run(&m.encode_to_vec(), &case["inputs"]).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(same_bits(&got.out, &base.out), "{name}");
    }
}
