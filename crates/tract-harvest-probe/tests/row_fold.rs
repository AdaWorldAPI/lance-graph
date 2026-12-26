//! Row folds against the same plan run node by node, bit for bit.

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use prost::Message;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions, Plan};
use tract_harvest_probe::registry::registry;
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;
use tract_onnx::pb;

const F32: i32 = pb::tensor_proto::DataType::Float as i32;

fn value_info(name: &str, shape: &[usize]) -> pb::ValueInfoProto {
    use pb::tensor_shape_proto::{dimension::Value as D, Dimension};
    let dim = shape
        .iter()
        .map(|&d| Dimension {
            denotation: String::new(),
            value: Some(D::DimValue(d as i64)),
        })
        .collect();
    pb::ValueInfoProto {
        name: name.into(),
        r#type: Some(pb::TypeProto {
            denotation: String::new(),
            value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor {
                elem_type: F32,
                shape: Some(pb::TensorShapeProto { dim }),
            })),
        }),
        doc_string: String::new(),
    }
}

/// `"Op a b -> c"`; a `ReduceMean` averages over axis -1.
fn node(line: &str) -> pb::NodeProto {
    let (lhs, out) = line.split_once(" -> ").unwrap();
    let mut w = lhs.split(' ').map(String::from);
    let op_type = w.next().unwrap();
    let attribute = if op_type == "ReduceMean" || op_type == "Softmax" {
        let mut a = pb::AttributeProto {
            name: "axis".into(),
            i: -1,
            r#type: pb::attribute_proto::AttributeType::Int as i32,
            ..Default::default()
        };
        if op_type == "ReduceMean" {
            a.name = "axes".into();
            a.ints = vec![-1];
            a.r#type = pb::attribute_proto::AttributeType::Ints as i32;
        }
        vec![a]
    } else {
        vec![]
    };
    pb::NodeProto {
        name: format!("n_{out}"),
        op_type,
        input: w.collect(),
        output: vec![out.into()],
        attribute,
        ..Default::default()
    }
}

/// Full mantissas over several binades, with a few zeros of both signs.
fn data(shape: &[usize], seed: u64) -> ArrayD<f32> {
    let mut s = seed;
    ArrayD::from_shape_simple_fn(IxDyn(shape), || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        match s >> 59 {
            0 => 0.0,
            1 => -0.0,
            _ => ((s >> 32) as u32 as f32 / 1e9 - 2.1) * 1.7,
        }
    })
}

struct Case {
    inputs: Vec<(&'static str, Vec<usize>)>,
    weights: Vec<(&'static str, Vec<usize>, Option<f32>)>,
    nodes: &'static str,
    outputs: Vec<&'static str>,
}

/// Run both ways, compare every output, return the fold sizes.
fn check(c: &Case) -> Vec<usize> {
    let model = pb::ModelProto {
        ir_version: 8,
        opset_import: vec![pb::OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(pb::GraphProto {
            name: "g".into(),
            node: c.nodes.trim().lines().map(|l| node(l.trim())).collect(),
            input: c.inputs.iter().map(|(n, s)| value_info(n, s)).collect(),
            output: c
                .outputs
                .iter()
                .map(|n| pb::ValueInfoProto {
                    name: (*n).into(),
                    ..Default::default()
                })
                .collect(),
            initializer: c
                .weights
                .iter()
                .enumerate()
                .map(|(i, (n, s, v))| pb::TensorProto {
                    name: (*n).into(),
                    dims: s.iter().map(|&d| d as i64).collect(),
                    data_type: F32,
                    raw_data: match v {
                        Some(v) => ArrayD::from_elem(IxDyn(s), *v),
                        None => data(s, 1000 + i as u64),
                    }
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let bytes = model.encode_to_vec();
    let reg = registry();
    let src = SourceInventory::from_bytes(&bytes).unwrap();
    let g = OnnxGraph::build(&src, &tract_facts(&bytes, &[]).unwrap()).unwrap();
    let store = FrameStore::new(revisions(&src, &reg, &g));
    let p: Plan<'_> = resolve(&src, g, &reg, &store).unwrap();
    let inputs: Vec<(&str, Value)> = c
        .inputs
        .iter()
        .enumerate()
        .map(|(i, (n, s))| (*n, Value::F32(data(s, 7 + i as u64))))
        .collect();
    let folded = p.run(&store, &inputs).unwrap();
    let each = p.run_node_by_node(&store, &inputs).unwrap();
    assert_eq!(folded.len(), c.outputs.len());
    assert_eq!(each.len(), c.outputs.len());
    let bits = |v: &Value| -> Vec<u32> { v.f32s().unwrap().iter().map(|x| x.to_bits()).collect() };
    for o in &c.outputs {
        assert_eq!(folded[*o].shape(), each[*o].shape(), "{o}");
        assert_eq!(bits(&folded[*o]), bits(&each[*o]), "{o}");
    }
    p.row_folds.iter().map(|f| f.nodes().count()).collect()
}

const LAYER_NORM: &str = "ReduceMean x -> mean
    Sub x mean -> d
    Pow d two -> sq
    ReduceMean sq -> var
    Add var eps -> v
    Sqrt v -> sd
    Div d sd -> unit
    Mul unit scale -> s
    Add s bias -> y";

fn layer_norm(shape: Vec<usize>, outputs: Vec<&'static str>) -> Case {
    let last = shape[shape.len() - 1];
    Case {
        inputs: vec![("x", shape)],
        weights: vec![
            ("two", vec![], Some(2.0)),
            ("eps", vec![], Some(1e-12)),
            ("scale", vec![last], None),
            ("bias", vec![last], None),
        ],
        nodes: LAYER_NORM,
        outputs,
    }
}

#[test]
fn a_layer_norm_is_one_fold() {
    for shape in [vec![2, 3, 17], vec![1, 700], vec![4, 1, 1], vec![5]] {
        assert_eq!(check(&layer_norm(shape, vec!["y"])), [9]);
    }
}

/// Values of a fold that are graph outputs too: one per element, one per row.
#[test]
fn inner_values_can_leave_the_fold() {
    assert_eq!(
        check(&layer_norm(vec![2, 5, 9], vec!["d", "var", "y"])),
        [9]
    );
}

/// Rows join up across the array, and tiles of 512 leave a remainder.
#[test]
fn a_gelu_is_one_fold() {
    let c = Case {
        inputs: vec![("x", vec![3, 7, 129])],
        weights: vec![
            ("root2", vec![], Some(std::f32::consts::SQRT_2)),
            ("one", vec![1], Some(1.0)),
            ("half", vec![], Some(0.5)),
        ],
        nodes: "Div x root2 -> a
            Erf a -> b
            Add b one -> c
            Mul x c -> d
            Mul d half -> y",
        outputs: vec!["y"],
    };
    assert_eq!(check(&c), [5]);
}

#[test]
fn every_operand_broadcasts_as_it_does_alone() {
    let c = Case {
        inputs: vec![
            ("x", vec![2, 1, 4, 6]),
            ("y", vec![3, 1, 6]),
            ("z", vec![2, 3, 4, 1]),
            ("w", vec![4, 1]),
        ],
        weights: vec![("k", vec![1, 1, 1, 6], None), ("h", vec![2, 1, 1, 1], None)],
        nodes: "Add x y -> a
            Mul z a -> b
            Sub w b -> c
            Div c k -> d
            Add h d -> e",
        outputs: vec!["e"],
    };
    assert_eq!(check(&c), [5]);
}

/// `p` reads `a` before `b` is scheduled, and `c` needs `p`. A fold of `a`
/// with `b` would run where `b` stands, after `p` had already read `a`.
#[test]
fn a_value_read_in_between_is_not_folded_past_its_reader() {
    let c = Case {
        inputs: vec![("x", vec![4, 8])],
        weights: vec![("k", vec![8], None)],
        nodes: "Add x k -> a
            Softmax a -> p
            Mul a k -> b
            Sub b k -> b2
            Add b2 p -> c",
        outputs: vec!["c"],
    };
    assert_eq!(check(&c), [3]);
}
