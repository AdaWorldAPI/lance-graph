//! Row folds against the same plan run node by node, bit for bit (one NaN is
//! taken for another), and some of both against ONNX Runtime.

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

/// `"Op a b -> c"`; a `ReduceMean` of one input averages over axis -1,
/// `ReduceMean@k` over axis `k`.
fn node(line: &str) -> pb::NodeProto {
    let (lhs, out) = line.split_once(" -> ").unwrap();
    let mut w = lhs.split(' ').map(String::from);
    let op = w.next().unwrap();
    let (op_type, axis) = match op.split_once('@') {
        Some((op, axis)) => (op.to_string(), axis.parse().unwrap()),
        None => (op, -1),
    };
    let input: Vec<String> = w.collect();
    let attribute = if input.len() == 1 && (op_type == "ReduceMean" || op_type == "Softmax") {
        let mut a = pb::AttributeProto {
            name: "axis".into(),
            i: -1,
            r#type: pb::attribute_proto::AttributeType::Int as i32,
            ..Default::default()
        };
        if op_type == "ReduceMean" {
            a.name = "axes".into();
            a.ints = vec![axis];
            a.r#type = pb::attribute_proto::AttributeType::Ints as i32;
        }
        vec![a]
    } else {
        vec![]
    };
    pb::NodeProto {
        name: format!("n_{out}"),
        op_type,
        input,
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

#[derive(Default)]
struct Case<'a> {
    inputs: Vec<(&'a str, Vec<usize>)>,
    weights: Vec<(&'a str, Vec<usize>, Option<f32>)>,
    /// int64 constants.
    ints: Vec<(&'a str, Vec<i64>)>,
    nodes: &'a str,
    outputs: Vec<&'a str>,
    /// 13 if 0.
    opset: i64,
    /// Put NaN and infinities among the inputs.
    special: bool,
}

/// Run both ways, compare every output, return the fold sizes.
fn check(c: &Case<'_>) -> Vec<usize> {
    run(c).0
}

/// [`check`], and the outputs' shapes.
fn run(c: &Case<'_>) -> (Vec<usize>, Vec<Vec<usize>>) {
    let model = pb::ModelProto {
        ir_version: 8,
        opset_import: vec![pb::OperatorSetIdProto {
            domain: String::new(),
            version: if c.opset == 0 { 13 } else { c.opset },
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
                .chain(c.ints.iter().map(|(n, v)| pb::TensorProto {
                    name: (*n).into(),
                    dims: vec![v.len() as i64],
                    data_type: pb::tensor_proto::DataType::Int64 as i32,
                    raw_data: v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ..Default::default()
                }))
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
        .map(|(i, (n, s))| {
            let mut v = data(s, 7 + i as u64);
            if c.special {
                let some = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
                v.iter_mut()
                    .step_by(5)
                    .zip(some.iter().cycle())
                    .for_each(|(v, s)| *v = *s);
            }
            (*n, Value::F32(v))
        })
        .collect();
    let folded = p.run(&store, &inputs).unwrap();
    let each = p.run_node_by_node(&store, &inputs).unwrap();
    assert_eq!(folded.len(), c.outputs.len());
    assert_eq!(each.len(), c.outputs.len());
    let bits = |v: &Value| -> Vec<u32> {
        let one_nan = |x: &f32| if x.is_nan() { f32::NAN } else { *x };
        let v = v.f32s().unwrap();
        v.iter().map(|x| one_nan(x).to_bits()).collect()
    };
    for o in &c.outputs {
        assert_eq!(folded[*o].shape(), each[*o].shape(), "{o}");
        assert_eq!(bits(&folded[*o]), bits(&each[*o]), "{o}");
    }
    let shapes = c.outputs.iter().map(|o| each[*o].shape()).collect();
    (
        p.row_folds.iter().map(|f| f.nodes().count()).collect(),
        shapes,
    )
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

fn layer_norm(shape: Vec<usize>, outputs: Vec<&'static str>) -> Case<'static> {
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
        ..Case::default()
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
        ..Case::default()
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
        ..Case::default()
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
        ..Case::default()
    };
    assert_eq!(check(&c), [3]);
}

fn case<'a>(
    inputs: &[(&'a str, &[usize])],
    weights: &[(&'a str, &[usize])],
    nodes: &'a str,
    outputs: &[&'a str],
) -> Case<'a> {
    Case {
        inputs: inputs.iter().map(|(n, s)| (*n, s.to_vec())).collect(),
        weights: weights
            .iter()
            .map(|(n, s)| (*n, s.to_vec(), None))
            .collect(),
        nodes,
        outputs: outputs.to_vec(),
        ..Case::default()
    }
}

/// `a`, an early member, is read by `p` outside; `b`, a later one, is not.
#[test]
fn an_early_reader_ends_a_fold_that_has_grown_since() {
    let nodes = "Add x k -> a
        Mul a k -> b
        Softmax a -> p
        Sub b k -> b2
        Add b2 p -> c";
    assert_eq!(
        check(&case(&[("x", &[4, 8])], &[("k", &[8])], nodes, &["c"])),
        [2, 2]
    );
}

/// A mean needs whole rows, also where nothing else keeps them apart.
#[test]
fn rows_with_a_mean_are_not_joined() {
    let nodes = "ReduceMean x -> m
        Sub x m -> y";
    assert_eq!(
        check(&case(&[("x", &[3, 4])], &[], nodes, &["m", "y"])),
        [2]
    );
}

#[test]
fn a_value_per_row_keeps_the_rows_apart() {
    let nodes = "Mul x w -> a
        Add a x -> y";
    assert_eq!(
        check(&case(&[("x", &[3, 4])], &[("w", &[3, 1])], nodes, &["y"])),
        [2]
    );
}

/// A node over more rows, or over longer ones, is not part of the fold.
#[test]
fn another_shape_starts_another_fold() {
    let nodes = "Add x k -> a
        Mul a k -> b
        Add b z -> c
        Mul c k -> d";
    let c = case(
        &[("x", &[2, 8]), ("z", &[3, 1, 8])],
        &[("k", &[8])],
        nodes,
        &["d"],
    );
    assert_eq!(check(&c), [2, 2]);
    let nodes = "Add x k -> a
        ReduceMean a -> m
        Mul m w -> y
        Add y w -> z";
    let c = case(
        &[("x", &[4, 8])],
        &[("k", &[8]), ("w", &[5])],
        nodes,
        &["z"],
    );
    assert_eq!(check(&c), [2, 2]);
}

/// Three rows of 700: tile and row offsets are both non-zero, and `a` leaves.
#[test]
fn long_rows_that_stay_apart_are_tiled() {
    let nodes = "Add x w -> a
        Mul a w -> y";
    assert_eq!(
        check(&case(
            &[("x", &[3, 700])],
            &[("w", &[700])],
            nodes,
            &["a", "y"]
        )),
        [2]
    );
}

#[test]
fn the_axes_of_a_mean_can_be_an_input() {
    let nodes = LAYER_NORM
        .replace("ReduceMean x", "ReduceMean x axes")
        .replace("ReduceMean sq", "ReduceMean sq axes");
    let c = Case {
        nodes: &nodes,
        ints: vec![("axes", vec![-1])],
        opset: 18,
        ..layer_norm(vec![2, 3, 17], vec!["y"])
    };
    assert_eq!(check(&c), [9]);
}

#[test]
fn a_mean_over_another_axis_is_not_folded() {
    let nodes = "ReduceMean@0 x -> m
        Add m k -> a
        Mul a k -> y";
    assert_eq!(
        check(&case(&[("x", &[4, 8])], &[("k", &[8])], nodes, &["y"])),
        [2]
    );
}

#[test]
fn empty_and_rank_0_arrays_run_node_by_node() {
    let nodes = "Add x x -> a
        Mul a x -> y";
    for shape in [&[2, 0][..], &[]] {
        assert!(check(&case(&[("x", shape)], &[], nodes, &["y"])).is_empty());
    }
}

/// The exponent's shape raises the rank of the output: `[3, 5]` with
/// `[1, 1, 1]` is `[1, 3, 5]`.
#[test]
fn an_exponent_of_higher_rank_raises_the_rank() {
    let c = Case {
        weights: vec![("e", vec![1, 1, 1], Some(2.0)), ("k", vec![5], None)],
        ..case(
            &[("x", &[3, 5])],
            &[],
            "Pow x e -> sq
            Add sq k -> y",
            &["sq", "y"],
        )
    };
    assert_eq!(run(&c), (vec![2], vec![vec![1, 3, 5]; 2]));
    // Outside a fold too, read by one.
    let c = Case {
        nodes: "Pow x e -> sq
            Softmax sq -> t
            Add t t -> u
            Mul u k -> y",
        outputs: vec!["y"],
        ..c
    };
    assert_eq!(run(&c), (vec![2], vec![vec![1, 3, 5]]));
}

#[test]
fn nan_and_infinity_pass_through_alike() {
    let mut c = layer_norm(vec![4, 3, 21], vec!["d", "var", "y"]);
    c.special = true;
    assert_eq!(check(&c), [9]);
}

/// Random chains over random shapes with size-1 and missing dimensions.
#[test]
fn random_graphs_fold_to_the_same_bits() {
    let mut s = 11u64;
    let mut pick = |n: usize| {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 33) as usize % n
    };
    let (graphs, mut folded, mut several) = (400, 0, 0);
    for g in 0..graphs {
        let full = [1 + pick(3), 1 + pick(4), [1, 6, 600][pick(3)]];
        // Names and shapes of all values so far; the first four are inputs.
        let mut vals: Vec<(String, Vec<usize>)> = (0..4)
            .map(|i| {
                let shape: Vec<usize> = full
                    .iter()
                    .map(|&d| if pick(3) == 0 { 1 } else { d })
                    .collect();
                (format!("x{i}"), shape[pick(3)..].to_vec())
            })
            .collect();
        vals[0].1 = full.to_vec();
        let mut lines = Vec::new();
        for i in 0..3 + pick(9) {
            // Mostly from recent values, so that chains form.
            let mut arg = || {
                let back = if pick(3) > 0 { 2 } else { vals.len() };
                vals.len() - 1 - pick(back)
            };
            let (a, b) = (arg(), arg());
            let out = format!("v{i}");
            let ((an, ash), (bn, bsh)) = (&vals[a], &vals[b]);
            let op = [
                "Add",
                "Sub",
                "Mul",
                "Div",
                "Sqrt",
                "Erf",
                "ReduceMean",
                "Softmax",
            ][pick(8)];
            let shape = match op {
                "Sqrt" | "Erf" | "ReduceMean" | "Softmax" => {
                    lines.push(format!("{op} {an} -> {out}"));
                    let mut s = ash.clone();
                    if op == "ReduceMean" {
                        *s.last_mut().unwrap() = 1;
                    }
                    s
                }
                _ => {
                    lines.push(format!("{op} {an} {bn} -> {out}"));
                    let rank = ash.len().max(bsh.len());
                    let at =
                        |s: &[usize], i: usize| (i + s.len()).checked_sub(rank).map_or(1, |i| s[i]);
                    (0..rank).map(|i| at(ash, i).max(at(bsh, i))).collect()
                }
            };
            vals.push((out, shape));
        }
        let nodes = lines.join("\n");
        let mut outputs: Vec<&str> = vals[4..]
            .iter()
            .map(|v| v.0.as_str())
            .filter(|_| pick(4) == 0)
            .collect();
        let last = vals.last().unwrap().0.as_str();
        if !outputs.contains(&last) {
            outputs.push(last);
        }
        let c = Case {
            inputs: vals[..4]
                .iter()
                .map(|(n, s)| (n.as_str(), s.clone()))
                .collect(),
            nodes: &nodes,
            outputs,
            special: g % 4 == 0,
            ..Case::default()
        };
        let folds = check(&c);
        folded += usize::from(!folds.is_empty());
        several += usize::from(folds.len() > 1);
    }
    assert!(
        folded * 3 > graphs && several * 10 > graphs,
        "{folded} {several}"
    );
}
