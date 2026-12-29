//! Version 21: the operators ONNX Runtime adds that exported language models
//! use. All but `SimplifiedLayerNormalization` are in the domain
//! `com.microsoft`, whose version is 1. The algebra is
//! `lance_graph_onnx::contrib`; here are the attributes, the inputs the fields
//! take, and what they refuse.

use std::borrow::Cow;

use lance_graph_onnx::contrib::{self as c, Blocks4, Rotary};
use tract_onnx::pb;

use crate::cheap_ops::{arg, arg_dtype, float, free, must, norm_res, only};
use crate::registry::*;
use crate::source::SourceNode;
use crate::value::{DType, Value};

type Out = Result<Vec<Value>, Refusal>;

/// The first `needed` inputs are given, and none other than those and `optional`.
fn takes(n: &SourceNode, needed: usize, optional: &[usize]) -> bool {
    (0..needed).all(|i| has_input(n, i))
        && (needed..n.inputs.len()).all(|i| !has_input(n, i) || optional.contains(&i))
}

/// No named output besides those at `given`.
fn gives(n: &SourceNode, given: &[usize]) -> bool {
    let named = |i: &usize| !n.outputs[*i].is_empty();
    (0..n.outputs.len())
        .filter(named)
        .all(|i| given.contains(&i))
}

/// Every given input of `wanted` has the type named there.
fn typed(v: &NodeView, wanted: &[(usize, DType)]) -> K3 {
    let mut all = K3::True;
    for &(i, want) in wanted.iter().filter(|(i, _)| has_input(v.node, *i)) {
        match arg_dtype(v, i) {
            Some(got) if got == want => {}
            Some(_) => return K3::False,
            None => all = K3::Unknown,
        }
    }
    all
}

fn rank(v: &NodeView, i: usize, want: usize) -> K3 {
    match arg_shape(v, i) {
        Some(s) if s.len() == want => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    }
}

fn all(of: &[K3]) -> K3 {
    if of.contains(&K3::False) {
        K3::False
    } else if of.contains(&K3::Unknown) {
        K3::Unknown
    } else {
        K3::True
    }
}

/// An attribute that counts something.
fn count(n: &SourceNode, name: &str) -> usize {
    usize::try_from(int_attr(n, name, 0)).unwrap_or(0)
}

/// ONNX Runtime takes a power of two from 16.
fn block_size(n: &SourceNode, default: i64) -> Option<usize> {
    let b = usize::try_from(int_attr(n, "block_size", default)).ok()?;
    (b >= 16 && b.is_power_of_two()).then_some(b)
}

/// The elements in order, where they are if the tensor is laid out that way.
fn flat<T: Clone>(x: &ndarray::ArrayD<T>) -> Cow<'_, [T]> {
    match x.as_slice() {
        Some(x) => x.into(),
        None => x.iter().cloned().collect(),
    }
}

fn floats<'a>(a: &[&'a Value], i: usize, n: &SourceNode) -> Result<Cow<'a, [f32]>, Refusal> {
    Ok(flat(f32_of(a, i, n)?))
}

fn f32_of<'a>(
    a: &[&'a Value],
    i: usize,
    n: &SourceNode,
) -> Result<&'a ndarray::ArrayD<f32>, Refusal> {
    match arg(a, i, n)? {
        Value::F32(x) => Ok(x),
        v => Err(runtime(n, format!("argument {i} is {:?}", v.dtype()))),
    }
}

// ── 4-bit weights ───────────────────────────────────────────────────────────

fn guard_matmul_nbits(v: &NodeView) -> K3 {
    let n = v.node;
    if !takes(n, 3, &[3]) || count(n, "K") == 0 || count(n, "N") == 0 || block_size(n, 0).is_none()
    {
        return K3::False;
    }
    let columns = match arg_shape(v, 0).and_then(|s| s.last()) {
        Some(Dim::Known(k)) if *k != count(n, "K") => K3::False,
        Some(_) => K3::True,
        None => K3::Unknown,
    };
    all(&[
        columns,
        typed(v, &[(1, DType::U8), (2, DType::F32), (3, DType::U8)]),
    ])
}

fn bytes<'a>(a: &[&'a Value], i: usize, n: &SourceNode) -> Result<Cow<'a, [u8]>, Refusal> {
    match arg(a, i, n)? {
        Value::U8(x) => Ok(flat(x)),
        v => Err(runtime(n, format!("argument {i} is {:?}", v.dtype()))),
    }
}

fn do_matmul_nbits(a: &[&Value], n: &SourceNode) -> Out {
    let codes = bytes(a, 1, n)?;
    let scales = floats(a, 2, n)?;
    let zeros = has_input(n, 3).then(|| bytes(a, 3, n)).transpose()?;
    let block = block_size(n, 0).ok_or_else(|| runtime(n, "block_size"))?;
    let (rows, cols) = (count(n, "N"), count(n, "K"));
    let w = Blocks4::padded(rows, cols, block, &codes, &scales, zeros.as_deref());
    let y = norm_res(n, w.map_err(Into::into)).and_then(|w| {
        let x = f32_of(a, 0, n)?;
        norm_res(
            n,
            c::matmul_4bits(x.view(), w, int_attr(n, "accuracy_level", 0)),
        )
    })?;
    Ok(vec![Value::F32(y)])
}

fn guard_gather_4bits(v: &NodeView) -> K3 {
    let n = v.node;
    if !takes(n, 3, &[3]) || block_size(n, 128).is_none() {
        return K3::False;
    }
    let indices = match arg_dtype(v, 1) {
        Some(DType::I32 | DType::I64) => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    };
    all(&[
        indices,
        rank(v, 0, 2),
        rank(v, 2, 2),
        typed(v, &[(0, DType::U4), (3, DType::U4)]),
    ])
}

fn do_gather_4bits(a: &[&Value], n: &SourceNode) -> Out {
    let four = |i: usize| match arg(a, i, n)? {
        Value::U4 { shape, bytes } => Ok((shape, bytes)),
        v => Err(runtime(n, format!("argument {i} is {:?}", v.dtype()))),
    };
    let (shape, codes) = four(0)?;
    let &[rows, cols] = &shape[..] else {
        return Err(runtime(n, "data is not a matrix"));
    };
    let indices = match arg(a, 1, n)? {
        Value::I64(i) => i.clone(),
        Value::I32(i) => i.mapv(i64::from),
        v => return Err(runtime(n, format!("indices are {:?}", v.dtype()))),
    };
    let scales = floats(a, 2, n)?;
    let zeros = has_input(n, 3).then(|| four(3)).transpose()?;
    let zeros = zeros.map(|(_, b)| &b[..]);
    let block = block_size(n, 128).ok_or_else(|| runtime(n, "block_size"))?;
    let w = Blocks4::packed(rows, cols, block, codes, &scales, zeros);
    let y = norm_res(n, w.map_err(Into::into))
        .and_then(|w| norm_res(n, c::gather_rows_4bits(w, indices.view())))?;
    Ok(vec![Value::F32(y)])
}

// ── normalization ───────────────────────────────────────────────────────────

fn guard_simplified_norm(v: &NodeView) -> K3 {
    if !takes(v.node, 2, &[]) || !gives(v.node, &[0]) {
        return K3::False;
    }
    typed(v, &[(1, DType::F32)])
}

fn do_simplified_norm(a: &[&Value], n: &SourceNode) -> Out {
    let y = lance_graph_onnx::norm::rms_normalization(
        f32_of(a, 0, n)?.view(),
        f32_of(a, 1, n)?.view(),
        int_attr(n, "axis", -1),
        float(n, "epsilon").unwrap_or(1e-5),
    );
    Ok(vec![Value::F32(norm_res(n, y)?)])
}

fn guard_skip_norm(v: &NodeView) -> K3 {
    // No bias, and neither the mean nor the deviation.
    if !takes(v.node, 3, &[]) || !gives(v.node, &[0, 3]) {
        return K3::False;
    }
    typed(v, &[(1, DType::F32), (2, DType::F32)])
}

fn do_skip_norm(a: &[&Value], n: &SourceNode) -> Out {
    let (y, sum) = norm_res(
        n,
        c::skip_rms_normalization(
            f32_of(a, 0, n)?.view(),
            f32_of(a, 1, n)?.view(),
            f32_of(a, 2, n)?.view(),
            // Another default than `SimplifiedLayerNormalization` has.
            float(n, "epsilon").unwrap_or(1e-12),
        ),
    )?;
    let mut out = vec![Value::F32(y)];
    if n.outputs.get(3).is_some_and(|o| !o.is_empty()) {
        out.push(Value::F32(sum));
    }
    Ok(out)
}

// ── attention ───────────────────────────────────────────────────────────────

/// 0 asks for the default, and ONNX has no other than a positive one.
fn scale(n: &SourceNode) -> Option<f32> {
    let s = float(n, "scale").unwrap_or(0.0);
    (s.is_finite() && s >= 0.0).then_some(s)
}

fn guard_multi_head(v: &NodeView) -> K3 {
    let n = v.node;
    if !takes(n, 3, &[]) || !gives(n, &[0]) || count(n, "num_heads") == 0 || scale(n).is_none() {
        return K3::False;
    }
    // Tract takes the shape of the query for the output, whose width is the
    // value's.
    let width = |i| arg_shape(v, i).and_then(|s| s.get(2));
    let same = match (width(0), width(2)) {
        (Some(q), Some(v)) if q == v => K3::True,
        (Some(Dim::Known(_)), Some(Dim::Known(_))) => K3::False,
        _ => K3::Unknown,
    };
    all(&[
        rank(v, 0, 3),
        rank(v, 1, 3),
        rank(v, 2, 3),
        same,
        typed(v, &[(1, DType::F32), (2, DType::F32)]),
    ])
}

fn do_multi_head(a: &[&Value], n: &SourceNode) -> Out {
    let y = c::multi_head_attention(
        f32_of(a, 0, n)?.view(),
        f32_of(a, 1, n)?.view(),
        f32_of(a, 2, n)?.view(),
        count(n, "num_heads"),
        scale(n).unwrap_or(0.0),
    );
    Ok(vec![Value::F32(norm_res(n, y)?)])
}

fn guard_group_query(v: &NodeView) -> K3 {
    let n = v.node;
    let (heads, kv) = (count(n, "num_heads"), count(n, "kv_num_heads"));
    let rotary = int_attr(n, "do_rotary", 0) == 1;
    let both = |i, j| has_input(n, i) == has_input(n, j);
    // The cache is given whole or not at all, the tables exactly when they are
    // used. No positions, mask, quantized cache or normalization of the heads.
    let given = (0..3).chain(5..7).all(|i| has_input(n, i))
        && both(3, 4)
        && (7..9).all(|i| has_input(n, i) == rotary)
        && (9..n.inputs.len()).all(|i| !has_input(n, i));
    if !given
        || !gives(n, &[0, 1, 2])
        || heads == 0
        || kv == 0
        || heads % kv != 0
        || scale(n).is_none()
        || float(n, "softcap").unwrap_or(0.0) != 0.0
    {
        return K3::False;
    }
    all(&[
        rank(v, 0, 3),
        rank(v, 1, 3),
        rank(v, 2, 3),
        typed(
            v,
            &[
                (1, DType::F32),
                (2, DType::F32),
                (3, DType::F32),
                (4, DType::F32),
                (5, DType::I32),
                (6, DType::I32),
                (7, DType::F32),
                (8, DType::F32),
            ],
        ),
    ])
}

fn do_group_query(a: &[&Value], n: &SourceNode) -> Out {
    let q = f32_of(a, 0, n)?;
    let past = has_input(n, 3)
        .then(|| Ok::<_, Refusal>((f32_of(a, 3, n)?, f32_of(a, 4, n)?)))
        .transpose()?;
    let whole = |i: usize| {
        let v = arg(a, i, n)?.i64s();
        v.ok_or_else(|| runtime(n, format!("argument {i} is not an integer tensor")))
    };
    let (seqlens, total) = (whole(5)?, whole(6)?);
    // Every row holds the same tokens, and the cache exactly those before.
    let seen = past.map_or(0, |(k, _)| k.shape().get(2).copied().unwrap_or(0));
    let all = (seen + q.shape().get(1).copied().unwrap_or(0)) as i64;
    if total != [all]
        || seqlens.len() != q.shape().first().copied().unwrap_or(0)
        || seqlens.iter().any(|&s| s + 1 != all)
    {
        let what = format!("{all} tokens, but seqlens_k {seqlens:?} and total {total:?}");
        return Err(runtime(n, what));
    }
    let tables = (int_attr(n, "do_rotary", 0) == 1)
        .then(|| {
            let (cos, sin) = (f32_of(a, 7, n)?.shape(), f32_of(a, 8, n)?.shape());
            match *cos {
                [_, half] if cos == sin => Ok((half, floats(a, 7, n)?, floats(a, 8, n)?)),
                _ => Err(runtime(n, format!("rotary tables {cos:?} and {sin:?}"))),
            }
        })
        .transpose()?;
    let r = c::group_query_attention(
        q.view(),
        f32_of(a, 1, n)?.view(),
        f32_of(a, 2, n)?.view(),
        past.map(|(k, v)| (k.view(), v.view())),
        count(n, "num_heads"),
        count(n, "kv_num_heads"),
        scale(n).unwrap_or(0.0),
        tables.as_ref().map(|(half, cos, sin)| Rotary {
            half: *half,
            cos,
            sin,
            interleaved: int_attr(n, "rotary_interleaved", 0) == 1,
        }),
    );
    let r = norm_res(n, r)?;
    let parts = [r.y, r.key, r.value];
    let named = n.outputs.iter().zip(parts).filter(|(o, _)| !o.is_empty());
    Ok(named.map(|(_, v)| Value::F32(v)).collect())
}

// ── the fields ──────────────────────────────────────────────────────────────

const PRODUCT: Numeric = Numeric::Bounded(
    "f32 sums in 16 lanes: error at most about (k/16+8)*2^-24 * sum|a*b|, plus 1/254 of a block's largest |A| per factor at accuracy_level 4",
);
const NORM: Numeric = Numeric::Bounded("f64 moment sum, root and scale, one narrowing");
const ATTENTION: Numeric =
    Numeric::Bounded("f64 products, exp and a sum per row, measured against ONNX Runtime");

pub(crate) fn drafts() -> Vec<(Method, Registration)> {
    macro_rules! field {
        ($domain:literal, $name:literal, $op:literal, $arg:literal, $attrs:expr, $when:ident, $do_:ident, $numeric:expr) => {
            (
                Method {
                    name: $name,
                    do_: $do_,
                    numeric: $numeric,
                },
                Registration {
                    domain: $domain,
                    op_type: $op,
                    dtype_arg: Some($arg),
                    dtype: DType::F32,
                    attrs: const { $attrs },
                    // Checked for the default domain only.
                    opsets: OPSETS,
                    when: $when,
                    guard: stringify!($when),
                    method: 0,
                },
            )
        };
    }
    vec![
        field!(
            "com.microsoft",
            "simd::matmul_blocks4_f32, _i8 where accuracy_level is 4",
            "MatMulNBits",
            0,
            &[
                must("K"),
                must("N"),
                must("block_size"),
                only("bits", 4, 4),
                // How exactly A must at least be computed: 4 allows 8 bits.
                free("accuracy_level"),
                only("weight_prepacked", 0, 0),
            ],
            guard_matmul_nbits,
            do_matmul_nbits,
            PRODUCT
        ),
        field!(
            "com.microsoft",
            "contrib::gather_rows_4bits, whole rows of a uint4 matrix",
            "GatherBlockQuantized",
            2,
            &[
                only("bits", 4, 4),
                free("block_size"),
                only("gather_axis", 0, 0),
                only("quantize_axis", 1, 1),
            ],
            guard_gather_4bits,
            do_gather_4bits,
            Numeric::Exact
        ),
        field!(
            "ai.onnx",
            "norm::rms_normalization",
            "SimplifiedLayerNormalization",
            0,
            &[free("axis"), free("epsilon"), only("stash_type", 1, 1)],
            guard_simplified_norm,
            do_simplified_norm,
            NORM
        ),
        field!(
            "com.microsoft",
            "contrib::skip_rms_normalization, equal shapes",
            "SkipSimplifiedLayerNormalization",
            0,
            &[free("epsilon")],
            guard_skip_norm,
            do_skip_norm,
            NORM
        ),
        field!(
            "com.microsoft",
            "contrib::group_query_attention, a cache of exactly the tokens before",
            "GroupQueryAttention",
            0,
            &[
                must("num_heads"),
                must("kv_num_heads"),
                free("scale"),
                free("softcap"),
                free("do_rotary"),
                free("rotary_interleaved"),
                only("local_window_size", -1, -1),
                only("smooth_softmax", 0, 0),
                only("causal", 1, 1),
                only("qk_output", 0, 0),
                only("sliding_window_cache", 0, 0),
            ],
            guard_group_query,
            do_group_query,
            ATTENTION
        ),
        field!(
            "com.microsoft",
            "contrib::multi_head_attention, query key value",
            "MultiHeadAttention",
            0,
            &[
                must("num_heads"),
                free("scale"),
                // Fills in for a mask, and there is none.
                free("mask_filter_value"),
                only("unidirectional", 0, 0),
            ],
            guard_multi_head,
            do_multi_head,
            ATTENTION
        ),
    ]
}

// ── typing ──────────────────────────────────────────────────────────────────

/// Tract has neither `GatherBlockQuantized` nor a 4-bit type. It is only asked
/// for types here, and gathered rows are f32 of the shape
/// `[..indices, columns]`, so its copy of the model gets nodes that say so: the
/// rows of the scales, their first column, and that repeated. The
/// [`SourceInventory`](crate::source::SourceInventory) the plan is made from
/// keeps the real node.
pub(crate) fn type_for_tract(model: &mut pb::ModelProto) {
    use pb::attribute_proto::AttributeType;
    let Some(graph) = &mut model.graph else {
        return;
    };
    const UINT4: i32 = 21;
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut consts = vec![];
    let integers = |name: String, dims: Vec<i64>, values: &[i64]| pb::TensorProto {
        name,
        dims,
        data_type: 7,
        raw_data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ..Default::default()
    };
    for mut node in std::mem::take(&mut graph.node) {
        if node.op_type == "GroupQueryAttention" {
            // Tract refuses this one, and no type depends on it.
            node.attribute.retain(|a| a.name != "rotary_interleaved");
        }
        let ours = node.op_type == "GatherBlockQuantized" && node.domain == "com.microsoft";
        let cols = node
            .input
            .first()
            .and_then(|d| graph.initializer.iter().find(|i| i.name == *d))
            .filter(|i| i.data_type == UINT4 && i.dims.len() == 2)
            .map(|i| i.dims[1]);
        let (Some(cols), true, [_, indices, scales, ..], [y, ..]) =
            (cols, ours, &node.input[..], &node.output[..])
        else {
            nodes.push(node);
            continue;
        };
        let part = |what: &str| format!("{y}/{what}");
        consts.push(integers(part("first"), vec![1], &[0]));
        consts.push(integers(part("columns"), vec![1], &[cols]));
        let gather = |name: String, data: &str, at: &str, axis: i64| pb::NodeProto {
            name: name.clone(),
            op_type: "Gather".into(),
            input: vec![data.into(), at.into()],
            output: vec![name],
            attribute: vec![pb::AttributeProto {
                name: "axis".into(),
                i: axis,
                r#type: AttributeType::Int as i32,
                ..Default::default()
            }],
            ..Default::default()
        };
        nodes.push(gather(part("rows"), scales, indices, 0));
        nodes.push(gather(part("column"), &part("rows"), &part("first"), -1));
        nodes.push(pb::NodeProto {
            name: node.name.clone(),
            op_type: "Expand".into(),
            input: vec![part("column"), part("columns")],
            output: vec![y.clone()],
            ..Default::default()
        });
    }
    graph.node = nodes;
    let read = |name: &str| graph.node.iter().any(|n| n.input.iter().any(|i| i == name));
    graph
        .initializer
        .retain(|i| i.data_type != UINT4 || read(&i.name));
    graph.initializer.extend(consts);
}
