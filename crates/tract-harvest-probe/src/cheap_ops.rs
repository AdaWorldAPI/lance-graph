//! Version 12: the element-wise, reduction and shape operators. The algebra is
//! `ndarray::simd` through `lance_graph_onnx::elementwise`; here are the ONNX
//! attributes, the operand checks and the packing of `tensor(bool)`.

use std::ops::RangeInclusive;

use lance_graph_onnx::attention as at;
use lance_graph_onnx::elementwise::{self as el, ReduceFn, UnaryFn};
use lance_graph_onnx::nn;
use lance_graph_onnx::quant;
use lance_graph_onnx::recurrent as rc;
use ndarray::{ArrayD, Axis, IxDyn, Slice};

use crate::registry::*;
use crate::source::{Attr, SourceNode};
use crate::value::{DType, Value};

type Out = Result<Vec<Value>, Refusal>;

/// Input `i` of the node. `a` holds only the inputs that are given.
fn arg<'a>(a: &[&'a Value], i: usize, n: &SourceNode) -> Result<&'a Value, Refusal> {
    let before = (0..i).filter(|&j| has_input(n, j)).count();
    a.get(before)
        .copied()
        .filter(|_| has_input(n, i))
        .ok_or_else(|| runtime(n, format!("no argument {i}")))
}

fn float(n: &SourceNode, name: &str) -> Option<f32> {
    match n.attr(name) {
        Some(Attr::Float(v)) => Some(*v),
        _ => None,
    }
}

fn text<'a>(n: &'a SourceNode, name: &str, default: &'a str) -> &'a str {
    match n.attr(name) {
        Some(Attr::Str(v)) => v,
        _ => default,
    }
}

fn fits<T>(n: &SourceNode, r: Result<T, el::TensorOpError>) -> Result<T, Refusal> {
    r.map_err(|e| runtime(n, format!("{e:?}")))
}

fn axis(n: &SourceNode, a: i64, rank: usize) -> Result<usize, Refusal> {
    norm_axis(a, rank).ok_or_else(|| runtime(n, format!("axis {a} of rank {rank}")))
}

/// The integers of argument `i`, if the node has one.
fn ints(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<Vec<i64>>, Refusal> {
    if !has_input(n, i) {
        return Ok(None);
    }
    let v = arg(a, i, n)?.i64s();
    v.map(Some)
        .ok_or_else(|| runtime(n, format!("argument {i} is not an integer tensor")))
}

/// A value of any dtype, with `$x` its array; bools are unpacked and packed.
macro_rules! any_type {
    ($n:expr, $v:expr, $x:ident => $body:expr) => {
        match $v {
            Value::F32($x) => Value::F32(fits($n, $body)?),
            Value::I32($x) => Value::I32(fits($n, $body)?),
            Value::I64($x) => Value::I64(fits($n, $body)?),
            Value::U8($x) => Value::U8(fits($n, $body)?),
            Value::I8($x) => Value::I8(fits($n, $body)?),
            Value::U32($x) => Value::U32(fits($n, $body)?),
            Value::U64($x) => Value::U64(fits($n, $body)?),
            v @ Value::Bool { .. } => {
                let $x = &unpack_bools(v).ok_or_else(|| runtime($n, "bad bool tensor"))?;
                pack_bools(&fits($n, $body)?)
            }
        }
    };
}

/// The same for two values of one dtype.
macro_rules! any_pair {
    ($n:expr, $v:expr, $w:expr, $x:ident, $y:ident => $body:expr) => {
        match ($v, $w) {
            (Value::F32($x), Value::F32($y)) => Value::F32(fits($n, $body)?),
            (Value::I32($x), Value::I32($y)) => Value::I32(fits($n, $body)?),
            (Value::I64($x), Value::I64($y)) => Value::I64(fits($n, $body)?),
            (Value::U8($x), Value::U8($y)) => Value::U8(fits($n, $body)?),
            (Value::I8($x), Value::I8($y)) => Value::I8(fits($n, $body)?),
            (Value::U32($x), Value::U32($y)) => Value::U32(fits($n, $body)?),
            (Value::U64($x), Value::U64($y)) => Value::U64(fits($n, $body)?),
            (v @ Value::Bool { .. }, w @ Value::Bool { .. }) => {
                let bad = || runtime($n, "bad bool tensor");
                let ($x, $y) = (
                    &unpack_bools(v).ok_or_else(bad)?,
                    &unpack_bools(w).ok_or_else(bad)?,
                );
                pack_bools(&fits($n, $body)?)
            }
            _ => return Err(runtime($n, "two dtypes")),
        }
    };
}

// ── one input ───────────────────────────────────────────────────────────────

fn unary_fn(n: &SourceNode) -> Option<UnaryFn> {
    let tanh = match text(n, "approximate", "none") {
        "none" => false,
        "tanh" => true,
        _ => return None,
    };
    el::unary(&n.op_type, |name| float(n, name), tanh)
}

fn guard_unary(v: &NodeView) -> K3 {
    unary_fn(v.node).map_or(K3::False, |_| K3::True)
}

fn do_unary(a: &[&Value], n: &SourceNode) -> Out {
    let f = unary_fn(n).ok_or_else(|| runtime(n, "no such function"))?;
    let x = f32_arg(a, 0, n)?;
    let mut y = ArrayD::zeros(x.raw_dim());
    f.apply(x.view(), y.view_mut());
    Ok(vec![Value::F32(y)])
}

/// `Exp`, `Tanh`, `Ceil`, `Floor`: kernels ndarray had before.
fn do_vml(a: &[&Value], n: &SourceNode) -> Out {
    use lance_graph_onnx::{bounded, ceil_f32, floor_f32};
    let x = f32_arg(a, 0, n)?;
    let mut y = ArrayD::zeros(x.raw_dim());
    match n.op_type.as_str() {
        "Exp" => bounded::exp_f32(x.view(), y.view_mut()),
        "Tanh" => bounded::tanh_f32(x.view(), y.view_mut()),
        "Ceil" => ceil_f32(x.view(), y.view_mut()),
        "Floor" => floor_f32(x.view(), y.view_mut()),
        _ => return Err(runtime(n, "no such function")),
    }
    Ok(vec![Value::F32(y)])
}

fn do_clip_f32(a: &[&Value], n: &SourceNode) -> Out {
    // The bounds left out are the type's finite ones, so an infinity is clipped.
    let bound = |i: usize, absent: f32| match has_input(n, i) {
        true => f32_arg(&[arg(a, i, n)?], 0, n)?
            .first()
            .copied()
            .ok_or_else(|| runtime(n, "an empty bound")),
        false => Ok(absent),
    };
    let (min, max) = (bound(1, f32::MIN)?, bound(2, f32::MAX)?);
    let x = f32_arg(a, 0, n)?;
    let mut y = ArrayD::zeros(x.raw_dim());
    UnaryFn::Clip { min, max }.apply(x.view(), y.view_mut());
    Ok(vec![Value::F32(y)])
}

fn do_clip_i64(a: &[&Value], n: &SourceNode) -> Out {
    let bound = |i: usize, absent: i64| match ints(a, i, n)? {
        Some(v) => v
            .first()
            .copied()
            .ok_or_else(|| runtime(n, "an empty bound")),
        None => Ok(absent),
    };
    let (min, max) = (bound(1, i64::MIN)?, bound(2, i64::MAX)?);
    let x = i64_arg(a, 0, n)?;
    Ok(vec![Value::I64(x.mapv(|v| v.max(min).min(max)))])
}

fn do_is_inf(a: &[&Value], n: &SourceNode) -> Out {
    let up = int_attr(n, "detect_positive", 1) != 0;
    let down = int_attr(n, "detect_negative", 1) != 0;
    let is = |v: f32| up && v == f32::INFINITY || down && v == f32::NEG_INFINITY;
    Ok(vec![pack_bools(&f32_arg(a, 0, n)?.mapv(is))])
}

fn do_not(a: &[&Value], n: &SourceNode) -> Out {
    let Value::Bool { shape, words } = arg(a, 0, n)? else {
        return Err(runtime(n, "Not needs a bool tensor"));
    };
    let mut out = vec![0; words.len()];
    lance_graph_onnx::not(words, shape.iter().product(), &mut out);
    Ok(vec![Value::Bool {
        shape: shape.clone(),
        words: out,
    }])
}

fn do_bitwise_not(a: &[&Value], n: &SourceNode) -> Out {
    Ok(vec![Value::I64(i64_arg(a, 0, n)?.mapv(|v| !v))])
}

fn try_cast<T: Copy, U: TryFrom<T>>(x: &ArrayD<T>) -> Option<ArrayD<U>> {
    let v: Vec<U> = x
        .iter()
        .map(|&e| U::try_from(e).ok())
        .collect::<Option<_>>()?;
    ArrayD::from_shape_vec(x.raw_dim(), v).ok()
}

/// To an integer: ONNX leaves a value outside its range open, so it is refused.
fn cast(v: &Value, to: DType, n: &SourceNode) -> Result<Value, Refusal> {
    let outside = || runtime(n, "a value outside the integer type");
    let whole = |x: &ArrayD<f32>, below: f32| {
        // -below is a value of the type, below is not. NaN fails both tests.
        let ok = x.iter().all(|&v| v.trunc() >= -below && v.trunc() < below);
        ok.then_some(()).ok_or_else(outside)
    };
    let nonneg = |x: &ArrayD<f32>, below: f32| {
        let ok = x.iter().all(|&v| v.trunc() >= 0.0 && v.trunc() < below);
        ok.then_some(()).ok_or_else(outside)
    };
    macro_rules! from_int {
        ($x:expr, $t:expr) => {
            match $t {
                DType::F32 => Value::F32($x.mapv(|v| v as f32)),
                DType::I32 => Value::I32(try_cast($x).ok_or_else(outside)?),
                DType::I64 => Value::I64(try_cast($x).ok_or_else(outside)?),
                DType::U8 => Value::U8(try_cast($x).ok_or_else(outside)?),
                DType::I8 => Value::I8(try_cast($x).ok_or_else(outside)?),
                DType::U32 => Value::U32(try_cast($x).ok_or_else(outside)?),
                DType::U64 => Value::U64(try_cast($x).ok_or_else(outside)?),
                DType::Bool => pack_bools(&$x.mapv(|v| v != 0)),
                _ => return Err(runtime(n, format!("no cast to {to:?}"))),
            }
        };
    }
    Ok(match (v, to) {
        (v, t) if v.dtype() == t => v.clone(),
        (Value::F32(x), DType::Bool) => pack_bools(&x.mapv(|v| v != 0.0)),
        (Value::F32(x), DType::I64) => {
            whole(x, 9_223_372_036_854_775_808.0)?;
            Value::I64(x.mapv(|v| v as i64))
        }
        (Value::F32(x), DType::I32) => {
            whole(x, 2_147_483_648.0)?;
            Value::I32(x.mapv(|v| v as i32))
        }
        (Value::F32(x), DType::U8) => {
            nonneg(x, 256.0)?;
            Value::U8(x.mapv(|v| v as u8))
        }
        (Value::F32(x), DType::I8) => {
            whole(x, 128.0)?;
            Value::I8(x.mapv(|v| v as i8))
        }
        (Value::F32(x), DType::U32) => {
            nonneg(x, 4_294_967_296.0)?;
            Value::U32(x.mapv(|v| v as u32))
        }
        (Value::F32(x), DType::U64) => {
            nonneg(x, 18_446_744_073_709_551_616.0)?;
            Value::U64(x.mapv(|v| v as u64))
        }
        (Value::I64(x), t) => from_int!(x, t),
        (Value::I32(x), t) => from_int!(x, t),
        (Value::U8(x), t) => from_int!(x, t),
        (Value::I8(x), t) => from_int!(x, t),
        (Value::U32(x), t) => from_int!(x, t),
        (Value::U64(x), t) => from_int!(x, t),
        (v @ Value::Bool { .. }, t) => {
            let x = unpack_bools(v).ok_or_else(|| runtime(n, "bad bool tensor"))?;
            match t {
                DType::F32 => Value::F32(x.mapv(|v| f32::from(u8::from(v)))),
                DType::I64 => Value::I64(x.mapv(i64::from)),
                DType::I32 => Value::I32(x.mapv(i32::from)),
                DType::U8 => Value::U8(x.mapv(u8::from)),
                DType::I8 => Value::I8(x.mapv(i8::from)),
                DType::U32 => Value::U32(x.mapv(u32::from)),
                DType::U64 => Value::U64(x.mapv(u64::from)),
                _ => return Err(runtime(n, format!("no cast to {t:?}"))),
            }
        }
        (_, t) => return Err(runtime(n, format!("no cast to {t:?}"))),
    })
}

fn do_cast(a: &[&Value], n: &SourceNode) -> Out {
    let to = DType::from_onnx(int_attr(n, "to", 0) as i32);
    Ok(vec![cast(arg(a, 0, n)?, to, n)?])
}

fn guard_cast_like(v: &NodeView) -> K3 {
    let to = v.args.get(1).copied().flatten().and_then(|f| f.dtype);
    match to {
        Some(DType::F32 | DType::I32 | DType::I64 | DType::Bool) => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    }
}

fn do_cast_like(a: &[&Value], n: &SourceNode) -> Out {
    Ok(vec![cast(arg(a, 0, n)?, arg(a, 1, n)?.dtype(), n)?])
}

fn do_dropout(a: &[&Value], n: &SourceNode) -> Out {
    let x = arg(a, 0, n)?;
    let all = ArrayD::from_elem(IxDyn(&x.shape()), true);
    Ok(vec![x.clone(), pack_bools(&all)])
}

/// Inference only: a `training_mode` input has to be the constant false.
fn guard_dropout(v: &NodeView) -> K3 {
    if !has_input(v.node, 2) {
        return K3::True;
    }
    match v.consts.get(2).copied().flatten() {
        Some(Value::Bool { words, .. }) if words.iter().all(|&w| w == 0) => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    }
}

// ── several inputs ──────────────────────────────────────────────────────────

/// Every input of the dtype that keys the signature.
fn guard_one_dtype(v: &NodeView) -> K3 {
    let mut dtypes = v.args.iter().map(|f| f.and_then(|f| f.dtype));
    match dtypes.next().flatten() {
        Some(t) => dtypes.fold(K3::True, |k, d| match d {
            Some(d) if d == t => k,
            Some(_) => K3::False,
            None if k == K3::True => K3::Unknown,
            None => k,
        }),
        None => K3::Unknown,
    }
}

fn do_across_f32(a: &[&Value], n: &SourceNode) -> Out {
    let f = el::reduction(&n.op_type).ok_or_else(|| runtime(n, "no such fold"))?;
    let xs = (0..a.len())
        .map(|i| Ok(f32_arg(a, i, n)?.view()))
        .collect::<Result<Vec<_>, Refusal>>()?;
    let y = f
        .across(&xs)
        .ok_or_else(|| runtime(n, "the inputs do not broadcast"))?;
    Ok(vec![Value::F32(y)])
}

fn do_across_i64(a: &[&Value], n: &SourceNode) -> Out {
    let f = if n.op_type == "Max" {
        i64::max
    } else {
        i64::min
    };
    let mut y = i64_arg(a, 0, n)?.clone();
    for i in 1..a.len() {
        y = fits(n, el::zip_broadcast(y.view(), i64_arg(a, i, n)?.view(), f))?;
    }
    Ok(vec![Value::I64(y)])
}

fn do_mod_f32(a: &[&Value], n: &SourceNode) -> Out {
    let (x, y) = (f32_arg(a, 0, n)?, f32_arg(a, 1, n)?);
    let r = el::zip_broadcast(x.view(), y.view(), |x, y| x % y);
    Ok(vec![Value::F32(fits(n, r)?)])
}

/// `fmod = 0`: the sign of the divisor. `fmod = 1`: the sign of the dividend.
fn do_mod_i64(a: &[&Value], n: &SourceNode) -> Out {
    let (x, y) = (i64_arg(a, 0, n)?, i64_arg(a, 1, n)?);
    if y.iter().any(|&y| y == 0) {
        return Err(runtime(n, "a remainder by 0"));
    }
    let c = int_attr(n, "fmod", 0) != 0;
    let r = el::zip_broadcast(x.view(), y.view(), |x, y| {
        let r = x.wrapping_rem(y);
        if !c && r != 0 && (r < 0) != (y < 0) {
            r + y
        } else {
            r
        }
    });
    Ok(vec![Value::I64(fits(n, r)?)])
}

fn do_bitwise(a: &[&Value], n: &SourceNode) -> Out {
    let f = match n.op_type.as_str() {
        "BitwiseAnd" => |x, y| x & y,
        "BitwiseOr" => |x, y| x | y,
        "BitwiseXor" => |x: i64, y: i64| x ^ y,
        _ => return Err(runtime(n, "no such operation")),
    };
    let (x, y) = (i64_arg(a, 0, n)?, i64_arg(a, 1, n)?);
    Ok(vec![Value::I64(fits(
        n,
        el::zip_broadcast(x.view(), y.view(), f),
    )?)])
}

fn do_logic(a: &[&Value], n: &SourceNode) -> Out {
    let kernel = match n.op_type.as_str() {
        "Or" => lance_graph_onnx::or,
        "Xor" => lance_graph_onnx::xor,
        _ => return Err(runtime(n, "no such operation")),
    };
    logic_bool(a, n, kernel)
}

/// `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`: the pair kernel
/// over two contiguous operands of one shape, the scalar kernel against one
/// element, else element by element over the broadcast views.
fn do_compare(a: &[&Value], n: &SourceNode) -> Out {
    macro_rules! compare {
        ($x:expr, $y:expr, $pair:ident, $scalar:ident, $op:tt) => {{
            let (x, y) = ($x, $y);
            let mut words = vec![0; lance_graph_onnx::mask_words(x.len())];
            let done = match (x.as_slice(), y.as_slice()) {
                (Some(xs), Some(ys)) if x.shape() == y.shape() => {
                    lance_graph_onnx::$pair(xs, ys, &mut words);
                    true
                }
                (Some(xs), Some(&[t])) if y.ndim() <= x.ndim() => {
                    lance_graph_onnx::$scalar(xs, t, &mut words);
                    true
                }
                _ => false,
            };
            if done {
                let shape = x.shape().to_vec();
                Value::Bool { shape, words }
            } else {
                pack_bools(&fits(n, el::zip_broadcast(x.view(), y.view(), |x, y| x $op y))?)
            }
        }};
    }
    macro_rules! by_name {
        ($x:expr, $y:expr, $eq:ident $eq1:ident $gt:ident $gt1:ident $ge:ident $ge1:ident $lt:ident $lt1:ident $le:ident $le1:ident) => {
            match n.op_type.as_str() {
                "Equal" => compare!($x, $y, $eq, $eq1, ==),
                "Greater" => compare!($x, $y, $gt, $gt1, >),
                "GreaterOrEqual" => compare!($x, $y, $ge, $ge1, >=),
                "Less" => compare!($x, $y, $lt, $lt1, <),
                "LessOrEqual" => compare!($x, $y, $le, $le1, <=),
                _ => return Err(runtime(n, "no such comparison")),
            }
        };
    }
    Ok(vec![match (arg(a, 0, n)?, arg(a, 1, n)?) {
        (Value::F32(x), Value::F32(y)) => {
            by_name!(x, y, equal_f32_pair equal_f32 greater_f32_pair greater_f32
                greater_or_equal_f32_pair greater_or_equal_f32 less_f32_pair less_f32
                less_or_equal_f32_pair less_or_equal_f32)
        }
        (Value::I64(x), Value::I64(y)) => {
            by_name!(x, y, equal_i64_pair equal_i64 greater_i64_pair greater_i64
                greater_or_equal_i64_pair greater_or_equal_i64 less_i64_pair less_i64
                less_or_equal_i64_pair less_or_equal_i64)
        }
        _ => return Err(runtime(n, "two dtypes")),
    }])
}

fn do_prelu(a: &[&Value], n: &SourceNode) -> Out {
    let (x, slope) = (f32_arg(a, 0, n)?, f32_arg(a, 1, n)?);
    let (xs, slopes): (Vec<f32>, Vec<f32>) =
        (x.iter().copied().collect(), slope.iter().copied().collect());
    let y = nn::prelu(&xs, x.shape(), nn::Floats::F32(&slopes), slope.shape())?;
    Ok(vec![Value::F32(nn::to_array(y))])
}

// ── reductions ──────────────────────────────────────────────────────────────

/// `axes` as an attribute (before opset 18) or an input; absent or empty, all
/// axes, or none with `noop_with_empty_axes`.
fn reduce_axes(a: &[&Value], n: &SourceNode, rank: usize) -> Result<Vec<usize>, Refusal> {
    let axes = match n.attr("axes") {
        Some(Attr::Ints(v)) => v.clone(),
        _ => ints(a, 1, n)?.unwrap_or_default(),
    };
    if axes.is_empty() {
        let none = int_attr(n, "noop_with_empty_axes", 0) != 0;
        return Ok(if none { vec![] } else { (0..rank).collect() });
    }
    axes.iter().map(|&a| axis(n, a, rank)).collect()
}

fn dropped<T>(n: &SourceNode, mut y: ArrayD<T>, axes: &[usize]) -> ArrayD<T> {
    if int_attr(n, "keepdims", 1) == 0 {
        for d in (0..y.ndim()).rev().filter(|d| axes.contains(d)) {
            y = y.index_axis_move(Axis(d), 0);
        }
    }
    y
}

fn do_reduce_f32(a: &[&Value], n: &SourceNode) -> Out {
    let f = el::reduction(&n.op_type).ok_or_else(|| runtime(n, "no such fold"))?;
    let x = f32_arg(a, 0, n)?;
    let axes = reduce_axes(a, n, x.ndim())?;
    Ok(vec![Value::F32(dropped(
        n,
        f.apply(&[], x.view(), &axes),
        &axes,
    ))])
}

/// FALSE for constant axes, as an attribute or an input, that lie outside a
/// known rank. Where either is unknown, [`reduce_axes`] checks them at run time.
fn guard_axes(v: &NodeView) -> K3 {
    let Some(rank) = arg_shape(v, 0).map(|s| s.len()) else {
        return K3::True;
    };
    let axes = match v.node.attr("axes") {
        Some(Attr::Ints(a)) => Some(a.clone()),
        _ => v.consts.get(1).copied().flatten().and_then(Value::i64s),
    };
    if axes.is_some_and(|a| a.iter().any(|&a| norm_axis(a, rank).is_none())) {
        K3::False
    } else {
        K3::True
    }
}

/// `ReduceMean` over any axes, kept or dropped: the f64 sum of the mean over
/// one row, so a row fold of the node gives the same bits. Over no axes the
/// input is returned as it is: a sum would lose the sign of `-0.0`.
fn do_reduce_mean_f32(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?.as_standard_layout();
    let axes: Vec<i64> = reduce_axes(a, n, x.ndim())?
        .into_iter()
        .map(|d| d as i64)
        .collect();
    if axes.is_empty() {
        return Ok(vec![Value::F32(x.into_owned())]);
    }
    let flat = x
        .as_slice()
        .ok_or_else(|| runtime(n, "input is not contiguous"))?;
    let keep = int_attr(n, "keepdims", 1) != 0;
    let m = nn::reduce_mean_f32(flat, x.shape(), &axes, keep)?;
    Ok(vec![Value::F32(nn::to_array(m))])
}

fn do_reduce_extreme_i64(a: &[&Value], n: &SourceNode) -> Out {
    let (f, start): (fn(i64, i64) -> i64, i64) = match n.op_type.as_str() {
        "ReduceMax" => (i64::max, i64::MIN),
        _ => (i64::min, i64::MAX),
    };
    let x = i64_arg(a, 0, n)?;
    let axes = reduce_axes(a, n, x.ndim())?;
    let mut y = x.clone();
    for &d in &axes {
        y = y
            .fold_axis(Axis(d), start, |&s, &v| f(s, v))
            .insert_axis(Axis(d));
    }
    Ok(vec![Value::I64(dropped(n, y, &axes))])
}

/// The spatial axes, after batch and channel.
fn do_global_pool(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let f = match (n.op_type.as_str(), int_attr(n, "p", 2)) {
        ("GlobalMaxPool", _) => ReduceFn::Max,
        ("GlobalLpPool", 1) => ReduceFn::L1,
        ("GlobalLpPool", 2) => ReduceFn::L2,
        _ => return Err(runtime(n, "no such fold")),
    };
    let axes: Vec<usize> = (2..x.ndim()).collect();
    Ok(vec![Value::F32(f.apply(&[], x.view(), &axes))])
}

fn guard_p_1_or_2(v: &NodeView) -> K3 {
    match int_attr(v.node, "p", 2) {
        1 | 2 => K3::True,
        _ => K3::False,
    }
}

fn do_lp_normalization(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let f = match int_attr(n, "p", 2) {
        1 => ReduceFn::L1,
        2 => ReduceFn::L2,
        _ => return Err(runtime(n, "no such norm")),
    };
    let d = axis(n, int_attr(n, "axis", -1), x.ndim())?;
    let norm = f.apply(&[], x.view(), &[d]);
    let y = el::zip_broadcast(
        x.view(),
        norm.view(),
        |x, s| if s == 0.0 { 0.0 } else { x / s },
    );
    Ok(vec![Value::F32(fits(n, y)?)])
}

fn do_arg(a: &[&Value], n: &SourceNode) -> Out {
    let (max, last) = (
        n.op_type == "ArgMax",
        int_attr(n, "select_last_index", 0) != 0,
    );
    let v = arg(a, 0, n)?;
    let d = axis(n, int_attr(n, "axis", 0), v.shape().len())?;
    let y = match v {
        Value::F32(x) => el::arg_extreme(x.view(), d, max, last),
        Value::I64(x) => el::arg_extreme(x.view(), d, max, last),
        _ => return Err(runtime(n, "no order on this dtype")),
    };
    Ok(vec![Value::I64(dropped(n, fits(n, y)?, &[d]))])
}

fn do_cum_sum(a: &[&Value], n: &SourceNode) -> Out {
    let v = arg(a, 0, n)?;
    let d = ints(a, 1, n)?
        .filter(|v| v.len() == 1)
        .ok_or_else(|| runtime(n, "axis is not one integer"))?;
    let d = axis(n, d[0], v.shape().len())?;
    let (e, r) = (
        int_attr(n, "exclusive", 0) != 0,
        int_attr(n, "reverse", 0) != 0,
    );
    Ok(vec![match v {
        Value::F32(x) => {
            let y = el::running_sum(x.view(), d, e, r, f64::from, |v| v as f32);
            Value::F32(fits(n, y)?)
        }
        Value::I64(x) => {
            // Summed in i128; a sum that leaves i64 is refused.
            let left = std::cell::Cell::new(false);
            let y = el::running_sum(x.view(), d, e, r, i128::from, |v| {
                left.set(left.get() || i64::try_from(v).is_err());
                v as i64
            });
            if left.get() {
                return Err(runtime(n, "a sum outside i64"));
            }
            Value::I64(fits(n, y)?)
        }
        _ => return Err(runtime(n, "no sum on this dtype")),
    }])
}

fn do_hardmax(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let d = axis(n, int_attr(n, "axis", -1), x.ndim())?;
    let at = fits(n, el::arg_extreme(x.view(), d, true, false))?;
    let at = at.index_axis_move(Axis(d), 0);
    let y = el::one_hot(at.view(), x.shape()[d], d, 1.0, 0.0);
    Ok(vec![Value::F32(fits(n, y)?)])
}

/// The `axis` attribute (absent: `default`) lies inside a known rank.
fn guard_axis_attr(v: &NodeView, default: i64) -> K3 {
    match arg_shape(v, 0) {
        Some(s) if norm_axis(int_attr(v.node, "axis", default), s.len()).is_some() => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    }
}

fn guard_softmax_axis(v: &NodeView) -> K3 {
    guard_axis_attr(v, -1)
}

/// `Softmax` over any axis: `softmax_axis_f32` on rows, the axis moved last
/// and back.
fn do_softmax(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let d = axis(n, int_attr(n, "axis", -1), x.ndim())?;
    let last = x.ndim() - 1;
    let mut x = x.view();
    x.swap_axes(d, last);
    let len = x.shape()[last];
    let rows = x.len() / len.max(1);
    let flat = x
        .to_shape((rows, len))
        .map_err(|e| runtime(n, e.to_string()))?;
    let mut y = ndarray::Array2::<f32>::zeros((rows, len));
    lance_graph_onnx::bounded::softmax_axis_f32(flat.view(), y.view_mut(), Axis(1));
    let mut y = y
        .into_shape_with_order(x.raw_dim())
        .map_err(|e| runtime(n, e.to_string()))?;
    y.swap_axes(d, last);
    Ok(vec![Value::F32(y.as_standard_layout().into_owned())])
}

fn do_log_softmax(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let d = axis(n, int_attr(n, "axis", -1), x.ndim())?;
    let mut y = ArrayD::zeros(x.raw_dim());
    for (x, y) in x.lanes(Axis(d)).into_iter().zip(y.lanes_mut(Axis(d))) {
        lance_graph_onnx::bounded::log_softmax_f32(x, y);
    }
    Ok(vec![Value::F32(y)])
}

// ── gather ──────────────────────────────────────────────────────────────────

/// `Gather` over f32: the axis inside the rank and integer indices. Constant
/// indices are checked here against a known dimension, others when it runs.
fn guard_gather_f32(v: &NodeView) -> K3 {
    let k = guard_axis_attr(v, 0);
    if k != K3::True {
        return k;
    }
    match arg_dtype(v, 1) {
        Some(DType::I64 | DType::I32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    let shape = arg_shape(v, 0).expect("checked above");
    let d = norm_axis(int_attr(v.node, "axis", 0), shape.len()).expect("checked above");
    match (
        &shape[d],
        v.consts.get(1).copied().flatten().and_then(Value::i64s),
    ) {
        (Dim::Known(len), Some(ix)) if ix.iter().any(|&i| norm_axis(i, *len).is_none()) => {
            K3::False
        }
        _ => K3::True,
    }
}

/// `Gather` over f32 along any axis: whole rows of a matrix through
/// `gather_rows_f32`, anything else by `select`; then the shape of the indices
/// in place of the axis. An index outside `[-len, len)` is refused.
fn do_gather_f32(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let at = arg(a, 1, n)?;
    let ids = at
        .i64s()
        .ok_or_else(|| runtime(n, "indices are not integers"))?;
    let d = axis(n, int_attr(n, "axis", 0), x.ndim())?;
    let mut shape = x.shape()[..d].to_vec();
    shape.extend(at.shape());
    shape.extend(&x.shape()[d + 1..]);
    let y = if let (0, Ok(rows)) = (d, x.view().into_dimensionality::<ndarray::Ix2>()) {
        let mut y = ndarray::Array2::<f32>::zeros((ids.len(), rows.ncols()));
        lance_graph_onnx::gather_rows_f32(rows, &ids, y.view_mut())
            .map_err(|e| runtime(n, format!("{e:?}")))?;
        y.into_dyn()
    } else {
        let len = x.shape()[d];
        let ids: Vec<usize> = ids
            .iter()
            .map(|&i| {
                norm_axis(i, len)
                    .ok_or_else(|| runtime(n, format!("index {i} outside [-{len}, {len})")))
            })
            .collect::<Result<_, _>>()?;
        x.select(Axis(d), &ids)
    };
    let y = y
        .to_shape(IxDyn(&shape))
        .map_err(|e| runtime(n, e.to_string()))?
        .into_owned();
    Ok(vec![Value::F32(y)])
}

// ── shape ───────────────────────────────────────────────────────────────────

fn do_size(a: &[&Value], n: &SourceNode) -> Out {
    let len: usize = arg(a, 0, n)?.shape().iter().product();
    Ok(vec![Value::I64(ArrayD::from_elem(IxDyn(&[]), len as i64))])
}

fn do_split(a: &[&Value], n: &SourceNode) -> Out {
    let v = arg(a, 0, n)?;
    let shape = v.shape();
    let d = axis(n, int_attr(n, "axis", 0), shape.len())?;
    let parts = match ints(a, 1, n)? {
        Some(p) => p,
        None => {
            // Equal parts, the last one smaller if need be.
            let k = n.outputs.len().max(1);
            let each = shape[d].div_ceil(k);
            (0..k)
                .map(|i| each.min(shape[d].saturating_sub(i * each)) as i64)
                .collect()
        }
    };
    let total: Option<i64> = parts
        .iter()
        .try_fold(0, |s: i64, &p| (p >= 0).then(|| s.checked_add(p))?);
    if parts.len() != n.outputs.len() || total != Some(shape[d] as i64) {
        return Err(runtime(n, format!("{parts:?} does not split {}", shape[d])));
    }
    let mut at = 0isize;
    parts
        .iter()
        .map(|&p| {
            let part = Slice::from(at..at + p as isize);
            at += p as isize;
            Ok(any_type!(n, v, x => Ok(x.slice_axis(Axis(d), part).to_owned())))
        })
        .collect()
}

fn do_tile(a: &[&Value], n: &SourceNode) -> Out {
    let reps = ints(a, 1, n)?.unwrap_or_default();
    let reps: Option<Vec<usize>> = reps.iter().map(|&r| r.try_into().ok()).collect();
    let reps = reps.ok_or_else(|| runtime(n, "a negative repeat"))?;
    Ok(vec![
        any_type!(n, arg(a, 0, n)?, x => el::tile(x.view(), &reps)),
    ])
}

fn do_trilu(a: &[&Value], n: &SourceNode) -> Out {
    let k = ints(a, 1, n)?.map_or(Some(0), |v| v.first().copied());
    let k = k.ok_or_else(|| runtime(n, "an empty k"))?;
    let upper = int_attr(n, "upper", 1) != 0;
    Ok(vec![
        any_type!(n, arg(a, 0, n)?, x => el::triangle(x.view(), k, upper, Default::default())),
    ])
}

fn block(n: &SourceNode) -> usize {
    usize::try_from(int_attr(n, "blocksize", 0)).unwrap_or(0)
}

fn guard_depth_to_space(v: &NodeView) -> K3 {
    match text(v.node, "mode", "DCR") {
        "DCR" | "CRD" => K3::True,
        _ => K3::False,
    }
}

fn do_depth_to_space(a: &[&Value], n: &SourceNode) -> Out {
    let dcr = text(n, "mode", "DCR") == "DCR";
    Ok(vec![
        any_type!(n, arg(a, 0, n)?, x => el::depth_to_space(x.view(), block(n), dcr)),
    ])
}

fn do_space_to_depth(a: &[&Value], n: &SourceNode) -> Out {
    Ok(vec![
        any_type!(n, arg(a, 0, n)?, x => el::space_to_depth(x.view(), block(n))),
    ])
}

fn guard_pad(v: &NodeView) -> K3 {
    match text(v.node, "mode", "constant") {
        "constant" => K3::True,
        _ => K3::False,
    }
}

fn do_pad(a: &[&Value], n: &SourceNode) -> Out {
    let v = arg(a, 0, n)?;
    let shape = v.shape();
    let axes: Vec<usize> = match ints(a, 3, n)? {
        Some(v) => v
            .iter()
            .map(|&a| axis(n, a, shape.len()))
            .collect::<Result<_, _>>()?,
        None => (0..shape.len()).collect(),
    };
    let p = ints(a, 1, n)?.unwrap_or_default();
    if p.len() != 2 * axes.len() {
        return Err(runtime(n, format!("{} pads for {axes:?}", p.len())));
    }
    let mut pads = vec![[0usize; 2]; shape.len()];
    for (i, &d) in axes.iter().enumerate() {
        for (side, &p) in [p[i], p[i + axes.len()]].iter().enumerate() {
            pads[d][side] = usize::try_from(p).map_err(|_| runtime(n, "a negative pad"))?;
        }
    }
    let fill = has_input(n, 2).then(|| arg(a, 2, n)).transpose()?;
    macro_rules! pad {
        ($x:expr, $variant:ident) => {{
            let value = match fill {
                Some(Value::$variant(f)) if f.len() == 1 => f.iter().next().copied(),
                Some(_) => None,
                None => Some(Default::default()),
            };
            let value = value.ok_or_else(|| runtime(n, "a fill value of another kind"))?;
            let xs: Vec<_> = $x.iter().copied().collect();
            Value::$variant(nn::to_array(nn::pad(&xs, &shape, &pads, value)?))
        }};
    }
    Ok(vec![match v {
        Value::F32(x) => pad!(x, F32),
        Value::I32(x) => pad!(x, I32),
        Value::I64(x) => pad!(x, I64),
        Value::U8(x) => pad!(x, U8),
        Value::I8(x) => pad!(x, I8),
        Value::U32(x) => pad!(x, U32),
        Value::U64(x) => pad!(x, U64),
        Value::Bool { .. } => return Err(runtime(n, "no bool Pad")),
    }])
}

fn do_eye_like(a: &[&Value], n: &SourceNode) -> Out {
    let v = arg(a, 0, n)?;
    let &[rows, cols] = v.shape().as_slice() else {
        return Err(runtime(n, "not a matrix"));
    };
    let k = int_attr(n, "k", 0);
    let y = ndarray::Array2::from_shape_fn((rows, cols), |(i, j)| {
        j as i64 == (i as i64).saturating_add(k)
    });
    let to = match n.attr("dtype") {
        Some(Attr::Int(t)) => DType::from_onnx(*t as i32),
        _ => v.dtype(),
    };
    Ok(vec![cast(&pack_bools(&y.into_dyn()), to, n)?])
}

fn do_one_hot(a: &[&Value], n: &SourceNode) -> Out {
    let at = i64_arg(a, 0, n)?;
    let depth = match arg(a, 1, n)? {
        Value::F32(d) => d.iter().next().map(|&v| v as i64),
        d => d.i64s().and_then(|d| d.first().copied()),
    };
    let depth = depth
        .and_then(|d| usize::try_from(d).ok())
        .ok_or_else(|| runtime(n, "a bad depth"))?;
    let d = axis(n, int_attr(n, "axis", -1), at.ndim() + 1)?;
    Ok(vec![
        any_type!(n, arg(a, 2, n)?, v => match v.iter().copied().collect::<Vec<_>>()[..] {
            [off, on] => el::one_hot(at.view(), depth, d, on, off),
            _ => Err(el::TensorOpError::Length),
        }),
    ])
}

fn do_gather_nd(a: &[&Value], n: &SourceNode) -> Out {
    let at = i64_arg(a, 1, n)?;
    let batch = usize::try_from(int_attr(n, "batch_dims", 0)).unwrap_or(usize::MAX);
    if batch > at.ndim() {
        return Err(runtime(n, "a bad batch_dims"));
    }
    Ok(vec![
        any_type!(n, arg(a, 0, n)?, x => el::gather_nd(x.view(), at.view(), batch)),
    ])
}

/// How a scatter combines the old and the new element.
#[derive(Clone, Copy)]
enum Combine {
    New,
    Add,
    Mul,
    Max,
    Min,
}

fn combine_of(n: &SourceNode) -> Option<Combine> {
    Some(match text(n, "reduction", "none") {
        "none" => Combine::New,
        "add" => Combine::Add,
        "mul" => Combine::Mul,
        "max" => Combine::Max,
        "min" => Combine::Min,
        _ => return None,
    })
}

fn guard_scatter(v: &NodeView) -> K3 {
    combine_of(v.node).map_or(K3::False, |_| K3::True)
}

trait Combined: Copy {
    fn combine(how: Combine, old: Self, new: Self) -> Self;
}

macro_rules! combined {
    ($($t:ty: $add:expr, $mul:expr, $max:expr, $min:expr;)*) => {$(
        impl Combined for $t {
            fn combine(how: Combine, old: Self, new: Self) -> Self {
                match how {
                    Combine::New => new,
                    Combine::Add => $add(old, new),
                    Combine::Mul => $mul(old, new),
                    Combine::Max => $max(old, new),
                    Combine::Min => $min(old, new),
                }
            }
        }
    )*};
}
combined! {
    f32: |a: f32, b| a + b, |a: f32, b| a * b, |a: f32, b: f32| if b > a || b.is_nan() { b } else { a },
        |a: f32, b: f32| if b < a || b.is_nan() { b } else { a };
    i32: i32::wrapping_add, i32::wrapping_mul, i32::max, i32::min;
    i64: i64::wrapping_add, i64::wrapping_mul, i64::max, i64::min;
    u8: u8::wrapping_add, u8::wrapping_mul, u8::max, u8::min;
    i8: i8::wrapping_add, i8::wrapping_mul, i8::max, i8::min;
    u32: u32::wrapping_add, u32::wrapping_mul, u32::max, u32::min;
    u64: u64::wrapping_add, u64::wrapping_mul, u64::max, u64::min;
    bool: |a: bool, b| a | b, |a: bool, b| a & b, |a: bool, b| a | b, |a: bool, b| a & b;
}

fn do_scatter_elements(a: &[&Value], n: &SourceNode) -> Out {
    let how = combine_of(n).ok_or_else(|| runtime(n, "no such reduction"))?;
    let (x, at) = (arg(a, 0, n)?, i64_arg(a, 1, n)?);
    let d = axis(n, int_attr(n, "axis", 0), x.shape().len())?;
    Ok(vec![any_pair!(n, x, arg(a, 2, n)?, x, u =>
        el::scatter_elements(x.view(), at.view(), u.view(), d, |o, w| Combined::combine(how, o, w)))])
}

fn do_scatter_nd(a: &[&Value], n: &SourceNode) -> Out {
    let how = combine_of(n).ok_or_else(|| runtime(n, "no such reduction"))?;
    let at = i64_arg(a, 1, n)?;
    Ok(vec![any_pair!(n, arg(a, 0, n)?, arg(a, 2, n)?, x, u =>
        el::scatter_nd(x.view(), at.view(), u.view(), |o, w| Combined::combine(how, o, w)))])
}

fn do_nonzero(a: &[&Value], n: &SourceNode) -> Out {
    let y = match arg(a, 0, n)? {
        Value::F32(x) => el::nonzero(x.view(), |&v| v != 0.0),
        Value::I32(x) => el::nonzero(x.view(), |&v| v != 0),
        Value::I64(x) => el::nonzero(x.view(), |&v| v != 0),
        Value::U8(x) => el::nonzero(x.view(), |&v| v != 0),
        Value::I8(x) => el::nonzero(x.view(), |&v| v != 0),
        Value::U32(x) => el::nonzero(x.view(), |&v| v != 0),
        Value::U64(x) => el::nonzero(x.view(), |&v| v != 0),
        v => {
            let x = unpack_bools(v).ok_or_else(|| runtime(n, "bad bool tensor"))?;
            el::nonzero(x.view(), |&v| v)
        }
    };
    Ok(vec![Value::I64(y.into_dyn())])
}

fn do_compress(a: &[&Value], n: &SourceNode) -> Out {
    let keep = unpack_bools(arg(a, 1, n)?)
        .and_then(|k| k.into_dimensionality::<ndarray::Ix1>().ok())
        .ok_or_else(|| runtime(n, "condition is not a bool vector"))?;
    let v = arg(a, 0, n)?;
    let (v, d) = match n.attr("axis") {
        Some(Attr::Int(d)) => (v.clone(), axis(n, *d, v.shape().len())?),
        _ => (reshape_value(v, &[v.shape().iter().product()], n)?, 0),
    };
    Ok(vec![
        any_type!(n, &v, x => el::compress(x.view(), keep.view(), d)),
    ])
}

/// One of ONNX's `auto_pad` values, and not together with `pads`.
fn auto_pad_ok(n: &SourceNode) -> bool {
    pads_2d(n, [1; 2], [1; 2], [1; 2]).is_ok()
}

/// 2-D, `pads` or `auto_pad`, no dilation, one output.
fn guard_max_pool(v: &NodeView) -> K3 {
    let n = v.node;
    let ones = |name: &str| match n.attr(name) {
        Some(Attr::Ints(v)) => v.iter().all(|&d| d == 1),
        _ => true,
    };
    let two = |name: &str, len: usize, least: i64| match n.attr(name) {
        Some(Attr::Ints(v)) => v.len() == len && v.iter().all(|&d| d >= least),
        _ => name != "kernel_shape",
    };
    let shape = match arg_shape(v, 0) {
        Some(s) => s.len() == 4,
        None => return K3::Unknown,
    };
    let one_output = n.outputs.iter().skip(1).all(String::is_empty);
    let ok = shape
        && one_output
        && ones("dilations")
        && two("kernel_shape", 2, 1)
        && two("strides", 2, 1)
        && two("pads", 4, 0)
        && auto_pad_ok(n);
    if ok {
        K3::True
    } else {
        K3::False
    }
}

fn do_max_pool(a: &[&Value], n: &SourceNode) -> Out {
    let get = |name: &str, default: Vec<usize>| match n.attr(name) {
        Some(Attr::Ints(v)) => v.iter().map(|&v| v as usize).collect(),
        _ => default,
    };
    let x = f32_arg(a, 0, n)?;
    let (Ok(dims), Ok(window), Ok(stride)) = (
        <[usize; 4]>::try_from(x.shape()),
        <[usize; 2]>::try_from(get("kernel_shape", vec![])),
        <[usize; 2]>::try_from(get("strides", vec![1; 2])),
    ) else {
        return Err(runtime(n, "not a 2-D pool"));
    };
    let pads = pads_2d(n, [dims[2], dims[3]], window, stride)?;
    let spec = nn::MaxPool2d {
        layout: nn::Layout::Nchw,
        window,
        stride,
        pads,
        nan: nn::PoolNan::Ignore,
        activation: nn::Activation::None,
    };
    let xs: Vec<f32> = x.iter().copied().collect();
    let y = nn::max_pool2d(&spec, &xs, dims)?;
    Ok(vec![Value::F32(nn::to_array(y))])
}

// ── normalizations ────────────────────────────────────────────────────────────

const NORM_NUMERIC: Numeric = Numeric::Bounded(
    "f64 moment sums and final narrowing; within 4 ULP or 1.2e-7 of ORT 1.32 in tests",
);

fn norm_res<T>(n: &SourceNode, r: Result<T, lance_graph_onnx::Refusal>) -> Result<T, Refusal> {
    r.map_err(|e| runtime(n, format!("{e:?}")))
}

fn epsilon_of(n: &SourceNode) -> f32 {
    float(n, "epsilon").unwrap_or(1e-5)
}

fn do_layer_norm(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let scale = f32_arg(a, 1, n)?;
    let bias = match has_input(n, 2) {
        true => Some(f32_arg(a, 2, n)?),
        false => None,
    };
    let out = norm_res(
        n,
        lance_graph_onnx::norm::layer_normalization(
            x.view(),
            scale.view(),
            bias.map(|b| b.view()),
            int_attr(n, "axis", -1),
            epsilon_of(n),
        ),
    )?;
    // Return compact values for named slots only, in logical slot order:
    // OnnxGraph.outs, plan and fold all skip "" placeholders when pairing.
    let parts = [
        Value::F32(out.y),
        Value::F32(out.mean),
        Value::F32(out.inv_std_dev),
    ];
    Ok(n.outputs
        .iter()
        .zip(parts)
        .filter(|(slot, _)| !slot.is_empty())
        .map(|(_, v)| v)
        .collect())
}

fn do_rms_norm(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let scale = f32_arg(a, 1, n)?;
    Ok(vec![Value::F32(norm_res(
        n,
        lance_graph_onnx::norm::rms_normalization(
            x.view(),
            scale.view(),
            int_attr(n, "axis", -1),
            epsilon_of(n),
        ),
    )?)])
}

fn do_instance_norm(a: &[&Value], n: &SourceNode) -> Out {
    Ok(vec![Value::F32(norm_res(
        n,
        lance_graph_onnx::norm::instance_normalization(
            f32_arg(a, 0, n)?.view(),
            f32_arg(a, 1, n)?.view(),
            f32_arg(a, 2, n)?.view(),
            epsilon_of(n),
        ),
    )?)])
}

fn do_group_norm21(a: &[&Value], n: &SourceNode) -> Out {
    let groups = usize::try_from(int_attr(n, "num_groups", 0))
        .map_err(|_| runtime(n, "num_groups must be non-negative"))?;
    Ok(vec![Value::F32(norm_res(
        n,
        lance_graph_onnx::norm::group_normalization(
            f32_arg(a, 0, n)?.view(),
            f32_arg(a, 1, n)?.view(),
            f32_arg(a, 2, n)?.view(),
            groups,
            epsilon_of(n),
            true,
        ),
    )?)])
}

fn mvn_axes(n: &SourceNode) -> Vec<i64> {
    match n.attr("axes") {
        Some(Attr::Ints(v)) => v.clone(),
        _ => vec![0, 2, 3],
    }
}

fn do_mvn(a: &[&Value], n: &SourceNode) -> Out {
    Ok(vec![Value::F32(norm_res(
        n,
        lance_graph_onnx::norm::mean_variance_normalization(f32_arg(a, 0, n)?.view(), &mvn_axes(n)),
    )?)])
}

fn do_lrn(a: &[&Value], n: &SourceNode) -> Out {
    let size = usize::try_from(int_attr(n, "size", 0))
        .map_err(|_| runtime(n, "size must be non-negative"))?;
    Ok(vec![Value::F32(norm_res(
        n,
        lance_graph_onnx::norm::lrn(
            f32_arg(a, 0, n)?.view(),
            size,
            float(n, "alpha").unwrap_or(0.0001),
            float(n, "beta").unwrap_or(0.75),
            float(n, "bias").unwrap_or(1.0),
        ),
    )?)])
}

/// K3 over what the signature and shape facts decide; DO re-checks tensor values.
fn guard_normalization(v: &NodeView) -> K3 {
    let n = v.node;
    let one_out = n.outputs.len() == 1 && !n.outputs[0].is_empty();
    match n.op_type.as_str() {
        "LayerNormalization" => {
            if !(1..=3).contains(&n.outputs.len())
                || n.outputs[0].is_empty()
                || !has_input(n, 0)
                || !has_input(n, 1)
            {
                return K3::False;
            }
        }
        "RMSNormalization" => {
            if !one_out || !has_input(n, 0) || !has_input(n, 1) {
                return K3::False;
            }
        }
        "InstanceNormalization" => {
            if !one_out || !has_input(n, 0) || !has_input(n, 1) || !has_input(n, 2) {
                return K3::False;
            }
        }
        "GroupNormalization" => {
            if !one_out
                || !has_input(n, 0)
                || !has_input(n, 1)
                || !has_input(n, 2)
                || int_attr(n, "num_groups", 0) <= 0
            {
                return K3::False;
            }
        }
        "MeanVarianceNormalization" => {
            if !one_out || !has_input(n, 0) {
                return K3::False;
            }
        }
        "LRN" => {
            if !one_out || !has_input(n, 0) || int_attr(n, "size", 0) <= 0 {
                return K3::False;
            }
        }
        _ => return K3::False,
    }
    let Some(shape) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    let rank = shape.len();
    match n.op_type.as_str() {
        "LayerNormalization" | "RMSNormalization" => match norm_axis(int_attr(n, "axis", -1), rank)
        {
            Some(_) => K3::True,
            None => K3::False,
        },
        "InstanceNormalization" => {
            if rank < 3 {
                K3::False
            } else {
                K3::True
            }
        }
        "GroupNormalization" => {
            if rank < 2 {
                return K3::False;
            }
            let groups = int_attr(n, "num_groups", 1) as usize;
            match &shape[1] {
                Dim::Known(c) if c % groups != 0 => K3::False,
                Dim::Known(_) => K3::True,
                _ => K3::Unknown,
            }
        }
        "MeanVarianceNormalization" => {
            let axes = mvn_axes(n);
            if axes.is_empty() {
                return K3::False;
            }
            let mut seen = Vec::with_capacity(axes.len());
            for &a in &axes {
                let Some(ax) = norm_axis(a, rank) else {
                    return K3::False;
                };
                if seen.contains(&ax) {
                    return K3::False;
                }
                seen.push(ax);
            }
            K3::True
        }
        "LRN" => {
            if rank < 2 {
                K3::False
            } else {
                K3::True
            }
        }
        _ => K3::False,
    }
}

// ── quantized operators (step 2) ──────────────────────────────────────────────

const Q_SCALE_NUMERIC: Numeric = Numeric::Bounded(
    "integer (x - zp) times external f32 scale (one f32 multiply), or external f32 ratio in dynamic quantize; integer codes compared exactly",
);

fn codes_vec(v: &Value, n: &SourceNode) -> Result<Vec<i32>, Refusal> {
    match v {
        Value::U8(a) => Ok(a.iter().map(|&x| i32::from(x)).collect()),
        Value::I8(a) => Ok(a.iter().map(|&x| i32::from(x)).collect()),
        Value::I32(a) => Ok(a.iter().copied().collect()),
        other => Err(runtime(
            n,
            format!("expected integer codes, got {:?}", other.dtype()),
        )),
    }
}

fn code_kind(v: &Value, n: &SourceNode) -> Result<quant::EightBit, Refusal> {
    match v {
        Value::U8(_) => Ok(quant::EightBit::U8),
        Value::I8(_) => Ok(quant::EightBit::I8),
        other => Err(runtime(
            n,
            format!("expected u8 or i8, got {:?}", other.dtype()),
        )),
    }
}

fn codes_value(c: quant::Codes) -> Value {
    match c {
        quant::Codes::U8(a) => Value::U8(a),
        quant::Codes::I8(a) => Value::I8(a),
    }
}

fn scalar_f32_in(a: &[&Value], i: usize, n: &SourceNode) -> Result<f32, Refusal> {
    match arg(a, i, n)? {
        Value::F32(s) => norm_res(n, quant::scalar_scale(s.view())),
        _ => Err(runtime(n, format!("input {i} scale is not f32"))),
    }
}

fn scalar_code_in(a: &[&Value], i: usize, n: &SourceNode) -> Result<i32, Refusal> {
    let z = codes_vec(arg(a, i, n)?, n)?;
    if z.len() == 1 {
        Ok(z[0])
    } else {
        Err(runtime(
            n,
            format!(
                "input {i} must be a scalar zero point, got {} elements",
                z.len()
            ),
        ))
    }
}

fn opt_codes_in(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<Vec<i32>>, Refusal> {
    if has_input(n, i) {
        Ok(Some(codes_vec(arg(a, i, n)?, n)?))
    } else {
        Ok(None)
    }
}

fn conv_attrs_ok(n: &SourceNode) -> bool {
    let list_ok = |name: &str, len: usize, min: i64| match n.attr(name) {
        None => true,
        Some(Attr::Ints(v)) => v.len() == len && v.iter().all(|&d| d >= min),
        _ => false,
    };
    auto_pad(n).is_some()
        && int_attr(n, "group", 1) > 0
        && list_ok("pads", 4, 0)
        && list_ok("strides", 2, 1)
        && list_ok("dilations", 2, 1)
        && list_ok("kernel_shape", 2, 1)
}

fn conv_int_spec(
    n: &SourceNode,
    x_shape: [usize; 4],
    w_shape: &[usize],
) -> Result<quant::IntConvSpec, Refusal> {
    if w_shape.len() != 4 {
        return Err(runtime(n, "integer conv weights must be rank 4"));
    }
    let list = |name: &str, def: Vec<usize>| -> Vec<usize> {
        match n.attr(name) {
            Some(Attr::Ints(v)) => v.iter().map(|&d| d as usize).collect(),
            _ => def,
        }
    };
    let strides: [usize; 2] = list("strides", vec![1; 2])
        .try_into()
        .map_err(|_| runtime(n, "strides"))?;
    let dilations: [usize; 2] = list("dilations", vec![1; 2])
        .try_into()
        .map_err(|_| runtime(n, "dilations"))?;
    let kernel: [usize; 2] = list("kernel_shape", vec![w_shape[2], w_shape[3]])
        .try_into()
        .map_err(|_| runtime(n, "kernel_shape"))?;
    let group = int_attr(n, "group", 1);
    if group <= 0 || !conv_attrs_ok(n) {
        return Err(runtime(n, "invalid integer conv attributes"));
    }
    let span = |d: usize| (dilations[d] * kernel[d].saturating_sub(1)).saturating_add(1);
    let pads = pads_2d(n, [x_shape[2], x_shape[3]], [span(0), span(1)], strides)?;
    Ok(quant::IntConvSpec {
        groups: group as usize,
        pads,
        strides,
        dilations,
        kernel,
    })
}

fn arg_dtype(v: &NodeView, i: usize) -> Option<DType> {
    v.args.get(i).copied().flatten().and_then(|f| f.dtype)
}

/// Scale shape for QuantizeLinear / DequantizeLinear: scalar (0-d or `[1]`, axis
/// ignored) or 1-D `[D_axis]`. Never `K3::True` on an unknown dimension.
fn q_scale_shape_k3(v: &NodeView, rank: usize, axis: i64) -> K3 {
    let Some(sd) = arg_shape(v, 1) else {
        return K3::Unknown;
    };
    if sd.is_empty() {
        return K3::True;
    }
    if sd.len() != 1 {
        return K3::False;
    }
    if matches!(sd[0], Dim::Known(1)) {
        return K3::True;
    }
    let Some(ax) = norm_axis(axis, rank) else {
        return K3::False;
    };
    let Some(xd) = arg_shape(v, 0).and_then(|s| s.get(ax)) else {
        return K3::Unknown;
    };
    match (&sd[0], xd) {
        (Dim::Known(a), Dim::Known(b)) => {
            if a == b {
                K3::True
            } else {
                K3::False
            }
        }
        _ => K3::Unknown,
    }
}

/// The scale's shape: a scalar, one value per index of `axis`, or, with a
/// `block_size`, `x`'s shape with `axis` counted in blocks.
fn q_params_k3(v: &NodeView) -> K3 {
    let Some(x) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    let axis = int_attr(v.node, "axis", 1);
    let block = match usize::try_from(int_attr(v.node, "block_size", 0)) {
        Ok(0) => return q_scale_shape_k3(v, x.len(), axis),
        Ok(b) => b,
        Err(_) => return K3::False,
    };
    let Some(ax) = norm_axis(axis, x.len()) else {
        return K3::False;
    };
    let fits = |i: usize| match arg_shape(v, i) {
        None => K3::Unknown,
        Some(s) if s.len() != x.len() => K3::False,
        Some(s) => x
            .iter()
            .zip(s)
            .enumerate()
            .fold(K3::True, |k, (d, pair)| match pair {
                (Dim::Known(x), Dim::Known(s)) => {
                    let want = if d == ax { x.div_ceil(block) } else { *x };
                    if *s != want {
                        return K3::False;
                    }
                    k
                }
                _ if k == K3::False => k,
                _ => K3::Unknown,
            }),
    };
    match (fits(1), has_input(v.node, 2).then(|| fits(2))) {
        (K3::False, _) | (_, Some(K3::False)) => K3::False,
        (K3::True, None | Some(K3::True)) => K3::True,
        _ => K3::Unknown,
    }
}

fn guard_quantize_linear(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::F32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    if has_input(n, 2) {
        match arg_dtype(v, 2) {
            Some(DType::U8 | DType::I8) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    // 0 is unset, 1 is f32, 2 is u8, 3 is i8. With both a zero point and
    // `output_dtype`, ONNX wants the same type twice.
    let named = int_attr(n, "output_dtype", 0);
    let code = match arg_dtype(v, 2) {
        Some(DType::I8) if has_input(n, 2) => 3,
        Some(_) if has_input(n, 2) => 2,
        _ => named,
    };
    if !matches!(named, 0 | 2 | 3)
        || (named != 0 && named != code)
        || !matches!(int_attr(n, "precision", 0), 0 | 1)
    {
        return K3::False;
    }
    q_params_k3(v)
}

fn block_size(n: &SourceNode) -> Result<usize, Refusal> {
    usize::try_from(int_attr(n, "block_size", 0)).map_err(|_| runtime(n, "negative block_size"))
}

fn do_quantize_linear(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let s = match arg(a, 1, n)? {
        Value::F32(s) => s,
        _ => return Err(runtime(n, "y_scale is not f32")),
    };
    let out_kind = if has_input(n, 2) {
        code_kind(arg(a, 2, n)?, n)?
    } else if int_attr(n, "output_dtype", 0) == 3 {
        quant::EightBit::I8
    } else {
        quant::EightBit::U8
    };
    let zp = opt_codes_in(a, 2, n)?;
    let axis = int_attr(n, "axis", 1);
    let block = block_size(n)?;
    let y = norm_res(
        n,
        quant::quantize_linear(x.view(), s.view(), zp, axis, block, out_kind),
    )?;
    Ok(vec![codes_value(quant::codes_to_output(y, out_kind))])
}

fn guard_dequantize_linear(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::U8 | DType::I8 | DType::I32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    match arg_dtype(v, 1) {
        Some(DType::F32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    if !matches!(int_attr(n, "output_dtype", 0), 0 | 1) {
        return K3::False;
    }
    q_params_k3(v)
}

fn do_dequantize_linear(a: &[&Value], n: &SourceNode) -> Out {
    let xv = arg(a, 0, n)?;
    let xs = xv.shape();
    let xc = codes_vec(xv, n)?;
    let (sc, sshape) = match arg(a, 1, n)? {
        Value::F32(s) => (s.iter().copied().collect::<Vec<_>>(), s.shape().to_vec()),
        _ => return Err(runtime(n, "x_scale is not f32")),
    };
    let zp = opt_codes_in(a, 2, n)?;
    let y = norm_res(
        n,
        quant::dequantize_linear(
            &xc,
            &xs,
            &sc,
            &sshape,
            zp,
            int_attr(n, "axis", 1),
            block_size(n)?,
        ),
    )?;
    Ok(vec![Value::F32(y)])
}

fn guard_dynamic_quantize_linear(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.len() != 3 || n.outputs.iter().any(String::is_empty) || !has_input(n, 0) {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::F32) => K3::True,
        Some(_) => K3::False,
        None => K3::Unknown,
    }
}

fn do_dynamic_quantize_linear(a: &[&Value], n: &SourceNode) -> Out {
    let x = f32_arg(a, 0, n)?;
    let (y, scale, zp) = norm_res(n, quant::dynamic_quantize_linear(x.view()))?;
    Ok(vec![
        Value::U8(y),
        Value::F32(ArrayD::from_elem(IxDyn(&[]), scale)),
        Value::U8(ArrayD::from_elem(IxDyn(&[]), zp)),
    ])
}

/// `[.., M, K]` by `[.., K, N]`, both of rank 2 or more.
fn matmul_shapes_k3(a: &[Dim], b: &[Dim]) -> K3 {
    if a.len() < 2 || b.len() < 2 {
        return K3::False;
    }
    // The inner dimension is equal; the leading ones broadcast.
    let (la, lb) = (&a[..a.len() - 2], &b[..b.len() - 2]);
    let inner = match (&a[a.len() - 1], &b[b.len() - 2]) {
        (Dim::Known(ka), Dim::Known(kb)) if ka == kb => K3::True,
        (Dim::Known(_), Dim::Known(_)) => K3::False,
        _ => K3::Unknown,
    };
    let lead = la.iter().rev().zip(lb.iter().rev()).map(|pair| match pair {
        (Dim::Known(1), _) | (_, Dim::Known(1)) => K3::True,
        (Dim::Known(x), Dim::Known(y)) if x == y => K3::True,
        (Dim::Known(_), Dim::Known(_)) => K3::False,
        _ => K3::Unknown,
    });
    lead.fold(inner, |all, one| match (all, one) {
        (K3::False, _) | (_, K3::False) => K3::False,
        (K3::Unknown, _) | (_, K3::Unknown) => K3::Unknown,
        _ => K3::True,
    })
}

fn guard_mm_integer(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::U8 | DType::I8) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    for i in [2usize, 3] {
        if has_input(n, i) {
            match arg_dtype(v, i) {
                Some(DType::U8 | DType::I8 | DType::I32) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
    }
    let (Some(a), Some(b)) = (arg_shape(v, 0), arg_shape(v, 1)) else {
        return K3::Unknown;
    };
    matmul_shapes_k3(a, b)
}

fn do_matmul_integer(a: &[&Value], n: &SourceNode) -> Out {
    let (x, w) = (arg(a, 0, n)?, arg(a, 1, n)?);
    let zero_point = |i: usize| -> Result<Option<quant::ZeroPoint>, Refusal> {
        let codes = opt_codes_in(a, i, n)?;
        codes.map(|z| Ok((arg(a, i, n)?.shape(), z))).transpose()
    };
    let y = quant::matmul_integer(
        &codes_vec(x, n)?,
        &x.shape(),
        code_kind(x, n)?,
        &codes_vec(w, n)?,
        &w.shape(),
        code_kind(w, n)?,
        zero_point(2)?,
        zero_point(3)?,
    );
    let y = norm_res(n, y)?;
    Ok(vec![Value::I32(y)])
}

fn guard_conv_integer(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty())
        || !has_input(n, 0)
        || !has_input(n, 1)
        || !conv_attrs_ok(n)
        || !auto_pad_ok(n)
    {
        return K3::False;
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::U8 | DType::I8) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    for i in [2usize, 3] {
        if has_input(n, i) {
            match arg_dtype(v, i) {
                Some(DType::U8 | DType::I8) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
    }
    let (Some(x), Some(w)) = (arg_shape(v, 0), arg_shape(v, 1)) else {
        return K3::Unknown;
    };
    if x.len() != 4 || w.len() != 4 {
        return K3::False;
    }
    K3::True
}

fn do_conv_integer(a: &[&Value], n: &SourceNode) -> Out {
    let xv = arg(a, 0, n)?;
    let wv = arg(a, 1, n)?;
    let x_dims: [usize; 4] = xv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "x must be rank 4"))?;
    let w_dims: [usize; 4] = wv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "w must be rank 4"))?;
    let spec = conv_int_spec(n, x_dims, &w_dims)?;
    let zx = if has_input(n, 2) {
        scalar_code_in(a, 2, n)?
    } else {
        0
    };
    let zw = opt_codes_in(a, 3, n)?.unwrap_or_else(|| vec![0]);
    let (acc, od) = norm_res(
        n,
        quant::conv_integer_core(
            &codes_vec(xv, n)?,
            x_dims,
            code_kind(xv, n)?,
            &codes_vec(wv, n)?,
            w_dims,
            code_kind(wv, n)?,
            zx,
            &zw,
            &spec,
        ),
    )?;
    let y =
        ArrayD::from_shape_vec(IxDyn(&od), acc).map_err(|_| runtime(n, "bad conv output shape"))?;
    Ok(vec![Value::I32(y)])
}

fn scalar_shape_k3(s: Option<&Vec<Dim>>) -> K3 {
    match s {
        None => K3::Unknown,
        Some(s) if s.is_empty() => K3::True,
        Some(s) if s.len() == 1 && matches!(s[0], Dim::Known(1)) => K3::True,
        Some(s) if s.iter().all(|d| matches!(d, Dim::Known(_))) => K3::False,
        _ => K3::Unknown,
    }
}

fn guard_qmm(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !(0..8).all(|i| has_input(n, i)) {
        return K3::False;
    }
    for i in [0usize, 3, 7] {
        match arg_dtype(v, i) {
            Some(DType::U8 | DType::I8) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    for i in [1usize, 4, 6] {
        match arg_dtype(v, i) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    let (Some(a), Some(b)) = (arg_shape(v, 0), arg_shape(v, 3)) else {
        return K3::Unknown;
    };
    let shapes = matmul_shapes_k3(a, b);
    if shapes == K3::False {
        return shapes;
    }
    let (ra, rb) = (a.len(), b.len());
    let one = Dim::Known(1);
    // The shape with 1 at position `at`: a value per row or per column.
    let with_one = |s: &[Dim], at: usize| {
        let mut s = s.to_vec();
        s[at] = one.clone();
        s
    };
    // The product's shape. Where a leading dimension is not decided yet, the
    // plan is not made either.
    let rank = ra.max(rb);
    let lead = |s: &[Dim], d: usize| (d + s.len()).checked_sub(rank).map(|i| s[i].clone());
    let mut y: Vec<Dim> = (0..rank - 2)
        .map(|d| match (lead(a, d), lead(b, d)) {
            (Some(x), Some(y)) if x == one => y,
            (Some(x), _) => x,
            (None, y) => y.unwrap_or(Dim::Known(1)),
        })
        .collect();
    y.extend([a[ra - 2].clone(), b[rb - 1].clone()]);
    let all = [
        q_param_k3(v, 1, &[vec![a[ra - 2].clone()], with_one(a, ra - 1)]),
        q_param_k3(v, 4, &[vec![b[rb - 1].clone()], with_one(b, rb - 2)]),
        q_param_k3(v, 6, &[with_one(&y, rank - 1), with_one(&y, rank - 2)]),
        shapes,
    ];
    if all.contains(&K3::False) {
        K3::False
    } else if all.contains(&K3::Unknown) {
        K3::Unknown
    } else {
        K3::True
    }
}

/// A scale at input `i` and the zero point after it: one value each, or both of
/// the same one of `shapes`.
fn q_param_k3(v: &NodeView, i: usize, shapes: &[Vec<Dim>]) -> K3 {
    let (Some(s), Some(z)) = (arg_shape(v, i), arg_shape(v, i + 1)) else {
        return K3::Unknown;
    };
    let known = |s: &[Dim]| s.iter().all(|d| matches!(d, Dim::Known(_)));
    let single = |s: &[Dim]| s.iter().all(|d| *d == Dim::Known(1));
    if (single(s) && single(z)) || (s == z && shapes.contains(s)) {
        K3::True
    } else if known(s) && known(z) && shapes.iter().all(|s| known(s)) {
        K3::False
    } else {
        K3::Unknown
    }
}

fn do_qlinear_matmul(a: &[&Value], n: &SourceNode) -> Out {
    let (x, w) = (arg(a, 0, n)?, arg(a, 3, n)?);
    let out_kind = code_kind(arg(a, 7, n)?, n)?;
    let scale = |i: usize| match arg(a, i, n)? {
        Value::F32(s) => Ok((s.shape().to_vec(), s.iter().copied().collect())),
        _ => Err(runtime(n, "a scale is not f32")),
    };
    let zero_point = |i: usize| -> Result<quant::ZeroPoint, Refusal> {
        let z = arg(a, i, n)?;
        Ok((z.shape(), codes_vec(z, n)?))
    };
    let c = quant::qlinear_matmul(
        &codes_vec(x, n)?,
        &x.shape(),
        &codes_vec(w, n)?,
        &w.shape(),
        code_kind(x, n)?,
        code_kind(w, n)?,
        scale(1)?,
        zero_point(2)?,
        scale(4)?,
        zero_point(5)?,
        scale(6)?,
        zero_point(7)?,
        out_kind,
    );
    Ok(vec![codes_value(norm_res(n, c)?)])
}

fn guard_qlinear_conv(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty())
        || !(0..8).all(|i| has_input(n, i))
        || !conv_attrs_ok(n)
        || !auto_pad_ok(n)
    {
        return K3::False;
    }
    for i in [0usize, 3, 7] {
        match arg_dtype(v, i) {
            Some(DType::U8 | DType::I8) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    for i in [1usize, 4, 6] {
        match arg_dtype(v, i) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    for i in [2usize, 7] {
        let k = scalar_shape_k3(arg_shape(v, i));
        if k != K3::True {
            return k;
        }
    }
    if has_input(n, 8) {
        match arg_dtype(v, 8) {
            Some(DType::I32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    let (Some(x), Some(w)) = (arg_shape(v, 0), arg_shape(v, 3)) else {
        return K3::Unknown;
    };
    if x.len() != 4 || w.len() != 4 {
        return K3::False;
    }
    K3::True
}

fn do_qlinear_conv(a: &[&Value], n: &SourceNode) -> Out {
    let xv = arg(a, 0, n)?;
    let wv = arg(a, 3, n)?;
    let x_dims: [usize; 4] = xv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "x must be rank 4"))?;
    let w_dims: [usize; 4] = wv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "w must be rank 4"))?;
    let m = w_dims[0];
    let spec = conv_int_spec(n, x_dims, &w_dims)?;
    let zx = scalar_code_in(a, 2, n)?;
    let zw = codes_vec(arg(a, 5, n)?, n)?;
    let yk = code_kind(arg(a, 7, n)?, n)?;
    let ws: Vec<f32> = match arg(a, 4, n)? {
        Value::F32(s) => s.iter().copied().collect(),
        _ => return Err(runtime(n, "w_scale is not f32")),
    };
    if ws.len() != 1 && ws.len() != m {
        return Err(runtime(n, "w_scale must be scalar or 1-D [M]"));
    }
    let bias = if has_input(n, 8) {
        match arg(a, 8, n)? {
            Value::I32(b) => Some(b.iter().copied().collect::<Vec<_>>()),
            _ => return Err(runtime(n, "QLinearConv bias must be int32")),
        }
    } else {
        None
    };
    let (acc, od) = norm_res(
        n,
        quant::conv_integer_core(
            &codes_vec(xv, n)?,
            x_dims,
            code_kind(xv, n)?,
            &codes_vec(wv, n)?,
            w_dims,
            code_kind(wv, n)?,
            zx,
            &zw,
            &spec,
        ),
    )?;
    let y = quant::qlinear_conv_requant(
        &acc,
        od,
        bias.as_deref(),
        scalar_f32_in(a, 1, n)?,
        &ws,
        yk,
        scalar_code_in(a, 7, n)?,
        scalar_f32_in(a, 6, n)?,
    );
    Ok(vec![codes_value(norm_res(n, y)?)])
}

// ── shapes, selection, search and spatial resampling (step 3) ────────────────

const SPATIAL_NUMERIC: Numeric = Numeric::Bounded(
    "scatter adjoint sums or f32/f64 interpolation weights narrowed once to f32; within 4 ULP or 1.2e-7 of ORT",
);

use lance_graph_onnx::resample as rs;
use lance_graph_onnx::select_bits as sb;
use lance_graph_onnx::signal as sg;

fn scalar_i64_arg(a: &[&Value], i: usize, n: &SourceNode) -> Result<i64, Refusal> {
    match arg(a, i, n)? {
        Value::I64(v) if v.len() == 1 => Ok(v.iter().next().copied().unwrap_or(0)),
        _ => Err(runtime(
            n,
            format!("input {i} must be a length-1 int64 tensor"),
        )),
    }
}

fn opt_i64_scalar(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<i64>, Refusal> {
    if has_input(n, i) {
        Ok(Some(scalar_i64_arg(a, i, n)?))
    } else {
        Ok(None)
    }
}

fn opt_f32_scalar(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<f32>, Refusal> {
    if !has_input(n, i) {
        return Ok(None);
    }
    match arg(a, i, n)? {
        Value::F32(v) if v.len() == 1 => Ok(v.iter().next().copied()),
        _ => Err(runtime(
            n,
            format!("input {i} must be a length-1 f32 tensor"),
        )),
    }
}

fn do_top_k(a: &[&Value], n: &SourceNode) -> Out {
    let xv = arg(a, 0, n)?;
    let k_i = scalar_i64_arg(a, 1, n)?;
    let k = usize::try_from(k_i).map_err(|_| runtime(n, "negative TopK k"))?;
    let axis = int_attr(n, "axis", -1);
    let largest = match int_attr(n, "largest", 1) {
        1 => true,
        0 => false,
        _ => return Err(runtime(n, "largest must be 0 or 1")),
    };
    let ax =
        norm_axis(axis, xv.shape().len()).ok_or_else(|| runtime(n, "TopK axis out of range"))?;
    match xv {
        Value::F32(arr) => {
            if arr.iter().any(|v| v.is_nan()) {
                return Err(runtime(n, "TopK f32 NaN not admitted"));
            }
            let flat: Vec<f32> = arr.iter().copied().collect();
            let r = sb::top_k(&flat, arr.shape(), ax, k, largest, |a: f32, b: f32| {
                if a < b {
                    std::cmp::Ordering::Less
                } else if a > b {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .map_err(|e| runtime(n, format!("{e:?}")))?;
            let v = ArrayD::from_shape_vec(IxDyn(&r.shape), r.values)
                .map_err(|_| runtime(n, "top_k values"))?;
            let ix = ArrayD::from_shape_vec(IxDyn(&r.shape), r.indices)
                .map_err(|_| runtime(n, "top_k indices"))?;
            Ok(vec![Value::F32(v), Value::I64(ix)])
        }
        Value::I32(arr) => {
            let flat: Vec<i32> = arr.iter().copied().collect();
            let r = sb::top_k(&flat, arr.shape(), ax, k, largest, |a: i32, b: i32| {
                a.cmp(&b)
            })
            .map_err(|e| runtime(n, format!("{e:?}")))?;
            Ok(vec![
                Value::I32(
                    ArrayD::from_shape_vec(IxDyn(&r.shape), r.values)
                        .map_err(|_| runtime(n, "top_k values"))?,
                ),
                Value::I64(
                    ArrayD::from_shape_vec(IxDyn(&r.shape), r.indices)
                        .map_err(|_| runtime(n, "top_k indices"))?,
                ),
            ])
        }
        Value::I64(arr) => {
            let flat: Vec<i64> = arr.iter().copied().collect();
            let r = sb::top_k(&flat, arr.shape(), ax, k, largest, |a: i64, b: i64| {
                a.cmp(&b)
            })
            .map_err(|e| runtime(n, format!("{e:?}")))?;
            Ok(vec![
                Value::I64(
                    ArrayD::from_shape_vec(IxDyn(&r.shape), r.values)
                        .map_err(|_| runtime(n, "top_k values"))?,
                ),
                Value::I64(
                    ArrayD::from_shape_vec(IxDyn(&r.shape), r.indices)
                        .map_err(|_| runtime(n, "top_k indices"))?,
                ),
            ])
        }
        _ => Err(runtime(n, "TopK dtype not registered")),
    }
}

fn guard_top_k(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.len() != 2
        || n.outputs.iter().any(String::is_empty)
        || !has_input(n, 0)
        || !has_input(n, 1)
    {
        return K3::False;
    }
    if !matches!(int_attr(n, "largest", 1), 0 | 1) {
        return K3::False;
    }
    let Some(xs) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    if xs.is_empty() || norm_axis(int_attr(n, "axis", -1), xs.len()).is_none() {
        return K3::False;
    }
    match arg_shape(v, 1) {
        Some(ks) if ks.len() == 1 => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    match (
        xs.get(norm_axis(int_attr(n, "axis", -1), xs.len()).unwrap_or(0)),
        v.consts.get(1).copied().flatten().and_then(Value::i64s),
    ) {
        (Some(Dim::Known(d)), Some(ka)) if ka.len() == 1 => {
            if ka[0] >= 1 && ka[0] <= *d as i64 {
                K3::True
            } else {
                K3::False
            }
        }
        _ => K3::True,
    }
}

fn guard_scatter_legacy(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty())
        || !has_input(n, 0)
        || !has_input(n, 1)
        || !has_input(n, 2)
    {
        return K3::False;
    }
    let Some(xs) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    if norm_axis(int_attr(n, "axis", 0), xs.len()).is_none() {
        return K3::False;
    }
    match arg_dtype(v, 1) {
        Some(DType::I64 | DType::I32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    match (arg_dtype(v, 0), arg_dtype(v, 2)) {
        (Some(a), Some(b)) if a == b => K3::True,
        (Some(_), Some(_)) => K3::False,
        _ => K3::Unknown,
    }
}

fn do_scatter_legacy(a: &[&Value], n: &SourceNode) -> Out {
    let x = arg(a, 0, n)?;
    let at_v = arg(a, 1, n)?;
    let d = axis(n, int_attr(n, "axis", 0), x.shape().len())?;
    let at_owned: ArrayD<i64>;
    let at_view = match at_v {
        Value::I64(arr) => arr.view(),
        Value::I32(arr) => {
            at_owned = arr.mapv(i64::from);
            at_owned.view()
        }
        _ => return Err(runtime(n, "Scatter indices must be int32 or int64")),
    };
    Ok(vec![any_pair!(n, x, arg(a, 2, n)?, xv, uv =>
        el::scatter_elements(xv.view(), at_view, uv.view(), d, |_, w| w))])
}

fn guard_bit_shift(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    match n.attr("direction") {
        Some(Attr::Str(d)) if d == "LEFT" || d == "RIGHT" => {}
        _ => return K3::False,
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::U8 | DType::U32 | DType::U64) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    match (arg_dtype(v, 0), arg_dtype(v, 1)) {
        (Some(a), Some(b)) if a != b => return K3::False,
        _ => {}
    }
    match (arg_shape(v, 0), arg_shape(v, 1)) {
        (Some(a), Some(b)) => {
            if a.len() != b.len() {
                return K3::False;
            }
            for (da, db) in a.iter().zip(b.iter()) {
                match (da, db) {
                    (Dim::Known(x), Dim::Known(y)) if x == y => {}
                    (Dim::Known(_), Dim::Known(_)) => return K3::False,
                    _ => return K3::Unknown,
                }
            }
            K3::True
        }
        _ => K3::Unknown,
    }
}

fn do_bit_shift(a: &[&Value], n: &SourceNode) -> Out {
    let right = text(n, "direction", "") == "RIGHT";
    match (arg(a, 0, n)?, arg(a, 1, n)?) {
        (Value::U8(x), Value::U8(b)) if x.shape() == b.shape() => {
            let xf: Vec<u8> = x.iter().copied().collect();
            let bf: Vec<u8> = b.iter().copied().collect();
            Ok(vec![Value::U8(
                ArrayD::from_shape_vec(
                    IxDyn(x.shape()),
                    sb::bit_shift(&xf, &bf, 8, right, u64::from, |v| v as u8),
                )
                .map_err(|_| runtime(n, "bitshift shape"))?,
            )])
        }
        (Value::U32(x), Value::U32(b)) if x.shape() == b.shape() => {
            let xf: Vec<u32> = x.iter().copied().collect();
            let bf: Vec<u32> = b.iter().copied().collect();
            Ok(vec![Value::U32(
                ArrayD::from_shape_vec(
                    IxDyn(x.shape()),
                    sb::bit_shift(&xf, &bf, 32, right, u64::from, |v| v as u32),
                )
                .map_err(|_| runtime(n, "bitshift shape"))?,
            )])
        }
        (Value::U64(x), Value::U64(b)) if x.shape() == b.shape() => {
            let xf: Vec<u64> = x.iter().copied().collect();
            let bf: Vec<u64> = b.iter().copied().collect();
            Ok(vec![Value::U64(
                ArrayD::from_shape_vec(
                    IxDyn(x.shape()),
                    sb::bit_shift(&xf, &bf, 64, right, u64::from, |v| v),
                )
                .map_err(|_| runtime(n, "bitshift shape"))?,
            )])
        }
        _ => Err(runtime(
            n,
            "BitShift operands must be equal-shaped u8, u32 or u64",
        )),
    }
}

fn guard_nms(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    if has_input(n, 2) {
        match arg_dtype(v, 2) {
            Some(DType::I64) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    let (Some(b), Some(s)) = (arg_shape(v, 0), arg_shape(v, 1)) else {
        return K3::Unknown;
    };
    if b.len() != 3 || s.len() != 3 {
        return K3::False;
    }
    match b[2] {
        Dim::Known(4) => K3::True,
        Dim::Known(_) => K3::False,
        _ => K3::Unknown,
    }
}

fn do_nms(a: &[&Value], n: &SourceNode) -> Out {
    let (bv, sv) = (f32_arg(a, 0, n)?, f32_arg(a, 1, n)?);
    let bd: [usize; 3] = bv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "NMS boxes must be rank 3"))?;
    let sd: [usize; 3] = sv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "NMS scores must be rank 3"))?;
    let maxp = opt_i64_scalar(a, 2, n)?.unwrap_or(0);
    let maxp =
        usize::try_from(maxp).map_err(|_| runtime(n, "negative max_output_boxes_per_class"))?;
    let iou_th = opt_f32_scalar(a, 3, n)?.unwrap_or(0.0);
    let sth = opt_f32_scalar(a, 4, n)?;
    let out = norm_res(
        n,
        sb::non_max_suppression(
            &bv.iter().copied().collect::<Vec<_>>(),
            &sv.iter().copied().collect::<Vec<_>>(),
            bd,
            sd,
            maxp,
            iou_th,
            sth,
        ),
    )?;
    let count = out.len() / 3;
    let y = ArrayD::from_shape_vec(IxDyn(&[count, 3]), out)
        .map_err(|_| runtime(n, "NMS output shape"))?;
    Ok(vec![Value::I64(y)])
}

fn ct_attrs_ok(n: &SourceNode, w_shape: &[usize]) -> bool {
    let ok_list = |name: &str, len: usize, min: i64| match n.attr(name) {
        None => true,
        Some(Attr::Ints(v)) => v.len() == len && v.iter().all(|&x| x >= min),
        _ => false,
    };
    // With an `output_shape`, ONNX ignores `pads`, whatever `auto_pad` says.
    conv_attrs_ok(n)
        && (n.attr("output_shape").is_some() || auto_pad_ok(n))
        && ok_list("output_padding", 2, 0)
        && match n.attr("output_shape") {
            None => true,
            Some(Attr::Ints(v)) => v.len() == 2 && v.iter().all(|&d| d > 0),
            _ => false,
        }
        && match n.attr("kernel_shape") {
            None => w_shape.len() == 4,
            Some(Attr::Ints(v)) => {
                w_shape.len() == 4
                    && v.len() == 2
                    && v[0] as usize == w_shape[2]
                    && v[1] as usize == w_shape[3]
            }
            _ => false,
        }
}

fn guard_conv_transpose(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    if has_input(n, 2) {
        match arg_dtype(v, 2) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    let (Some(xs), Some(ws)) = (arg_shape(v, 0), arg_shape(v, 1)) else {
        return K3::Unknown;
    };
    if xs.len() != 4 || ws.len() != 4 {
        return K3::False;
    }
    if ws.iter().all(|d| matches!(d, Dim::Known(_))) {
        let wd: Vec<usize> = ws
            .iter()
            .map(|d| match d {
                Dim::Known(u) => *u,
                Dim::Symbol(_) => 0,
            })
            .collect();
        if ct_attrs_ok(n, &wd) {
            K3::True
        } else {
            K3::False
        }
    } else {
        K3::Unknown
    }
}

fn ct_spec(n: &SourceNode, w_shape: &[usize]) -> Result<rs::ConvTransposeSpec, Refusal> {
    if w_shape.len() != 4 || !ct_attrs_ok(n, w_shape) {
        return Err(runtime(
            n,
            "invalid ConvTranspose attributes or weight rank",
        ));
    }
    let list = |name: &str, def: Vec<usize>| -> Vec<usize> {
        match n.attr(name) {
            Some(Attr::Ints(v)) => v.iter().map(|&x| x as usize).collect(),
            _ => def,
        }
    };
    let pads: [usize; 4] = list("pads", vec![0; 4])
        .try_into()
        .map_err(|_| runtime(n, "pads"))?;
    let strides: [usize; 2] = list("strides", vec![1; 2])
        .try_into()
        .map_err(|_| runtime(n, "strides"))?;
    let dilations: [usize; 2] = list("dilations", vec![1; 2])
        .try_into()
        .map_err(|_| runtime(n, "dilations"))?;
    let kernel: [usize; 2] = list("kernel_shape", vec![w_shape[2], w_shape[3]])
        .try_into()
        .map_err(|_| runtime(n, "kernel_shape"))?;
    let output_padding: [usize; 2] = list("output_padding", vec![0; 2])
        .try_into()
        .map_err(|_| runtime(n, "output_padding"))?;
    let output_shape = match n.attr("output_shape") {
        Some(Attr::Ints(v)) => {
            let a: [usize; 2] = v
                .iter()
                .map(|&x| x as usize)
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| runtime(n, "output_shape"))?;
            Some(a)
        }
        _ => None,
    };
    Ok(rs::ConvTransposeSpec {
        groups: int_attr(n, "group", 1) as usize,
        auto_pad: auto_pad(n).ok_or_else(|| runtime(n, "auto_pad"))?,
        pads,
        strides,
        dilations,
        kernel,
        output_padding,
        output_shape,
    })
}

fn do_conv_transpose(a: &[&Value], n: &SourceNode) -> Out {
    let xv = f32_arg(a, 0, n)?;
    let wv = f32_arg(a, 1, n)?;
    let xd: [usize; 4] = xv.shape().try_into().map_err(|_| runtime(n, "x rank 4"))?;
    let wd: [usize; 4] = wv.shape().try_into().map_err(|_| runtime(n, "w rank 4"))?;
    let spec = ct_spec(n, &wd)?;
    let bias = if has_input(n, 2) {
        Some(f32_arg(a, 2, n)?)
    } else {
        None
    };
    let bvec: Option<Vec<f32>> = bias.map(|b| b.iter().copied().collect());
    let (out, od) = norm_res(
        n,
        rs::conv_transpose_f32(
            &xv.iter().copied().collect::<Vec<_>>(),
            xd,
            &wv.iter().copied().collect::<Vec<_>>(),
            wd,
            bvec.as_deref(),
            &spec,
        ),
    )?;
    let y =
        ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "ConvTranspose output"))?;
    Ok(vec![Value::F32(y)])
}

fn resize_guard_ok(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty())
        || !has_input(n, 0)
        || (!has_input(n, 2) && !has_input(n, 3))
    {
        return K3::False;
    }
    match text(n, "mode", "nearest") {
        "nearest" | "linear" => {}
        _ => return K3::False,
    }
    match text(n, "coordinate_transformation_mode", "half_pixel") {
        "asymmetric" | "half_pixel" | "align_corners" | "pytorch_half_pixel" => {}
        _ => return K3::False,
    }
    match text(n, "nearest_mode", "round_prefer_floor") {
        "round_prefer_floor" | "round_prefer_ceil" | "floor" | "ceil" => {}
        _ => return K3::False,
    }
    match arg_dtype(v, 0) {
        Some(DType::F32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    let Some(xs) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    let rank = xs.len();
    if rank == 0 {
        return K3::False;
    }
    if has_input(n, 1) {
        match arg_shape(v, 1) {
            Some(roi) if roi.iter().any(|d| matches!(d, Dim::Known(0))) => {}
            _ => return K3::False,
        }
    }
    for i in [2usize, 3] {
        if has_input(n, i) {
            let dt_ok = if i == 2 {
                matches!(arg_dtype(v, i), Some(DType::F32))
            } else {
                matches!(arg_dtype(v, i), Some(DType::I64))
            };
            if !dt_ok {
                return K3::False;
            }
            match arg_shape(v, i) {
                Some(s) if s.len() == 1 && matches!(s[0], Dim::Known(d) if d == rank) => {}
                Some(s) if s.len() == 1 && matches!(s[0], Dim::Known(_)) => return K3::False,
                _ => return K3::Unknown,
            }
        }
    }
    K3::True
}

fn do_resize(a: &[&Value], n: &SourceNode) -> Out {
    let xv = f32_arg(a, 0, n)?;
    let flat: Vec<f32> = xv.iter().copied().collect();
    let scales: Option<Vec<f32>> = if has_input(n, 2) {
        match arg(a, 2, n)? {
            Value::F32(s) => Some(s.iter().copied().collect()),
            _ => return Err(runtime(n, "scales must be f32")),
        }
    } else {
        None
    };
    let sizes: Option<Vec<i64>> = if has_input(n, 3) {
        match arg(a, 3, n)? {
            Value::I64(s) => Some(s.iter().copied().collect()),
            _ => return Err(runtime(n, "sizes must be i64")),
        }
    } else {
        None
    };
    let (out, od) = norm_res(
        n,
        rs::resize_f32(
            &flat,
            xv.shape(),
            scales.as_deref(),
            sizes.as_deref(),
            text(n, "mode", "nearest"),
            text(n, "coordinate_transformation_mode", "half_pixel"),
            text(n, "nearest_mode", "round_prefer_floor"),
        ),
    )?;
    let y = ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "Resize output"))?;
    Ok(vec![Value::F32(y)])
}

fn guard_grid_sample(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    for i in [0usize, 1] {
        match arg_dtype(v, i) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    if !matches!(int_attr(n, "align_corners", 0), 0 | 1) {
        return K3::False;
    }
    if !matches!(
        text(n, "mode", "linear"),
        "linear" | "bilinear" | "cubic" | "bicubic"
    ) {
        return K3::False;
    }
    if !matches!(text(n, "padding_mode", "zeros"), "zeros" | "border") {
        return K3::False;
    }
    let (Some(xs), Some(gs)) = (arg_shape(v, 0), arg_shape(v, 1)) else {
        return K3::Unknown;
    };
    if xs.len() != 4 || gs.len() != 4 {
        return K3::False;
    }
    match gs[3] {
        Dim::Known(2) => K3::True,
        Dim::Known(_) => K3::False,
        _ => K3::Unknown,
    }
}

fn do_grid_sample(a: &[&Value], n: &SourceNode) -> Out {
    let xv = f32_arg(a, 0, n)?;
    let gv = f32_arg(a, 1, n)?;
    let xd: [usize; 4] = xv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "grid_sample x rank 4"))?;
    let gd: [usize; 4] = gv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "grid rank 4"))?;
    let (out, od) = norm_res(
        n,
        rs::grid_sample_f32(
            &xv.iter().copied().collect::<Vec<_>>(),
            xd,
            &gv.iter().copied().collect::<Vec<_>>(),
            gd,
            text(n, "mode", "linear"),
            text(n, "padding_mode", "zeros"),
            int_attr(n, "align_corners", 0) != 0,
        ),
    )?;
    let y =
        ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "grid_sample output"))?;
    Ok(vec![Value::F32(y)])
}

// ── signal operators (step 4) ─────────────────────────────────────────────────

const SIG_NUMERIC: Numeric = Numeric::Bounded(
    "f64 window/trigonometric or FFT sums (ndarray fft_f64/ifft_f64 on powers of two) narrowed once to f32; within 4 ULP or 1.2e-7 of oracle",
);

fn opt_dft_len(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<usize>, Refusal> {
    if !has_input(n, i) {
        return Ok(None);
    }
    let v = match arg(a, i, n)? {
        Value::I64(arr) if arr.len() == 1 => arr.iter().next().copied().unwrap_or(0),
        Value::I32(arr) if arr.len() == 1 => i64::from(arr.iter().next().copied().unwrap_or(0)),
        _ => {
            return Err(runtime(
                n,
                "length scalar input must have one int64/int32 element",
            ))
        }
    };
    let pos = usize::try_from(v).map_err(|_| runtime(n, "non-positive length scalar"))?;
    if pos == 0 {
        return Err(runtime(n, "zero length scalar"));
    }
    Ok(Some(pos))
}

fn guard_window(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty())
        || !has_input(n, 0)
        || !matches!(int_attr(n, "periodic", 1), 0 | 1)
    {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::I64) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    scalar_shape_k3(arg_shape(v, 0))
}

fn do_window(a: &[&Value], n: &SourceNode) -> Out {
    let size_i = scalar_i64_arg(a, 0, n)?;
    let size = usize::try_from(size_i).map_err(|_| runtime(n, "negative window size"))?;
    let kind = match n.op_type.as_str() {
        "HannWindow" => sg::WindowKind::Hann,
        "HammingWindow" => sg::WindowKind::Hamming,
        "BlackmanWindow" => sg::WindowKind::Blackman,
        _ => return Err(runtime(n, "not a window op")),
    };
    let w = sg::window_f32(kind, size, int_attr(n, "periodic", 1) != 0);
    Ok(vec![Value::F32(
        ArrayD::from_shape_vec(IxDyn(&[size]), w).map_err(|_| runtime(n, "window shape"))?,
    )])
}

fn guard_mel(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !(0..5).all(|i| has_input(n, i)) {
        return K3::False;
    }
    for i in 0..5 {
        let want = if i < 3 { DType::I64 } else { DType::F32 };
        match arg_dtype(v, i) {
            Some(d) if d == want => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
        let k = scalar_shape_k3(arg_shape(v, i));
        if k != K3::True {
            return k;
        }
    }
    K3::True
}

fn do_mel(a: &[&Value], n: &SourceNode) -> Out {
    let mel = usize::try_from(scalar_i64_arg(a, 0, n)?).map_err(|_| runtime(n, "num_mel_bins"))?;
    let dft_len =
        usize::try_from(scalar_i64_arg(a, 1, n)?).map_err(|_| runtime(n, "dft_length"))?;
    let sr = scalar_i64_arg(a, 2, n)?;
    let lo = scalar_f32_in(a, 3, n)?;
    let hi = scalar_f32_in(a, 4, n)?;
    let (out, od) = norm_res(n, sg::mel_weight_matrix_f32(mel, dft_len, sr, lo, hi))?;
    let y = ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "mel output shape"))?;
    Ok(vec![Value::F32(y)])
}

fn guard_dft(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) {
        return K3::False;
    }
    if !matches!(int_attr(n, "inverse", 0), 0 | 1) || !matches!(int_attr(n, "onesided", 0), 0 | 1) {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::F32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    let Some(xs) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    let rank = xs.len();
    if rank == 0 {
        return K3::False;
    }
    match xs[rank - 1] {
        Dim::Known(1 | 2) => {}
        Dim::Known(_) => return K3::False,
        Dim::Symbol(_) => return K3::Unknown,
    }
    let Some(ax) = norm_axis(int_attr(n, "axis", 1), rank) else {
        return K3::False;
    };
    if ax == rank - 1 {
        return K3::False;
    }
    if has_input(n, 1) {
        match arg_dtype(v, 1) {
            Some(DType::I64 | DType::I32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
        let k = scalar_shape_k3(arg_shape(v, 1));
        if k != K3::True {
            return k;
        }
    }
    K3::True
}

fn do_dft(a: &[&Value], n: &SourceNode) -> Out {
    let xv = f32_arg(a, 0, n)?;
    let nlen = opt_dft_len(a, 1, n)?;
    let flat: Vec<f32> = xv.iter().copied().collect();
    let (out, od) = norm_res(
        n,
        sg::dft_f32(
            &flat,
            xv.shape(),
            int_attr(n, "axis", 1),
            nlen,
            int_attr(n, "inverse", 0) != 0,
            int_attr(n, "onesided", 0) != 0,
        ),
    )?;
    let y = ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "dft output shape"))?;
    Ok(vec![Value::F32(y)])
}

fn guard_stft(v: &NodeView) -> K3 {
    let n = v.node;
    if n.outputs.iter().skip(1).any(|o| !o.is_empty()) || !has_input(n, 0) || !has_input(n, 1) {
        return K3::False;
    }
    if !matches!(int_attr(n, "onesided", 1), 0 | 1) {
        return K3::False;
    }
    match arg_dtype(v, 0) {
        Some(DType::F32) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    match arg_dtype(v, 1) {
        Some(DType::I64) => {}
        Some(_) => return K3::False,
        None => return K3::Unknown,
    }
    let Some(xs) = arg_shape(v, 0) else {
        return K3::Unknown;
    };
    if xs.len() != 3 {
        return K3::False;
    }
    match xs[2] {
        Dim::Known(1) => {}
        Dim::Known(_) => return K3::False,
        Dim::Symbol(_) => return K3::Unknown,
    }
    let k = scalar_shape_k3(arg_shape(v, 1));
    if k != K3::True {
        return k;
    }
    if has_input(n, 2) {
        match arg_dtype(v, 2) {
            Some(DType::F32) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
        match arg_shape(v, 2) {
            Some(w) if w.len() == 1 => match w[0] {
                Dim::Known(_) => {}
                Dim::Symbol(_) => return K3::Unknown,
            },
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
    }
    if has_input(n, 3) {
        match arg_dtype(v, 3) {
            Some(DType::I64) => {}
            Some(_) => return K3::False,
            None => return K3::Unknown,
        }
        let k = scalar_shape_k3(arg_shape(v, 3));
        if k != K3::True {
            return k;
        }
    }
    K3::True
}

fn do_stft(a: &[&Value], n: &SourceNode) -> Out {
    let xv = f32_arg(a, 0, n)?;
    let dims: [usize; 3] = xv
        .shape()
        .try_into()
        .map_err(|_| runtime(n, "STFT signal must be [B, T, 1]"))?;
    let hop =
        usize::try_from(scalar_i64_arg(a, 1, n)?).map_err(|_| runtime(n, "STFT frame_step"))?;
    let win_vec: Option<Vec<f32>> = if has_input(n, 2) {
        Some(f32_arg(a, 2, n)?.iter().copied().collect())
    } else {
        None
    };
    let flen = opt_dft_len(a, 3, n)?;
    let (out, od) = norm_res(
        n,
        sg::stft_f32(
            &xv.iter().copied().collect::<Vec<_>>(),
            dims,
            hop,
            win_vec.as_deref(),
            flen,
            int_attr(n, "onesided", 1) != 0,
        ),
    )?;
    let y = ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "stft output shape"))?;
    Ok(vec![Value::F32(y)])
}

// ── the fields ──────────────────────────────────────────────────────────────

/// Any value, absent allowed: the DO reads it.
const fn free(name: &'static str) -> AttrRule {
    AttrRule {
        name,
        value: None,
        default: Some(0),
    }
}

const fn must(name: &'static str) -> AttrRule {
    AttrRule {
        name,
        value: None,
        default: None,
    }
}

const fn only(name: &'static str, value: i64, default: i64) -> AttrRule {
    AttrRule {
        name,
        value: Some(value),
        default: Some(default),
    }
}

const FLOAT8: &[AttrRule] = &[FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_BOOL: &[AttrRule] = &[only("to", 9, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_F32: &[AttrRule] = &[only("to", 1, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_I32: &[AttrRule] = &[only("to", 6, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_I64: &[AttrRule] = &[only("to", 7, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_U8: &[AttrRule] = &[only("to", 2, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_I8: &[AttrRule] = &[only("to", 3, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_U32: &[AttrRule] = &[only("to", 12, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const TO_U64: &[AttrRule] = &[only("to", 13, -1), FLOAT8_SATURATE, FLOAT8_ROUND_MODE];
const REDUCE: &[AttrRule] = &[free("axes"), free("keepdims"), free("noop_with_empty_axes")];
const ARG: &[AttrRule] = &[free("axis"), free("keepdims"), free("select_last_index")];
const ALPHA: &[AttrRule] = &[free("alpha")];
const AXIS: &[AttrRule] = &[free("axis")];
const LP: &[AttrRule] = &[free("axis"), free("p")];
const SCATTER: &[AttrRule] = &[free("axis"), free("reduction")];
const POOL: &[AttrRule] = &[
    must("kernel_shape"),
    free("strides"),
    free("pads"),
    free("dilations"),
    free("auto_pad"),
    only("ceil_mode", 0, 0),
    only("storage_order", 0, 0),
];

const UNARY: Numeric =
    Numeric::Bounded("one f32 rounding of an f32 kernel: at most 6 ULP from the exact function");
const SUMS: Numeric =
    Numeric::Bounded("f64 sums, then one f32 narrowing (two where a root or a quotient follows)");

pub(crate) fn drafts() -> Vec<(Method, Registration)> {
    use DType::*;
    use Numeric::{Bounded, Exact};
    type F = (Method, Registration);
    let mut all: Vec<F> = Vec::new();
    let mut add = |name: &'static str,
                   op_type: &'static str,
                   dtype_arg: usize,
                   dtypes: &[DType],
                   attrs: &'static [AttrRule],
                   opsets: RangeInclusive<i64>,
                   (when, guard): (Guard, &'static str),
                   do_: Polyfill,
                   numeric: Numeric| {
        for &dtype in dtypes {
            all.push((
                Method { name, do_, numeric },
                Registration {
                    domain: "ai.onnx",
                    op_type,
                    dtype_arg: Some(dtype_arg),
                    dtype,
                    attrs,
                    opsets: opsets.clone(),
                    when,
                    guard,
                    method: 0,
                },
            ));
        }
    };
    macro_rules! g {
        ($f:ident) => {
            ($f as Guard, stringify!($f))
        };
    }
    let any = &[F32, I32, I64, Bool][..];
    let numbers = &[F32, I32, I64][..];

    for (op, name, attrs) in [
        ("Acos", "simd::UnaryFn::Acos", NO_ATTRS),
        ("Acosh", "simd::UnaryFn::Acosh", NO_ATTRS),
        ("Asin", "simd::UnaryFn::Asin", NO_ATTRS),
        ("Asinh", "simd::UnaryFn::Asinh", NO_ATTRS),
        ("Atan", "simd::UnaryFn::Atan", NO_ATTRS),
        ("Atanh", "simd::UnaryFn::Atanh", NO_ATTRS),
        ("Celu", "simd::UnaryFn::Celu", ALPHA),
        ("Cosh", "simd::UnaryFn::Cosh", NO_ATTRS),
        ("Elu", "simd::UnaryFn::Elu", ALPHA),
        ("HardSwish", "simd::UnaryFn::HardSwish", NO_ATTRS),
        ("LeakyRelu", "simd::UnaryFn::LeakyRelu", ALPHA),
        ("Log", "simd::UnaryFn::Log", NO_ATTRS),
        ("Mish", "simd::UnaryFn::Mish", NO_ATTRS),
        ("Reciprocal", "simd::UnaryFn::Reciprocal", NO_ATTRS),
        (
            "Selu",
            "simd::UnaryFn::Selu",
            const { &[free("alpha"), free("gamma")] },
        ),
        (
            "Shrink",
            "simd::UnaryFn::Shrink",
            const { &[free("lambd"), free("bias")] },
        ),
        ("Sinh", "simd::UnaryFn::Sinh", NO_ATTRS),
        ("Softplus", "simd::UnaryFn::Softplus", NO_ATTRS),
        ("Softsign", "simd::UnaryFn::Softsign", NO_ATTRS),
        ("Tan", "simd::UnaryFn::Tan", NO_ATTRS),
        ("ThresholdedRelu", "simd::UnaryFn::ThresholdedRelu", ALPHA),
    ] {
        add(
            name,
            op,
            0,
            &[F32],
            attrs,
            OPSETS,
            g!(guard_unary),
            do_unary,
            UNARY,
        );
    }
    add(
        "simd::UnaryFn::Gelu",
        "Gelu",
        0,
        &[F32],
        const { &[free("approximate")] },
        20..=NEWEST,
        g!(guard_unary),
        do_unary,
        UNARY,
    );
    add(
        "simd::UnaryFn::Swish",
        "Swish",
        0,
        &[F32],
        ALPHA,
        24..=NEWEST,
        g!(guard_unary),
        do_unary,
        UNARY,
    );
    add(
        "simd::UnaryFn::RoundTiesEven",
        "Round",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_unary),
        do_unary,
        Exact,
    );
    add(
        "simd::UnaryFn::Sign",
        "Sign",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_unary),
        do_unary,
        Exact,
    );
    add(
        "simd::vsexp",
        "Exp",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_vml,
        Bounded("1 ULP, measured in ndarray"),
    );
    add(
        "simd::vstanh",
        "Tanh",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_vml,
        Bounded("1 ULP, measured in ndarray"),
    );
    add(
        "simd::vsceil",
        "Ceil",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_vml,
        Exact,
    );
    add(
        "simd::vsfloor",
        "Floor",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_vml,
        Exact,
    );
    add(
        "simd::UnaryFn::Clip",
        "Clip",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_clip_f32,
        Exact,
    );
    add(
        "max then min, i64",
        "Clip",
        0,
        &[I64],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_clip_i64,
        Exact,
    );
    add(
        "compare with the infinities",
        "IsInf",
        0,
        &[F32],
        const { &[free("detect_positive"), free("detect_negative")] },
        OPSETS,
        g!(guard_true),
        do_is_inf,
        Exact,
    );
    add(
        "simd::mask_not",
        "Not",
        0,
        &[Bool],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_not,
        Exact,
    );
    add(
        "complement, i64",
        "BitwiseNot",
        0,
        &[I64],
        NO_ATTRS,
        18..=NEWEST,
        g!(guard_true),
        do_bitwise_not,
        Exact,
    );
    let casts: [(&[DType], &'static [AttrRule]); 4] = [
        (&[F32, I32], TO_BOOL),
        (&[I32, Bool], TO_F32),
        (&[F32, I32, I64, Bool], TO_I32),
        (&[F32, I32, Bool], TO_I64),
    ];
    for (from, to) in casts {
        add(
            "element cast, out of range refused",
            "Cast",
            0,
            from,
            to,
            OPSETS,
            g!(guard_true),
            do_cast,
            Exact,
        );
    }
    add(
        "element cast to the dtype of argument 1",
        "CastLike",
        0,
        any,
        FLOAT8,
        15..=NEWEST,
        g!(guard_cast_like),
        do_cast_like,
        Exact,
    );
    add(
        "identity and an all-true mask",
        "Dropout",
        0,
        &[F32],
        const { &[free("seed")] },
        OPSETS,
        g!(guard_dropout),
        do_dropout,
        Exact,
    );

    for op in ["Max", "Min"] {
        add(
            "simd::ReduceFn::across, max and min",
            op,
            0,
            &[F32],
            NO_ATTRS,
            OPSETS,
            g!(guard_one_dtype),
            do_across_f32,
            Exact,
        );
        add(
            "simd::zip_broadcast, max and min, i64",
            op,
            0,
            &[I64],
            NO_ATTRS,
            OPSETS,
            g!(guard_one_dtype),
            do_across_i64,
            Exact,
        );
    }
    for op in ["Sum", "Mean"] {
        add(
            "simd::ReduceFn::across, sums",
            op,
            0,
            &[F32],
            NO_ATTRS,
            OPSETS,
            g!(guard_one_dtype),
            do_across_f32,
            SUMS,
        );
    }
    add(
        "simd::zip_broadcast, IEEE remainder of truncation",
        "Mod",
        0,
        &[F32],
        const { &[only("fmod", 1, 0)] },
        OPSETS,
        g!(guard_broadcast),
        do_mod_f32,
        Exact,
    );
    add(
        "simd::zip_broadcast, i64 remainder",
        "Mod",
        0,
        &[I64],
        const { &[free("fmod")] },
        OPSETS,
        g!(guard_broadcast),
        do_mod_i64,
        Exact,
    );
    for op in ["BitwiseAnd", "BitwiseOr", "BitwiseXor"] {
        add(
            "simd::zip_broadcast, i64 bits",
            op,
            0,
            &[I64],
            NO_ATTRS,
            18..=NEWEST,
            g!(guard_broadcast),
            do_bitwise,
            Exact,
        );
    }
    for op in ["Or", "Xor"] {
        add(
            "simd::mask_or, mask_xor",
            op,
            0,
            &[Bool],
            NO_ATTRS,
            OPSETS,
            g!(guard_broadcast),
            do_logic,
            Exact,
        );
    }
    for (op, dtypes) in [
        ("Equal", &[F32][..]),
        ("Greater", &[F32, I64]),
        ("GreaterOrEqual", &[F32, I64]),
        ("Less", &[F32, I64]),
        ("LessOrEqual", &[F32]),
    ] {
        add(
            "simd compare to mask, pair, scalar or broadcast",
            op,
            0,
            dtypes,
            NO_ATTRS,
            OPSETS,
            g!(guard_broadcast),
            do_compare,
            Exact,
        );
    }
    add(
        "nn::prelu",
        "PRelu",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_prelu,
        Exact,
    );

    for op in [
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceProd",
        "ReduceSumSquare",
        "ReduceSum",
    ] {
        add(
            "simd::ReduceFn",
            op,
            0,
            &[F32],
            REDUCE,
            OPSETS,
            g!(guard_true),
            do_reduce_f32,
            SUMS,
        );
    }
    for op in ["ReduceMax", "ReduceMin"] {
        add(
            "simd::ReduceFn, max and min",
            op,
            0,
            &[F32],
            REDUCE,
            OPSETS,
            g!(guard_true),
            do_reduce_f32,
            Exact,
        );
        add(
            "fold per axis, max and min, i64",
            op,
            0,
            &[I64],
            REDUCE,
            OPSETS,
            g!(guard_true),
            do_reduce_extreme_i64,
            Exact,
        );
    }
    add(
        "simd::ReduceFn over the spatial axes, max",
        "GlobalMaxPool",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_global_pool,
        Exact,
    );
    add(
        "simd::ReduceFn over the spatial axes, norm",
        "GlobalLpPool",
        0,
        &[F32],
        const { &[free("p")] },
        OPSETS,
        g!(guard_p_1_or_2),
        do_global_pool,
        SUMS,
    );
    add(
        "simd::ReduceFn, then a quotient",
        "LpNormalization",
        0,
        &[F32],
        LP,
        OPSETS,
        g!(guard_p_1_or_2),
        do_lp_normalization,
        SUMS,
    );
    for op in ["ArgMax", "ArgMin"] {
        add(
            "simd::arg_extreme",
            op,
            0,
            &[F32, I64],
            ARG,
            OPSETS,
            g!(guard_true),
            do_arg,
            Exact,
        );
    }
    add(
        "simd::running_sum",
        "CumSum",
        0,
        &[F32, I64],
        const { &[free("exclusive"), free("reverse")] },
        OPSETS,
        g!(guard_true),
        do_cum_sum,
        SUMS,
    );
    add(
        "simd::arg_extreme, then one_hot",
        "Hardmax",
        0,
        &[F32],
        AXIS,
        OPSETS,
        g!(guard_true),
        do_hardmax,
        Exact,
    );
    add(
        "simd::log_softmax_f32 per lane",
        "LogSoftmax",
        0,
        &[F32],
        AXIS,
        OPSETS,
        g!(guard_true),
        do_log_softmax,
        Bounded("f32 kernel, measured against ONNX Runtime"),
    );

    add(
        "the number of elements",
        "Size",
        0,
        any,
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_size,
        Exact,
    );
    add(
        "ndarray slices along an axis",
        "Split",
        0,
        any,
        const { &[free("axis"), free("num_outputs")] },
        OPSETS,
        g!(guard_true),
        do_split,
        Exact,
    );
    add(
        "simd::tile",
        "Tile",
        0,
        any,
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_tile,
        Exact,
    );
    add(
        "simd::triangle",
        "Trilu",
        0,
        any,
        const { &[free("upper")] },
        14..=NEWEST,
        g!(guard_true),
        do_trilu,
        Exact,
    );
    add(
        "simd::depth_to_space",
        "DepthToSpace",
        0,
        numbers,
        const { &[must("blocksize"), free("mode")] },
        OPSETS,
        g!(guard_depth_to_space),
        do_depth_to_space,
        Exact,
    );
    add(
        "simd::space_to_depth",
        "SpaceToDepth",
        0,
        numbers,
        const { &[must("blocksize")] },
        OPSETS,
        g!(guard_true),
        do_space_to_depth,
        Exact,
    );
    add(
        "nn::pad, constant",
        "Pad",
        0,
        numbers,
        const { &[free("mode")] },
        OPSETS,
        g!(guard_pad),
        do_pad,
        Exact,
    );
    add(
        "ones on a diagonal",
        "EyeLike",
        0,
        numbers,
        const { &[free("dtype"), free("k")] },
        OPSETS,
        g!(guard_true),
        do_eye_like,
        Exact,
    );
    add(
        "simd::one_hot",
        "OneHot",
        2,
        any,
        AXIS,
        OPSETS,
        g!(guard_true),
        do_one_hot,
        Exact,
    );
    add(
        "simd::gather_nd",
        "GatherND",
        0,
        any,
        const { &[free("batch_dims")] },
        OPSETS,
        g!(guard_true),
        do_gather_nd,
        Exact,
    );
    add(
        "simd::scatter_elements",
        "ScatterElements",
        0,
        any,
        SCATTER,
        OPSETS,
        g!(guard_scatter),
        do_scatter_elements,
        Exact,
    );
    add(
        "simd::scatter_nd",
        "ScatterND",
        0,
        any,
        const { &[free("reduction")] },
        OPSETS,
        g!(guard_scatter),
        do_scatter_nd,
        Exact,
    );
    add(
        "simd::nonzero",
        "NonZero",
        0,
        any,
        NO_ATTRS,
        OPSETS,
        g!(guard_true),
        do_nonzero,
        Exact,
    );
    add(
        "simd::compress",
        "Compress",
        0,
        any,
        AXIS,
        OPSETS,
        g!(guard_true),
        do_compress,
        Exact,
    );
    add(
        "nn::max_pool2d",
        "MaxPool",
        0,
        &[F32],
        POOL,
        OPSETS,
        g!(guard_max_pool),
        do_max_pool,
        Exact,
    );

    // Step 0 carriers (registry version 13): appended only, earlier ordinals unchanged.
    let carriers: &[DType] = &[U8, I8, U32, U64];
    for (from, rules) in [
        (carriers, TO_BOOL),
        (carriers, TO_F32),
        (carriers, TO_I32),
        (carriers, TO_I64),
        (&[F32, I32, I64, Bool], TO_U8),
        (&[F32, I32, I64, Bool], TO_I8),
        (&[F32, I32, I64, Bool], TO_U32),
        (&[F32, I32, I64, Bool], TO_U64),
    ] {
        add(
            "element cast of a byte/unsigned carrier, out of range refused",
            "Cast",
            0,
            from,
            rules,
            OPSETS,
            g!(guard_true),
            do_cast,
            Exact,
        );
    }
    for (name, op, darg, attrs, when, do_, range) in [
        (
            "the number of elements",
            "Size",
            0,
            NO_ATTRS,
            g!(guard_true),
            do_size as Polyfill,
            OPSETS,
        ),
        (
            "ndarray slices along an axis",
            "Split",
            0,
            const { &[free("axis"), free("num_outputs")] },
            g!(guard_true),
            do_split as Polyfill,
            OPSETS,
        ),
        (
            "simd::tile",
            "Tile",
            0,
            NO_ATTRS,
            g!(guard_true),
            do_tile as Polyfill,
            OPSETS,
        ),
        (
            "simd::triangle",
            "Trilu",
            0,
            const { &[free("upper")] },
            g!(guard_true),
            do_trilu as Polyfill,
            14..=NEWEST,
        ),
        (
            "simd::depth_to_space",
            "DepthToSpace",
            0,
            const { &[must("blocksize"), free("mode")] },
            g!(guard_depth_to_space),
            do_depth_to_space as Polyfill,
            OPSETS,
        ),
        (
            "simd::space_to_depth",
            "SpaceToDepth",
            0,
            const { &[must("blocksize")] },
            g!(guard_true),
            do_space_to_depth as Polyfill,
            OPSETS,
        ),
        (
            "nn::pad, constant",
            "Pad",
            0,
            const { &[free("mode")] },
            g!(guard_pad),
            do_pad as Polyfill,
            OPSETS,
        ),
        (
            "simd::one_hot",
            "OneHot",
            2,
            AXIS,
            g!(guard_true),
            do_one_hot as Polyfill,
            OPSETS,
        ),
        (
            "simd::gather_nd",
            "GatherND",
            0,
            const { &[free("batch_dims")] },
            g!(guard_true),
            do_gather_nd as Polyfill,
            OPSETS,
        ),
        (
            "simd::scatter_elements",
            "ScatterElements",
            0,
            SCATTER,
            g!(guard_scatter),
            do_scatter_elements as Polyfill,
            OPSETS,
        ),
        (
            "simd::scatter_nd",
            "ScatterND",
            0,
            const { &[free("reduction")] },
            g!(guard_scatter),
            do_scatter_nd as Polyfill,
            OPSETS,
        ),
        (
            "simd::nonzero",
            "NonZero",
            0,
            NO_ATTRS,
            g!(guard_true),
            do_nonzero as Polyfill,
            OPSETS,
        ),
        (
            "simd::compress",
            "Compress",
            0,
            AXIS,
            g!(guard_true),
            do_compress as Polyfill,
            OPSETS,
        ),
    ] {
        add(name, op, darg, carriers, attrs, range, when, do_, Exact);
    }
    for (name, op, attrs, when, do_) in [
        (
            "identity: the input value",
            "Identity",
            NO_ATTRS,
            g!(guard_true),
            do_identity as Polyfill,
        ),
        (
            "ndarray reshape, allowzero 0",
            "Reshape",
            ALLOWZERO_0,
            g!(guard_reshape),
            do_reshape as Polyfill,
        ),
        (
            "ndarray reshape: insert unit axes",
            "Unsqueeze",
            NO_ATTRS,
            g!(guard_unsqueeze),
            do_unsqueeze as Polyfill,
        ),
        (
            "ndarray reshape: drop size-1 axes",
            "Squeeze",
            NO_ATTRS,
            g!(guard_squeeze),
            do_squeeze as Polyfill,
        ),
        (
            "ndarray reshape to [prod(..axis), prod(axis..)]",
            "Flatten",
            FLATTEN_AXIS,
            g!(guard_flatten),
            do_flatten as Polyfill,
        ),
        (
            "ndarray::concatenate along axis",
            "Concat",
            CONCAT_AXIS,
            g!(guard_concat),
            do_concat as Polyfill,
        ),
        (
            "ndarray permuted_axes, standard layout",
            "Transpose",
            TRANSPOSE_PERM,
            g!(guard_transpose),
            do_transpose as Polyfill,
        ),
        (
            "ndarray slice_each_axis, positive steps",
            "Slice",
            NO_ATTRS,
            g!(guard_slice),
            do_slice as Polyfill,
        ),
        (
            "ndarray broadcast, multidirectional",
            "Expand",
            NO_ATTRS,
            g!(guard_expand),
            do_expand as Polyfill,
        ),
    ] {
        add(name, op, 0, carriers, attrs, OPSETS, when, do_, Exact);
    }

    // Step 1 normalizations (registry version 14): appended only.
    add(
        "norm::layer_normalization, f64 moments, epsilon inside root",
        "LayerNormalization",
        0,
        &[F32],
        const { &[free("axis"), free("epsilon"), only("stash_type", 1, 1)] },
        17..=NEWEST,
        g!(guard_normalization),
        do_layer_norm,
        NORM_NUMERIC,
    );
    add(
        "norm::rms_normalization, f64 mean square, epsilon inside root",
        "RMSNormalization",
        0,
        &[F32],
        const { &[free("axis"), free("epsilon"), only("stash_type", 1, 1)] },
        23..=NEWEST,
        g!(guard_normalization),
        do_rms_norm,
        NORM_NUMERIC,
    );
    add(
        "norm::instance_normalization, per channel over spatial axes",
        "InstanceNormalization",
        0,
        &[F32],
        const { &[free("epsilon")] },
        13..=NEWEST,
        g!(guard_normalization),
        do_instance_norm,
        NORM_NUMERIC,
    );
    add(
        "norm::group_normalization, opset 21 per-channel scale and bias",
        "GroupNormalization",
        0,
        &[F32],
        const {
            &[
                must("num_groups"),
                free("epsilon"),
                only("stash_type", 1, 1),
            ]
        },
        21..=NEWEST,
        g!(guard_normalization),
        do_group_norm21,
        NORM_NUMERIC,
    );
    add(
        "norm::mean_variance_normalization, ReduceFn f64 sums, sqrt(var) + 1e-9",
        "MeanVarianceNormalization",
        0,
        &[F32],
        const { &[free("axes")] },
        13..=NEWEST,
        g!(guard_normalization),
        do_mvn,
        NORM_NUMERIC,
    );
    add(
        "norm::lrn, f64 window sums of channel squares, alpha divided by size",
        "LRN",
        0,
        &[F32],
        const { &[must("size"), free("alpha"), free("beta"), free("bias")] },
        13..=NEWEST,
        g!(guard_normalization),
        do_lrn,
        NORM_NUMERIC,
    );

    // Step 2 quantized operators (registry version 15): appended only.
    add(
        "quant::quantize_linear, ties-even and external scale/zp, NaN gives zp",
        "QuantizeLinear",
        0,
        &[F32],
        const {
            &[
                free("axis"),
                free("block_size"),
                free("output_dtype"),
                free("precision"),
                free("saturate"),
            ]
        },
        OPSETS,
        g!(guard_quantize_linear),
        do_quantize_linear,
        Exact,
    );
    add(
        "quant::dequantize_linear, (x - zp) times external f32 scale",
        "DequantizeLinear",
        0,
        &[U8, I8, I32],
        const { &[free("axis"), free("block_size"), free("output_dtype")] },
        OPSETS,
        g!(guard_dequantize_linear),
        do_dequantize_linear,
        Q_SCALE_NUMERIC,
    );
    add(
        "quant::dynamic_quantize_linear, external range with zero and ties-even",
        "DynamicQuantizeLinear",
        0,
        &[F32],
        NO_ATTRS,
        OPSETS,
        g!(guard_dynamic_quantize_linear),
        do_dynamic_quantize_linear,
        Q_SCALE_NUMERIC,
    );
    add(
        "quant::matmul_integer, batched corrected integer gemm_i8, wrapping i32",
        "MatMulInteger",
        0,
        &[U8, I8],
        NO_ATTRS,
        OPSETS,
        g!(guard_mm_integer),
        do_matmul_integer,
        Exact,
    );
    const CONV_Q_ATTRS: &[AttrRule] = &[
        free("group"),
        free("pads"),
        free("strides"),
        free("dilations"),
        free("kernel_shape"),
        free("auto_pad"),
    ];
    add(
        "quant::conv_integer_core, im2col and corrected integer gemm_i8",
        "ConvInteger",
        0,
        &[U8, I8],
        CONV_Q_ATTRS,
        OPSETS,
        g!(guard_conv_integer),
        do_conv_integer,
        Exact,
    );
    add(
        "quant::qlinear_matmul, batched integer gemm then external requant multiplier",
        "QLinearMatMul",
        0,
        &[U8, I8],
        NO_ATTRS,
        OPSETS,
        g!(guard_qmm),
        do_qlinear_matmul,
        Numeric::Bounded("ONNX f32 requantization: f32 scale ratio and f32-narrowed i32 accumulator, ties-to-even; at most 1 code from the exact real result while the product of the input scales is a normal f32; test fixtures match ORT exactly"),
    );
    add(
        "quant::qlinear_conv, bias before external multiplier, ties-even",
        "QLinearConv",
        0,
        &[U8, I8],
        CONV_Q_ATTRS,
        OPSETS,
        g!(guard_qlinear_conv),
        do_qlinear_conv,
        Numeric::Bounded("ONNX f32 requantization: f32 scale ratio and f32-narrowed biased i32 sum, ties-to-even; at most 1 code from the exact real result while the product of the input scales is a normal f32; test fixtures match ORT exactly"),
    );

    // Step 3 shapes, selection, search and resampling (registry version 16): appended only.
    add(
        "select_bits::top_k, ties lower index first, sorted",
        "TopK",
        0,
        numbers,
        const { &[only("sorted", 1, 1), free("largest"), free("axis")] },
        OPSETS,
        g!(guard_top_k),
        do_top_k,
        Exact,
    );
    add(
        "select_bits::scatter_legacy, ndarray scatter_elements replacement",
        "Scatter",
        0,
        numbers,
        const { &[free("axis")] },
        9..=10,
        g!(guard_scatter_legacy),
        do_scatter_legacy,
        Exact,
    );
    add(
        "select_bits::bit_shift, unsigned logical shift",
        "BitShift",
        0,
        &[U8, U32, U64],
        const { &[must("direction")] },
        OPSETS,
        g!(guard_bit_shift),
        do_bit_shift,
        Exact,
    );
    add(
        "select_bits::non_max_suppression, strict IoU and score thresholds",
        "NonMaxSuppression",
        0,
        &[F32],
        const { &[only("center_point_box", 0, 0)] },
        OPSETS,
        g!(guard_nms),
        do_nms,
        Exact,
    );
    add(
        "resample::conv_transpose_f32, scatter adjoint with spatial output_shape",
        "ConvTranspose",
        0,
        &[F32],
        const {
            &[
                free("group"),
                free("pads"),
                free("strides"),
                free("dilations"),
                free("kernel_shape"),
                free("auto_pad"),
                free("output_padding"),
                free("output_shape"),
            ]
        },
        OPSETS,
        g!(guard_conv_transpose),
        do_conv_transpose,
        SPATIAL_NUMERIC,
    );
    add(
        "resample::resize_f32, separable nearest and linear axis tables",
        "Resize",
        0,
        &[F32],
        const {
            &[
                free("mode"),
                free("coordinate_transformation_mode"),
                free("nearest_mode"),
                only("exclude_outside", 0, 0),
            ]
        },
        13..=NEWEST,
        g!(resize_guard_ok),
        do_resize,
        SPATIAL_NUMERIC,
    );
    add(
        "resample::grid_sample_f32, keys cubic -0.75, zeros/border padding",
        "GridSample",
        0,
        &[F32],
        const { &[free("align_corners"), free("padding_mode"), free("mode")] },
        13..=NEWEST,
        g!(guard_grid_sample),
        do_grid_sample,
        SPATIAL_NUMERIC,
    );

    // Step 4 signal operators (registry version 17): appended only.
    add(
        "signal::window_f32, periodic N or symmetric N-1, external size",
        "HannWindow",
        0,
        &[I64],
        const { &[free("periodic"), only("output_datatype", 1, 1)] },
        17..=NEWEST,
        g!(guard_window),
        do_window,
        SIG_NUMERIC,
    );
    add(
        "signal::window_f32, periodic N or symmetric N-1, external size",
        "HammingWindow",
        0,
        &[I64],
        const { &[free("periodic"), only("output_datatype", 1, 1)] },
        17..=NEWEST,
        g!(guard_window),
        do_window,
        SIG_NUMERIC,
    );
    add(
        "signal::window_f32, periodic N or symmetric N-1, external size",
        "BlackmanWindow",
        0,
        &[I64],
        const { &[free("periodic"), only("output_datatype", 1, 1)] },
        17..=NEWEST,
        g!(guard_window),
        do_window,
        SIG_NUMERIC,
    );
    add(
        "signal::mel_weight_matrix_f32, mel triangles peaks one, integer bin bins",
        "MelWeightMatrix",
        0,
        &[I64],
        const { &[only("output_datatype", 1, 1)] },
        17..=NEWEST,
        g!(guard_mel),
        do_mel,
        SIG_NUMERIC,
    );
    add(
        "signal::dft_f32, complex pairs, ndarray fft_f64 or f64 sum, inverse scaled",
        "DFT",
        0,
        &[F32],
        const { &[free("inverse"), free("axis"), free("onesided")] },
        17..=19,
        g!(guard_dft),
        do_dft,
        SIG_NUMERIC,
    );
    add(
        "signal::stft_f32, sliding windowed frames then forward DFT",
        "STFT",
        0,
        &[F32],
        const { &[free("onesided")] },
        17..=NEWEST,
        g!(guard_stft),
        do_stft,
        SIG_NUMERIC,
    );
    // ── attention operators (step 5) ─────────────────────────────────────────────

    const ATT_NUMERIC: Numeric = Numeric::Bounded(
    "f64 dot products, scores scaled in f64, and bounded softmax narrowed once to f32, f64 RoPE products; within 4 ULP or 1.2e-7 of oracle",
);

    fn known_dim(d: &Dim) -> Option<usize> {
        match d {
            Dim::Known(v) => Some(*v),
            Dim::Symbol(_) => None,
        }
    }

    fn guard_rope(v: &NodeView) -> K3 {
        let n = v.node;
        if n.outputs.iter().skip(1).any(|o| !o.is_empty())
            || !has_input(n, 0)
            || !has_input(n, 1)
            || !has_input(n, 2)
        {
            return K3::False;
        }
        if !matches!(int_attr(n, "interleaved", 0), 0 | 1) {
            return K3::False;
        }
        let rd = int_attr(n, "rotary_embedding_dim", 0);
        if rd < 0 || !(rd as usize).is_multiple_of(2) {
            return K3::False;
        }
        let nh_attr = int_attr(n, "num_heads", 0);
        if n.attr("num_heads").is_some() && nh_attr < 0 {
            return K3::False;
        }
        for i in [0usize, 1, 2] {
            match arg_dtype(v, i) {
                Some(DType::F32) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
        if has_input(n, 3) {
            match arg_dtype(v, 3) {
                Some(DType::I64) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
            match arg_shape(v, 3) {
                Some(sh) if sh.len() == 2 => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
        let Some(xs) = arg_shape(v, 0) else {
            return K3::Unknown;
        };
        let d = if xs.len() == 3 {
            if nh_attr <= 0 {
                return K3::False;
            }
            match known_dim(&xs[2]) {
                Some(hid) => {
                    if hid == 0 || !hid.is_multiple_of(nh_attr as usize) {
                        return K3::False;
                    }
                    hid / nh_attr as usize
                }
                None => return K3::Unknown,
            }
        } else if xs.len() == 4 {
            if nh_attr != 0 && matches!(known_dim(&xs[1]), Some(h) if h as i64 != nh_attr) {
                return K3::False;
            }
            match known_dim(&xs[3]) {
                Some(d) if d > 0 => d,
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        } else {
            return K3::False;
        };
        let rot = (if rd == 0 { d as i64 } else { rd }) as usize;
        if rot == 0 || rot > d {
            return K3::False;
        }
        let half = rot / 2;
        let Some(cs) = arg_shape(v, 1) else {
            return K3::Unknown;
        };
        let expected_rank = if has_input(n, 3) { 2 } else { 3 };
        if cs.len() != expected_rank {
            return K3::False;
        }
        match known_dim(&cs[expected_rank - 1]) {
            Some(hh) if hh == half => K3::True,
            Some(_) => K3::False,
            None => K3::Unknown,
        }
    }

    fn do_rope(a: &[&Value], n: &SourceNode) -> Out {
        let xv = f32_arg(a, 0, n)?;
        let cv = f32_arg(a, 1, n)?;
        let sv = f32_arg(a, 2, n)?;
        let pos = if has_input(n, 3) {
            arg(a, 3, n)?.i64s()
        } else {
            None
        };
        let flat: Vec<f32> = xv.iter().copied().collect();
        let cf: Vec<f32> = cv.iter().copied().collect();
        let sf: Vec<f32> = sv.iter().copied().collect();
        let nh = if n.attr("num_heads").is_some() {
            Some(int_attr(n, "num_heads", 0))
        } else {
            None
        };
        let (out, od) = norm_res(
            n,
            at::rope_f32(
                &flat,
                xv.shape(),
                &cf,
                &sf,
                pos.as_deref(),
                int_attr(n, "interleaved", 0) != 0,
                int_attr(n, "rotary_embedding_dim", 0).max(0) as usize,
                nh,
            ),
        )?;
        let y =
            ArrayD::from_shape_vec(IxDyn(&od), out).map_err(|_| runtime(n, "rope output shape"))?;
        Ok(vec![Value::F32(y)])
    }

    fn guard_attention(v: &NodeView) -> K3 {
        let n = v.node;
        if n.outputs.iter().skip(1).any(|o| !o.is_empty())
            || !has_input(n, 0)
            || !has_input(n, 1)
            || !has_input(n, 2)
            || has_input(n, 4)
            || has_input(n, 5)
            || has_input(n, 6)
        {
            return K3::False;
        }
        if !matches!(int_attr(n, "is_causal", 0), 0 | 1)
            || float(n, "softcap").unwrap_or(0.0) != 0.0
        {
            return K3::False;
        }
        for i in [0usize, 1, 2] {
            match arg_dtype(v, i) {
                Some(DType::F32) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
        if has_input(n, 3) {
            match arg_dtype(v, 3) {
                Some(DType::F32 | DType::Bool) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
            match arg_shape(v, 3) {
                Some(sh) if !sh.is_empty() && sh.len() <= 4 => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
        let (Some(qs), Some(ks), Some(vs)) = (arg_shape(v, 0), arg_shape(v, 1), arg_shape(v, 2))
        else {
            return K3::Unknown;
        };
        if qs.len() != ks.len() || qs.len() != vs.len() || (qs.len() != 3 && qs.len() != 4) {
            return K3::False;
        }
        let qnh_a = int_attr(n, "q_num_heads", 0);
        let knh_a = int_attr(n, "kv_num_heads", 0);
        if qnh_a < 0 || knh_a < 0 {
            return K3::False;
        }
        let (hq, dk, dq, hkv) = if qs.len() == 3 {
            if qnh_a <= 0 || knh_a <= 0 {
                return K3::False;
            }
            match (known_dim(&qs[2]), known_dim(&ks[2]), known_dim(&vs[2])) {
                (Some(qh), Some(kh), Some(vh)) => {
                    if qh == 0
                        || kh == 0
                        || !qh.is_multiple_of(qnh_a as usize)
                        || !kh.is_multiple_of(knh_a as usize)
                        || !vh.is_multiple_of(knh_a as usize)
                    {
                        return K3::False;
                    }
                    (
                        qnh_a as usize,
                        kh / knh_a as usize,
                        qh / qnh_a as usize,
                        knh_a as usize,
                    )
                }
                _ => return K3::Unknown,
            }
        } else {
            if qnh_a != 0 && matches!(known_dim(&qs[1]), Some(h) if h as i64 != qnh_a) {
                return K3::False;
            }
            if knh_a != 0 && matches!(known_dim(&ks[1]), Some(h) if h as i64 != knh_a) {
                return K3::False;
            }
            match (
                known_dim(&qs[1]),
                known_dim(&ks[1]),
                known_dim(&ks[3]),
                known_dim(&qs[3]),
            ) {
                (Some(hq), Some(hkv), Some(dk), Some(dq)) => {
                    if hkv == 0 {
                        return K3::False;
                    }
                    (hq, dk, dq, hkv)
                }
                _ => return K3::Unknown,
            }
        };
        if dk != dq || !hq.is_multiple_of(hkv) {
            return K3::False;
        }
        K3::True
    }

    type OwnedMask = (Vec<usize>, Option<Vec<f32>>, Option<Vec<bool>>);

    fn do_attention(a: &[&Value], n: &SourceNode) -> Out {
        let q = f32_arg(a, 0, n)?;
        let k = f32_arg(a, 1, n)?;
        let v = f32_arg(a, 2, n)?;
        let mask_owned: Option<OwnedMask> = if has_input(n, 3) {
            let mv = arg(a, 3, n)?;
            let sh = mv.shape();
            match mv {
                Value::F32(ma) => Some((sh, Some(ma.iter().copied().collect()), None)),
                Value::Bool { .. } => {
                    let ba = unpack_bools(mv).ok_or_else(|| runtime(n, "bad bool mask"))?;
                    Some((sh, None, Some(ba.iter().copied().collect())))
                }
                _ => return Err(runtime(n, "unsupported mask dtype")),
            }
        } else {
            None
        };
        let mask = mask_owned.as_ref().and_then(|(sh, mf, mb)| {
            mf.as_ref()
                .map(|f| at::AttnMask {
                    data: at::MaskData::Float(f.as_slice()),
                    shape: sh.as_slice(),
                })
                .or_else(|| {
                    mb.as_ref().map(|b| at::AttnMask {
                        data: at::MaskData::Bool(b.as_slice()),
                        shape: sh.as_slice(),
                    })
                })
        });
        let qnh = if n.attr("q_num_heads").is_some() {
            Some(int_attr(n, "q_num_heads", 0))
        } else {
            None
        };
        let knh = if n.attr("kv_num_heads").is_some() {
            Some(int_attr(n, "kv_num_heads", 0))
        } else {
            None
        };
        let qf: Vec<f32> = q.iter().copied().collect();
        let kf: Vec<f32> = k.iter().copied().collect();
        let vf: Vec<f32> = v.iter().copied().collect();
        let (out, od) = norm_res(
            n,
            at::attention_f32(
                &qf,
                q.shape(),
                &kf,
                k.shape(),
                &vf,
                v.shape(),
                qnh,
                knh,
                float(n, "scale"),
                int_attr(n, "is_causal", 0) != 0,
                mask,
            ),
        )?;
        let y = ArrayD::from_shape_vec(IxDyn(&od), out)
            .map_err(|_| runtime(n, "attention output shape"))?;
        Ok(vec![Value::F32(y)])
    }

    add(
        "attention::rope_f32, half or interleaved pairs, f64 products narrowed once",
        "RotaryEmbedding",
        0,
        &[F32],
        const {
            &[
                free("num_heads"),
                free("rotary_embedding_dim"),
                free("interleaved"),
            ]
        },
        23..=NEWEST,
        g!(guard_rope),
        do_rope,
        ATT_NUMERIC,
    );
    add(
        "attention::attention_f32, gemm_f32_wide scores and bounded softmax, mask additive or bool keep",
        "Attention",
        0,
        &[F32],
        const {
            &[
                free("is_causal"),
                free("scale"),
                free("q_num_heads"),
                free("kv_num_heads"),
                free("softcap"),
                only("qk_matmul_output_mode", 0, 0),
            ]
        },
        23..=NEWEST,
        g!(guard_attention),
        do_attention,
        ATT_NUMERIC,
    );

    // ── recurrent operators (step 6) ─────────────────────────────────────────────

    const REC_NUMERIC: Numeric = Numeric::Bounded(
    "per-step linear maps via nn::matmul_f32, gate sums/peepholes/clip and default sigmoid/tanh in f64 narrowed once; within 4 ULP or 1.2e-7 of oracle",
);

    fn opt_f32_vec(a: &[&Value], i: usize, n: &SourceNode) -> Result<Option<Vec<f32>>, Refusal> {
        if !has_input(n, i) {
            return Ok(None);
        }
        match arg(a, i, n)? {
            Value::F32(arr) => Ok(Some(arr.iter().copied().collect())),
            _ => Err(runtime(n, "optional recurrent input not f32")),
        }
    }

    fn guard_recurrent_common(v: &NodeView, kind: u8) -> K3 {
        let n = v.node;
        let want_out = if kind == 2 { 3 } else { 2 };
        // Optional outputs may be omitted as "" at any logical slot or by a
        // shorter trailing list, provided at least one output remains named.
        // Slot identity is the position, never the output tensor string.
        if !(1..=want_out).contains(&n.outputs.len())
            || n.outputs.iter().all(String::is_empty)
            || !has_input(n, 0)
            || !has_input(n, 1)
            || !has_input(n, 2)
            || has_input(n, 4)
        {
            return K3::False;
        }
        if !matches!(
            text(n, "direction", "forward"),
            "forward" | "reverse" | "bidirectional"
        ) {
            return K3::False;
        }
        if n.attr("hidden_size").is_some() && int_attr(n, "hidden_size", 0) <= 0 {
            return K3::False;
        }
        if let Some(c) = float(n, "clip") {
            if !c.is_finite() || c <= 0.0 {
                return K3::False;
            }
        }
        for i in [0usize, 1, 2] {
            match arg_dtype(v, i) {
                Some(DType::F32) => {}
                Some(_) => return K3::False,
                None => return K3::Unknown,
            }
        }
        for i in [3usize, 5, 6, 7] {
            if has_input(n, i) {
                if kind != 2 && i >= 6 {
                    return K3::False;
                }
                match arg_dtype(v, i) {
                    Some(DType::F32) => {}
                    Some(_) => return K3::False,
                    None => return K3::Unknown,
                }
            }
        }
        if kind == 1 && !matches!(int_attr(n, "linear_before_reset", 0), 0 | 1) {
            return K3::False;
        }
        match arg_shape(v, 0) {
            Some(xs) if xs.len() == 3 => K3::True,
            Some(_) => K3::False,
            None => K3::Unknown,
        }
    }

    fn guard_rnn(v: &NodeView) -> K3 {
        guard_recurrent_common(v, 0)
    }

    fn guard_gru(v: &NodeView) -> K3 {
        guard_recurrent_common(v, 1)
    }

    fn guard_lstm(v: &NodeView) -> K3 {
        guard_recurrent_common(v, 2)
    }

    fn rec_demand(n: &SourceNode, want_out: usize) -> rc::RecurrentDemand {
        rc::RecurrentDemand {
            sequence: n.outputs.first().is_some_and(|o| !o.is_empty()),
            final_hidden: n.outputs.get(1).is_some_and(|o| !o.is_empty()),
            final_cell: want_out == 3 && n.outputs.get(2).is_some_and(|o| !o.is_empty()),
        }
    }

    /// Pack only demanded named parts in logical slot order (Y, Y_h, Y_c).
    /// The number of returned values equals the number of non-empty output
    /// names, which `OnnxGraph.outs`, `plan` and `fold` all zip non-emptily.
    fn pack_rec_flat(n: &SourceNode, tensors: Vec<rc::RecTensor>) -> Out {
        let mut vals = Vec::with_capacity(tensors.len());
        for (flat, shape) in tensors {
            vals.push(Value::F32(
                ArrayD::from_shape_vec(IxDyn(&shape), flat)
                    .map_err(|_| runtime(n, "recurrent output shape"))?,
            ));
        }
        Ok(vals)
    }

    fn do_rnn(a: &[&Value], n: &SourceNode) -> Out {
        let xv = f32_arg(a, 0, n)?;
        let wv = f32_arg(a, 1, n)?;
        let rv = f32_arg(a, 2, n)?;
        let xf: Vec<f32> = xv.iter().copied().collect();
        let wf: Vec<f32> = wv.iter().copied().collect();
        let rf: Vec<f32> = rv.iter().copied().collect();
        let bf = opt_f32_vec(a, 3, n)?;
        let h0 = opt_f32_vec(a, 5, n)?;
        let hs = if n.attr("hidden_size").is_some() {
            Some(int_attr(n, "hidden_size", 0) as usize)
        } else {
            None
        };
        let outs = norm_res(
            n,
            rc::rnn_f32_demand(
                &xf,
                xv.shape(),
                &wf,
                wv.shape(),
                &rf,
                rv.shape(),
                bf.as_deref(),
                h0.as_deref(),
                hs,
                text(n, "direction", "forward"),
                float(n, "clip"),
                rec_demand(n, 2),
            )
            .map(|p| {
                let mut v = Vec::with_capacity(2);
                if let Some(t) = p.sequence {
                    v.push(t);
                }
                if let Some(t) = p.final_hidden {
                    v.push(t);
                }
                v
            }),
        )?;
        pack_rec_flat(n, outs)
    }

    fn do_gru(a: &[&Value], n: &SourceNode) -> Out {
        let xv = f32_arg(a, 0, n)?;
        let wv = f32_arg(a, 1, n)?;
        let rv = f32_arg(a, 2, n)?;
        let xf: Vec<f32> = xv.iter().copied().collect();
        let wf: Vec<f32> = wv.iter().copied().collect();
        let rf: Vec<f32> = rv.iter().copied().collect();
        let bf = opt_f32_vec(a, 3, n)?;
        let h0 = opt_f32_vec(a, 5, n)?;
        let hs = if n.attr("hidden_size").is_some() {
            Some(int_attr(n, "hidden_size", 0) as usize)
        } else {
            None
        };
        let outs = norm_res(
            n,
            rc::gru_f32_demand(
                &xf,
                xv.shape(),
                &wf,
                wv.shape(),
                &rf,
                rv.shape(),
                bf.as_deref(),
                h0.as_deref(),
                hs,
                text(n, "direction", "forward"),
                float(n, "clip"),
                int_attr(n, "linear_before_reset", 0) != 0,
                rec_demand(n, 2),
            )
            .map(|p| {
                let mut v = Vec::with_capacity(2);
                if let Some(t) = p.sequence {
                    v.push(t);
                }
                if let Some(t) = p.final_hidden {
                    v.push(t);
                }
                v
            }),
        )?;
        pack_rec_flat(n, outs)
    }

    fn do_lstm(a: &[&Value], n: &SourceNode) -> Out {
        let xv = f32_arg(a, 0, n)?;
        let wv = f32_arg(a, 1, n)?;
        let rv = f32_arg(a, 2, n)?;
        let xf: Vec<f32> = xv.iter().copied().collect();
        let wf: Vec<f32> = wv.iter().copied().collect();
        let rf: Vec<f32> = rv.iter().copied().collect();
        let bf = opt_f32_vec(a, 3, n)?;
        let h0 = opt_f32_vec(a, 5, n)?;
        let c0 = opt_f32_vec(a, 6, n)?;
        let pf = opt_f32_vec(a, 7, n)?;
        let hs = if n.attr("hidden_size").is_some() {
            Some(int_attr(n, "hidden_size", 0) as usize)
        } else {
            None
        };
        let outs = norm_res(
            n,
            rc::lstm_f32_demand(
                &xf,
                xv.shape(),
                &wf,
                wv.shape(),
                &rf,
                rv.shape(),
                bf.as_deref(),
                h0.as_deref(),
                c0.as_deref(),
                pf.as_deref(),
                hs,
                text(n, "direction", "forward"),
                float(n, "clip"),
                rec_demand(n, 3),
            )
            .map(|p| {
                let mut v = Vec::with_capacity(3);
                if let Some(t) = p.sequence {
                    v.push(t);
                }
                if let Some(t) = p.final_hidden {
                    v.push(t);
                }
                if let Some(t) = p.final_cell {
                    v.push(t);
                }
                v
            }),
        )?;
        pack_rec_flat(n, outs)
    }

    add(
        "recurrent::rnn_f32, default Tanh layout 0, matmul gates",
        "RNN",
        0,
        &[F32],
        const {
            &[
                free("hidden_size"),
                free("direction"),
                only("layout", 0, 0),
                free("clip"),
            ]
        },
        14..=NEWEST,
        g!(guard_rnn),
        do_rnn,
        REC_NUMERIC,
    );
    add(
        "recurrent::gru_f32, Sigmoid Tanh layout 0, linear_before_reset 0 or 1",
        "GRU",
        0,
        &[F32],
        const {
            &[
                free("hidden_size"),
                free("direction"),
                only("layout", 0, 0),
                free("clip"),
                free("linear_before_reset"),
            ]
        },
        14..=NEWEST,
        g!(guard_gru),
        do_gru,
        REC_NUMERIC,
    );
    add(
        "recurrent::lstm_f32, Sigmoid Tanh Tanh layout 0, peepholes P, input_forget 0",
        "LSTM",
        0,
        &[F32],
        const {
            &[
                free("hidden_size"),
                free("direction"),
                only("layout", 0, 0),
                free("clip"),
                only("input_forget", 0, 0),
            ]
        },
        14..=NEWEST,
        g!(guard_lstm),
        do_lstm,
        REC_NUMERIC,
    );

    // ── version 20: any axis ─────────────────────────────────────────────────────

    // Replaces the field for whole rows of a matrix.
    add(
        "simd::gather_rows_f32 on a matrix, else ndarray select along axis",
        "Gather",
        0,
        &[F32],
        AXIS,
        OPSETS,
        g!(guard_gather_f32),
        do_gather_f32,
        Exact,
    );
    // Replaces the two fields for one axis that is kept.
    add(
        "nn::reduce_mean_f32, any axes, keepdims 0 or 1",
        "ReduceMean",
        0,
        &[F32],
        REDUCE,
        OPSETS,
        g!(guard_axes),
        do_reduce_mean_f32,
        Bounded("f64 sum in input order, one narrowing"),
    );
    // Beside the field for `axis = -1`, which is looked up first.
    add(
        "simd::softmax_axis_f32, the axis moved last",
        "Softmax",
        0,
        &[F32],
        AXIS,
        OPSETS,
        g!(guard_softmax_axis),
        do_softmax,
        Bounded("exp and a sum per row, measured against ONNX Runtime"),
    );

    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean(axes: &[i64]) -> SourceNode {
        SourceNode {
            name: "m".into(),
            op_type: "ReduceMean".into(),
            domain: String::new(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            attributes: vec!["axes".into(), "noop_with_empty_axes".into()],
            attrs: vec![
                ("axes".into(), Attr::Ints(axes.to_vec())),
                ("noop_with_empty_axes".into(), Attr::Int(1)),
            ],
        }
    }

    #[test]
    fn a_mean_over_no_axes_is_the_input() {
        let x = Value::F32(ndarray::arr1(&[-0.0, 1.0]).into_dyn());
        let bits = |v: &Value| -> Vec<u32> {
            let Value::F32(v) = v else { panic!("not f32") };
            v.iter().map(|v| v.to_bits()).collect()
        };
        let y = do_reduce_mean_f32(&[&x], &mean(&[])).unwrap();
        assert_eq!(bits(&y[0]), bits(&x));
    }

    /// Without a static shape the field stays bound, and a bad axis is refused
    /// when the tensor is there. With one, it is refused by the guard.
    #[test]
    fn a_mean_of_unknown_rank_is_checked_at_run_time() {
        let guard = |shape: Option<Vec<Dim>>, axes: &[i64]| {
            let dtype = Some(DType::F32);
            guard_axes(&NodeView {
                node: &mean(axes),
                args: vec![Some(&Fact { dtype, shape })],
                consts: vec![None],
            })
        };
        let two = Some(vec![Dim::Known(2), Dim::Known(3)]);
        assert_eq!(guard(None, &[2]), K3::True);
        assert_eq!(guard(two.clone(), &[1]), K3::True);
        assert_eq!(guard(two, &[2]), K3::False);
        let x = Value::F32(ndarray::ArrayD::zeros(vec![2, 3]));
        assert!(do_reduce_mean_f32(&[&x], &mean(&[2])).is_err());
        assert_eq!(
            do_reduce_mean_f32(&[&x], &mean(&[1])).unwrap()[0].shape(),
            [2, 1]
        );
    }
}
