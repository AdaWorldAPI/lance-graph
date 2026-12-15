//! The improved IEEE float lane ([`Math::Improved`]): thin adapters over the
//! shared native kernels in `lance_graph_onnx::nn` (D-NAM-SHARED-1).
//!
//! The arithmetic that used to live here (f64 `add_mul` convolution, f64
//! reductions, single-narrowing RSQRT / SQUARED_DIFFERENCE / LOGISTIC) moved
//! to `lance-graph-onnx` so ONNX and TFLite are two frontends over one method
//! set; what stays here is the TFLite vocabulary: NHWC / OHWI layouts, SAME
//! and VALID padding turned into explicit pads, the TFLite NaN policies
//! (`RELU` maps NaN to +0), and constants passed as binary16 bits. The
//! numeric text below describes the shared kernels and is kept as the lane's
//! contract.
//!
//! LiteRT's `BUILTIN_REF` float kernels accumulate in f32 with a separate
//! rounded multiply and rounded add per step and round-trip FP16 weights
//! through a per-inference DEQUANTIZE. This lane does not copy that. The
//! LiteRT arithmetic stays available as [`Math::LiteRtParity`], the evidence
//! lane; here every kernel states its operand widths, where it widens and
//! why, and its roundings.
//!
//! # FP16 constants
//!
//! FP16 weights, biases and PRELU alphas stay binary16 in the constant table
//! ([`crate::exec::Prepared`] forwards a DEQUANTIZE of a constant as the
//! binary16 value itself, once, at prepare time; the operator never runs).
//! A consumer reads an element and widens it in place: binary16 widens to f64
//! exactly (11-bit significand, exponent range inside f64), one direction,
//! never narrowed back. A widened row is at most one output-channel row
//! (`co` values) held in a scratch buffer while it is reused across a block of
//! output pixels; no widened copy of a constant tensor is made.
//!
//! # Multiply-accumulate (CONV_2D, DEPTHWISE_CONV_2D)
//!
//! Operand widths: f32 activations, binary16 or f32 weights, f32 bias. The
//! widening to f64 is required by the accumulation, not by range: a binary16
//! (11-bit) times an f32 (24-bit) significand is 35 bits and an f32 times an
//! f32 is 48 bits, so **every product is exact in f64** (53 bits): zero
//! roundings in a product. The running sum is f64 on
//! `ndarray::simd::add_mul_f64` (a single-rounded FMA per tap, product exact
//! so the fusion is moot). That sum is not integer-exact: each of the `k`
//! additions rounds at 2^-53 relative, so a dot of `k` terms carries at most
//! about `k * 2^-53` relative error, below `2^-39` for `k < 2^14` against an
//! f32 ulp of `2^-24` (documented limit, see the board entry: a strictly
//! exact accumulation needs an integer super-accumulator and is not done).
//! The bias is added in f64 and the value is narrowed to f32 **once**
//! (round-to-nearest-even, the only rounding that is visible: the tensor
//! leaves the MAC into an f32 tensor). Activation (RELU) is exact and applied
//! after the narrowing.
//!
//! Layout: output-channel vectors. CONV_2D accumulates
//! `acc[pixel][oc..] += x_scalar * w_row[oc..]` over taps `(ky, kx, ci)`;
//! DEPTHWISE_CONV_2D accumulates `acc[pixel][c..] += x[pixel][c..] * w_tap[c..]`.
//!
//! # Reductions
//!
//! MEAN/SUM accumulate the f32 inputs in f64 (exact widening, input order),
//! divide by the count in f64 for MEAN and narrow once. `ndarray`'s
//! `hpc::reductions::sum_f32` is multi-accumulator f32 (not compensated) and
//! the only compensated sum in ndarray (`linalg::loss::kahan_sum`) is private
//! and f32, so the f64 accumulator is the available exact-ish method.
//!
//! # Other ops
//!
//! RSQRT, SQUARED_DIFFERENCE and LOGISTIC are evaluated in f64 and narrowed
//! once (LiteRT: 2, 2 and 3 f32 roundings). ADD, SUB, MUL, DIV, SQRT, NEG are
//! one IEEE f32 operation (0 or 1 rounding) and shared with the parity lane;
//! RELU, PRELU's positive branch, PAD and MAX_POOL are exact selections.

use lance_graph_onnx::bounded;
use lance_graph_onnx::nn::{
    self, Activation, Conv2d, Dense, FilterLayout, Floats, Layout, MaxPool2d, NanPolicy, PoolNan,
};

use crate::kernels::{pad_dim, Config, Math, Operand};
use crate::model::{Act, Builtin, Op, Options, Padding, Tensor};
use crate::value::{err, Data, KResult, KernelError, Value};

/// A shared-kernel refusal as a kernel error.
fn refused(r: lance_graph_onnx::Refusal) -> KernelError {
    KernelError(format!("{r:?}"))
}

fn value(d: Dense<f32>) -> Value {
    Value {
        shape: d.shape,
        data: Data::F32(d.data),
    }
}

/// TFLite fuses RELU with `std::max(0, x)`: NaN becomes +0.
fn act_of(a: Act) -> Activation {
    match a {
        Act::None => Activation::None,
        Act::Relu => Activation::Relu(NanPolicy::ToZero),
    }
}

/// Output size and `[before, after]` padding of one spatial dimension.
fn explicit(
    padding: Padding,
    input: usize,
    filter: usize,
    stride: usize,
) -> KResult<(usize, [usize; 2])> {
    let (out, before) = pad_dim(padding, input, filter, stride)?;
    let total = ((out - 1) * stride + filter).saturating_sub(input);
    Ok((out, [before, total - before]))
}

/// Operators with a binary16-aware kernel; every other operator widens a
/// binary16 operand exactly before it runs (only constants reach it).
fn f16_aware(op: Builtin) -> bool {
    matches!(
        op,
        Builtin::Conv2d
            | Builtin::DepthwiseConv2d
            | Builtin::Prelu
            | Builtin::Add
            | Builtin::Sub
            | Builtin::Mul
    )
}

/// The improved kernel for `op`, or `None` when the parity kernel is already
/// the improved one (single IEEE operations).
pub fn eval(
    op: &Op,
    ins: &[Option<Operand>],
    outs: &[&Tensor],
    cfg: Config,
) -> KResult<Option<Vec<Value>>> {
    if !f16_aware(op.op)
        && ins
            .iter()
            .flatten()
            .any(|o| matches!(o.value.data, Data::F16(_)))
    {
        let owned: Vec<Option<Value>> = ins
            .iter()
            .map(|o| o.as_ref().map(|o| o.value.widened()))
            .collect();
        let rebuilt: Vec<Option<Operand>> = ins
            .iter()
            .zip(&owned)
            .map(|(o, v)| match (o, v) {
                (Some(o), Some(v)) => Some(Operand {
                    value: v,
                    tensor: o.tensor,
                }),
                _ => None,
            })
            .collect();
        return crate::kernels::eval(op, &rebuilt, outs, cfg).map(Some);
    }
    let req = |i: usize| -> KResult<&Operand> {
        ins.get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| KernelError(format!("{:?}: input {i} missing", op.op)))
    };
    let bias = ins.get(2).and_then(Option::as_ref);
    let one = |v: KResult<Value>| v.map(|v| Some(vec![v]));
    match op.op {
        Builtin::Conv2d if req(0)?.value.dtype() == crate::model::DType::F32 => {
            one(conv2d(req(0)?, req(1)?, bias, &op.options))
        }
        Builtin::DepthwiseConv2d => one(depthwise(req(0)?, req(1)?, bias, &op.options)),
        Builtin::Mean | Builtin::Sum if cfg.math == Math::Improved => {
            let Options::Reducer { keep_dims } = op.options else {
                return err("reducer options");
            };
            one(reduce(req(0)?.value, req(1)?.value, keep_dims, op.op))
        }
        Builtin::Rsqrt => one(rsqrt(req(0)?.value)),
        Builtin::SquaredDifference => one(squared_difference(req(0)?.value, req(1)?.value)),
        Builtin::Logistic => one(logistic(req(0)?.value)),
        Builtin::Relu => one(relu(req(0)?.value)),
        Builtin::Prelu => one(prelu(req(0)?.value, req(1)?.value)),
        Builtin::Pad => one(pad(req(0)?.value, req(1)?.value)),
        Builtin::MaxPool2d if req(0)?.value.dtype() == crate::model::DType::F32 => {
            one(max_pool(req(0)?.value, &op.options))
        }
        _ => Ok(None),
    }
}

fn bias_of<'a>(bias: Option<&'a Operand>, n: usize) -> KResult<Option<Floats<'a>>> {
    let b = bias.map(|b| b.value.float_src()).transpose()?;
    if b.is_some_and(|b| b.len() != n) {
        return err("bias length");
    }
    Ok(b)
}

/// CONV_2D f32 (NHWC input, OHWI filter, `group = c / filter_c`; dilation 1
/// refused at intake): `nn::conv2d`. Rounding ledger: products 0, f64
/// accumulation sub-f32, one narrowing to f32 per output after the f64 bias add.
pub fn conv2d(x: &Operand, f: &Operand, bias: Option<&Operand>, opt: &Options) -> KResult<Value> {
    let Options::Conv2d {
        padding,
        stride,
        act,
    } = opt
    else {
        return err("conv options");
    };
    let [n, h, w, ci] = x.value.shape[..] else {
        return err("conv input rank");
    };
    let [co, fh, fw, fci] = f.value.shape[..] else {
        return err("conv filter rank");
    };
    if fci == 0 || ci % fci != 0 {
        return err("conv: filter input channels do not divide the input channels");
    }
    let (sy, sx) = (stride.0 as usize, stride.1 as usize);
    let (_, py) = explicit(*padding, h, fh, sy)?;
    let (_, px) = explicit(*padding, w, fw, sx)?;
    let spec = Conv2d {
        layout: Layout::Nhwc,
        filter: FilterLayout::Ohwi,
        group: ci / fci,
        stride: [sy, sx],
        dilation: [1, 1],
        pads: [py[0], px[0], py[1], px[1]],
        activation: act_of(*act),
    };
    let bs = bias_of(bias, co)?;
    nn::conv2d(
        &spec,
        x.value.f32()?,
        [n, ci, h, w],
        f.value.float_src()?,
        [co, fci, fh, fw],
        bs,
    )
    .map(value)
    .map_err(refused)
}

/// DEPTHWISE_CONV_2D f32, filter `[1, fh, fw, C * multiplier]`
/// (`FilterLayout::Hwo`, `group = C`). Same widths and ledger as [`conv2d`].
pub fn depthwise(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    opt: &Options,
) -> KResult<Value> {
    let Options::Depthwise {
        padding,
        stride,
        act,
    } = opt
    else {
        return err("depthwise options");
    };
    let [n, h, w, c] = x.value.shape[..] else {
        return err("depthwise input rank");
    };
    let [one, fh, fw, fc] = f.value.shape[..] else {
        return err("depthwise filter rank");
    };
    if one != 1 || c == 0 || fc % c != 0 {
        return err("depthwise: filter must be [1, fh, fw, C * depth_multiplier]");
    }
    let (sy, sx) = (stride.0 as usize, stride.1 as usize);
    let (_, py) = explicit(*padding, h, fh, sy)?;
    let (_, px) = explicit(*padding, w, fw, sx)?;
    let spec = Conv2d {
        layout: Layout::Nhwc,
        filter: FilterLayout::Hwo,
        group: c,
        stride: [sy, sx],
        dilation: [1, 1],
        pads: [py[0], px[0], py[1], px[1]],
        activation: act_of(*act),
    };
    let bs = bias_of(bias, fc)?;
    nn::conv2d(
        &spec,
        x.value.f32()?,
        [n, c, h, w],
        f.value.float_src()?,
        [fc, 1, fh, fw],
        bs,
    )
    .map(value)
    .map_err(refused)
}

/// MEAN / SUM: `nn::reduce_mean_f32` / `nn::reduce_sum_f32` (f64 accumulator,
/// input order, one narrowing).
pub fn reduce(x: &Value, axes: &Value, keep_dims: bool, op: Builtin) -> KResult<Value> {
    let axes: Vec<i64> = axes.i32()?.iter().map(|&a| i64::from(a)).collect();
    let xs = x.f32()?;
    match op {
        Builtin::Mean => nn::reduce_mean_f32(xs, &x.shape, &axes, keep_dims),
        _ => nn::reduce_sum_f32(xs, &x.shape, &axes, keep_dims),
    }
    .map(value)
    .map_err(refused)
}

/// RSQRT: `bounded::rsqrt_f32` (f64, one narrowing; LiteRT: two).
pub fn rsqrt(x: &Value) -> KResult<Value> {
    let xs = x.f32()?;
    let mut out = vec![0f32; xs.len()];
    bounded::rsqrt_f32(xs, &mut out).map_err(refused)?;
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(out),
    })
}

fn view(v: &Value) -> KResult<ndarray::ArrayViewD<'_, f32>> {
    ndarray::ArrayViewD::from_shape(ndarray::IxDyn(&v.shape), v.f32()?)
        .map_err(|e| KernelError(e.to_string()))
}

/// SQUARED_DIFFERENCE: `bounded::squared_difference_f32` (f64, one narrowing;
/// LiteRT: two).
pub fn squared_difference(a: &Value, b: &Value) -> KResult<Value> {
    let d = bounded::squared_difference_f32(view(a)?, view(b)?).map_err(refused)?;
    Ok(Value {
        shape: d.shape().to_vec(),
        data: Data::F32(d.iter().copied().collect()),
    })
}

/// LOGISTIC: `bounded::logistic_f32` (f64 on `vml::vdexp`, one narrowing;
/// LiteRT: three roundings plus cutoffs).
pub fn logistic(x: &Value) -> KResult<Value> {
    let xs = x.f32()?;
    let mut out = vec![0f32; xs.len()];
    bounded::logistic_f32(xs, &mut out).map_err(refused)?;
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(out),
    })
}

/// RELU: `nn::relu` with the TFLite policy (NaN and -0.0 give +0.0).
pub fn relu(x: &Value) -> KResult<Value> {
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(nn::relu(x.f32()?, NanPolicy::ToZero)),
    })
}

/// PRELU: `nn::prelu`; `alpha` may be binary16 (read in place).
pub fn prelu(x: &Value, alpha: &Value) -> KResult<Value> {
    nn::prelu(x.f32()?, &x.shape, alpha.float_src()?, &alpha.shape)
        .map(value)
        .map_err(refused)
}

/// PAD f32 with 0.0: `nn::pad`; `paddings` is `[rank, 2]` i32, negatives refused.
pub fn pad(x: &Value, paddings: &Value) -> KResult<Value> {
    let p = paddings.i32()?;
    if p.iter().any(|&v| v < 0) {
        return err("PAD with a negative padding");
    }
    let pads: Vec<[usize; 2]> = p
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| [c[0] as usize, c[1] as usize])
        .collect();
    if p.len() % 2 != 0 || pads.len() != x.shape.len() {
        return err(format!(
            "PAD paddings {} entries for rank {}",
            p.len(),
            x.shape.len()
        ));
    }
    nn::pad(x.f32()?, &x.shape, &pads, 0.0)
        .map(value)
        .map_err(refused)
}

/// MAX_POOL_2D f32: `nn::max_pool2d` (NaN taps ignored, window clipped).
pub fn max_pool(x: &Value, opt: &Options) -> KResult<Value> {
    let Options::Pool2d {
        padding,
        stride,
        filter,
        act,
    } = opt
    else {
        return err("pool options");
    };
    let [n, h, w, c] = x.shape[..] else {
        return err("pool input rank");
    };
    let (fh, fw) = (filter.0 as usize, filter.1 as usize);
    let (_, py) = explicit(*padding, h, fh, stride.0 as usize)?;
    let (_, px) = explicit(*padding, w, fw, stride.1 as usize)?;
    let spec = MaxPool2d {
        layout: Layout::Nhwc,
        window: [fh, fw],
        stride: [stride.0 as usize, stride.1 as usize],
        pads: [py[0], px[0], py[1], px[1]],
        nan: PoolNan::Ignore,
        activation: act_of(*act),
    };
    nn::max_pool2d(&spec, x.f32()?, [n, c, h, w])
        .map(value)
        .map_err(refused)
}

#[cfg(test)]
mod tests {
    //! Hand values for the improved kernels, including the add_mul
    //! accumulation path and the compensated-versus-sequential sum.
    use super::*;
    use crate::model::{Act, DType, Padding};

    fn f(shape: &[usize], v: &[f32]) -> Value {
        Value {
            shape: shape.to_vec(),
            data: Data::F32(v.to_vec()),
        }
    }
    fn t(dtype: DType, shape: &[i32]) -> Tensor {
        Tensor {
            name: String::new(),
            shape: shape.to_vec(),
            dtype,
            buffer: 0,
            quant: None,
        }
    }
    fn op<'a>(v: &'a Value, t: &'a Tensor) -> Operand<'a> {
        Operand {
            value: v,
            tensor: t,
        }
    }

    #[test]
    fn conv_accumulates_wide_and_rounds_once() {
        // 1x1 conv, ci = 3: 1e8 + 1 + 1 - 1e8 = 2 exactly; a sequential f32
        // sum gives 0 (1e8 + 1 = 1e8 in f32).
        let x = f(&[1, 1, 1, 4], &[1.0, 1.0, 1.0, 1.0]);
        let w = f(&[1, 1, 1, 4], &[1e8, 1.0, 1.0, -1e8]);
        let (tx, tw) = (t(DType::F32, &[1, 1, 1, 4]), t(DType::F32, &[1, 1, 1, 4]));
        let opt = Options::Conv2d {
            padding: Padding::Valid,
            stride: (1, 1),
            act: Act::None,
        };
        let y = conv2d(&op(&x, &tx), &op(&w, &tw), None, &opt).unwrap();
        assert_eq!(y.f32().unwrap(), &[2.0]);
        let seq = crate::kernels::conv2d_f32(&op(&x, &tx), &op(&w, &tw), None, &opt).unwrap();
        assert_eq!(
            seq.f32().unwrap(),
            &[0.0],
            "the parity lane keeps LiteRT's f32 sum"
        );
    }

    #[test]
    fn conv_reads_binary16_weights_and_bias_in_place() {
        // weights 0.5, -2.0 (binary16 0x3800, 0xC000), bias 1.0 (0x3C00).
        let tw = t(DType::F16, &[1, 1, 1, 2]);
        let w = Value::from_constant(&tw, &[0x00, 0x38, 0x00, 0xC0]).unwrap();
        let tb = t(DType::F16, &[1]);
        let b = Value::from_constant(&tb, &[0x00, 0x3C]).unwrap();
        let x = f(&[1, 2, 1, 2], &[4.0, 1.0, 2.0, -3.0]);
        let tx = t(DType::F32, &[1, 2, 1, 2]);
        let opt = Options::Conv2d {
            padding: Padding::Valid,
            stride: (1, 1),
            act: Act::Relu,
        };
        let y = conv2d(&op(&x, &tx), &op(&w, &tw), Some(&op(&b, &tb)), &opt).unwrap();
        // 4*0.5 + 1*-2 + 1 = 1; 2*0.5 + -3*-2 + 1 = 8.
        assert_eq!(y.f32().unwrap(), &[1.0, 8.0]);
    }

    #[test]
    fn conv_blocks_agree_across_the_block_boundary() {
        // 1 x 1 x 20 pixels (more than BLOCK), 1x1 conv, SAME stride 1.
        let xs: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let x = f(&[1, 1, 20, 1], &xs);
        let w = f(&[2, 1, 1, 1], &[2.0, -1.0]);
        let (tx, tw) = (t(DType::F32, &[1, 1, 20, 1]), t(DType::F32, &[2, 1, 1, 1]));
        let opt = Options::Conv2d {
            padding: Padding::Same,
            stride: (1, 1),
            act: Act::None,
        };
        let y = conv2d(&op(&x, &tx), &op(&w, &tw), None, &opt).unwrap();
        let v = y.f32().unwrap();
        for i in 0..20 {
            assert_eq!((v[2 * i], v[2 * i + 1]), (2.0 * i as f32, -(i as f32)));
        }
    }

    #[test]
    fn depthwise_matches_hand_values_with_binary16_filter() {
        let x = f(&[1, 2, 2, 2], &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0]);
        // filter [1,2,2,2] all 1.0 (0x3C00) on channel 0, 0.5 (0x3800) on channel 1.
        let tw = t(DType::F16, &[1, 2, 2, 2]);
        let one_half = [0x00u8, 0x3C, 0x00, 0x38];
        let bytes: Vec<u8> = one_half.iter().cycle().take(16).copied().collect();
        let w = Value::from_constant(&tw, &bytes).unwrap();
        let tx = t(DType::F32, &[1, 2, 2, 2]);
        let opt = Options::Depthwise {
            padding: Padding::Valid,
            stride: (1, 1),
            act: Act::None,
        };
        let y = depthwise(&op(&x, &tx), &op(&w, &tw), None, &opt).unwrap();
        assert_eq!(y.f32().unwrap(), &[10.0, 50.0]);
    }

    #[test]
    fn reduce_wide_sum_recovers_what_a_sequential_sum_loses() {
        let x = f(&[4], &[1e8, 1.0, 1.0, -1e8]);
        let axes = Value {
            shape: vec![1],
            data: Data::I32(vec![0]),
        };
        assert_eq!(
            reduce(&x, &axes, false, Builtin::Sum)
                .unwrap()
                .f32()
                .unwrap(),
            &[2.0]
        );
        assert_eq!(
            reduce(&x, &axes, false, Builtin::Mean)
                .unwrap()
                .f32()
                .unwrap(),
            &[0.5]
        );
    }

    #[test]
    fn single_rounding_unary_chain() {
        // rsqrt(4) = 0.5; (3 - 1)^2 = 4; logistic(0) = 0.5.
        assert_eq!(rsqrt(&f(&[1], &[4.0])).unwrap().f32().unwrap(), &[0.5]);
        assert_eq!(
            squared_difference(&f(&[1], &[3.0]), &f(&[1], &[1.0]))
                .unwrap()
                .f32()
                .unwrap(),
            &[4.0]
        );
        assert_eq!(logistic(&f(&[1], &[0.0])).unwrap().f32().unwrap(), &[0.5]);
    }

    #[test]
    fn adapters_apply_the_tflite_policies_through_the_shared_kernels() {
        // RELU: NaN and -0.0 give +0.0 (TFLite), not NaN (ONNX).
        let r = relu(&f(&[3], &[f32::NAN, -0.0, 2.0])).unwrap();
        assert_eq!(
            r.f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [0.0f32, 0.0, 2.0].map(f32::to_bits)
        );
        // MAX_POOL: a NaN tap is ignored; an all -inf window stays -inf.
        let opt = Options::Pool2d {
            padding: Padding::Valid,
            stride: (1, 1),
            filter: (1, 2),
            act: Act::None,
        };
        let p = max_pool(&f(&[1, 1, 2, 1], &[f32::NAN, 4.0]), &opt).unwrap();
        assert_eq!(p.f32().unwrap(), &[4.0]);
        let p = max_pool(&f(&[1, 1, 2, 1], &[f32::NEG_INFINITY; 2]), &opt).unwrap();
        assert_eq!(p.f32().unwrap(), &[f32::NEG_INFINITY]);
        // DEPTHWISE with depth multiplier 2: channel oc reads input channel oc / 2.
        let x = f(&[1, 1, 1, 2], &[3.0, 5.0]);
        let w = f(&[1, 1, 1, 4], &[1.0, 2.0, 10.0, 20.0]);
        let (tx, tw) = (t(DType::F32, &[1, 1, 1, 2]), t(DType::F32, &[1, 1, 1, 4]));
        let opt = Options::Depthwise {
            padding: Padding::Valid,
            stride: (1, 1),
            act: Act::None,
        };
        let y = depthwise(&op(&x, &tx), &op(&w, &tw), None, &opt).unwrap();
        assert_eq!(y.f32().unwrap(), &[3.0, 6.0, 50.0, 100.0]);
    }
}
