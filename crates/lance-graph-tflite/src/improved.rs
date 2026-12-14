//! The improved IEEE float lane ([`Math::Improved`]).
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

use ndarray::hpc::vml::vdexp;
use ndarray::simd::add_mul_f64;

use crate::kernels::{binary_indices, clamp_f32, pad_dim, Config, Math, Operand};
use crate::model::{Builtin, Op, Options, Tensor};
use crate::value::{err, Data, F32Src, KResult, KernelError, Value};

/// Output pixels that share one widened weight row.
const BLOCK: usize = 16;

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
/// the improved one (exact selections, single IEEE operations).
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
        _ => Ok(None),
    }
}

fn bias_of<'a>(bias: Option<&'a Operand>, n: usize) -> KResult<Option<F32Src<'a>>> {
    let b = bias.map(|b| b.value.float_src()).transpose()?;
    if b.is_some_and(|b| b.len() != n) {
        return err("bias length");
    }
    Ok(b)
}

/// CONV_2D f32 (NHWC input, OHWI filter, groups and dilation refused at
/// intake). Rounding ledger: products 0, f64 accumulation sub-f32, one
/// narrowing to f32 per output (round-to-nearest-even) after the f64 bias add.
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
    if fci != ci {
        return err("conv: filter input channels differ (groups are not implemented)");
    }
    let (sy, sx) = (stride.0 as usize, stride.1 as usize);
    let (oh, ph) = pad_dim(*padding, h, fh, sy)?;
    let (ow, pw) = pad_dim(*padding, w, fw, sx)?;
    let xi = x.value.f32()?;
    let fs = f.value.float_src()?;
    let bs = bias_of(bias, co)?;
    let mut o = vec![0f32; n * oh * ow * co];
    let mut acc = vec![0f64; BLOCK * co];
    let mut wrow = vec![0f64; co];
    let mut xs = vec![0f64; co];
    for b in 0..n {
        for oy in 0..oh {
            let y0 = (oy * sy) as isize - ph as isize;
            for ox0 in (0..ow).step_by(BLOCK) {
                let pn = BLOCK.min(ow - ox0);
                acc[..pn * co].fill(0.0);
                for ky in 0..fh {
                    let iy = y0 + ky as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..fw {
                        let tap = |p: usize| -> Option<usize> {
                            let ix = ((ox0 + p) * sx + kx) as isize - pw as isize;
                            (ix >= 0 && ix < w as isize)
                                .then(|| ((b * h + iy as usize) * w + ix as usize) * ci)
                        };
                        if (0..pn).all(|p| tap(p).is_none()) {
                            continue;
                        }
                        for k in 0..ci {
                            for (oc, wr) in wrow.iter_mut().enumerate() {
                                *wr = f64::from(fs.get(((oc * fh + ky) * fw + kx) * ci + k));
                            }
                            for p in 0..pn {
                                if let Some(ib) = tap(p) {
                                    xs.fill(f64::from(xi[ib + k]));
                                    add_mul_f64(&mut acc[p * co..(p + 1) * co], &xs, &wrow);
                                }
                            }
                        }
                    }
                }
                for p in 0..pn {
                    let base = ((b * oh + oy) * ow + ox0 + p) * co;
                    for oc in 0..co {
                        let total = acc[p * co + oc] + bs.map_or(0.0, |b| f64::from(b.get(oc)));
                        o[base + oc] = clamp_f32(*act, total as f32);
                    }
                }
            }
        }
    }
    Ok(Value {
        shape: vec![n, oh, ow, co],
        data: Data::F32(o),
    })
}

/// DEPTHWISE_CONV_2D f32, depth multiplier 1. Same widths and ledger as
/// [`conv2d`]; the multiply-accumulate is lane-wise over channels.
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
    if one != 1 || fc != c {
        return err("depthwise: filter must be [1, fh, fw, C] (depth multiplier 1)");
    }
    let (sy, sx) = (stride.0 as usize, stride.1 as usize);
    let (oh, ph) = pad_dim(*padding, h, fh, sy)?;
    let (ow, pw) = pad_dim(*padding, w, fw, sx)?;
    let xi = x.value.f32()?;
    let fs = f.value.float_src()?;
    let bs = bias_of(bias, c)?;
    let mut o = vec![0f32; n * oh * ow * c];
    let mut acc = vec![0f64; BLOCK * c];
    let mut wrow = vec![0f64; c];
    let mut xr = vec![0f64; c];
    for b in 0..n {
        for oy in 0..oh {
            let y0 = (oy * sy) as isize - ph as isize;
            for ox0 in (0..ow).step_by(BLOCK) {
                let pn = BLOCK.min(ow - ox0);
                acc[..pn * c].fill(0.0);
                for ky in 0..fh {
                    let iy = y0 + ky as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..fw {
                        let mut widened = false;
                        for p in 0..pn {
                            let ix = ((ox0 + p) * sx + kx) as isize - pw as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            if !widened {
                                for (ch, wr) in wrow.iter_mut().enumerate() {
                                    *wr = f64::from(fs.get((ky * fw + kx) * c + ch));
                                }
                                widened = true;
                            }
                            let ib = ((b * h + iy as usize) * w + ix as usize) * c;
                            for (xd, &xv) in xr.iter_mut().zip(&xi[ib..ib + c]) {
                                *xd = f64::from(xv);
                            }
                            add_mul_f64(&mut acc[p * c..(p + 1) * c], &xr, &wrow);
                        }
                    }
                }
                for p in 0..pn {
                    let base = ((b * oh + oy) * ow + ox0 + p) * c;
                    for ch in 0..c {
                        let total = acc[p * c + ch] + bs.map_or(0.0, |b| f64::from(b.get(ch)));
                        o[base + ch] = clamp_f32(*act, total as f32);
                    }
                }
            }
        }
    }
    Ok(Value {
        shape: vec![n, oh, ow, c],
        data: Data::F32(o),
    })
}

/// MEAN / SUM with an f64 accumulator (see the module doc). Ledger: sub-f32
/// f64 additions; MEAN adds one f64 division; one narrowing to f32 (RNE).
pub fn reduce(x: &Value, axes: &Value, keep_dims: bool, op: Builtin) -> KResult<Value> {
    let rank = x.shape.len();
    let mut reduced = vec![false; rank];
    for &a in axes.i32()? {
        reduced[crate::kernels::axis(a, rank)?] = true;
    }
    let out_full: Vec<usize> = x
        .shape
        .iter()
        .zip(&reduced)
        .map(|(&d, &r)| if r { 1 } else { d })
        .collect();
    let ostr = Value::strides(&out_full);
    let istr = Value::strides(&x.shape);
    let v = x.f32()?;
    let mut acc = vec![0f64; out_full.iter().product()];
    for (flat, &val) in v.iter().enumerate() {
        let mut o = 0;
        for d in 0..rank {
            if !reduced[d] {
                o += (flat / istr[d]) % x.shape[d] * ostr[d];
            }
        }
        acc[o] += f64::from(val);
    }
    let count: usize = x
        .shape
        .iter()
        .zip(&reduced)
        .filter(|(_, &r)| r)
        .map(|(&d, _)| d)
        .product();
    let data = acc
        .iter()
        .map(|&a| {
            if op == Builtin::Mean {
                (a / count as f64) as f32
            } else {
                a as f32
            }
        })
        .collect();
    let shape = if keep_dims {
        out_full
    } else {
        x.shape
            .iter()
            .zip(&reduced)
            .filter(|(_, &r)| !r)
            .map(|(&d, _)| d)
            .collect()
    };
    Ok(Value {
        shape,
        data: Data::F32(data),
    })
}

/// RSQRT in f64 (`1 / sqrt(x)`, both f64 operations below an f32 ulp), then
/// one narrowing to f32 (LiteRT: sqrt rounded to f32, then 1/· rounded: two).
pub fn rsqrt(x: &Value) -> KResult<Value> {
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(
            x.f32()?
                .iter()
                .map(|&v| (1.0 / f64::from(v).sqrt()) as f32)
                .collect(),
        ),
    })
}

/// SQUARED_DIFFERENCE: `(a - b)^2` in f64 with one narrowing to f32 (LiteRT:
/// the difference rounded to f32, then the square rounded: two).
pub fn squared_difference(a: &Value, b: &Value) -> KResult<Value> {
    let (shape, ia, ib) = binary_indices(a, b)?;
    let (va, vb) = (a.f32()?, b.f32()?);
    let data = ia
        .iter()
        .zip(&ib)
        .map(|(&i, &j)| {
            let d = f64::from(va[i]) - f64::from(vb[j]);
            (d * d) as f32
        })
        .collect();
    Ok(Value {
        shape,
        data: Data::F32(data),
    })
}

/// LOGISTIC: `1 / (1 + exp(-x))` evaluated in f64 on `ndarray::hpc::vml::vdexp`
/// and narrowed once (LiteRT: three f32 roundings plus cutoffs).
pub fn logistic(x: &Value) -> KResult<Value> {
    let neg: Vec<f64> = x.f32()?.iter().map(|&v| -f64::from(v)).collect();
    let mut e = vec![0f64; neg.len()];
    vdexp(
        ndarray::ArrayView1::from(&neg[..]),
        ndarray::ArrayViewMut1::from(&mut e[..]),
    );
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(e.iter().map(|&e| (1.0 / (1.0 + e)) as f32).collect()),
    })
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
}
