//! The native kernels, reference lane: TFLite `BUILTIN_REF` semantics.
//!
//! Integer requantization goes through `ndarray::simd` (`srdhm_i32`,
//! `rounding_divide_by_pot_i32`, `multiply_by_quantized_multiplier_i32`,
//! `quantize_multiplier`), the gemmlowp/TFLM double-rounding port. Float
//! kernels keep the reference accumulation order (sequential sums, no FMA),
//! so they can be compared bit for bit. Every operand shape or parameter
//! outside what a kernel implements is a [`KernelError`].

use ndarray::simd::{
    multiply_by_quantized_multiplier_i32, multiply_by_quantized_multiplier_single_rounding_i32,
    quantize_multiplier, rounding_divide_by_pot_i32, srdhm_i32, I32x16, I8x64, U8x64,
};

use crate::model::{Act, Builtin, Op, Options, Padding, Tensor};
use crate::value::{err, Data, KResult, KernelError, Value};

/// How `MultiplyByQuantizedMultiplier` rounds: TFLM's default double
/// rounding, or the `TFLITE_SINGLE_ROUNDING` build. Both are ndarray kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    Double,
    Single,
}

/// What a kernel run is parameterized by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub rounding: Rounding,
}

impl Rounding {
    /// `MultiplyByQuantizedMultiplier(x, m, shift)`.
    #[must_use]
    pub fn mbqm(self, x: i32, m: i32, shift: i32) -> i32 {
        match self {
            Rounding::Double => multiply_by_quantized_multiplier_i32(x, m, shift),
            Rounding::Single => multiply_by_quantized_multiplier_single_rounding_i32(x, m, shift),
        }
    }

    /// `MultiplyByQuantizedMultiplierSmallerThanOneExp(x, m, left_shift)`.
    /// The single-rounding build forwards to `MultiplyByQuantizedMultiplier`.
    #[must_use]
    pub fn mbqm_small(self, x: i32, m: i32, left_shift: i32) -> i32 {
        match self {
            Rounding::Double => rounding_divide_by_pot_i32(srdhm_i32(x, m), -left_shift),
            Rounding::Single => single_signed(x, m, left_shift),
        }
    }
}

/// The single-rounding multiply for any multiplier sign (SUB negates one).
fn single_signed(x: i32, m: i32, shift: i32) -> i32 {
    let total = (31 - shift).clamp(1, 62);
    ((i64::from(x) * i64::from(m) + (1i64 << (total - 1))) >> total) as i32
}

/// One input operand: its runtime value and its static tensor metadata.
pub struct Operand<'a> {
    pub value: &'a Value,
    pub tensor: &'a Tensor,
}

/// Per-tensor `(scale, zero_point)`.
pub fn q1(t: &Tensor) -> KResult<(f32, i32)> {
    let q = t
        .quant
        .as_ref()
        .ok_or_else(|| KernelError(format!("tensor '{}' is not quantized", t.name)))?;
    if q.scale.len() != 1 {
        return err(format!(
            "tensor '{}' is per-channel where per-tensor is required",
            t.name
        ));
    }
    Ok((q.scale[0], q.zero_point[0] as i32))
}

/// `QuantizeMultiplierSmallerThanOneExp`: the multiplier must be below one.
fn quantize_small(m: f64) -> KResult<(i32, i32)> {
    let (q, shift) = quantize_multiplier(m);
    if shift > 0 {
        return err(format!("multiplier {m} is not smaller than one"));
    }
    Ok((q, shift))
}

/// Integer activation range for an int8/uint8 output.
fn act_range(act: Act, out: &Tensor, lo: i32, hi: i32) -> KResult<(i32, i32)> {
    Ok(match act {
        Act::None => (lo, hi),
        // CalculateActivationRangeQuantized: max(qmin, zp + round(0 / scale)).
        Act::Relu => ((q1(out)?.1).max(lo), hi),
    })
}

fn clamp_f32(act: Act, v: f32) -> f32 {
    match act {
        Act::None => v,
        Act::Relu => v.max(0.0),
    }
}

/// Numpy broadcast of two shapes; `None` when incompatible.
fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i + a.len() >= n {
            a[i + a.len() - n]
        } else {
            1
        };
        let db = if i + b.len() >= n {
            b[i + b.len() - n]
        } else {
            1
        };
        out[i] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

/// For every output position, the flat index into an operand of `shape`.
fn broadcast_index(out: &[usize], shape: &[usize]) -> Vec<usize> {
    let n = out.len();
    let ostr = Value::strides(out);
    let sstr = Value::strides(shape);
    let total: usize = out.iter().product();
    (0..total)
        .map(|flat| {
            let mut idx = 0;
            for d in 0..n {
                let coord = flat / ostr[d] % out[d];
                if d + shape.len() >= n {
                    let sd = d + shape.len() - n;
                    if shape[sd] != 1 {
                        idx += coord * sstr[sd];
                    }
                }
            }
            idx
        })
        .collect()
}

fn binary_indices(a: &Value, b: &Value) -> KResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let out = broadcast(&a.shape, &b.shape).ok_or_else(|| {
        KernelError(format!(
            "shapes {:?} and {:?} do not broadcast",
            a.shape, b.shape
        ))
    })?;
    let ia = broadcast_index(&out, &a.shape);
    let ib = broadcast_index(&out, &b.shape);
    Ok((out, ia, ib))
}

/// Normalize a possibly negative axis.
fn axis(a: i32, rank: usize) -> KResult<usize> {
    let r = rank as i32;
    let v = if a < 0 { a + r } else { a };
    if v < 0 || v >= r.max(1) {
        return err(format!("axis {a} outside rank {rank}"));
    }
    Ok(v as usize)
}

/// Output size and leading padding for one spatial dimension
/// (`ComputePaddingHeightWidth`, dilation 1).
fn pad_dim(
    padding: Padding,
    input: usize,
    filter: usize,
    stride: usize,
) -> KResult<(usize, usize)> {
    if stride == 0 {
        return err("stride 0");
    }
    let out = match padding {
        Padding::Same => input.div_ceil(stride),
        Padding::Valid => {
            if input < filter {
                return err("VALID window larger than the input");
            }
            (input - filter + stride) / stride
        }
    };
    let total = ((out - 1) * stride + filter).saturating_sub(input);
    Ok((out, total / 2))
}

// ── int8 unary ──────────────────────────────────────────────────────────────

/// QUANTIZE: float→int8 (`AffineQuantize`) or requantize u8/i8→i8/u8.
pub fn quantize(x: &Operand, out: &Tensor, r: Rounding) -> KResult<Value> {
    let (os, ozp) = q1(out)?;
    let (lo, hi, to_u8) = match out.dtype {
        crate::model::DType::I8 => (-128, 127, false),
        crate::model::DType::U8 => (0, 255, true),
        d => return err(format!("QUANTIZE to {d:?}")),
    };
    let codes: Vec<i32> = match &x.value.data {
        Data::F32(v) => v
            .iter()
            // AffineQuantize: TfLiteRound(val / scale) with a double scale; round
            // is std::round, ties away from zero.
            .map(|&f| ((f64::from(f) / f64::from(os)).round() as i32 + ozp).clamp(lo, hi))
            .collect(),
        Data::U8(_) | Data::I8(_) => {
            let (is, izp) = q1(x.tensor)?;
            let (m, s) = quantize_multiplier(f64::from(is) / f64::from(os));
            let input: Vec<i32> = match &x.value.data {
                Data::U8(v) => v.iter().map(|&b| i32::from(b)).collect(),
                Data::I8(v) => v.iter().map(|&b| i32::from(b)).collect(),
                _ => unreachable!(),
            };
            input
                .iter()
                .map(|&q| (r.mbqm(q - izp, m, s) + ozp).clamp(lo, hi))
                .collect()
        }
        _ => return err("QUANTIZE input type"),
    };
    let data = if to_u8 {
        Data::U8(codes.iter().map(|&c| c as u8).collect())
    } else {
        Data::I8(codes.iter().map(|&c| c as i8).collect())
    };
    Ok(Value {
        shape: x.value.shape.clone(),
        data,
    })
}

/// DEQUANTIZE int8 → f32: `(float)(double scale * (q - zp))`.
pub fn dequantize(x: &Operand) -> KResult<Value> {
    let (s, zp) = q1(x.tensor)?;
    let v = x.value.i8()?;
    Ok(Value {
        shape: x.value.shape.clone(),
        data: Data::F32(
            v.iter()
                .map(|&q| (f64::from(s) * f64::from(i32::from(q) - zp)) as f32)
                .collect(),
        ),
    })
}

// ── int8 binary ─────────────────────────────────────────────────────────────

/// ADD / SUB on int8 with the general 8-bit rescaling (`left_shift = 20`).
/// SUB negates the second input's multiplier, as `PrepareGeneralSubOp` does.
pub fn add_sub_i8(
    a: &Operand,
    b: &Operand,
    out: &Tensor,
    act: Act,
    sub: bool,
    r: Rounding,
) -> KResult<Value> {
    let (s1, z1) = q1(a.tensor)?;
    let (s2, z2) = q1(b.tensor)?;
    let (so, zo) = q1(out)?;
    let left_shift = 20;
    let twice_max = f64::from(2.0 * s1.max(s2));
    let (m1, sh1) = quantize_small(f64::from(s1) / twice_max)?;
    let (mut m2, sh2) = quantize_small(f64::from(s2) / twice_max)?;
    if sub {
        m2 = -m2;
    }
    let (mo, sho) = quantize_small(twice_max / f64::from((1 << left_shift) as f32 * so))?;
    let (lo, hi) = act_range(act, out, -128, 127)?;
    let (shape, ia, ib) = binary_indices(a.value, b.value)?;
    let va = a.value.i8()?;
    let vb = b.value.i8()?;
    let data = ia
        .iter()
        .zip(&ib)
        .map(|(&i, &j)| {
            let x1 = (i32::from(va[i]) - z1) * (1 << left_shift);
            let x2 = (i32::from(vb[j]) - z2) * (1 << left_shift);
            let raw = r.mbqm_small(x1, m1, sh1) + r.mbqm_small(x2, m2, sh2);
            (r.mbqm_small(raw, mo, sho) + zo).clamp(lo, hi) as i8
        })
        .collect();
    Ok(Value {
        shape,
        data: Data::I8(data),
    })
}

/// MUL on int8: `real = s1 * s2 / so` (float arithmetic, then double).
pub fn mul_i8(a: &Operand, b: &Operand, out: &Tensor, act: Act, r: Rounding) -> KResult<Value> {
    let (s1, z1) = q1(a.tensor)?;
    let (s2, z2) = q1(b.tensor)?;
    let (so, zo) = q1(out)?;
    let (m, s) = quantize_multiplier(f64::from(s1 * s2 / so));
    let (lo, hi) = act_range(act, out, -128, 127)?;
    let (shape, ia, ib) = binary_indices(a.value, b.value)?;
    let va = a.value.i8()?;
    let vb = b.value.i8()?;
    let data = ia
        .iter()
        .zip(&ib)
        .map(|(&i, &j)| {
            let p = (i32::from(va[i]) - z1) * (i32::from(vb[j]) - z2);
            (zo + r.mbqm(p, m, s)).clamp(lo, hi) as i8
        })
        .collect();
    Ok(Value {
        shape,
        data: Data::I8(data),
    })
}

/// Per-channel requantization multipliers: `double(si) * double(sf[c]) / double(so)`.
fn per_channel(
    input: &Tensor,
    filter: &Tensor,
    out: &Tensor,
    channels: usize,
) -> KResult<Vec<(i32, i32)>> {
    let (si, _) = q1(input)?;
    let (so, _) = q1(out)?;
    let qf = filter
        .quant
        .as_ref()
        .ok_or_else(|| KernelError("filter is not quantized".into()))?;
    if qf.zero_point.iter().any(|&z| z != 0) {
        return err("filter zero point other than 0");
    }
    if qf.scale.len() != channels && qf.scale.len() != 1 {
        return err(format!(
            "filter has {} scales for {channels} channels",
            qf.scale.len()
        ));
    }
    Ok((0..channels)
        .map(|c| {
            let sf = if qf.scale.len() == 1 {
                qf.scale[0]
            } else {
                qf.scale[c]
            };
            quantize_multiplier(f64::from(si) * f64::from(sf) / f64::from(so))
        })
        .collect())
}

fn bias_i32(bias: Option<&Operand>, channels: usize) -> KResult<Vec<i32>> {
    match bias {
        None => Ok(vec![0; channels]),
        Some(b) => {
            let v = b.value.i32()?;
            if v.len() != channels {
                return err(format!(
                    "bias has {} values for {channels} channels",
                    v.len()
                ));
            }
            Ok(v.to_vec())
        }
    }
}

/// An int8 activation read as Codec9 against its zero point: `x - zp` lies in
/// −255..=255, held as a `u8` magnitude and a positive plane (one bit per
/// element). A zero difference has magnitude 0 and no plane bit, so every dot
/// reads it as 0, the same as a tap the window never touched.
pub struct Codec9 {
    mag: Vec<u8>,
    pos: Vec<u64>,
}

impl Codec9 {
    /// Encode `x - zp` for every element.
    #[must_use]
    pub fn encode(x: &[i8], zp: i32) -> Self {
        let mut mag = Vec::with_capacity(x.len());
        let mut pos = vec![0u64; x.len().div_ceil(64)];
        for (i, &v) in x.iter().enumerate() {
            let d = i32::from(v) - zp;
            mag.push(d.unsigned_abs() as u8);
            if d > 0 {
                pos[i / 64] |= 1 << (i % 64);
            }
        }
        Self { mag, pos }
    }

    /// The 64 plane bits starting at element `at`.
    fn plane(&self, at: usize) -> u64 {
        let (w, b) = (at / 64, at % 64);
        let lo = self.pos.get(w).copied().unwrap_or(0) >> b;
        if b == 0 {
            lo
        } else {
            lo | self.pos.get(w + 1).copied().unwrap_or(0) << (64 - b)
        }
    }

    /// `Σ (x[at + i] - zp) · w[i]` over `i < w.len()`, exact in `i32`: two
    /// masked `u8 × i8` dot products over the same magnitude bytes, one on the
    /// positive plane and one on its complement.
    #[must_use]
    pub fn dot(&self, at: usize, w: &[i8]) -> i32 {
        let mut pos = I32x16::splat(0);
        let mut neg = I32x16::splat(0);
        let mut i = 0;
        while i < w.len() {
            let n = (w.len() - i).min(64);
            // Plane bits past the run need no mask: a tail chunk is copied into
            // zeroed bytes, and a zero magnitude adds nothing to either sum.
            let p = self.plane(at + i);
            let (m, ww) = if n == 64 {
                (
                    U8x64::from_slice(&self.mag[at + i..at + i + 64]),
                    I8x64::from_slice(&w[i..i + 64]),
                )
            } else {
                let mut mb = [0u8; 64];
                let mut wb = [0i8; 64];
                mb[..n].copy_from_slice(&self.mag[at + i..at + i + n]);
                wb[..n].copy_from_slice(&w[i..i + n]);
                (U8x64::from_slice(&mb), I8x64::from_slice(&wb))
            };
            pos = pos.dot4_u8_i8_add_masked(m, p, ww);
            neg = neg.dot4_u8_i8_add_masked(m, !p, ww);
            i += 64;
        }
        pos.reduce_sum().wrapping_sub(neg.reduce_sum())
    }
}

/// CONV_2D int8 per-channel (`reference_integer_ops::ConvPerChannel`):
/// out-of-image taps are skipped, never zero-padded. Each filter row's valid
/// taps are contiguous in the NHWC input, so one row is one [`Codec9::dot`].
pub fn conv2d_i8(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
) -> KResult<Value> {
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
    let (oh, ph) = pad_dim(*padding, h, fh, stride.0 as usize)?;
    let (ow, pw) = pad_dim(*padding, w, fw, stride.1 as usize)?;
    let (_, zi) = q1(x.tensor)?;
    let (_, zo) = q1(out)?;
    let mults = per_channel(x.tensor, f.tensor, out, co)?;
    let bias = bias_i32(bias, co)?;
    let (lo, hi) = act_range(*act, out, -128, 127)?;
    let xc = Codec9::encode(x.value.i8()?, zi);
    let fv = f.value.i8()?;
    let mut o = vec![0i8; n * oh * ow * co];
    for b in 0..n {
        for oy in 0..oh {
            for ox in 0..ow {
                let y0 = (oy * stride.0 as usize) as isize - ph as isize;
                let x0 = (ox * stride.1 as usize) as isize - pw as isize;
                // The valid tap columns, kx0..kx1.
                let kx0 = (-x0).clamp(0, fw as isize) as usize;
                let kx1 = (w as isize - x0).clamp(0, fw as isize) as usize;
                for c in 0..co {
                    let mut acc = 0i32;
                    for ky in 0..fh {
                        let iy = y0 + ky as isize;
                        if iy < 0 || iy >= h as isize || kx0 >= kx1 {
                            continue;
                        }
                        let ix = (x0 + kx0 as isize) as usize;
                        let ib = ((b * h + iy as usize) * w + ix) * ci;
                        let fb = ((c * fh + ky) * fw + kx0) * ci;
                        acc += xc.dot(ib, &fv[fb..fb + (kx1 - kx0) * ci]);
                    }
                    acc += bias[c];
                    let (m, s) = mults[c];
                    let v = (r.mbqm(acc, m, s) + zo).clamp(lo, hi);
                    o[((b * oh + oy) * ow + ox) * co + c] = v as i8;
                }
            }
        }
    }
    Ok(Value {
        shape: vec![n, oh, ow, co],
        data: Data::I8(o),
    })
}

/// MAX_POOL_2D / AVERAGE_POOL_2D on int8 (reference integer kernels).
/// Average rounds half away from zero on the integer sum of codes.
pub fn pool_i8(x: &Operand, out: &Tensor, opt: &Options, max: bool) -> KResult<Value> {
    let Options::Pool2d {
        padding,
        stride,
        filter,
        act,
    } = opt
    else {
        return err("pool options");
    };
    let [n, h, w, c] = x.value.shape[..] else {
        return err("pool input rank");
    };
    let (fh, fw) = (filter.0 as usize, filter.1 as usize);
    let (oh, ph) = pad_dim(*padding, h, fh, stride.0 as usize)?;
    let (ow, pw) = pad_dim(*padding, w, fw, stride.1 as usize)?;
    let (lo, hi) = act_range(*act, out, -128, 127)?;
    let xi = x.value.i8()?;
    let mut o = vec![0i8; n * oh * ow * c];
    for b in 0..n {
        for oy in 0..oh {
            for ox in 0..ow {
                for ch in 0..c {
                    let y0 = (oy * stride.0 as usize) as isize - ph as isize;
                    let x0 = (ox * stride.1 as usize) as isize - pw as isize;
                    let mut best = i32::MIN;
                    let mut sum = 0i32;
                    let mut count = 0i32;
                    for ky in 0..fh {
                        for kx in 0..fw {
                            let (iy, ix) = (y0 + ky as isize, x0 + kx as isize);
                            if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                continue;
                            }
                            let v =
                                i32::from(xi[((b * h + iy as usize) * w + ix as usize) * c + ch]);
                            best = best.max(v);
                            sum += v;
                            count += 1;
                        }
                    }
                    if count == 0 {
                        return err("pool window covers no input");
                    }
                    let v = if max {
                        best
                    } else if sum > 0 {
                        (sum + count / 2) / count
                    } else {
                        (sum - count / 2) / count
                    };
                    o[((b * oh + oy) * ow + ox) * c + ch] = v.clamp(lo, hi) as i8;
                }
            }
        }
    }
    Ok(Value {
        shape: vec![n, oh, ow, c],
        data: Data::I8(o),
    })
}

fn fc_shape(
    x: &Value,
    k: usize,
    units: usize,
    keep_num_dims: bool,
) -> KResult<(usize, Vec<usize>)> {
    let len = x.len();
    if k == 0 || !len.is_multiple_of(k) {
        return err(format!(
            "FULLY_CONNECTED input of {len} elements does not split into rows of {k}"
        ));
    }
    let batches = len / k;
    let shape = if keep_num_dims {
        let mut s = x.shape.clone();
        *s.last_mut()
            .ok_or_else(|| KernelError("rank-0 FC input".into()))? = units;
        s
    } else {
        vec![batches, units]
    };
    Ok((batches, shape))
}

/// FULLY_CONNECTED int8 per-channel (`reference_integer_ops::FullyConnectedPerChannel`).
pub fn fc_i8(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
) -> KResult<Value> {
    let Options::FullyConnected { act, keep_num_dims } = opt else {
        return err("fc options");
    };
    let [units, k] = f.value.shape[..] else {
        return err("fc weights rank");
    };
    let (batches, shape) = fc_shape(x.value, k, units, *keep_num_dims)?;
    let (_, zi) = q1(x.tensor)?;
    let (_, zo) = q1(out)?;
    let mults = per_channel(x.tensor, f.tensor, out, units)?;
    let bias = bias_i32(bias, units)?;
    let (lo, hi) = act_range(*act, out, -128, 127)?;
    let xc = Codec9::encode(x.value.i8()?, zi);
    let fv = f.value.i8()?;
    let mut o = vec![0i8; batches * units];
    for b in 0..batches {
        for u in 0..units {
            let mut acc = xc.dot(b * k, &fv[u * k..(u + 1) * k]);
            acc += bias[u];
            let (m, s) = mults[u];
            o[b * units + u] = (r.mbqm(acc, m, s) + zo).clamp(lo, hi) as i8;
        }
    }
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

// ── float ───────────────────────────────────────────────────────────────────

/// FULLY_CONNECTED f32, reference order: `total += x[d] * w[d]` from d = 0,
/// then `+ bias`, then the activation.
pub fn fc_f32(x: &Operand, f: &Operand, bias: Option<&Operand>, opt: &Options) -> KResult<Value> {
    let Options::FullyConnected { act, keep_num_dims } = opt else {
        return err("fc options");
    };
    let [units, k] = f.value.shape[..] else {
        return err("fc weights rank");
    };
    let (batches, shape) = fc_shape(x.value, k, units, *keep_num_dims)?;
    let xv = x.value.f32()?;
    let wv = f.value.f32()?;
    let bv = bias.map(|b| b.value.f32()).transpose()?;
    let mut o = vec![0f32; batches * units];
    for b in 0..batches {
        for u in 0..units {
            let mut total = 0f32;
            for d in 0..k {
                total += xv[b * k + d] * wv[u * k + d];
            }
            let bias = bv.map_or(0.0, |bv| bv[u]);
            o[b * units + u] = clamp_f32(*act, total + bias);
        }
    }
    Ok(Value {
        shape,
        data: Data::F32(o),
    })
}

/// Elementwise f32 / i32 ADD, SUB, MUL with numpy broadcasting.
pub fn arith(a: &Value, b: &Value, act: Act, op: Builtin) -> KResult<Value> {
    let (shape, ia, ib) = binary_indices(a, b)?;
    let data = match (&a.data, &b.data) {
        (Data::F32(va), Data::F32(vb)) => Data::F32(
            ia.iter()
                .zip(&ib)
                .map(|(&i, &j)| {
                    let v = match op {
                        Builtin::Add => va[i] + vb[j],
                        Builtin::Sub => va[i] - vb[j],
                        _ => va[i] * vb[j],
                    };
                    clamp_f32(act, v)
                })
                .collect(),
        ),
        (Data::I32(va), Data::I32(vb)) => {
            if act != Act::None {
                return err("activation on i32 arithmetic");
            }
            Data::I32(
                ia.iter()
                    .zip(&ib)
                    .map(|(&i, &j)| match op {
                        Builtin::Add => va[i].wrapping_add(vb[j]),
                        Builtin::Sub => va[i].wrapping_sub(vb[j]),
                        _ => va[i].wrapping_mul(vb[j]),
                    })
                    .collect(),
            )
        }
        _ => return err(format!("{op:?} on {:?} and {:?}", a.dtype(), b.dtype())),
    };
    Ok(Value { shape, data })
}

/// LOGISTIC f32 (`reference_ops::Logistic`): cutoffs, then `1 / (1 + exp(-x))`.
pub fn logistic(x: &Value) -> KResult<Value> {
    const UPPER: f32 = 16.619_047;
    const LOWER: f32 = -9.0;
    let v = x.f32()?;
    let data = v
        .iter()
        .map(|&x| {
            if x > UPPER {
                1.0
            } else if x < LOWER {
                x.exp()
            } else {
                1.0 / (1.0 + (-x).exp())
            }
        })
        .collect();
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(data),
    })
}

/// TANH f32 (`std::tanh`).
pub fn tanh(x: &Value) -> KResult<Value> {
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(x.f32()?.iter().map(|v| v.tanh()).collect()),
    })
}

/// LESS → bool.
pub fn less(a: &Value, b: &Value) -> KResult<Value> {
    let (shape, ia, ib) = binary_indices(a, b)?;
    let data = match (&a.data, &b.data) {
        (Data::I32(va), Data::I32(vb)) => {
            ia.iter().zip(&ib).map(|(&i, &j)| va[i] < vb[j]).collect()
        }
        (Data::F32(va), Data::F32(vb)) => {
            ia.iter().zip(&ib).map(|(&i, &j)| va[i] < vb[j]).collect()
        }
        _ => return err("LESS operand types"),
    };
    Ok(Value {
        shape,
        data: Data::Bool(data),
    })
}

// ── data movement ───────────────────────────────────────────────────────────

fn index_of(coord: &[usize], strides: &[usize]) -> usize {
    coord.iter().zip(strides).map(|(c, s)| c * s).sum()
}

/// Enumerate an output shape and map each coordinate to an input flat index.
fn remap(shape: &[usize], f: impl Fn(&[usize]) -> usize) -> Vec<usize> {
    let total: usize = shape.iter().product();
    let ostr = Value::strides(shape);
    let mut coord = vec![0; shape.len()];
    (0..total)
        .map(|flat| {
            for (d, c) in coord.iter_mut().enumerate() {
                *c = flat / ostr[d] % shape[d];
            }
            f(&coord)
        })
        .collect()
}

pub fn transpose(x: &Value, perm: &Value) -> KResult<Value> {
    let p = perm.i32()?;
    if p.len() != x.shape.len() {
        return err("TRANSPOSE perm rank");
    }
    let p: Vec<usize> = p
        .iter()
        .map(|&v| axis(v, x.shape.len()))
        .collect::<KResult<_>>()?;
    let shape: Vec<usize> = p.iter().map(|&d| x.shape[d]).collect();
    let istr = Value::strides(&x.shape);
    let idx = remap(&shape, |c| {
        c.iter().enumerate().map(|(i, &v)| v * istr[p[i]]).sum()
    });
    Ok(x.take(&idx, shape))
}

/// RESHAPE to `target` (a `-1` is inferred).
pub fn reshape(x: &Value, target: &[i32]) -> KResult<Value> {
    let known: usize = target
        .iter()
        .filter(|&&d| d >= 0)
        .map(|&d| d as usize)
        .product();
    let unknown = target.iter().filter(|&&d| d < 0).count();
    let shape: Vec<usize> = match unknown {
        0 => target.iter().map(|&d| d as usize).collect(),
        1 if known > 0 && x.len().is_multiple_of(known) => target
            .iter()
            .map(|&d| if d < 0 { x.len() / known } else { d as usize })
            .collect(),
        _ => return err(format!("RESHAPE target {target:?}")),
    };
    if shape.iter().product::<usize>() != x.len() {
        return err(format!("RESHAPE {:?} -> {shape:?}", x.shape));
    }
    Ok(Value {
        shape,
        data: x.data.clone(),
    })
}

pub fn reverse(x: &Value, axes: &Value) -> KResult<Value> {
    let axes: Vec<usize> = axes
        .i32()?
        .iter()
        .map(|&a| axis(a, x.shape.len()))
        .collect::<KResult<_>>()?;
    let istr = Value::strides(&x.shape);
    let idx = remap(&x.shape, |c| {
        let mut ic = c.to_vec();
        for &a in &axes {
            ic[a] = x.shape[a] - 1 - c[a];
        }
        index_of(&ic, &istr)
    });
    Ok(x.take(&idx, x.shape.clone()))
}

/// STRIDED_SLICE with begin/end masks (no ellipsis/new/shrink: refused at intake).
pub fn strided_slice(
    x: &Value,
    begin: &Value,
    end: &Value,
    strides: &Value,
    opt: &Options,
) -> KResult<Value> {
    let Options::StridedSlice {
        begin_mask,
        end_mask,
    } = opt
    else {
        return err("strided slice options");
    };
    let (b, e, s) = (begin.i32()?, end.i32()?, strides.i32()?);
    let rank = x.shape.len();
    if b.len() != rank || e.len() != rank || s.len() != rank {
        return err("STRIDED_SLICE operand ranks");
    }
    let mut start = vec![0i64; rank];
    let mut step = vec![0i64; rank];
    let mut shape = vec![0usize; rank];
    for d in 0..rank {
        let dim = x.shape[d] as i64;
        let st = i64::from(s[d]);
        if st == 0 {
            return err("STRIDED_SLICE stride 0");
        }
        let clampi = |v: i64, pos: bool| {
            let v = if v < 0 { v + dim } else { v };
            if pos {
                v.clamp(0, dim)
            } else {
                v.clamp(-1, dim - 1)
            }
        };
        let lo = if begin_mask >> d & 1 == 1 {
            if st > 0 {
                0
            } else {
                dim - 1
            }
        } else {
            clampi(i64::from(b[d]), st > 0)
        };
        let hi = if end_mask >> d & 1 == 1 {
            if st > 0 {
                dim
            } else {
                -1
            }
        } else {
            clampi(i64::from(e[d]), st > 0)
        };
        let n = if st > 0 {
            (hi - lo + st - 1) / st
        } else {
            (lo - hi - st - 1) / -st
        };
        start[d] = lo;
        step[d] = st;
        shape[d] = n.max(0) as usize;
    }
    let istr = Value::strides(&x.shape);
    let idx = remap(&shape, |c| {
        (0..rank)
            .map(|d| (start[d] + c[d] as i64 * step[d]) as usize * istr[d])
            .sum()
    });
    Ok(x.take(&idx, shape))
}

/// SLICE: `begin`, `size` (`-1` = to the end).
pub fn slice(x: &Value, begin: &Value, size: &Value) -> KResult<Value> {
    let (b, s) = (begin.i32()?, size.i32()?);
    let rank = x.shape.len();
    if b.len() != rank || s.len() != rank {
        return err("SLICE operand ranks");
    }
    let mut shape = vec![0; rank];
    for d in 0..rank {
        let bd = b[d];
        if bd < 0 || bd as usize > x.shape[d] {
            return err(format!("SLICE begin {bd} outside dim {}", x.shape[d]));
        }
        let n = if s[d] < 0 {
            x.shape[d] - bd as usize
        } else {
            s[d] as usize
        };
        if bd as usize + n > x.shape[d] {
            return err("SLICE runs past the end");
        }
        shape[d] = n;
    }
    let istr = Value::strides(&x.shape);
    let idx = remap(&shape, |c| {
        (0..rank).map(|d| (b[d] as usize + c[d]) * istr[d]).sum()
    });
    Ok(x.take(&idx, shape))
}

pub fn concatenation(parts: &[&Value], ax: i32, act: Act) -> KResult<Value> {
    if act != Act::None {
        return err("CONCATENATION with an activation");
    }
    let first = parts
        .first()
        .ok_or_else(|| KernelError("CONCATENATION of nothing".into()))?;
    let rank = first.shape.len();
    let a = axis(ax, rank)?;
    for p in parts {
        if p.shape.len() != rank || (0..rank).any(|d| d != a && p.shape[d] != first.shape[d]) {
            return err("CONCATENATION shapes");
        }
    }
    let outer: usize = first.shape[..a].iter().product();
    let mut shape = first.shape.clone();
    shape[a] = parts.iter().map(|p| p.shape[a]).sum();
    // Interleave per outer index: for each outer block, append each part's slab.
    let mut slabs: Vec<Value> = Vec::new();
    for o in 0..outer {
        for p in parts {
            let inner: usize = p.shape[a..].iter().product();
            let idx: Vec<usize> = (o * inner..(o + 1) * inner).collect();
            slabs.push(p.take(&idx, vec![inner]));
        }
    }
    let refs: Vec<&Value> = slabs.iter().collect();
    if refs.is_empty() {
        return Ok(Value {
            shape,
            data: first.take(&[], vec![0]).data,
        });
    }
    Value::concat_data(&refs, shape)
}

pub fn split(ax: &Value, x: &Value, num: usize) -> KResult<Vec<Value>> {
    let a = axis(ax.scalar_i32()?, x.shape.len())?;
    if num == 0 || !x.shape[a].is_multiple_of(num) {
        return err("SPLIT does not divide the axis");
    }
    let part = x.shape[a] / num;
    (0..num)
        .map(|i| {
            let mut begin = vec![0i32; x.shape.len()];
            begin[a] = (i * part) as i32;
            let mut size: Vec<i32> = x.shape.iter().map(|&d| d as i32).collect();
            size[a] = part as i32;
            slice(
                x,
                &Value {
                    shape: vec![begin.len()],
                    data: Data::I32(begin),
                },
                &Value {
                    shape: vec![size.len()],
                    data: Data::I32(size),
                },
            )
        })
        .collect()
}

pub fn pack(parts: &[&Value], ax: i32) -> KResult<Value> {
    let first = parts
        .first()
        .ok_or_else(|| KernelError("PACK of nothing".into()))?;
    let rank = first.shape.len() + 1;
    let a = axis(ax, rank)?;
    let mut expanded = Vec::new();
    for p in parts {
        if p.shape != first.shape {
            return err("PACK shapes differ");
        }
        let mut s = p.shape.clone();
        s.insert(a, 1);
        expanded.push(Value {
            shape: s,
            data: p.data.clone(),
        });
    }
    let refs: Vec<&Value> = expanded.iter().collect();
    concatenation(&refs, a as i32, Act::None)
}

/// GATHER along `axis` with i32 indices (out-of-range refused).
pub fn gather(x: &Value, indices: &Value, ax: i32) -> KResult<Value> {
    let a = axis(ax, x.shape.len())?;
    let ids = indices.i32()?;
    for &i in ids {
        if i < 0 || i as usize >= x.shape[a] {
            return err(format!("GATHER index {i} outside {}", x.shape[a]));
        }
    }
    let mut shape: Vec<usize> = x.shape[..a].to_vec();
    shape.extend_from_slice(&indices.shape);
    shape.extend_from_slice(&x.shape[a + 1..]);
    let istr = Value::strides(&x.shape);
    let lead = a;
    let irank = indices.shape.len();
    let istr_idx = Value::strides(&indices.shape);
    let idx = remap(&shape, |c| {
        let flat_i: usize = (0..irank).map(|d| c[lead + d] * istr_idx[d]).sum();
        let mut ic = Vec::with_capacity(x.shape.len());
        ic.extend_from_slice(&c[..lead]);
        ic.push(ids[flat_i] as usize);
        ic.extend_from_slice(&c[lead + irank..]);
        index_of(&ic, &istr)
    });
    Ok(x.take(&idx, shape))
}

/// Dispatch one operator (WHILE is handled by the executor).
pub fn eval(
    op: &Op,
    ins: &[Option<Operand>],
    outs: &[&Tensor],
    cfg: Config,
) -> KResult<Vec<Value>> {
    let r = cfg.rounding;
    let req = |i: usize| -> KResult<&Operand> {
        ins.get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| KernelError(format!("{:?}: input {i} missing", op.op)))
    };
    let out0 = *outs
        .first()
        .ok_or_else(|| KernelError("no output".into()))?;
    let one = |v: KResult<Value>| v.map(|v| vec![v]);
    let act_of = |o: &Options| match o {
        Options::Elementwise { act } => *act,
        _ => Act::None,
    };
    match op.op {
        Builtin::Quantize => one(quantize(req(0)?, out0, r)),
        Builtin::Dequantize => one(dequantize(req(0)?)),
        Builtin::Add | Builtin::Sub | Builtin::Mul => {
            let (a, b) = (req(0)?, req(1)?);
            let act = act_of(&op.options);
            match (a.value.dtype(), op.op) {
                (crate::model::DType::I8, Builtin::Mul) => one(mul_i8(a, b, out0, act, r)),
                (crate::model::DType::I8, _) => {
                    one(add_sub_i8(a, b, out0, act, op.op == Builtin::Sub, r))
                }
                _ => one(arith(a.value, b.value, act, op.op)),
            }
        }
        Builtin::Conv2d => one(conv2d_i8(
            req(0)?,
            req(1)?,
            ins.get(2).and_then(Option::as_ref),
            out0,
            &op.options,
            r,
        )),
        Builtin::MaxPool2d => one(pool_i8(req(0)?, out0, &op.options, true)),
        Builtin::AveragePool2d => one(pool_i8(req(0)?, out0, &op.options, false)),
        Builtin::FullyConnected => {
            let (x, f) = (req(0)?, req(1)?);
            let bias = ins.get(2).and_then(Option::as_ref);
            match x.value.dtype() {
                crate::model::DType::I8 => one(fc_i8(x, f, bias, out0, &op.options, r)),
                crate::model::DType::F32 => one(fc_f32(x, f, bias, &op.options)),
                d => err(format!("FULLY_CONNECTED on {d:?}")),
            }
        }
        Builtin::Logistic => one(logistic(req(0)?.value)),
        Builtin::Tanh => one(tanh(req(0)?.value)),
        Builtin::Less => one(less(req(0)?.value, req(1)?.value)),
        Builtin::Transpose => one(transpose(req(0)?.value, req(1)?.value)),
        Builtin::Reshape => {
            let x = req(0)?;
            // The shape input when present, else the output tensor's static shape.
            let target: Vec<i32> = match ins.get(1).and_then(Option::as_ref) {
                Some(s) => s.value.i32()?.to_vec(),
                None => out0.shape.clone(),
            };
            one(reshape(x.value, &target))
        }
        Builtin::ReverseV2 => one(reverse(req(0)?.value, req(1)?.value)),
        Builtin::StridedSlice => one(strided_slice(
            req(0)?.value,
            req(1)?.value,
            req(2)?.value,
            req(3)?.value,
            &op.options,
        )),
        Builtin::Slice => one(slice(req(0)?.value, req(1)?.value, req(2)?.value)),
        Builtin::Concatenation => {
            let Options::Concatenation { axis, act } = op.options else {
                return err("concat options");
            };
            let parts: Vec<&Value> = (0..ins.len())
                .map(|i| req(i).map(|o| o.value))
                .collect::<KResult<_>>()?;
            one(concatenation(&parts, axis, act))
        }
        Builtin::Split => {
            let Options::Split { num_splits } = op.options else {
                return err("split options");
            };
            if num_splits as usize != outs.len() {
                return err("SPLIT output count");
            }
            split(req(0)?.value, req(1)?.value, num_splits as usize)
        }
        Builtin::Pack => {
            let Options::Pack { count, axis } = op.options else {
                return err("pack options");
            };
            if count as usize != ins.len() {
                return err("PACK input count");
            }
            let parts: Vec<&Value> = (0..ins.len())
                .map(|i| req(i).map(|o| o.value))
                .collect::<KResult<_>>()?;
            one(pack(&parts, axis))
        }
        Builtin::Gather => {
            let Options::Gather { axis } = op.options else {
                return err("gather options");
            };
            one(gather(req(0)?.value, req(1)?.value, axis))
        }
        Builtin::While => err("WHILE is executed by the interpreter, not a kernel"),
    }
}

#[cfg(test)]
mod tests {
    use super::Codec9;

    /// The scalar reference sum, `Σ w[i] · (x[at + i] - zp)`.
    fn reference(x: &[i8], zp: i32, at: usize, w: &[i8]) -> i32 {
        w.iter()
            .enumerate()
            .map(|(i, &wi)| i32::from(wi) * (i32::from(x[at + i]) - zp))
            .sum()
    }

    /// Every (x, zp) pair: the difference spans −255..=255 and the extreme
    /// weights (−128, 127) multiply every magnitude, at every lane position.
    #[test]
    fn codec9_dot_equals_the_reference_on_every_code_pair() {
        let x: Vec<i8> = (-128..=127).map(|v| v as i8).collect();
        for zp in -128..=127 {
            let c = Codec9::encode(&x, zp);
            for w in [-128i8, -1, 1, 127] {
                let wv = vec![w; x.len()];
                assert_eq!(c.dot(0, &wv), reference(&x, zp, 0, &wv), "zp {zp} w {w}");
            }
        }
    }

    /// Unaligned offsets and every run length up to three chunks plus a tail.
    #[test]
    fn codec9_dot_handles_offsets_and_tails() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let x: Vec<i8> = (0..512).map(|_| next() as i8).collect();
        let w: Vec<i8> = (0..300).map(|_| next() as i8).collect();
        let c = Codec9::encode(&x, -37);
        let mut checked = 0;
        for at in [0usize, 1, 7, 63, 64, 65, 100, 200] {
            for len in 0..=(512 - at).min(300) {
                assert_eq!(
                    c.dot(at, &w[..len]),
                    reference(&x, -37, at, &w[..len]),
                    "at {at} len {len}"
                );
                checked += 1;
            }
        }
        assert!(checked > 2000);
    }
}
