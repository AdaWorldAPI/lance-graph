//! The native kernels, reference lane: TFLite `BUILTIN_REF` semantics.
//!
//! Integer requantization goes through `ndarray::simd` (`srdhm_i32`,
//! `rounding_divide_by_pot_i32`, `multiply_by_quantized_multiplier_i32`,
//! `quantize_multiplier`), the gemmlowp/TFLM double-rounding port. Float
//! kernels keep the reference accumulation order (sequential sums, no FMA),
//! so they can be compared bit for bit; elementwise and convolution kernels
//! read their operands in place through [`crate::direct`]. Every operand shape or parameter
//! outside what a kernel implements is a [`KernelError`]. The int8 MEAN, SUM,
//! SQUARED_DIFFERENCE, DIV, SQRT, RSQRT and LOGISTIC are in
//! [`crate::kernels_i8`].

use ndarray::simd::{
    multiply_by_quantized_multiplier_i32, multiply_by_quantized_multiplier_single_rounding_i32,
    quantize_multiplier, rounding_divide_by_pot_i32, srdhm_i32,
};

use crate::direct::{self, zip_map, Axis, Floats, Walk};
use crate::model::{Act, Builtin, Op, Options, Padding, Tensor};
use crate::value::{err, Data, F32Src, KResult, KernelError, Value};

/// How `MultiplyByQuantizedMultiplier` rounds: TFLM's default double
/// rounding, or the `TFLITE_SINGLE_ROUNDING` build. Both are ndarray kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    Double,
    Single,
}

/// Which float arithmetic a run uses. The int8 kernels ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Math {
    /// The LiteRT `BUILTIN_REF` float kernels, bit for bit: sequential f32
    /// accumulation, separate multiply and add, DEQUANTIZE as a kernel. The
    /// evidence lane; certification against LiteRT is only meaningful here.
    LiteRtParity,
    /// Improved IEEE: FP16 constants stay binary16 and widen in place at use
    /// (no DEQUANTIZE copy), conv/depthwise multiply-accumulate is a single-
    /// rounded FMA (`ndarray::simd::add_mul_f32`), MEAN/SUM are Neumaier-
    /// compensated. See [`crate::improved`].
    Improved,
    /// [`Math::Improved`] with MEAN/SUM kept sequential: the diagnostic lane
    /// that isolates what the compensated sum contributes.
    ImprovedSequentialSum,
}

impl Math {
    /// Whether this is an improved (non-parity) lane.
    #[must_use]
    pub fn is_improved(self) -> bool {
        self != Math::LiteRtParity
    }
}

/// What a kernel run is parameterized by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub rounding: Rounding,
    pub math: Math,
}

impl Config {
    /// The LiteRT-parity configuration with the given int8 rounding.
    #[must_use]
    pub const fn parity(rounding: Rounding) -> Self {
        Self {
            rounding,
            math: Math::LiteRtParity,
        }
    }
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
pub(crate) fn quantize_small(m: f64) -> KResult<(i32, i32)> {
    let (q, shift) = quantize_multiplier(m);
    if shift > 0 {
        return err(format!("multiplier {m} is not smaller than one"));
    }
    Ok((q, shift))
}

/// Integer activation range for an int8/uint8 output.
pub(crate) fn act_range(act: Act, out: &Tensor, lo: i32, hi: i32) -> KResult<(i32, i32)> {
    Ok(match act {
        Act::None => (lo, hi),
        // CalculateActivationRangeQuantized: max(qmin, zp + round(0 / scale)).
        Act::Relu => ((q1(out)?.1).max(lo), hi),
    })
}

pub(crate) fn clamp_f32(act: Act, v: f32) -> f32 {
    match act {
        Act::None => v,
        Act::Relu => v.max(0.0),
    }
}

/// Numpy broadcast of two shapes; `None` when incompatible.
pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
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

/// Normalize a possibly negative axis.
pub(crate) fn axis(a: i32, rank: usize) -> KResult<usize> {
    let r = rank as i32;
    let v = if a < 0 { a + r } else { a };
    if v < 0 || v >= r.max(1) {
        return err(format!("axis {a} outside rank {rank}"));
    }
    Ok(v as usize)
}

/// Output size and leading padding for one spatial dimension
/// (`ComputePaddingHeightWidth`, dilation 1).
pub(crate) fn pad_dim(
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

/// `AffineQuantize`: `TfLiteRound(val / scale)` with a double scale (ties away
/// from zero), plus the zero point, clamped.
pub(crate) fn affine_code(f: f32, scale: f32, zp: i32, (lo, hi): (i32, i32)) -> i32 {
    ((f64::from(f) / f64::from(scale)).round() as i32 + zp).clamp(lo, hi)
}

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
            .map(|&f| affine_code(f, os, ozp, (lo, hi)))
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

/// DEQUANTIZE int8 → f32: `(float)(double scale * (q - zp))`; float16 → f32:
/// the exact IEEE widening (`static_cast<float>(Eigen::half)`), on
/// `ndarray::simd::cast_f16_to_f32_batch`.
pub fn dequantize(x: &Operand) -> KResult<Value> {
    if let Data::F16(bits) = &x.value.data {
        let src: Vec<ndarray::hpc::quantized::F16> = bits
            .iter()
            .map(|&b| ndarray::hpc::quantized::F16(b))
            .collect();
        let mut out = vec![0f32; src.len()];
        ndarray::simd::cast_f16_to_f32_batch(&src, &mut out);
        return Ok(Value {
            shape: x.value.shape.clone(),
            data: Data::F32(out),
        });
    }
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AddI8 {
    a: (i32, i32, i32),
    b: (i32, i32, i32),
    out: (i32, i32, i32),
    range: (i32, i32),
    r: Rounding,
}

impl AddI8 {
    const LEFT_SHIFT: i32 = 20;

    pub fn new(
        a: &Tensor,
        b: &Tensor,
        out: &Tensor,
        act: Act,
        sub: bool,
        r: Rounding,
    ) -> KResult<Self> {
        let (s1, z1) = q1(a)?;
        let (s2, z2) = q1(b)?;
        let (so, zo) = q1(out)?;
        let twice_max = f64::from(2.0 * s1.max(s2));
        let (m1, sh1) = quantize_small(f64::from(s1) / twice_max)?;
        let (mut m2, sh2) = quantize_small(f64::from(s2) / twice_max)?;
        if sub {
            m2 = -m2;
        }
        let unit = (1 << Self::LEFT_SHIFT) as f32;
        let (mo, sho) = quantize_small(twice_max / f64::from(unit * so))?;
        Ok(Self {
            a: (m1, sh1, z1),
            b: (m2, sh2, z2),
            out: (mo, sho, zo),
            range: act_range(act, out, -128, 127)?,
            r,
        })
    }

    pub fn apply(&self, x: i8, y: i8) -> i8 {
        let r = self.r;
        let ((m1, sh1, z1), (m2, sh2, z2), (mo, sho, zo)) = (self.a, self.b, self.out);
        let x1 = (i32::from(x) - z1) * (1 << Self::LEFT_SHIFT);
        let x2 = (i32::from(y) - z2) * (1 << Self::LEFT_SHIFT);
        let raw = r.mbqm_small(x1, m1, sh1) + r.mbqm_small(x2, m2, sh2);
        (r.mbqm_small(raw, mo, sho) + zo).clamp(self.range.0, self.range.1) as i8
    }
}

/// MUL on int8: `real = s1 * s2 / so` (float arithmetic, then double).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MulI8 {
    z: (i32, i32, i32),
    m: (i32, i32),
    range: (i32, i32),
    r: Rounding,
}

impl MulI8 {
    pub fn new(a: &Tensor, b: &Tensor, out: &Tensor, act: Act, r: Rounding) -> KResult<Self> {
        let (s1, z1) = q1(a)?;
        let (s2, z2) = q1(b)?;
        let (so, zo) = q1(out)?;
        Ok(Self {
            z: (z1, z2, zo),
            m: quantize_multiplier(f64::from(s1 * s2 / so)),
            range: act_range(act, out, -128, 127)?,
            r,
        })
    }

    pub fn apply(&self, x: i8, y: i8) -> i8 {
        let p = (i32::from(x) - self.z.0) * (i32::from(y) - self.z.1);
        (self.z.2 + self.r.mbqm(p, self.m.0, self.m.1)).clamp(self.range.0, self.range.1) as i8
    }
}

/// ADD / SUB on int8 ([`AddI8`]).
pub fn add_sub_i8(
    a: &Operand,
    b: &Operand,
    out: &Tensor,
    act: Act,
    sub: bool,
    r: Rounding,
) -> KResult<Value> {
    let k = AddI8::new(a.tensor, b.tensor, out, act, sub, r)?;
    let (va, vb) = (a.value.i8()?, b.value.i8()?);
    let (shape, data) = zip_map((va, &a.value.shape), (vb, &b.value.shape), |x, y| {
        k.apply(x, y)
    })?;
    Ok(Value {
        shape,
        data: Data::I8(data),
    })
}

/// MUL on int8 ([`MulI8`]).
pub fn mul_i8(a: &Operand, b: &Operand, out: &Tensor, act: Act, r: Rounding) -> KResult<Value> {
    let k = MulI8::new(a.tensor, b.tensor, out, act, r)?;
    let (va, vb) = (a.value.i8()?, b.value.i8()?);
    let (shape, data) = zip_map((va, &a.value.shape), (vb, &b.value.shape), |x, y| {
        k.apply(x, y)
    })?;
    Ok(Value {
        shape,
        data: Data::I8(data),
    })
}

/// Per-channel requantization multipliers: `double(si) * double(sf[c]) / double(so)`.
pub(crate) fn per_channel(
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

/// The int8 window and channel geometry of CONV_2D and its requantization,
/// resolved once from shapes and quantization parameters.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConvI8 {
    pub n: usize,
    pub ci: usize,
    pub co: usize,
    pub y: Axis,
    pub x: Axis,
    /// Input and output zero points.
    pub zi: i32,
    pub zo: i32,
    mults: Vec<(i32, i32)>,
    range: (i32, i32),
    r: Rounding,
}

impl ConvI8 {
    pub fn new(
        (xs, x): (&[usize], &Tensor),
        (fs, f): (&[usize], &Tensor),
        out: &Tensor,
        opt: &Options,
        r: Rounding,
    ) -> KResult<Self> {
        let Options::Conv2d {
            padding,
            stride,
            act,
        } = opt
        else {
            return err("conv options");
        };
        let &[n, h, w, ci] = xs else {
            return err("conv input rank");
        };
        let &[co, fh, fw, fci] = fs else {
            return err("conv filter rank");
        };
        if fci != ci {
            return err("conv: filter input channels differ (groups are not implemented)");
        }
        Ok(Self {
            n,
            ci,
            co,
            y: Axis::new(*padding, h, fh, stride.0 as usize)?,
            x: Axis::new(*padding, w, fw, stride.1 as usize)?,
            zi: q1(x)?.1,
            zo: q1(out)?.1,
            mults: per_channel(x, f, out, co)?,
            range: act_range(*act, out, -128, 127)?,
            r,
        })
    }

    pub fn shape(&self) -> [usize; 4] {
        [self.n, self.y.out, self.x.out, self.co]
    }

    /// The output code of channel `c` for an accumulator that has its bias.
    pub fn code(&self, acc: i32, c: usize) -> i32 {
        let (m, s) = self.mults[c];
        (self.r.mbqm(acc, m, s) + self.zo).clamp(self.range.0, self.range.1)
    }

    /// `reference_integer_ops::ConvPerChannel`: out-of-image taps are skipped,
    /// never zero-padded.
    pub fn run(&self, xi: &[i8], fv: &[i8], bias: Option<&[i32]>, o: &mut [i8]) {
        let (oh, ow, co, ci) = (self.y.out, self.x.out, self.co, self.ci);
        let (h, w, fh, fw) = (self.y.input, self.x.input, self.y.filter, self.x.filter);
        for b in 0..self.n {
            for oy in 0..oh {
                let (iy, ky0, ky1) = self.y.window(oy);
                for ox in 0..ow {
                    let (ix, kx0, kx1) = self.x.window(ox);
                    for c in 0..co {
                        let mut acc = 0i32;
                        for ky in ky0..ky1 {
                            for kx in kx0..kx1 {
                                let ib = ((b * h + iy + ky - ky0) * w + ix + kx - kx0) * ci;
                                let fb = ((c * fh + ky) * fw + kx) * ci;
                                for k in 0..ci {
                                    acc +=
                                        i32::from(fv[fb + k]) * (i32::from(xi[ib + k]) - self.zi);
                                }
                            }
                        }
                        acc += bias.map_or(0, |b| b[c]);
                        o[((b * oh + oy) * ow + ox) * co + c] = self.code(acc, c) as i8;
                    }
                }
            }
        }
    }
}

/// The bias of `channels` output channels, read in place.
pub(crate) fn bias_i32<'a>(
    bias: Option<&Operand<'a>>,
    channels: usize,
) -> KResult<Option<&'a [i32]>> {
    let v = bias.map(|b| b.value.i32()).transpose()?;
    if let Some(v) = v.filter(|v| v.len() != channels) {
        return err(format!(
            "bias has {} values for {channels} channels",
            v.len()
        ));
    }
    Ok(v)
}

/// CONV_2D int8 per-channel ([`ConvI8::run`]).
pub fn conv2d_i8(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
) -> KResult<Value> {
    let (xs, fs) = (&x.value.shape[..], &f.value.shape[..]);
    let k = ConvI8::new((xs, x.tensor), (fs, f.tensor), out, opt, r)?;
    let bias = bias_i32(bias, k.co)?;
    let shape = k.shape().to_vec();
    let mut o = vec![0i8; shape.iter().product()];
    k.run(x.value.i8()?, f.value.i8()?, bias, &mut o);
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

/// Integer average in code space, rounding half away from zero
/// (`reference_integer_ops::AveragePool`).
#[must_use]
pub fn average_code(sum: i32, count: i32) -> i32 {
    if sum > 0 {
        (sum + count / 2) / count
    } else {
        (sum - count / 2) / count
    }
}

/// The window geometry of MAX_POOL_2D / AVERAGE_POOL_2D and its activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pool {
    pub n: usize,
    pub c: usize,
    pub y: Axis,
    pub x: Axis,
    pub act: Act,
    pub max: bool,
}

impl Pool {
    pub fn new(xs: &[usize], opt: &Options, max: bool) -> KResult<Self> {
        let Options::Pool2d {
            padding,
            stride,
            filter,
            act,
        } = opt
        else {
            return err("pool options");
        };
        let &[n, h, w, c] = xs else {
            return err("pool input rank");
        };
        let y = Axis::new(*padding, h, filter.0 as usize, stride.0 as usize)?;
        let x = Axis::new(*padding, w, filter.1 as usize, stride.1 as usize)?;
        let empty = |a: Axis| {
            (0..a.out).any(|o| {
                let (_, first, last) = a.window(o);
                first >= last
            })
        };
        if empty(y) || empty(x) {
            return err("pool window covers no input");
        }
        Ok(Self {
            n,
            c,
            y,
            x,
            act: *act,
            max,
        })
    }

    pub fn shape(&self) -> [usize; 4] {
        [self.n, self.y.out, self.x.out, self.c]
    }

    /// Every output pixel: its number, and the flat input pixels its window
    /// covers as `(first pixel, rows, columns)`.
    pub fn windows(&self, mut f: impl FnMut(usize, usize, usize, usize)) {
        let mut pixel = 0;
        for b in 0..self.n {
            for oy in 0..self.y.out {
                let (iy, ky0, ky1) = self.y.window(oy);
                for ox in 0..self.x.out {
                    let (ix, kx0, kx1) = self.x.window(ox);
                    let first = (b * self.y.input + iy) * self.x.input + ix;
                    f(pixel, first, ky1 - ky0, kx1 - kx0);
                    pixel += 1;
                }
            }
        }
    }

    /// The reference integer kernels on codes; `range` is the activation range.
    /// Average rounds half away from zero on the integer sum of codes.
    pub fn run_i8(&self, xi: &[i8], (lo, hi): (i32, i32), o: &mut [i8]) {
        let (c, w) = (self.c, self.x.input);
        self.windows(|pixel, first, rows, cols| {
            for ch in 0..c {
                let mut best = i32::MIN;
                let mut sum = 0i32;
                for ky in 0..rows {
                    for kx in 0..cols {
                        let v = i32::from(xi[(first + ky * w + kx) * c + ch]);
                        best = best.max(v);
                        sum += v;
                    }
                }
                let v = if self.max {
                    best
                } else {
                    average_code(sum, (rows * cols) as i32)
                };
                o[pixel * c + ch] = v.clamp(lo, hi) as i8;
            }
        });
    }

    /// `reference_ops::MaxPool` on f32; see [`pool_f32`].
    pub fn run_f32(&self, xi: &[f32], o: &mut [f32]) {
        let (c, w) = (self.c, self.x.input);
        self.windows(|pixel, first, rows, cols| {
            for ch in 0..c {
                let mut m = f32::MIN;
                for ky in 0..rows {
                    for kx in 0..cols {
                        let v = xi[(first + ky * w + kx) * c + ch];
                        if m < v {
                            m = v;
                        }
                    }
                }
                o[pixel * c + ch] = clamp_f32(self.act, m);
            }
        });
    }
}

/// MAX_POOL_2D / AVERAGE_POOL_2D on int8 ([`Pool::run_i8`]).
pub fn pool_i8(x: &Operand, out: &Tensor, opt: &Options, max: bool) -> KResult<Value> {
    let k = Pool::new(&x.value.shape, opt, max)?;
    let range = act_range(k.act, out, -128, 127)?;
    let shape = k.shape().to_vec();
    let mut o = vec![0i8; shape.iter().product()];
    k.run_i8(x.value.i8()?, range, &mut o);
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

pub(crate) fn fc_shape(
    xs: &[usize],
    k: usize,
    units: usize,
    keep_num_dims: bool,
) -> KResult<(usize, Vec<usize>)> {
    let len: usize = xs.iter().product();
    if k == 0 || !len.is_multiple_of(k) {
        return err(format!(
            "FULLY_CONNECTED input of {len} elements does not split into rows of {k}"
        ));
    }
    let batches = len / k;
    let shape = if keep_num_dims {
        let mut s = xs.to_vec();
        *s.last_mut()
            .ok_or_else(|| KernelError("rank-0 FC input".into()))? = units;
        s
    } else {
        vec![batches, units]
    };
    Ok((batches, shape))
}

/// FULLY_CONNECTED int8 per-channel: its extents and requantization.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FcI8 {
    pub batches: usize,
    pub units: usize,
    pub k: usize,
    pub zi: i32,
    pub zo: i32,
    mults: Vec<(i32, i32)>,
    range: (i32, i32),
    r: Rounding,
}

impl FcI8 {
    /// The kernel and its output shape.
    pub fn new(
        (xs, x): (&[usize], &Tensor),
        (fs, f): (&[usize], &Tensor),
        out: &Tensor,
        opt: &Options,
        r: Rounding,
    ) -> KResult<(Self, Vec<usize>)> {
        let Options::FullyConnected { act, keep_num_dims } = opt else {
            return err("fc options");
        };
        let &[units, k] = fs else {
            return err("fc weights rank");
        };
        let (batches, shape) = fc_shape(xs, k, units, *keep_num_dims)?;
        let kernel = Self {
            batches,
            units,
            k,
            zi: q1(x)?.1,
            zo: q1(out)?.1,
            mults: per_channel(x, f, out, units)?,
            range: act_range(*act, out, -128, 127)?,
            r,
        };
        Ok((kernel, shape))
    }

    /// The output code of unit `u` for an accumulator that has its bias.
    pub fn code(&self, acc: i32, u: usize) -> i32 {
        let (m, s) = self.mults[u];
        (self.r.mbqm(acc, m, s) + self.zo).clamp(self.range.0, self.range.1)
    }

    /// `reference_integer_ops::FullyConnectedPerChannel`.
    pub fn run(&self, xi: &[i8], fv: &[i8], bias: Option<&[i32]>, o: &mut [i8]) {
        for (b, row) in o.chunks_exact_mut(self.units.max(1)).enumerate() {
            for (u, o) in row.iter_mut().enumerate() {
                let mut acc = 0i32;
                for d in 0..self.k {
                    acc +=
                        i32::from(fv[u * self.k + d]) * (i32::from(xi[b * self.k + d]) - self.zi);
                }
                acc += bias.map_or(0, |b| b[u]);
                *o = self.code(acc, u) as i8;
            }
        }
    }
}

/// FULLY_CONNECTED int8 per-channel ([`FcI8::run`]).
pub fn fc_i8(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
) -> KResult<Value> {
    let (xs, fs) = (&x.value.shape[..], &f.value.shape[..]);
    let (k, shape) = FcI8::new((xs, x.tensor), (fs, f.tensor), out, opt, r)?;
    let bias = bias_i32(bias, k.units)?;
    let mut o = vec![0i8; k.batches * k.units];
    k.run(x.value.i8()?, f.value.i8()?, bias, &mut o);
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

// ── float ───────────────────────────────────────────────────────────────────

/// FULLY_CONNECTED f32, reference order: `total += x[d] * w[d]` from d = 0,
/// then `+ bias`, then the activation. `k` is the row length.
pub(crate) fn fc_f32_into(
    xv: &[f32],
    wv: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    act: Act,
    o: &mut [f32],
) {
    let units = (wv.len() / k).max(1);
    for (b, row) in o.chunks_exact_mut(units).enumerate() {
        for (u, o) in row.iter_mut().enumerate() {
            let mut total = 0f32;
            for d in 0..k {
                total += xv[b * k + d] * wv[u * k + d];
            }
            *o = clamp_f32(act, total + bias.map_or(0.0, |b| b[u]));
        }
    }
}

/// FULLY_CONNECTED f32 ([`fc_f32_into`]).
pub fn fc_f32(x: &Operand, f: &Operand, bias: Option<&Operand>, opt: &Options) -> KResult<Value> {
    let Options::FullyConnected { act, keep_num_dims } = opt else {
        return err("fc options");
    };
    let [units, k] = f.value.shape[..] else {
        return err("fc weights rank");
    };
    let (batches, shape) = fc_shape(&x.value.shape, k, units, *keep_num_dims)?;
    let bv = bias.map(|b| b.value.f32()).transpose()?;
    if bv.is_some_and(|b| b.len() != units) {
        return err("fc bias length");
    }
    let mut o = vec![0f32; batches * units];
    fc_f32_into(x.value.f32()?, f.value.f32()?, bv, k, *act, &mut o);
    Ok(Value {
        shape,
        data: Data::F32(o),
    })
}

/// Elementwise ADD, SUB, MUL, DIV or SQUARED_DIFFERENCE over float elements,
/// in f32, then the activation. One loop per operator and element type; the
/// operator is not a per-element question.
pub(crate) fn float_binary<A: Real, B: Real>(
    walk: &Walk,
    a: &[A],
    b: &[B],
    act: Act,
    op: Builtin,
    o: &mut [f32],
) -> KResult<()> {
    let c = |v| clamp_f32(act, v);
    match op {
        Builtin::Add => walk.zip(a, b, o, |x, y| c(x.real() + y.real())),
        Builtin::Sub => walk.zip(a, b, o, |x, y| c(x.real() - y.real())),
        Builtin::Mul => walk.zip(a, b, o, |x, y| c(x.real() * y.real())),
        Builtin::Div => walk.zip(a, b, o, |x, y| c(x.real() / y.real())),
        Builtin::SquaredDifference => walk.zip(a, b, o, |x, y| {
            let d = x.real() - y.real();
            c(d * d)
        }),
        other => return err(format!("{other:?} is not an f32 binary")),
    }
    Ok(())
}

/// ADD, SUB or MUL on i32, wrapping.
pub(crate) fn int_binary(op: Builtin, x: i32, y: i32) -> i32 {
    match op {
        Builtin::Add => x.wrapping_add(y),
        Builtin::Sub => x.wrapping_sub(y),
        _ => x.wrapping_mul(y),
    }
}

/// Elementwise f32 / i32 ADD, SUB, MUL with numpy broadcasting. A binary16
/// operand (a constant in the improved lane) widens exactly in place per
/// element; the result is f32, whose range exceeds binary16's, which is the
/// only reason a widening happens here.
pub fn arith(a: &Value, b: &Value, act: Act, op: Builtin) -> KResult<Value> {
    let (sa, sb) = (&a.shape[..], &b.shape[..]);
    if let (Data::I32(va), Data::I32(vb)) = (&a.data, &b.data) {
        if act != Act::None {
            return err("activation on i32 arithmetic");
        }
        let (shape, data) = zip_map((va, sa), (vb, sb), |x, y| int_binary(op, x, y))?;
        return Ok(Value {
            shape,
            data: Data::I32(data),
        });
    }
    let (shape, walk) = Walk::new(sa, sb)?;
    let stored = |v: &Value| match &v.data {
        Data::F32(v) => Ok(v.len()),
        Data::F16(v) => Ok(v.len()),
        _ => err(format!("{op:?} on {:?} and {:?}", a.dtype(), b.dtype())),
    };
    walk.fits(stored(a)?, stored(b)?)?;
    let mut o = vec![0f32; walk.len[2]];
    match (&a.data, &b.data) {
        (Data::F32(va), Data::F32(vb)) => float_binary(&walk, va, vb, act, op, &mut o)?,
        (Data::F32(va), Data::F16(vb)) => float_binary(&walk, va, vb, act, op, &mut o)?,
        (Data::F16(va), Data::F32(vb)) => float_binary(&walk, va, vb, act, op, &mut o)?,
        (Data::F16(va), Data::F16(vb)) => float_binary(&walk, va, vb, act, op, &mut o)?,
        _ => return err(format!("{op:?} on {:?} and {:?}", a.dtype(), b.dtype())),
    }
    Ok(Value {
        shape,
        data: Data::F32(o),
    })
}

/// A stored float element as f32: itself, or binary16 bits widened exactly.
pub(crate) trait Real: Copy {
    fn real(self) -> f32;
}

impl Real for f32 {
    fn real(self) -> f32 {
        self
    }
}

impl Real for u16 {
    fn real(self) -> f32 {
        ndarray::hpc::quantized::F16(self).to_f32()
    }
}

/// A row-major f32 value as an `ndarray` dynamic view.
fn view(x: &Value) -> KResult<ndarray::ArrayViewD<'_, f32>> {
    ndarray::ArrayViewD::from_shape(ndarray::IxDyn(&x.shape), x.f32()?)
        .map_err(|e| KernelError(format!("f32 view: {e}")))
}

fn from_array(a: ndarray::ArrayD<f32>) -> Value {
    let shape = a.shape().to_vec();
    let data = if a.is_standard_layout() {
        a.into_raw_vec_and_offset().0
    } else {
        a.iter().copied().collect()
    };
    Value {
        shape,
        data: Data::F32(data),
    }
}

/// Elementwise f32 DIV and SQUARED_DIFFERENCE with numpy broadcasting, on the
/// same native arithmetic as the ONNX facade (`lance_graph_onnx::div`,
/// `sub`, `mul`: `ndarray`'s broadcasting `&a / &b`, `&a - &b`, `&d * &d`).
/// TFLite: `reference_ops::BroadcastDivSlow`; `squared_difference.cc`:
/// `d = a - b; d * d`. Both IEEE-exact per element, so the binding is exact.
pub fn arith_f32_ext(a: &Value, b: &Value, act: Act, op: Builtin) -> KResult<Value> {
    // The shared broadcast check (refuses instead of panicking).
    let shape = broadcast(&a.shape, &b.shape).ok_or_else(|| {
        KernelError(format!(
            "shapes {:?} and {:?} do not broadcast",
            a.shape, b.shape
        ))
    })?;
    let (va, vb) = (view(a)?, view(b)?);
    let mut out = match op {
        Builtin::Div => &va / &vb,
        Builtin::SquaredDifference => {
            let d = &va - &vb;
            &d * &d
        }
        other => return err(format!("{other:?} is not an extended f32 binary")),
    };
    if act != Act::None {
        out.mapv_inplace(|v| clamp_f32(act, v));
    }
    let v = from_array(out);
    debug_assert_eq!(v.shape, shape);
    Ok(v)
}

/// Elementwise f32 SQRT, RSQRT and NEG on ndarray's native VML kernels, the
/// functions the ONNX facade aliases (`sqrt_f32` = `vssqrt`; `vsneg`; `vsdiv`).
/// TFLite (`elementwise.cc`): SQRT `std::sqrt`, RSQRT `1.0f / std::sqrt(x)`;
/// NEG `-x`. RSQRT is `vssqrt` then `vsdiv(1, ·)`: two correctly rounded IEEE
/// operations, the same two the reference performs.
pub fn unary_f32(x: &Value, op: Builtin) -> KResult<Value> {
    use ndarray::hpc::vml::{vsdiv, vsneg, vssqrt};
    let xv = view(x)?;
    let mut out = ndarray::ArrayD::<f32>::zeros(xv.raw_dim());
    match op {
        Builtin::Sqrt => vssqrt(xv, out.view_mut()),
        Builtin::Neg => vsneg(xv, out.view_mut()),
        Builtin::Rsqrt => {
            let dim = xv.raw_dim();
            let mut root = ndarray::ArrayD::<f32>::zeros(dim.clone());
            vssqrt(xv, root.view_mut());
            let one = ndarray::ArrayD::<f32>::ones(dim);
            vsdiv(one.view(), root.view(), out.view_mut());
        }
        other => return err(format!("{other:?} is not an f32 unary")),
    }
    Ok(from_array(out))
}

/// Which slot every input element of a reduction is added to, and how many
/// elements a slot receives. Axes may be negative or repeated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reduce {
    pub walk: Walk,
    pub count: usize,
}

impl Reduce {
    /// The reduction and its output shape.
    pub fn new(xs: &[usize], axes: &[i32], keep_dims: bool) -> KResult<(Self, Vec<usize>)> {
        let mut reduced = vec![false; xs.len()];
        for &a in axes {
            reduced[axis(a, xs.len())?] = true;
        }
        let full: Vec<usize> = xs
            .iter()
            .zip(&reduced)
            .map(|(&d, &r)| if r { 1 } else { d })
            .collect();
        let count = xs
            .iter()
            .zip(&reduced)
            .filter(|(_, &r)| r)
            .map(|(&d, _)| d)
            .product();
        let (_, walk) = Walk::new(xs, &full)?;
        let shape = if keep_dims {
            full
        } else {
            xs.iter()
                .zip(&reduced)
                .filter(|(_, &r)| !r)
                .map(|(&d, _)| d)
                .collect()
        };
        Ok((Self { walk, count }, shape))
    }

    /// `reference_ops::ReduceSumImpl` then, for MEAN, `sum / (float)count`:
    /// every input element is added to its output slot in row-major input
    /// order, from 0.0f.
    pub fn run_f32(&self, x: &[f32], mean: bool, o: &mut [f32]) {
        o.fill(0.0);
        self.walk.fold(x, o, |s, v| *s += v);
        if mean {
            let n = self.count as f32;
            o.iter_mut().for_each(|s| *s /= n);
        }
    }
}

/// MEAN / SUM over f32 ([`Reduce::run_f32`]).
pub fn reduce_f32(x: &Value, axes: &Value, keep_dims: bool, op: Builtin) -> KResult<Value> {
    let (k, shape) = Reduce::new(&x.shape, axes.i32()?, keep_dims)?;
    let mut o = vec![0f32; k.walk.len[1]];
    k.walk.fits(x.f32()?.len(), o.len())?;
    k.run_f32(x.f32()?, op == Builtin::Mean, &mut o);
    Ok(Value {
        shape,
        data: Data::F32(o),
    })
}

/// CONV_2D f32 (`reference_ops::Conv`): NHWC input, OHWI filter, groups and
/// dilation refused at intake, out-of-image taps skipped; per output,
/// `total += in * filter` over (ky, kx, channel), then `total + bias`, then
/// the activation.
pub fn conv2d_f32(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    opt: &Options,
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
    let ya = Axis::new(*padding, h, fh, stride.0 as usize)?;
    let xa = Axis::new(*padding, w, fw, stride.1 as usize)?;
    let xi = x.value.f32()?;
    let fv = f.value.f32()?;
    let bv = bias.map(|b| b.value.f32()).transpose()?;
    if bv.is_some_and(|b| b.len() != co) {
        return err("conv bias length");
    }
    let axes = [ya, xa];
    let mut o = vec![0f32; n * ya.out * xa.out * co];
    let mut room = vec![0f32; direct::conv_room(ci, axes)];
    direct::conv(
        xi,
        [n, ci],
        Floats::F32(fv),
        bv,
        co,
        axes,
        direct::each(|v| clamp_f32(*act, v)),
        &mut o,
        &mut room,
    );
    Ok(Value {
        shape: vec![n, ya.out, xa.out, co],
        data: Data::F32(o),
    })
}

/// DEPTHWISE_CONV_2D f32, reference order (`reference_ops::DepthwiseConv`,
/// depth multiplier 1): NHWC input, `[1, fh, fw, C]` filter; per output,
/// `total += in * filter` over (ky, kx), then `+ bias`, then the activation.
pub fn depthwise_f32(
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
    let ya = Axis::new(*padding, h, fh, stride.0 as usize)?;
    let xa = Axis::new(*padding, w, fw, stride.1 as usize)?;
    let xi = x.value.f32()?;
    let fv = f.value.f32()?;
    let bv = bias.map(|b| b.value.f32()).transpose()?;
    if bv.is_some_and(|b| b.len() != c) {
        return err("depthwise bias length");
    }
    let mut o = vec![0f32; n * ya.out * xa.out * c];
    direct::depthwise(
        xi,
        [n, c],
        Floats::F32(fv),
        bv,
        [ya, xa],
        |v| clamp_f32(*act, v),
        &mut o,
        &mut [],
    );
    Ok(Value {
        shape: vec![n, ya.out, xa.out, c],
        data: Data::F32(o),
    })
}

/// RELU f32: `std::max(0.0f, x)` as in `reference_ops::Relu`. `std::max(a, b)`
/// is `a < b ? b : a`, so `-0.0` and `NaN` both give `+0.0`. Exact (no
/// rounding); identical in every math lane.
pub fn relu(x: &Value) -> KResult<Value> {
    let v = x.f32()?;
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(v.iter().map(|&x| relu_f32(x)).collect()),
    })
}

/// One element of [`relu`].
pub(crate) fn relu_f32(x: f32) -> f32 {
    if 0.0 < x {
        x
    } else {
        0.0
    }
}

/// One element of [`prelu`].
pub(crate) fn prelu_f32(v: f32, alpha: f32) -> f32 {
    let negative = v * alpha;
    if v >= 0.0 {
        v
    } else {
        negative
    }
}

/// PRELU f32 (`reference_ops::BroadcastPrelu4DSlow`): `x >= 0 ? x : x * alpha`.
/// `-0.0` is `>= 0` and stays `-0.0`; `NaN` fails the compare and becomes
/// `NaN * alpha` (NaN). `alpha` broadcasts onto `x` and may be binary16
/// (widened exactly at use; the product is an f32 rounding, as in LiteRT).
pub fn prelu(x: &Value, alpha: &Value) -> KResult<Value> {
    if broadcast(&x.shape, &alpha.shape).as_ref() != Some(&x.shape) {
        return err(format!(
            "PRELU alpha {:?} does not broadcast onto input {:?}",
            alpha.shape, x.shape
        ));
    }
    fn run<A: Real>(x: (&[f32], &[usize]), alpha: (&[A], &[usize])) -> KResult<Vec<f32>> {
        zip_map(x, alpha, |v, a| prelu_f32(v, a.real())).map(|(_, data)| data)
    }
    let xv = (x.f32()?, &x.shape[..]);
    let data = match alpha.float_src()? {
        F32Src::F32(a) => run(xv, (a, &alpha.shape))?,
        F32Src::F16(a) => run(xv, (a, &alpha.shape))?,
    };
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(data),
    })
}

/// PAD f32 with zeros (`reference_ops::Pad`, pad value 0.0f): `paddings` is
/// `[rank, 2]` i32 `(before, after)`; negative paddings are refused. Data are
/// copied, never computed, so `-0.0` and `NaN` pass through unchanged.
pub fn pad(x: &Value, paddings: &Value) -> KResult<Value> {
    let rank = x.shape.len();
    let p = paddings.i32()?;
    if p.len() != rank * 2 {
        return err(format!("PAD paddings {} entries for rank {rank}", p.len()));
    }
    if p.iter().any(|&v| v < 0) {
        return err("PAD with a negative padding");
    }
    let pads: Vec<[usize; 2]> = (0..rank)
        .map(|d| [p[2 * d] as usize, p[2 * d + 1] as usize])
        .collect();
    let y = lance_graph_onnx::nn::pad(x.f32()?, &x.shape, &pads, 0.0)
        .map_err(|r| KernelError(format!("{r:?}")))?;
    Ok(Value {
        shape: y.shape,
        data: Data::F32(y.data),
    })
}

/// MAX_POOL_2D f32 (`reference_ops::MaxPool`): `max = lowest(); max =
/// std::max(max, v)` over in-image taps, then the activation. `std::max(max,
/// v)` is `max < v ? v : max`: NaN taps are ignored (an all-NaN window gives
/// `f32::MIN`) and the first of `-0.0`/`+0.0` wins. Exact; identical in
/// every math lane.
pub fn pool_f32(x: &Value, opt: &Options) -> KResult<Value> {
    let k = Pool::new(&x.shape, opt, true)?;
    let shape = k.shape().to_vec();
    let mut o = vec![0f32; shape.iter().product()];
    k.run_f32(x.f32()?, &mut o);
    Ok(Value {
        shape,
        data: Data::F32(o),
    })
}

/// LOGISTIC f32 (`reference_ops::Logistic`): cutoffs, then `1 / (1 + exp(-x))`.
pub fn logistic(x: &Value) -> KResult<Value> {
    Ok(Value {
        shape: x.shape.clone(),
        data: Data::F32(x.f32()?.iter().map(|&x| logistic_f32(x)).collect()),
    })
}

/// One element of [`logistic`].
pub(crate) fn logistic_f32(x: f32) -> f32 {
    const UPPER: f32 = 16.619_047;
    const LOWER: f32 = -9.0;
    if x > UPPER {
        1.0
    } else if x < LOWER {
        x.exp()
    } else {
        1.0 / (1.0 + (-x).exp())
    }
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
    let (sa, sb) = (&a.shape[..], &b.shape[..]);
    let (shape, data) = match (&a.data, &b.data) {
        (Data::I32(va), Data::I32(vb)) => zip_map((va, sa), (vb, sb), |x, y| x < y)?,
        (Data::F32(va), Data::F32(vb)) => zip_map((va, sa), (vb, sb), |x, y| x < y)?,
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
        shrink_axis_mask,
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
        // `strided_slice_logic`: a shrunk axis stops at start + 1.
        let shrink = shrink_axis_mask >> d & 1 == 1;
        let hi = if shrink {
            if !(0..dim).contains(&lo) {
                return err("STRIDED_SLICE shrink index outside the axis");
            }
            lo + 1
        } else if end_mask >> d & 1 == 1 {
            if st > 0 {
                dim
            } else {
                -1
            }
        } else {
            clampi(i64::from(e[d]), st > 0)
        };
        let st = if shrink { 1 } else { st };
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
    let out_shape: Vec<usize> = (0..rank)
        .filter(|&d| shrink_axis_mask >> d & 1 == 0)
        .map(|d| shape[d])
        .collect();
    Ok(x.take(&idx, out_shape))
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
    let int8 = ins
        .first()
        .and_then(Option::as_ref)
        .is_some_and(|o| o.value.dtype() == crate::model::DType::I8);
    // The int8 kernels ignore `Math`: the improved lane is float only.
    if cfg.math.is_improved() && !int8 {
        if let Some(v) = crate::improved::eval(op, ins, outs, cfg)? {
            return Ok(v);
        }
    }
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
        Builtin::Conv2d if req(0)?.value.dtype() == crate::model::DType::F32 => one(conv2d_f32(
            req(0)?,
            req(1)?,
            ins.get(2).and_then(Option::as_ref),
            &op.options,
        )),
        Builtin::Conv2d => one(conv2d_i8(
            req(0)?,
            req(1)?,
            ins.get(2).and_then(Option::as_ref),
            out0,
            &op.options,
            r,
        )),
        Builtin::Div if int8 => one(crate::kernels_i8::div_i8(
            req(0)?,
            req(1)?,
            out0,
            act_of(&op.options),
            r,
        )),
        Builtin::SquaredDifference if int8 => one(crate::kernels_i8::squared_difference_i8(
            req(0)?,
            req(1)?,
            out0,
            r,
        )),
        Builtin::Sqrt if int8 => one(crate::kernels_i8::sqrt_i8(req(0)?, out0)),
        Builtin::Rsqrt if int8 => one(crate::kernels_i8::rsqrt_i8(req(0)?, out0, r)),
        Builtin::Logistic if int8 => one(crate::kernels_i8::logistic_i8(req(0)?, out0)),
        Builtin::Mean | Builtin::Sum if int8 => {
            let Options::Reducer { keep_dims } = op.options else {
                return err("reducer options");
            };
            one(crate::kernels_i8::reduce_i8(
                req(0)?,
                req(1)?.value,
                keep_dims,
                out0,
                op.op,
                r,
            ))
        }
        Builtin::Div | Builtin::SquaredDifference => one(arith_f32_ext(
            req(0)?.value,
            req(1)?.value,
            act_of(&op.options),
            op.op,
        )),
        Builtin::Sqrt | Builtin::Rsqrt | Builtin::Neg => one(unary_f32(req(0)?.value, op.op)),
        Builtin::Mean | Builtin::Sum => {
            let Options::Reducer { keep_dims } = op.options else {
                return err("reducer options");
            };
            one(reduce_f32(req(0)?.value, req(1)?.value, keep_dims, op.op))
        }
        Builtin::DepthwiseConv2d => one(depthwise_f32(
            req(0)?,
            req(1)?,
            ins.get(2).and_then(Option::as_ref),
            &op.options,
        )),
        Builtin::Relu => one(relu(req(0)?.value)),
        Builtin::Prelu => one(prelu(req(0)?.value, req(1)?.value)),
        Builtin::Pad => one(pad(req(0)?.value, req(1)?.value)),
        Builtin::MaxPool2d if req(0)?.value.dtype() == crate::model::DType::F32 => {
            one(pool_f32(req(0)?.value, &op.options))
        }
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
mod float_graph_tests {
    //! The float builtins added for Blendshape V2, on hand-computed values.
    //! Whole-model certification against LiteRT is `tests/blendshape_v2.rs`.
    use super::*;
    use crate::model::{DType, Padding};

    fn f(shape: &[usize], v: &[f32]) -> Value {
        Value {
            shape: shape.to_vec(),
            data: Data::F32(v.to_vec()),
        }
    }
    fn i(v: &[i32]) -> Value {
        Value {
            shape: vec![v.len()],
            data: Data::I32(v.to_vec()),
        }
    }
    fn tensor(dtype: DType, shape: &[i32]) -> Tensor {
        Tensor {
            name: String::new(),
            shape: shape.to_vec(),
            dtype,
            buffer: 0,
            quant: None,
        }
    }

    #[test]
    fn dequantize_widens_float16_exactly_including_subnormals() {
        let t = tensor(DType::F16, &[4]);
        let x =
            Value::from_constant(&t, &[0x11, 0x00, 0x00, 0x38, 0x00, 0xBC, 0xFF, 0x7B]).unwrap();
        let y = dequantize(&Operand {
            value: &x,
            tensor: &t,
        })
        .unwrap();
        // 0x0011 = 17 * 2^-24 (the Blendshape V2 norm epsilon), 0.5, -1.0, f16::MAX.
        assert_eq!(
            y.f32().unwrap(),
            &[f32::from_bits(0x3588_0000), 0.5, -1.0, 65504.0]
        );
    }

    #[test]
    fn mean_and_sum_reduce_in_input_order_with_keep_dims() {
        let x = f(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let m = reduce_f32(&x, &i(&[-1]), true, Builtin::Mean).unwrap();
        assert_eq!(
            (m.shape.clone(), m.f32().unwrap().to_vec()),
            (vec![1, 2, 1], vec![2.0, 5.0])
        );
        // Nothing to add is 0; the mean of nothing is 0/0.
        let none = f(&[2, 0], &[]);
        for (op, want) in [(Builtin::Sum, 0f32), (Builtin::Mean, f32::NAN)] {
            let e = reduce_f32(&none, &i(&[1]), false, op).unwrap();
            assert_eq!(e.shape, [2]);
            assert!(e
                .f32()
                .unwrap()
                .iter()
                .all(|v| v.is_nan() == want.is_nan() && (v.is_nan() || *v == want)));
        }
        let s = reduce_f32(&x, &i(&[1]), false, Builtin::Sum).unwrap();
        assert_eq!(
            (s.shape.clone(), s.f32().unwrap().to_vec()),
            (vec![1, 3], vec![5.0, 7.0, 9.0])
        );
        // Sequential f32 accumulation, as reference_ops::ReduceSumImpl: 1e8 + 1 + 1 = 1e8.
        let big = f(&[3], &[1e8, 1.0, 1.0]);
        assert_eq!(
            reduce_f32(&big, &i(&[0]), false, Builtin::Sum)
                .unwrap()
                .f32()
                .unwrap(),
            &[1e8]
        );
    }

    #[test]
    fn elementwise_float_builtins() {
        let x = f(&[3], &[4.0, 0.25, 0.0]);
        assert_eq!(
            unary_f32(&x, Builtin::Sqrt).unwrap().f32().unwrap(),
            &[2.0, 0.5, 0.0]
        );
        let r = unary_f32(&x, Builtin::Rsqrt).unwrap();
        assert_eq!(r.f32().unwrap(), &[0.5, 2.0, f32::INFINITY]);
        let n = unary_f32(&x, Builtin::Neg).unwrap();
        assert_eq!(n.f32().unwrap()[2].to_bits(), (-0.0f32).to_bits());
        let a = f(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = f(&[1], &[2.0]);
        let d = arith_f32_ext(&a, &b, Act::None, Builtin::Div).unwrap();
        assert_eq!(
            (d.shape.clone(), d.f32().unwrap().to_vec()),
            (vec![2, 2], vec![0.5, 1.0, 1.5, 2.0])
        );
        let q = arith_f32_ext(
            &a,
            &f(&[2, 1], &[1.0, 5.0]),
            Act::None,
            Builtin::SquaredDifference,
        )
        .unwrap();
        assert_eq!(q.f32().unwrap(), &[0.0, 1.0, 4.0, 1.0]);
        assert!(arith_f32_ext(&a, &f(&[3], &[1.0; 3]), Act::None, Builtin::Div).is_err());
    }

    #[test]
    fn conv2d_f32_skips_out_of_image_taps_and_adds_bias_last() {
        // 1x2x2x1 input, one 2x2 filter of ones, SAME padding, stride 1.
        let x = f(&[1, 2, 2, 1], &[1.0, 2.0, 3.0, 4.0]);
        let w = f(&[1, 2, 2, 1], &[1.0; 4]);
        let bias = f(&[1], &[0.5]);
        let (tx, tw, tb) = (
            tensor(DType::F32, &[1, 2, 2, 1]),
            tensor(DType::F32, &[1, 2, 2, 1]),
            tensor(DType::F32, &[1]),
        );
        let opt = Options::Conv2d {
            padding: Padding::Same,
            stride: (1, 1),
            act: Act::None,
        };
        let y = conv2d_f32(
            &Operand {
                value: &x,
                tensor: &tx,
            },
            &Operand {
                value: &w,
                tensor: &tw,
            },
            Some(&Operand {
                value: &bias,
                tensor: &tb,
            }),
            &opt,
        )
        .unwrap();
        assert_eq!(y.shape, vec![1, 2, 2, 1]);
        assert_eq!(y.f32().unwrap(), &[10.5, 6.5, 7.5, 4.5]);
    }

    #[test]
    fn strided_slice_shrink_axis_drops_the_axis() {
        let x = f(&[1, 3], &[7.0, 8.0, 9.0]);
        let opt = Options::StridedSlice {
            begin_mask: 2,
            end_mask: 2,
            shrink_axis_mask: 1,
        };
        let y = strided_slice(&x, &i(&[0, 0]), &i(&[1, 3]), &i(&[1, 1]), &opt).unwrap();
        assert_eq!(
            (y.shape.clone(), y.f32().unwrap().to_vec()),
            (vec![3], vec![7.0, 8.0, 9.0])
        );
        let bad = Options::StridedSlice {
            begin_mask: 0,
            end_mask: 0,
            shrink_axis_mask: 1,
        };
        assert!(strided_slice(&x, &i(&[5, 0]), &i(&[6, 3]), &i(&[1, 1]), &bad).is_err());
    }

    fn operand<'a>(v: &'a Value, t: &'a Tensor) -> Operand<'a> {
        Operand {
            value: v,
            tensor: t,
        }
    }

    #[test]
    fn relu_and_prelu_follow_the_reference_edge_cases() {
        // std::max(0.0f, x): -0.0 and NaN give +0.0.
        let x = f(&[5], &[-1.0, -0.0, 2.0, f32::NAN, 0.0]);
        let r = relu(&x).unwrap();
        let bits: Vec<u32> = r.f32().unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits,
            [0.0f32, 0.0, 2.0, 0.0, 0.0].map(f32::to_bits),
            "negative, -0.0 and NaN all become +0.0"
        );
        // x >= 0 ? x : x * alpha: -0.0 stays -0.0, NaN stays NaN.
        let x = f(&[1, 1, 4], &[-2.0, -0.0, 3.0, f32::NAN]);
        let alpha = f(&[1, 1, 4], &[0.5, 9.0, 9.0, 9.0]);
        let y = prelu(&x, &alpha).unwrap();
        let y = y.f32().unwrap();
        assert_eq!(y[0], -1.0);
        assert_eq!(y[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(y[2], 3.0);
        assert!(y[3].is_nan());
        assert!(prelu(&x, &f(&[3], &[1.0; 3])).is_err());
    }

    #[test]
    fn prelu_reads_a_binary16_alpha_in_place() {
        // 0x3800 = 0.5, 0xC000 = -2.0 as binary16 bits.
        let t = tensor(DType::F16, &[2]);
        let alpha = Value::from_constant(&t, &[0x00, 0x38, 0x00, 0xC0]).unwrap();
        let x = f(&[1, 2], &[-4.0, -4.0]);
        assert_eq!(prelu(&x, &alpha).unwrap().f32().unwrap(), &[-2.0, 8.0]);
    }

    #[test]
    fn pad_inserts_zeros_and_keeps_data_bits() {
        let x = f(&[1, 2], &[1.0, -0.0]);
        let p = Value {
            shape: vec![2, 2],
            data: Data::I32(vec![1, 0, 1, 2]),
        };
        let y = pad(&x, &p).unwrap();
        assert_eq!(y.shape, vec![2, 5]);
        let v = y.f32().unwrap();
        assert_eq!(&v[..5], &[0.0; 5]);
        assert_eq!(v[6], 1.0);
        assert_eq!(v[7].to_bits(), (-0.0f32).to_bits());
        let neg = Value {
            shape: vec![2, 2],
            data: Data::I32(vec![-1, 0, 0, 0]),
        };
        assert!(pad(&x, &neg).is_err());
    }

    #[test]
    fn max_pool_f32_ignores_nan_and_skips_padding() {
        let x = f(&[1, 2, 2, 1], &[1.0, f32::NAN, -5.0, 2.0]);
        let opt = Options::Pool2d {
            padding: Padding::Same,
            stride: (2, 2),
            filter: (2, 2),
            act: Act::None,
        };
        assert_eq!(pool_f32(&x, &opt).unwrap().f32().unwrap(), &[2.0]);
        let all_nan = f(&[1, 1, 1, 1], &[f32::NAN]);
        let opt1 = Options::Pool2d {
            padding: Padding::Valid,
            stride: (1, 1),
            filter: (1, 1),
            act: Act::None,
        };
        assert_eq!(
            pool_f32(&all_nan, &opt1).unwrap().f32().unwrap(),
            &[f32::MIN]
        );
        let neg = f(&[1, 1, 2, 1], &[-3.0, -4.0]);
        let opt2 = Options::Pool2d {
            padding: Padding::Valid,
            stride: (1, 1),
            filter: (1, 2),
            act: Act::Relu,
        };
        assert_eq!(pool_f32(&neg, &opt2).unwrap().f32().unwrap(), &[0.0]);
    }

    #[test]
    fn depthwise_f32_is_per_channel_with_bias_last() {
        // 1x2x2x2 input, 2x2 filter [1,2,2,2], VALID: one output pixel, two channels.
        let x = f(&[1, 2, 2, 2], &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0]);
        let w = f(&[1, 2, 2, 2], &[1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5]);
        let b = f(&[2], &[0.25, -1.0]);
        let (tx, tw, tb) = (
            tensor(DType::F32, &[1, 2, 2, 2]),
            tensor(DType::F32, &[1, 2, 2, 2]),
            tensor(DType::F32, &[2]),
        );
        let opt = Options::Depthwise {
            padding: Padding::Valid,
            stride: (1, 1),
            act: Act::None,
        };
        let y = depthwise_f32(
            &operand(&x, &tx),
            &operand(&w, &tw),
            Some(&operand(&b, &tb)),
            &opt,
        )
        .unwrap();
        assert_eq!(y.shape, vec![1, 1, 1, 2]);
        assert_eq!(y.f32().unwrap(), &[10.25, 49.0]);
    }

    #[test]
    fn arith_widens_a_binary16_constant_in_place() {
        let t = tensor(DType::F16, &[1]);
        let k = Value::from_constant(&t, &[0x11, 0x00]).unwrap(); // 17 * 2^-24
        let x = f(&[2], &[1.0, 2.0]);
        let y = arith(&x, &k, Act::None, Builtin::Add).unwrap();
        assert_eq!(y.f32().unwrap()[0], 1.0 + f32::from_bits(0x3588_0000));
    }
}
