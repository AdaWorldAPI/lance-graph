//! The int8 kernels a closed int8 graph needs beyond conv / FC / pool / ADD /
//! SUB / MUL: MEAN, SUM, SQUARED_DIFFERENCE, DIV, SQRT, RSQRT and LOGISTIC,
//! each the LiteRT v2.3.0 `BUILTIN_REF` path, except SUM, which follows
//! LiteRT's optimized kernel (see [`reduce_i8`]).
//!
//! Requantization is `ndarray::simd` (`srdhm_i32`, `rounding_divide_by_pot_i32`,
//! `quantize_multiplier`, through [`Rounding`]). ndarray holds no gemmlowp
//! Newton-Raphson helper, so the two DIV and RSQRT need are ported here from
//! gemmlowp `fixedpoint.h` on top of those primitives:
//! `one_over_one_plus_x_for_x_in_0_1` (behind `GetReciprocal`) and
//! `GetInvSqrtQuantizedMultiplierExp`.
//!
//! | kernel | LiteRT source |
//! |---|---|
//! | [`reduce_i8`] MEAN | `reduce.cc` `PrepareMeanOrSum` + `EvalQuantizedMean` → `reference_ops::QuantizedMeanOrSum<int8_t>` |
//! | [`reduce_i8`] SUM | `optimized/reduce.h` `QuantizedMeanOrSum<int8_t>` (LiteRT's default kernel; the `BUILTIN_REF` wrapper's `uint8_t` reading is not reproduced) |
//! | [`squared_difference_i8`] | `squared_difference.cc` `Prepare` + `SquaredDifference(int8_t, int8_t, …)` |
//! | [`div_i8`] | `div.cc` `Prepare` + `reference/div.h` `DivElementwise` |
//! | [`sqrt_i8`] | `elementwise.cc` `SqrtEvalQuantized<int8_t>` (float, truncating) |
//! | [`rsqrt_i8`] | `elementwise.cc` `SetRsqrtOutputMultiplier` + `RsqrtEvalQuantizedInt8` |
//! | [`logistic_i8`] | `activations.cc` `SigmoidPrepare` (`LUTPopulate<int8_t>`) + `LookupTable` |

use ndarray::simd::{quantize_multiplier, rounding_divide_by_pot_i32, srdhm_i32};

use crate::direct::{zip_map, Walk};
use crate::kernels::{act_range, q1, quantize_small, Operand, Reduce, Rounding};
use crate::model::{Act, Builtin, Tensor};
use crate::value::{err, Data, KResult, Value};

// ── gemmlowp fixed point (scalar int32) ─────────────────────────────────────

/// `SaturatingRoundingMultiplyByPOT<e>`: a saturating left shift for `e > 0`,
/// a rounding right shift for `e < 0`.
fn srmpot(x: i32, e: i32) -> i32 {
    match e {
        0 => x,
        e if e > 0 => {
            let threshold = (1i32 << (31 - e)) - 1;
            if x > threshold {
                i32::MAX
            } else if x < -threshold {
                i32::MIN
            } else {
                x << e
            }
        }
        e => rounding_divide_by_pot_i32(x, -e),
    }
}

/// `RoundingHalfSum` for int32: `(a + b ± 1) / 2`, truncating.
fn rounding_half_sum(a: i32, b: i32) -> i32 {
    let s = i64::from(a) + i64::from(b);
    ((s + if s >= 0 { 1 } else { -1 }) / 2) as i32
}

/// `one_over_one_plus_x_for_x_in_0_1` on raw Q0.31: three Newton-Raphson
/// steps from `48/17 - 32/17 · d` in Q2.29.
fn one_over_one_plus_x(a: i32) -> i32 {
    const ONE_F2: i32 = 1 << 29;
    let half_denominator = rounding_half_sum(a, i32::MAX);
    let mut x = 1_515_870_810i32.wrapping_add(srdhm_i32(half_denominator, -1_010_580_540));
    for _ in 0..3 {
        let one_minus = ONE_F2.wrapping_sub(srdhm_i32(half_denominator, x));
        // x * one_minus is Q4.27; Rescale<2> is a saturating shift by 2.
        x = x.wrapping_add(srmpot(srdhm_i32(x, one_minus), 2));
    }
    // ExactMulByPot<-1> makes it Q1.30; Rescale<0> shifts left by 1.
    srmpot(x, 1)
}

/// `GetReciprocal(x, 31, &num_bits_over_unit)` for `x > 0`.
fn reciprocal(x: i32) -> (i32, i32) {
    let headroom_plus_one = (x as u32).leading_zeros();
    let num_bits_over_unit = 31 - headroom_plus_one as i32;
    let shifted_minus_one = ((x as u32) << headroom_plus_one).wrapping_sub(1 << 31) as i32;
    (one_over_one_plus_x(shifted_minus_one), num_bits_over_unit)
}

/// `CountLeadingSignBits` for int32 (`__builtin_clrsb`; 31 for zero).
fn leading_sign_bits(x: i32) -> i32 {
    let v = if x >= 0 { x } else { !x };
    v.leading_zeros() as i32 - 1
}

/// `MultiplyByQuantizedMultiplierGreaterThanOne(x, m, left_shift)`.
fn mbqm_greater_than_one(r: Rounding, x: i32, m: i32, left_shift: i32) -> i32 {
    match r {
        Rounding::Double => srdhm_i32(x.wrapping_mul(1i32.wrapping_shl(left_shift as u32)), m),
        Rounding::Single => r.mbqm(x, m, left_shift),
    }
}

/// `GetInvSqrtQuantizedMultiplierExp(input, kReverseShift = -1)`:
/// Newton-Raphson for `1/sqrt` in Q3.28, five steps from 1.
fn inv_sqrt_multiplier(input: i32) -> (i32, i32) {
    if input <= 1 {
        return (i32::MAX, 0);
    }
    let mut input = input;
    let mut shift = 11i32;
    while input >= 1 << 29 {
        input /= 4;
        shift += 1;
    }
    let max_left_shift_bits = (input as u32).leading_zeros() as i32 - 1;
    let left_shift_bit_pairs = max_left_shift_bits / 2 - 1;
    shift -= left_shift_bit_pairs;
    input <<= 2 * left_shift_bit_pairs;
    let fixed_input = input >> 1; // Q3.28
    let half_input = rounding_divide_by_pot_i32(fixed_input, 1);
    let half_three = (1 << 28) + (1 << 27);
    let mut x = 1i32 << 28; // F3::One in Q3.28
    for _ in 0..5 {
        // x*x*x is Q9; Rescale<3> shifts left by 6.
        let x3 = srmpot(srdhm_i32(srdhm_i32(x, x), x), 6);
        // Both products are Q6; Rescale<3> shifts left by 3.
        let d = srdhm_i32(half_three, x).wrapping_sub(srdhm_i32(half_input, x3));
        x = srmpot(d, 3);
    }
    let mut inv = srdhm_i32(x, 1_518_500_250); // * sqrt(2)/2 in Q0.31
    if shift < 0 {
        inv = inv.wrapping_shl((-shift) as u32);
        shift = 0;
    }
    (inv, -shift)
}

// ── kernels ─────────────────────────────────────────────────────────────────

/// MEAN / SUM on int8; the int8 codes are summed signed in both.
///
/// MEAN is `reference_ops::QuantizedMeanOrSum`: the multiplier is
/// `QuantizeMultiplier(double(s_in) / double(s_out))` with `1/n` folded in
/// (`(m << shift) / n`, `shift = min(floor(log2 n), 32, 31 + out_shift)`).
///
/// SUM is `optimized_ops::QuantizedMeanOrSum` (`optimized/reduce.h:507-516`),
/// LiteRT's default kernel: `round(sum · scale + bias) + zp_out` in f32 with
/// `scale = s_in / s_out` and `bias = -zp_in · scale · n`. The reference
/// wrapper (`reduce.cc` `QuantizedMeanOrSum<int8_t, kReference>`) instead hands
/// the kernel the int8 data as `uint8_t`, so every negative code counts as
/// 128..=255. That is a defect of the `BUILTIN_REF` resolver alone, and it is
/// not reproduced here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReduceI8 {
    reduce: Reduce,
    finish: Finish,
    zo: i32,
}

/// How a slot's sum of codes becomes the output code.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Finish {
    Mean {
        m: i32,
        s: i32,
        zi: i32,
        r: Rounding,
    },
    Sum {
        scale: f32,
        bias: f32,
    },
}

impl ReduceI8 {
    /// The kernel and its output shape.
    pub fn new(
        (xs, x): (&[usize], &Tensor),
        axes: &[i32],
        keep_dims: bool,
        out: &Tensor,
        op: Builtin,
        r: Rounding,
    ) -> KResult<(Self, Vec<usize>)> {
        let (si, zi) = q1(x)?;
        let (so, zo) = q1(out)?;
        let (reduce, shape) = Reduce::new(xs, axes, keep_dims)?;
        let count = reduce.count;
        if count == 0 {
            return err("reduction over an empty axis");
        }
        let finish = if op == Builtin::Sum {
            let scale = si / so;
            Finish::Sum {
                scale,
                bias: (-zi) as f32 * scale * count as f32,
            }
        } else {
            let (m, s) = quantize_multiplier(f64::from(si) / f64::from(so));
            let shift = (63 - (count as u64).leading_zeros() as i32)
                .min(32)
                .min(31 + s);
            Finish::Mean {
                m: ((i64::from(m) << shift) / count as i64) as i32,
                s: s - shift,
                zi,
                r,
            }
        };
        Ok((Self { reduce, finish, zo }, shape))
    }

    /// Slots of the output, which is also how many sums `run` needs.
    pub fn slots(&self) -> usize {
        self.reduce.walk.len[1]
    }

    pub fn run(&self, x: &[i8], sum: &mut [i32], o: &mut [i8]) {
        sum.fill(0);
        self.reduce.walk.fold(x, sum, |s, q| *s += i32::from(q));
        for (o, &t) in o.iter_mut().zip(&*sum) {
            let q = match self.finish {
                Finish::Sum { scale, bias } => (t as f32 * scale + bias).round() as i32,
                Finish::Mean { m, s, zi, r } => {
                    let n = self.reduce.count as i64;
                    r.mbqm((i64::from(t) - i64::from(zi) * n) as i32, m, s)
                }
            };
            *o = (q + self.zo).clamp(-128, 127) as i8;
        }
    }
}

/// MEAN / SUM on int8 ([`ReduceI8`]).
pub fn reduce_i8(
    x: &Operand,
    axes: &Value,
    keep_dims: bool,
    out: &Tensor,
    op: Builtin,
    r: Rounding,
) -> KResult<Value> {
    let xs = &x.value.shape[..];
    let (k, shape) = ReduceI8::new((xs, x.tensor), axes.i32()?, keep_dims, out, op, r)?;
    let (mut sum, mut o) = (vec![0i32; k.slots()], vec![0i8; k.slots()]);
    let xv = x.value.i8()?;
    k.reduce.walk.fits(xv.len(), o.len())?;
    k.run(xv, &mut sum, &mut o);
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

/// SQUARED_DIFFERENCE on int8: both inputs scaled by `s_k / (2·max s)` after
/// `<< 7`, the difference squared, then `(2·max s)² / (2^14 · s_out)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SquaredDifferenceI8 {
    a: (i32, i32, i32),
    b: (i32, i32, i32),
    out: (i32, i32, i32),
    r: Rounding,
}

impl SquaredDifferenceI8 {
    pub fn new(a: &Tensor, b: &Tensor, out: &Tensor, r: Rounding) -> KResult<Self> {
        let (s1, z1) = q1(a)?;
        let (s2, z2) = q1(b)?;
        let (so, zo) = q1(out)?;
        // `2 * std::max(float, float)` is a float, then widened.
        let twice_max = f64::from(2.0 * s1.max(s2));
        let (m1, sh1) = quantize_small(f64::from(s1) / twice_max)?;
        let (m2, sh2) = quantize_small(f64::from(s2) / twice_max)?;
        let (mo, sho) = quantize_small(twice_max * twice_max / f64::from(16384.0 * so))?;
        Ok(Self {
            a: (m1, sh1, z1),
            b: (m2, sh2, z2),
            out: (mo, sho, zo),
            r,
        })
    }

    pub fn apply(&self, x: i8, y: i8) -> i8 {
        let r = self.r;
        let ((m1, sh1, z1), (m2, sh2, z2), (mo, sho, zo)) = (self.a, self.b, self.out);
        let x1 = r.mbqm_small((i32::from(x) - z1) * (1 << 7), m1, sh1);
        let x2 = r.mbqm_small((i32::from(y) - z2) * (1 << 7), m2, sh2);
        let d = x1 - x2;
        (r.mbqm_small(d * d, mo, sho) + zo).clamp(-128, 127) as i8
    }
}

/// SQUARED_DIFFERENCE on int8 ([`SquaredDifferenceI8`]).
pub fn squared_difference_i8(
    a: &Operand,
    b: &Operand,
    out: &Tensor,
    r: Rounding,
) -> KResult<Value> {
    let k = SquaredDifferenceI8::new(a.tensor, b.tensor, out, r)?;
    let (va, vb) = (a.value.i8()?, b.value.i8()?);
    let (shape, data) = zip_map((va, &a.value.shape), (vb, &b.value.shape), |x, y| {
        k.apply(x, y)
    })?;
    Ok(Value {
        shape,
        data: Data::I8(data),
    })
}

/// DIV on int8 (`DivElementwise`): the divisor's reciprocal by Newton-Raphson,
/// the dividend normalized by its headroom, then `s1 / (s2 · s_out)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DivI8 {
    z: (i32, i32, i32),
    m: (i32, i32),
    range: (i32, i32),
    r: Rounding,
}

impl DivI8 {
    pub fn new(a: &Tensor, b: &Tensor, out: &Tensor, act: Act, r: Rounding) -> KResult<Self> {
        let (s1, z1) = q1(a)?;
        let (s2, z2) = q1(b)?;
        let (so, zo) = q1(out)?;
        Ok(Self {
            z: (z1, z2, zo),
            // `input1 scale / (input2 scale * output scale)` in float, then widened.
            m: quantize_multiplier(f64::from(s1 / (s2 * so))),
            range: act_range(act, out, -128, 127)?,
            r,
        })
    }

    fn apply(&self, x: i8, y: i8) -> KResult<i8> {
        let (r, (mo, sho), (lo, hi)) = (self.r, self.m, self.range);
        let mut v1 = i32::from(x) - self.z.0;
        let mut v2 = i32::from(y) - self.z.1;
        if v2 == 0 {
            return err("DIV by a zero-valued int8 divisor");
        }
        if v2 < 0 {
            v1 = -v1;
            v2 = -v2;
        }
        let (inv, recip_shift) = reciprocal(v2);
        let headroom = leading_sign_bits(v1);
        let unscaled = mbqm_greater_than_one(r, v1, inv, headroom);
        let total_shift = sho - recip_shift - headroom;
        if !(-31..=0).contains(&total_shift) {
            return err(format!(
                "DIV total shift {total_shift} outside -31..=0 (RoundingDivideByPOT's domain)"
            ));
        }
        Ok((self.z.2 + r.mbqm_small(unscaled, mo, total_shift)).clamp(lo, hi) as i8)
    }

    /// Every element, or the first refusal.
    pub fn run(&self, walk: &Walk, a: &[i8], b: &[i8], o: &mut [i8]) -> KResult<()> {
        let mut refused = Ok(());
        walk.zip(a, b, o, |x, y| match self.apply(x, y) {
            Ok(q) => q,
            Err(e) => {
                if refused.is_ok() {
                    refused = Err(e);
                }
                0
            }
        });
        refused
    }
}

/// DIV on int8 ([`DivI8`]).
pub fn div_i8(a: &Operand, b: &Operand, out: &Tensor, act: Act, r: Rounding) -> KResult<Value> {
    let k = DivI8::new(a.tensor, b.tensor, out, act, r)?;
    let (shape, walk) = Walk::new(&a.value.shape, &b.value.shape)?;
    let (va, vb) = (a.value.i8()?, b.value.i8()?);
    walk.fits(va.len(), vb.len())?;
    let mut o = vec![0i8; walk.len[2]];
    k.run(&walk, va, vb, &mut o)?;
    Ok(Value {
        shape,
        data: Data::I8(o),
    })
}

/// SQRT on int8 (`SqrtEvalQuantized<int8_t>`): dequantize in float, `sqrt`,
/// divide by the output scale and truncate toward zero.
pub fn sqrt_i8(x: &Operand, out: &Tensor) -> KResult<Value> {
    let (si, zi) = q1(x.tensor)?;
    let (so, zo) = q1(out)?;
    let mut data = Vec::with_capacity(x.value.len());
    for &q in x.value.i8()? {
        let d = si * (i32::from(q) - zi) as f32;
        if d < 0.0 {
            return err("SQRT of a negative int8 value");
        }
        let o = (d.sqrt() / so) as i32 + zo;
        data.push(o.clamp(-128, 127) as i8);
    }
    Ok(Value {
        shape: x.value.shape.clone(),
        data: Data::I8(data),
    })
}

/// RSQRT on int8 (`RsqrtEvalQuantizedInt8`): `1/sqrt(q - zp)` by
/// Newton-Raphson, then `1 / (sqrt(s_in) · s_out)`; a zero input is 127.
pub fn rsqrt_i8(x: &Operand, out: &Tensor, r: Rounding) -> KResult<Value> {
    const SHIFT: i32 = 20;
    let (si, zi) = q1(x.tensor)?;
    let (so, zo) = q1(out)?;
    // `1. / (std::sqrt(float) * float)`: the product is a float.
    let (m, s) = quantize_multiplier(1.0 / f64::from(si.sqrt() * so));
    let v = x.value.i8()?;
    if v.iter().any(|&q| i32::from(q) < zi) {
        return err("RSQRT of a negative int8 value");
    }
    let data = v
        .iter()
        .map(|&q| {
            let value = i32::from(q) - zi;
            if value == 0 {
                return 127;
            }
            let (inv, inv_shift) = inv_sqrt_multiplier(value);
            let d = r.mbqm(1, inv, inv_shift + SHIFT);
            (r.mbqm(d, m, s - SHIFT) + zo).clamp(-128, 127) as i8
        })
        .collect();
    Ok(Value {
        shape: x.value.shape.clone(),
        data: Data::I8(data),
    })
}

/// LOGISTIC on int8: the 256-entry table `LUTPopulate<int8_t>` builds in
/// float (`s·(q - zp)`, `1 / (1 + exp(-v))`, `round(v · (1/s_out)) + zp`),
/// then a lookup. The output scale must be 1/256, as LiteRT requires.
pub fn logistic_i8(x: &Operand, out: &Tensor) -> KResult<Value> {
    let (si, zi) = q1(x.tensor)?;
    let (so, zo) = q1(out)?;
    if f64::from(so) != 1.0 / 256.0 {
        return err(format!("LOGISTIC int8 output scale {so} is not 1/256"));
    }
    let inverse = 1.0 / so;
    let table: Vec<i8> = (-128i32..=127)
        .map(|q| {
            let d = si * (q - zi) as f32;
            let t = 1.0 / (1.0 + (-d).exp());
            let o = ((t * inverse).round() + zo as f32) as i32;
            o.clamp(-128, 127) as i8
        })
        .collect();
    Ok(Value {
        shape: x.value.shape.clone(),
        data: Data::I8(
            x.value
                .i8()?
                .iter()
                .map(|&q| table[(i32::from(q) + 128) as usize])
                .collect(),
        ),
    })
}

#[cfg(test)]
mod tests {
    //! Hand-computed values and the reference helpers' known fixed points.
    //! Whole-graph certification against LiteRT: `tests/blendshape_int8.rs`.
    use super::*;
    use crate::model::{DType, Quant};

    fn qt(scale: f32, zp: i64, shape: &[i32]) -> Tensor {
        Tensor {
            name: String::new(),
            shape: shape.to_vec(),
            dtype: DType::I8,
            buffer: 0,
            quant: Some(Quant {
                scale: vec![scale],
                zero_point: vec![zp],
                dim: 0,
            }),
        }
    }
    fn i8v(shape: &[usize], v: &[i8]) -> Value {
        Value {
            shape: shape.to_vec(),
            data: Data::I8(v.to_vec()),
        }
    }
    fn op<'a>(v: &'a Value, t: &'a Tensor) -> Operand<'a> {
        Operand {
            value: v,
            tensor: t,
        }
    }
    const R: Rounding = Rounding::Double;

    #[test]
    fn reciprocal_and_inv_sqrt_hit_their_fixed_points() {
        // 1/(1+x) at x = 0.5 is 2/3 in Q0.31.
        let y = one_over_one_plus_x(1 << 30);
        assert!(
            (f64::from(y) / 2f64.powi(31) - 2.0 / 3.0).abs() < 1e-8,
            "{y}"
        );
        // GetReciprocal(3): 3 = 0.75 * 2^2, so 1/3 = (2/3) * 2^-1 ... reported as
        // Q0.31 of 1/(0.75*2)= 2/3 with num_bits_over_unit 1.
        let (inv, bits) = reciprocal(3);
        assert_eq!(bits, 1);
        assert!((f64::from(inv) / 2f64.powi(31) - 2.0 / 3.0).abs() < 1e-8);
        // inv_sqrt(4) * 2^-(shift) is 1/2.
        for v in [4, 9, 100, 12345] {
            let (m, s) = inv_sqrt_multiplier(v);
            let got = f64::from(m) / 2f64.powi(31) * 2f64.powi(s);
            assert!((got - 1.0 / f64::from(v).sqrt()).abs() < 1e-7, "{v}: {got}");
        }
        assert_eq!(inv_sqrt_multiplier(1), (i32::MAX, 0));
        assert_eq!(leading_sign_bits(0), 31);
        assert_eq!(leading_sign_bits(-1), 31);
        assert_eq!(leading_sign_bits(i32::MIN), 0);
        assert_eq!(leading_sign_bits(1), 30);
    }

    #[test]
    fn mean_folds_one_over_n_and_sum_reads_codes_signed() {
        let t = qt(0.5, 0, &[1, 4]);
        let x = i8v(&[1, 4], &[2, 4, 6, -8]);
        let axes = Value {
            shape: vec![1],
            data: Data::I32(vec![1]),
        };
        let m = reduce_i8(&op(&x, &t), &axes, false, &t, Builtin::Mean, R).unwrap();
        assert_eq!(
            (m.shape.clone(), m.i8().unwrap().to_vec()),
            (vec![1], vec![1])
        );
        // SUM reads -8 as -8: 2 + 4 + 6 - 8 = 4. The BUILTIN_REF reading
        // (byte 248) would give 260, clamped to byte 255 = -1.
        let s = reduce_i8(&op(&x, &t), &axes, true, &t, Builtin::Sum, R).unwrap();
        assert_eq!(
            (s.shape.clone(), s.i8().unwrap().to_vec()),
            (vec![1, 1], vec![4])
        );
        // The zero point enters as -zp * scale * n: zp 10, scale 1, n 4.
        let tz = qt(0.5, 10, &[1, 4]);
        let s = reduce_i8(&op(&x, &tz), &axes, false, &t, Builtin::Sum, R).unwrap();
        assert_eq!(s.i8().unwrap(), &[-36]);
        // And the int8 clamp, not a byte clamp.
        let big = i8v(&[1, 4], &[100, 100, 100, -10]);
        let s = reduce_i8(&op(&big, &t), &axes, false, &t, Builtin::Sum, R).unwrap();
        assert_eq!(s.i8().unwrap(), &[127]);
    }

    #[test]
    fn squared_difference_and_div_match_the_real_arithmetic() {
        let t = qt(0.25, 0, &[4]);
        let a = i8v(&[4], &[8, -8, 4, 0]);
        let b = i8v(&[4], &[4, 4, 4, 4]);
        // (2 - 1)^2 = 1, (-2 - 1)^2 = 9, 0, (0 - 1)^2 = 1 at scale 0.25: 4, 36, 0, 4.
        let d = squared_difference_i8(&op(&a, &t), &op(&b, &t), &t, R).unwrap();
        assert_eq!(d.i8().unwrap(), &[4, 36, 0, 4]);
        // 2 / 1 = 2, -2 / 1 = -2, 1, 0 at scale 0.25: 8, -8, 4, 0.
        let q = div_i8(&op(&a, &t), &op(&b, &t), &t, Act::None, R).unwrap();
        assert_eq!(q.i8().unwrap(), &[8, -8, 4, 0]);
        let neg = i8v(&[4], &[-4; 4]);
        let q = div_i8(&op(&a, &t), &op(&neg, &t), &t, Act::None, R).unwrap();
        assert_eq!(q.i8().unwrap(), &[-8, 8, -4, 0]);
        let zero = i8v(&[4], &[0; 4]);
        assert!(div_i8(&op(&a, &t), &op(&zero, &t), &t, Act::None, R).is_err());
    }

    #[test]
    fn sqrt_rsqrt_logistic_on_exact_points() {
        let ti = qt(0.25, -128, &[3]);
        let to = qt(0.125, -128, &[3]);
        // codes -128, -124, -92 are 0, 1, 9; sqrt is 0, 1, 3 = codes -128, -120, -104.
        let x = i8v(&[3], &[-128, -124, -92]);
        assert_eq!(
            sqrt_i8(&op(&x, &ti), &to).unwrap().i8().unwrap(),
            &[-128, -120, -104]
        );
        // rsqrt: 0 is 127; 1/1 = 1 = code -120; 1/3 = 0.333 = 2.67 steps → -125.
        let r = rsqrt_i8(&op(&x, &ti), &to, R).unwrap();
        assert_eq!(r.i8().unwrap(), &[127, -120, -125]);
        let below = i8v(&[1], &[-127]);
        let tz = qt(0.25, -126, &[1]);
        assert!(rsqrt_i8(&op(&below, &tz), &to, R).is_err());
        assert!(sqrt_i8(&op(&below, &tz), &to).is_err());
        // logistic(0) = 0.5 = 128/256 → code 0 at zero point -128.
        let tl = qt(0.1, 0, &[3]);
        let lo = qt(1.0 / 256.0, -128, &[3]);
        let y = logistic_i8(&op(&i8v(&[3], &[0, 127, -128]), &tl), &lo).unwrap();
        assert_eq!(y.i8().unwrap(), &[0, 127, -128]);
        assert!(
            logistic_i8(&op(&x, &tl), &to).is_err(),
            "output scale other than 1/256"
        );
    }
}
