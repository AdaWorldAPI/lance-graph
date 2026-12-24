//! Resident Codec9 activations: an int8 tensor held, between operators, as
//! canonical DR512 lanes (`ndarray::hpc::codec9`) instead of int8 codes.
//!
//! Lane `i` holds `v = q[i] − zp`, the code minus its tensor's zero point,
//! which always lies in −255..=255. The storage is the layout
//! `Codec9Runtime::encode_touched_batch` writes: one magnitude byte per lane
//! and one presence/polarity bit per lane, 64 lanes per `u64`. Every lane is
//! written through [`EpiLane9`], so the touched zero is `+0` (`P=1, M=0`) and
//! the never-touched sentinel (`P=0, M=0`) never appears in a computed
//! tensor; it appears only for window taps that do not exist (padding), where
//! [`max_pm`] ignores it.
//!
//! The tensor's scale is not stored here: it stays in the TFLite tensor
//! metadata, and `Codec9Runtime::new(scale).decode` of a lane is exactly
//! DEQUANTIZE's `scale · (q − zp)`.
//!
//! The kernels below keep the TFLite reference contract (scale, zero point,
//! saturation, rounding) and differ from `kernels` only in representation:
//! requantization writes Codec9 lanes directly, and a consumer reads them
//! without converting back to int8.

use ndarray::hpc::abakus::pm::{max_pm, Pm};
use ndarray::hpc::codec8::TiesEven;
use ndarray::hpc::codec9::{Codec9Runtime, EpiLane9};
use ndarray::simd::{I32x16, I8x64, U8x64};

pub use crate::kernels::average_code;
use crate::kernels::{act_range, affine_code, bias_i32, q1};
use crate::kernels::{ConvI8, FcI8, Operand, Pool, Rounding};
use crate::model::{DType, Options, Tensor};
use crate::value::{err, Data, KResult, KernelError, Value};

/// An int8 tensor's values as canonical Codec9 lanes, `v = q − zp`.
#[derive(Debug, Clone, PartialEq)]
pub struct Resident9 {
    mag: Vec<u8>,
    pos: Vec<u64>,
    /// The zero point the lanes are relative to.
    pub zp: i32,
}

/// The canonical lane for a touched value `v`.
fn lane_of(v: i32) -> EpiLane9 {
    debug_assert!((-255..=255).contains(&v), "value {v} outside Codec9");
    let code = v.unsigned_abs() as u16 | u16::from(v >= 0) << 8;
    EpiLane9::from_codeword(code).expect("a value in -255..=255 is a codeword")
}

/// Codec9 lanes read in place: one magnitude byte per lane, one
/// presence/polarity bit per lane, and the zero point they are relative to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lanes<'a> {
    mag: &'a [u8],
    pos: &'a [u64],
    pub zp: i32,
}

/// Codec9 lanes written in place, into storage the caller owns.
///
/// Every lane is unwritten until [`Self::set`]: what the storage held before
/// is another tensor's, and says nothing about this one.
#[derive(Debug)]
pub struct LanesMut<'a> {
    mag: &'a mut [u8],
    pos: &'a mut [u64],
    pub zp: i32,
}

impl<'a> LanesMut<'a> {
    /// Lanes over `mag` and its presence plane. The bits of the plane past the
    /// last lane are cleared; they belong to no lane.
    ///
    /// # Panics
    /// If `pos` is not one bit per lane in whole words.
    #[must_use]
    pub fn new(mag: &'a mut [u8], pos: &'a mut [u64], zp: i32) -> Self {
        assert_eq!(pos.len(), mag.len().div_ceil(64), "presence plane length");
        if let (tail @ 1.., Some(last)) = (mag.len() % 64, pos.last_mut()) {
            *last &= (1 << tail) - 1;
        }
        Self { mag, pos, zp }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mag.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mag.is_empty()
    }

    /// Write lane `i` as the touched value `v`.
    pub fn set(&mut self, i: usize, v: i32) {
        let lane = lane_of(v);
        self.mag[i] = lane.magnitude();
        self.polarity(i, lane.presence());
    }

    /// Copy lane `from` of `x` into lane `i`.
    pub fn copy(&mut self, i: usize, x: &Lanes, from: usize) {
        self.mag[i] = x.mag[from];
        self.polarity(i, x.pos[from / 64] >> (from % 64) & 1 == 1);
    }

    fn polarity(&mut self, i: usize, set: bool) {
        let bit = 1u64 << (i % 64);
        if set {
            self.pos[i / 64] |= bit;
        } else {
            self.pos[i / 64] &= !bit;
        }
    }

    /// Encode int8 codes: lane `i` is `q[i] − zp` (a representation transition).
    pub fn encode(&mut self, q: &[i8]) {
        assert_eq!(q.len(), self.len(), "one code per lane");
        for (i, &c) in q.iter().enumerate() {
            self.set(i, i32::from(c) - self.zp);
        }
    }
}

impl<'a> Lanes<'a> {
    /// Lanes over `mag` and its presence plane.
    ///
    /// # Panics
    /// If `pos` is not one bit per lane in whole words.
    #[must_use]
    pub fn new(mag: &'a [u8], pos: &'a [u64], zp: i32) -> Self {
        assert_eq!(pos.len(), mag.len().div_ceil(64), "presence plane length");
        Self { mag, pos, zp }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mag.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mag.is_empty()
    }

    /// The int8 codes `v + zp` (a representation transition).
    pub fn decode(&self, out: &mut [i8]) {
        assert_eq!(out.len(), self.len(), "one code per lane");
        for (i, o) in out.iter_mut().enumerate() {
            *o = (self.value(i).expect("a computed lane is touched") + self.zp) as i8;
        }
    }

    /// Lane `i` as its canonical codeword.
    #[must_use]
    pub fn lane(&self, i: usize) -> EpiLane9 {
        let p = self.pos[i / 64] >> (i % 64) & 1;
        EpiLane9::from_codeword(u16::from(self.mag[i]) | (p as u16) << 8)
            .expect("a byte and a bit are a codeword")
    }

    /// Lane `i`'s value, `None` only for a never-touched lane.
    #[must_use]
    pub fn value(&self, i: usize) -> Option<i32> {
        self.lane(i).value().map(i32::from)
    }

    /// The 64 presence bits starting at lane `at`.
    fn plane(&self, at: usize) -> u64 {
        let (w, b) = (at / 64, at % 64);
        let lo = self.pos.get(w).copied().unwrap_or(0) >> b;
        if b == 0 {
            lo
        } else {
            lo | self.pos.get(w + 1).copied().unwrap_or(0) << (64 - b)
        }
    }

    /// Lanes `at..at + n` (`n <= 64`) as one [`Pm`]; lanes past `n` are never
    /// touched.
    #[must_use]
    pub fn pm(&self, at: usize, n: usize) -> Pm {
        debug_assert!(n <= 64 && at + n <= self.len());
        let keep = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mag = if n == 64 {
            U8x64::from_slice(&self.mag[at..at + 64])
        } else {
            let mut b = [0u8; 64];
            b[..n].copy_from_slice(&self.mag[at..at + n]);
            U8x64::from_slice(&b)
        };
        Pm {
            mag,
            pos: self.plane(at) & keep,
        }
    }

    /// `Σ v[at + i] · w[i]` over `i < w.len()`, exact in `i32`: the SM9 pair,
    /// `dot4_u8_i8_add_masked` on the positive lanes minus the same call on
    /// the rest. A `+0` or never-touched lane has magnitude 0 and adds nothing.
    #[must_use]
    pub fn dot(&self, at: usize, w: &[i8]) -> i32 {
        let mut pos = I32x16::splat(0);
        let mut neg = I32x16::splat(0);
        let mut i = 0;
        while i < w.len() {
            let n = (w.len() - i).min(64);
            let x = self.pm(at + i, n);
            let ww = if n == 64 {
                I8x64::from_slice(&w[i..i + 64])
            } else {
                let mut b = [0i8; 64];
                b[..n].copy_from_slice(&w[i..i + n]);
                I8x64::from_slice(&b)
            };
            pos = pos.dot4_u8_i8_add_masked(x.mag, x.pos, ww);
            neg = neg.dot4_u8_i8_add_masked(x.mag, !x.pos, ww);
            i += 64;
        }
        pos.reduce_sum().wrapping_sub(neg.reduce_sum())
    }
}

impl Resident9 {
    /// `n` never-touched lanes, to be written with [`Self::set`].
    #[must_use]
    pub fn untouched(n: usize, zp: i32) -> Self {
        Self {
            mag: vec![0; n],
            pos: vec![0; n.div_ceil(64)],
            zp,
        }
    }

    /// The lanes, read in place.
    #[must_use]
    pub fn lanes(&self) -> Lanes<'_> {
        Lanes::new(&self.mag, &self.pos, self.zp)
    }

    /// The lanes, written in place.
    pub fn lanes_mut(&mut self) -> LanesMut<'_> {
        LanesMut::new(&mut self.mag, &mut self.pos, self.zp)
    }

    /// Encode int8 codes: lane `i` is `q[i] − zp` (a representation transition).
    #[must_use]
    pub fn from_codes(q: &[i8], zp: i32) -> Self {
        let mut r = Self::untouched(q.len(), zp);
        r.lanes_mut().encode(q);
        r
    }

    /// The int8 codes `v + zp` (a representation transition).
    #[must_use]
    pub fn to_codes(&self) -> Vec<i8> {
        let mut q = vec![0; self.len()];
        self.lanes().decode(&mut q);
        q
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mag.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mag.is_empty()
    }

    /// Bytes held: magnitudes plus the presence plane.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.mag.len() + 8 * self.pos.len()
    }

    /// The magnitude lane and presence plane, read in place.
    #[must_use]
    pub fn planes(&self) -> (&[u8], &[u64]) {
        (&self.mag, &self.pos)
    }

    /// Write lane `i` as the touched value `v`.
    pub fn set(&mut self, i: usize, v: i32) {
        self.lanes_mut().set(i, v);
    }

    /// Lane `i` as its canonical codeword.
    #[must_use]
    pub fn lane(&self, i: usize) -> EpiLane9 {
        self.lanes().lane(i)
    }

    /// Lane `i`'s value, `None` only for a never-touched lane.
    #[must_use]
    pub fn value(&self, i: usize) -> Option<i32> {
        self.lanes().value(i)
    }

    /// Lanes `at..at + n` (`n <= 64`) as one [`Pm`]; see [`Lanes::pm`].
    #[must_use]
    pub fn pm(&self, at: usize, n: usize) -> Pm {
        self.lanes().pm(at, n)
    }

    /// `Σ v[at + i] · w[i]`; see [`Lanes::dot`].
    #[must_use]
    pub fn dot(&self, at: usize, w: &[i8]) -> i32 {
        self.lanes().dot(at, w)
    }

    /// Lanes gathered by index (data movement: TRANSPOSE and friends).
    #[must_use]
    pub fn take(&self, idx: &[usize]) -> Self {
        let mut r = Self::untouched(idx.len(), self.zp);
        let mut o = r.lanes_mut();
        for (i, &from) in idx.iter().enumerate() {
            o.copy(i, &self.lanes(), from);
        }
        r
    }
}

/// What resident execution converted, per run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Transitions {
    /// int8 codes encoded into Codec9 lanes.
    pub encodes: usize,
    /// Codec9 lanes decoded back into int8 codes.
    pub decodes: usize,
}

impl Transitions {
    #[must_use]
    pub fn total(&self) -> usize {
        self.encodes + self.decodes
    }
}

/// An operand as resident lanes: borrowed when it already is, encoded (one
/// transition) when it holds int8 codes.
fn lanes<'a>(x: &'a Operand, t: &mut Transitions) -> KResult<std::borrow::Cow<'a, Resident9>> {
    match &x.value.data {
        Data::C9(r) => Ok(std::borrow::Cow::Borrowed(r)),
        Data::I8(q) => {
            t.encodes += 1;
            Ok(std::borrow::Cow::Owned(Resident9::from_codes(
                q,
                q1(x.tensor)?.1,
            )))
        }
        _ => err(format!(
            "expected int8 or Codec9, got {:?}",
            x.value.dtype()
        )),
    }
}

fn resident(shape: Vec<usize>, r: Resident9) -> Value {
    Value {
        shape,
        data: Data::C9(r),
    }
}

/// CONV_2D int8 per-channel on lanes. Same contract as [`ConvI8::run`]:
/// out-of-image taps are skipped; the accumulator is requantized by
/// `MultiplyByQuantizedMultiplier`, offset by the output zero point and clamped
/// to the activation range in code space, then written as the lane `q − zp_out`.
pub(crate) fn conv_lanes(k: &ConvI8, x: Lanes, fv: &[i8], bias: Option<&[i32]>, o: &mut LanesMut) {
    let (oh, ow, co, ci) = (k.y.out, k.x.out, k.co, k.ci);
    let (h, w, fh, fw) = (k.y.input, k.x.input, k.y.filter, k.x.filter);
    for b in 0..k.n {
        for oy in 0..oh {
            let (iy, ky0, ky1) = k.y.window(oy);
            for ox in 0..ow {
                let (ix, kx0, kx1) = k.x.window(ox);
                for c in 0..co {
                    let mut acc = 0i32;
                    for ky in ky0..ky1 {
                        let ib = ((b * h + iy + ky - ky0) * w + ix) * ci;
                        let fb = ((c * fh + ky) * fw + kx0) * ci;
                        acc += x.dot(ib, &fv[fb..fb + (kx1 - kx0) * ci]);
                    }
                    acc += bias.map_or(0, |b| b[c]);
                    o.set(((b * oh + oy) * ow + ox) * co + c, k.code(acc, c) - k.zo);
                }
            }
        }
    }
}

/// CONV_2D int8 per-channel, input and output resident ([`conv_lanes`]).
pub fn conv2d(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
    t: &mut Transitions,
) -> KResult<Value> {
    let (xs, fs) = (&x.value.shape[..], &f.value.shape[..]);
    let k = ConvI8::new((xs, x.tensor), (fs, f.tensor), out, opt, r)?;
    let bias = bias_i32(bias, k.co)?;
    let xc = lanes(x, t)?;
    let shape = k.shape().to_vec();
    let mut o = Resident9::untouched(shape.iter().product(), k.zo);
    conv_lanes(&k, xc.lanes(), f.value.i8()?, bias, &mut o.lanes_mut());
    Ok(resident(shape, o))
}

/// FULLY_CONNECTED int8 per-channel on lanes; the contract of [`FcI8::run`].
pub(crate) fn fc_lanes(k: &FcI8, x: Lanes, fv: &[i8], bias: Option<&[i32]>, o: &mut LanesMut) {
    for b in 0..k.batches {
        for u in 0..k.units {
            let acc = x.dot(b * k.k, &fv[u * k.k..(u + 1) * k.k]) + bias.map_or(0, |b| b[u]);
            o.set(b * k.units + u, k.code(acc, u) - k.zo);
        }
    }
}

/// FULLY_CONNECTED int8 per-channel, input and output resident ([`fc_lanes`]).
pub fn fully_connected(
    x: &Operand,
    f: &Operand,
    bias: Option<&Operand>,
    out: &Tensor,
    opt: &Options,
    r: Rounding,
    t: &mut Transitions,
) -> KResult<Value> {
    let (xs, fs) = (&x.value.shape[..], &f.value.shape[..]);
    let (k, shape) = FcI8::new((xs, x.tensor), (fs, f.tensor), out, opt, r)?;
    let bias = bias_i32(bias, k.units)?;
    let xc = lanes(x, t)?;
    let mut o = Resident9::untouched(k.batches * k.units, k.zo);
    fc_lanes(&k, xc.lanes(), f.value.i8()?, bias, &mut o.lanes_mut());
    Ok(resident(shape, o))
}

/// MAX_POOL_2D / AVERAGE_POOL_2D on lanes; `range` is the activation range in
/// code space.
///
/// Max folds [`max_pm`] over the window's taps, 64 channels at a time; a tap
/// outside the image is a never-touched lane, which `max_pm` ignores, while a
/// touched `+0` competes as a value. Average sums the lanes exactly, moves the
/// sum back to code space (`Σv + count·zp`) and rounds there, as the reference
/// does; rounding the centred sum instead differs whenever `zp ≠ 0`.
pub(crate) fn pool_lanes(k: &Pool, (lo, hi): (i32, i32), x: Lanes, o: &mut LanesMut) {
    let (c, w, zi, zo) = (k.c, k.x.input, x.zp, o.zp);
    k.windows(|pixel, first, rows, cols| {
        let count = (rows * cols) as i32;
        for ch in (0..c).step_by(64) {
            let n = (c - ch).min(64);
            let mut best = Pm::untouched();
            let mut sums = [0i32; 64];
            for ky in 0..rows {
                for kx in 0..cols {
                    let at = (first + ky * w + kx) * c + ch;
                    if k.max {
                        best = max_pm(best, x.pm(at, n));
                    } else {
                        for (k, s) in sums[..n].iter_mut().enumerate() {
                            *s += x.value(at + k).expect("touched");
                        }
                    }
                }
            }
            let mags = best.mag.to_array();
            for i in 0..n {
                let q = if k.max {
                    let p = best.pos >> i & 1 == 1;
                    let m = i32::from(mags[i]);
                    debug_assert!(p || m != 0, "a window with a tap yields a value");
                    (if p { m } else { -m }) + zi
                } else {
                    average_code(sums[i] + count * zi, count)
                };
                o.set(pixel * c + ch + i, q.clamp(lo, hi) - zo);
            }
        }
    });
}

/// MAX_POOL_2D / AVERAGE_POOL_2D, input and output resident ([`pool_lanes`]).
pub fn pool(
    x: &Operand,
    out: &Tensor,
    opt: &Options,
    max: bool,
    t: &mut Transitions,
) -> KResult<Value> {
    let k = Pool::new(&x.value.shape, opt, max)?;
    let range = act_range(k.act, out, -128, 127)?;
    let xc = lanes(x, t)?;
    let shape = k.shape().to_vec();
    let mut o = Resident9::untouched(shape.iter().product(), q1(out)?.1);
    pool_lanes(&k, range, xc.lanes(), &mut o.lanes_mut());
    Ok(resident(shape, o))
}

/// QUANTIZE into or out of resident lanes.
///
/// - f32 → int8: `AffineQuantize` (`round(f / scale)` in double, ties away,
///   plus the zero point, clamped), written as the lane `q − zp`.
/// - resident → int8/uint8: the requantization reads `q − zp_in`, which is
///   the lane value itself, so nothing is decoded.
pub fn quantize(x: &Operand, out: &Tensor, r: Rounding) -> KResult<Value> {
    let (os, ozp) = q1(out)?;
    let (lo, hi) = match out.dtype {
        DType::I8 => (-128, 127),
        DType::U8 => (0, 255),
        d => return err(format!("QUANTIZE to {d:?}")),
    };
    let shape = x.value.shape.clone();
    match (&x.value.data, out.dtype) {
        (Data::F32(v), DType::I8) => {
            let mut o = Resident9::untouched(v.len(), ozp);
            for (i, &f) in v.iter().enumerate() {
                o.set(i, affine_code(f, os, ozp, (lo, hi)) - ozp);
            }
            Ok(resident(shape, o))
        }
        (Data::C9(c9), _) => {
            let (is, _) = q1(x.tensor)?;
            let (m, s) = ndarray::simd::quantize_multiplier(f64::from(is) / f64::from(os));
            let codes = (0..c9.len())
                .map(|i| (r.mbqm(c9.value(i).expect("touched"), m, s) + ozp).clamp(lo, hi));
            let data = if out.dtype == DType::U8 {
                Data::U8(codes.map(|c| c as u8).collect())
            } else {
                let mut o = Resident9::untouched(c9.len(), ozp);
                for (i, q) in codes.enumerate() {
                    o.set(i, q - ozp);
                }
                Data::C9(o)
            };
            Ok(Value { shape, data })
        }
        _ => err("resident QUANTIZE takes f32 or resident lanes"),
    }
}

/// DEQUANTIZE from resident lanes: `Codec9Runtime::decode_batch` with the
/// tensor's scale, which is `scale · (q − zp)` with one rounding, the value
/// the reference forms in double and rounds to f32 once (the product of an
/// f32 and a 9-bit integer is exact in double).
pub fn dequantize(x: &Operand) -> KResult<Value> {
    let Data::C9(c9) = &x.value.data else {
        return err("resident DEQUANTIZE takes resident lanes");
    };
    let (s, _) = q1(x.tensor)?;
    let codec =
        Codec9Runtime::<TiesEven>::new(s).map_err(|e| KernelError(format!("scale {s}: {e:?}")))?;
    let mut out = vec![0f32; c9.len()];
    codec
        .decode_batch(&c9.mag, &c9.pos, &mut out)
        .map_err(|e| KernelError(format!("{e:?}")))?;
    Ok(Value {
        shape: x.value.shape.clone(),
        data: Data::F32(out),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::hpc::codec9::Codec9Runtime;

    /// The scalar reference sum, `Σ w[i] · (q[at + i] − zp)`.
    fn reference(q: &[i8], zp: i32, at: usize, w: &[i8]) -> i32 {
        w.iter()
            .enumerate()
            .map(|(i, &wi)| i32::from(wi) * (i32::from(q[at + i]) - zp))
            .sum()
    }

    /// Polarity: every (code, zero point) pair encodes to exactly the lane the
    /// canonical encoder writes for `q − zp`, `+0` included, and decodes back.
    #[test]
    fn every_code_encodes_to_the_canonical_lane_and_back() {
        let codec = Codec9Runtime::<TiesEven>::new(1.0).unwrap();
        let q: Vec<i8> = (-128..=127).map(|v| v as i8).collect();
        let mut plus_zero = 0;
        for zp in -128..=127 {
            let r = Resident9::from_codes(&q, zp);
            for (i, &c) in q.iter().enumerate() {
                let want = codec.encode_touched((i32::from(c) - zp) as f32).unwrap();
                assert_eq!(r.lane(i), want, "code {c} zp {zp}");
                assert!(!r.lane(i).never_touched());
                plus_zero += usize::from(want.codeword() == 0x100);
            }
            assert_eq!(r.to_codes(), q, "zp {zp}");
        }
        assert_eq!(plus_zero, 256, "one +0 per zero point");
    }

    /// Lanes written over another tensor's: every lane is the new one, and no
    /// bit of the old presence plane is left, the unused ones included.
    #[test]
    fn lanes_written_over_old_storage_keep_nothing_of_it() {
        let q: Vec<i8> = (0..70).map(|v| (v * 3 - 100) as i8).collect();
        let want = Resident9::from_codes(&q, -7);
        for old in [0u8, 0xFF] {
            let (mut mag, mut pos) = ([old; 70], [u64::from_ne_bytes([old; 8]); 2]);
            LanesMut::new(&mut mag, &mut pos, -7).encode(&q);
            assert_eq!((&mag[..], &pos[..]), want.planes());
        }
    }

    #[test]
    fn dot_equals_the_reference_on_every_code_pair() {
        let q: Vec<i8> = (-128..=127).map(|v| v as i8).collect();
        for zp in -128..=127 {
            let r = Resident9::from_codes(&q, zp);
            for w in [-128i8, -1, 1, 127] {
                let wv = vec![w; q.len()];
                assert_eq!(r.dot(0, &wv), reference(&q, zp, 0, &wv), "zp {zp} w {w}");
            }
        }
    }

    #[test]
    fn dot_handles_offsets_and_tails() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let q: Vec<i8> = (0..512).map(|_| next() as i8).collect();
        let w: Vec<i8> = (0..300).map(|_| next() as i8).collect();
        let r = Resident9::from_codes(&q, -37);
        let mut checked = 0;
        for at in [0usize, 1, 7, 63, 64, 65, 100, 200] {
            for len in 0..=(512 - at).min(300) {
                assert_eq!(
                    r.dot(at, &w[..len]),
                    reference(&q, -37, at, &w[..len]),
                    "at {at} len {len}"
                );
                checked += 1;
            }
        }
        assert!(checked > 2000);
    }

    /// Rounding: the reference averages codes and rounds half away from zero
    /// in code space. With zp = 1 and codes [0, 1] the code sum is 1, so the
    /// average is (1 + 1) / 2 = 1. Rounding the centred sum (−1, ties away to
    /// −1) and adding zp back gives 0.
    #[test]
    fn average_rounds_in_code_space_not_centred_space() {
        let (zp, codes) = (1, [0i32, 1]);
        let centred: i32 = codes.iter().map(|c| c - zp).sum();
        let count = codes.len() as i32;
        assert_eq!(average_code(centred + count * zp, count), 1, "code space");
        assert_eq!(
            average_code(centred, count) + zp,
            0,
            "centred space differs"
        );
        // Over every pair of codes and zero point, code-space rounding equals
        // the direct reference formula on codes.
        for zp in [-128, -102, -1, 0, 1, 127] {
            for a in -128..=127 {
                for b in [-128, -1, 0, 1, 127] {
                    let sum = a + b;
                    let direct = average_code(sum, 2);
                    let via = average_code((a - zp) + (b - zp) + 2 * zp, 2);
                    assert_eq!(via, direct, "zp {zp} codes {a} {b}");
                }
            }
        }
    }
}
