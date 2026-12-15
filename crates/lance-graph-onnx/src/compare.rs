//! Comparison lane in the Codec9 / DR512 code space (D-NAM-SHARED-1).
//!
//! Values are compared as sign-magnitude codes, never as a float cosine: each
//! value `v` becomes the lane `q = clamp(round_ties_even(v / scale), -255, 255)`,
//! stored as the canonical DR512 pair (one magnitude byte `M = |q|`, one
//! presence/polarity bit `P`): `P=1,M=0` is a valid `+0`, `P=1,M>0` positive,
//! `P=0,M>0` negative, and `P=0,M=0` is *never touched* (a NaN input, kept as
//! such). An odd table is then applied to the magnitudes with
//! `ndarray::simd::lut9`, which preserves the never-touched state and turns a
//! nonzero that rounds to zero into a valid `+0`. The agreement statistics are
//! read from the resulting codes.
//!
//! This is evaluation only. The kernels of [`crate::nn`] never go through it:
//! their arithmetic stays on the exact f64 path.
//!
//! LUT8 is not used: the code space is 9 bits (magnitude byte plus the
//! presence plane). A function that is not odd on sign-magnitude would use
//! `ndarray::simd::lut_u8` instead; the tables here are odd by construction.

use ndarray::simd::{lut9, lut_u8};

/// An odd table over the magnitude byte: `t[m] = round(255 * f(m / 255))` for
/// an increasing `f` on `[0, 1]` with `f(0) = 0`, `f(1) = 1`.
#[must_use]
pub fn odd_table(f: impl Fn(f64) -> f64) -> [u8; 256] {
    core::array::from_fn(|m| {
        if m == 0 {
            0
        } else {
            (255.0 * f(m as f64 / 255.0))
                .round_ties_even()
                .clamp(0.0, 255.0) as u8
        }
    })
}

/// `t[m] = m`: the plain sign-magnitude code space.
#[must_use]
pub fn identity_table() -> [u8; 256] {
    odd_table(|u| u)
}

/// `t[m] = round(255 * sqrt(m / 255))`: a companding table that gives small
/// magnitudes more codes (it is odd on sign-magnitude: `t(-m) = -t(m)`).
#[must_use]
pub fn sqrt_table() -> [u8; 256] {
    odd_table(f64::sqrt)
}

/// A slice of values as canonical DR512 lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct Lanes9 {
    pub mag: Vec<u8>,
    /// Bit `i % 64` of word `i / 64` is lane `i`'s presence/polarity `P`.
    pub pos: Vec<u64>,
    pub scale: f64,
}

impl Lanes9 {
    /// Encode `x` at `scale` (a lane is `round_ties_even(v / scale)` clamped to
    /// `-255..=255`; NaN is never touched).
    #[must_use]
    pub fn encode(x: &[f64], scale: f64) -> Self {
        let mut mag = vec![0u8; x.len()];
        let mut pos = vec![0u64; x.len().div_ceil(64)];
        for (i, &v) in x.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            let q = (v / scale).round_ties_even().clamp(-255.0, 255.0) as i32;
            mag[i] = q.unsigned_abs() as u8;
            if q >= 0 {
                pos[i / 64] |= 1 << (i % 64);
            }
        }
        Self { mag, pos, scale }
    }

    /// Apply an odd table with `ndarray::simd::lut9`.
    #[must_use]
    pub fn mapped(&self, table: &[u8; 256]) -> Self {
        let mut mag = vec![0u8; self.mag.len()];
        let mut pos = vec![0u64; self.pos.len()];
        lut9(&self.mag, &self.pos, table, &mut mag, &mut pos);
        Self {
            mag,
            pos,
            scale: self.scale,
        }
    }

    /// Signed code of lane `i`; `None` for a never-touched lane.
    #[must_use]
    pub fn code(&self, i: usize) -> Option<i32> {
        let p = self.pos[i / 64] >> (i % 64) & 1 == 1;
        match (p, self.mag[i]) {
            (false, 0) => None,
            (true, m) => Some(i32::from(m)),
            (false, m) => Some(-i32::from(m)),
        }
    }
}

/// Agreement of two value vectors in the code space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agreement {
    /// Lanes touched in both vectors.
    pub lanes: usize,
    /// Lanes untouched (NaN) in either vector, left out of every statistic.
    pub untouched: usize,
    /// Lanes whose signed codes are identical.
    pub equal: usize,
    /// Largest `|code_a - code_b|`.
    pub max_code_diff: u32,
    /// Pearson correlation of the signed codes (`1.0` when both are constant
    /// and equal).
    pub pearson: f64,
}

/// Compare `a` against the reference `b` in the code space: both are encoded at
/// `scale = max|b| / 255` over the **finite** values of `b`, mapped through
/// `table` with `lut9`, and read as signed codes. f32 operands widen to f64
/// exactly before the call.
///
/// An infinite value never sets the scale: it would make the scale infinite,
/// encode every finite value as `+0` and `inf / inf` as NaN, so an overflow
/// would read as perfect agreement. Against the finite scale `±inf`
/// saturates to `±255`, which a finite value only matches if it saturates too.
#[must_use]
pub fn compare9(a: &[f64], b: &[f64], table: &[u8; 256]) -> Agreement {
    assert_eq!(a.len(), b.len(), "compare9: lengths differ");
    let max = b
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f64, |m, v| m.max(v.abs()));
    // A subnormal `max` would make `max / 255` underflow (to 0, or to a
    // subnormal that loses bits): every nonzero value would then saturate and
    // different vectors would read as equal. Lift both vectors by an exact
    // power of two first; the codes are scale-invariant, so nothing else
    // changes. (Codex P2 on #2387.)
    let lift = if max > 0.0 && !(max / 255.0).is_normal() {
        2f64.powi(600)
    } else {
        1.0
    };
    let scale = if max > 0.0 { max * lift / 255.0 } else { 1.0 };
    let lifted = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| v * lift).collect() };
    let (la, lb) = if lift == 1.0 {
        (
            Lanes9::encode(a, scale).mapped(table),
            Lanes9::encode(b, scale).mapped(table),
        )
    } else {
        (
            Lanes9::encode(&lifted(a), scale).mapped(table),
            Lanes9::encode(&lifted(b), scale).mapped(table),
        )
    };
    let (mut n, mut untouched, mut equal, mut max_diff) = (0usize, 0usize, 0usize, 0u32);
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..a.len() {
        let (Some(x), Some(y)) = (la.code(i), lb.code(i)) else {
            untouched += 1;
            continue;
        };
        n += 1;
        // An infinity agrees only with the same infinity, even where a large
        // finite value saturates to the same code.
        let inf_mismatch = (a[i].is_infinite() || b[i].is_infinite()) && a[i] != b[i];
        equal += usize::from(x == y && !inf_mismatch);
        max_diff = max_diff.max(if inf_mismatch {
            x.abs_diff(y).max(1)
        } else {
            x.abs_diff(y)
        });
        let (x, y) = (f64::from(x), f64::from(y));
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    let nf = n as f64;
    let (va, vb) = (saa - sa * sa / nf, sbb - sb * sb / nf);
    let pearson = if n == 0 {
        f64::NAN
    } else if va <= 0.0 || vb <= 0.0 {
        if equal == n {
            1.0
        } else {
            0.0
        }
    } else {
        (sab - sa * sb / nf) / (va * vb).sqrt()
    };
    Agreement {
        lanes: n,
        untouched,
        equal,
        max_code_diff: max_diff,
        pearson,
    }
}

/// Exact-match rate of the 9-bit (`lut9`) and 8-bit (`lut_u8`) lookups against
/// the exact generator `g(q) = sign(q) * table[|q|]` over a population of
/// signed 9-bit codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchRates {
    pub population: usize,
    /// Codes whose `lut9` output equals the generator.
    pub lut9: usize,
    /// Codes whose `lut_u8` output equals the generator, where the code first
    /// has to fit an int8 index (`round(q * 127 / 255)`) and the output an int8
    /// (`round(g * 127 / 255)`), widened back the same way.
    pub lut8: usize,
}

/// Measure [`MatchRates`] for `table` over `codes` (each in `-255..=255`).
#[must_use]
pub fn exact_match_rates(codes: &[i32], table: &[u8; 256]) -> MatchRates {
    let generator = |q: i32| q.signum() * i32::from(table[q.unsigned_abs() as usize]);
    // lut9 on the codes as lanes.
    let mag: Vec<u8> = codes.iter().map(|&q| q.unsigned_abs() as u8).collect();
    let mut pos = vec![0u64; codes.len().div_ceil(64)];
    for (i, &q) in codes.iter().enumerate() {
        if q >= 0 {
            pos[i / 64] |= 1 << (i % 64);
        }
    }
    let l9 = Lanes9 {
        mag,
        pos,
        scale: 1.0,
    }
    .mapped(table);
    let lut9_ok = (0..codes.len())
        .filter(|&i| l9.code(i) == Some(generator(codes[i])))
        .count();
    // lut_u8 on int8 codes with an int8 table built from the same generator.
    let to8 = |q: i32| (f64::from(q) * 127.0 / 255.0).round_ties_even() as i32;
    let to9 = |v: i32| ((f64::from(v) * 255.0 / 127.0).round_ties_even() as i32).clamp(-255, 255);
    let table8: [u8; 256] =
        core::array::from_fn(|b| to8(generator(to9(i32::from(b as u8 as i8)))) as i8 as u8);
    let idx: Vec<u8> = codes.iter().map(|&q| to8(q) as i8 as u8).collect();
    let mut out = vec![0u8; idx.len()];
    lut_u8(&idx, &table8, &mut out);
    let lut8_ok = (0..codes.len())
        .filter(|&i| to9(i32::from(out[i] as i8)) == generator(codes[i]))
        .count();
    MatchRates {
        population: codes.len(),
        lut9: lut9_ok,
        lut8: lut8_ok,
    }
}

/// The signed 9-bit codes of `x` at `scale` (never-touched lanes dropped).
#[must_use]
pub fn signed_codes(x: &[f64], scale: f64) -> Vec<i32> {
    let l = Lanes9::encode(x, scale);
    (0..x.len()).filter_map(|i| l.code(i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_odd_generators_with_zero_fixed() {
        for t in [identity_table(), sqrt_table()] {
            assert_eq!(t[0], 0);
            assert_eq!(t[255], 255);
            assert!(t.windows(2).all(|w| w[0] <= w[1]), "monotone");
        }
        assert_eq!(identity_table()[77], 77);
        assert_eq!(
            sqrt_table()[64],
            (255.0 * (64.0f64 / 255.0).sqrt()).round() as u8
        );
    }

    #[test]
    fn encode_keeps_the_dr512_states() {
        let l = Lanes9::encode(&[1.0, -1.0, 0.0, -0.1, f64::NAN, 3.0], 1.0);
        assert_eq!(l.code(0), Some(1));
        assert_eq!(l.code(1), Some(-1));
        assert_eq!(l.code(2), Some(0));
        assert_eq!(l.code(3), Some(0), "-0.1 rounds to a valid +0");
        assert_eq!(l.pos[0] >> 3 & 1, 1);
        assert_eq!(l.code(4), None, "NaN is never touched");
        assert_eq!(l.code(5), Some(3));
        let m = l.mapped(&sqrt_table());
        assert_eq!(m.code(4), None, "lut9 keeps never-touched");
        assert_eq!(m.code(1), Some(-(sqrt_table()[1] as i32)), "odd");
        assert_eq!(m.code(3), Some(0));
    }

    #[test]
    fn lut9_matches_the_generator_everywhere_lut8_cannot() {
        let all: Vec<i32> = (-255..=255).collect();
        for t in [identity_table(), sqrt_table()] {
            let r = exact_match_rates(&all, &t);
            assert_eq!((r.population, r.lut9), (511, 511));
            assert!(r.lut8 < r.lut9, "an 8-bit index cannot hold a 9-bit code");
        }
    }

    #[test]
    fn identical_vectors_agree_perfectly_and_a_flip_is_visible() {
        let v: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        for t in [identity_table(), sqrt_table()] {
            let a = compare9(&v, &v, &t);
            assert_eq!((a.equal, a.lanes, a.max_code_diff), (200, 200, 0));
            assert!((a.pearson - 1.0).abs() < 1e-12);
        }
        let mut w = v.clone();
        w[10] = -w[10] - 0.9;
        let a = compare9(&w, &v, &identity_table());
        assert!(a.equal < 200 && a.max_code_diff > 0);
    }

    #[test]
    fn an_infinite_reference_never_reads_as_agreement() {
        let inf = f64::INFINITY;
        // Codex P2 on #2383: [1, 2] vs [inf, 2] reported 2/2 equal.
        let a = compare9(&[1.0, 2.0], &[inf, 2.0], &identity_table());
        assert_eq!((a.lanes, a.equal), (2, 1));
        assert!(a.max_code_diff > 0);
        // A finite value that saturates to the same code still disagrees.
        let a = compare9(&[2.0, 2.0], &[inf, 2.0], &identity_table());
        assert_eq!(a.equal, 1, "finite 2 is not +inf");
        assert!(a.max_code_diff >= 1);
        // Can stay silent: the same infinity on both sides agrees.
        let a = compare9(&[inf, 2.0, -inf], &[inf, 2.0, -inf], &sqrt_table());
        assert_eq!((a.lanes, a.equal, a.max_code_diff), (3, 3, 0));
        // An all-infinite reference keeps a finite scale.
        let a = compare9(&[1.0], &[inf], &identity_table());
        assert_eq!(a.equal, 0);
    }

    #[test]
    fn a_subnormal_reference_keeps_its_magnitudes() {
        // Codex P2 on #2387: max/255 underflowed to 0, every value saturated,
        // and swapped subnormal vectors read as equal.
        let (lo, hi) = (5e-324, 1e-323);
        for t in [identity_table(), sqrt_table()] {
            let a = compare9(&[hi, lo], &[lo, hi], &t);
            assert_eq!(a.lanes, 2);
            assert!(a.equal < 2 && a.max_code_diff > 0, "{a:?}");
            // Can stay silent: identical subnormal vectors agree.
            let a = compare9(&[hi, lo, -lo], &[hi, lo, -lo], &t);
            assert_eq!((a.equal, a.max_code_diff), (3, 0));
        }
        // The lifted codes equal the codes of the same vectors at normal scale.
        let s = 2f64.powi(600);
        let small = compare9(&[1e-310, 3e-310], &[2e-310, 3e-310], &identity_table());
        let big = compare9(
            &[1e-310 * s, 3e-310 * s],
            &[2e-310 * s, 3e-310 * s],
            &identity_table(),
        );
        assert_eq!(
            (small.equal, small.max_code_diff),
            (big.equal, big.max_code_diff)
        );
    }
}
