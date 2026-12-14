//! The f64-evaluated float operators of [`crate::nn`], re-exported under
//! [`crate::bounded`] because their result is within a stated ULP bound of the
//! correctly rounded one, not bit-identical to it.
//!
//! # Bound
//!
//! Each value is evaluated in f64 from exactly widened f32 operands and
//! narrowed to f32 **once** (round-to-nearest-even). The f64 value has a
//! relative error below `2^-51` (a few f64 operations at `2^-53`, plus
//! libm's `exp` within 1 ULP of f64). The narrowing therefore returns the
//! correctly rounded f32 except when the f64 value lies within `2^-51`
//! relative of a rounding midpoint, i.e. for about 2^-28 of inputs, and then
//! the result is the neighbouring f32: **at most 1 ULP from the correctly
//! rounded result**, always. Special values: NaN stays NaN; `rsqrt(+0)` is
//! `+inf`, `rsqrt(-0)` is `-inf`, `rsqrt(x < 0)` is NaN; `sigmoid(+-inf)` is
//! `1`/`0`; `sigmoid` underflows gradually into f32 subnormals.
//!
//! `squared_difference` differs from `(a - b)^2` in f32 (two roundings, LiteRT)
//! and from `mul(sub(a, b), sub(a, b))` of the crate root (two roundings).

use ndarray::hpc::vml::vdexp;
use ndarray::{ArrayD, ArrayViewD, Zip};

use crate::nn::broadcast_pair;
use crate::Refusal;

/// `Rsqrt` (`float`): `1 / sqrt(x)` in f64, one narrowing.
pub fn rsqrt_f32(x: &[f32], out: &mut [f32]) -> Result<(), Refusal> {
    check(x, out)?;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (1.0 / f64::from(v).sqrt()) as f32;
    }
    Ok(())
}

/// `Sigmoid` / `LOGISTIC`: `1 / (1 + exp(-x))` in f64 on
/// `ndarray::hpc::vml::vdexp`, one narrowing.
pub fn logistic_f32(x: &[f32], out: &mut [f32]) -> Result<(), Refusal> {
    check(x, out)?;
    let neg: Vec<f64> = x.iter().map(|&v| -f64::from(v)).collect();
    let mut e = vec![0f64; neg.len()];
    vdexp(
        ndarray::ArrayView1::from(&neg[..]),
        ndarray::ArrayViewMut1::from(&mut e[..]),
    );
    for (o, &e) in out.iter_mut().zip(&e) {
        *o = (1.0 / (1.0 + e)) as f32;
    }
    Ok(())
}

/// `SquaredDifference`: `(a - b)^2` in f64 over the numpy-broadcast shape, one
/// narrowing.
pub fn squared_difference_f32(
    a: ArrayViewD<'_, f32>,
    b: ArrayViewD<'_, f32>,
) -> Result<ArrayD<f32>, Refusal> {
    let (av, bv) = broadcast_pair(&a, &b)?;
    Ok(Zip::from(&av).and(&bv).map_collect(|&x, &y| {
        let d = f64::from(x) - f64::from(y);
        (d * d) as f32
    }))
}

fn check(x: &[f32], out: &[f32]) -> Result<(), Refusal> {
    if x.len() == out.len() {
        Ok(())
    } else {
        Err(Refusal::Length {
            what: "output buffer",
            expected: x.len(),
            got: out.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp(a: f32, b: f32) -> u32 {
        let k = |f: f32| {
            let u = f.to_bits() as i32;
            if u < 0 {
                i32::MIN.wrapping_sub(u)
            } else {
                u
            }
        };
        (i64::from(k(a)) - i64::from(k(b))).unsigned_abs() as u32
    }

    #[test]
    fn hand_values_and_specials() {
        let mut o = [0f32; 4];
        rsqrt_f32(&[4.0, 0.25, 0.0, -1.0], &mut o).unwrap();
        assert_eq!(o[..2], [0.5, 2.0]);
        assert_eq!(o[2], f32::INFINITY);
        assert!(o[3].is_nan());
        logistic_f32(&[0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN], &mut o).unwrap();
        assert_eq!(o[..3], [0.5, 1.0, 0.0]);
        assert!(o[3].is_nan());
        let a = ArrayViewD::from_shape(ndarray::IxDyn(&[2, 1]), &[3.0f32, 5.0]).unwrap();
        let b = ArrayViewD::from_shape(ndarray::IxDyn(&[2]), &[1.0f32, 2.0]).unwrap();
        let d = squared_difference_f32(a, b.clone()).unwrap();
        assert_eq!(d.shape(), [2, 2]);
        assert_eq!(d.iter().copied().collect::<Vec<_>>(), [4.0, 1.0, 16.0, 9.0]);
        let c = ArrayViewD::from_shape(ndarray::IxDyn(&[3]), &[1.0f32; 3]).unwrap();
        assert!(squared_difference_f32(b, c).is_err());
    }

    #[test]
    fn an_empty_operand_broadcasts_against_a_singleton() {
        // Codex P2 on #2383: [0] vs [1] took max(0, 1) = 1 and was refused.
        let e = ArrayViewD::from_shape(ndarray::IxDyn(&[0]), &[] as &[f32]).unwrap();
        let one = ArrayViewD::from_shape(ndarray::IxDyn(&[1]), &[2.0f32]).unwrap();
        let d = squared_difference_f32(e.clone(), one.clone()).unwrap();
        assert_eq!(d.shape(), [0]);
        let d = squared_difference_f32(one, e.clone()).unwrap();
        assert_eq!(d.shape(), [0]);
        // [2, 0] against [1]: the zero extent survives on its own axis.
        let e2 = ArrayViewD::from_shape(ndarray::IxDyn(&[2, 0]), &[] as &[f32]).unwrap();
        let s = ArrayViewD::from_shape(ndarray::IxDyn(&[1]), &[3.0f32]).unwrap();
        assert_eq!(squared_difference_f32(e2, s).unwrap().shape(), [2, 0]);
        // Can still refuse: [0] against [2] is not broadcastable.
        let two = ArrayViewD::from_shape(ndarray::IxDyn(&[2]), &[1.0f32; 2]).unwrap();
        assert!(squared_difference_f32(e, two).is_err());
    }

    #[test]
    fn logistic_stays_within_one_ulp_of_an_independent_formula() {
        // Independent formula: exp(x) / (1 + exp(x)) for x < 0, the other
        // branch for x >= 0, in f64.
        let xs: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.025).collect();
        let mut o = vec![0f32; xs.len()];
        logistic_f32(&xs, &mut o).unwrap();
        let mut worst = 0;
        for (&x, &g) in xs.iter().zip(&o) {
            let x = f64::from(x);
            let r = if x < 0.0 {
                x.exp() / (1.0 + x.exp())
            } else {
                1.0 / (1.0 + (-x).exp())
            };
            worst = worst.max(ulp(g, r as f32));
        }
        assert!(worst <= 1, "worst {worst} ULP");
    }

    #[test]
    fn rsqrt_is_within_one_ulp_across_magnitudes() {
        let xs: Vec<f32> = (-60..60)
            .flat_map(|e| [1.0f32, 1.37, 2.9].map(|m| m * 2f32.powi(e)))
            .collect();
        let mut o = vec![0f32; xs.len()];
        rsqrt_f32(&xs, &mut o).unwrap();
        for (&x, &g) in xs.iter().zip(&o) {
            // r^2 * x = 1 within 2 f32 ulp of relative error.
            let e = (f64::from(g) * f64::from(g) * f64::from(x) - 1.0).abs();
            assert!(e < 2f64.powi(-22), "{x}: {g} {e}");
        }
    }
}
