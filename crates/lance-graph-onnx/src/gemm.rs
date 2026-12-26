//! `Gemm` (`float`): the ONNX rules over `ndarray::simd::gemm_f32_wide`.

use ndarray::{Array2, ArrayView2, ArrayViewD};

use crate::Refusal;

/// `Gemm`: `alpha * A' * B' + beta * C`, where `'` is an optional transpose.
///
/// INLINE: the shape rules, then `ndarray::simd::gemm_f32_wide`. Products are
/// exact in f64, their sum is f64 `add_mul`, and the result is narrowed to f32
/// once. A transpose and the broadcast of `C` are strided views, so no operand
/// is copied. With `beta = 0`, `C` is not read, so a NaN in it does not reach the
/// result; ONNX Runtime does the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemm {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
}

impl Default for Gemm {
    /// The ONNX defaults: `alpha = beta = 1`, no transpose.
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
        }
    }
}

impl Gemm {
    /// The output shape `[M, N]` for `A`, `B` and `C` of these shapes, or why
    /// they are not admitted. `C` broadcasts one way only: to `[M, N]`.
    pub fn output_shape(
        &self,
        a: [usize; 2],
        b: [usize; 2],
        c: Option<&[usize]>,
    ) -> Result<[usize; 2], Refusal> {
        let turn = |[r, c]: [usize; 2], t: bool| if t { [c, r] } else { [r, c] };
        let ([m, k], [kb, n]) = (turn(a, self.trans_a), turn(b, self.trans_b));
        if k != kb {
            return Err(Refusal::InnerDimension { lhs: k, rhs: kb });
        }
        let out = [m, n];
        if let Some(c) = c {
            let fits = c.len() <= 2
                && c.iter()
                    .rev()
                    .zip(out.iter().rev())
                    .all(|(&d, &o)| d == o || d == 1);
            if !fits {
                return Err(Refusal::Broadcast {
                    lhs: c.to_vec(),
                    rhs: out.to_vec(),
                });
            }
        }
        Ok(out)
    }

    /// Evaluate. An absent `C` contributes nothing.
    pub fn eval(
        &self,
        a: ArrayView2<'_, f32>,
        b: ArrayView2<'_, f32>,
        c: Option<ArrayViewD<'_, f32>>,
    ) -> Result<Array2<f32>, Refusal> {
        let shape = self.output_shape(
            a.dim().into(),
            b.dim().into(),
            c.as_ref().map(|c| c.shape()),
        )?;
        let a = if self.trans_a { a.reversed_axes() } else { a };
        let b = if self.trans_b { b.reversed_axes() } else { b };
        let mut out = Array2::zeros(shape);
        let c = c
            .as_ref()
            .map(|c| c.broadcast(shape).expect("output_shape admitted C"));
        ndarray::simd::gemm_f32_wide(self.alpha, a, b, self.beta, c, out.view_mut());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr0, arr1, arr2};

    #[test]
    fn transposes_and_every_admitted_bias_shape() {
        let a = arr2(&[[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let b = arr2(&[[1.0f32, 0.0], [0.0, 1.0], [2.0, -1.0]]);
        let ab = arr2(&[[7.0f32, -1.0], [16.0, -1.0]]);
        for (trans_a, trans_b) in [(false, false), (true, false), (false, true), (true, true)] {
            let g = Gemm {
                trans_a,
                trans_b,
                ..Gemm::default()
            };
            let a = if trans_a { a.t() } else { a.view() };
            let b = if trans_b { b.t() } else { b.view() };
            assert_eq!(g.eval(a, b, None).unwrap(), ab);
        }
        let g = Gemm {
            alpha: 2.0,
            beta: 0.5,
            ..Gemm::default()
        };
        let run = |c: ArrayViewD<'_, f32>| g.eval(a.view(), b.view(), Some(c)).unwrap();
        let want = |c: [[f32; 2]; 2]| &ab * 2.0 + arr2(&c) * 0.5;
        assert_eq!(run(arr0(4.0).view().into_dyn()), want([[4.0; 2]; 2]));
        assert_eq!(
            run(arr1(&[4.0, 8.0]).view().into_dyn()),
            want([[4.0, 8.0]; 2])
        );
        assert_eq!(
            run(arr2(&[[4.0], [8.0]]).view().into_dyn()),
            want([[4.0; 2], [8.0; 2]])
        );
        let full = [[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(run(arr2(&full).view().into_dyn()), want(full));
    }

    #[test]
    fn refusals_are_typed() {
        let g = Gemm::default();
        assert_eq!(
            g.output_shape([2, 3], [2, 3], None),
            Err(Refusal::InnerDimension { lhs: 3, rhs: 2 })
        );
        // C never widens the output, though numpy broadcasting would.
        for c in [&[3][..], &[4, 2], &[1, 1, 2]] {
            assert_eq!(
                g.output_shape([1, 3], [3, 2], Some(c)),
                Err(Refusal::Broadcast {
                    lhs: c.to_vec(),
                    rhs: vec![1, 2]
                })
            );
        }
        assert_eq!(g.output_shape([1, 3], [3, 2], Some(&[1, 1])), Ok([1, 2]));
    }
}
