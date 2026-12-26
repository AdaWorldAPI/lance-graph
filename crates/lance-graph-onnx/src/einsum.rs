//! `Einsum` (`float`): the ONNX rules over `ndarray::simd::Einsum`.

use ndarray::{ArrayD, ArrayViewD};

pub use ndarray::simd::EinsumError;

/// Why an `Einsum` node is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EinsumRefusal {
    /// The equation, or the operands' number, ranks or sizes.
    Equation(EinsumError),
    /// Two operands whose `...` stands for different numbers of dimensions.
    /// numpy broadcasts them; ONNX asks for the same number everywhere.
    EllipsisRank { operand: usize },
}

impl From<EinsumError> for EinsumRefusal {
    fn from(e: EinsumError) -> Self {
        Self::Equation(e)
    }
}

/// `Einsum`: a sum of products over the labels the output does not have.
///
/// INLINE: one ONNX rule, then `ndarray::simd::Einsum`, which reads diagonals,
/// transposes and broadcasts in place, sums in f64 and narrows to f32 once.
/// Without `->` the output's labels are in ASCII order, as the ONNX text asks;
/// ONNX Runtime 1.32 refuses an equation with capitals there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Einsum(ndarray::simd::Einsum);

impl Einsum {
    /// Parse the `equation` attribute.
    pub fn parse(equation: &str) -> Result<Self, EinsumRefusal> {
        Ok(Self(ndarray::simd::Einsum::parse(equation)?))
    }

    /// The output shape for operands of these shapes, or why they are not
    /// admitted.
    pub fn output_shape(&self, shapes: &[&[usize]]) -> Result<Vec<usize>, EinsumRefusal> {
        let out = self.0.output_shape(shapes)?;
        let mut width = None;
        for (operand, s) in shapes.iter().enumerate() {
            if let Some(w) = self.0.ellipsis_rank(operand, s.len()) {
                if *width.get_or_insert(w) != w {
                    return Err(EinsumRefusal::EllipsisRank { operand });
                }
            }
        }
        Ok(out)
    }

    /// Evaluate.
    pub fn eval(&self, operands: &[ArrayViewD<'_, f32>]) -> Result<ArrayD<f32>, EinsumRefusal> {
        let shapes: Vec<&[usize]> = operands.iter().map(|o| o.shape()).collect();
        self.output_shape(&shapes)?;
        Ok(self.0.eval(operands)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ellipsis_has_one_width() {
        let e = Einsum::parse("...ij,...jk->...ik").unwrap();
        assert_eq!(e.output_shape(&[&[4, 2, 3], &[4, 3, 5]]), Ok(vec![4, 2, 5]));
        assert_eq!(e.output_shape(&[&[1, 2, 3], &[4, 3, 5]]), Ok(vec![4, 2, 5]));
        assert_eq!(
            e.output_shape(&[&[6, 4, 2, 3], &[4, 3, 5]]),
            Err(EinsumRefusal::EllipsisRank { operand: 1 })
        );
        let one = Einsum::parse("...ij,jk->...ik").unwrap();
        assert_eq!(
            one.output_shape(&[&[6, 4, 2, 3], &[3, 5]]),
            Ok(vec![6, 4, 2, 5])
        );
    }
}
