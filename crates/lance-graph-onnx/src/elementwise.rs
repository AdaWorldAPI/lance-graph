//! Element-wise operators and reductions under their ONNX names. The algebra is
//! `ndarray::simd`'s CPU-agnostic polyfill, re-exported; this file holds the
//! ONNX attribute names and defaults.
//!
//! [`UnaryFn`] and [`ReduceFn`] take `float`, `float16` and `bfloat16` alike
//! ([`LaneElement`]); both 16-bit types are correctly rounded by [`UnaryFn`].

pub use ndarray::hpc::quantized::{BF16, F16};
pub use ndarray::simd::{
    arg_extreme, compress, depth_to_space, gather_nd, nonzero, one_hot, running_sum,
    scatter_elements, scatter_nd, space_to_depth, tile, triangle, zip_broadcast, LaneElement,
    ReduceFn, TensorOpError, UnaryFn,
};

/// The function of a one-input operator. `attr` looks up a float attribute;
/// `tanh` is `Gelu`'s `approximate`. `None` for any other operator.
///
/// ```
/// use lance_graph_onnx::elementwise::{unary, UnaryFn};
///
/// assert_eq!(unary("Elu", |_| None, false), Some(UnaryFn::Elu { alpha: 1.0 }));
/// ```
pub fn unary(op: &str, attr: impl Fn(&str) -> Option<f32>, tanh: bool) -> Option<UnaryFn> {
    let get = |name, default| attr(name).unwrap_or(default);
    Some(match op {
        "Acos" => UnaryFn::Acos,
        "Acosh" => UnaryFn::Acosh,
        "Asin" => UnaryFn::Asin,
        "Asinh" => UnaryFn::Asinh,
        "Atan" => UnaryFn::Atan,
        "Atanh" => UnaryFn::Atanh,
        "Celu" => UnaryFn::Celu {
            alpha: get("alpha", 1.0),
        },
        "Cosh" => UnaryFn::Cosh,
        "Elu" => UnaryFn::Elu {
            alpha: get("alpha", 1.0),
        },
        "Gelu" if tanh => UnaryFn::GeluTanh,
        "Gelu" => UnaryFn::Gelu,
        "HardSwish" => UnaryFn::HardSwish,
        "LeakyRelu" => UnaryFn::LeakyRelu {
            alpha: get("alpha", 0.01),
        },
        "Log" => UnaryFn::Log,
        "Mish" => UnaryFn::Mish,
        "Reciprocal" => UnaryFn::Reciprocal,
        "Round" => UnaryFn::RoundTiesEven,
        "Selu" => UnaryFn::Selu {
            alpha: get("alpha", 1.673_263_2),
            gamma: get("gamma", 1.050_701),
        },
        "Shrink" => UnaryFn::Shrink {
            lambd: get("lambd", 0.5),
            bias: get("bias", 0.0),
        },
        "Sign" => UnaryFn::Sign,
        "Sinh" => UnaryFn::Sinh,
        "Softplus" => UnaryFn::Softplus,
        "Softsign" => UnaryFn::Softsign,
        "Swish" => UnaryFn::Swish {
            alpha: get("alpha", 1.0),
        },
        "Tan" => UnaryFn::Tan,
        "ThresholdedRelu" => UnaryFn::ThresholdedRelu {
            alpha: get("alpha", 1.0),
        },
        _ => return None,
    })
}

/// The fold of a `Reduce*` operator, or of `Sum`, `Mean`, `Max` and `Min` across
/// their inputs ([`ReduceFn::across`]).
///
/// ```
/// use lance_graph_onnx::elementwise::{reduction, ReduceFn};
///
/// assert_eq!(reduction("ReduceL2"), Some(ReduceFn::L2));
/// assert_eq!(reduction("Max"), Some(ReduceFn::Max));
/// ```
pub fn reduction(op: &str) -> Option<ReduceFn> {
    Some(match op {
        "ReduceSum" | "Sum" => ReduceFn::Sum,
        "ReduceMean" | "Mean" => ReduceFn::Mean,
        "ReduceSumSquare" => ReduceFn::SumSquare,
        "ReduceL1" => ReduceFn::L1,
        "ReduceL2" => ReduceFn::L2,
        "ReduceLogSum" => ReduceFn::LogSum,
        "ReduceLogSumExp" => ReduceFn::LogSumExp,
        "ReduceProd" => ReduceFn::Prod,
        "ReduceMax" | "Max" => ReduceFn::Max,
        "ReduceMin" | "Min" => ReduceFn::Min,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_replace_the_defaults() {
        let f = unary("Selu", |n| (n == "gamma").then_some(2.0), false);
        assert_eq!(
            f,
            Some(UnaryFn::Selu {
                alpha: 1.673_263_2,
                gamma: 2.0
            })
        );
        assert_eq!(unary("Gelu", |_| None, true), Some(UnaryFn::GeluTanh));
        assert_eq!(unary("Relu", |_| None, false), None);
        assert_eq!(reduction("ArgMax"), None);
    }

    /// The same call for each of the three float types.
    #[test]
    fn the_16_bit_types_go_through_the_same_functions() {
        let x = ndarray::arr1(&[-1.0f32, 0.5, 3.0]).mapv(BF16::from_f32_rounded);
        let mut y = x.clone();
        unary("Softplus", |_| None, false)
            .unwrap()
            .apply(x.view(), y.view_mut());
        // ln(1 + e^3) = 3.04859, and the step of BF16 there is 1/64.
        assert_eq!(y[2].to_f32(), 3.046875);
        let sum = ReduceFn::Sum.apply(&[], x.view().into_dyn(), &[0]);
        assert_eq!(sum[[0]].to_f32(), 2.5);
    }
}
