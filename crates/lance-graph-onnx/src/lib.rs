//! `lance-graph-onnx` — ONNX mathematical compatibility over existing native
//! functions (D-ONNX-NATIVE-0, `.claude/plans/d-onnx-native-v1.md`).
//!
//! ONNX is a vocabulary over our existing mathematics, not another execution
//! system. The normal path is
//!
//! ```text
//! ONNX-compatible Rust API → existing native function
//! ```
//!
//! and nothing more. This crate has no graph, AST, interpreter, virtual
//! machine, runtime dispatcher, `LazyLock`/`OnceLock`, ClassId routing or
//! per-call backend choice. It depends on `ndarray` only, and no native crate
//! depends on it.
//!
//! Each operator is one of:
//!
//! - **ALIAS**: the native function has the ONNX contract. It is re-exported
//!   under the ONNX name; the symbol is the native one.
//! - **INLINE**: a small adapter does only the semantic work the native
//!   function does not (a shape check before broadcasting, an `int32` range
//!   check), then calls it.
//! - Anything else has no function here. The crosswalk in the plan lists each
//!   such operator as NATIVE (a native composition still to be built) or REFUSE.
//!
//! # Conventions
//!
//! - **Tensors** are `ndarray` arrays or slices. Rank-1 `int32` operators take
//!   `&[i32]`, as the native kernels do.
//! - **`tensor(bool)`** is a packed mask: bit `i % 64` of word `i / 64` is
//!   element `i`, and bits past the last element are zero. That is the
//!   representation of every `ndarray::simd` mask kernel. Use [`mask_words`]
//!   to size one.
//! - **Exact versus bounded**: every operator at the crate root is exact
//!   (IEEE-754 for floats, exact integers). Transcendental operators whose
//!   native kernel has a measured ULP bound live in [`bounded`], never at the
//!   root, so a caller who needs exact results cannot pick one up by accident.
//!   `Log` and palette operations have no measured bound yet and are not
//!   exported.
//!
//! - **Float network kernels** ([`nn`]): convolution, `Gemm`, reductions, `Relu`,
//!   `PRelu`, `Pad`, `MaxPool` and the f64-evaluated unary operators are the
//!   one native method set shared by the ONNX and TFLite frontends. They are
//!   slices plus an explicit layout, not graph nodes, and are written here
//!   because `ndarray` has no NHWC/NCHW float convolution with bias, groups
//!   and explicit padding, and no f64-accumulated float reduction.
//!
//! # Example
//!
//! ```
//! use lance_graph_onnx as onnx;
//!
//! // Greater(X, 0) → tensor(bool), then ReduceSum(Where(·, X, 0)).
//! let x = [3, -1, 4, -1, 5];
//! let mut cond = vec![0u64; onnx::mask_words(x.len())];
//! onnx::greater_i32(&x, 0, &mut cond);
//! assert_eq!(cond[0], 0b10101);
//!
//! let rs = onnx::ReduceSum::new(None, 0, 0).unwrap();
//! let mut scratch = vec![0u64; onnx::mask_words(x.len())];
//! assert_eq!(rs.sum_where_greater_i32(&x, 0, &mut scratch), Ok(onnx::Reduced { value: 12, keepdims: false }));
//! ```

use std::ops::{Add, Div, Mul, Neg, Sub};

use ndarray::{Array, ArrayBase, ArrayRef, Data, DimMax, Dimension};

// ── ALIAS: identical contracts, re-exported under the ONNX name ────────────

/// `Abs` (`float`). Alias of `ndarray::hpc::vml::vsabs`.
pub use ndarray::hpc::vml::vsabs as abs_f32;
/// `Sqrt` (`float`). Alias of `ndarray::hpc::vml::vssqrt`.
pub use ndarray::hpc::vml::vssqrt as sqrt_f32;
/// `Ceil` (`float`). Alias of `ndarray::simd::vsceil`.
pub use ndarray::simd::vsceil as ceil_f32;
/// `Floor` (`float`). Alias of `ndarray::simd::vsfloor`.
pub use ndarray::simd::vsfloor as floor_f32;
/// `Neg` (`float`) into the caller's view. Alias of `ndarray::simd::vsneg`;
/// [`neg`] allocates and also takes `double`.
pub use ndarray::simd::vsneg as neg_f32;

/// Operators whose result is within a stated ULP bound of the correctly
/// rounded result, rather than exact: the ALIAS operators over native
/// kernels with a measured bound, and the f64-evaluated float operators of
/// [`nn`] (`Rsqrt`, `SquaredDifference`, `Sigmoid`) with their analytic one.
///
/// The bound is relative to `f64` evaluation rounded once to `f32` and is stated
/// at each name; it is at most 2 ULP except for `Softmax` and `LogSoftmax`.
/// Special values are exact: `NaN` stays `NaN`, and a zero or an infinity gives
/// the operator's own value there (`Sin(-0) = -0`, `Cos(±0) = 1`,
/// `Sigmoid(-inf) = 0`, `Sin(inf) = NaN`). This crate's tests check the bounds;
/// for `Erf`, only ndarray's do.
pub mod bounded {
    /// `Exp` (`float`). Alias of `ndarray::hpc::vml::vsexp`. At most 1 ULP on
    /// `[-104, 89]`, subnormal results included; `exp(+inf) = +inf`,
    /// `exp(-inf) = 0`, and results past the `f32` range saturate to `+inf`.
    pub use ndarray::hpc::vml::vsexp as exp_f32;
    /// `Tanh` (`float`). Alias of `ndarray::hpc::vml::vstanh`. At most 1 ULP
    /// over all 2³² `f32` inputs (exhaustive, AVX-512; sampled on AVX2, the
    /// x86-64 baseline and NEON), odd, monotone and within `[-1, 1]`.
    pub use ndarray::hpc::vml::vstanh as tanh_f32;

    /// `Sigmoid` (`float`). Alias of `ndarray::simd::sigmoid_f32`. At most 2 ULP
    /// for `x >= -87`; below about `-88.7`, where the exact result is
    /// subnormal, it gives 0. [`logistic_f32`] is the `f64`-evaluated one.
    pub use ndarray::simd::sigmoid_f32;
    /// `Cos` (`float`). Alias of `ndarray::simd::vscos`: the platform's `f32`
    /// cosine per element, 1 ULP on the inputs tested here.
    pub use ndarray::simd::vscos as cos_f32;
    /// `Erf` (`float`). Alias of `ndarray::simd::vserf`. At most 2 ULP over
    /// `[-5, 5]` by ndarray's own test.
    pub use ndarray::simd::vserf as erf_f32;
    /// `Sin` (`float`). Alias of `ndarray::simd::vssin`: the platform's `f32`
    /// sine per element, 1 ULP on the inputs tested here.
    pub use ndarray::simd::vssin as sin_f32;
    /// `Softmax` and `LogSoftmax` (`float`), over a slice or over one axis of a
    /// matrix. Aliases of the `ndarray::simd` functions of the same name. The
    /// bound is absolute, not in ULP: 3e-7 for `Softmax`, and 3e-7 times
    /// `max(1, |y|)` for `LogSoftmax`.
    pub use ndarray::simd::{log_softmax_axis_f32, log_softmax_f32, softmax_axis_f32, softmax_f32};

    pub use crate::nn_bounded::{logistic_f32, rsqrt_f32, squared_difference_f32};
}

pub mod attention;
pub mod compare;
pub mod contrib;
mod einsum;
pub mod elementwise;
mod gemm;
pub mod nn;
mod nn_bounded;
pub mod norm;
pub mod quant;
pub mod recurrent;
pub mod resample;
pub mod scan;
pub mod select_bits;
pub mod signal;
pub mod spatial;

/// `Equal(X, T)`, scalar `T`. Alias of `ndarray::simd::eq_i32_to_mask`.
pub use ndarray::simd::eq_i32_to_mask as equal_i32;
/// `GreaterOrEqual(X, T)`, scalar `T`. Alias of `ndarray::simd::ge_i32_to_mask`.
pub use ndarray::simd::ge_i32_to_mask as greater_or_equal_i32;
/// `Greater(X, T)`, `int32` `X`, scalar `T`. Alias of `ndarray::simd::gt_i32_to_mask`.
pub use ndarray::simd::gt_i32_to_mask as greater_i32;
/// `LessOrEqual(X, T)`, scalar `T`. Alias of `ndarray::simd::le_i32_to_mask`.
pub use ndarray::simd::le_i32_to_mask as less_or_equal_i32;
/// `Less(X, T)`, scalar `T`. Alias of `ndarray::simd::lt_i32_to_mask`.
pub use ndarray::simd::lt_i32_to_mask as less_i32;

/// The comparisons of two tensors of equal length, and of a tensor with a
/// scalar for `int64` and `float`. Aliases of `ndarray::simd::*_to_mask`. A
/// comparison with NaN is false, as in IEEE-754.
pub use ndarray::simd::{
    eq_f32_pair_to_mask as equal_f32_pair, eq_f32_to_mask as equal_f32,
    eq_i32_pair_to_mask as equal_i32_pair, eq_i64_pair_to_mask as equal_i64_pair,
    eq_i64_to_mask as equal_i64, ge_f32_pair_to_mask as greater_or_equal_f32_pair,
    ge_f32_to_mask as greater_or_equal_f32, ge_i32_pair_to_mask as greater_or_equal_i32_pair,
    ge_i64_pair_to_mask as greater_or_equal_i64_pair, ge_i64_to_mask as greater_or_equal_i64,
    gt_f32_pair_to_mask as greater_f32_pair, gt_f32_to_mask as greater_f32,
    gt_i32_pair_to_mask as greater_i32_pair, gt_i64_pair_to_mask as greater_i64_pair,
    gt_i64_to_mask as greater_i64, le_f32_pair_to_mask as less_or_equal_f32_pair,
    le_f32_to_mask as less_or_equal_f32, le_i32_pair_to_mask as less_or_equal_i32_pair,
    le_i64_pair_to_mask as less_or_equal_i64_pair, le_i64_to_mask as less_or_equal_i64,
    lt_f32_pair_to_mask as less_f32_pair, lt_f32_to_mask as less_f32,
    lt_i32_pair_to_mask as less_i32_pair, lt_i64_pair_to_mask as less_i64_pair,
    lt_i64_to_mask as less_i64,
};

/// `Where(C, X, Y)`, `int32`, equal shapes. Alias of `ndarray::simd::blend_i32`
/// (a set bit takes `X`).
pub use ndarray::simd::blend_i32 as where_i32;
/// `And` on `tensor(bool)`. Alias of `ndarray::simd::mask_and`.
pub use ndarray::simd::mask_and as and;
/// `Not` on `tensor(bool)` of `n` elements. Alias of `ndarray::simd::mask_not`.
pub use ndarray::simd::mask_not as not;
/// `Or` on `tensor(bool)`. Alias of `ndarray::simd::mask_or`.
pub use ndarray::simd::mask_or as or;
/// `Xor` on `tensor(bool)`. Alias of `ndarray::simd::mask_xor`.
pub use ndarray::simd::mask_xor as xor;
/// `Where(C, X, Y)` for `float`, `int32` and `int64`; `_scalar` takes a scalar
/// `Y`. Aliases of `ndarray::simd::blend_*`.
pub use ndarray::simd::{
    blend_f32 as where_f32, blend_f32_scalar as where_f32_scalar,
    blend_i32_scalar as where_i32_scalar, blend_i64 as where_i64,
    blend_i64_scalar as where_i64_scalar,
};

/// `Gather` on axis 0 of a matrix: whole rows by `int64` indices, negative ones
/// counted from the end. Alias of `ndarray::hpc::gather::gather_rows_f32`.
pub use ndarray::hpc::gather::{gather_rows_f32, GatherError};
/// `Cast` between `float` and the 16-bit floats: exact when widening, to
/// nearest with ties to even when narrowing. Aliases of `ndarray::simd::cast_*`.
pub use ndarray::simd::{
    cast_bf16_to_f32_batch as cast_bf16_to_f32, cast_f16_to_f32_batch as cast_f16_to_f32,
    cast_f32_to_bf16_batch as cast_f32_to_bf16, cast_f32_to_f16_batch as cast_f32_to_f16,
};
/// `Add`, `Sub`, `Mul`, `Div` and `Range` on `int64`. An overflow or a division
/// by zero is an error, where ONNX leaves the result open.
pub use ndarray::simd::{
    checked_binary_i64, checked_i64, range_i64, range_len_i64, I64ArithError, I64Op,
};

/// Words of a packed `tensor(bool)` of `n` elements.
pub const fn mask_words(n: usize) -> usize {
    n.div_ceil(64)
}

/// `IsNaN` (`float`). INLINE: `ndarray::simd::not_nan_f32_to_mask`, then the
/// complement of the bits that stand for an element.
///
/// # Panics
/// Panics if `out` is not [`mask_words`]`(x.len())` long.
///
/// ```
/// let mut out = [0u64];
/// lance_graph_onnx::is_nan_f32(&[1.0, f32::NAN], &mut out);
/// assert_eq!(out, [0b10]);
/// ```
pub fn is_nan_f32(x: &[f32], out: &mut [u64]) {
    assert_eq!(out.len(), mask_words(x.len()), "one bit per element");
    ndarray::simd::not_nan_f32_to_mask(x, out);
    out.iter_mut().for_each(|w| *w = !*w);
    if let (Some(last), tail @ 1..) = (out.last_mut(), x.len() % 64) {
        *last &= (1u64 << tail) - 1;
    }
}

// ── refusals ───────────────────────────────────────────────────────────────

/// Why an operator does not answer. Unsupported dtypes are refused by type
/// (there is no function for them), so only runtime facts appear here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The shapes are not multidirectionally broadcastable.
    Broadcast { lhs: Vec<usize>, rhs: Vec<usize> },
    /// `axes` other than absent, `[0]` or `[-1]` for a rank-1 input.
    Axes(Vec<i64>),
    /// `keepdims` other than 0 or 1.
    KeepDims(i64),
    /// `noop_with_empty_axes = 1` with absent axes returns the input
    /// unchanged, a tensor result outside the scalar reductions here.
    NoopWithEmptyAxes,
    /// The exact result does not fit `int32`. ONNX does not define integer
    /// overflow; this crate refuses instead of wrapping.
    OutOfDtypeRange(i64),
    /// A float kernel in [`nn`] got a tensor of the wrong rank.
    Rank {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// A float kernel in [`nn`] got a buffer whose length is not the product
    /// of its stated shape.
    Length {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// `group` does not divide the channel counts, or the filter's per-group
    /// input channels do not match `channels / group`.
    Group {
        group: usize,
        channels: usize,
        filters: usize,
        filter_channels: usize,
    },
    /// A stride, dilation, kernel extent or `group` of zero.
    ZeroParameter(&'static str),
    /// The padded input is smaller than one dilated window.
    Window {
        extent: usize,
        padded: usize,
        what: &'static str,
    },
    /// The columns of a matrix product's left operand are not the rows of its
    /// right one.
    InnerDimension { lhs: usize, rhs: usize },
    /// An axis outside `-rank..rank`.
    AxisOutOfRange { axis: i64, rank: usize },
    /// A mean over zero elements.
    EmptyReduction,
}

// ── INLINE: element-wise float arithmetic with broadcasting ────────────────

/// The float types whose arithmetic is exact IEEE-754 in both ONNX and
/// `ndarray`. Integer arithmetic is not admitted: ONNX leaves overflow
/// undefined and `ndarray`'s `+` wraps in release and panics in debug.
pub trait Ieee:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + sealed::Sealed
{
}
impl Ieee for f32 {}
impl Ieee for f64 {}
mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// ONNX multidirectional (numpy) broadcasting: shapes align from the right,
/// and each aligned pair is equal or contains a 1. `ndarray`'s arithmetic
/// broadcasts the same way but panics on a mismatch, so this check turns the
/// panic into a [`Refusal`]. It reads only the two shapes.
#[inline]
pub fn broadcastable(lhs: &[usize], rhs: &[usize]) -> Result<(), Refusal> {
    let ok = lhs
        .iter()
        .rev()
        .zip(rhs.iter().rev())
        .all(|(&a, &b)| a == b || a == 1 || b == 1);
    if ok {
        Ok(())
    } else {
        Err(Refusal::Broadcast {
            lhs: lhs.to_vec(),
            rhs: rhs.to_vec(),
        })
    }
}

macro_rules! binary {
    ($(#[$doc:meta])* $name:ident, $op:tt) => {
        $(#[$doc])*
        #[inline]
        pub fn $name<T, D, E>(
            a: &ArrayRef<T, D>,
            b: &ArrayRef<T, E>,
        ) -> Result<Array<T, <D as DimMax<E>>::Output>, Refusal>
        where
            T: Ieee,
            D: Dimension + DimMax<E>,
            E: Dimension,
        {
            broadcastable(a.shape(), b.shape())?;
            Ok(a $op b)
        }
    };
}

binary!(
    /// `Add`. INLINE: [`broadcastable`], then `ndarray`'s `&a + &b`.
    add, +
);
binary!(
    /// `Sub`. INLINE: [`broadcastable`], then `ndarray`'s `&a - &b`.
    sub, -
);
binary!(
    /// `Mul`. INLINE: [`broadcastable`], then `ndarray`'s `&a * &b`.
    mul, *
);
binary!(
    /// `Div` (float). INLINE: [`broadcastable`], then `ndarray`'s `&a / &b`.
    /// Division by zero follows IEEE-754 (`±inf`, `NaN`) in both.
    div, /
);

/// `Neg`. INLINE: `ndarray`'s element map with `-v`, the same body as its
/// `Neg for &ArrayRef` impl.
///
/// Not an alias of `ndarray::hpc::vml::vsneg`, which is `f32`-only and writes
/// into an output view. Both give `-0.0` for `+0.0` (vsneg since ndarray
/// #368; pinned by the conformance test).
#[inline]
pub fn neg<T: Ieee, S: Data<Elem = T>, D: Dimension>(a: &ArrayBase<S, D>) -> Array<T, D> {
    a.map(|&v| -v)
}

// ── INLINE: ReduceSum, attributes validated once ───────────────────────────

/// `ReduceSum` over a rank-1 `int32` input, with its attributes validated
/// once. Every reduction axis of a rank-1 input is axis 0, so absent `axes`
/// (with `noop_with_empty_axes = 0`), `[0]` and `[-1]` are the same reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceSum {
    keepdims: bool,
}

/// A rank-1 reduction's result. `keepdims` decides the ONNX output shape:
/// `[1]` when true, `[]` when false.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reduced {
    pub value: i32,
    pub keepdims: bool,
}

impl ReduceSum {
    /// Validate `axes`, `keepdims` and `noop_with_empty_axes` (opset 18+,
    /// where `axes` is an input).
    pub fn new(
        axes: Option<&[i64]>,
        keepdims: i64,
        noop_with_empty_axes: i64,
    ) -> Result<Self, Refusal> {
        match axes {
            None if noop_with_empty_axes == 1 => return Err(Refusal::NoopWithEmptyAxes),
            None => {}
            Some(a) if a == [0] || a == [-1] => {}
            Some(a) => return Err(Refusal::Axes(a.to_vec())),
        }
        let keepdims = match keepdims {
            0 => false,
            1 => true,
            k => return Err(Refusal::KeepDims(k)),
        };
        Ok(Self { keepdims })
    }

    #[inline]
    fn fit(self, s: i64) -> Result<Reduced, Refusal> {
        let value = i32::try_from(s).map_err(|_| Refusal::OutOfDtypeRange(s))?;
        Ok(Reduced {
            value,
            keepdims: self.keepdims,
        })
    }

    /// `ReduceSum(X)`. INLINE: an exact `i64` sum and the `int32` range check.
    /// `ndarray` has no unmasked `i32 → i64` sum, so this is a plain iterator
    /// reduction, which LLVM vectorizes (plan §4).
    #[inline]
    pub fn sum_i32(self, x: &[i32]) -> Result<Reduced, Refusal> {
        self.fit(x.iter().map(|&v| i64::from(v)).sum())
    }

    /// `ReduceSum(Where(Greater(X, T), X, 0))`, the composition #1752 probes.
    /// INLINE: `ndarray::simd::gt_i32_to_mask` into the caller's `scratch`
    /// (at least [`mask_words`]`(x.len())` words), `masked_sum_i32`, then the
    /// `int32` range check. No allocation.
    #[inline]
    pub fn sum_where_greater_i32(
        self,
        x: &[i32],
        t: i32,
        scratch: &mut [u64],
    ) -> Result<Reduced, Refusal> {
        ndarray::simd::gt_i32_to_mask(x, t, scratch);
        self.fit(ndarray::simd::masked_sum_i32(x, scratch))
    }
}
