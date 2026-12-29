//! Float network kernels shared by the ONNX and TFLite frontends (D-NAM-SHARED-1).
//!
//! One native method set, two vocabularies: `Conv`/`CONV_2D`/`DEPTHWISE_CONV_2D`
//! are [`conv2d`], `ReduceMean`/`MEAN` are [`reduce_mean_f32`], `Relu`/`RELU`
//! are [`relu`], and so on. The frontends map attributes and layouts onto the
//! arguments here; nothing in this module knows an operator name, a graph or a
//! model format. Slices and shapes in, a [`Dense`] out, no state.
//!
//! # Why a module of its own
//!
//! The crate root holds exact operators that are aliases or one-line
//! adapters over an `ndarray` symbol. These kernels are not: `ndarray` has no
//! NHWC/NCHW float convolution with bias, groups, dilation and asymmetric
//! padding (`hpc::linalg::conv::conv2d_f32` is CHW, bias-free and scalar), no
//! f64-accumulated float reduction (`reductions::sum_f32` is f32 and not
//! compensated; `mean_axis` sums in f32) and no float `Pad`/`MaxPool`/`PRelu`.
//! Numeric code is written only where nothing exists, and where it is, it
//! calls `ndarray::simd::add_mul_f64`, `hpc::quantized::F16` and
//! `hpc::vml::vdexp`.
//!
//! # Numeric contract (applies to every kernel here)
//!
//! - No mantissa bit is lost before the single visible rounding of a value
//!   path. Operands widen to f64 only when the arithmetic needs the room, and
//!   they widen once, never back and forth.
//! - A product of an f32 and an f32 (48 significand bits) or of an f32 and a
//!   binary16 (35 bits) is **exact** in f64. A multiply-accumulate therefore
//!   rounds only in the f64 addition (2^-53 relative per tap), and the value is
//!   narrowed to f32 once, after the bias, round-to-nearest-even.
//! - binary16 weights, biases and slopes are read in place ([`Floats::F16`]):
//!   widened per element at the point of use, never copied into an f32 tensor.
//! - Selections (`Relu`, `Pad`, `MaxPool`, the positive branch of `PRelu`) do
//!   not round at all.
//!
//! # Layouts
//!
//! Dimensions are always given in logical `[n, c, h, w]` order, whatever the
//! memory layout; [`Layout`] says where each lives. Filters are `[o, c/group,
//! kh, kw]` logically; [`FilterLayout`] says how they are stored. The
//! accumulation order of every output value is fixed (taps `ky`, `kx`, then
//! input channel) and independent of the layout, so NCHW and NHWC runs on
//! transposed data give identical bits.

use ndarray::hpc::quantized::F16;
use ndarray::simd::add_mul_f64;

pub use crate::einsum::{Einsum, EinsumError, EinsumRefusal};
pub use crate::gemm::Gemm;
/// `MatMul` (`float`) with a sum that rounds at every `f32` step; x86-64 only.
/// Prefer [`matmul_f32`].
#[cfg(target_arch = "x86_64")]
pub use ndarray::simd::matmul_f32_batched as matmul_f32_stepwise;
/// `MatMul` (`float`) over a batch: every product exact in `f64`, one narrowing
/// of the sum. Alias of `ndarray::simd::matmul_f32_batched_wide`.
pub use ndarray::simd::matmul_f32_batched_wide as matmul_f32;
use ndarray::{ArrayD, ArrayViewD, IxDyn};

use crate::Refusal;

/// Output pixels along a row that share one widened weight row.
const BLOCK: usize = 16;

/// A tensor produced by a kernel: its shape and a row-major buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct Dense<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

/// A float operand read in place: f32 as stored, or IEEE binary16 bit
/// patterns that widen exactly (one direction, never narrowed back) at the
/// point of use. This is how constants stored as FP16 are consumed without a
/// per-inference DEQUANTIZE and without an f32 copy.
#[derive(Debug, Clone, Copy)]
pub enum Floats<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

impl Floats<'_> {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Floats::F32(v) => v.len(),
            Floats::F16(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element `i` as f32. binary16 widens exactly (11-bit significand,
    /// exponent range inside f32), subnormals included.
    #[inline]
    #[must_use]
    pub fn get(&self, i: usize) -> f32 {
        match self {
            Floats::F32(v) => v[i],
            Floats::F16(v) => F16(v[i]).to_f32(),
        }
    }
}

/// Where the activation channels live in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `[n, h, w, c]` (TFLite).
    Nhwc,
    /// `[n, c, h, w]` (ONNX).
    Nchw,
}

/// How a convolution filter is stored; logical dims are `[o, c/group, kh, kw]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterLayout {
    /// `[o, kh, kw, c/group]` (TFLite `CONV_2D`).
    Ohwi,
    /// `[o, c/group, kh, kw]` (ONNX `Conv`).
    Oihw,
    /// `[1, kh, kw, o]` (TFLite `DEPTHWISE_CONV_2D`, `o = c * depth_multiplier`).
    /// Requires `c/group = 1`.
    Hwo,
}

/// What a NaN does in a ReLU.
///
/// `-0.0` behaves the same under both policies: it is not above zero, so it
/// reads as `+0.0` (the sign of a zero is not information a ReLU keeps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanPolicy {
    /// `NaN` stays `NaN` (ONNX: an operator that cannot decide must not invent
    /// a value).
    Keep,
    /// `NaN` becomes `+0.0` (TFLite reference: `std::max(0.0f, x)`).
    ToZero,
}

/// `max(x, 0)` with the stated NaN policy. Exact (a selection).
#[inline]
#[must_use]
pub fn relu_scalar(v: f32, nan: NanPolicy) -> f32 {
    match nan {
        NanPolicy::Keep => {
            if v.is_nan() || v > 0.0 {
                v
            } else {
                0.0
            }
        }
        NanPolicy::ToZero => {
            if 0.0 < v {
                v
            } else {
                0.0
            }
        }
    }
}

/// `Relu` / `RELU` over a slice. See [`NanPolicy`] for the NaN and `-0.0`
/// behaviour. Exact: no value is rounded.
#[must_use]
pub fn relu(x: &[f32], nan: NanPolicy) -> Vec<f32> {
    x.iter().map(|&v| relu_scalar(v, nan)).collect()
}

/// An activation fused into the narrowing of a convolution or a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    None,
    /// [`relu_scalar`] with the policy, applied after the single narrowing.
    Relu(NanPolicy),
}

impl Activation {
    #[inline]
    fn apply(self, v: f32) -> f32 {
        match self {
            Activation::None => v,
            Activation::Relu(nan) => relu_scalar(v, nan),
        }
    }
}

fn elements(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn length(what: &'static str, expected: usize, got: usize) -> Result<(), Refusal> {
    if expected == got {
        Ok(())
    } else {
        Err(Refusal::Length {
            what,
            expected,
            got,
        })
    }
}

/// Number of windows of `span` taps, `stride` apart, over `len` plus `pad`
/// padding; `Window` if the padded extent is shorter than one window.
fn window_count(
    len: usize,
    pad: usize,
    span: usize,
    stride: usize,
    what: &'static str,
) -> Result<usize, Refusal> {
    let padded = len + pad;
    if padded < span {
        return Err(Refusal::Window {
            extent: span,
            padded,
            what,
        });
    }
    Ok((padded - span) / stride + 1)
}

/// Output spatial size of a window operation: `[oh, ow]` for an `h x w` input,
/// a `kh x kw` window with `dilation`, `stride` and `pads = [top, left,
/// bottom, right]`. TFLite's SAME and VALID reduce to explicit pads computed
/// by the caller.
pub fn out_hw(
    hw: [usize; 2],
    window: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    pads: [usize; 4],
) -> Result<[usize; 2], Refusal> {
    if stride.contains(&0) {
        return Err(Refusal::ZeroParameter("stride"));
    }
    if dilation.contains(&0) {
        return Err(Refusal::ZeroParameter("dilation"));
    }
    if window.contains(&0) {
        return Err(Refusal::ZeroParameter("window"));
    }
    let span = |k: usize, d: usize| d * (k - 1) + 1;
    Ok([
        window_count(
            hw[0],
            pads[0] + pads[2],
            span(window[0], dilation[0]),
            stride[0],
            "height",
        )?,
        window_count(
            hw[1],
            pads[1] + pads[3],
            span(window[1], dilation[1]),
            stride[1],
            "width",
        )?,
    ])
}

/// `(batch, channel, row, column)` strides of an activation tensor.
fn act_strides(layout: Layout, [_, c, h, w]: [usize; 4]) -> [usize; 4] {
    match layout {
        Layout::Nhwc => [h * w * c, 1, w * c, c],
        Layout::Nchw => [c * h * w, h * w, w, 1],
    }
}

/// `(batch, channel, row, column)` shape in memory order.
fn act_shape(layout: Layout, [n, c, h, w]: [usize; 4]) -> Vec<usize> {
    match layout {
        Layout::Nhwc => vec![n, h, w, c],
        Layout::Nchw => vec![n, c, h, w],
    }
}

// ── automatic padding ──────────────────────────────────────────────────────

/// ONNX `auto_pad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPad {
    /// The explicit `pads`.
    NotSet,
    /// `ceil(extent / stride)` windows, an odd element of padding at the end.
    SameUpper,
    /// The same, with the odd element at the start.
    SameLower,
    /// No padding.
    Valid,
}

impl AutoPad {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "NOTSET" => Self::NotSet,
            "SAME_UPPER" => Self::SameUpper,
            "SAME_LOWER" => Self::SameLower,
            "VALID" => Self::Valid,
            _ => return None,
        })
    }

    /// `total` elements of padding as `(start, end)`.
    pub(crate) fn split(self, total: usize) -> (usize, usize) {
        let less = total / 2;
        match self {
            Self::SameUpper => (less, total - less),
            _ => (total - less, less),
        }
    }

    /// The padding, all starts and then all ends, of windows that span `span`
    /// elements (`dilation * (kernel - 1) + 1`) over `extent`. One value per
    /// spatial axis, twice as many in `explicit`.
    ///
    /// A window narrower than its stride can need less than none. That is no
    /// padding, as in the ONNX text and its reference evaluator; ONNX Runtime
    /// 1.32 crops the input instead, or refuses the model.
    pub fn pads(
        self,
        explicit: &[usize],
        extent: &[usize],
        span: &[usize],
        stride: &[usize],
    ) -> Result<Vec<usize>, Refusal> {
        let axes = extent.len();
        length("pads", 2 * axes, explicit.len())?;
        length("window spans", axes, span.len())?;
        length("strides", axes, stride.len())?;
        match self {
            Self::NotSet => return Ok(explicit.to_vec()),
            _ if explicit.iter().any(|&p| p != 0) => {
                return Err(Refusal::ZeroParameter("pads with auto_pad"))
            }
            Self::Valid => return Ok(explicit.to_vec()),
            _ => {}
        }
        let mut pads = vec![0; 2 * axes];
        for d in 0..axes {
            if stride[d] == 0 {
                return Err(Refusal::ZeroParameter("stride"));
            }
            if extent[d] == 0 {
                continue; // no window at all
            }
            let last = (extent[d].div_ceil(stride[d]) - 1) * stride[d];
            let total = (last + span[d]).saturating_sub(extent[d]);
            (pads[d], pads[d + axes]) = self.split(total);
        }
        Ok(pads)
    }
}

// ── convolution ────────────────────────────────────────────────────────────

/// Convolution attributes. `pads = [top, left, bottom, right]`; the frontends
/// compute SAME/VALID into it, ONNX `auto_pad` by [`AutoPad::pads`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2d {
    pub layout: Layout,
    pub filter: FilterLayout,
    pub group: usize,
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub pads: [usize; 4],
    pub activation: Activation,
}

/// 2-D convolution with groups, dilation, explicit padding, optional bias and
/// a fused activation. `ONNX Conv`, `CONV_2D` and `DEPTHWISE_CONV_2D` (depth
/// multiplier included: `group = c`, `o = c * multiplier`, [`FilterLayout::Hwo`]).
///
/// `x_dims = [n, c, h, w]`, `w_dims = [o, c/group, kh, kw]`, both logical.
/// Returns the output in `spec.layout` memory order (`[n, oh, ow, o]` or
/// `[n, o, oh, ow]`).
///
/// # Numerics
///
/// Every product is exact in f64 (see the module doc). The running sum is
/// `ndarray::simd::add_mul_f64` over output-channel vectors, one add per tap
/// in the fixed order `ky`, `kx`, input channel: the error of a dot of `k` terms
/// is at most about `k * 2^-53` times the sum of `|x * w|`. Without
/// cancellation that is below `2^-39` of the result for `k < 2^14`, against the
/// f32 half-ulp `2^-24`; terms that cancel can leave less. The sum is not integer-exact (that
/// needs a super-accumulator, not built). The bias is added in f64, then the
/// value is narrowed to f32 once and the activation applied.
///
/// This differs from an f32 GEMM or LiteRT's f32 reference loop, whose every
/// step rounds to f32; it is the improved lane, not the parity lane.
pub fn conv2d(
    spec: &Conv2d,
    x: &[f32],
    x_dims: [usize; 4],
    w: Floats<'_>,
    w_dims: [usize; 4],
    bias: Option<Floats<'_>>,
) -> Result<Dense<f32>, Refusal> {
    let [n, c, h, wd] = x_dims;
    let [o, cg, kh, kw] = w_dims;
    if spec.group == 0 {
        return Err(Refusal::ZeroParameter("group"));
    }
    let group = spec.group;
    if c % group != 0
        || o % group != 0
        || cg * group != c
        || (spec.filter == FilterLayout::Hwo && cg != 1)
    {
        return Err(Refusal::Group {
            group,
            channels: c,
            filters: o,
            filter_channels: cg,
        });
    }
    length("conv input", elements(&x_dims), x.len())?;
    length("conv filter", elements(&w_dims), w.len())?;
    if let Some(b) = bias {
        length("conv bias", o, b.len())?;
    }
    let [oh, ow] = out_hw([h, wd], [kh, kw], spec.stride, spec.dilation, spec.pads)?;
    let [sy, sx] = spec.stride;
    let [dy, dx] = spec.dilation;
    let (pt, pl) = (spec.pads[0], spec.pads[1]);

    let [xsn, xsc, xsh, xsw] = act_strides(spec.layout, x_dims);
    // Filter strides: output channel, input channel, row, column.
    let [wso, wsc, wsy, wsx] = match spec.filter {
        FilterLayout::Ohwi => [kh * kw * cg, 1, kw * cg, cg],
        FilterLayout::Oihw => [cg * kh * kw, kh * kw, kw, 1],
        FilterLayout::Hwo => [1, 0, kw * o, o],
    };
    let [osn, osc, osh, osw] = act_strides(spec.layout, [n, o, oh, ow]);

    // Offset of each output channel's group in the input channel axis.
    let mg = o / group;
    let group_base: Vec<usize> = (0..o).map(|oc| (oc / mg) * cg * xsc).collect();

    let mut out = vec![0f32; n * o * oh * ow];
    let mut acc = vec![0f64; BLOCK * o];
    let mut wrow = vec![0f64; o];
    let mut xv = vec![0f64; o];
    for b in 0..n {
        for oy in 0..oh {
            let y0 = (oy * sy) as isize - pt as isize;
            for ox0 in (0..ow).step_by(BLOCK) {
                let pn = BLOCK.min(ow - ox0);
                acc[..pn * o].fill(0.0);
                for ky in 0..kh {
                    let iy = y0 + (ky * dy) as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..kw {
                        let tap = |p: usize| -> Option<usize> {
                            let ix = ((ox0 + p) * sx + kx * dx) as isize - pl as isize;
                            (ix >= 0 && ix < wd as isize)
                                .then(|| b * xsn + iy as usize * xsh + ix as usize * xsw)
                        };
                        if (0..pn).all(|p| tap(p).is_none()) {
                            continue;
                        }
                        for k in 0..cg {
                            for (oc, wr) in wrow.iter_mut().enumerate() {
                                *wr = f64::from(w.get(oc * wso + k * wsc + ky * wsy + kx * wsx));
                            }
                            for p in 0..pn {
                                let Some(ib) = tap(p) else { continue };
                                if group == 1 {
                                    xv.fill(f64::from(x[ib + k * xsc]));
                                } else {
                                    for (xd, &gb) in xv.iter_mut().zip(&group_base) {
                                        *xd = f64::from(x[ib + gb + k * xsc]);
                                    }
                                }
                                add_mul_f64(&mut acc[p * o..(p + 1) * o], &xv, &wrow);
                            }
                        }
                    }
                }
                for p in 0..pn {
                    let base = b * osn + oy * osh + (ox0 + p) * osw;
                    for oc in 0..o {
                        let total = acc[p * o + oc] + bias.map_or(0.0, |bv| f64::from(bv.get(oc)));
                        out[base + oc * osc] = spec.activation.apply(total as f32);
                    }
                }
            }
        }
    }
    Ok(Dense {
        shape: act_shape(spec.layout, [n, o, oh, ow]),
        data: out,
    })
}

// ── reductions ─────────────────────────────────────────────────────────────

/// Calls `f(flat, offset)` for each element of a row-major `shape`, where
/// `offset = sum(index[d] * strides[d])`. A stride of 0 broadcasts a
/// dimension. Elements are visited in ascending flat order.
fn walk(shape: &[usize], strides: &[usize], mut f: impl FnMut(usize, usize)) {
    let total = elements(shape);
    if total == 0 {
        return;
    }
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    let mut off = 0usize;
    for flat in 0..total {
        f(flat, off);
        for d in (0..rank).rev() {
            idx[d] += 1;
            off += strides[d];
            if idx[d] < shape[d] {
                break;
            }
            off -= strides[d] * shape[d];
            idx[d] = 0;
        }
    }
}

fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn reduce_f32(
    x: &[f32],
    shape: &[usize],
    axes: &[i64],
    keep_dims: bool,
    mean: bool,
) -> Result<Dense<f32>, Refusal> {
    length("reduce input", elements(shape), x.len())?;
    let rank = shape.len();
    let mut reduced = vec![false; rank];
    for &a in axes {
        let v = if a < 0 { a + rank as i64 } else { a };
        if v < 0 || v >= rank as i64 {
            return Err(Refusal::AxisOutOfRange { axis: a, rank });
        }
        reduced[v as usize] = true;
    }
    let count: usize = shape
        .iter()
        .zip(&reduced)
        .filter(|(_, &r)| r)
        .map(|(&d, _)| d)
        .product();
    if mean && count == 0 {
        return Err(Refusal::EmptyReduction);
    }
    let kept: Vec<usize> = shape
        .iter()
        .zip(&reduced)
        .map(|(&d, &r)| if r { 1 } else { d })
        .collect();
    let data = if mean && reduced.is_sorted() {
        // The reduced axes are the last ones: one row of `x` per output.
        x.chunks_exact(count).map(mean_f32).collect()
    } else {
        let kstr = row_major(&kept);
        let ostr: Vec<usize> = kstr
            .iter()
            .zip(&reduced)
            .map(|(&s, &r)| if r { 0 } else { s })
            .collect();
        let mut acc = vec![0f64; elements(&kept)];
        walk(shape, &ostr, |flat, o| acc[o] += f64::from(x[flat]));
        let over = if mean { count as f64 } else { 1.0 };
        acc.iter().map(|&a| (a / over) as f32).collect()
    };
    let shape = if keep_dims {
        kept
    } else {
        shape
            .iter()
            .zip(&reduced)
            .filter(|(_, &r)| !r)
            .map(|(&d, _)| d)
            .collect()
    };
    Ok(Dense { shape, data })
}

/// `ReduceSum` / `SUM` over `axes` (negative axes count from the end; an empty
/// list reduces nothing, so a frontend resolves "all axes" itself).
///
/// The f32 inputs accumulate in f64 in input order (the widening is exact),
/// and the sum is narrowed to f32 once. This is **not** `ndarray`'s
/// `sum`/`sum_axis` (f32, reassociated by an unrolled fold) and **not**
/// LiteRT's reference order (a sequential f32 sum that rounds at every add):
/// `[1e8, 1, 1, -1e8]` sums to 2 here, to 0 in a sequential f32 sum. The f64
/// sum is not compensated beyond its own 2^-53 per add.
pub fn reduce_sum_f32(
    x: &[f32],
    shape: &[usize],
    axes: &[i64],
    keep_dims: bool,
) -> Result<Dense<f32>, Refusal> {
    reduce_f32(x, shape, axes, keep_dims, false)
}

/// `ReduceMean` / `MEAN`: [`reduce_sum_f32`]'s f64 sum divided by the element
/// count in f64, then one narrowing to f32. Differs from `ndarray`'s
/// `mean_axis` (f32 sum, f32 divide) and from LiteRT's reference (sequential
/// f32). A mean over zero elements is refused ([`Refusal::EmptyReduction`]).
pub fn reduce_mean_f32(
    x: &[f32],
    shape: &[usize],
    axes: &[i64],
    keep_dims: bool,
) -> Result<Dense<f32>, Refusal> {
    reduce_f32(x, shape, axes, keep_dims, true)
}

/// The mean of one row, as [`reduce_mean_f32`] computes it: the f64 sum in
/// input order, divided in f64, narrowed once. `NaN` for an empty row.
pub fn mean_f32(row: &[f32]) -> f32 {
    let sum = row.iter().fold(0f64, |s, &v| s + f64::from(v));
    (sum / row.len() as f64) as f32
}

// ── PRelu ──────────────────────────────────────────────────────────────────

/// `PRelu` / `PRELU`: `x >= 0 ? x : x * slope`, `slope` broadcast
/// unidirectionally onto `x` (right-aligned, each slope dim equal to `x`'s or
/// 1). The slope may be binary16 (read in place). `-0.0` is `>= 0` and stays
/// `-0.0`; a NaN fails the comparison and gives `NaN * slope`, a NaN. The
/// negative branch is one f32 product (an f32 times an f32/binary16 slope is
/// exact in f64, so this single rounding equals the correctly rounded
/// product). The positive branch is a selection.
pub fn prelu(
    x: &[f32],
    x_shape: &[usize],
    slope: Floats<'_>,
    slope_shape: &[usize],
) -> Result<Dense<f32>, Refusal> {
    length("prelu input", elements(x_shape), x.len())?;
    length("prelu slope", elements(slope_shape), slope.len())?;
    let rank = x_shape.len();
    if slope_shape.len() > rank {
        return Err(Refusal::Broadcast {
            lhs: x_shape.to_vec(),
            rhs: slope_shape.to_vec(),
        });
    }
    let sstr = row_major(slope_shape);
    let lead = rank - slope_shape.len();
    let mut strides = vec![0usize; rank];
    for (i, (&sd, &st)) in slope_shape.iter().zip(&sstr).enumerate() {
        let d = lead + i;
        if sd == x_shape[d] {
            strides[d] = st;
        } else if sd != 1 {
            return Err(Refusal::Broadcast {
                lhs: x_shape.to_vec(),
                rhs: slope_shape.to_vec(),
            });
        }
    }
    let mut out = vec![0f32; x.len()];
    walk(x_shape, &strides, |flat, s| {
        let v = x[flat];
        out[flat] = if v >= 0.0 { v } else { v * slope.get(s) };
    });
    Ok(Dense {
        shape: x_shape.to_vec(),
        data: out,
    })
}

// ── Pad ────────────────────────────────────────────────────────────────────

/// Constant `Pad` / `PAD`: `pads[d] = [before, after]` per axis, filled with
/// `value`. Elements are copied, never computed, so any bit pattern passes
/// through (`-0.0`, NaN payloads); `T` is `f32` or `u16` (binary16 storage
/// stays binary16). Negative pads are the caller's refusal (`usize` here).
pub fn pad<T: Copy>(
    x: &[T],
    shape: &[usize],
    pads: &[[usize; 2]],
    value: T,
) -> Result<Dense<T>, Refusal> {
    length("pad input", elements(shape), x.len())?;
    if pads.len() != shape.len() {
        return Err(Refusal::Rank {
            what: "pad amounts",
            expected: shape.len(),
            got: pads.len(),
        });
    }
    let out_shape: Vec<usize> = shape
        .iter()
        .zip(pads)
        .map(|(&d, p)| d + p[0] + p[1])
        .collect();
    let ostr = row_major(&out_shape);
    let origin: usize = pads.iter().zip(&ostr).map(|(p, &s)| p[0] * s).sum();
    let mut out = vec![value; elements(&out_shape)];
    walk(shape, &ostr, |flat, off| out[origin + off] = x[flat]);
    Ok(Dense {
        shape: out_shape,
        data: out,
    })
}

// ── MaxPool ────────────────────────────────────────────────────────────────

/// What a NaN tap does in a max pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolNan {
    /// NaN taps are skipped (TFLite reference: `max < v ? v : max`). A window
    /// with no non-NaN tap gives `-inf`.
    Ignore,
    /// A NaN tap makes the output NaN.
    Propagate,
}

/// Max pool attributes. `pads = [top, left, bottom, right]`; padded taps are
/// not in the image and are skipped, never read as a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2d {
    pub layout: Layout,
    pub window: [usize; 2],
    pub stride: [usize; 2],
    pub pads: [usize; 4],
    pub nan: PoolNan,
    pub activation: Activation,
}

/// `MaxPool` / `MAX_POOL_2D`, `x_dims = [n, c, h, w]`. The running maximum
/// starts at `-inf` and updates on a strictly greater tap, so the first of
/// `-0.0`/`+0.0` wins, and a window of `-inf` taps gives `-inf` (the TFLite
/// reference starts at `f32::MIN` and returns `f32::MIN` there). Exact: a
/// selection, no rounding.
pub fn max_pool2d(spec: &MaxPool2d, x: &[f32], x_dims: [usize; 4]) -> Result<Dense<f32>, Refusal> {
    let [n, c, h, w] = x_dims;
    length("pool input", elements(&x_dims), x.len())?;
    let [oh, ow] = out_hw([h, w], spec.window, spec.stride, [1, 1], spec.pads)?;
    let [xsn, xsc, xsh, xsw] = act_strides(spec.layout, x_dims);
    let [osn, osc, osh, osw] = act_strides(spec.layout, [n, c, oh, ow]);
    let mut out = vec![0f32; n * c * oh * ow];
    for b in 0..n {
        for oy in 0..oh {
            let y0 = (oy * spec.stride[0]) as isize - spec.pads[0] as isize;
            for ox in 0..ow {
                let x0 = (ox * spec.stride[1]) as isize - spec.pads[1] as isize;
                for ch in 0..c {
                    let mut m = f32::NEG_INFINITY;
                    for ky in 0..spec.window[0] {
                        let iy = y0 + ky as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..spec.window[1] {
                            let ix = x0 + kx as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let v = x[b * xsn + ch * xsc + iy as usize * xsh + ix as usize * xsw];
                            if m < v || (spec.nan == PoolNan::Propagate && v.is_nan()) {
                                m = v;
                            }
                        }
                    }
                    out[b * osn + ch * osc + oy * osh + ox * osw] = spec.activation.apply(m);
                }
            }
        }
    }
    Ok(Dense {
        shape: act_shape(spec.layout, [n, c, oh, ow]),
        data: out,
    })
}

/// Broadcast `a` and `b` (numpy rules) to a common shape for the f64-evaluated
/// binary operators.
pub(crate) fn broadcast_pair<'a>(
    a: &'a ArrayViewD<'a, f32>,
    b: &'a ArrayViewD<'a, f32>,
) -> Result<(ArrayViewD<'a, f32>, ArrayViewD<'a, f32>), Refusal> {
    crate::broadcastable(a.shape(), b.shape())?;
    let rank = a.ndim().max(b.ndim());
    let dim = |s: &[usize], d: usize| {
        let lead = rank - s.len();
        if d < lead {
            1
        } else {
            s[d - lead]
        }
    };
    // numpy rule: the extent is the one that is not 1. `max` would turn a
    // valid `0` against `1` into `1` and refuse an empty operand.
    let out: Vec<usize> = (0..rank)
        .map(|d| {
            let (x, y) = (dim(a.shape(), d), dim(b.shape(), d));
            if x == 1 {
                y
            } else {
                x
            }
        })
        .collect();
    let bad = || Refusal::Broadcast {
        lhs: a.shape().to_vec(),
        rhs: b.shape().to_vec(),
    };
    let av = a.broadcast(IxDyn(&out)).ok_or_else(bad)?;
    let bv = b.broadcast(IxDyn(&out)).ok_or_else(bad)?;
    Ok((av, bv))
}

/// `ArrayD` from a [`Dense`], for frontends that hold `ndarray` values.
pub fn to_array<T: Clone>(d: Dense<T>) -> ArrayD<T> {
    ArrayD::from_shape_vec(IxDyn(&d.shape), d.data).expect("Dense shape matches its buffer")
}

#[cfg(test)]
mod tests {
    use super::*;

    const NHWC: Layout = Layout::Nhwc;

    fn spec(layout: Layout, filter: FilterLayout) -> Conv2d {
        Conv2d {
            layout,
            filter,
            group: 1,
            stride: [1, 1],
            dilation: [1, 1],
            pads: [0; 4],
            activation: Activation::None,
        }
    }

    #[test]
    fn conv_accumulates_wide_and_rounds_once() {
        // 1e8 + 1 + 1 - 1e8 = 2 exactly; a sequential f32 sum gives 0.
        let x = [1.0f32; 4];
        let w = [1e8f32, 1.0, 1.0, -1e8];
        let y = conv2d(
            &spec(NHWC, FilterLayout::Ohwi),
            &x,
            [1, 4, 1, 1],
            Floats::F32(&w),
            [1, 4, 1, 1],
            None,
        )
        .unwrap();
        assert_eq!(y.shape, [1, 1, 1, 1]);
        assert_eq!(y.data, [2.0]);
    }

    #[test]
    fn conv_hand_values_bias_pad_stride_relu() {
        // 1x3x3x1 input 1..9, 2x2 filter [[1,0],[0,-1]], bias 0.5, pads [1,1,0,0], stride 2.
        let x: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let w = [1.0f32, 0.0, 0.0, -1.0];
        let mut s = spec(NHWC, FilterLayout::Ohwi);
        s.pads = [1, 1, 0, 0];
        s.stride = [2, 2];
        let b = [0.5f32];
        let y = conv2d(
            &s,
            &x,
            [1, 1, 3, 3],
            Floats::F32(&w),
            [1, 1, 2, 2],
            Some(Floats::F32(&b)),
        )
        .unwrap();
        // out 2x2. (0,0): taps (-1,-1)(-1,0)(0,-1)(0,0) -> x[0,0]*-1 = -1 + .5 = -0.5
        // (0,1): taps (-1,1)(-1,2)(0,1)(0,2): w[1][1]=-1 * x[0,2]=3 -> -3+.5=-2.5
        // (1,0): taps (1,-1)(1,0)(2,-1)(2,0): w00*x[1,-1]=oob, w01 0, w10 0, w11*x[2,0]=7 -> -7+.5 = -6.5
        // (1,1): taps (1,1)(1,2)(2,1)(2,2): 5 - 9 + .5 = -3.5
        assert_eq!(y.data, [-0.5, -2.5, -6.5, -3.5]);
        s.activation = Activation::Relu(NanPolicy::ToZero);
        let r = conv2d(
            &s,
            &x,
            [1, 1, 3, 3],
            Floats::F32(&w),
            [1, 1, 2, 2],
            Some(Floats::F32(&b)),
        )
        .unwrap();
        assert_eq!(r.data, [0.0; 4]);
    }

    #[test]
    fn conv_reads_binary16_weights_and_bias_in_place() {
        // weights 0.5, -2.0 (0x3800, 0xC000), bias 1.0 (0x3C00).
        let w = [0x3800u16, 0xC000];
        let b = [0x3C00u16];
        let x = [4.0f32, 1.0, 2.0, -3.0];
        let mut s = spec(NHWC, FilterLayout::Ohwi);
        s.activation = Activation::Relu(NanPolicy::ToZero);
        // NHWC pixels (h0: [4, 1], h1: [2, -3]); a 1x1 filter over 2 channels.
        let y = conv2d(
            &s,
            &x,
            [1, 2, 2, 1],
            Floats::F16(&w),
            [1, 2, 1, 1],
            Some(Floats::F16(&b)),
        )
        .unwrap();
        // 4*0.5 + 1*-2 + 1 = 1; 2*0.5 + -3*-2 + 1 = 8.
        assert_eq!(y.data, [1.0, 8.0]);
    }

    #[test]
    fn f16_weight_path_equals_the_widened_f32_path_exactly() {
        // A mixed-magnitude binary16 filter, including a subnormal.
        let bits: Vec<u16> = (0..2 * 3 * 3 * 2)
            .map(|i| match i % 5 {
                0 => 0x3555,
                1 => 0xB9A3,
                2 => 0x0001, // smallest subnormal
                3 => 0x7BFF, // 65504
                _ => 0x2E66,
            })
            .collect();
        let wide: Vec<f32> = bits.iter().map(|&b| F16(b).to_f32()).collect();
        let x: Vec<f32> = (0..4 * 4 * 2).map(|i| (i as f32 * 0.37).sin()).collect();
        let bias = [0x3C00u16, 0xB800];
        let bias_wide: Vec<f32> = bias.iter().map(|&b| F16(b).to_f32()).collect();
        let mut s = spec(NHWC, FilterLayout::Ohwi);
        s.pads = [1, 1, 1, 1];
        let a = conv2d(
            &s,
            &x,
            [1, 2, 4, 4],
            Floats::F16(&bits),
            [2, 2, 3, 3],
            Some(Floats::F16(&bias)),
        )
        .unwrap();
        let b = conv2d(
            &s,
            &x,
            [1, 2, 4, 4],
            Floats::F32(&wide),
            [2, 2, 3, 3],
            Some(Floats::F32(&bias_wide)),
        )
        .unwrap();
        let ab: Vec<u32> = a.data.iter().map(|v| v.to_bits()).collect();
        let bb: Vec<u32> = b.data.iter().map(|v| v.to_bits()).collect();
        assert_eq!(ab, bb);
    }

    fn nhwc_to_nchw(x: &[f32], [n, c, h, w]: [usize; 4]) -> Vec<f32> {
        let mut o = vec![0.0; x.len()];
        for b in 0..n {
            for y in 0..h {
                for xx in 0..w {
                    for ch in 0..c {
                        o[((b * c + ch) * h + y) * w + xx] = x[((b * h + y) * w + xx) * c + ch];
                    }
                }
            }
        }
        o
    }

    fn ohwi_to_oihw(f: &[f32], [o, c, kh, kw]: [usize; 4]) -> Vec<f32> {
        let mut r = vec![0.0; f.len()];
        for oc in 0..o {
            for y in 0..kh {
                for x in 0..kw {
                    for ch in 0..c {
                        r[((oc * c + ch) * kh + y) * kw + x] = f[((oc * kh + y) * kw + x) * c + ch];
                    }
                }
            }
        }
        r
    }

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    }

    #[test]
    fn nchw_and_nhwc_give_identical_bits_for_every_group_stride_pad_dilation() {
        for &(group, c, o, stride, dil, pads) in &[
            (
                1usize,
                3usize,
                4usize,
                [1usize, 1usize],
                [1usize, 1usize],
                [0usize; 4],
            ),
            (1, 3, 4, [2, 1], [1, 1], [1, 2, 0, 1]),
            (3, 3, 6, [1, 2], [1, 1], [1, 1, 1, 1]),
            (2, 4, 6, [1, 1], [2, 1], [2, 1, 2, 1]),
            (3, 3, 3, [1, 1], [1, 1], [1, 1, 1, 1]),
        ] {
            let (n, h, w, kh, kw) = (2usize, 9usize, 7usize, 3usize, 2usize);
            let cg = c / group;
            let x = pseudo(n * h * w * c, 1);
            let f = pseudo(o * kh * kw * cg, 2);
            let bias = pseudo(o, 3);
            let mut s = spec(Layout::Nhwc, FilterLayout::Ohwi);
            s.group = group;
            s.stride = stride;
            s.dilation = dil;
            s.pads = pads;
            let a = conv2d(
                &s,
                &x,
                [n, c, h, w],
                Floats::F32(&f),
                [o, cg, kh, kw],
                Some(Floats::F32(&bias)),
            )
            .unwrap();
            let xn = nhwc_to_nchw(&x, [n, c, h, w]);
            let fo = ohwi_to_oihw(&f, [o, cg, kh, kw]);
            s.layout = Layout::Nchw;
            s.filter = FilterLayout::Oihw;
            let b = conv2d(
                &s,
                &xn,
                [n, c, h, w],
                Floats::F32(&fo),
                [o, cg, kh, kw],
                Some(Floats::F32(&bias)),
            )
            .unwrap();
            let [_, oh, ow, _] = a.shape[..] else {
                unreachable!()
            };
            assert_eq!(b.shape, [n, o, oh, ow]);
            let a_nchw = nhwc_to_nchw(&a.data, [n, o, oh, ow]);
            let ab: Vec<u32> = a_nchw.iter().map(|v| v.to_bits()).collect();
            let bb: Vec<u32> = b.data.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                ab, bb,
                "group {group} stride {stride:?} dilation {dil:?} pads {pads:?}"
            );
        }
    }

    #[test]
    fn depthwise_hwo_with_multiplier_matches_grouped_ohwi() {
        let (n, h, w, c, mult, kh, kw) = (1usize, 5usize, 6usize, 3usize, 2usize, 3usize, 3usize);
        let o = c * mult;
        let x = pseudo(n * h * w * c, 7);
        let hwo = pseudo(kh * kw * o, 8); // [1, kh, kw, o]
                                          // The same filter as grouped OHWI [o, kh, kw, 1].
        let mut ohwi = vec![0.0; o * kh * kw];
        for oc in 0..o {
            for k in 0..kh * kw {
                ohwi[oc * kh * kw + k] = hwo[k * o + oc];
            }
        }
        let mut s = spec(NHWC, FilterLayout::Hwo);
        s.group = c;
        s.pads = [1, 1, 1, 1];
        let a = conv2d(
            &s,
            &x,
            [n, c, h, w],
            Floats::F32(&hwo),
            [o, 1, kh, kw],
            None,
        )
        .unwrap();
        s.filter = FilterLayout::Ohwi;
        let b = conv2d(
            &s,
            &x,
            [n, c, h, w],
            Floats::F32(&ohwi),
            [o, 1, kh, kw],
            None,
        )
        .unwrap();
        assert_eq!(a, b);
        // Hand check one output: channel oc reads input channel oc / mult.
        let mut want = 0f64;
        for ky in 0..kh {
            for kx in 0..kw {
                let (iy, ix) = (2 + ky as isize - 1, 3 + kx as isize - 1);
                if (0..h as isize).contains(&iy) && (0..w as isize).contains(&ix) {
                    want += f64::from(x[(iy as usize * w + ix as usize) * c + 1])
                        * f64::from(hwo[(ky * kw + kx) * o + 3]);
                }
            }
        }
        assert_eq!(a.data[(2 * w + 3) * o + 3], want as f32);
    }

    #[test]
    fn conv_blocks_agree_across_the_block_boundary() {
        // 1 x 20 pixels (more than BLOCK), 1x1 conv with two filters.
        let x: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let w = [2.0f32, -1.0];
        let y = conv2d(
            &spec(NHWC, FilterLayout::Ohwi),
            &x,
            [1, 1, 1, 20],
            Floats::F32(&w),
            [2, 1, 1, 1],
            None,
        )
        .unwrap();
        for i in 0..20 {
            assert_eq!(
                (y.data[2 * i], y.data[2 * i + 1]),
                (2.0 * i as f32, -(i as f32))
            );
        }
    }

    #[test]
    fn conv_refuses_bad_shapes_typed() {
        let x = [0f32; 8];
        let w = [0f32; 2];
        let s = spec(NHWC, FilterLayout::Ohwi);
        assert!(matches!(
            conv2d(
                &Conv2d { group: 0, ..s },
                &x,
                [1, 2, 2, 2],
                Floats::F32(&w),
                [1, 2, 1, 1],
                None
            ),
            Err(Refusal::ZeroParameter("group"))
        ));
        assert!(matches!(
            conv2d(
                &Conv2d { group: 2, ..s },
                &x,
                [1, 2, 2, 2],
                Floats::F32(&w),
                [1, 2, 1, 1],
                None
            ),
            Err(Refusal::Group { .. })
        ));
        assert!(matches!(
            conv2d(
                &s,
                &x,
                [1, 2, 2, 2],
                Floats::F32(&w[..1]),
                [1, 2, 1, 1],
                None
            ),
            Err(Refusal::Length { .. })
        ));
        assert!(matches!(
            conv2d(
                &Conv2d {
                    stride: [0, 1],
                    ..s
                },
                &x,
                [1, 2, 2, 2],
                Floats::F32(&w),
                [1, 2, 1, 1],
                None
            ),
            Err(Refusal::ZeroParameter("stride"))
        ));
        assert!(matches!(
            conv2d(
                &s,
                &x,
                [1, 2, 2, 2],
                Floats::F32(&[0.0; 18]),
                [1, 2, 3, 3],
                None
            ),
            Err(Refusal::Window { .. })
        ));
    }

    #[test]
    fn dilation_skips_taps() {
        // 1x1x5 row, kernel width 2 dilation 2: out[i] = x[i] + x[i+2].
        let x = [1.0f32, 2.0, 4.0, 8.0, 16.0];
        let w = [1.0f32, 1.0];
        let mut s = spec(NHWC, FilterLayout::Ohwi);
        s.dilation = [1, 2];
        let y = conv2d(&s, &x, [1, 1, 1, 5], Floats::F32(&w), [1, 1, 1, 2], None).unwrap();
        assert_eq!(y.data, [5.0, 10.0, 20.0]);
    }

    #[test]
    fn reductions_use_a_wide_accumulator_and_keep_dims() {
        let x = [1e8f32, 1.0, 1.0, -1e8];
        let s = reduce_sum_f32(&x, &[4], &[0], false).unwrap();
        assert_eq!(
            (s.shape.as_slice(), s.data.as_slice()),
            (&[][..], &[2.0][..])
        );
        assert_eq!(reduce_mean_f32(&x, &[4], &[-1], true).unwrap().data, [0.5]);
        assert_eq!(reduce_mean_f32(&x, &[4], &[0], true).unwrap().shape, [1]);
        // 2x3, reduce axis 0 and axis 1.
        let m = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let r0 = reduce_sum_f32(&m, &[2, 3], &[0], false).unwrap();
        assert_eq!(
            (r0.shape.as_slice(), r0.data.as_slice()),
            (&[3][..], &[5.0, 7.0, 9.0][..])
        );
        let r1 = reduce_mean_f32(&m, &[2, 3], &[1], true).unwrap();
        assert_eq!(
            (r1.shape.as_slice(), r1.data.as_slice()),
            (&[2, 1][..], &[2.0, 5.0][..])
        );
        let all = reduce_sum_f32(&m, &[2, 3], &[0, 1], false).unwrap();
        assert_eq!(all.data, [21.0]);
        // A sequential f32 sum loses the 2.
        let seq = x.iter().fold(0f32, |a, &v| a + v);
        assert_eq!(seq, 0.0);
    }

    #[test]
    fn reductions_refuse_typed() {
        assert_eq!(
            reduce_sum_f32(&[0.0; 4], &[2, 2], &[2], false),
            Err(Refusal::AxisOutOfRange { axis: 2, rank: 2 })
        );
        assert_eq!(
            reduce_sum_f32(&[0.0; 4], &[2, 2], &[-3], false),
            Err(Refusal::AxisOutOfRange { axis: -3, rank: 2 })
        );
        assert_eq!(
            reduce_mean_f32(&[], &[0, 3], &[0], false),
            Err(Refusal::EmptyReduction)
        );
        assert!(matches!(
            reduce_sum_f32(&[0.0; 3], &[2, 2], &[0], false),
            Err(Refusal::Length { .. })
        ));
    }

    #[test]
    fn relu_nan_and_negative_zero_policies() {
        let x = [-1.0f32, -0.0, 2.0, f32::NAN, 0.0];
        let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(relu(&x, NanPolicy::ToZero)),
            [0.0f32, 0.0, 2.0, 0.0, 0.0].map(f32::to_bits),
            "TFLite: negative, -0.0 and NaN all become +0.0"
        );
        let keep = relu(&x, NanPolicy::Keep);
        assert_eq!(keep[0].to_bits(), 0f32.to_bits());
        assert_eq!(keep[1].to_bits(), 0f32.to_bits(), "-0.0 reads as +0.0");
        assert_eq!(keep[2], 2.0);
        assert!(keep[3].is_nan(), "ONNX: NaN is kept");
        assert_eq!(keep[4].to_bits(), 0f32.to_bits());
    }

    #[test]
    fn prelu_edges_and_broadcast() {
        let x = [-2.0f32, -0.0, 3.0, f32::NAN];
        let a = [0.5f32, 9.0, 9.0, 9.0];
        let y = prelu(&x, &[1, 1, 4], Floats::F32(&a), &[1, 1, 4])
            .unwrap()
            .data;
        assert_eq!(y[0], -1.0);
        assert_eq!(y[1].to_bits(), (-0.0f32).to_bits(), "-0.0 >= 0 stays");
        assert_eq!(y[2], 3.0);
        assert!(y[3].is_nan());
        // Slope broadcast over the last axis, binary16 (0x3800 = 0.5, 0xC000 = -2).
        let h = [0x3800u16, 0xC000];
        let y = prelu(&[-4.0, -4.0, -8.0, -8.0], &[2, 2], Floats::F16(&h), &[2]).unwrap();
        assert_eq!(y.data, [-2.0, 8.0, -4.0, 16.0]);
        assert!(matches!(
            prelu(&x, &[1, 1, 4], Floats::F32(&[1.0; 3]), &[3]),
            Err(Refusal::Broadcast { .. })
        ));
    }

    #[test]
    fn pad_constant_per_side_and_passthrough() {
        let x = [1.0f32, -0.0];
        let y = pad(&x, &[1, 2], &[[1, 0], [1, 2]], 0.0).unwrap();
        assert_eq!(y.shape, [2, 5]);
        assert_eq!(&y.data[..5], &[0.0; 5]);
        assert_eq!(y.data[6], 1.0);
        assert_eq!(y.data[7].to_bits(), (-0.0f32).to_bits());
        assert_eq!(&y.data[8..], &[0.0; 2]);
        // A non-zero constant, and binary16 storage staying binary16.
        let h = pad(&[0x3C00u16, 0x7E01], &[2], &[[2, 1]], 0xBEEF).unwrap();
        assert_eq!(h.data, [0xBEEF, 0xBEEF, 0x3C00, 0x7E01, 0xBEEF]);
        let nan = pad(&[f32::from_bits(0x7FC0_1234)], &[1], &[[1, 1]], 5.0).unwrap();
        assert_eq!(
            nan.data[1].to_bits(),
            0x7FC0_1234,
            "NaN payload passes through"
        );
        assert!(matches!(
            pad(&x, &[1, 2], &[[1, 0]], 0.0),
            Err(Refusal::Rank { .. })
        ));
    }

    fn pool(
        layout: Layout,
        nan: PoolNan,
        act: Activation,
        pads: [usize; 4],
        win: [usize; 2],
        stride: [usize; 2],
    ) -> MaxPool2d {
        MaxPool2d {
            layout,
            window: win,
            stride,
            pads,
            nan,
            activation: act,
        }
    }

    #[test]
    fn max_pool_nan_zero_and_window_clipping() {
        // SAME-style: 2x2 input, 2x2 window, stride 2, pads cover nothing extra.
        let x = [1.0f32, f32::NAN, -5.0, 2.0];
        let p = pool(
            NHWC,
            PoolNan::Ignore,
            Activation::None,
            [0; 4],
            [2, 2],
            [2, 2],
        );
        assert_eq!(max_pool2d(&p, &x, [1, 1, 2, 2]).unwrap().data, [2.0]);
        let q = pool(
            NHWC,
            PoolNan::Propagate,
            Activation::None,
            [0; 4],
            [2, 2],
            [2, 2],
        );
        assert!(max_pool2d(&q, &x, [1, 1, 2, 2]).unwrap().data[0].is_nan());
        // All-NaN window under Ignore: -inf (TFLite reference: f32::MIN).
        let one = pool(
            NHWC,
            PoolNan::Ignore,
            Activation::None,
            [0; 4],
            [1, 1],
            [1, 1],
        );
        assert_eq!(
            max_pool2d(&one, &[f32::NAN], [1, 1, 1, 1]).unwrap().data,
            [f32::NEG_INFINITY]
        );
        // A -inf window stays -inf (not f32::MIN).
        assert_eq!(
            max_pool2d(&one, &[f32::NEG_INFINITY], [1, 1, 1, 1])
                .unwrap()
                .data,
            [f32::NEG_INFINITY]
        );
        // First of -0.0 / +0.0 wins (strict greater).
        let z = pool(
            NHWC,
            PoolNan::Ignore,
            Activation::None,
            [0; 4],
            [1, 2],
            [1, 1],
        );
        assert_eq!(
            max_pool2d(&z, &[-0.0, 0.0], [1, 1, 1, 2]).unwrap().data[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(
            max_pool2d(&z, &[0.0, -0.0], [1, 1, 1, 2]).unwrap().data[0].to_bits(),
            0f32.to_bits()
        );
        // Padding taps are skipped, not read as 0: all-negative window stays negative.
        let pad = pool(
            NHWC,
            PoolNan::Ignore,
            Activation::None,
            [1, 1, 0, 0],
            [2, 2],
            [2, 2],
        );
        assert_eq!(
            max_pool2d(&pad, &[-3.0], [1, 1, 1, 1]).unwrap().data,
            [-3.0]
        );
        // Fused ReLU.
        let r = pool(
            NHWC,
            PoolNan::Ignore,
            Activation::Relu(NanPolicy::ToZero),
            [0; 4],
            [1, 2],
            [1, 1],
        );
        assert_eq!(
            max_pool2d(&r, &[-3.0, -4.0], [1, 1, 1, 2]).unwrap().data,
            [0.0]
        );
    }

    #[test]
    fn max_pool_layouts_agree() {
        let (n, c, h, w) = (2usize, 3usize, 6usize, 5usize);
        let x = pseudo(n * h * w * c, 11);
        let xn = nhwc_to_nchw(&x, [n, c, h, w]);
        let a = max_pool2d(
            &pool(
                NHWC,
                PoolNan::Ignore,
                Activation::None,
                [1, 0, 1, 1],
                [3, 2],
                [2, 2],
            ),
            &x,
            [n, c, h, w],
        )
        .unwrap();
        let b = max_pool2d(
            &pool(
                Layout::Nchw,
                PoolNan::Ignore,
                Activation::None,
                [1, 0, 1, 1],
                [3, 2],
                [2, 2],
            ),
            &xn,
            [n, c, h, w],
        )
        .unwrap();
        let [_, oh, ow, _] = a.shape[..] else {
            unreachable!()
        };
        assert_eq!(nhwc_to_nchw(&a.data, [n, c, oh, ow]), b.data);
    }

    #[test]
    fn same_padding_gives_every_stride_one_window() {
        use AutoPad::{NotSet, SameLower, SameUpper, Valid};
        // Extent 5, window 4, stride 1: three elements, the odd one last or first.
        let one = |mode: AutoPad, n, span, s| {
            let p = mode.pads(&[0; 4], &[n, 1], &[span, 1], &[s, 1]).unwrap();
            assert_eq!((p[1], p[3]), (0, 0));
            assert_eq!(
                mode.pads(&[0; 2], &[n], &[span], &[s]).unwrap(),
                [p[0], p[2]]
            );
            (p[0], p[2])
        };
        assert_eq!(one(SameUpper, 5, 4, 1), (1, 2));
        assert_eq!(one(SameLower, 5, 4, 1), (2, 1));
        assert_eq!(one(Valid, 5, 4, 1), (0, 0));
        // A window narrower than its stride never crops.
        assert_eq!(one(SameUpper, 7, 1, 4), (0, 0));
        assert_eq!(one(SameUpper, 0, 3, 2), (0, 0));
        for (n, span, s) in
            (1..12).flat_map(|n| (1..6).flat_map(move |span| (1..6).map(move |s| (n, span, s))))
        {
            for mode in [SameUpper, SameLower] {
                let (a, b) = one(mode, n, span, s);
                assert_eq!((n + a + b - span) / s + 1, n.div_ceil(s), "{n} {span} {s}");
                assert!(a.abs_diff(b) <= 1);
            }
        }
        let pads = |mode: AutoPad, p: &[usize]| mode.pads(p, &[5; 2], &[3; 2], &[1; 2]);
        assert_eq!(pads(NotSet, &[1, 2, 3, 4]).unwrap(), [1, 2, 3, 4]);
        assert!(pads(Valid, &[1, 0, 0, 0]).is_err());
        assert!(pads(SameUpper, &[0, 0, 0, 1]).is_err());
        assert!(pads(SameUpper, &[0, 0]).is_err());
        assert_eq!(AutoPad::parse("SAME"), None);
    }
}
