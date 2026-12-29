//! ONNX 8-bit linear quantization over `ndarray`'s integer GEMM dispatcher.
//! External `scale` and `zero_point` values are read from the node arguments
//! only: nothing here selects, calibrates or rounds an internal scale (unlike
//! `ndarray`'s `quantize_f32_to_*` or TFLite's multiplier requantizer).
//!
//! Zero-point corrections use row sums, column sums and the contraction
//! multiplicity `K` in `Z / 2^32 Z`:
//! `sum((a - za)(b - zb)) = gemm(a, b) - zb*sum_a - za*sum_b + K*za*zb`
//! modulo 2^32. Corrections therefore cost O(M + N) sums plus O(M*N) wrapping
//! `i32` operations rather than O(M*N*K) per-element subtractions, and
//! accumulation wraps in 32 bits (ORT wraps the same way; measured on K=200,000).

use ndarray::{ArrayD, ArrayViewD, IxDyn};

use crate::Refusal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EightBit {
    U8,
    I8,
}

impl EightBit {
    pub fn bounds(self) -> (f32, f32) {
        match self {
            Self::U8 => (0.0, 255.0),
            Self::I8 => (-128.0, 127.0),
        }
    }
}

pub enum Codes {
    U8(ArrayD<u8>),
    I8(ArrayD<i8>),
}

pub fn codes_to_output(codes: ArrayD<i32>, out: EightBit) -> Codes {
    match out {
        EightBit::U8 => Codes::U8(codes.mapv(|v| v as u8)),
        EightBit::I8 => Codes::I8(codes.mapv(|v| v as i8)),
    }
}

fn check_vec_len(a: &[usize], expected: usize, what: &'static str) -> Result<(), Refusal> {
    let got: usize = a.iter().product();
    if got == expected {
        Ok(())
    } else {
        Err(Refusal::Length {
            what,
            expected,
            got,
        })
    }
}

fn check_data_len(len: usize, shape: &[usize], what: &'static str) -> Result<(), Refusal> {
    let expected: usize = shape.iter().product();
    if len == expected {
        Ok(())
    } else {
        Err(Refusal::Length {
            what,
            expected,
            got: len,
        })
    }
}

/// A scalar (0-d or one-element) positive finite scale from node inputs.
pub fn scalar_scale(s: ArrayViewD<'_, f32>) -> Result<f32, Refusal> {
    if s.len() != 1 {
        return Err(Refusal::Length {
            what: "scalar scale",
            expected: 1,
            got: s.len(),
        });
    }
    let v = s.iter().next().copied().unwrap_or(0.0);
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(Refusal::ZeroParameter("scale"))
    }
}

fn axis_index(axis: i64, rank: usize) -> Result<usize, Refusal> {
    if rank == 0 {
        return Err(Refusal::AxisOutOfRange { axis, rank });
    }
    let r = rank as i64;
    (-r..r)
        .contains(&axis)
        .then(|| axis.rem_euclid(r) as usize)
        .ok_or(Refusal::AxisOutOfRange { axis, rank })
}

/// Per-tensor (`scale` has 1 element) or per-axis (`scale` is 1-D `[D_axis]`).
struct AxisParams {
    scale: Vec<f32>,
    zp: Vec<i32>,
    scalar: bool,
    dim: usize,
}

fn axis_params(
    scale: &[f32],
    scale_shape: &[usize],
    zp: Option<Vec<i32>>,
    x_shape: &[usize],
    axis: i64,
) -> Result<AxisParams, Refusal> {
    check_vec_len(scale_shape, scale.len(), "scale")?;
    if scale_shape == [1] || scale_shape.is_empty() {
        if zp.as_ref().is_some_and(|z| z.len() != 1) {
            return Err(Refusal::Broadcast {
                lhs: zp.map_or(vec![0], |z| vec![z.len()]),
                rhs: scale_shape.to_vec(),
            });
        }
        let sv = scale[0];
        if !sv.is_finite() || sv <= 0.0 {
            return Err(Refusal::ZeroParameter("scale"));
        }
        let z0 = zp.map_or(0, |z| z[0]);
        return Ok(AxisParams {
            scale: vec![sv],
            zp: vec![z0],
            scalar: true,
            dim: 1,
        });
    }
    let ax = axis_index(axis, x_shape.len())?;
    if scale_shape.len() != 1 || scale_shape[0] != x_shape.get(ax).copied().unwrap_or(0) {
        return Err(Refusal::Broadcast {
            lhs: scale_shape.to_vec(),
            rhs: x_shape.get(ax).map_or_else(Vec::new, |d| vec![*d]),
        });
    }
    if zp.as_ref().is_some_and(|z| z.len() != scale.len()) {
        return Err(Refusal::Broadcast {
            lhs: zp.map_or(vec![0], |z| vec![z.len()]),
            rhs: scale_shape.to_vec(),
        });
    }
    if scale.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(Refusal::ZeroParameter("scale"));
    }
    let zpv = zp.unwrap_or_else(|| vec![0; scale.len()]);
    Ok(AxisParams {
        scale: scale.to_vec(),
        zp: zpv,
        scalar: false,
        dim: x_shape[ax],
    })
}

/// `clamp(round_ties_even(q) + zp)`. NaN is the substrate's `-0` (Codec9:
/// presence 0, magnitude 0), so it takes the code of zero, the zero point, and
/// no code of a real value. ONNX leaves NaN open; ONNX Runtime 1.32 gives the
/// lowest code, a real extreme.
fn code(q: f32, zp: f32, lo: f32, hi: f32) -> i32 {
    let q = if q.is_nan() { -0.0 } else { q };
    (q.round_ties_even() + zp).clamp(lo, hi) as i32
}

/// Quantize `x` to u8 or i8 codes (`y = saturate(round_ties_even(x / scale) + zp)`).
/// NaN gives the zero point, see [`code`]. An 8-bit ONNX code cannot say "missing";
/// Codec9 can.
/// Returns widened i32 codes, narrowed by [`codes_to_output`].
pub fn quantize_linear(
    x: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    zp: Option<Vec<i32>>,
    axis: i64,
    block_size: usize,
    out: EightBit,
) -> Result<ArrayD<i32>, Refusal> {
    let (lo, hi) = out.bounds();
    let xv: Vec<f32> = x.iter().copied().collect();
    let mut codes = Vec::with_capacity(x.len());
    if block_size > 0 {
        let sv: Vec<f32> = scale.iter().copied().collect();
        let at = block_params(
            &sv,
            scale.shape(),
            zp.as_deref(),
            x.shape(),
            axis,
            block_size,
        )?;
        for (i, &v) in xv.iter().enumerate() {
            let k = at.index(i);
            let z = zp.as_ref().map_or(0.0, |z| z[k] as f32);
            codes.push(code(v / sv[k], z, lo, hi));
        }
        return ArrayD::from_shape_vec(IxDyn(x.shape()), codes)
            .map_err(|_| Refusal::EmptyReduction);
    }
    let sv: Vec<f32> = scale.iter().copied().collect();
    let sc = axis_params(&sv, scale.shape(), zp, x.shape(), axis)?;
    let ax = if sc.scalar {
        0
    } else {
        axis_index(axis, x.shape().len())?
    };
    let inner = x
        .shape()
        .get(ax + 1..)
        .unwrap_or(&[])
        .iter()
        .product::<usize>();
    for (i, &v) in xv.iter().enumerate() {
        let idx = if sc.scalar {
            0
        } else {
            (i / inner.max(1)) % sc.dim.max(1)
        };
        codes.push(code(v / sc.scale[idx], sc.zp[idx] as f32, lo, hi));
    }
    ArrayD::from_shape_vec(IxDyn(x.shape()), codes).map_err(|_| Refusal::EmptyReduction)
}

/// Which scale an element takes when `axis` is quantized in blocks.
struct Blocks {
    /// Elements below `axis`.
    inner: usize,
    /// Length of `axis`.
    dim: usize,
    /// Elements of `axis` that share a scale; the last block may be shorter.
    size: usize,
}

impl Blocks {
    fn index(&self, i: usize) -> usize {
        let (row, below) = (i / self.inner, i % self.inner);
        let blocks = self.dim.div_ceil(self.size);
        ((row / self.dim) * blocks + (row % self.dim) / self.size) * self.inner + below
    }
}

/// `scale` and `zp` have `x`'s shape, with `axis` counted in blocks.
fn block_params(
    scale: &[f32],
    scale_shape: &[usize],
    zp: Option<&[i32]>,
    shape: &[usize],
    axis: i64,
    size: usize,
) -> Result<Blocks, Refusal> {
    let ax = axis_index(axis, shape.len())?;
    let mut want = shape.to_vec();
    want[ax] = shape[ax].div_ceil(size);
    if scale_shape != want {
        return Err(Refusal::Broadcast {
            lhs: scale_shape.to_vec(),
            rhs: want,
        });
    }
    check_data_len(scale.len(), &want, "block scale")?;
    if let Some(z) = zp {
        check_data_len(z.len(), &want, "block zero point")?;
    }
    if scale.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(Refusal::ZeroParameter("scale"));
    }
    Ok(Blocks {
        inner: shape[ax + 1..].iter().product(),
        dim: shape[ax],
        size,
    })
}

/// Dequantize codes (`u8`, `i8` or `int32` widened to i32): `(x - zp) * scale`
/// subtracting in i64 (exact for i32 codes and zero points) and multiplying once in f32.
/// With a `block_size` other than 0, `scale` and `zp` have `x`'s shape, with
/// `axis` counted in blocks.
pub fn dequantize_linear(
    x: &[i32],
    x_shape: &[usize],
    scale: &[f32],
    scale_shape: &[usize],
    zp: Option<Vec<i32>>,
    axis: i64,
    block_size: usize,
) -> Result<ArrayD<f32>, Refusal> {
    check_data_len(x.len(), x_shape, "dequantize x")?;
    let one = |v: i32, zp: i32, scale: f32| ((i64::from(v) - i64::from(zp)) as f32) * scale;
    if block_size > 0 {
        let at = block_params(scale, scale_shape, zp.as_deref(), x_shape, axis, block_size)?;
        let out = x.iter().enumerate().map(|(i, &v)| {
            let k = at.index(i);
            one(v, zp.as_ref().map_or(0, |z| z[k]), scale[k])
        });
        return ArrayD::from_shape_vec(IxDyn(x_shape), out.collect())
            .map_err(|_| Refusal::EmptyReduction);
    }
    let params = axis_params(scale, scale_shape, zp, x_shape, axis)?;
    let ax = if params.scalar {
        0
    } else {
        axis_index(axis, x_shape.len())?
    };
    let inner = x_shape
        .get(ax + 1..)
        .unwrap_or(&[])
        .iter()
        .product::<usize>()
        .max(1);
    let out: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let idx = if params.scalar {
                0
            } else {
                (i / inner) % params.dim.max(1)
            };
            one(v, params.zp[idx], params.scale[idx])
        })
        .collect();
    ArrayD::from_shape_vec(IxDyn(x_shape), out).map_err(|_| Refusal::EmptyReduction)
}

/// `DynamicQuantizeLinear` (uint8): returns `(y, scale, zp)`. Range contains 0;
/// an all-zero input has scale `1.0` and zero point `0` (verified on ORT 1.32).
/// `scale = (rmax - rmin) / 255`, `zp = clamp(round_ties_even((0 - min_x)/scale), 0, 255)`.
/// A range so small or so large that `scale` is 0 or infinite in f32 is refused:
/// no code could be dequantized with it.
pub fn dynamic_quantize_linear(x: ArrayViewD<'_, f32>) -> Result<(ArrayD<u8>, f32, u8), Refusal> {
    if x.is_empty() {
        return Err(Refusal::EmptyReduction);
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    for &v in x.iter() {
        if !v.is_finite() {
            return Err(Refusal::ZeroParameter(
                "non-finite DynamicQuantizeLinear input",
            ));
        }
        min_x = min_x.min(v);
        max_x = max_x.max(v);
    }
    let rmin = 0.0f32.min(min_x);
    let rmax = 0.0f32.max(max_x);
    if rmax == rmin {
        return Ok((ArrayD::from_elem(x.raw_dim(), 0u8), 1.0, 0));
    }
    let scale = (rmax - rmin) / 255.0f32;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Refusal::ZeroParameter(
            "DynamicQuantizeLinear scale (input range outside f32)",
        ));
    }
    let izp = (0.0f32 - min_x / scale).clamp(0.0, 255.0).round_ties_even();
    let zp_u8 = izp as u8;
    let out: Vec<u8> = x
        .iter()
        .map(|&v| ((v / scale).round_ties_even() + izp).clamp(0.0, 255.0) as u8)
        .collect();
    Ok((
        ArrayD::from_shape_vec(x.raw_dim(), out).map_err(|_| Refusal::EmptyReduction)?,
        scale,
        zp_u8,
    ))
}

/// Zero-point-corrected 2-D `u8 x i8 -> i32` integer product through
/// `ndarray::backend::gemm_i8` (`a_u8` is `M x K` row-major, `b_i8` is `K x N`
/// row-major, already in the machine domains). `za_eff` (length M or 1) and
/// `zb_eff` (length N or 1) are the matching effective zero points in those
/// machine domains.
pub fn corrected_gemm_u8_i8(
    a_u8: &[u8],
    b_i8: &[i8],
    m: usize,
    n: usize,
    k: usize,
    za_eff: &[i32],
    zb_eff: &[i32],
) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    ndarray::backend::gemm_i8(a_u8, b_i8, &mut c, m, n, k);
    let zav = if za_eff.len() == 1 {
        vec![za_eff[0]; m]
    } else {
        za_eff.to_vec()
    };
    let zbv = if zb_eff.len() == 1 {
        vec![zb_eff[0]; n]
    } else {
        zb_eff.to_vec()
    };
    let mut sum_a = vec![0i32; m];
    for (i, row) in a_u8.chunks_exact(k).enumerate() {
        sum_a[i] = row.iter().fold(0i32, |s, &v| s.wrapping_add(i32::from(v)));
    }
    let mut sum_b = vec![0i32; n];
    for row in b_i8.chunks_exact(n) {
        for (j, &v) in row.iter().enumerate() {
            sum_b[j] = sum_b[j].wrapping_add(i32::from(v));
        }
    }
    let k32 = k as i32;
    for i in 0..m {
        let za = zav[i];
        for j in 0..n {
            // Multiplicity K joins the two zero points once per dot product.
            let zb = zbv[j];
            let corr = k32
                .wrapping_mul(za)
                .wrapping_mul(zb)
                .wrapping_sub(zb.wrapping_mul(sum_a[i]))
                .wrapping_sub(za.wrapping_mul(sum_b[j]));
            c[i * n + j] = c[i * n + j].wrapping_add(corr);
        }
    }
    c
}

fn to_a_u8(v: i32, kind: EightBit) -> u8 {
    match kind {
        EightBit::U8 => v as u8,
        EightBit::I8 => (v + 128) as u8,
    }
}

fn to_b_i8(v: i32, kind: EightBit) -> i8 {
    match kind {
        EightBit::I8 => v as i8,
        EightBit::U8 => (v - 128) as i8,
    }
}

fn shift_z(z: i32, kind: EightBit, is_a: bool) -> i32 {
    match (kind, is_a) {
        (EightBit::I8, true) => z + 128,
        (EightBit::U8, false) => z - 128,
        _ => z,
    }
}

/// A zero point as ONNX passes it: its shape and its codes.
pub type ZeroPoint = Shaped<i32>;

/// The shape and values of a quantization parameter.
pub type Shaped<T> = (Vec<usize>, Vec<T>);

/// The effective zero points of all `batches` matrices, `len` each. ONNX allows
/// one code, a vector `[len]` shared by the batch, or the full shape `nd` of the
/// operand with 1 in the summed dimension.
fn batch_zero_points(
    zp: Option<ZeroPoint>,
    batches: usize,
    len: usize,
    nd: &[usize],
    shift: impl Fn(i32) -> i32,
    what: &'static str,
) -> Result<Vec<i32>, Refusal> {
    let (shape, z) = zp.unwrap_or_else(|| (vec![], vec![0]));
    check_data_len(z.len(), &shape, what)?;
    let z: Vec<i32> = z.into_iter().map(shift).collect();
    if z.len() == 1 {
        Ok(vec![z[0]; batches * len])
    } else if shape == [len] {
        Ok(z.repeat(batches))
    } else if shape == nd {
        Ok(z)
    } else {
        Err(Refusal::Broadcast {
            lhs: shape,
            rhs: nd.to_vec(),
        })
    }
}

/// `MatMulInteger` for `A [.., M, K]` and `B [.., K, N]` of rank 2 or more, each
/// `u8` or `i8` (given as widened i32 codes plus their code type). The leading
/// dimensions broadcast as in numpy. Returns exact wrapping i32 codes.
///
/// `a_zero_point` is one code, `[M]` or `[.., M, 1]`; `b_zero_point` is one
/// code, `[N]` or `[.., 1, N]`. A single `B` (a weight) takes one GEMM for the
/// whole batch.
#[allow(clippy::too_many_arguments)]
pub fn matmul_integer(
    a: &[i32],
    a_shape: &[usize],
    a_kind: EightBit,
    b: &[i32],
    b_shape: &[usize],
    b_kind: EightBit,
    zpa: Option<ZeroPoint>,
    zpb: Option<ZeroPoint>,
) -> Result<ArrayD<i32>, Refusal> {
    check_data_len(a.len(), a_shape, "matmul a")?;
    check_data_len(b.len(), b_shape, "matmul b")?;
    let (&[ref la @ .., m, k], &[ref lb @ .., kb, n]) = (a_shape, b_shape) else {
        return Err(Refusal::Broadcast {
            lhs: a_shape.to_vec(),
            rhs: b_shape.to_vec(),
        });
    };
    if k != kb {
        return Err(Refusal::InnerDimension { lhs: k, rhs: kb });
    }
    crate::broadcastable(la, lb)?;
    let (na, nb) = (la.iter().product::<usize>(), lb.iter().product::<usize>());
    let za = batch_zero_points(
        zpa,
        na,
        m,
        &[la, &[m, 1]].concat(),
        |z| shift_z(z, a_kind, true),
        "a_zero_point",
    )?;
    let zb = batch_zero_points(
        zpb,
        nb,
        n,
        &[lb, &[1, n]].concat(),
        |z| shift_z(z, b_kind, false),
        "b_zero_point",
    )?;
    let au: Vec<u8> = a.iter().map(|&v| to_a_u8(v, a_kind)).collect();
    let bi: Vec<i8> = b.iter().map(|&v| to_b_i8(v, b_kind)).collect();

    // Leading dimensions of the result, and how far one step in each of them
    // moves in A and in B (0 where the operand is broadcast).
    let rank = la.len().max(lb.len());
    let dim = |l: &[usize], d: usize| (d + l.len()).checked_sub(rank).map_or(1, |i| l[i]);
    let mut shape: Vec<usize> = (0..rank)
        .map(|d| match (dim(la, d), dim(lb, d)) {
            (1, y) => y,
            (x, _) => x,
        })
        .collect();
    let batches: usize = shape.iter().product();
    let (lead, last) = (shape.clone(), [m, n]);
    shape.extend(last);

    let c = if nb == 1 {
        // Every row of every A meets the same B.
        corrected_gemm_u8_i8(&au, &bi, na * m, n, k, &za, &zb)
    } else {
        let mut c = Vec::with_capacity(batches * m * n);
        for i in 0..batches {
            let (mut rest, mut ia, mut ib, mut sa, mut sb) = (i, 0, 0, 1, 1);
            for d in (0..rank).rev() {
                let at = rest % lead[d];
                rest /= lead[d];
                let (da, db) = (dim(la, d), dim(lb, d));
                ia += if da == 1 { 0 } else { at * sa };
                ib += if db == 1 { 0 } else { at * sb };
                sa *= da;
                sb *= db;
            }
            c.extend(corrected_gemm_u8_i8(
                &au[ia * m * k..][..m * k],
                &bi[ib * k * n..][..k * n],
                m,
                n,
                k,
                &za[ia * m..][..m],
                &zb[ib * n..][..n],
            ));
        }
        c
    };
    ArrayD::from_shape_vec(IxDyn(&shape), c).map_err(|_| Refusal::EmptyReduction)
}

/// Parameters for 2-D NCHW integer convolution (OIHW weights `[M, C/G, kH, kW]`).
pub struct IntConvSpec {
    pub groups: usize,
    pub pads: [usize; 4], // top, left, bottom, right
    pub strides: [usize; 2],
    pub dilations: [usize; 2],
    pub kernel: [usize; 2],
}

fn conv_dim_refusal() -> Refusal {
    Refusal::Window {
        extent: usize::MAX,
        padded: 0,
        what: "integer conv dimension overflow",
    }
}

/// Integer NCHW convolution accumulator in `[N, M, OH, OW]` layout. Padding
/// positions carry the input zero point `zx` (in raw code domain), so `(x - zx)`
/// is zero outside the image, matching padded ConvInteger and QLinearConv.
#[allow(clippy::too_many_arguments)]
pub fn conv_integer_core(
    x: &[i32],
    x_dims: [usize; 4],
    x_kind: EightBit,
    w: &[i32],
    w_dims: [usize; 4],
    w_kind: EightBit,
    zx: i32,
    zw: &[i32],
    spec: &IntConvSpec,
) -> Result<(Vec<i32>, [usize; 4]), Refusal> {
    check_data_len(x.len(), &x_dims, "conv x")?;
    check_data_len(w.len(), &w_dims, "conv w")?;
    let [n, c, ih, iw] = x_dims;
    let [m, cg, kh, kw] = w_dims;
    if spec.groups == 0
        || cg == 0
        || c % spec.groups != 0
        || m % spec.groups != 0
        || cg.checked_mul(spec.groups) != Some(c)
    {
        return Err(Refusal::Group {
            group: spec.groups,
            channels: c,
            filters: m,
            filter_channels: cg,
        });
    }
    if zw.len() != 1 && zw.len() != m {
        return Err(Refusal::Length {
            what: "w zero point",
            expected: m,
            got: zw.len(),
        });
    }
    let (sh, sw) = (spec.strides[0], spec.strides[1]);
    let (dh, dw) = (spec.dilations[0], spec.dilations[1]);
    if sh == 0
        || sw == 0
        || dh == 0
        || dw == 0
        || spec.kernel[0] != kh
        || spec.kernel[1] != kw
        || kh == 0
        || kw == 0
    {
        return Err(Refusal::ZeroParameter("conv stride/dilation/kernel"));
    }
    let eff_h = dh
        .checked_mul(kh - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(conv_dim_refusal)?;
    let eff_w = dw
        .checked_mul(kw - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(conv_dim_refusal)?;
    let padded_h = ih
        .checked_add(spec.pads[0])
        .and_then(|v| v.checked_add(spec.pads[2]))
        .ok_or_else(conv_dim_refusal)?;
    let padded_w = iw
        .checked_add(spec.pads[1])
        .and_then(|v| v.checked_add(spec.pads[3]))
        .ok_or_else(conv_dim_refusal)?;
    if padded_h < eff_h || padded_w < eff_w {
        return Err(Refusal::Window {
            extent: eff_h.max(eff_w),
            padded: padded_h.min(padded_w),
            what: "integer conv kernel exceeds padded input",
        });
    }
    let oh = ((padded_h - eff_h) / sh)
        .checked_add(1)
        .ok_or_else(conv_dim_refusal)?;
    let ow = ((padded_w - eff_w) / sw)
        .checked_add(1)
        .ok_or_else(conv_dim_refusal)?;
    let rows = n
        .checked_mul(oh)
        .and_then(|v| v.checked_mul(ow))
        .ok_or_else(conv_dim_refusal)?;
    let kp = cg
        .checked_mul(kh)
        .and_then(|v| v.checked_mul(kw))
        .ok_or_else(conv_dim_refusal)?;
    let rows_kp = rows.checked_mul(kp).ok_or_else(conv_dim_refusal)?;
    let mg = m / spec.groups;
    let out_len = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(oh))
        .and_then(|v| v.checked_mul(ow))
        .ok_or_else(conv_dim_refusal)?;
    let mut out = vec![0i32; out_len];
    let za_eff = shift_z(zx, x_kind, true);
    let za_vec = vec![za_eff; rows];
    for g in 0..spec.groups {
        let mut raw_patch = vec![0i32; rows_kp];
        for r in 0..rows {
            let ni = r / (oh * ow);
            let rem = r % (oh * ow);
            let oy = rem / ow;
            let ox = rem % ow;
            for kcol in 0..kp {
                let ci = kcol / (kh * kw);
                let kk = kcol % (kh * kw);
                let ky = kk / kw;
                let kx = kk % kw;
                let ch = g * cg + ci;
                let hy = (oy * sh) as i64 + (ky * dh) as i64 - spec.pads[0] as i64;
                let wx = (ox * sw) as i64 + (kx * dw) as i64 - spec.pads[1] as i64;
                raw_patch[r * kp + kcol] =
                    if (0..ih as i64).contains(&hy) && (0..iw as i64).contains(&wx) {
                        x[((ni * c + ch) * ih + hy as usize) * iw + wx as usize]
                    } else {
                        zx
                    };
            }
        }
        let au: Vec<u8> = raw_patch.iter().map(|&v| to_a_u8(v, x_kind)).collect();
        // B for gemm_i8 is K x N row-major: columns are output channels m_local.
        let bi_len = kp.checked_mul(mg).ok_or_else(conv_dim_refusal)?;
        let mut bi = vec![0i8; bi_len];
        for mloc in 0..mg {
            let mch = g * mg + mloc;
            for kcol in 0..kp {
                bi[kcol * mg + mloc] = to_b_i8(w[mch * kp + kcol], w_kind);
            }
        }
        let zb_eff: Vec<i32> = (0..mg)
            .map(|mloc| {
                shift_z(
                    zw[if zw.len() == 1 { 0 } else { g * mg + mloc }],
                    w_kind,
                    false,
                )
            })
            .collect();
        let cg_mat = corrected_gemm_u8_i8(&au, &bi, rows, mg, kp, &za_vec, &zb_eff);
        for r in 0..rows {
            let ni = r / (oh * ow);
            let rem = r % (oh * ow);
            let oy = rem / ow;
            let ox = rem % ow;
            for mloc in 0..mg {
                let mch = g * mg + mloc;
                let dst = ((ni * m + mch) * oh + oy) * ow + ox;
                out[dst] = cg_mat[r * mg + mloc];
            }
        }
    }
    Ok((out, [n, m, oh, ow]))
}

/// A parameter as an array that broadcasts over the product: one value, a vector
/// (`[M]` as a column if `rows`, else `[N]`; none if `vector` is 0), or one of
/// the shapes `full`.
fn over_product<T: Copy>(
    (shape, v): Shaped<T>,
    vector: usize,
    rows: bool,
    full: &[Vec<usize>],
    what: &'static str,
) -> Result<ArrayD<T>, Refusal> {
    check_data_len(v.len(), &shape, what)?;
    let shape = if v.len() == 1 {
        vec![]
    } else if vector > 0 && shape == [vector] {
        if rows {
            vec![vector, 1]
        } else {
            shape
        }
    } else if full.contains(&shape) {
        shape
    } else {
        return Err(Refusal::Broadcast {
            lhs: shape,
            rhs: full[0].clone(),
        });
    };
    ArrayD::from_shape_vec(IxDyn(&shape), v).map_err(|_| Refusal::EmptyReduction)
}

/// `QLinearMatMul` for `A [.., M, K]` and `B [.., K, N]`, batched as in
/// [`matmul_integer`].
///
/// `sa` and `zpa` are one value, `[M]` or `[.., M, 1]`; `sb` and `zpb` one
/// value, `[N]` or `[.., 1, N]`. `sy` and `zpy` are one value, `[.., M, 1]` or
/// `[.., 1, N]` in the product's shape. A vector for `y` is refused: ONNX does
/// not say whether it counts rows or columns.
///
/// The multiplier and the accumulator are f32, as in ONNX Runtime. While the
/// product of the input scales is a normal f32, the four roundings stay within
/// `2^-21` relative, so a code is at most one step from the exact real result.
#[allow(clippy::too_many_arguments)]
pub fn qlinear_matmul(
    a: &[i32],
    a_shape: &[usize],
    b: &[i32],
    b_shape: &[usize],
    a_kind: EightBit,
    b_kind: EightBit,
    sa: Shaped<f32>,
    zpa: ZeroPoint,
    sb: Shaped<f32>,
    zpb: ZeroPoint,
    sy: Shaped<f32>,
    zpy: ZeroPoint,
    out_kind: EightBit,
) -> Result<Codes, Refusal> {
    for (s, name) in [(&sa, "a_scale"), (&sb, "b_scale"), (&sy, "y_scale")] {
        if s.1.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(Refusal::ZeroParameter(name));
        }
    }
    let mm = matmul_integer(a, a_shape, a_kind, b, b_shape, b_kind, Some(zpa), Some(zpb))?;
    // The shapes of a value per row and per column of `nd`.
    let per_row = |nd: &[usize]| [&nd[..nd.len() - 1], &[1]].concat();
    let per_column = |nd: &[usize]| {
        let mut s = nd.to_vec();
        s[nd.len() - 2] = 1;
        s
    };
    let of_y = [per_row(mm.shape()), per_column(mm.shape())];
    let (m, n) = (a_shape[a_shape.len() - 2], b_shape[b_shape.len() - 1]);
    let sa = over_product(sa, m, true, &[per_row(a_shape)], "a_scale")?;
    let sb = over_product(sb, n, false, &[per_column(b_shape)], "b_scale")?;
    let sy = over_product(sy, 0, false, &of_y, "y_scale")?;
    let zpy = over_product(zpy, 0, false, &of_y, "y_zero_point")?;
    let prod = &sa * &sb;
    let mult = &prod / &sy;
    if prod
        .iter()
        .chain(&mult)
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(Refusal::ZeroParameter(
            "requant scale product or multiplier",
        ));
    }
    let (lo, hi) = out_kind.bounds();
    let mut q = mm;
    let wide = |rhs: &[usize]| Refusal::Broadcast {
        lhs: rhs.to_vec(),
        rhs: a_shape.to_vec(),
    };
    let mult = mult
        .broadcast(q.raw_dim())
        .ok_or_else(|| wide(mult.shape()))?;
    let zpy = zpy
        .broadcast(q.raw_dim())
        .ok_or_else(|| wide(zpy.shape()))?;
    ndarray::Zip::from(&mut q)
        .and(mult)
        .and(zpy)
        .for_each(|v, &mult, &zp| {
            let code = ((*v as f32) * mult).round_ties_even() + zp as f32;
            *v = code.clamp(lo, hi) as i32;
        });
    Ok(codes_to_output(q, out_kind))
}

/// `QLinearConv` requantization from the integer accumulator and optional i32
/// bias. Bias (at scale `xs * ws`) is added to the integer accumulator BEFORE
/// multiplying by `(xs * ws) / ys`, then rounded ties-to-even, then `+ y_zp`.
///
/// The multiplier and the accumulator are f32, as in ONNX Runtime. While the
/// product of the input scales is a normal f32, the four roundings stay within
/// `2^-21` relative, so a code is at most one step from the exact real result.
#[allow(clippy::too_many_arguments)]
pub fn qlinear_conv_requant(
    acc: &[i32],
    out_dims: &[usize], // [N, M, ..]
    bias: Option<&[i32]>,
    xs: f32,
    ws: &[f32], // scalar (len 1) or per output channel (len M)
    yk: EightBit,
    zpy: i32,
    ys: f32,
) -> Result<Codes, Refusal> {
    check_data_len(acc.len(), out_dims, "conv accumulator")?;
    let &[_, m, ref spatial @ ..] = out_dims else {
        return Err(Refusal::Rank {
            what: "conv accumulator",
            expected: 4,
            got: out_dims.len(),
        });
    };
    if let Some(b) = bias {
        if b.len() != m {
            return Err(Refusal::Length {
                what: "QLinearConv bias",
                expected: m,
                got: b.len(),
            });
        }
    }
    if ws.len() != 1 && ws.len() != m {
        return Err(Refusal::Length {
            what: "w_scale",
            expected: m,
            got: ws.len(),
        });
    }
    if ws.iter().any(|s| !s.is_finite() || *s <= 0.0)
        || !xs.is_finite()
        || xs <= 0.0
        || !ys.is_finite()
        || ys <= 0.0
    {
        return Err(Refusal::ZeroParameter("scale"));
    }
    let mut mults = Vec::with_capacity(ws.len());
    for &w_s in ws {
        let prod = xs * w_s;
        let m = prod / ys;
        if !prod.is_finite() || prod <= 0.0 || !m.is_finite() || m <= 0.0 {
            return Err(Refusal::ZeroParameter(
                "requant scale product or multiplier",
            ));
        }
        mults.push(m);
    }
    let (lo, hi) = yk.bounds();
    let spatial = spatial.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(acc.len());
    for (i, &a) in acc.iter().enumerate() {
        let ch = (i / spatial) % m;
        let mut sum = a;
        if let Some(b) = bias {
            sum = sum.wrapping_add(b[ch]);
        }
        let mult = if ws.len() == 1 { mults[0] } else { mults[ch] };
        let q = ((sum as f32) * mult).round_ties_even() + zpy as f32;
        out.push(q.clamp(lo, hi) as i32);
    }
    Ok(codes_to_output(
        ArrayD::from_shape_vec(IxDyn(out_dims), out).map_err(|_| Refusal::EmptyReduction)?,
        yk,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn ref_mm(
        a: &[i32],
        za: &[i32],
        b: &[i32],
        zb: &[i32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<i32> {
        let mut out = vec![0i32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s: i32 = 0;
                for t in 0..k {
                    s = s.wrapping_add(
                        (a[i * k + t].wrapping_sub(za[i]))
                            .wrapping_mul(b[t * n + j].wrapping_sub(zb[j])),
                    );
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn corrected_gemm_is_exact_for_all_four_signedness_pairs_and_per_row_col_zp() {
        for ak in [EightBit::U8, EightBit::I8] {
            for bk in [EightBit::U8, EightBit::I8] {
                let (m, k, n) = (17usize, 70usize, 19usize); // above AMX/VNNI tile heights too
                let ar: Vec<i32> = (0..m * k)
                    .map(|i| {
                        let v = ((i * 37) % 250) as i32;
                        if ak == EightBit::U8 {
                            v
                        } else {
                            v - 125
                        }
                    })
                    .collect();
                let br: Vec<i32> = (0..k * n)
                    .map(|i| {
                        let v = ((i * 53) % 240) as i32;
                        if bk == EightBit::U8 {
                            v
                        } else {
                            v - 120
                        }
                    })
                    .collect();
                let za: Vec<i32> = (0..m).map(|i| 10 - i as i32).collect();
                let zb: Vec<i32> = (0..n).map(|j| -4 + j as i32).collect();
                let y = matmul_integer(
                    &ar,
                    &[m, k],
                    ak,
                    &br,
                    &[k, n],
                    bk,
                    Some((vec![m], za.clone())),
                    Some((vec![n], zb.clone())),
                )
                .unwrap();
                let got: Vec<i32> = y.iter().copied().collect();
                assert_eq!(got, ref_mm(&ar, &za, &br, &zb, m, k, n), "{ak:?} {bk:?}");
            }
        }
    }

    /// Every broadcast of the leading dimensions and every zero-point form,
    /// against one dot product per result.
    #[test]
    fn batched_matmul_integer_matches_dot_products() {
        let (m, k, n) = (3usize, 5usize, 4usize);
        let leads: [(&[usize], &[usize], &[usize]); 8] = [
            (&[], &[], &[]),
            (&[2], &[], &[2]),
            (&[], &[2], &[2]),
            (&[2], &[2], &[2]),
            (&[2, 3], &[1, 1], &[2, 3]),
            (&[2, 1], &[3], &[2, 3]),
            (&[1, 3], &[2, 1], &[2, 3]),
            (&[2, 3], &[3], &[2, 3]),
        ];
        let kinds = [EightBit::U8, EightBit::I8];
        let codes = |len: usize, step: usize, kind: EightBit| -> Vec<i32> {
            let low = kind.bounds().0 as i32;
            (0..len)
                .map(|i| ((i * step + 3) % 256) as i32 + low)
                .collect()
        };
        for (la, lb, lead) in leads {
            for (ak, bk) in kinds.into_iter().flat_map(|x| kinds.map(|y| (x, y))) {
                let a_shape = [la, &[m, k]].concat();
                let b_shape = [lb, &[k, n]].concat();
                let a = codes(a_shape.iter().product(), 37, ak);
                let b = codes(b_shape.iter().product(), 91, bk);
                for form in 0..4 {
                    let za_shape = [vec![], vec![m], [la, &[m, 1]].concat(), vec![1]][form].clone();
                    let zb_shape = [vec![], vec![n], [lb, &[1, n]].concat(), vec![1]][form].clone();
                    let za = codes(za_shape.iter().product(), 53, ak);
                    let zb = codes(zb_shape.iter().product(), 29, bk);
                    let y = matmul_integer(
                        &a,
                        &a_shape,
                        ak,
                        &b,
                        &b_shape,
                        bk,
                        Some((za_shape, za.clone())),
                        Some((zb_shape, zb.clone())),
                    )
                    .unwrap();
                    assert_eq!(y.shape(), [lead, &[m, n]].concat());
                    // ndarray broadcasts the matrices; `at` is a flat batch index.
                    let index = |l: &[usize]| {
                        let of = l.iter().product::<usize>();
                        let ids = ArrayD::from_shape_vec(IxDyn(l), (0..of).collect()).unwrap();
                        let wide = ids.broadcast(IxDyn(lead)).unwrap();
                        wide.iter().copied().collect::<Vec<usize>>()
                    };
                    let (ia, ib) = (index(la), index(lb));
                    let zp = |z: &[i32], at: usize, i: usize, len: usize| match z.len() {
                        1 => z[0],
                        l if l == len => z[i],
                        _ => z[at * len + i],
                    };
                    let mut want = vec![];
                    for (&ia, &ib) in ia.iter().zip(&ib) {
                        for i in 0..m {
                            for j in 0..n {
                                want.push(
                                    (0..k)
                                        .map(|t| {
                                            (a[(ia * m + i) * k + t] - zp(&za, ia, i, m))
                                                * (b[(ib * k + t) * n + j] - zp(&zb, ib, j, n))
                                        })
                                        .sum::<i32>(),
                                );
                            }
                        }
                    }
                    let got: Vec<i32> = y.into_iter().collect();
                    assert_eq!(got, want, "{la:?} {lb:?} {ak:?} {bk:?} form {form}");
                }
            }
        }
    }

    fn one<T>(v: T) -> Shaped<T> {
        (vec![], vec![v])
    }

    /// With a scale and zero point per row, column and batch, each code is the
    /// one of its row and column alone, with the scalars that belong to them.
    #[test]
    fn qlinear_matmul_parameters_follow_rows_and_columns() {
        let (u, i8_) = (EightBit::U8, EightBit::I8);
        let (m, k, n) = (3usize, 5usize, 4usize);
        let a: Vec<i32> = (0..2 * m * k).map(|i| (i * 37 % 256) as i32).collect();
        let b: Vec<i32> = (0..2 * k * n)
            .map(|i| (i * 91 % 256) as i32 - 128)
            .collect();
        let scale = |len: usize, by: f32| (0..len).map(|i| by * (1.0 + i as f32 * 0.37)).collect();
        let point = |len: usize, by: i32| (0..len).map(|i| by - 5 * i as i32).collect();
        let code = |y: Codes| -> Vec<i32> {
            match y {
                Codes::U8(y) => y.iter().map(|&v| v.into()).collect(),
                Codes::I8(y) => y.iter().map(|&v| v.into()).collect(),
            }
        };
        // Shapes of the parameters of a, b and y, and the batches of A and B.
        type Form = (
            &'static [usize],
            &'static [usize],
            &'static [usize],
            usize,
            usize,
        );
        let forms: [Form; 9] = [
            (&[3], &[], &[], 1, 1),
            (&[3, 1], &[], &[], 1, 1),
            (&[], &[4], &[], 1, 1),
            (&[], &[1, 4], &[3, 1], 1, 1),
            (&[3], &[4], &[1, 4], 1, 1),
            (&[3], &[4], &[2, 3, 1], 2, 1),
            (&[2, 3, 1], &[4], &[2, 1, 4], 2, 1),
            (&[2, 3, 1], &[2, 1, 4], &[2, 3, 1], 2, 2),
            (&[3], &[2, 1, 4], &[], 1, 2),
        ];
        for (pa, pb, py, na, nb) in forms {
            let len = |s: &[usize]| s.iter().product::<usize>();
            let (sa, za): (Vec<f32>, Vec<i32>) = (scale(len(pa), 0.5), point(len(pa), 120));
            let (sb, zb): (Vec<f32>, Vec<i32>) = (scale(len(pb), 0.25), point(len(pb), 9));
            let (sy, zy): (Vec<f32>, Vec<i32>) = (scale(len(py), 300.0), point(len(py), 8));
            let lead = |batches: usize, m: usize, n: usize| match batches {
                1 => vec![m, n],
                b => vec![b, m, n],
            };
            let batches = na.max(nb);
            let got = qlinear_matmul(
                &a[..na * m * k],
                &lead(na, m, k),
                &b[..nb * k * n],
                &lead(nb, k, n),
                u,
                i8_,
                (pa.to_vec(), sa.clone()),
                (pa.to_vec(), za.clone()),
                (pb.to_vec(), sb.clone()),
                (pb.to_vec(), zb.clone()),
                (py.to_vec(), sy.clone()),
                (py.to_vec(), zy.clone()),
                i8_,
            )
            .unwrap();
            let mut want = vec![];
            for at in 0..batches * m * n {
                let (t, r, c) = (at / (m * n), at / n % m, at % n);
                let (ta, tb) = (t % na, t % nb);
                // Position in a parameter with one value per row or column.
                let pick = |len: usize, t: usize, i: usize, of: usize| match len {
                    1 => 0,
                    l if l == of => i,
                    _ => t * of + i,
                };
                let (ia, ib) = (pick(sa.len(), ta, r, m), pick(sb.len(), tb, c, n));
                let iy = match py {
                    [.., 1] => pick(sy.len(), t, r, m),
                    _ => pick(sy.len(), t, c, n),
                };
                let row = &a[(ta * m + r) * k..][..k];
                let column: Vec<i32> = (0..k).map(|x| b[(tb * k + x) * n + c]).collect();
                want.extend(code(
                    qlinear_matmul(
                        row,
                        &[1, k],
                        &column,
                        &[k, 1],
                        u,
                        i8_,
                        one(sa[ia]),
                        one(za[ia]),
                        one(sb[ib]),
                        one(zb[ib]),
                        one(sy[iy]),
                        one(zy[iy]),
                        i8_,
                    )
                    .unwrap(),
                ));
            }
            assert_eq!(code(got), want, "{pa:?} {pb:?} {py:?}");
            let inside = want.iter().filter(|v| (-127..127).contains(*v)).count();
            assert!(inside * 2 > want.len(), "mostly saturated: {want:?}");
        }
    }

    #[test]
    fn qlinear_matmul_refuses_parameters_of_another_shape() {
        let run = |sa: Shaped<f32>, sb: Shaped<f32>, sy: Shaped<f32>| {
            let (u, z) = (EightBit::U8, || one(0));
            let (a, b) = ([1; 15], [1; 20]);
            qlinear_matmul(&a, &[3, 5], &b, &[5, 4], u, u, sa, z(), sb, z(), sy, z(), u).is_ok()
        };
        let p = |shape: &[usize]| (shape.to_vec(), vec![0.5f32; shape.iter().product()]);
        assert!(run(p(&[3]), p(&[4]), p(&[3, 1])));
        assert!(!run(p(&[4]), p(&[]), p(&[])));
        assert!(!run(p(&[1, 3]), p(&[]), p(&[])));
        assert!(!run(p(&[]), p(&[3]), p(&[])));
        assert!(!run(p(&[]), p(&[4, 1]), p(&[])));
        // A vector for y, by either count, and a value per element.
        assert!(!run(p(&[]), p(&[]), p(&[3])));
        assert!(!run(p(&[]), p(&[]), p(&[4])));
        assert!(!run(p(&[]), p(&[]), p(&[3, 4])));
        assert!(!run((vec![3], vec![0.5, 0.0, 0.5]), p(&[]), p(&[])));
    }

    /// A batched `QLinearMatMul` gives the codes of its matrices one by one.
    #[test]
    fn batched_qlinear_matmul_matches_its_single_matrices() {
        let (m, k, n) = (3usize, 5usize, 4usize);
        let run = |a: &[i32], sa: &[usize], b: &[i32], sb: &[usize]| {
            let (u, i) = (EightBit::U8, EightBit::I8);
            match qlinear_matmul(
                a,
                sa,
                b,
                sb,
                u,
                i,
                one(0.5),
                one(100),
                one(0.25),
                one(-7),
                one(40.0),
                one(-3),
                i,
            ) {
                Ok(Codes::I8(y)) => y,
                _ => panic!("no i8 codes"),
            }
        };
        let a: Vec<i32> = (0..2 * m * k).map(|i| (i * 37 % 256) as i32).collect();
        let b: Vec<i32> = (0..2 * k * n)
            .map(|i| (i * 91 % 256) as i32 - 128)
            .collect();
        let alone = |ia: usize, ib: usize| {
            let (a, b) = (&a[ia * m * k..][..m * k], &b[ib * k * n..][..k * n]);
            run(a, &[m, k], b, &[k, n]).into_iter().collect::<Vec<i8>>()
        };
        let check = |y: ArrayD<i8>, shape: &[usize], want: Vec<Vec<i8>>| {
            assert_eq!(y.shape(), shape);
            let want = want.concat();
            assert!(want.iter().any(|&v| v != want[0]));
            assert_eq!(y.into_iter().collect::<Vec<i8>>(), want);
        };
        let weight = &b[..k * n];
        check(
            run(&a, &[2, m, k], weight, &[k, n]),
            &[2, m, n],
            vec![alone(0, 0), alone(1, 0)],
        );
        check(
            run(&a, &[2, m, k], &b, &[2, k, n]),
            &[2, m, n],
            vec![alone(0, 0), alone(1, 1)],
        );
        check(
            run(&a, &[2, 1, m, k], &b, &[2, k, n]),
            &[2, 2, m, n],
            vec![alone(0, 0), alone(0, 1), alone(1, 0), alone(1, 1)],
        );
    }

    #[test]
    fn batched_matmul_integer_handles_empty_and_refuses_bad_shapes() {
        let run = |sa: &[usize], sb: &[usize], za: Option<ZeroPoint>, zb: Option<ZeroPoint>| {
            let (a, b) = (vec![1; sa.iter().product()], vec![1; sb.iter().product()]);
            matmul_integer(&a, sa, EightBit::U8, &b, sb, EightBit::I8, za, zb)
        };
        let ones = |s: &[usize]| Some((s.to_vec(), vec![1; s.iter().product()]));
        // No batch, no inner element: empty, or all zero.
        assert_eq!(
            run(&[0, 3, 5], &[5, 4], None, None).unwrap().shape(),
            [0, 3, 4]
        );
        assert_eq!(
            run(&[1, 3, 5], &[0, 5, 4], None, None).unwrap().shape(),
            [0, 3, 4]
        );
        let y = run(&[2, 3, 0], &[2, 0, 4], None, None).unwrap();
        assert_eq!(
            (y.shape(), y.iter().all(|&v| v == 0)),
            (&[2, 3, 4][..], true)
        );
        // Leading dimensions, inner dimension, rank.
        assert!(run(&[2, 3, 5], &[3, 5, 4], None, None).is_err());
        assert!(run(&[2, 3, 5], &[2, 4, 4], None, None).is_err());
        assert!(run(&[5], &[5, 4], None, None).is_err());
        // Zero points: a row vector for A, a column vector for B, a wrong batch.
        assert!(run(&[2, 3, 5], &[5, 4], ones(&[1, 3]), None).is_err());
        assert!(run(&[2, 3, 5], &[5, 4], None, ones(&[4, 1])).is_err());
        assert!(run(&[2, 3, 5], &[5, 4], ones(&[3, 3, 1]), None).is_err());
        assert!(run(&[2, 3, 5], &[5, 4], ones(&[2, 3, 1]), ones(&[1, 4])).is_ok());
    }

    #[test]
    fn gemm_i8_b_layout_is_k_by_n_row_major() {
        // Non-symmetric 2x3 times 3x2: catches a transposed B interpretation.
        let a = [1u8, 2, 3, 4, 5, 6];
        let b = [7i8, 8, 9, 10, 11, 12]; // rows k=0..3, cols n=0..2
        let c = corrected_gemm_u8_i8(&a, &b, 2, 2, 3, &[0], &[0]);
        assert_eq!(c, vec![58, 64, 139, 154]);
    }

    #[test]
    fn matmul_wraps_i32_overflow_modulo_2_32() {
        let (m, k, n) = (1, 70000, 1);
        let a = vec![255i32; k];
        let b = vec![255i32; n * k];
        let y = matmul_integer(
            &a,
            &[m, k],
            EightBit::U8,
            &b,
            &[k, n],
            EightBit::U8,
            None,
            None,
        )
        .unwrap();
        let want = (k as i32).wrapping_mul(255).wrapping_mul(255);
        assert_eq!(y[[0, 0]], want);
    }

    #[test]
    fn quantize_rounds_ties_even_saturates_and_handles_nonuniform_axis_scale() {
        let x = array![[0.5f32, 1.5, 2.5, 100.0], [-0.5, -1.5, -2.5, -100.0]].into_dyn();
        let s = array![0.5f32, 1.0].into_dyn();
        let z = Some(vec![10, -3]);
        let y = quantize_linear(x.view(), s.view(), z, 0, 0, EightBit::I8).unwrap();
        // axis 0: row 0 scale 0.5, zp 10; row 1 scale 1.0, zp -3.
        assert_eq!(
            y.iter().copied().collect::<Vec<_>>(),
            vec![11, 13, 15, 127, -3, -5, -5, -103]
        );
        let xt = array![-10.0f32, 0.5, 1.5, 2.5, 300.0].into_dyn();
        let st = array![1.0f32].into_dyn();
        let yu = quantize_linear(xt.view(), st.view(), None, -1, 0, EightBit::U8).unwrap();
        assert_eq!(
            yu.iter().copied().collect::<Vec<_>>(),
            vec![0, 0, 2, 2, 255]
        );
    }

    #[test]
    fn block_scale_maps_blocks_and_dynamic_quantize_matches_ort_examples() {
        let x = array![[1.0f32, 3.0, 5.0, 7.0]].into_dyn();
        let s = array![[0.5f32, 1.0]].into_dyn();
        let y = quantize_linear(x.view(), s.view(), None, 1, 2, EightBit::U8).unwrap();
        assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![2, 6, 5, 7]);

        let zeros = array![0.0f32, 0.0].into_dyn();
        let (yu, ys, yz) = dynamic_quantize_linear(zeros.view()).unwrap();
        assert_eq!(ys, 1.0);
        assert_eq!(yz, 0);
        assert!(yu.iter().all(|&v| v == 0));

        // ORT 1.32: [0, -1, 2, 1] -> y [85, 0, 255, 170], zp 85, scale 3/255.
        let mixed = array![0.0f32, -1.0, 2.0, 1.0].into_dyn();
        let (ym, sm, zm) = dynamic_quantize_linear(mixed.view()).unwrap();
        assert_eq!(
            ym.iter().copied().collect::<Vec<_>>(),
            vec![85, 0, 255, 170]
        );
        assert_eq!(zm, 85);
        assert_eq!(sm, 3.0f32 / 255.0);

        // ORT 1.32: all negative [-2, -1] -> y [0, 128], zp 255.
        let neg = array![-2.0f32, -1.0].into_dyn();
        let (yn, _, zn) = dynamic_quantize_linear(neg.view()).unwrap();
        assert_eq!(yn.iter().copied().collect::<Vec<_>>(), vec![0, 128]);
        assert_eq!(zn, 255);
    }

    #[test]
    fn nan_quantizes_like_negative_zero_to_the_zero_point() {
        let codes = |zp: Option<Vec<i32>>, s: ArrayD<f32>, block: usize, out: EightBit| {
            let x = array![f32::NAN, -f32::NAN, 1.0, f32::INFINITY].into_dyn();
            let y = quantize_linear(x.view(), s.view(), zp, 0, block, out).unwrap();
            y.into_iter().collect::<Vec<_>>()
        };
        let one = || array![1.0f32].into_dyn();
        // ORT 1.32 gives the lowest code, -128 or 0, for NaN.
        assert_eq!(codes(None, one(), 0, EightBit::I8), [0, 0, 1, 127]);
        assert_eq!(
            codes(Some(vec![-5]), one(), 0, EightBit::I8),
            [-5, -5, -4, 127]
        );
        assert_eq!(codes(Some(vec![7]), one(), 0, EightBit::U8), [7, 7, 8, 255]);
        // Per axis and per block.
        let four = array![1.0f32, 1.0, 1.0, 1.0].into_dyn();
        assert_eq!(codes(None, four, 0, EightBit::I8), [0, 0, 1, 127]);
        let two = array![1.0f32, 1.0].into_dyn();
        assert_eq!(codes(None, two, 2, EightBit::I8), [0, 0, 1, 127]);
    }

    #[test]
    fn dynamic_quantize_refuses_a_scale_of_zero_or_infinity() {
        // The range underflows to scale 0, or overflows f32.
        for x in [[1e-43f32, 0.0], [1e-45, -1e-45], [3e38, -3e38]] {
            let x = array![x[0], x[1]].into_dyn();
            assert!(dynamic_quantize_linear(x.view()).is_err(), "{x:?}");
        }
        // The neighbouring ranges still run; codes as ORT 1.32 gives them.
        for (x, y, zp) in [
            ([-1e-40f32, 1e-40], [0u8, 254], 127u8),
            ([1e-38, -1e-38], [255, 0], 128),
            ([3.4e38, 0.0], [255, 0], 0),
        ] {
            let x = array![x[0], x[1]].into_dyn();
            let (got, scale, z) = dynamic_quantize_linear(x.view()).unwrap();
            assert!(scale > 0.0 && scale.is_finite());
            assert_eq!((got.into_iter().collect::<Vec<_>>(), z), (y.to_vec(), zp));
        }
    }

    #[test]
    fn dequantize_scalar_axis_and_int32_zero_point() {
        let y = dequantize_linear(&[10, 20], &[2], &[0.5], &[], Some(vec![5]), 1, 0).unwrap();
        assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![2.5, 7.5]);
        let xa = [1i32, 2, 3, 4];
        let ya =
            dequantize_linear(&xa, &[2, 2], &[0.5, 2.0], &[2], Some(vec![1, 0]), 1, 0).unwrap();
        assert_eq!(
            ya.iter().copied().collect::<Vec<_>>(),
            vec![0.0, 4.0, 1.0, 8.0]
        );
    }

    #[test]
    fn integer_conv_matches_plain_reference_with_groups_and_pads() {
        // 1 x 2 x 4 x 4 input, 4 output channels, 2 groups, asymmetric pads, stride 2.
        let xr: Vec<i32> = (0..32).map(|v| v - 5).collect();
        let wr: Vec<i32> = (0..16).map(|v| v % 5).collect(); // valid u8 codes 0..5
        let dims = [1usize, 2, 4, 4];
        let wd = [4usize, 1, 2, 2];
        let spec = IntConvSpec {
            groups: 2,
            pads: [1, 0, 0, 1],
            strides: [2, 1],
            dilations: [1, 1],
            kernel: [2, 2],
        };
        let zx = 3;
        let zw = vec![0, 1, 2, 3];
        let (acc, od) = conv_integer_core(
            &xr,
            dims,
            EightBit::I8,
            &wr,
            wd,
            EightBit::U8,
            zx,
            &zw,
            &spec,
        )
        .unwrap();
        // padded 4+1=5 high, 4+1=5 wide; eff 2 -> oh = (5-2)/2+1 = 2, ow = (5-2)/1+1 = 4.
        assert_eq!(od, [1, 4, 2, 4]);
        let (oh, ow) = (od[2], od[3]);
        for m in 0..4usize {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut want = 0i32;
                    let g = m / 2;
                    for ky in 0..2usize {
                        for kx in 0..2usize {
                            let ch = g; // C/G = 1, so channel inside group is 0
                            let hy = (oy * 2 + ky) as i64 - 1;
                            let wx = ox as i64 + kx as i64;
                            let xval = if (0..4).contains(&hy) && (0..4).contains(&wx) {
                                xr[((ch) * 4 + hy as usize) * 4 + wx as usize]
                            } else {
                                zx
                            };
                            let wval = wr[m * 4 + ky * 2 + kx] - zw[m];
                            want = want.wrapping_add((xval - zx).wrapping_mul(wval));
                        }
                    }
                    let got = acc[((m) * oh + oy) * ow + ox];
                    assert_eq!(got, want, "m={m} oy={oy} ox={ox}");
                }
            }
        }
    }

    #[test]
    fn review_axis_rank_zero_and_dequant_widening() {
        assert!(matches!(
            axis_index(0, 0),
            Err(Refusal::AxisOutOfRange { .. })
        ));
        assert!(matches!(
            axis_index(-1, 0),
            Err(Refusal::AxisOutOfRange { .. })
        ));
        let x0 = ArrayD::from_shape_vec(IxDyn(&[]), vec![2.0f32]).unwrap();
        let s1 = ArrayD::from_shape_vec(IxDyn(&[]), vec![0.5f32]).unwrap();
        // Scalar per-tensor quantization with 0-d scale still succeeds on 0-d x.
        let q = quantize_linear(x0.view(), s1.view(), None, 1, 0, EightBit::U8).unwrap();
        assert_eq!(q.iter().next().copied(), Some(4));
        // Block quantization or non-scalar scale on rank-0 x must refuse, not panic.
        let s_block = ArrayD::from_shape_vec(IxDyn(&[1]), vec![0.5f32]).unwrap();
        assert!(matches!(
            quantize_linear(x0.view(), s_block.view(), None, 0, 1, EightBit::U8),
            Err(Refusal::AxisOutOfRange { .. })
        ));
        assert!(matches!(
            dequantize_linear(&[2], &[], &[], &[0], None, 0, 0),
            Err(Refusal::AxisOutOfRange { .. })
        ));
        // i32::MIN - 1 must not wrap positive.
        let d = dequantize_linear(&[i32::MIN], &[1], &[1.0], &[], Some(vec![1]), 1, 0).unwrap();
        let dv = *d.iter().next().unwrap();
        assert!(dv < 0.0 && (dv + 2_147_483_648.0).abs() < 512.0, "{dv}");
    }

    #[test]
    fn review_conv_overflow_and_qlinear_scale_product_refused() {
        let x = [10i32; 5];
        let w = [1i32; 5];
        let mk = |d: [usize; 2], pads: [usize; 4]| IntConvSpec {
            groups: 1,
            pads,
            strides: [1, 1],
            dilations: d,
            kernel: [5, 1],
        };
        assert!(conv_integer_core(
            &x[..1],
            [1, 1, 1, 1],
            EightBit::U8,
            &w,
            [1, 1, 5, 1],
            EightBit::U8,
            0,
            &[0],
            &mk([1, 1], [0; 4])
        )
        .is_err());
        assert!(matches!(
            conv_integer_core(
                &x[..1],
                [1, 1, 1, 1],
                EightBit::U8,
                &w,
                [1, 1, 5, 1],
                EightBit::U8,
                0,
                &[0],
                &mk([1usize << 62, 1], [0; 4])
            ),
            Err(Refusal::Window { .. })
        ));
        assert!(conv_integer_core(
            &x[..1],
            [1, 1, 1, 1],
            EightBit::U8,
            &w,
            [1, 1, 5, 1],
            EightBit::U8,
            0,
            &[0],
            &mk([1, 1], [usize::MAX, 0, 1, 0])
        )
        .is_err());
        assert!(qlinear_matmul(
            &[1],
            &[1, 1],
            &[1],
            &[1, 1],
            EightBit::U8,
            EightBit::U8,
            one(1e20),
            one(0),
            one(1e20),
            one(0),
            one(1e38),
            one(7),
            EightBit::U8
        )
        .is_err());
        assert!(qlinear_matmul(
            &[0],
            &[1, 1],
            &[1],
            &[1, 1],
            EightBit::U8,
            EightBit::U8,
            one(1e20),
            one(0),
            one(1e20),
            one(0),
            one(1e38),
            one(7),
            EightBit::U8
        )
        .is_err());
        assert!(qlinear_conv_requant(
            &[1],
            &[1, 1, 1, 1],
            None,
            1e20,
            &[1e20],
            EightBit::U8,
            7,
            1e38
        )
        .is_err());
        // Finite multiplier with zero accumulator yields y_zero_point (7), never NaN-cast 0.
        let ok = qlinear_conv_requant(&[0], &[1, 1, 1, 1], None, 1.0, &[1.0], EightBit::U8, 7, 1.0)
            .unwrap();
        match ok {
            Codes::U8(a) => assert_eq!(a.iter().next().copied(), Some(7)),
            Codes::I8(_) => panic!("expected u8"),
        }
    }

    #[test]
    fn review_qlinear_big_acc_documents_ort_f32_convention() {
        // Matches ORT 1.32 native QLinearMatMul (measured 64: f32 acc conversion + f32 multiplier).
        let mut a = vec![255i32; 262];
        a[260] = 7;
        a[261] = 4;
        let mut b = vec![255i32; 262];
        b[260] = 255;
        b[261] = 1;
        let y = qlinear_matmul(
            &a,
            &[1, 262],
            &b,
            &[262, 1],
            EightBit::U8,
            EightBit::U8,
            one(1.0),
            one(0),
            one(2.0f32.powi(-18)),
            one(0),
            one(1.0),
            one(0),
            EightBit::U8,
        )
        .unwrap();
        match y {
            Codes::U8(arr) => assert_eq!(arr.iter().next().copied(), Some(64)),
            Codes::I8(_) => panic!("expected u8"),
        }
    }

    /// Codes of one accumulator row, and the same codes computed in f64.
    fn requant_pair(acc: &[i32], xs: f32, ws: f32, ys: f32) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let got = qlinear_conv_requant(
            acc,
            &[1, 1, 1, acc.len()],
            None,
            xs,
            &[ws],
            EightBit::U8,
            3,
            ys,
        )
        .unwrap();
        let got = match got {
            Codes::U8(a) => a.iter().map(|&c| c as i32).collect(),
            Codes::I8(a) => a.iter().map(|&c| c as i32).collect(),
        };
        let real: Vec<f64> = acc
            .iter()
            .map(|&v| v as f64 * (xs as f64 * ws as f64) / ys as f64)
            .collect();
        let want = real
            .iter()
            .map(|r| (r.round_ties_even() + 3.0).clamp(0.0, 255.0) as i32)
            .collect();
        (got, want, real)
    }

    #[test]
    fn f32_requantization_is_at_most_one_code_from_the_exact_result() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut off_by_one = 0usize;
        for _ in 0..4000 {
            let mant = |r: u64| 1.0 + (r >> 41) as f32 / (1u32 << 23) as f32;
            let (xs, ws) = (mant(next()) * 0.01, mant(next()) * 0.01);
            // Accumulators next to a rounding tie, where a difference can occur.
            let ys = xs * ws * 2f32.powi(14 + (next() % 7) as i32) * mant(next());
            let step = ys as f64 / (xs as f64 * ws as f64);
            let acc: Vec<i32> = (0..64)
                .map(|k| ((k as f64 * 4.0 + 0.5) * step) as i32 + (next() % 3) as i32 - 1)
                .collect();
            let (got, want, real) = requant_pair(&acc, xs, ws, ys);
            for ((g, w), r) in got.iter().zip(&want).zip(&real) {
                assert!((g - w).abs() <= 1, "{g} {w} {r}");
                if g != w {
                    off_by_one += 1;
                    let to_tie = ((r - r.floor()) - 0.5).abs();
                    assert!(to_tie <= r.abs() * 2f64.powi(-21), "{r}");
                }
            }
        }
        assert!(off_by_one > 0, "the inputs must reach the difference");
    }

    #[test]
    fn a_subnormal_scale_product_is_outside_the_one_code_bound() {
        // 1.4 * 2^-149 rounds to 2^-149, so the multiplier loses 0.4.
        let (xs, ws, ys) = (2f32.powi(-75) * 1.4, 2f32.powi(-74), f32::from_bits(1));
        let (got, want, _) = requant_pair(&[100], xs, ws, ys);
        assert_eq!((got[0], want[0]), (103, 143));
    }

    #[test]
    fn blocks_share_a_scale_and_a_wrong_shape_is_refused() {
        // 2 x 3, blocks of 2 on axis 1: the third column has its own scale.
        let x = [10, 20, 30, 40, 50, 60];
        let scale = [1.0, 0.5, 2.0, 0.25];
        let zp = || Some(vec![1, 2, 3, 4]);
        let y = dequantize_linear(&x, &[2, 3], &scale, &[2, 2], zp(), -1, 2).unwrap();
        assert_eq!(
            y.iter().copied().collect::<Vec<_>>(),
            [9.0, 19.0, 14.0, 74.0, 94.0, 14.0]
        );
        let s = ndarray::arr2(&[[1.0f32, 0.5], [2.0, 0.25]]).into_dyn();
        let back = quantize_linear(y.view(), s.view(), zp(), 1, 2, EightBit::U8).unwrap();
        assert_eq!(back.iter().copied().collect::<Vec<_>>(), x);
        // The same four scales in another shape.
        assert!(dequantize_linear(&x, &[2, 3], &scale, &[4], zp(), 1, 2).is_err());
        assert!(dequantize_linear(&x, &[2, 3], &scale, &[1, 4], zp(), 1, 2).is_err());
        let flat = s.into_shape_with_order(IxDyn(&[4])).unwrap();
        assert!(quantize_linear(y.view(), flat.view(), zp(), 1, 2, EightBit::U8).is_err());
        assert!(dequantize_linear(&x, &[2, 3], &scale, &[2, 2], Some(vec![1]), 1, 2).is_err());
    }
}
