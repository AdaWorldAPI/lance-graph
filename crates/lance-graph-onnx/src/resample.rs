//! Spatial resampling and transposed convolution ONNX operators:
//! `ConvTranspose`, `Resize` (nearest and linear) and 2-D `GridSample`.
//! Coordinate transforms and interpolation kernels are the ONNX formulas;
//! `cubic_coeff_a` for GridSample cubic is `-0.75`.

use crate::nn::AutoPad;
use crate::Refusal;

/// `ConvTranspose` attributes, one value per spatial axis.
#[derive(Debug, Clone)]
pub struct ConvTransposeSpec {
    pub groups: usize,
    pub auto_pad: AutoPad,
    /// All starts, then all ends. Ignored when `output_shape` is set.
    pub pads: Vec<usize>,
    pub strides: Vec<usize>,
    pub dilations: Vec<usize>,
    pub kernel: Vec<usize>,
    pub output_padding: Vec<usize>,
    /// Spatial axes only (batch and channel not included).
    pub output_shape: Option<Vec<usize>>,
}

/// `ConvTranspose` with one to three spatial axes: `x [N, C, ..]`, weights
/// `[C, M/group, ..]`, bias `[M]`. Computed as the scatter adjoint of the direct
/// convolution: input `(n, c, i)` times `W[c, m, k]` adds into output
/// `(n, g * mg + m, i * stride + k * dilation - pad)`, per spatial axis.
pub fn conv_transpose_f32(
    x: &[f32],
    x_dims: &[usize],
    w: &[f32],
    w_dims: &[usize],
    bias: Option<&[f32]>,
    spec: &ConvTransposeSpec,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    let axes = x_dims.len().saturating_sub(2);
    for (what, expected, got) in [
        (
            "ConvTranspose spatial axes, at most 3",
            axes.clamp(1, 3),
            axes,
        ),
        ("ConvTranspose weight rank", x_dims.len(), w_dims.len()),
        ("ConvTranspose pads", 2 * axes, spec.pads.len()),
        ("ConvTranspose strides", axes, spec.strides.len()),
        ("ConvTranspose dilations", axes, spec.dilations.len()),
        ("ConvTranspose kernel", axes, spec.kernel.len()),
        (
            "ConvTranspose output_padding",
            axes,
            spec.output_padding.len(),
        ),
        (
            "ConvTranspose output_shape",
            axes,
            spec.output_shape.as_ref().map_or(axes, Vec::len),
        ),
        ("ConvTranspose input", x_dims.iter().product(), x.len()),
        ("ConvTranspose weight", w_dims.iter().product(), w.len()),
    ] {
        if expected != got {
            return Err(Refusal::Length {
                what,
                expected,
                got,
            });
        }
    }
    let (n, c, wc, mg) = (x_dims[0], x_dims[1], w_dims[0], w_dims[1]);
    let m_total = mg * spec.groups;
    if spec.groups == 0
        || c % spec.groups != 0
        || wc != c
        || mg == 0
        || w_dims[2..] != spec.kernel[..]
    {
        return Err(Refusal::Group {
            group: spec.groups,
            channels: c,
            filters: m_total,
            filter_channels: wc,
        });
    }
    if let Some(b) = bias {
        if b.len() != m_total {
            return Err(Refusal::Length {
                what: "ConvTranspose bias",
                expected: m_total,
                got: b.len(),
            });
        }
    }
    // Nothing takes `pads` together with `auto_pad`.
    if spec.output_shape.is_none()
        && spec.auto_pad != AutoPad::NotSet
        && spec.pads.iter().any(|&p| p != 0)
    {
        return Err(Refusal::ZeroParameter("ConvTranspose pads with auto_pad"));
    }

    // Axes that are not there have one element, kernel 1 and no padding.
    let missing = 3 - axes;
    let (mut input, mut kernel, mut out) = ([1usize; 3], [1usize; 3], [1usize; 3]);
    let (mut stride, mut dilation, mut start) = ([1usize; 3], [1usize; 3], [0i64; 3]);
    for a in 0..axes {
        let (i, k) = (x_dims[2 + a], w_dims[2 + a]);
        let (s, d, extra) = (spec.strides[a], spec.dilations[a], spec.output_padding[a]);
        if s == 0 || d == 0 || k == 0 || i == 0 {
            return Err(Refusal::ZeroParameter(
                "ConvTranspose input/stride/dilation/kernel",
            ));
        }
        if extra >= s.max(d) {
            return Err(Refusal::ZeroParameter("ConvTranspose output_padding"));
        }
        // Without padding.
        let full = s * (i - 1) + extra + d * (k - 1) + 1;
        let same = matches!(spec.auto_pad, AutoPad::SameUpper | AutoPad::SameLower);
        let wanted = match &spec.output_shape {
            Some(shape) => Some(shape[a]),
            // A kernel narrower than its stride does not reach `input * stride`.
            // ONNX's text asks for that shape, its shape inference and ONNX
            // Runtime for the smaller one.
            None if same && i * s > full => {
                return Err(Refusal::Window {
                    extent: i * s,
                    padded: full,
                    what: "ConvTranspose SAME with a kernel narrower than its stride",
                });
            }
            None => same.then_some(i * s),
        };
        let (size, begin) = match wanted {
            Some(0) => return Err(Refusal::ZeroParameter("ConvTranspose output_shape")),
            // An output larger than `full` grows at the end only.
            Some(o) => (o, spec.auto_pad.split(full.saturating_sub(o)).0),
            None => {
                let (b, e) = (spec.pads[a], spec.pads[a + axes]);
                (full.saturating_sub(b + e), b)
            }
        };
        if size == 0 {
            return Err(Refusal::Window {
                extent: full,
                padded: 0,
                what: "ConvTranspose non-positive output extent",
            });
        }
        let at = missing + a;
        (input[at], kernel[at], out[at]) = (i, k, size);
        (stride[at], dilation[at], start[at]) = (s, d, begin as i64);
    }

    let (cells, taps) = (
        out.iter().product::<usize>(),
        kernel.iter().product::<usize>(),
    );
    let mut y = vec![0.0f32; n * m_total * cells];
    if let Some(b) = bias {
        for (block, &bv) in y.chunks_exact_mut(cells).zip(b.iter().cycle()) {
            block.fill(bv);
        }
    }
    // Where input `i` and kernel element `k` land on axis `a`.
    let land = |a: usize, i: usize, k: usize| {
        let o = (i * stride[a] + k * dilation[a]) as i64 - start[a];
        usize::try_from(o).ok().filter(|&o| o < out[a])
    };
    let (points, cg) = (input.iter().product::<usize>(), c / spec.groups);
    for (at, &v) in x.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        let (rest, i2) = (at / input[2], at % input[2]);
        let (rest, i1) = (rest / input[1], rest % input[1]);
        let (rest, i0) = (rest / input[0], rest % input[0]);
        debug_assert_eq!(rest, at / points);
        let (ni, ci) = (rest / c, rest % c);
        for m in 0..mg {
            let block = (ni * m_total + ci / cg * mg + m) * cells;
            let filter = &w[(ci * mg + m) * taps..][..taps];
            for k0 in 0..kernel[0] {
                let Some(o0) = land(0, i0, k0) else { continue };
                for k1 in 0..kernel[1] {
                    let Some(o1) = land(1, i1, k1) else { continue };
                    let row = &filter[(k0 * kernel[1] + k1) * kernel[2]..][..kernel[2]];
                    let line = block + (o0 * out[1] + o1) * out[2];
                    for (k2, &wv) in row.iter().enumerate() {
                        if let Some(o2) = land(2, i2, k2) {
                            y[line + o2] += v * wv;
                        }
                    }
                }
            }
        }
    }
    let shape = [&[n, m_total], &out[missing..]].concat();
    Ok((y, shape))
}

/// Per-axis resampling plan `(source index 0, source index 1, weight 1)` for
/// linear mode; for nearest `index` holds the chosen clamped source index.
#[derive(Debug, Clone)]
enum AxisTable {
    Nearest(Vec<usize>),
    Linear {
        i0: Vec<usize>,
        i1: Vec<usize>,
        w1: Vec<f32>,
    },
}

fn axis_plan(
    in_d: usize,
    scale_arg: Option<f32>,
    size_arg: Option<i64>,
    coord_mode: &str,
    mode: &str,
    nearest_mode: &str,
) -> Result<(usize, AxisTable), Refusal> {
    let out_d = match (size_arg, scale_arg) {
        (Some(sz), _) => {
            if sz <= 0 {
                return Err(Refusal::ZeroParameter("Resize size"));
            }
            sz as usize
        }
        (None, Some(s)) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(Refusal::ZeroParameter("Resize scale"));
            }
            ((in_d as f32) * s).floor() as usize
        }
        (None, None) => in_d,
    };
    if out_d == 0 {
        return Err(Refusal::ZeroParameter("Resize output dimension"));
    }
    // Given scale is used verbatim; only when `sizes` is supplied is the ratio
    // input/output the effective scale.
    // Denominator of coordinate division: given scales are used verbatim;
    // when `sizes` is given the reciprocal ratio out/in is used.
    let denom = scale_arg.unwrap_or_else(|| out_d as f32 / in_d as f32);
    let mut coords = Vec::with_capacity(out_d);
    for i in 0..out_d {
        let f = i as f32;
        let c = match coord_mode {
            "asymmetric" => f / denom,
            "half_pixel" => (f + 0.5) / denom - 0.5,
            "pytorch_half_pixel" => {
                if out_d == 1 {
                    0.0
                } else {
                    (f + 0.5) / denom - 0.5
                }
            }
            "align_corners" => {
                if out_d <= 1 {
                    0.0
                } else {
                    f * (in_d.saturating_sub(1)) as f32 / (out_d - 1) as f32
                }
            }
            _ => {
                return Err(Refusal::ZeroParameter(
                    "Resize coordinate_transformation_mode",
                ))
            }
        };
        coords.push(c);
    }
    if mode == "nearest" {
        let mut idx = Vec::with_capacity(out_d);
        for c in coords {
            let r = match nearest_mode {
                "round_prefer_floor" => (c - 0.5).ceil(),
                "round_prefer_ceil" => (c + 0.5).floor(),
                "floor" => c.floor(),
                "ceil" => c.ceil(),
                _ => return Err(Refusal::ZeroParameter("Resize nearest_mode")),
            } as i64;
            idx.push(r.clamp(0, in_d as i64 - 1) as usize);
        }
        Ok((out_d, AxisTable::Nearest(idx)))
    } else if mode == "linear" {
        let mut i0 = Vec::with_capacity(out_d);
        let mut i1 = Vec::with_capacity(out_d);
        let mut w1 = Vec::with_capacity(out_d);
        for c in coords {
            let fl = c.floor();
            let a = (fl as i64).clamp(0, in_d as i64 - 1) as usize;
            let b = ((fl as i64) + 1).clamp(0, in_d as i64 - 1) as usize;
            // For positions beyond the last pixel, weights collapse to the edge
            // pixel because i0 == i1 once floored >= in_d - 1? At fl = in_d - 1,
            // i0 = in_d-1, i1 = in_d-1, so a/b blend equals v[in_d-1].
            let mut weight = c - fl;
            if a == b {
                weight = 0.0;
            }
            i0.push(a);
            i1.push(b);
            w1.push(weight);
        }
        Ok((out_d, AxisTable::Linear { i0, i1, w1 }))
    } else {
        Err(Refusal::ZeroParameter("Resize mode"))
    }
}

/// Apply one axis table to a contiguous row-major tensor of shape `dims`.
fn apply_axis(
    cur: &[f32],
    dims: &[usize],
    axis: usize,
    out_d: usize,
    table: &AxisTable,
) -> (Vec<f32>, Vec<usize>) {
    let outer: usize = dims[..axis].iter().product();
    let in_d = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();
    let mut out_dims = dims.to_vec();
    out_dims[axis] = out_d;
    let mut out = vec![0.0f32; outer * out_d * inner];
    match table {
        AxisTable::Nearest(idx) => {
            for o in 0..outer {
                for (t, &it) in idx.iter().enumerate() {
                    let src = (o * in_d + it) * inner;
                    let dst = (o * out_d + t) * inner;
                    out[dst..dst + inner].copy_from_slice(&cur[src..src + inner]);
                }
            }
        }
        AxisTable::Linear { i0, i1, w1 } => {
            for o in 0..outer {
                for t in 0..out_d {
                    let s0 = (o * in_d + i0[t]) * inner;
                    let s1 = (o * in_d + i1[t]) * inner;
                    let dst = (o * out_d + t) * inner;
                    let w = w1[t];
                    let cw = 1.0 - w;
                    for j in 0..inner {
                        out[dst + j] = cur[s0 + j] * cw + cur[s1 + j] * w;
                    }
                }
            }
        }
    }
    (out, out_dims)
}

/// Execution strategy for comparing Resize physical lifetimes.
///
/// Linear C and D preserve exact intermediate f32 rounding (`v0*cw + v1*w`
/// per stage) and apply to rank 2; for other ranks they fall back to B
/// (`BorrowedConventional`), reported by [`ResizeRecipe::is_fallback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeExecution {
    /// A. Conventional materialization: `x.to_vec()` plus per-stage `Vec`s.
    ConventionalMaterialized,
    /// B. Borrowed input with conventional stages (production linear path).
    BorrowedConventional,
    /// C. Bounded single-row intermediate retention (rank 2 linear): one
    /// reusable intermediate row is computed once and consumed immediately.
    BoundedRowRetention,
    /// D. Demand-driven recomputation (rank 2 linear): per output element,
    /// only the needed preceding-stage values are recomputed from borrowed
    /// `x` in f32 locals; no intermediate row Vec exists at all.
    DemandRecomputation,
}

/// A prepared, scale- and layout-bound coordinate recipe over a shape.
///
/// Validity context: bound at `prepare` time to `(dims, scales, sizes, mode,
/// coord_mode, nearest_mode)`. Reusing a recipe on a buffer whose length does
/// not equal `dims` product is a typed `Refusal::Length`; changing scales or
/// coordinate modes requires preparing a new recipe (no in-place mutation).
#[derive(Debug, Clone)]
pub struct ResizeRecipe {
    dims: Vec<usize>,
    out_dims: Vec<usize>,
    plans: Vec<AxisTable>,
    nearest: bool,
}

impl ResizeRecipe {
    /// Validate parameters and build per-axis coordinate tables once.
    pub fn prepare(
        dims: &[usize],
        scales: Option<&[f32]>,
        sizes: Option<&[i64]>,
        mode: &str,
        coord_mode: &str,
        nearest_mode: &str,
    ) -> Result<Self, Refusal> {
        if dims.is_empty() {
            return Err(Refusal::Length {
                what: "Resize input",
                expected: 0,
                got: 0,
            });
        }
        if let Some(s) = scales {
            if s.len() != dims.len() {
                return Err(Refusal::Length {
                    what: "Resize scales",
                    expected: dims.len(),
                    got: s.len(),
                });
            }
        }
        if let Some(sz) = sizes {
            if sz.len() != dims.len() {
                return Err(Refusal::Length {
                    what: "Resize sizes",
                    expected: dims.len(),
                    got: sz.len(),
                });
            }
        }
        let mut out_dims = dims.to_vec();
        let mut plans = Vec::with_capacity(dims.len());
        for axis in 0..dims.len() {
            let in_d = out_dims[axis];
            let sa = scales.map(|s| s[axis]);
            let sz = sizes.map(|s| s[axis]);
            let (out_d, plan) = axis_plan(in_d, sa, sz, coord_mode, mode, nearest_mode)?;
            out_dims[axis] = out_d;
            plans.push(plan);
        }
        Ok(Self {
            dims: dims.to_vec(),
            out_dims,
            plans,
            nearest: mode == "nearest",
        })
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn out_dims(&self) -> &[usize] {
        &self.out_dims
    }

    pub fn is_linear(&self) -> bool {
        !self.nearest
    }

    /// Whether executing `strategy` falls back to B rather than running its
    /// own strategy path.
    pub fn is_fallback(&self, strategy: ResizeExecution) -> bool {
        match strategy {
            ResizeExecution::ConventionalMaterialized | ResizeExecution::BorrowedConventional => {
                false
            }
            ResizeExecution::BoundedRowRetention | ResizeExecution::DemandRecomputation => {
                !self.nearest && self.dims.len() != 2
            }
        }
    }

    /// Execute over borrowed `x` (never copied unless strategy A is chosen).
    pub fn execute(
        &self,
        x: &[f32],
        strategy: ResizeExecution,
    ) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        if x.len() != self.dims.iter().product::<usize>() {
            return Err(Refusal::Length {
                what: "Resize input",
                expected: self.dims.iter().product(),
                got: x.len(),
            });
        }
        if self.nearest {
            if strategy == ResizeExecution::ConventionalMaterialized {
                return self.conventional(x);
            }
            return self.nearest_direct(x);
        }
        match strategy {
            ResizeExecution::ConventionalMaterialized => self.conventional(x),
            ResizeExecution::BorrowedConventional => self.borrowed_conventional(x),
            ResizeExecution::BoundedRowRetention if self.dims.len() == 2 => self.row_retained(x),
            ResizeExecution::DemandRecomputation if self.dims.len() == 2 => {
                self.demand_recompute(x)
            }
            _ => self.borrowed_conventional(x),
        }
    }

    fn conventional(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        let mut cur = x.to_vec();
        let mut cur_dims = self.dims.clone();
        for (axis, plan) in self.plans.iter().enumerate() {
            let (next, nd) = apply_axis(&cur, &cur_dims, axis, self.out_dims[axis], plan);
            cur = next;
            cur_dims = nd;
        }
        Ok((cur, self.out_dims.clone()))
    }

    fn nearest_direct(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        let rank = self.dims.len();
        let out_last = self.out_dims[rank - 1];
        let out_elems: usize = self.out_dims.iter().product();
        let mut y = vec![0.0f32; out_elems];
        let AxisTable::Nearest(last_idx) = &self.plans[rank - 1] else {
            return Err(Refusal::ZeroParameter("Resize mode"));
        };
        if rank == 1 {
            for (j, &si) in last_idx.iter().enumerate() {
                y[j] = x[si];
            }
            return Ok((y, self.out_dims.clone()));
        }
        let mut src_strides = vec![1usize; rank];
        for d in (0..rank - 1).rev() {
            src_strides[d] = src_strides[d + 1] * self.dims[d + 1];
        }
        let outer = out_elems / out_last;
        // Odometer over non-last output coordinates: integer carry only per
        // outer row, zero per-element division/modulo in the inner loop.
        let mut coord = vec![0usize; rank - 1];
        for o in 0..outer {
            if o > 0 {
                for d in (0..rank - 1).rev() {
                    coord[d] += 1;
                    if coord[d] < self.out_dims[d] {
                        break;
                    }
                    coord[d] = 0;
                }
            }
            let mut base = 0usize;
            for d in 0..rank - 1 {
                if let AxisTable::Nearest(idx_d) = &self.plans[d] {
                    base += idx_d[coord[d]] * src_strides[d];
                }
            }
            let dst = o * out_last;
            for (j, &si) in last_idx.iter().enumerate() {
                y[dst + j] = x[base + si];
            }
        }
        Ok((y, self.out_dims.clone()))
    }

    fn borrowed_conventional(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        let rank = self.dims.len();
        let inner0: usize = self.dims[1..].iter().product();
        let mut cur = vec![0.0f32; self.out_dims[0] * inner0];
        stage0_linear_into(x, &self.plans[0], inner0, &mut cur);
        if rank == 1 {
            return Ok((cur, self.out_dims.clone()));
        }
        let mut cur_dims = self.dims.clone();
        cur_dims[0] = self.out_dims[0];
        for axis in 1..rank {
            let (next, nd) = apply_axis(
                &cur,
                &cur_dims,
                axis,
                self.out_dims[axis],
                &self.plans[axis],
            );
            cur = next;
            cur_dims = nd;
        }
        Ok((cur, self.out_dims.clone()))
    }

    fn row_retained(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        let (out_h, out_w) = (self.out_dims[0], self.out_dims[1]);
        let in_w = self.dims[1];
        let (r0, c1) = (&self.plans[0], &self.plans[1]);
        let (
            AxisTable::Linear {
                i0: ri0,
                i1: ri1,
                w1: rw,
            },
            AxisTable::Linear {
                i0: ci0,
                i1: ci1,
                w1: cw,
            },
        ) = (r0, c1)
        else {
            return Err(Refusal::ZeroParameter("Resize mode"));
        };
        let mut out = vec![0.0f32; out_h * out_w];
        // One reusable intermediate row; each intermediate element is computed
        // exactly once and consumed by row-local stage 1 before row advances.
        let mut row = vec![0.0f32; in_w];
        for r in 0..out_h {
            let (s0, s1, rwt) = (ri0[r] * in_w, ri1[r] * in_w, rw[r]);
            let rcw = 1.0 - rwt;
            for j in 0..in_w {
                row[j] = x[s0 + j] * rcw + x[s1 + j] * rwt;
            }
            let dst = r * out_w;
            for k in 0..out_w {
                let w = cw[k];
                let ccw = 1.0 - w;
                out[dst + k] = row[ci0[k]] * ccw + row[ci1[k]] * w;
            }
        }
        Ok((out, self.out_dims.clone()))
    }

    fn demand_recompute(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        let (out_h, out_w) = (self.out_dims[0], self.out_dims[1]);
        let in_w = self.dims[1];
        let (
            AxisTable::Linear {
                i0: ri0,
                i1: ri1,
                w1: rw,
            },
            AxisTable::Linear {
                i0: ci0,
                i1: ci1,
                w1: cw,
            },
        ) = (&self.plans[0], &self.plans[1])
        else {
            return Err(Refusal::ZeroParameter("Resize mode"));
        };
        let mut out = vec![0.0f32; out_h * out_w];
        // Zero intermediate row buffer: per demanded output element, recompute
        // only the two needed preceding-stage values in f32 locals.
        for r in 0..out_h {
            let (s0, s1, rwt) = (ri0[r] * in_w, ri1[r] * in_w, rw[r]);
            let rcw = 1.0 - rwt;
            let dst = r * out_w;
            for k in 0..out_w {
                let (ja, jb) = (ci0[k], ci1[k]);
                let m0 = x[s0 + ja] * rcw + x[s1 + ja] * rwt;
                let m1 = x[s0 + jb] * rcw + x[s1 + jb] * rwt;
                let w = cw[k];
                let ccw = 1.0 - w;
                out[dst + k] = m0 * ccw + m1 * w;
            }
        }
        Ok((out, self.out_dims.clone()))
    }
}

/// Stage 0 of linear separable Resize from borrowed `x` directly into `dst`
/// (`outer == 1` for axis 0). Identical per-element f32 expression to
/// `apply_axis` Linear.
fn stage0_linear_into(x: &[f32], table: &AxisTable, inner: usize, dst: &mut [f32]) {
    let AxisTable::Linear { i0, i1, w1 } = table else {
        unreachable!("stage0_linear_into called on non-linear table");
    };
    let out_d = i0.len();
    for t in 0..out_d {
        let s0 = i0[t] * inner;
        let s1 = i1[t] * inner;
        let o = t * inner;
        let w = w1[t];
        let cw = 1.0 - w;
        for j in 0..inner {
            dst[o + j] = x[s0 + j] * cw + x[s1 + j] * w;
        }
    }
}

/// Separable `Resize` (one table per axis applied axis by axis). `scales` is a
/// per-axis slice of length `dims.len()`; `sizes` (if given) overrides `scales`.
///
/// Nearest borrows `x` and writes final `y` by coordinate address without
/// materializing an input copy or per-axis intermediates. Linear uses
/// `ResizeExecution::BorrowedConventional` (conventional per-stage f32
/// rounding and order; only the initial `x.to_vec()` copy is removed).
pub fn resize_f32(
    x: &[f32],
    dims: &[usize],
    scales: Option<&[f32]>,
    sizes: Option<&[i64]>,
    mode: &str,
    coord_mode: &str,
    nearest_mode: &str,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    if dims.iter().product::<usize>() != x.len() || dims.is_empty() {
        return Err(Refusal::Length {
            what: "Resize input",
            expected: dims.iter().product(),
            got: x.len(),
        });
    }
    let recipe = ResizeRecipe::prepare(dims, scales, sizes, mode, coord_mode, nearest_mode)?;
    recipe.execute(x, ResizeExecution::BorrowedConventional)
}

fn keys_cubic(distance: f64) -> f64 {
    let a = -0.75f64;
    let d = distance.abs();
    if d <= 1.0 {
        (a + 2.0) * d * d * d - (a + 3.0) * d * d + 1.0
    } else if d < 2.0 {
        a * d * d * d - 5.0 * a * d * d + 8.0 * a * d - 4.0 * a
    } else {
        0.0
    }
}

/// 2-D `GridSample` (`x` NCHW `[N, C, H, W]`, `grid` `[N, Ho, Wo, 2]` with last
/// coordinate `(x, y)`). Modes `linear`/`bilinear` and `cubic`/`bicubic`
/// (`cubic_coeff_a = -0.75`), padding `zeros` or `border`.
pub fn grid_sample_f32(
    x: &[f32],
    x_dims: [usize; 4],
    grid: &[f32],
    g_dims: [usize; 4],
    mode: &str,
    padding_mode: &str,
    align_corners: bool,
) -> Result<(Vec<f32>, [usize; 4]), Refusal> {
    let [n, c, h, w] = x_dims;
    let [gn, gh, gw, two] = g_dims;
    if gn != n
        || two != 2
        || x.len() != n * c * h * w
        || grid.len() != n * gh * gw * 2
        || h == 0
        || w == 0
    {
        return Err(Refusal::InnerDimension { lhs: gn, rhs: n });
    }
    let linear = matches!(mode, "linear" | "bilinear");
    let cubic = matches!(mode, "cubic" | "bicubic");
    if !linear && !cubic {
        return Err(Refusal::ZeroParameter("GridSample mode"));
    }
    if padding_mode != "zeros" && padding_mode != "border" {
        return Err(Refusal::ZeroParameter("GridSample padding_mode"));
    }
    let border = padding_mode == "border";
    let sample = |yi: i64, xi: i64, ni: usize, ch: usize| -> f64 {
        if border {
            let yy = yi.clamp(0, h as i64 - 1) as usize;
            let xx = xi.clamp(0, w as i64 - 1) as usize;
            f64::from(x[((ni * c + ch) * h + yy) * w + xx])
        } else if yi >= 0 && yi < h as i64 && xi >= 0 && xi < w as i64 {
            f64::from(x[((ni * c + ch) * h + yi as usize) * w + xi as usize])
        } else {
            0.0
        }
    };
    let to_px = |g: f32, extent: usize| -> f64 {
        let gf = f64::from(g);
        if align_corners {
            (gf + 1.0) * (extent.saturating_sub(1)) as f64 * 0.5
        } else {
            (gf + 1.0) * extent as f64 * 0.5 - 0.5
        }
    };
    let out_dims = [n, c, gh, gw];
    let mut out = vec![0.0f32; n * c * gh * gw];
    for ni in 0..n {
        for oy in 0..gh {
            for ox in 0..gw {
                let go = ((ni * gh + oy) * gw + ox) * 2;
                let px = to_px(grid[go], w);
                let py = to_px(grid[go + 1], h);
                for ch in 0..c {
                    let val = if linear {
                        let x0 = px.floor();
                        let y0 = py.floor();
                        let dx = px - x0;
                        let dy = py - y0;
                        let (ix, iy) = (x0 as i64, y0 as i64);
                        let v00 = sample(iy, ix, ni, ch);
                        let v10 = sample(iy, ix + 1, ni, ch);
                        let v01 = sample(iy + 1, ix, ni, ch);
                        let v11 = sample(iy + 1, ix + 1, ni, ch);
                        (1.0 - dy) * ((1.0 - dx) * v00 + dx * v10)
                            + dy * ((1.0 - dx) * v01 + dx * v11)
                    } else {
                        let bx = px.floor() as i64;
                        let by = py.floor() as i64;
                        let mut acc = 0.0f64;
                        for dy in -1i64..=2 {
                            let wy = keys_cubic((by + dy) as f64 - py);
                            if wy == 0.0 {
                                continue;
                            }
                            for dx in -1i64..=2 {
                                let wx = keys_cubic((bx + dx) as f64 - px);
                                if wx != 0.0 {
                                    acc += wx * wy * sample(by + dy, bx + dx, ni, ch);
                                }
                            }
                        }
                        acc
                    };
                    out[((ni * c + ch) * gh + oy) * gw + ox] = val as f32;
                }
            }
        }
    }
    Ok((out, out_dims))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact IEEE value bits for non-NaN (preserves -0/+0 sign and Inf), NaN
    /// position parity without pinning LLVM-commutable NaN payload/sign bits.
    fn assert_value_bits(u: f32, v: f32, ctx: &str) {
        if u.is_nan() || v.is_nan() {
            assert!(u.is_nan() && v.is_nan(), "NaN position mismatch: {ctx}");
        } else {
            assert_eq!(u.to_bits(), v.to_bits(), "value bits mismatch: {ctx}");
        }
    }

    /// Apply one axis table to a contiguous row-major tensor of shape `dims`.
    fn apply_axis_ref(
        cur: &[f32],
        dims: &[usize],
        axis: usize,
        out_d: usize,
        table: &AxisTable,
    ) -> (Vec<f32>, Vec<usize>) {
        let outer: usize = dims[..axis].iter().product();
        let in_d = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();
        let mut out_dims = dims.to_vec();
        out_dims[axis] = out_d;
        let mut out = vec![0.0f32; outer * out_d * inner];
        match table {
            AxisTable::Nearest(idx) => {
                for o in 0..outer {
                    for (t, &it) in idx.iter().enumerate() {
                        let src = (o * in_d + it) * inner;
                        let dst = (o * out_d + t) * inner;
                        out[dst..dst + inner].copy_from_slice(&cur[src..src + inner]);
                    }
                }
            }
            AxisTable::Linear { i0, i1, w1 } => {
                for o in 0..outer {
                    for t in 0..out_d {
                        let s0 = (o * in_d + i0[t]) * inner;
                        let s1 = (o * in_d + i1[t]) * inner;
                        let dst = (o * out_d + t) * inner;
                        let w = w1[t];
                        let cw = 1.0 - w;
                        for j in 0..inner {
                            out[dst + j] = cur[s0 + j] * cw + cur[s1 + j] * w;
                        }
                    }
                }
            }
        }
        (out, out_dims)
    }

    /// Separable `Resize` (one table per axis applied axis by axis). `scales` is a
    /// per-axis slice of length `dims.len()`; `sizes` (if given) overrides `scales`.
    fn resize_f32_ref(
        x: &[f32],
        dims: &[usize],
        scales: Option<&[f32]>,
        sizes: Option<&[i64]>,
        mode: &str,
        coord_mode: &str,
        nearest_mode: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
        if dims.iter().product::<usize>() != x.len() || dims.is_empty() {
            return Err(Refusal::Length {
                what: "Resize input",
                expected: dims.iter().product(),
                got: x.len(),
            });
        }
        if let Some(s) = scales {
            if s.len() != dims.len() {
                return Err(Refusal::Length {
                    what: "Resize scales",
                    expected: dims.len(),
                    got: s.len(),
                });
            }
        }
        if let Some(sz) = sizes {
            if sz.len() != dims.len() {
                return Err(Refusal::Length {
                    what: "Resize sizes",
                    expected: dims.len(),
                    got: sz.len(),
                });
            }
        }
        let mut cur = x.to_vec();
        let mut cur_dims = dims.to_vec();
        for axis in 0..dims.len() {
            let sa = scales.map(|s| s[axis]);
            let sz = sizes.map(|s| s[axis]);
            let (out_d, plan) = axis_plan(cur_dims[axis], sa, sz, coord_mode, mode, nearest_mode)?;
            let (next, nd) = apply_axis_ref(&cur, &cur_dims, axis, out_d, &plan);
            cur = next;
            cur_dims = nd;
        }
        Ok((cur, cur_dims))
    }

    #[test]
    fn conv_transpose_impulse_matches_scatter_and_output_shape_auto_pads() {
        let x = vec![1.0f32; 9];
        let w: Vec<f32> = (1..=9u8).map(f32::from).collect();
        let spec = ConvTransposeSpec {
            groups: 1,
            auto_pad: AutoPad::NotSet,
            pads: vec![0; 4],
            strides: vec![1, 1],
            dilations: vec![1, 1],
            kernel: vec![3, 3],
            output_padding: vec![0, 0],
            output_shape: None,
        };
        let (y, dims) =
            conv_transpose_f32(&x, &[1, 1, 3, 3], &w, &[1, 1, 3, 3], None, &spec).unwrap();
        assert_eq!(dims, [1, 1, 5, 5]);
        assert_eq!(&y[..4], &[1.0, 3.0, 6.0, 5.0]);

        let spec7 = ConvTransposeSpec {
            strides: vec![2, 2],
            pads: vec![1, 1, 1, 1],
            output_shape: Some(vec![7, 7]),
            ..spec.clone()
        };
        let (y7, d7) =
            conv_transpose_f32(&x, &[1, 1, 3, 3], &w, &[1, 1, 3, 3], None, &spec7).unwrap();
        assert_eq!(d7, [1, 1, 7, 7]);
        assert_eq!(&y7[..4], &[1.0, 2.0, 4.0, 2.0]);

        let spec4 = ConvTransposeSpec {
            strides: vec![2, 2],
            pads: vec![0; 4],
            output_shape: Some(vec![4, 4]),
            ..spec.clone()
        };
        let (y4, _) = conv_transpose_f32(
            &[1.0f32; 4],
            &[1, 1, 2, 2],
            &[1.0f32; 9],
            &[1, 1, 3, 3],
            None,
            &spec4,
        )
        .unwrap();
        // ORT odd total_padding=1 gave row0 [1, 2, 1, 1].
        assert_eq!(&y4[..4], &[1.0, 2.0, 1.0, 1.0]);

        // One more than the kernel reaches: the output starts where it did.
        let grown = |out: Option<Vec<usize>>| {
            let spec = ConvTransposeSpec {
                strides: vec![2, 2],
                output_shape: out,
                ..spec.clone()
            };
            conv_transpose_f32(&x, &[1, 1, 3, 3], &w, &[1, 1, 3, 3], None, &spec).unwrap()
        };
        let ((y8, d8), (y7, _)) = (grown(Some(vec![8, 8])), grown(None));
        assert_eq!(d8, [1, 1, 8, 8]);
        assert_eq!(&y8[..7], &y7[..7]);
        assert_eq!(y8[7], 0.0);

        // SAME with a kernel of 3 and a stride of 4.
        let narrow = ConvTransposeSpec {
            auto_pad: AutoPad::SameUpper,
            strides: vec![4, 1],
            ..spec
        };
        assert!(conv_transpose_f32(&x, &[1, 1, 3, 3], &w, &[1, 1, 3, 3], None, &narrow).is_err());
    }

    #[test]
    fn resize_nearest_and_linear_coordinate_modes() {
        let x: Vec<f32> = (0..16u8).map(f32::from).collect();
        let sc = [1.0, 1.0, 1.5, 1.5];
        let (y, d) = resize_f32(
            &x,
            &[1, 1, 4, 4],
            Some(&sc),
            None,
            "linear",
            "asymmetric",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(d, vec![1, 1, 6, 6]);
        assert_eq!(&y[..3], &[0.0, (1.0f32 / 1.5), 2.0f32 / 1.5]);
        let (yn, _) = resize_f32(
            &x,
            &[1, 1, 4, 4],
            Some(&sc),
            None,
            "nearest",
            "half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(&yn[..6], &[0.0, 0.0, 1.0, 2.0, 2.0, 3.0]);
        let (nc, _) = resize_f32(
            &x,
            &[1, 1, 4, 4],
            None,
            Some(&[1, 1, 8, 8]),
            "nearest",
            "asymmetric",
            "floor",
        )
        .unwrap();
        assert_eq!(nc.len(), 64);
    }

    #[test]
    fn grid_sample_bilinear_and_cubic_pixels() {
        let x: Vec<f32> = (0..9u8).map(f32::from).collect();
        // grid point (-1,-1) with align_corners=1 -> pixel (0,0) = 0; (1,1) -> pixel (2,2) = 8.
        let grid = [-1.0f32, -1.0, 1.0, 1.0];
        let (y, d) = grid_sample_f32(
            &x,
            [1, 1, 3, 3],
            &grid,
            [1, 1, 2, 2],
            "bilinear",
            "zeros",
            true,
        )
        .unwrap();
        assert_eq!(d, [1, 1, 1, 2]);
        assert_eq!(y, vec![0.0, 8.0]);
        // Halfway between (0,0)=0 and (0,1)=1 at grid (0,0)? align_corners=0 pixel (1.0,1.0) -> value 4.
        let g2 = [0.0f32, 0.0];
        let (y2, _) = grid_sample_f32(
            &x,
            [1, 1, 3, 3],
            &g2,
            [1, 1, 1, 2],
            "linear",
            "zeros",
            false,
        )
        .unwrap();
        assert_eq!(y2, vec![4.0]);
        // Cubic on constant tensor returns constant inside interior.
        let xc = vec![7.0f32; 25];
        let gc = [0.2f32, -0.1];
        let (yc, _) = grid_sample_f32(
            &xc,
            [1, 1, 5, 5],
            &gc,
            [1, 1, 1, 2],
            "cubic",
            "border",
            false,
        )
        .unwrap();
        assert!((yc[0] - 7.0).abs() < 1e-5);
    }

    #[test]
    fn resize_direct_matches_baseline_bitwise_including_ieee_edges() {
        let special = [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.125,
            -7.0,
            3.5,
            9.0,
            -0.0,
            4.0,
            1e-30,
            -1e30,
            2.0,
        ];
        for dims in [vec![16usize], vec![4, 4], vec![4, 4, 2]] {
            // Fill a length matching product with special pattern
            let n: usize = dims.iter().product();
            let x: Vec<f32> = (0..n).map(|i| special[i % special.len()]).collect();
            for (mode, cm, nm) in [
                ("nearest", "asymmetric", "round_prefer_floor"),
                ("nearest", "half_pixel", "round_prefer_ceil"),
                ("nearest", "pytorch_half_pixel", "floor"),
                ("nearest", "align_corners", "ceil"),
                ("linear", "asymmetric", "floor"),
                ("linear", "half_pixel", "ceil"),
                ("linear", "pytorch_half_pixel", "floor"),
                ("linear", "align_corners", "round_prefer_floor"),
            ] {
                for sizes in [None, Some(vec![1, 5, 6])] {
                    let sizes_fixed: Vec<i64> = match &sizes {
                        None => Vec::new(),
                        Some(s) => s.to_vec(),
                    };
                    // Build per-rank sizes matching dims.len()
                    let sr: Vec<i64> = (0..dims.len())
                        .map(|i| {
                            if sizes.is_some() {
                                sizes_fixed[i % 3]
                            } else {
                                0
                            }
                        })
                        .collect();
                    let sz_opt = if sizes.is_some() {
                        Some(sr.as_slice())
                    } else {
                        None
                    };
                    let sc_vec = vec![2.0f32; dims.len()];
                    let sc_opt = if sizes.is_none() {
                        Some(sc_vec.as_slice())
                    } else {
                        None
                    };
                    for nm_final in [nm] {
                        let a = resize_f32(&x, &dims, sc_opt, sz_opt, mode, cm, nm_final).unwrap();
                        let b =
                            resize_f32_ref(&x, &dims, sc_opt, sz_opt, mode, cm, nm_final).unwrap();
                        assert_eq!(a.1, b.1);
                        assert_eq!(a.0.len(), b.0.len());
                        for (i, (u, v)) in a.0.iter().zip(b.0.iter()).enumerate() {
                            assert_value_bits(
                                *u,
                                *v,
                                &format!("mode={mode} cm={cm} dims={dims:?} i={i}"),
                            );
                        }
                    }
                }
            }
        }
        // pytorch_half_pixel out_d == 1 singleton coordinate 0 (#2535 witness)
        let x = [10.0f32, 20.0, 30.0];
        let (y, d) = resize_f32(
            &x,
            &[3],
            None,
            Some(&[1]),
            "nearest",
            "pytorch_half_pixel",
            "floor",
        )
        .unwrap();
        let (yr, _) = resize_f32_ref(
            &x,
            &[3],
            None,
            Some(&[1]),
            "nearest",
            "pytorch_half_pixel",
            "floor",
        )
        .unwrap();
        assert_eq!(d, vec![1]);
        assert_eq!(y, yr);
        assert_eq!(y, vec![10.0]);
    }

    #[test]
    fn resize_refusal_parity_and_borrowed_identity() {
        let x = vec![1.0f32; 16];
        let bad_scale = [f32::NAN, 1.0];
        let tiny_scale = [0.01, 1.0];
        let bad_size = [4i64, 0];
        let short_sc = [1.0f32];
        type ResizeRefCase<'a> = (
            Vec<f32>,
            &'a [usize],
            Option<&'a [f32]>,
            Option<&'a [i64]>,
            &'a str,
            &'a str,
            &'a str,
        );
        let cases: Vec<ResizeRefCase<'_>> = vec![
            (
                x.clone(),
                &[4, 4],
                None,
                Some(&bad_size),
                "nearest",
                "asymmetric",
                "floor",
            ),
            (
                x.clone(),
                &[4, 4],
                Some(&bad_scale),
                None,
                "linear",
                "asymmetric",
                "floor",
            ),
            (
                x.clone(),
                &[4, 4],
                Some(&short_sc),
                None,
                "linear",
                "asymmetric",
                "floor",
            ),
            (
                x[..15].to_vec(),
                &[4, 4],
                None,
                None,
                "linear",
                "asymmetric",
                "floor",
            ),
            (
                x.clone(),
                &[4, 4],
                None,
                None,
                "linear",
                "bad_mode",
                "floor",
            ),
            (
                x.clone(),
                &[4, 4],
                None,
                None,
                "nearest",
                "asymmetric",
                "bad_nm",
            ),
            (
                x.clone(),
                &[4, 4],
                Some(&tiny_scale),
                None,
                "linear",
                "asymmetric",
                "floor",
            ),
        ];
        for (xx, dd, sc, sz, m, cm, nm) in cases {
            let got = resize_f32(&xx, dd, sc, sz, m, cm, nm);
            let reference = resize_f32_ref(&xx, dd, sc, sz, m, cm, nm);
            assert!(got.is_err(), "expected refusal for {m} {cm}");
            assert_eq!(got.unwrap_err(), reference.unwrap_err());
        }
        // Identity nearest returns owned copy preserving signed zero bits.
        let xs = [0.0f32, -0.0, 3.0, -3.0];
        let (yi, si) = resize_f32(
            &xs,
            &[2, 2],
            Some(&[1.0, 1.0]),
            None,
            "nearest",
            "asymmetric",
            "floor",
        )
        .unwrap();
        assert_eq!(si, vec![2, 2]);
        assert!(yi[1].is_sign_negative() && yi[0].is_sign_positive());
    }

    #[test]
    fn resize_strategies_abcd_and_recipe_reuse_match_baseline_bitwise() {
        let special = [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.125,
            -7.0,
            3.5,
            9.0,
            -0.0,
            4.0,
            1e-30,
            -1e30,
            2.0,
            6.25,
            -0.75,
        ];
        let strategies = [
            ResizeExecution::ConventionalMaterialized,
            ResizeExecution::BorrowedConventional,
            ResizeExecution::BoundedRowRetention,
            ResizeExecution::DemandRecomputation,
        ];
        for dims in [
            vec![64usize],
            vec![48, 40],
            vec![32, 64],
            vec![8, 6, 5],
            vec![2, 3, 4, 5],
        ] {
            let n: usize = dims.iter().product();
            let x1: Vec<f32> = (0..n).map(|i| special[i % special.len()]).collect();
            let x2: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 3.0).collect();
            for mode in ["nearest", "linear"] {
                for cm in [
                    "asymmetric",
                    "half_pixel",
                    "pytorch_half_pixel",
                    "align_corners",
                ] {
                    let sz1: Vec<i64> = dims.iter().map(|&d| ((d * 3) / 2).max(1) as i64).collect();

                    let recipe =
                        ResizeRecipe::prepare(&dims, None, Some(&sz1), mode, cm, "ceil").unwrap();
                    assert_eq!(recipe.out_dims().len(), dims.len());
                    for st in strategies {
                        if recipe.is_fallback(st) {
                            assert!(
                                matches!(
                                    st,
                                    ResizeExecution::BoundedRowRetention
                                        | ResizeExecution::DemandRecomputation
                                ) && mode == "linear"
                                    && dims.len() != 2
                            );
                        }
                        let a = recipe.execute(&x1, st).unwrap();
                        let b = resize_f32(&x1, &dims, None, Some(&sz1), mode, cm, "ceil").unwrap();
                        let r =
                            resize_f32_ref(&x1, &dims, None, Some(&sz1), mode, cm, "ceil").unwrap();
                        assert_eq!(a.1, r.1, "{mode} {cm} {dims:?} {st:?}");
                        for (i, (u, v)) in a.0.iter().zip(r.0.iter()).enumerate() {
                            assert_value_bits(
                                *u,
                                *v,
                                &format!("bits {mode} {cm} {dims:?} {st:?} idx {i}"),
                            );
                        }
                        for (u, v) in a.0.iter().zip(b.0.iter()) {
                            assert_value_bits(*u, *v, "production vs strategy");
                        }
                    }
                    // Same recipe borrowed over a different resident buffer.
                    let b2 = recipe
                        .execute(&x2, ResizeExecution::BorrowedConventional)
                        .unwrap();
                    let r2 =
                        resize_f32_ref(&x2, &dims, None, Some(&sz1), mode, cm, "ceil").unwrap();
                    assert_eq!(b2.0.len(), r2.0.len());
                    for (u, v) in b2.0.iter().zip(r2.0.iter()) {
                        assert_value_bits(*u, *v, "recipe reuse x2");
                    }
                }
            }
        }
        // Borrowed recipe wrong-buffer-length refusal (no panic).
        let recipe = ResizeRecipe::prepare(
            &[4, 4],
            None,
            Some(&[8, 8]),
            "linear",
            "half_pixel",
            "floor",
        )
        .unwrap();
        assert_eq!(
            recipe
                .execute(&[0.0f32; 15], ResizeExecution::DemandRecomputation)
                .unwrap_err(),
            resize_f32(
                &[0.0f32; 15],
                &[4, 4],
                None,
                Some(&[8, 8]),
                "linear",
                "half_pixel",
                "floor"
            )
            .unwrap_err()
        );
    }
}
