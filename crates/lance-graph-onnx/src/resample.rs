//! Spatial resampling and transposed convolution ONNX operators:
//! `ConvTranspose`, `Resize` (nearest and linear) and 2-D `GridSample`.
//! Coordinate transforms and interpolation kernels are the ONNX formulas;
//! `cubic_coeff_a` for GridSample cubic is `-0.75`.

use crate::Refusal;

#[derive(Debug, Clone)]
pub struct ConvTransposeSpec {
    pub groups: usize,
    pub pads: [usize; 4], // top, left, bottom, right (ignored when output_shape is set)
    pub strides: [usize; 2],
    pub dilations: [usize; 2],
    pub kernel: [usize; 2],
    pub output_padding: [usize; 2],
    /// Spatial-only output shape `[OH, OW]` per ONNX spec (batch/channel not included).
    pub output_shape: Option<[usize; 2]>,
}

/// 2-D NCHW `ConvTranspose`, weights OIHW in `[C, M/group, kH, kW]`, bias `[M]`.
/// Computed as the scatter adjoint of direct convolution: input `(ni, ci, iy, ix)`
/// times `W[ci, m_loc, ky, kx]` adds into output `(ni, g*mg + m_loc, iy*sh + ky*dh - pt, ix*sw + kx*dw - pl)`.
pub fn conv_transpose_f32(
    x: &[f32],
    x_dims: [usize; 4],
    w: &[f32],
    w_dims: [usize; 4],
    bias: Option<&[f32]>,
    spec: &ConvTransposeSpec,
) -> Result<(Vec<f32>, [usize; 4]), Refusal> {
    let [n, c, ih, iw] = x_dims;
    let [wc, mg, kh, kw] = w_dims;
    if x.len() != n * c * ih * iw || w.len() != wc * mg * kh * kw {
        return Err(Refusal::Length {
            what: "ConvTranspose buffer",
            expected: n * c * ih * iw,
            got: x.len(),
        });
    }
    let m_total = mg * spec.groups;
    if spec.groups == 0
        || c % spec.groups != 0
        || wc != c
        || mg == 0
        || kh != spec.kernel[0]
        || kw != spec.kernel[1]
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
    let (sh, sw) = (spec.strides[0], spec.strides[1]);
    let (dh, dw) = (spec.dilations[0], spec.dilations[1]);
    if sh == 0 || sw == 0 || dh == 0 || dw == 0 || kh == 0 || kw == 0 {
        return Err(Refusal::ZeroParameter(
            "ConvTranspose stride/dilation/kernel",
        ));
    }
    let eff_h = (dh * (kh - 1) + 1) as i64;
    let eff_w = (dw * (kw - 1) + 1) as i64;
    let oph = spec.output_padding[0] as i64;
    let opw = spec.output_padding[1] as i64;
    if oph >= sh.max(dh) as i64 || opw >= sw.max(dw) as i64 {
        return Err(Refusal::ZeroParameter("ConvTranspose output_padding"));
    }

    let (oh, ow, pt, pl): (i64, i64, i64, i64) = if let Some([ohs, ows]) = spec.output_shape {
        if ohs == 0 || ows == 0 {
            return Err(Refusal::ZeroParameter("ConvTranspose output_shape"));
        }
        // ONNX: output_shape given -> pads ignored and auto-generated; for
        // NOTSET (not SAME_UPPER) pad_start = total - total/2, pad_end = total/2.
        let total_h = (sh as i64) * (ih as i64 - 1) + oph + eff_h - ohs as i64;
        let total_w = (sw as i64) * (iw as i64 - 1) + opw + eff_w - ows as i64;
        (
            ohs as i64,
            ows as i64,
            total_h - total_h / 2,
            total_w - total_w / 2,
        )
    } else {
        let oh0 =
            (sh as i64) * (ih as i64 - 1) + oph + eff_h - (spec.pads[0] + spec.pads[2]) as i64;
        let ow0 =
            (sw as i64) * (iw as i64 - 1) + opw + eff_w - (spec.pads[1] + spec.pads[3]) as i64;
        (oh0, ow0, spec.pads[0] as i64, spec.pads[1] as i64)
    };
    if oh <= 0 || ow <= 0 {
        return Err(Refusal::Window {
            extent: eff_h.max(eff_w) as usize,
            padded: oh.max(ow) as usize,
            what: "ConvTranspose non-positive output extent",
        });
    }
    let (oh, ow) = (oh as usize, ow as usize);
    let mut out = vec![0.0f32; n * m_total * oh * ow];
    if let Some(b) = bias {
        for ni in 0..n {
            for (mch, &bv) in b.iter().enumerate() {
                let base = (ni * m_total + mch) * oh * ow;
                out[base..base + oh * ow].fill(bv);
            }
        }
    }
    let cg = c / spec.groups;
    for ni in 0..n {
        for ci in 0..c {
            let g = ci / cg;
            for iy in 0..ih {
                for ix in 0..iw {
                    let v = x[((ni * c + ci) * ih + iy) * iw + ix];
                    if v == 0.0 {
                        continue;
                    }
                    for mloc in 0..mg {
                        let mch = g * mg + mloc;
                        for ky in 0..kh {
                            let oy = (iy * sh + ky * dh) as i64 - pt;
                            if oy < 0 || oy >= oh as i64 {
                                continue;
                            }
                            for kx in 0..kw {
                                let ox = (ix * sw + kx * dw) as i64 - pl;
                                if ox < 0 || ox >= ow as i64 {
                                    continue;
                                }
                                let wv = w[((ci * mg + mloc) * kh + ky) * kw + kx];
                                out[((ni * m_total + mch) * oh + oy as usize) * ow
                                    + ox as usize] += v * wv;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out, [n, m_total, oh, ow]))
}

/// Per-axis resampling plan `(source index 0, source index 1, weight 1)` for
/// linear mode; for nearest `index` holds the chosen clamped source index.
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
            "pytorch_half_pixel" => (f + 0.5) / denom - 0.5,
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

/// Separable `Resize` (one table per axis applied axis by axis). `scales` is a
/// per-axis slice of length `dims.len()`; `sizes` (if given) overrides `scales`.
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
        let (next, nd) = apply_axis(&cur, &cur_dims, axis, out_d, &plan);
        cur = next;
        cur_dims = nd;
    }
    Ok((cur, cur_dims))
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

    #[test]
    fn conv_transpose_impulse_matches_scatter_and_output_shape_auto_pads() {
        let x = vec![1.0f32; 9];
        let w: Vec<f32> = (1..=9u8).map(f32::from).collect();
        let spec = ConvTransposeSpec {
            groups: 1,
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
            kernel: [3, 3],
            output_padding: [0, 0],
            output_shape: None,
        };
        let (y, dims) =
            conv_transpose_f32(&x, [1, 1, 3, 3], &w, [1, 1, 3, 3], None, &spec).unwrap();
        assert_eq!(dims, [1, 1, 5, 5]);
        assert_eq!(&y[..4], &[1.0, 3.0, 6.0, 5.0]);

        let spec7 = ConvTransposeSpec {
            strides: [2, 2],
            pads: [1, 1, 1, 1],
            output_shape: Some([7, 7]),
            ..spec.clone()
        };
        let (y7, d7) =
            conv_transpose_f32(&x, [1, 1, 3, 3], &w, [1, 1, 3, 3], None, &spec7).unwrap();
        assert_eq!(d7, [1, 1, 7, 7]);
        assert_eq!(&y7[..4], &[1.0, 2.0, 4.0, 2.0]);

        let spec4 = ConvTransposeSpec {
            strides: [2, 2],
            pads: [0; 4],
            output_shape: Some([4, 4]),
            ..spec
        };
        let (y4, _) = conv_transpose_f32(
            &[1.0f32; 4],
            [1, 1, 2, 2],
            &[1.0f32; 9],
            [1, 1, 3, 3],
            None,
            &spec4,
        )
        .unwrap();
        // ORT odd total_padding=1 gave row0 [1, 2, 1, 1].
        assert_eq!(&y4[..4], &[1.0, 2.0, 1.0, 1.0]);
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
    fn resize_pytorch_half_pixel_singleton_uses_origin() {
        // ORT 1.32: [10,20,30,40,50] resized to length 1 with linear
        // pytorch_half_pixel gives 10.0 both for scales=0.25 and sizes=[1].
        let x = [10.0f32, 20.0, 30.0, 40.0, 50.0];
        let (y, dims) = resize_f32(
            &x,
            &[5],
            Some(&[0.25]),
            None,
            "linear",
            "pytorch_half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(dims, vec![1]);
        assert_eq!(y, vec![10.0]);

        let (y_sz, _) = resize_f32(
            &x,
            &[5],
            None,
            Some(&[1]),
            "linear",
            "pytorch_half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(y_sz, vec![10.0]);

        let (y_near, _) = resize_f32(
            &x,
            &[5],
            Some(&[0.25]),
            None,
            "nearest",
            "pytorch_half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        assert_eq!(y_near, vec![10.0]);

        // Non-singleton output keeps the ordinary half-pixel formula.
        let (y_two, _) = resize_f32(
            &x,
            &[5],
            None,
            Some(&[2]),
            "linear",
            "pytorch_half_pixel",
            "round_prefer_floor",
        )
        .unwrap();
        // c = (i + 0.5) / (2/5) - 0.5 -> i=0: 0.75 (10*0.25+20*0.75=17.5); i=1: 3.25 (40*0.75+50*0.25=42.5)
        assert_eq!(y_two, vec![17.5, 42.5]);
    }

}
