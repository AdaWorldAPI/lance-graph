//! Motion-compensated reference-frame numerics (H.265 architectural reference
//! ONLY: reference frames, variable block partitions, fractional displacement,
//! coarse-to-fine motion estimation, skip and adaptive refresh — NO video
//! encoder dependency and no codec bitstream). Also material derivative and
//! bilinear interpolation mass-drift measurements.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionRefusal {
    ShapeMismatch,
    BlockSizeZeroOrNonDivisor,
    OutputTooSmall,
    InvalidStep,
    /// The margin leaves no cell, or no neighbor for a central difference.
    InvalidMargin,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotionEstStats {
    pub blocks: usize,
    pub candidate_evaluations: u64,
    pub pixel_abs_diff_ops: u64,
    pub fractional_stages: u32,
}

/// Bilinear sample with edge clamping. Fractional displacement is handled
/// continuously (not rounded to integer pixel lanes).
#[must_use]
pub fn bilinear(frame: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let xc = x.clamp(0.0, (w - 1) as f64);
    let yc = y.clamp(0.0, (h - 1) as f64);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xc - x0 as f64;
    let fy = yc - y0 as f64;
    let v00 = frame[y0 * w + x0];
    let v10 = frame[y0 * w + x1];
    let v01 = frame[y1 * w + x0];
    let v11 = frame[y1 * w + x1];
    (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
}

/// Whether [`bilinear`] at `(x, y)` reads present cells only. Corners with zero
/// weight do not count.
#[must_use]
pub fn bilinear_present(present: &[bool], w: usize, h: usize, x: f64, y: f64) -> bool {
    let xc = x.clamp(0.0, (w - 1) as f64);
    let yc = y.clamp(0.0, (h - 1) as f64);
    let (x0, x1) = (xc.floor() as usize, xc.ceil() as usize);
    let (y0, y1) = (yc.floor() as usize, yc.ceil() as usize);
    [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        .iter()
        .all(|&(cx, cy)| present[cy * w + cx])
}

#[allow(clippy::too_many_arguments)]
fn subpixel_patch_sad(
    prev: &[f64],
    curr: &[f64],
    w: usize,
    h: usize,
    bx0: usize,
    by0: usize,
    bs: usize,
    dx: f64,
    dy: f64,
) -> f64 {
    let mut sad = 0.0;
    for py in 0..bs {
        for px in 0..bs {
            let cx = (bx0 + px) as f64;
            let cy = (by0 + py) as f64;
            let pv = bilinear(prev, w, h, cx - dx, cy - dy);
            sad += (curr[(by0 + py) * w + (bx0 + px)] - pv).abs();
        }
    }
    sad / (bs * bs) as f64
}

/// [`subpixel_patch_sad`] over the pairs whose cells are all present, or infinity
/// when they are fewer than half of the block.
#[allow(clippy::too_many_arguments)]
fn subpixel_patch_sad_masked(
    prev: &[f64],
    curr: &[f64],
    prev_present: &[bool],
    curr_present: &[bool],
    w: usize,
    h: usize,
    bx0: usize,
    by0: usize,
    bs: usize,
    dx: f64,
    dy: f64,
) -> f64 {
    let (mut sad, mut pairs) = (0.0, 0usize);
    for cy in by0..by0 + bs {
        for cx in bx0..bx0 + bs {
            let (px, py) = (cx as f64 - dx, cy as f64 - dy);
            if curr_present[cy * w + cx] && bilinear_present(prev_present, w, h, px, py) {
                sad += (curr[cy * w + cx] - bilinear(prev, w, h, px, py)).abs();
                pairs += 1;
            }
        }
    }
    if 2 * pairs < bs * bs {
        return f64::INFINITY;
    }
    sad / pairs as f64
}

/// Block-matching motion estimation (`curr` vs `prev`) with optional initial
/// per-block displacement guesses (for coarse-to-fine warm start) and optional
/// fractional refinement (two stages: +/-0.5 then +/-0.25 pixels).
///
/// `u_out` receives `(dx, dy)` displacement per block in interleaved order of
/// length `2 * nbx * nby`. Displacement convention matches
/// `R(x) = curr(x) - prev(x - u)`: a parcel moving from `p_prev` to `p_curr`
/// with `p_curr = p_prev + u` satisfies `prev(x - u)` = old parcel position.
#[allow(clippy::too_many_arguments)]
pub fn estimate_blocks_sad(
    prev: &[f64],
    curr: &[f64],
    w: usize,
    h: usize,
    bs: usize,
    search_radius: isize,
    init_u: Option<&[f64]>,
    fractional: bool,
    u_out: &mut [f64],
) -> Result<MotionEstStats, MotionRefusal> {
    let sad = |bx0, by0, dx, dy| subpixel_patch_sad(prev, curr, w, h, bx0, by0, bs, dx, dy);
    estimate_with(
        prev,
        curr,
        w,
        h,
        bs,
        search_radius,
        init_u,
        fractional,
        u_out,
        sad,
    )
}

/// [`estimate_blocks_sad`] on frames with missing cells. A pair counts only when
/// every cell it reads is present, and a candidate only when at least half of
/// the block's pairs do. A block without such a candidate keeps its initial
/// displacement. Missing cells may hold any finite value.
#[allow(clippy::too_many_arguments)]
pub fn estimate_blocks_sad_masked(
    prev: &[f64],
    curr: &[f64],
    prev_present: &[bool],
    curr_present: &[bool],
    w: usize,
    h: usize,
    bs: usize,
    search_radius: isize,
    init_u: Option<&[f64]>,
    fractional: bool,
    u_out: &mut [f64],
) -> Result<MotionEstStats, MotionRefusal> {
    if prev_present.len() != w * h || curr_present.len() != w * h {
        return Err(MotionRefusal::ShapeMismatch);
    }
    let sad = |bx0, by0, dx, dy| {
        subpixel_patch_sad_masked(
            prev,
            curr,
            prev_present,
            curr_present,
            w,
            h,
            bx0,
            by0,
            bs,
            dx,
            dy,
        )
    };
    estimate_with(
        prev,
        curr,
        w,
        h,
        bs,
        search_radius,
        init_u,
        fractional,
        u_out,
        sad,
    )
}

/// The block search, over `sad(bx0, by0, dx, dy)`.
#[allow(clippy::too_many_arguments)]
fn estimate_with(
    prev: &[f64],
    curr: &[f64],
    w: usize,
    h: usize,
    bs: usize,
    search_radius: isize,
    init_u: Option<&[f64]>,
    fractional: bool,
    u_out: &mut [f64],
    patch_sad: impl Fn(usize, usize, f64, f64) -> f64,
) -> Result<MotionEstStats, MotionRefusal> {
    if prev.len() != w * h
        || curr.len() != w * h
        || bs == 0
        || !w.is_multiple_of(bs)
        || !h.is_multiple_of(bs)
    {
        return Err(MotionRefusal::BlockSizeZeroOrNonDivisor);
    }
    let nbx = w / bs;
    let nby = h / bs;
    if u_out.len() < 2 * nbx * nby {
        return Err(MotionRefusal::OutputTooSmall);
    }
    if let Some(init) = init_u {
        if init.len() < 2 * nbx * nby {
            return Err(MotionRefusal::OutputTooSmall);
        }
    }
    let mut stats = MotionEstStats::default();
    for by in 0..nby {
        for bx in 0..nbx {
            let b_idx = by * nbx + bx;
            let (cx0, cy0) = match init_u {
                Some(init) => (init[2 * b_idx], init[2 * b_idx + 1]),
                None => (0.0, 0.0),
            };
            let ix0 = cx0.round() as isize;
            let iy0 = cy0.round() as isize;
            let mut best_dx = ix0;
            let mut best_dy = iy0;
            let mut best_sad = f64::INFINITY;
            for dy in (iy0 - search_radius)..=(iy0 + search_radius) {
                for dx in (ix0 - search_radius)..=(ix0 + search_radius) {
                    let sad = patch_sad(bx * bs, by * bs, dx as f64, dy as f64);
                    stats.candidate_evaluations += 1;
                    stats.pixel_abs_diff_ops += (bs * bs) as u64;
                    if sad < best_sad {
                        best_sad = sad;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
            let mut best_fx = best_dx as f64;
            let mut best_fy = best_dy as f64;
            if fractional {
                for step in [0.5, 0.25] {
                    let mut improved = true;
                    while improved {
                        improved = false;
                        for sy in [-1.0, 0.0, 1.0] {
                            for sx in [-1.0, 0.0, 1.0] {
                                if sx == 0.0 && sy == 0.0 {
                                    continue;
                                }
                                let tx = best_fx + sx * step;
                                let ty = best_fy + sy * step;
                                let sad = patch_sad(bx * bs, by * bs, tx, ty);
                                stats.candidate_evaluations += 1;
                                stats.pixel_abs_diff_ops += (bs * bs) as u64;
                                if sad + 1e-12 < best_sad {
                                    best_sad = sad;
                                    best_fx = tx;
                                    best_fy = ty;
                                    improved = true;
                                }
                            }
                        }
                    }
                    stats.fractional_stages += 1;
                }
            }
            u_out[2 * b_idx] = best_fx;
            u_out[2 * b_idx + 1] = best_fy;
            stats.blocks += 1;
        }
    }
    Ok(stats)
}

/// How block motion vectors are expanded to a per-pixel displacement field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MvInterpolation {
    BlockConstant,
    BilinearBlockCenters,
}

/// Expand compact block MVs `(nbx*nby*2)` into dense per-pixel displacement
/// arrays `u_x`, `u_y` (`w*h` each) in caller scratch. Also computes the
/// compact motion-vector storage bytes (`f32` pairs).
pub fn expand_mvs(
    block_uv: &[f64],
    w: usize,
    h: usize,
    bs: usize,
    mode: MvInterpolation,
    u_x: &mut [f64],
    u_y: &mut [f64],
) -> usize {
    let nbx = w / bs;
    let nby = h / bs;
    let center_offset = (bs as f64 - 1.0) * 0.5;
    for y in 0..h {
        for x in 0..w {
            match mode {
                MvInterpolation::BlockConstant => {
                    let bi = (y / bs) * nbx + (x / bs);
                    u_x[y * w + x] = block_uv[2 * bi];
                    u_y[y * w + x] = block_uv[2 * bi + 1];
                }
                MvInterpolation::BilinearBlockCenters => {
                    let gx = (x as f64 - center_offset) / bs as f64;
                    let gy = (y as f64 - center_offset) / bs as f64;
                    let x0 = gx.floor().max(0.0) as usize;
                    let y0 = gy.floor().max(0.0) as usize;
                    let x0 = x0.min(nbx - 1);
                    let y0 = y0.min(nby - 1);
                    let x1 = (x0 + 1).min(nbx - 1);
                    let y1 = (y0 + 1).min(nby - 1);
                    let fx = (gx - x0 as f64).clamp(0.0, 1.0);
                    let fy = (gy - y0 as f64).clamp(0.0, 1.0);
                    let get = |bx: usize, by: usize| -> (f64, f64) {
                        let bi = by * nbx + bx;
                        (block_uv[2 * bi], block_uv[2 * bi + 1])
                    };
                    let (ux00, uy00) = get(x0, y0);
                    let (ux10, uy10) = get(x1, y0);
                    let (ux01, uy01) = get(x0, y1);
                    let (ux11, uy11) = get(x1, y1);
                    u_x[y * w + x] = (1.0 - fy) * ((1.0 - fx) * ux00 + fx * ux10)
                        + fy * ((1.0 - fx) * ux01 + fx * ux11);
                    u_y[y * w + x] = (1.0 - fy) * ((1.0 - fx) * uy00 + fx * uy10)
                        + fy * ((1.0 - fx) * uy01 + fx * uy11);
                }
            }
        }
    }
    // Compact MV carrier: f32 x,y pair per block.
    nbx * nby * 2 * std::mem::size_of::<f32>()
}

/// Compute `R(x,t) = F(x,t) - F_prev(x - u(x,t), y - v(x,t))` over full grid.
#[allow(clippy::too_many_arguments)]
pub fn residual_field(
    prev: &[f64],
    curr: &[f64],
    u_x: &[f64],
    u_y: &[f64],
    w: usize,
    h: usize,
    out_r: &mut [f64],
) -> Result<(), MotionRefusal> {
    if prev.len() != w * h
        || curr.len() != w * h
        || u_x.len() < w * h
        || u_y.len() < w * h
        || out_r.len() < w * h
    {
        return Err(MotionRefusal::ShapeMismatch);
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            out_r[i] = curr[i] - bilinear(prev, w, h, x as f64 - u_x[i], y as f64 - u_y[i]);
        }
    }
    Ok(())
}

/// RMS residual over interior margin cells and ratio to Eulerian residual
/// RMS (`curr - prev` at identical coordinates). Also computes a skip-mask
/// count for residual RMS per block below `skip_rms_threshold` and skip bytes.
/// The ratio is 1 when both residuals are zero and infinite when only the
/// Eulerian one is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualComparison {
    pub rms_motion: f64,
    pub rms_eulerian: f64,
    pub ratio_motion_over_eulerian: f64,
    pub skipped_blocks: usize,
    pub total_blocks: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn compare_residuals(
    prev: &[f64],
    curr: &[f64],
    r_motion: &[f64],
    w: usize,
    h: usize,
    margin: usize,
    bs: usize,
    skip_rms_threshold: f64,
) -> ResidualComparison {
    compare_where(
        prev,
        curr,
        r_motion,
        w,
        h,
        margin,
        bs,
        skip_rms_threshold,
        |_| true,
    )
}

/// [`compare_residuals`] over the cells marked in `valid` (`w*h`), for both
/// residuals. A block without such a cell is not skipped.
#[allow(clippy::too_many_arguments)]
pub fn compare_residuals_masked(
    prev: &[f64],
    curr: &[f64],
    r_motion: &[f64],
    valid: &[bool],
    w: usize,
    h: usize,
    margin: usize,
    bs: usize,
    skip_rms_threshold: f64,
) -> ResidualComparison {
    compare_where(
        prev,
        curr,
        r_motion,
        w,
        h,
        margin,
        bs,
        skip_rms_threshold,
        |i| valid[i],
    )
}

#[allow(clippy::too_many_arguments)]
fn compare_where(
    prev: &[f64],
    curr: &[f64],
    r_motion: &[f64],
    w: usize,
    h: usize,
    margin: usize,
    bs: usize,
    skip_rms_threshold: f64,
    valid: impl Fn(usize) -> bool,
) -> ResidualComparison {
    let mut se_m = 0.0;
    let mut se_e = 0.0;
    let mut n: f64 = 0.0;
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let i = y * w + x;
            if !valid(i) {
                continue;
            }
            se_m += r_motion[i] * r_motion[i];
            let e = curr[i] - prev[i];
            se_e += e * e;
            n += 1.0;
        }
    }
    let rms_m = (se_m / n.max(1.0)).sqrt();
    let rms_e = (se_e / n.max(1.0)).sqrt();
    let nbx = (w - 2 * margin) / bs;
    let nby = (h - 2 * margin) / bs;
    let mut skipped = 0usize;
    for by in 0..nby {
        for bx in 0..nbx {
            let (mut se, mut cells) = (0.0, 0usize);
            for py in 0..bs {
                for px in 0..bs {
                    let i = (margin + by * bs + py) * w + (margin + bx * bs + px);
                    if valid(i) {
                        se += r_motion[i] * r_motion[i];
                        cells += 1;
                    }
                }
            }
            if cells > 0 && (se / cells as f64).sqrt() < skip_rms_threshold {
                skipped += 1;
            }
        }
    }
    ResidualComparison {
        rms_motion: rms_m,
        rms_eulerian: rms_e,
        ratio_motion_over_eulerian: match (rms_m > 1e-15, rms_e > 1e-15) {
            (_, true) => rms_m / rms_e,
            (true, false) => f64::INFINITY,
            (false, false) => 1.0,
        },
        skipped_blocks: skipped,
        total_blocks: nbx * nby,
    }
}

/// Downsample 2x2 box filter into caller scratch (`ow = w/2`, `oh = h/2`).
pub fn downsample2(prev: &[f64], w: usize, h: usize, out: &mut [f64]) -> Result<(), MotionRefusal> {
    let ow = w / 2;
    let oh = h / 2;
    if prev.len() != w * h || out.len() < ow * oh {
        return Err(MotionRefusal::ShapeMismatch);
    }
    for y in 0..oh {
        for x in 0..ow {
            out[y * ow + x] = 0.25
                * (prev[(2 * y) * w + 2 * x]
                    + prev[(2 * y) * w + 2 * x + 1]
                    + prev[(2 * y + 1) * w + 2 * x]
                    + prev[(2 * y + 1) * w + 2 * x + 1]);
        }
    }
    Ok(())
}

/// Coarse-to-fine block motion estimation: estimates on 2x-downsampled frames
/// into caller scratch, scales coarse MVs by 2 into `init_fine`, then refines
/// with fine search of radius `fine_radius`. Reports combined SAD statistics
/// so arithmetic savings vs exhaustive fine search can be measured directly.
#[allow(clippy::too_many_arguments)]
pub fn estimate_multiscale(
    prev: &[f64],
    curr: &[f64],
    w: usize,
    h: usize,
    bs_fine: usize,
    coarse_radius: isize,
    fine_radius: isize,
    coarse_prev_scratch: &mut [f64],
    coarse_curr_scratch: &mut [f64],
    coarse_uv_scratch: &mut [f64],
    fine_uv_scratch: &mut [f64],
    out_uv: &mut [f64],
    fractional: bool,
) -> Result<MotionEstStats, MotionRefusal> {
    if bs_fine == 0 || fine_uv_scratch.len() < 2 * (w / bs_fine) * (h / bs_fine) {
        return Err(MotionRefusal::OutputTooSmall);
    }
    let (cw, ch) = (w / 2, h / 2);
    downsample2(prev, w, h, coarse_prev_scratch)?;
    downsample2(curr, w, h, coarse_curr_scratch)?;
    let bs_coarse = bs_fine; // coarse block covers 2*bs_fine fine pixels
    let s_c = estimate_blocks_sad(
        &coarse_prev_scratch[..cw * ch],
        &coarse_curr_scratch[..cw * ch],
        cw,
        ch,
        bs_coarse,
        coarse_radius,
        None,
        false,
        coarse_uv_scratch,
    )?;
    // Coarse block grid (cw/bs_coarse) differs from fine block grid (w/bs_fine).
    // Use per-fine-block lookup of the coarse block containing its centre.
    let nbf_x = w / bs_fine;
    let nbf_y = h / bs_fine;
    let nbc_x = cw / bs_coarse;
    for by in 0..nbf_y {
        for bx in 0..nbf_x {
            let cx_f = bx as f64 * bs_fine as f64 + (bs_fine as f64 - 1.0) * 0.5;
            let cbx = ((cx_f * 0.5) as usize / bs_coarse).min(nbc_x - 1);
            let f_idx = by * nbf_x + bx;
            let cby = (((by as f64 + 0.5) * bs_fine as f64 * 0.5) as usize / bs_coarse)
                .min((ch / bs_coarse) - 1);
            let ci = cby * nbc_x + cbx;
            fine_uv_scratch[2 * f_idx] = 2.0 * coarse_uv_scratch[2 * ci];
            fine_uv_scratch[2 * f_idx + 1] = 2.0 * coarse_uv_scratch[2 * ci + 1];
        }
    }
    let s_f = estimate_blocks_sad(
        prev,
        curr,
        w,
        h,
        bs_fine,
        fine_radius,
        Some(fine_uv_scratch),
        fractional,
        out_uv,
    )?;
    Ok(MotionEstStats {
        blocks: s_c.blocks + s_f.blocks,
        candidate_evaluations: s_c.candidate_evaluations + s_f.candidate_evaluations,
        pixel_abs_diff_ops: s_c.pixel_abs_diff_ops + s_f.pixel_abs_diff_ops,
        fractional_stages: s_f.fractional_stages,
    })
}

/// Material derivative `DF/Dt = (curr - prev)/dt + vx * dF/dx + vy * dF/dy`
/// using central spatial differences on the current frame (interior only).
/// Returns `(RMS of DF/Dt, RMS of the temporal term)`. The margin must be at
/// least 1 and leave at least one cell.
#[allow(clippy::too_many_arguments)]
pub fn material_derivative_rms(
    prev: &[f64],
    curr: &[f64],
    vx: f64,
    vy: f64,
    w: usize,
    h: usize,
    margin: usize,
    dt: f64,
) -> Result<(f64, f64), MotionRefusal> {
    if dt <= 0.0 {
        return Err(MotionRefusal::InvalidStep);
    }
    if prev.len() != w * h || curr.len() != w * h {
        return Err(MotionRefusal::ShapeMismatch);
    }
    if margin == 0 || margin >= w.min(h).div_ceil(2) {
        return Err(MotionRefusal::InvalidMargin);
    }
    let mut se_mat = 0.0;
    let mut se_time = 0.0;
    let mut n: f64 = 0.0;
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let i = y * w + x;
            let dtime = (curr[i] - prev[i]) / dt;
            // Spatial grid spacing is 1 pixel; dt divides ONLY the temporal difference.
            let fx = (curr[i + 1] - curr[i - 1]) * 0.5;
            let fy = (curr[i + w] - curr[i - w]) * 0.5;
            let mat = dtime + vx * fx + vy * fy;
            se_mat += mat * mat;
            se_time += dtime * dtime;
            n += 1.0;
        }
    }
    Ok(((se_mat / n).sqrt(), (se_time / n).sqrt()))
}

/// `(RMS vector error, RMS ground-truth magnitude)` of block MVs against the
/// block-averaged ground truth `(gt_u, gt_v)` (`w*h`, per pixel of the CURRENT
/// frame, as the block MVs are). Divide the two for a relative error.
pub fn velocity_error(
    block_uv: &[f64],
    gt_u: &[f64],
    gt_v: &[f64],
    w: usize,
    h: usize,
    bs: usize,
    margin: usize,
) -> (f64, f64) {
    let nbx = w / bs;
    let mut sq_err = 0.0;
    let mut sq_gt = 0.0;
    let mut nb_eval: f64 = 0.0;
    let mut max_err = 0.0f64;
    for by in 0..(h / bs) {
        for bx in 0..nbx {
            if bx * bs < margin
                || (bx + 1) * bs > w - margin
                || by * bs < margin
                || (by + 1) * bs > h - margin
            {
                continue;
            }
            let mut gu = 0.0;
            let mut gv = 0.0;
            for py in 0..bs {
                for px in 0..bs {
                    let i = (by * bs + py) * w + (bx * bs + px);
                    gu += gt_u[i];
                    gv += gt_v[i];
                }
            }
            gu /= (bs * bs) as f64;
            gv /= (bs * bs) as f64;
            let bi = by * nbx + bx;
            let du = block_uv[2 * bi] - gu;
            let dv = block_uv[2 * bi + 1] - gv;
            let e2 = du * du + dv * dv;
            sq_err += e2;
            sq_gt += gu * gu + gv * gv;
            max_err = max_err.max(e2.sqrt());
            nb_eval += 1.0;
        }
    }
    (
        (sq_err / nb_eval.max(1.0)).sqrt(),
        (sq_gt / nb_eval.max(1.0)).sqrt(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Vec<f64> {
        (0..w * h).map(|i| (i % w) as f64).collect()
    }

    #[test]
    fn material_derivative_needs_neighbors_and_a_cell() {
        let f = ramp(5, 4);
        let run = |margin| material_derivative_rms(&f, &f, 2.0, 0.0, 5, 4, margin, 1.0);
        for margin in [0, 2, 3, usize::MAX] {
            assert_eq!(run(margin), Err(MotionRefusal::InvalidMargin), "{margin}");
        }
        assert_eq!(run(1), Ok((2.0, 0.0)));
        let short = material_derivative_rms(&f[1..], &f, 2.0, 0.0, 5, 4, 1, 1.0);
        assert_eq!(short, Err(MotionRefusal::ShapeMismatch));
    }

    #[test]
    fn multiscale_checks_the_fine_scratch_first() {
        let f = ramp(8, 8);
        let run = |len: usize| {
            let (mut cp, mut cc, mut cuv) = ([0.0; 16], [0.0; 16], [0.0; 8]);
            let mut out = [0.0; 32];
            estimate_multiscale(
                &f,
                &f,
                8,
                8,
                2,
                1,
                1,
                &mut cp,
                &mut cc,
                &mut cuv,
                &mut vec![0.0; len],
                &mut out,
                false,
            )
            .map(|s| s.blocks)
        };
        assert_eq!(run(0), Err(MotionRefusal::OutputTooSmall));
        assert_eq!(run(31), Err(MotionRefusal::OutputTooSmall));
        assert_eq!(run(32), Ok(4 + 16));
    }

    #[test]
    fn residual_ratio_tells_zero_over_zero_from_worse() {
        let ratio = |prev: f64, r: f64| {
            compare_residuals(&[prev; 16], &[1.0; 16], &[r; 16], 4, 4, 1, 1, 0.1)
                .ratio_motion_over_eulerian
        };
        assert_eq!(ratio(1.0, 0.0), 1.0);
        assert_eq!(ratio(1.0, 0.5), f64::INFINITY);
        assert_eq!(ratio(0.0, 0.5), 0.5);
        assert_eq!(ratio(0.0, 0.0), 0.0);
    }

    #[test]
    fn missing_cells_do_not_influence_the_motion() {
        const S: usize = 16;
        let at = |x: usize, y: usize| ((x * 7 + y * 13) % 11) as f64 + (x * y % 5) as f64;
        // The pattern moves one cell to the right.
        let clean_prev: Vec<f64> = (0..S * S).map(|i| at(i % S + 1, i / S)).collect();
        let clean_curr: Vec<f64> = (0..S * S).map(|i| at(i % S, i / S)).collect();
        let present =
            |k: usize| -> Vec<bool> { (0..S * S).map(|i| !(i + k).is_multiple_of(7)).collect() };
        let (pp, pc) = (present(0), present(3));
        let spoil = |f: &[f64], p: &[bool]| -> Vec<f64> {
            f.iter()
                .zip(p)
                .map(|(&v, &p)| if p { v } else { 1e6 })
                .collect()
        };
        let (prev, curr) = (spoil(&clean_prev, &pp), spoil(&clean_curr, &pc));
        let mut uv = [9.0; 32];
        let run = |pp: &[bool], uv: &mut [f64]| {
            estimate_blocks_sad_masked(&prev, &curr, pp, &pc, S, S, 4, 2, None, true, uv)
        };
        run(&pp, &mut uv).unwrap();
        for by in 0..4 {
            for bx in 1..4 {
                let b = 2 * (by * 4 + bx);
                assert_eq!(uv[b..b + 2], [1.0, 0.0], "block {bx},{by}");
            }
        }
        // Nothing to compare: the initial displacement stays.
        run(&[false; S * S], &mut uv).unwrap();
        assert_eq!(uv, [0.0; 32]);
        assert_eq!(run(&pp[1..], &mut uv), Err(MotionRefusal::ShapeMismatch));

        // With every cell present the result is the unmasked one.
        let all = [true; S * S];
        let (mut a, mut b) = ([0.0; 32], [1.0; 32]);
        let (p, c) = (&clean_prev, &clean_curr);
        let sa = estimate_blocks_sad(p, c, S, S, 4, 2, None, true, &mut a).unwrap();
        let sb =
            estimate_blocks_sad_masked(p, c, &all, &all, S, S, 4, 2, None, true, &mut b).unwrap();
        assert_eq!((a, sa), (b, sb));
    }

    #[test]
    fn bilinear_presence_ignores_corners_without_weight() {
        let p = [true, false, true, true];
        assert!(bilinear_present(&p, 2, 2, 0.0, 0.5));
        assert!(bilinear_present(&p, 2, 2, -3.0, 0.0));
        assert!(!bilinear_present(&p, 2, 2, 0.5, 1.0 - 1e-9));
        assert!(bilinear_present(&p, 2, 2, 0.5, 1.0));
    }

    #[test]
    fn masked_residuals_skip_invalid_cells() {
        let (mut r, mut valid) = ([0.5; 16], [true; 16]);
        r[5] = f64::NAN;
        valid[5] = false;
        let run = |valid: &[bool]| {
            compare_residuals_masked(&[0.0; 16], &[1.0; 16], &r, valid, 4, 4, 0, 4, 0.6)
        };
        let c = run(&valid);
        assert_eq!(
            (c.rms_motion, c.rms_eulerian, c.skipped_blocks),
            (0.5, 1.0, 1)
        );
        assert_eq!(run(&[false; 16]).skipped_blocks, 0);
    }

    #[test]
    fn velocity_error_is_two_absolute_rms_values() {
        let (gu, gv) = (vec![2.0; 64], vec![0.0; 64]);
        let uv: Vec<f64> = [3.0, 0.0].repeat(16);
        assert_eq!(velocity_error(&uv, &gu, &gv, 8, 8, 2, 0), (1.0, 2.0));
    }
}
