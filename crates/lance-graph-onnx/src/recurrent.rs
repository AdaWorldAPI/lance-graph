//! `RNN`, `GRU` and `LSTM` (opset 14) with default activations and layout 0.
//! Gate preactivations are linear maps through `nn::matmul_f32` (f64 dot
//! products narrowed once to f32); peephole terms, bias sums, `clip` and
//! activations are evaluated per element in f64 and narrowed once to f32.

use ndarray::{Array3, ArrayView3, ArrayViewMut3};

use crate::{nn, Refusal};

pub type RecTensor = (Vec<f32>, Vec<usize>);
pub type RecOut = Vec<RecTensor>;

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn act(z: f64, clip: Option<f32>, is_sigmoid: bool) -> f32 {
    let mut v = z;
    if let Some(c) = clip {
        let cf = f64::from(c);
        v = v.clamp(-cf, cf);
    }
    if is_sigmoid {
        sigmoid(v) as f32
    } else {
        v.tanh() as f32
    }
}

/// Transpose `W_dir` (`[rows, cols]`) to row-major `[cols, rows]` wrapped as 1×cols×rows.
fn wt_3d(w: &[f32], rows: usize, cols: usize) -> Result<Array3<f32>, Refusal> {
    if w.len() != rows * cols {
        return Err(Refusal::Length {
            what: "W dir",
            expected: rows * cols,
            got: w.len(),
        });
    }
    let mut out = vec![0.0f32; rows * cols];
    for (r, chunk) in w.chunks_exact(cols).enumerate() {
        for (c, &v) in chunk.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    Array3::from_shape_vec((1, cols, rows), out).map_err(|_| Refusal::EmptyReduction)
}

struct CommonShape {
    s: usize,
    b: usize,
    input: usize,
    nd: usize,
    hd: usize,
}

fn common_shape(
    x_shape: &[usize],
    w_shape: &[usize],
    r_shape: &[usize],
    gates: usize,
    hidden_size: Option<usize>,
    direction: &str,
) -> Result<CommonShape, Refusal> {
    if x_shape.len() != 3 {
        return Err(Refusal::Rank {
            what: "recurrent X",
            expected: 3,
            got: x_shape.len(),
        });
    }
    if w_shape.len() != 3 || r_shape.len() != 3 {
        return Err(Refusal::Rank {
            what: "recurrent W/R",
            expected: 3,
            got: w_shape.len(),
        });
    }
    let nd = match direction {
        "forward" | "reverse" => 1usize,
        "bidirectional" => 2usize,
        _ => return Err(Refusal::ZeroParameter("direction")),
    };
    let (s, b, input) = (x_shape[0], x_shape[1], x_shape[2]);
    if s == 0 || b == 0 || input == 0 || w_shape[0] != nd || r_shape[0] != nd {
        return Err(Refusal::ZeroParameter("recurrent dims or num_directions"));
    }
    let hd = match hidden_size {
        Some(h) => h,
        None if r_shape[1].is_multiple_of(gates) => r_shape[1] / gates,
        None => {
            return Err(Refusal::InnerDimension {
                lhs: r_shape[1],
                rhs: gates,
            })
        }
    };
    if hd == 0 || w_shape[1] != gates * hd || r_shape[1] != gates * hd || r_shape[2] != hd {
        return Err(Refusal::InnerDimension {
            lhs: w_shape[1],
            rhs: gates * hd,
        });
    }
    Ok(CommonShape {
        s,
        b,
        input,
        nd,
        hd,
    })
}

fn check_len(what: &'static str, got: usize, expected: usize) -> Result<(), Refusal> {
    if got != expected {
        Err(Refusal::Length {
            what,
            expected,
            got,
        })
    } else {
        Ok(())
    }
}

/// Explicit output demand for internal recurrent execution. Small `Copy`
/// flags — no dynamic dispatch or per-timestep trait objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentDemand {
    pub sequence: bool,
    pub final_hidden: bool,
    pub final_cell: bool,
}

impl RecurrentDemand {
    pub const FULL: Self = Self {
        sequence: true,
        final_hidden: true,
        final_cell: true,
    };
}

/// Named output parts so callers map ONNX logical slots by identity rather
/// than compacting positions.
#[derive(Debug, Default)]
pub struct RecurrentParts {
    pub sequence: Option<RecTensor>,
    pub final_hidden: Option<RecTensor>,
    pub final_cell: Option<RecTensor>,
}

#[allow(clippy::too_many_arguments)]
fn proj_into_buf(
    x_step: &[f32],
    h_prev: &[f32],
    wt: &Array3<f32>,
    rt: &Array3<f32>,
    b: usize,
    cols: usize,
    xw: &mut [f32],
    hw: &mut [f32],
) -> Result<(), Refusal> {
    let xa: ArrayView3<'_, f32> = ArrayView3::from_shape((1, b, wt.shape()[1]), x_step)
        .map_err(|_| Refusal::EmptyReduction)?;
    let ha: ArrayView3<'_, f32> = ArrayView3::from_shape((1, b, rt.shape()[1]), h_prev)
        .map_err(|_| Refusal::EmptyReduction)?;
    {
        let mut xv =
            ArrayViewMut3::from_shape((1, b, cols), xw).map_err(|_| Refusal::EmptyReduction)?;
        nn::matmul_f32(xa, wt.view(), xv.view_mut());
    }
    {
        let mut hv =
            ArrayViewMut3::from_shape((1, b, cols), hw).map_err(|_| Refusal::EmptyReduction)?;
        nn::matmul_f32(ha, rt.view(), hv.view_mut());
    }
    Ok(())
}

fn write_step(y: &mut [f32], nd: usize, b: usize, hd: usize, t: usize, d: usize, h: &[f32]) {
    for bb in 0..b {
        let dst = ((t * nd + d) * b + bb) * hd;
        let src = bb * hd;
        y[dst..dst + hd].copy_from_slice(&h[src..src + hd]);
    }
}

fn load_state(dst: &mut [f32], src: Option<&[f32]>, d: usize, b: usize, hd: usize) {
    if let Some(v) = src {
        dst.copy_from_slice(&v[d * b * hd..(d + 1) * b * hd]);
    } else {
        dst.fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn rnn_exec(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    let cs = common_shape(x_shape, w_shape, r_shape, 1, hidden_size, direction)?;
    check_len("X", x.len(), cs.s * cs.b * cs.input)?;
    check_len("W", w.len(), cs.nd * cs.hd * cs.input)?;
    check_len("R", r.len(), cs.nd * cs.hd * cs.hd)?;
    if let Some(bb) = b {
        check_len("B", bb.len(), cs.nd * 2 * cs.hd)?;
    }
    if let Some(hv) = h0 {
        check_len("initial_h", hv.len(), cs.nd * cs.b * cs.hd)?;
    }
    let mut y = if demand.sequence {
        vec![0.0f32; cs.s * cs.nd * cs.b * cs.hd]
    } else {
        Vec::new()
    };
    let mut yh = if demand.final_hidden {
        vec![0.0f32; cs.nd * cs.b * cs.hd]
    } else {
        Vec::new()
    };
    // Reusable per-direction scratch independent of S.
    let mut h_cur = vec![0.0f32; cs.b * cs.hd];
    let mut h_next = vec![0.0f32; cs.b * cs.hd];
    let mut xw = vec![0.0f32; cs.b * cs.hd];
    let mut hw = vec![0.0f32; cs.b * cs.hd];

    for d in 0..cs.nd {
        let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
        load_state(&mut h_cur, h0, d, cs.b, cs.hd);
        let ws = &w[d * cs.hd * cs.input..(d + 1) * cs.hd * cs.input];
        let rs = &r[d * cs.hd * cs.hd..(d + 1) * cs.hd * cs.hd];
        let wt = wt_3d(ws, cs.hd, cs.input)?;
        let rt = wt_3d(rs, cs.hd, cs.hd)?;
        let bbase = d * 2 * cs.hd;
        for si in 0..cs.s {
            let t = if back { cs.s - 1 - si } else { si };
            let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
            proj_into_buf(xst, &h_cur, &wt, &rt, cs.b, cs.hd, &mut xw, &mut hw)?;
            for bb in 0..cs.b {
                for k in 0..cs.hd {
                    let idx = bb * cs.hd + k;
                    let wb = b.map_or(0.0, |bv| bv[bbase + k]);
                    let rb = b.map_or(0.0, |bv| bv[bbase + cs.hd + k]);
                    let pre =
                        f64::from(xw[idx]) + f64::from(hw[idx]) + f64::from(wb) + f64::from(rb);
                    h_next[idx] = act(pre, clip, false);
                }
            }
            std::mem::swap(&mut h_cur, &mut h_next);
            if demand.sequence {
                write_step(&mut y, cs.nd, cs.b, cs.hd, t, d, &h_cur);
            }
        }
        if demand.final_hidden {
            yh[d * cs.b * cs.hd..(d + 1) * cs.b * cs.hd].copy_from_slice(&h_cur);
        }
    }
    Ok(RecurrentParts {
        sequence: if demand.sequence {
            Some((y, vec![cs.s, cs.nd, cs.b, cs.hd]))
        } else {
            None
        },
        final_hidden: if demand.final_hidden {
            Some((yh, vec![cs.nd, cs.b, cs.hd]))
        } else {
            None
        },
        final_cell: None,
    })
}

/// Simple RNN, layout 0, default `Tanh` activation. Full-output public API.
#[allow(clippy::too_many_arguments)]
pub fn rnn_f32(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
) -> Result<RecOut, Refusal> {
    let p = rnn_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        hidden_size,
        direction,
        clip,
        RecurrentDemand::FULL,
    )?;
    Ok(vec![p.sequence.unwrap(), p.final_hidden.unwrap()])
}

/// Simple RNN with explicit output demand (skips allocating `Y` when absent).
#[allow(clippy::too_many_arguments)]
pub fn rnn_f32_demand(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    rnn_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        hidden_size,
        direction,
        clip,
        demand,
    )
}

#[allow(clippy::too_many_arguments)]
fn gru_exec(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    linear_before_reset: bool,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    let cs = common_shape(x_shape, w_shape, r_shape, 3, hidden_size, direction)?;
    let hd = cs.hd;
    check_len("X", x.len(), cs.s * cs.b * cs.input)?;
    check_len("W", w.len(), cs.nd * 3 * hd * cs.input)?;
    check_len("R", r.len(), cs.nd * 3 * hd * hd)?;
    if let Some(bb) = b {
        check_len("B", bb.len(), cs.nd * 6 * hd)?;
    }
    if let Some(hv) = h0 {
        check_len("initial_h", hv.len(), cs.nd * cs.b * hd)?;
    }
    let mut y = if demand.sequence {
        vec![0.0f32; cs.s * cs.nd * cs.b * hd]
    } else {
        Vec::new()
    };
    let mut yh = if demand.final_hidden {
        vec![0.0f32; cs.nd * cs.b * hd]
    } else {
        Vec::new()
    };
    // All gate and candidate buffers allocated once, reused across all S steps.
    let mut h_cur = vec![0.0f32; cs.b * hd];
    let mut h_next = vec![0.0f32; cs.b * hd];
    let mut xw = vec![0.0f32; cs.b * 3 * hd];
    let mut hw = vec![0.0f32; cs.b * 3 * hd];
    let mut z = vec![0.0f32; cs.b * hd];
    let mut rgate = vec![0.0f32; cs.b * hd];
    let mut rhp = vec![0.0f32; cs.b * hd];
    let mut hr_proj = vec![0.0f32; cs.b * hd];

    for d in 0..cs.nd {
        let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
        load_state(&mut h_cur, h0, d, cs.b, hd);
        let ws = &w[d * 3 * hd * cs.input..(d + 1) * 3 * hd * cs.input];
        let rs = &r[d * 3 * hd * hd..(d + 1) * 3 * hd * hd];
        let wt = wt_3d(ws, 3 * hd, cs.input)?;
        let rt = wt_3d(rs, 3 * hd, hd)?;
        let rh_t = if !linear_before_reset {
            Some(wt_3d(&rs[2 * hd * hd..], hd, hd)?)
        } else {
            None
        };
        let bbase = d * 6 * hd;
        for si in 0..cs.s {
            let t = if back { cs.s - 1 - si } else { si };
            let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
            proj_into_buf(xst, &h_cur, &wt, &rt, cs.b, 3 * hd, &mut xw, &mut hw)?;
            for bb in 0..cs.b {
                for k in 0..hd {
                    let idx = bb * hd + k;
                    let g = bb * 3 * hd;
                    let wb_z = b.map_or(0.0, |bv| bv[bbase + k]);
                    let rb_z = b.map_or(0.0, |bv| bv[bbase + 3 * hd + k]);
                    let pre_z = f64::from(xw[g + k])
                        + f64::from(hw[g + k])
                        + f64::from(wb_z)
                        + f64::from(rb_z);
                    let wbr = b.map_or(0.0, |bv| bv[bbase + hd + k]);
                    let rbr = b.map_or(0.0, |bv| bv[bbase + 4 * hd + k]);
                    let pre_r = f64::from(xw[g + hd + k])
                        + f64::from(hw[g + hd + k])
                        + f64::from(wbr)
                        + f64::from(rbr);
                    z[idx] = act(pre_z, clip, true);
                    rgate[idx] = act(pre_r, clip, true);
                }
            }
            if linear_before_reset {
                for bb in 0..cs.b {
                    for k in 0..hd {
                        let idx = bb * hd + k;
                        let rr = f64::from(rgate[idx]);
                        let rec = f64::from(hw[bb * 3 * hd + 2 * hd + k])
                            + f64::from(b.map_or(0.0, |bv| bv[bbase + 5 * hd + k]));
                        let pre = f64::from(xw[bb * 3 * hd + 2 * hd + k])
                            + rr * rec
                            + f64::from(b.map_or(0.0, |bv| bv[bbase + 2 * hd + k]));
                        let ht = f64::from(act(pre, clip, false));
                        let zf = f64::from(z[idx]);
                        h_next[idx] = ((1.0 - zf) * ht + zf * f64::from(h_cur[idx])) as f32;
                    }
                }
            } else {
                for i in 0..(cs.b * hd) {
                    rhp[i] = rgate[i] * h_cur[i];
                }
                {
                    let rha: ArrayView3<'_, f32> = ArrayView3::from_shape((1, cs.b, hd), &rhp)
                        .map_err(|_| Refusal::EmptyReduction)?;
                    let mut hrp = ArrayViewMut3::from_shape((1, cs.b, hd), hr_proj.as_mut_slice())
                        .map_err(|_| Refusal::EmptyReduction)?;
                    nn::matmul_f32(rha, rh_t.as_ref().unwrap().view(), hrp.view_mut());
                }
                for bb in 0..cs.b {
                    for k in 0..hd {
                        let idx = bb * hd + k;
                        let pre = f64::from(xw[bb * 3 * hd + 2 * hd + k])
                            + f64::from(hr_proj[idx])
                            + f64::from(b.map_or(0.0, |bv| bv[bbase + 2 * hd + k]))
                            + f64::from(b.map_or(0.0, |bv| bv[bbase + 5 * hd + k]));
                        let ht = act(pre, clip, false);
                        h_next[idx] = ((1.0 - f64::from(z[idx])) * f64::from(ht)
                            + f64::from(z[idx]) * f64::from(h_cur[idx]))
                            as f32;
                    }
                }
            }
            std::mem::swap(&mut h_cur, &mut h_next);
            if demand.sequence {
                write_step(&mut y, cs.nd, cs.b, hd, t, d, &h_cur);
            }
        }
        if demand.final_hidden {
            yh[d * cs.b * hd..(d + 1) * cs.b * hd].copy_from_slice(&h_cur);
        }
    }
    Ok(RecurrentParts {
        sequence: if demand.sequence {
            Some((y, vec![cs.s, cs.nd, cs.b, hd]))
        } else {
            None
        },
        final_hidden: if demand.final_hidden {
            Some((yh, vec![cs.nd, cs.b, hd]))
        } else {
            None
        },
        final_cell: None,
    })
}

/// GRU, layout 0, default `Sigmoid`/`Tanh` activations, `linear_before_reset` 0 or 1.
#[allow(clippy::too_many_arguments)]
pub fn gru_f32(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    linear_before_reset: bool,
) -> Result<RecOut, Refusal> {
    let p = gru_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        hidden_size,
        direction,
        clip,
        linear_before_reset,
        RecurrentDemand::FULL,
    )?;
    Ok(vec![p.sequence.unwrap(), p.final_hidden.unwrap()])
}

/// GRU with explicit output demand.
#[allow(clippy::too_many_arguments)]
pub fn gru_f32_demand(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    linear_before_reset: bool,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    gru_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        hidden_size,
        direction,
        clip,
        linear_before_reset,
        demand,
    )
}

#[allow(clippy::too_many_arguments)]
fn lstm_exec(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    p: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    let cs = common_shape(x_shape, w_shape, r_shape, 4, hidden_size, direction)?;
    let hd = cs.hd;
    check_len("X", x.len(), cs.s * cs.b * cs.input)?;
    check_len("W", w.len(), cs.nd * 4 * hd * cs.input)?;
    check_len("R", r.len(), cs.nd * 4 * hd * hd)?;
    if let Some(bb) = b {
        check_len("B", bb.len(), cs.nd * 8 * hd)?;
    }
    if let Some(pv) = p {
        check_len("P", pv.len(), cs.nd * 3 * hd)?;
    }
    if let Some(cv) = c0 {
        check_len("initial_c", cv.len(), cs.nd * cs.b * hd)?;
    }
    if let Some(hv) = h0 {
        check_len("initial_h", hv.len(), cs.nd * cs.b * hd)?;
    }
    let mut y = if demand.sequence {
        vec![0.0f32; cs.s * cs.nd * cs.b * hd]
    } else {
        Vec::new()
    };
    let mut yh = if demand.final_hidden {
        vec![0.0f32; cs.nd * cs.b * hd]
    } else {
        Vec::new()
    };
    let mut yc = if demand.final_cell {
        vec![0.0f32; cs.nd * cs.b * hd]
    } else {
        Vec::new()
    };
    let mut h_cur = vec![0.0f32; cs.b * hd];
    let mut h_next = vec![0.0f32; cs.b * hd];
    let mut c_cur = vec![0.0f32; cs.b * hd];
    let mut c_next = vec![0.0f32; cs.b * hd];
    let mut xw = vec![0.0f32; cs.b * 4 * hd];
    let mut hw = vec![0.0f32; cs.b * 4 * hd];

    for d in 0..cs.nd {
        let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
        load_state(&mut h_cur, h0, d, cs.b, hd);
        load_state(&mut c_cur, c0, d, cs.b, hd);
        let ws = &w[d * 4 * hd * cs.input..(d + 1) * 4 * hd * cs.input];
        let rs = &r[d * 4 * hd * hd..(d + 1) * 4 * hd * hd];
        let wt = wt_3d(ws, 4 * hd, cs.input)?;
        let rt = wt_3d(rs, 4 * hd, hd)?;
        let bbase = d * 8 * hd;
        for si in 0..cs.s {
            let t = if back { cs.s - 1 - si } else { si };
            let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
            proj_into_buf(xst, &h_cur, &wt, &rt, cs.b, 4 * hd, &mut xw, &mut hw)?;
            for bb in 0..cs.b {
                for k in 0..hd {
                    let idx = bb * hd + k;
                    let c_prev = f64::from(c_cur[idx]);
                    // W gate slots: i=0, o=1, f=2, c=3; peephole rows: Pi=0, Po=1, Pf=2.
                    let ph_i = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + k]) * c_prev);
                    let ph_f = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + 2 * hd + k]) * c_prev);
                    let frow = 2 * hd + k;
                    let crow = 3 * hd + k;
                    let g = bb * 4 * hd;
                    let pre_i = f64::from(xw[g + k])
                        + f64::from(hw[g + k])
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + k]))
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + 4 * hd + k]))
                        + ph_i;
                    let pre_f = f64::from(xw[g + frow])
                        + f64::from(hw[g + frow])
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + frow]))
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + 4 * hd + frow]))
                        + ph_f;
                    let pre_c = f64::from(xw[g + crow])
                        + f64::from(hw[g + crow])
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + crow]))
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + 4 * hd + crow]));
                    let fi = f64::from(act(pre_i, clip, true));
                    let ff = f64::from(act(pre_f, clip, true));
                    let cc = f64::from(act(pre_c, clip, false));
                    let cnew = ff * c_prev + fi * cc;
                    c_next[idx] = cnew as f32;
                    let orow = hd + k;
                    let ph_o = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + hd + k]) * cnew);
                    let pre_o = f64::from(xw[g + orow])
                        + f64::from(hw[g + orow])
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + orow]))
                        + f64::from(b.map_or(0.0, |bv| bv[bbase + 4 * hd + orow]))
                        + ph_o;
                    h_next[idx] = (f64::from(act(pre_o, clip, true))
                        * f64::from(act(cnew, clip, false)))
                        as f32;
                }
            }
            std::mem::swap(&mut h_cur, &mut h_next);
            std::mem::swap(&mut c_cur, &mut c_next);
            if demand.sequence {
                write_step(&mut y, cs.nd, cs.b, hd, t, d, &h_cur);
            }
        }
        if demand.final_hidden {
            yh[d * cs.b * hd..(d + 1) * cs.b * hd].copy_from_slice(&h_cur);
        }
        if demand.final_cell {
            yc[d * cs.b * hd..(d + 1) * cs.b * hd].copy_from_slice(&c_cur);
        }
    }
    Ok(RecurrentParts {
        sequence: if demand.sequence {
            Some((y, vec![cs.s, cs.nd, cs.b, hd]))
        } else {
            None
        },
        final_hidden: if demand.final_hidden {
            Some((yh, vec![cs.nd, cs.b, hd]))
        } else {
            None
        },
        final_cell: if demand.final_cell {
            Some((yc, vec![cs.nd, cs.b, hd]))
        } else {
            None
        },
    })
}

/// LSTM, layout 0, default `Sigmoid`/`Tanh`/`Tanh` activations, `input_forget=0`.
/// W gate rows are `[i, o, f, c]`; peephole `P` rows are `[Pi, Po, Pf]`.
#[allow(clippy::too_many_arguments)]
pub fn lstm_f32(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    p: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
) -> Result<RecOut, Refusal> {
    let p_out = lstm_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        c0,
        p,
        hidden_size,
        direction,
        clip,
        RecurrentDemand::FULL,
    )?;
    Ok(vec![
        p_out.sequence.unwrap(),
        p_out.final_hidden.unwrap(),
        p_out.final_cell.unwrap(),
    ])
}

/// LSTM with explicit output demand.
#[allow(clippy::too_many_arguments)]
pub fn lstm_f32_demand(
    x: &[f32],
    x_shape: &[usize],
    w: &[f32],
    w_shape: &[usize],
    r: &[f32],
    r_shape: &[usize],
    b: Option<&[f32]>,
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    p: Option<&[f32]>,
    hidden_size: Option<usize>,
    direction: &str,
    clip: Option<f32>,
    demand: RecurrentDemand,
) -> Result<RecurrentParts, Refusal> {
    lstm_exec(
        x,
        x_shape,
        w,
        w_shape,
        r,
        r_shape,
        b,
        h0,
        c0,
        p,
        hidden_size,
        direction,
        clip,
        demand,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    mod baseline_ref {
        use super::*;
        fn h0_init(
            h0: Option<&[f32]>,
            nd: usize,
            b: usize,
            hd: usize,
        ) -> Result<Vec<Vec<f32>>, Refusal> {
            if let Some(v) = h0 {
                check_len("initial_h", v.len(), nd * b * hd)?;
                Ok((0..nd)
                    .map(|d| v[d * b * hd..(d + 1) * b * hd].to_vec())
                    .collect())
            } else {
                Ok(vec![vec![0.0f32; b * hd]; nd])
            }
        }

        fn write_step(
            y: &mut [f32],
            nd: usize,
            b: usize,
            hd: usize,
            t: usize,
            d: usize,
            h: &[f32],
        ) {
            for bb in 0..b {
                let dst = ((t * nd + d) * b + bb) * hd;
                let src = bb * hd;
                y[dst..dst + hd].copy_from_slice(&h[src..src + hd]);
            }
        }

        fn proj_into(
            x_step: &[f32],
            h_prev: &[f32],
            wt: &Array3<f32>,
            rt: &Array3<f32>,
            b: usize,
            cols: usize,
        ) -> Result<(Array3<f32>, Array3<f32>), Refusal> {
            let xa: ArrayView3<'_, f32> = ArrayView3::from_shape((1, b, wt.shape()[1]), x_step)
                .map_err(|_| Refusal::EmptyReduction)?;
            let ha: ArrayView3<'_, f32> = ArrayView3::from_shape((1, b, rt.shape()[1]), h_prev)
                .map_err(|_| Refusal::EmptyReduction)?;
            let mut xw = Array3::<f32>::zeros((1, b, cols));
            let mut hw = Array3::<f32>::zeros((1, b, cols));
            nn::matmul_f32(xa, wt.view(), xw.view_mut());
            nn::matmul_f32(ha, rt.view(), hw.view_mut());
            Ok((xw, hw))
        }

        fn biases(bias: Option<&[f32]>, d: usize, gcols: usize) -> (Vec<f32>, Vec<f32>) {
            match bias {
                Some(b) => {
                    let base = d * 2 * gcols;
                    (
                        b[base..base + gcols].to_vec(),
                        b[base + gcols..base + 2 * gcols].to_vec(),
                    )
                }
                None => (vec![0.0; gcols], vec![0.0; gcols]),
            }
        }

        fn assemble(
            s: usize,
            nd: usize,
            b: usize,
            hd: usize,
            y: Vec<f32>,
            hs: Vec<Vec<f32>>,
            c: Option<Vec<Vec<f32>>>,
        ) -> Vec<(Vec<f32>, Vec<usize>)> {
            let yh_shape = vec![nd, b, hd];
            let mut out = vec![(y, vec![s, nd, b, hd]), (hs.concat(), yh_shape)];
            if let Some(cv) = c {
                out.push((cv.concat(), vec![nd, b, hd]));
            }
            out
        }

        /// Simple RNN, layout 0, default `Tanh` activation.
        #[allow(clippy::too_many_arguments)]
        pub fn rnn_f32_ref(
            x: &[f32],
            x_shape: &[usize],
            w: &[f32],
            w_shape: &[usize],
            r: &[f32],
            r_shape: &[usize],
            b: Option<&[f32]>,
            h0: Option<&[f32]>,
            hidden_size: Option<usize>,
            direction: &str,
            clip: Option<f32>,
        ) -> Result<RecOut, Refusal> {
            let cs = common_shape(x_shape, w_shape, r_shape, 1, hidden_size, direction)?;
            check_len("X", x.len(), cs.s * cs.b * cs.input)?;
            check_len("W", w.len(), cs.nd * cs.hd * cs.input)?;
            check_len("R", r.len(), cs.nd * cs.hd * cs.hd)?;
            let gcols = cs.hd;
            if let Some(bb) = b {
                check_len("B", bb.len(), cs.nd * 2 * gcols)?;
            }
            let mut hs = h0_init(h0, cs.nd, cs.b, cs.hd)?;
            let mut y = vec![0.0f32; cs.s * cs.nd * cs.b * cs.hd];

            for d in 0..cs.nd {
                let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
                let ws = &w[d * cs.hd * cs.input..(d + 1) * cs.hd * cs.input];
                let rs = &r[d * cs.hd * cs.hd..(d + 1) * cs.hd * cs.hd];
                let wt = wt_3d(ws, cs.hd, cs.input)?;
                let rt = wt_3d(rs, cs.hd, cs.hd)?;
                let (wb, rb) = biases(b, d, gcols);
                let steps: Vec<usize> = if back {
                    (0..cs.s).rev().collect()
                } else {
                    (0..cs.s).collect()
                };
                for &t in &steps {
                    let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
                    let (xw, hw) = proj_into(xst, &hs[d], &wt, &rt, cs.b, gcols)?;
                    let mut next = vec![0.0f32; cs.b * cs.hd];
                    for bb in 0..cs.b {
                        for k in 0..cs.hd {
                            let pre = f64::from(xw[[0, bb, k]])
                                + f64::from(hw[[0, bb, k]])
                                + f64::from(wb[k])
                                + f64::from(rb[k]);
                            next[bb * cs.hd + k] = act(pre, clip, false);
                        }
                    }
                    hs[d] = next;
                    write_step(&mut y, cs.nd, cs.b, cs.hd, t, d, &hs[d]);
                }
            }
            Ok(assemble(cs.s, cs.nd, cs.b, cs.hd, y, hs, None))
        }

        /// GRU, layout 0, default `Sigmoid`/`Tanh` activations, `linear_before_reset` 0 or 1.
        #[allow(clippy::too_many_arguments)]
        pub fn gru_f32_ref(
            x: &[f32],
            x_shape: &[usize],
            w: &[f32],
            w_shape: &[usize],
            r: &[f32],
            r_shape: &[usize],
            b: Option<&[f32]>,
            h0: Option<&[f32]>,
            hidden_size: Option<usize>,
            direction: &str,
            clip: Option<f32>,
            linear_before_reset: bool,
        ) -> Result<RecOut, Refusal> {
            let cs = common_shape(x_shape, w_shape, r_shape, 3, hidden_size, direction)?;
            let hd = cs.hd;
            check_len("X", x.len(), cs.s * cs.b * cs.input)?;
            check_len("W", w.len(), cs.nd * 3 * hd * cs.input)?;
            check_len("R", r.len(), cs.nd * 3 * hd * hd)?;
            if let Some(bb) = b {
                check_len("B", bb.len(), cs.nd * 6 * hd)?;
            }
            let mut hs = h0_init(h0, cs.nd, cs.b, hd)?;
            let mut y = vec![0.0f32; cs.s * cs.nd * cs.b * hd];

            for d in 0..cs.nd {
                let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
                let ws = &w[d * 3 * hd * cs.input..(d + 1) * 3 * hd * cs.input];
                let rs = &r[d * 3 * hd * hd..(d + 1) * 3 * hd * hd];
                let wt = wt_3d(ws, 3 * hd, cs.input)?;
                let rt = wt_3d(rs, 3 * hd, hd)?;
                // Rh transposed alone for the reset-gated candidate product.
                let rh_t = wt_3d(&rs[2 * hd * hd..], hd, hd)?;
                let (wb, rb) = biases(b, d, 3 * hd);
                let steps: Vec<usize> = if back {
                    (0..cs.s).rev().collect()
                } else {
                    (0..cs.s).collect()
                };
                for &t in &steps {
                    let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
                    let (xw, hw) = proj_into(xst, &hs[d], &wt, &rt, cs.b, 3 * hd)?;
                    let mut z = vec![0.0f32; cs.b * hd];
                    let mut rgate = vec![0.0f32; cs.b * hd];
                    for bb in 0..cs.b {
                        for k in 0..hd {
                            let pre_z = f64::from(xw[[0, bb, k]])
                                + f64::from(hw[[0, bb, k]])
                                + f64::from(wb[k])
                                + f64::from(rb[k]);
                            let pre_r = f64::from(xw[[0, bb, hd + k]])
                                + f64::from(hw[[0, bb, hd + k]])
                                + f64::from(wb[hd + k])
                                + f64::from(rb[hd + k]);
                            z[bb * hd + k] = act(pre_z, clip, true);
                            rgate[bb * hd + k] = act(pre_r, clip, true);
                        }
                    }
                    let mut next = vec![0.0f32; cs.b * hd];
                    if linear_before_reset {
                        for bb in 0..cs.b {
                            for k in 0..hd {
                                let rr = f64::from(rgate[bb * hd + k]);
                                let rec =
                                    f64::from(hw[[0, bb, 2 * hd + k]]) + f64::from(rb[2 * hd + k]);
                                let pre = f64::from(xw[[0, bb, 2 * hd + k]])
                                    + rr * rec
                                    + f64::from(wb[2 * hd + k]);
                                let ht = f64::from(act(pre, clip, false));
                                let idx = bb * hd + k;
                                let zf = f64::from(z[idx]);
                                next[idx] = ((1.0 - zf) * ht + zf * f64::from(hs[d][idx])) as f32;
                            }
                        }
                    } else {
                        let rhp: Vec<f32> =
                            rgate.iter().zip(&hs[d]).map(|(&a, &c)| a * c).collect();
                        let rha: ArrayView3<'_, f32> = ArrayView3::from_shape((1, cs.b, hd), &rhp)
                            .map_err(|_| Refusal::EmptyReduction)?;
                        let mut hr_proj = Array3::<f32>::zeros((1, cs.b, hd));
                        nn::matmul_f32(rha, rh_t.view(), hr_proj.view_mut());
                        for bb in 0..cs.b {
                            for k in 0..hd {
                                let pre = f64::from(xw[[0, bb, 2 * hd + k]])
                                    + f64::from(hr_proj[[0, bb, k]])
                                    + f64::from(wb[2 * hd + k])
                                    + f64::from(rb[2 * hd + k]);
                                let ht = act(pre, clip, false);
                                let idx = bb * hd + k;
                                next[idx] = ((1.0 - f64::from(z[idx])) * f64::from(ht)
                                    + f64::from(z[idx]) * f64::from(hs[d][idx]))
                                    as f32;
                            }
                        }
                    }
                    hs[d] = next;
                    write_step(&mut y, cs.nd, cs.b, hd, t, d, &hs[d]);
                }
            }
            Ok(assemble(cs.s, cs.nd, cs.b, hd, y, hs, None))
        }

        /// LSTM, layout 0, default `Sigmoid`/`Tanh`/`Tanh` activations, `input_forget=0`.
        /// W gate rows are `[i, o, f, c]`; peephole `P` rows are `[Pi, Po, Pf]`.
        #[allow(clippy::too_many_arguments)]
        pub fn lstm_f32_ref(
            x: &[f32],
            x_shape: &[usize],
            w: &[f32],
            w_shape: &[usize],
            r: &[f32],
            r_shape: &[usize],
            b: Option<&[f32]>,
            h0: Option<&[f32]>,
            c0: Option<&[f32]>,
            p: Option<&[f32]>,
            hidden_size: Option<usize>,
            direction: &str,
            clip: Option<f32>,
        ) -> Result<RecOut, Refusal> {
            let cs = common_shape(x_shape, w_shape, r_shape, 4, hidden_size, direction)?;
            let hd = cs.hd;
            check_len("X", x.len(), cs.s * cs.b * cs.input)?;
            check_len("W", w.len(), cs.nd * 4 * hd * cs.input)?;
            check_len("R", r.len(), cs.nd * 4 * hd * hd)?;
            if let Some(bb) = b {
                check_len("B", bb.len(), cs.nd * 8 * hd)?;
            }
            if let Some(pv) = p {
                check_len("P", pv.len(), cs.nd * 3 * hd)?;
            }
            let mut hs = h0_init(h0, cs.nd, cs.b, hd)?;
            let mut cs_state: Vec<Vec<f32>> = match c0 {
                Some(cv) => {
                    check_len("initial_c", cv.len(), cs.nd * cs.b * hd)?;
                    (0..cs.nd)
                        .map(|d| cv[d * cs.b * hd..(d + 1) * cs.b * hd].to_vec())
                        .collect()
                }
                None => vec![vec![0.0f32; cs.b * hd]; cs.nd],
            };
            let mut y = vec![0.0f32; cs.s * cs.nd * cs.b * hd];

            for d in 0..cs.nd {
                let back = direction == "reverse" || (direction == "bidirectional" && d == 1);
                let ws = &w[d * 4 * hd * cs.input..(d + 1) * 4 * hd * cs.input];
                let rs = &r[d * 4 * hd * hd..(d + 1) * 4 * hd * hd];
                let wt = wt_3d(ws, 4 * hd, cs.input)?;
                let rt = wt_3d(rs, 4 * hd, hd)?;
                let (wb, rb) = biases(b, d, 4 * hd);
                let steps: Vec<usize> = if back {
                    (0..cs.s).rev().collect()
                } else {
                    (0..cs.s).collect()
                };
                for &t in &steps {
                    let xst = &x[t * cs.b * cs.input..(t + 1) * cs.b * cs.input];
                    let (xw, hw) = proj_into(xst, &hs[d], &wt, &rt, cs.b, 4 * hd)?;
                    for bb in 0..cs.b {
                        for k in 0..hd {
                            let idx = bb * hd + k;
                            let c_prev = f64::from(cs_state[d][idx]);
                            // W gate slots: i=0, o=1, f=2, c=3; peephole rows: Pi=0, Po=1, Pf=2.
                            let ph_i = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + k]) * c_prev);
                            let ph_f =
                                p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + 2 * hd + k]) * c_prev);
                            let frow = 2 * hd + k;
                            let crow = 3 * hd + k;
                            let pre_i = f64::from(xw[[0, bb, k]])
                                + f64::from(hw[[0, bb, k]])
                                + f64::from(wb[k])
                                + f64::from(rb[k])
                                + ph_i;
                            let pre_f = f64::from(xw[[0, bb, frow]])
                                + f64::from(hw[[0, bb, frow]])
                                + f64::from(wb[frow])
                                + f64::from(rb[frow])
                                + ph_f;
                            let pre_c = f64::from(xw[[0, bb, crow]])
                                + f64::from(hw[[0, bb, crow]])
                                + f64::from(wb[crow])
                                + f64::from(rb[crow]);
                            let fi = f64::from(act(pre_i, clip, true));
                            let ff = f64::from(act(pre_f, clip, true));
                            let cc = f64::from(act(pre_c, clip, false));
                            let cnew = ff * c_prev + fi * cc;
                            cs_state[d][idx] = cnew as f32;
                            let orow = hd + k;
                            let ph_o =
                                p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + hd + k]) * cnew);
                            let pre_o = f64::from(xw[[0, bb, orow]])
                                + f64::from(hw[[0, bb, orow]])
                                + f64::from(wb[orow])
                                + f64::from(rb[orow])
                                + ph_o;
                            // ONNX lists h among activations f/g/h: clip bounds h's input C_t, while C_t itself stays unclipped.
                            hs[d][idx] = (f64::from(act(pre_o, clip, true))
                                * f64::from(act(cnew, clip, false)))
                                as f32;
                        }
                    }
                    write_step(&mut y, cs.nd, cs.b, hd, t, d, &hs[d]);
                }
            }
            Ok(assemble(cs.s, cs.nd, cs.b, hd, y, hs, Some(cs_state)))
        }
    }

    #[test]
    fn rnn_reverse_y_alignment_and_bidirectional_heads() {
        // 1-D RNN W=1, R=1, no bias: h_t = tanh(x_t + h_{t-1}).
        let x = [0.5f32, -0.25, 0.75];
        let w = [1.0f32];
        let r = [1.0f32];
        let f = rnn_f32(
            &x,
            &[3, 1, 1],
            &w,
            &[1, 1, 1],
            &r,
            &[1, 1, 1],
            None,
            None,
            Some(1),
            "forward",
            None,
        )
        .unwrap();
        let rev = rnn_f32(
            &x,
            &[3, 1, 1],
            &w,
            &[1, 1, 1],
            &r,
            &[1, 1, 1],
            None,
            None,
            Some(1),
            "reverse",
            None,
        )
        .unwrap();
        // reverse Y[2] is the first computed state tanh(0.75); Y[0] is the final state == Y_h.
        assert!((f64::from(rev[0].0[2]) - f64::from(0.75f32).tanh()).abs() < 1e-6);
        assert_eq!(rev[0].0[0], rev[1].0[0]);
        // Independent trajectories: forward's last hidden is Y[0] of reverse's input? No, distinct sums.
        assert_ne!(f[1].0[0], rev[1].0[0]);
        let wb = [1.0f32, 0.5];
        let rb = [0.5f32, 1.0];
        let bi = rnn_f32(
            &x,
            &[3, 1, 1],
            &wb,
            &[2, 1, 1],
            &rb,
            &[2, 1, 1],
            None,
            None,
            Some(1),
            "bidirectional",
            None,
        )
        .unwrap();
        assert_eq!(bi[0].1, vec![3, 2, 1, 1]);
        assert_eq!(bi[1].1, vec![2, 1, 1]);
        // Direction 1 (reverse) final state is Y[t=0, d=1] = flat index (0*2+1)*1 = 1.
        assert_eq!(bi[1].0[1], bi[0].0[1]);
    }

    #[test]
    fn lstm_zero_weights_stay_zero_and_gru_halves_hidden() {
        let l = lstm_f32(
            &[0.0f32; 2],
            &[2, 1, 1],
            &[0.0f32; 4],
            &[1, 4, 1],
            &[0.0f32; 4],
            &[1, 4, 1],
            None,
            None,
            None,
            None,
            Some(1),
            "forward",
            None,
        )
        .unwrap();
        assert_eq!(l.len(), 3);
        assert_eq!(l[0].1, vec![2, 1, 1, 1]);
        assert_eq!(l[1].1, vec![1, 1, 1]);
        assert!(l.iter().flat_map(|(v, _)| v.iter()).all(|&v| v == 0.0));
        // GRU with zero weights/input: z = 0.5, ht = 0 -> h_t = 0.5 * h_{t-1}, after 2 steps 1.0 -> 0.25.
        let g = gru_f32(
            &[0.0f32; 2],
            &[2, 1, 1],
            &[0.0f32; 3],
            &[1, 3, 1],
            &[0.0f32; 3],
            &[1, 3, 1],
            None,
            Some(&[1.0f32]),
            Some(1),
            "forward",
            None,
            true,
        )
        .unwrap();
        assert!((f64::from(g[1].0[0]) - 0.25).abs() < 1e-6, "{:?}", g[1].0);
    }

    #[test]
    fn review_clip_bounds_cell_before_final_tanh_but_not_y_c() {
        // Zero weights/biases, C0 = 4, clip = 0.5: gates i=f=0.5, c'=0, o=0.5 -> C1 = 2 (unclipped in Y_c),
        // Y_h = 0.5 * tanh(clip(2, 0.5)) = 0.5 * tanh(0.5).
        let out = lstm_f32(
            &[0.0f32],
            &[1, 1, 1],
            &[0.0f32; 4],
            &[1, 4, 1],
            &[0.0f32; 4],
            &[1, 4, 1],
            None,
            None,
            Some(&[4.0f32]),
            None,
            Some(1),
            "forward",
            Some(0.5),
        )
        .unwrap();
        let want_h = 0.5 * 0.5f64.tanh();
        assert!(
            (f64::from(out[0].0[0]) - want_h).abs() < 1e-6,
            "{:?}",
            out[0].0
        );
        assert!(
            (f64::from(out[1].0[0]) - want_h).abs() < 1e-6,
            "{:?}",
            out[1].0
        );
        assert!(
            (f64::from(out[2].0[0]) - 2.0).abs() < 1e-6,
            "Y_c must stay unclipped: {:?}",
            out[2].0
        );
    }

    fn rec_bits_eq(a: &RecOut, b: &RecOut) {
        assert_eq!(a.len(), b.len());
        for ((va, sa), (vb, sb)) in a.iter().zip(b.iter()) {
            assert_eq!(sa, sb);
            assert_eq!(va.len(), vb.len());
            for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "mismatch at {i}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn recurrent_full_output_matches_baseline_bitwise_and_demand_parts() {
        let mut st = 42u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 33) as f32) / 2147483648.0) * 2.0 - 1.0
        };
        for dir in ["forward", "reverse", "bidirectional"] {
            for s in [1usize, 7, 19] {
                let (b, input, hd, nd) = (
                    3usize,
                    5usize,
                    4usize,
                    if dir == "bidirectional" { 2 } else { 1 },
                );
                let x: Vec<f32> = (0..s * b * input).map(|_| rnd()).collect();
                let h0: Vec<f32> = (0..nd * b * hd).map(|_| rnd()).collect();
                let c0: Vec<f32> = (0..nd * b * hd).map(|_| rnd()).collect();
                for clip in [None, Some(0.5)] {
                    // RNN
                    let w: Vec<f32> = (0..nd * hd * input).map(|_| rnd()).collect();
                    let r: Vec<f32> = (0..nd * hd * hd).map(|_| rnd()).collect();
                    let bias: Vec<f32> = (0..nd * 2 * hd).map(|_| rnd()).collect();
                    let a = rnn_f32(
                        &x,
                        &[s, b, input],
                        &w,
                        &[nd, hd, input],
                        &r,
                        &[nd, hd, hd],
                        Some(&bias),
                        Some(&h0),
                        Some(hd),
                        dir,
                        clip,
                    )
                    .unwrap();
                    let e = baseline_ref::rnn_f32_ref(
                        &x,
                        &[s, b, input],
                        &w,
                        &[nd, hd, input],
                        &r,
                        &[nd, hd, hd],
                        Some(&bias),
                        Some(&h0),
                        Some(hd),
                        dir,
                        clip,
                    )
                    .unwrap();
                    rec_bits_eq(&a, &e);
                    // GRU both lbr values
                    for lbr in [false, true] {
                        let wg: Vec<f32> = (0..nd * 3 * hd * input).map(|_| rnd()).collect();
                        let rg: Vec<f32> = (0..nd * 3 * hd * hd).map(|_| rnd()).collect();
                        let bg: Vec<f32> = (0..nd * 6 * hd).map(|_| rnd()).collect();
                        let ag = gru_f32(
                            &x,
                            &[s, b, input],
                            &wg,
                            &[nd, 3 * hd, input],
                            &rg,
                            &[nd, 3 * hd, hd],
                            Some(&bg),
                            Some(&h0),
                            Some(hd),
                            dir,
                            clip,
                            lbr,
                        )
                        .unwrap();
                        let eg = baseline_ref::gru_f32_ref(
                            &x,
                            &[s, b, input],
                            &wg,
                            &[nd, 3 * hd, input],
                            &rg,
                            &[nd, 3 * hd, hd],
                            Some(&bg),
                            Some(&h0),
                            Some(hd),
                            dir,
                            clip,
                            lbr,
                        )
                        .unwrap();
                        rec_bits_eq(&ag, &eg);
                        let pd = gru_f32_demand(
                            &x,
                            &[s, b, input],
                            &wg,
                            &[nd, 3 * hd, input],
                            &rg,
                            &[nd, 3 * hd, hd],
                            Some(&bg),
                            Some(&h0),
                            Some(hd),
                            dir,
                            clip,
                            lbr,
                            RecurrentDemand {
                                sequence: false,
                                final_hidden: true,
                                final_cell: false,
                            },
                        )
                        .unwrap();
                        assert!(pd.sequence.is_none() && pd.final_cell.is_none());
                        assert_eq!(pd.final_hidden.unwrap(), ag[1]);
                    }
                    // LSTM with peepholes, initial c and without biases/p
                    let wl: Vec<f32> = (0..nd * 4 * hd * input).map(|_| rnd()).collect();
                    let rl: Vec<f32> = (0..nd * 4 * hd * hd).map(|_| rnd()).collect();
                    let bl: Vec<f32> = (0..nd * 8 * hd).map(|_| rnd()).collect();
                    let pv: Vec<f32> = (0..nd * 3 * hd).map(|_| rnd()).collect();
                    for use_b in [true, false] {
                        let bref = if use_b { Some(bl.as_slice()) } else { None };
                        let p_ref = if use_b { Some(pv.as_slice()) } else { None };
                        let al = lstm_f32(
                            &x,
                            &[s, b, input],
                            &wl,
                            &[nd, 4 * hd, input],
                            &rl,
                            &[nd, 4 * hd, hd],
                            bref,
                            Some(&h0),
                            Some(&c0),
                            p_ref,
                            Some(hd),
                            dir,
                            clip,
                        )
                        .unwrap();
                        let el = baseline_ref::lstm_f32_ref(
                            &x,
                            &[s, b, input],
                            &wl,
                            &[nd, 4 * hd, input],
                            &rl,
                            &[nd, 4 * hd, hd],
                            bref,
                            Some(&h0),
                            Some(&c0),
                            p_ref,
                            Some(hd),
                            dir,
                            clip,
                        )
                        .unwrap();
                        rec_bits_eq(&al, &el);
                        // Cell-only demand: Y_h still required internally for recurrence but omitted from outputs.
                        let pc = lstm_f32_demand(
                            &x,
                            &[s, b, input],
                            &wl,
                            &[nd, 4 * hd, input],
                            &rl,
                            &[nd, 4 * hd, hd],
                            bref,
                            Some(&h0),
                            Some(&c0),
                            p_ref,
                            Some(hd),
                            dir,
                            clip,
                            RecurrentDemand {
                                sequence: false,
                                final_hidden: false,
                                final_cell: true,
                            },
                        )
                        .unwrap();
                        assert!(pc.sequence.is_none() && pc.final_hidden.is_none());
                        assert_eq!(pc.final_cell.unwrap(), al[2]);
                    }
                    // Wrong initial state length refusal parity
                    let bad_h = vec![0.0f32; nd * b * hd - 1];
                    assert_eq!(
                        rnn_f32(
                            &x,
                            &[s, b, input],
                            &w,
                            &[nd, hd, input],
                            &r,
                            &[nd, hd, hd],
                            None,
                            Some(&bad_h),
                            Some(hd),
                            dir,
                            clip
                        )
                        .unwrap_err(),
                        baseline_ref::rnn_f32_ref(
                            &x,
                            &[s, b, input],
                            &w,
                            &[nd, hd, input],
                            &r,
                            &[nd, hd, hd],
                            None,
                            Some(&bad_h),
                            Some(hd),
                            dir,
                            clip
                        )
                        .unwrap_err()
                    );
                }
            }
        }
    }
}
