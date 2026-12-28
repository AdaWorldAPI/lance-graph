//! `RNN`, `GRU` and `LSTM` (opset 14) with default activations and layout 0.
//! Gate preactivations are linear maps through `nn::matmul_f32` (f64 dot
//! products narrowed once to f32); peephole terms, bias sums, `clip` and
//! activations are evaluated per element in f64 and narrowed once to f32.

use ndarray::{Array3, ArrayView3};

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

fn h0_init(h0: Option<&[f32]>, nd: usize, b: usize, hd: usize) -> Result<Vec<Vec<f32>>, Refusal> {
    if let Some(v) = h0 {
        check_len("initial_h", v.len(), nd * b * hd)?;
        Ok((0..nd)
            .map(|d| v[d * b * hd..(d + 1) * b * hd].to_vec())
            .collect())
    } else {
        Ok(vec![vec![0.0f32; b * hd]; nd])
    }
}

fn write_step(y: &mut [f32], nd: usize, b: usize, hd: usize, t: usize, d: usize, h: &[f32]) {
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
                        let rec = f64::from(hw[[0, bb, 2 * hd + k]]) + f64::from(rb[2 * hd + k]);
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
                let rhp: Vec<f32> = rgate.iter().zip(&hs[d]).map(|(&a, &c)| a * c).collect();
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
                    let ph_f = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + 2 * hd + k]) * c_prev);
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
                    let ph_o = p.map_or(0.0, |pv| f64::from(pv[d * 3 * hd + hd + k]) * cnew);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
