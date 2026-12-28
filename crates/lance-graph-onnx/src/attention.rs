//! `RotaryEmbedding` (opset 23) and scaled-dot-product `Attention` (opset 23),
//! composing `nn::matmul_f32` and `bounded::softmax_axis_f32`. Layouts per ONNX
//! spec: 4-D inputs are `[batch, num_heads, sequence, head_size]`; 3-D inputs
//! are `[batch, sequence, hidden]` reshaped and transposed to 4-D.

use ndarray::{Array2, Array3, Axis};

use crate::{bounded, nn, Refusal};

/// `RotaryEmbedding` returning `(flat_values, same_shape_as_x)`.
/// `x_shape` is 3-D `[B, S, hidden]` (`num_heads` attr required) or 4-D
/// `[B, H, S, head_size]`. `cos`/`sin` are flat caches of shape
/// `[max_pos, half]` when `position_ids` (`[B, S]`) is given, else
/// `[B_cache, S, half]` (`B_cache` equal to `B` or 1, or `[S, half]`).
#[allow(clippy::too_many_arguments)]
pub fn rope_f32(
    x: &[f32],
    x_shape: &[usize],
    cos: &[f32],
    sin: &[f32],
    pos_ids: Option<&[i64]>,
    interleaved: bool,
    rotary_embedding_dim: usize,
    num_heads_attr: Option<i64>,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    if x.len() != x_shape.iter().product::<usize>() || (x_shape.len() != 3 && x_shape.len() != 4) {
        return Err(Refusal::Rank {
            what: "RotaryEmbedding X",
            expected: 4,
            got: x_shape.len(),
        });
    }
    let (b, h_heads, s, d) = if x_shape.len() == 3 {
        let nh = num_heads_attr
            .filter(|&n| n > 0)
            .ok_or(Refusal::ZeroParameter("num_heads"))?;
        let nh = nh as usize;
        let hidden = x_shape[2];
        if !hidden.is_multiple_of(nh) {
            return Err(Refusal::InnerDimension {
                lhs: hidden,
                rhs: nh,
            });
        }
        (x_shape[0], nh, x_shape[1], hidden / nh)
    } else {
        if let Some(nh) = num_heads_attr {
            if nh != 0 && nh as usize != x_shape[1] {
                return Err(Refusal::InnerDimension {
                    lhs: x_shape[1],
                    rhs: nh.max(0) as usize,
                });
            }
        }
        (x_shape[0], x_shape[1], x_shape[2], x_shape[3])
    };
    let rot = if rotary_embedding_dim == 0 {
        d
    } else {
        rotary_embedding_dim
    };
    if rot == 0 || rot > d || !rot.is_multiple_of(2) {
        return Err(Refusal::ZeroParameter("rotary_embedding_dim"));
    }
    let half = rot / 2;
    if cos.len() != sin.len() || half == 0 {
        return Err(Refusal::Length {
            what: "sin_cache vs cos_cache",
            expected: cos.len(),
            got: sin.len(),
        });
    }
    if let Some(p) = pos_ids {
        if p.len() != b * s || cos.len() < half || !cos.len().is_multiple_of(half) {
            return Err(Refusal::Length {
                what: "position_ids or cache",
                expected: b * s,
                got: p.len(),
            });
        }
    } else if cos.len() != b * s * half && cos.len() != s * half {
        return Err(Refusal::Length {
            what: "3-D cos_cache",
            expected: b * s * half,
            got: cos.len(),
        });
    }

    let xv = |bb: usize, hh: usize, ss: usize, dd: usize| -> f32 {
        if x_shape.len() == 3 {
            x[(bb * s + ss) * (h_heads * d) + hh * d + dd]
        } else {
            x[((bb * h_heads + hh) * s + ss) * d + dd]
        }
    };
    let mut out = vec![0.0f32; x.len()];
    for bb in 0..b {
        for ss in 0..s {
            let crow_base = if let Some(p) = pos_ids {
                let pid = p[bb * s + ss];
                if pid < 0 || (pid as usize).saturating_mul(half) + half > cos.len() {
                    return Err(Refusal::AxisOutOfRange {
                        axis: pid,
                        rank: cos.len() / half,
                    });
                }
                (pid as usize) * half
            } else if cos.len() == s * half {
                ss * half
            } else {
                (bb * s + ss) * half
            };
            for hh in 0..h_heads {
                for k in 0..half {
                    let (i1, i2, o1, o2) = if interleaved {
                        (2 * k, 2 * k + 1, 2 * k, 2 * k + 1)
                    } else {
                        (k, k + half, k, k + half)
                    };
                    let x1 = f64::from(xv(bb, hh, ss, i1));
                    let x2 = f64::from(xv(bb, hh, ss, i2));
                    let cv = f64::from(cos[crow_base + k]);
                    let sv = f64::from(sin[crow_base + k]);
                    let set_idx = |dd: usize| -> usize {
                        if x_shape.len() == 3 {
                            (bb * s + ss) * (h_heads * d) + hh * d + dd
                        } else {
                            ((bb * h_heads + hh) * s + ss) * d + dd
                        }
                    };
                    out[set_idx(o1)] = (cv * x1 - sv * x2) as f32;
                    out[set_idx(o2)] = (sv * x1 + cv * x2) as f32;
                }
                for dd in rot..d {
                    let v = xv(bb, hh, ss, dd);
                    let idx = if x_shape.len() == 3 {
                        (bb * s + ss) * (h_heads * d) + hh * d + dd
                    } else {
                        ((bb * h_heads + hh) * s + ss) * d + dd
                    };
                    out[idx] = v;
                }
            }
        }
    }
    Ok((out, x_shape.to_vec()))
}

pub enum MaskData<'a> {
    Float(&'a [f32]),
    Bool(&'a [bool]),
}

pub struct AttnMask<'a> {
    pub data: MaskData<'a>,
    pub shape: &'a [usize],
}

/// Scaled dot-product attention without KV cache (`is_causal` uses offset 0:
/// query `i` attends key `j` iff `j <= i`). Q/K/V in original 3-D or 4-D layout.
#[allow(clippy::too_many_arguments)]
pub fn attention_f32(
    q: &[f32],
    q_shape: &[usize],
    k: &[f32],
    k_shape: &[usize],
    v: &[f32],
    v_shape: &[usize],
    q_num_heads: Option<i64>,
    kv_num_heads: Option<i64>,
    scale: Option<f32>,
    is_causal: bool,
    mask: Option<AttnMask<'_>>,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    if q_shape.len() != k_shape.len()
        || q_shape.len() != v_shape.len()
        || (q_shape.len() != 3 && q_shape.len() != 4)
    {
        return Err(Refusal::Rank {
            what: "Attention Q/K/V",
            expected: 4,
            got: q_shape.len(),
        });
    }
    let rank4 = q_shape.len() == 4;
    let (b, hq, sq, dq) = if rank4 {
        (q_shape[0], q_shape[1], q_shape[2], q_shape[3])
    } else {
        let nh = q_num_heads
            .filter(|&n| n > 0)
            .ok_or(Refusal::ZeroParameter("q_num_heads"))? as usize;
        if !q_shape[2].is_multiple_of(nh) {
            return Err(Refusal::InnerDimension {
                lhs: q_shape[2],
                rhs: nh,
            });
        }
        (q_shape[0], nh, q_shape[1], q_shape[2] / nh)
    };
    let (kb, hkv, skv, dk) = if rank4 {
        (k_shape[0], k_shape[1], k_shape[2], k_shape[3])
    } else {
        let nh = kv_num_heads
            .filter(|&n| n > 0)
            .ok_or(Refusal::ZeroParameter("kv_num_heads"))? as usize;
        if !k_shape[2].is_multiple_of(nh) {
            return Err(Refusal::InnerDimension {
                lhs: k_shape[2],
                rhs: nh,
            });
        }
        (k_shape[0], nh, k_shape[1], k_shape[2] / nh)
    };
    let (vb, vhkv, vkv, dv) = if rank4 {
        (v_shape[0], v_shape[1], v_shape[2], v_shape[3])
    } else {
        let nh = kv_num_heads
            .filter(|&n| n > 0)
            .ok_or(Refusal::ZeroParameter("kv_num_heads"))? as usize;
        if !v_shape[2].is_multiple_of(nh) {
            return Err(Refusal::InnerDimension {
                lhs: v_shape[2],
                rhs: nh,
            });
        }
        (v_shape[0], nh, v_shape[1], v_shape[2] / nh)
    };
    if kb != b
        || vb != b
        || vhkv != hkv
        || vkv != skv
        || dq != dk
        || hkv == 0
        || !hq.is_multiple_of(hkv)
    {
        return Err(Refusal::InnerDimension { lhs: hq, rhs: hkv });
    }
    if k.len() != kb * hkv * skv * dk
        || q.len() != b * hq * sq * dq
        || v.len() != b * vhkv * vkv * dv
    {
        return Err(Refusal::Length {
            what: "Attention input buffer",
            expected: b * hq * sq * dq,
            got: q.len(),
        });
    }
    if q_shape.len() == 4
        && (q_num_heads.is_some_and(|n| n != 0 && n as usize != hq)
            || kv_num_heads.is_some_and(|n| n != 0 && n as usize != hkv))
    {
        return Err(Refusal::InnerDimension { lhs: hq, rhs: hkv });
    }
    if let Some(s) = scale {
        if !s.is_finite() || s <= 0.0 {
            return Err(Refusal::ZeroParameter("scale"));
        }
    }

    let to_bhsd = |src: &[f32], h0: usize, len1: usize, d0: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; b * h0 * len1 * d0];
        for bb in 0..b {
            for ss in 0..len1 {
                for hh in 0..h0 {
                    for dd in 0..d0 {
                        let src_i = if rank4 {
                            ((bb * h0 + hh) * len1 + ss) * d0 + dd
                        } else {
                            (bb * len1 + ss) * (h0 * d0) + hh * d0 + dd
                        };
                        out[((bb * h0 + hh) * len1 + ss) * d0 + dd] = src[src_i];
                    }
                }
            }
        }
        out
    };
    let qb = to_bhsd(q, hq, sq, dq);
    let kb_v = to_bhsd(k, hkv, skv, dk);
    let vb_v = to_bhsd(v, hkv, skv, dv);

    let group = hq / hkv;
    let pairs = b * hq;
    let mut q_arr = Array3::<f32>::zeros((pairs, sq, dq));
    let mut kt_arr = Array3::<f32>::zeros((pairs, dk, skv));
    let mut v_arr = Array3::<f32>::zeros((pairs, skv, dv));
    for bb in 0..b {
        for hh in 0..hq {
            let p = bb * hq + hh;
            let kh = hh / group;
            for i in 0..sq {
                for d in 0..dq {
                    q_arr[[p, i, d]] = qb[((bb * hq + hh) * sq + i) * dq + d];
                }
            }
            for j in 0..skv {
                for d in 0..dk {
                    kt_arr[[p, d, j]] = kb_v[((bb * hkv + kh) * skv + j) * dk + d];
                }
                for d in 0..dv {
                    v_arr[[p, j, d]] = vb_v[((bb * hkv + kh) * skv + j) * dv + d];
                }
            }
        }
    }
    let mut scores = Array3::<f32>::zeros((pairs, sq, skv));
    nn::matmul_f32(q_arr.view(), kt_arr.view(), scores.view_mut());
    let sc = scale.unwrap_or_else(|| 1.0 / (dq as f32).sqrt());

    let rows = pairs * sq;
    let mut flat_scores: Vec<f32> = scores.iter().copied().collect();
    for v in &mut flat_scores {
        *v *= sc;
    }
    if let Some(m) = &mask {
        if m.shape.is_empty() || m.shape.len() > 4 {
            return Err(Refusal::Rank {
                what: "attn_mask",
                expected: 4,
                got: m.shape.len(),
            });
        }
        let mut ms_aligned = [1usize; 4];
        let off = 4 - m.shape.len();
        ms_aligned[off..].copy_from_slice(m.shape);
        for d in 0..4 {
            let target = [b, hq, sq, skv][d];
            if ms_aligned[d] != 1 && ms_aligned[d] != target {
                return Err(Refusal::Broadcast {
                    lhs: m.shape.to_vec(),
                    rhs: vec![b, hq, sq, skv],
                });
            }
        }
        let mut mstr = [1usize; 4];
        for d in (0..3).rev() {
            mstr[d] = mstr[d + 1] * ms_aligned[d + 1];
        }
        let mlen = m.shape.iter().product::<usize>();
        for bb in 0..b {
            for hh in 0..hq {
                for ii in 0..sq {
                    for jj in 0..skv {
                        let mc = [
                            if ms_aligned[0] == 1 { 0 } else { bb },
                            if ms_aligned[1] == 1 { 0 } else { hh },
                            if ms_aligned[2] == 1 { 0 } else { ii },
                            if ms_aligned[3] == 1 { 0 } else { jj },
                        ];
                        let mi =
                            mc[0] * mstr[0] + mc[1] * mstr[1] + mc[2] * mstr[2] + mc[3] * mstr[3];
                        let idx = (((bb * hq + hh) * sq + ii) * skv) + jj;
                        match &m.data {
                            MaskData::Float(fm) => {
                                if mi >= mlen || mi >= fm.len() {
                                    return Err(Refusal::Length {
                                        what: "attn_mask buffer",
                                        expected: mlen,
                                        got: fm.len(),
                                    });
                                }
                                flat_scores[idx] += fm[mi];
                            }
                            MaskData::Bool(bm) => {
                                if mi >= bm.len() {
                                    return Err(Refusal::Length {
                                        what: "bool mask buffer",
                                        expected: mlen,
                                        got: bm.len(),
                                    });
                                }
                                if !bm[mi] {
                                    flat_scores[idx] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if is_causal {
        for bb in 0..b {
            for hh in 0..hq {
                for ii in 0..sq {
                    for jj in (ii + 1)..skv {
                        flat_scores[((bb * hq + hh) * sq + ii) * skv + jj] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    let mut all_masked = vec![false; rows];
    for (r, row_flag) in all_masked.iter_mut().enumerate() {
        if (0..skv).all(|j| flat_scores[r * skv + j] == f32::NEG_INFINITY) {
            *row_flag = true;
            for slot in &mut flat_scores[r * skv..(r + 1) * skv] {
                *slot = 0.0;
            }
        }
    }
    let s2 =
        Array2::from_shape_vec((rows, skv), flat_scores).map_err(|_| Refusal::EmptyReduction)?;
    let mut probs = Array2::<f32>::zeros((rows, skv));
    bounded::softmax_axis_f32(s2.view(), probs.view_mut(), Axis(1));
    for (r, &am) in all_masked.iter().enumerate() {
        if am {
            for j in 0..skv {
                probs[[r, j]] = 0.0;
            }
        }
    }

    let p3 = probs
        .into_shape_with_order((pairs, sq, skv))
        .map_err(|_| Refusal::EmptyReduction)?;
    let mut y3 = Array3::<f32>::zeros((pairs, sq, dv));
    nn::matmul_f32(p3.view(), v_arr.view(), y3.view_mut());
    if rank4 {
        Ok((y3.iter().copied().collect(), vec![b, hq, sq, dv]))
    } else {
        let mut y3d = vec![0.0f32; b * sq * hq * dv];
        for bb in 0..b {
            for ii in 0..sq {
                for hh in 0..hq {
                    for dd in 0..dv {
                        let dst = (bb * sq + ii) * (hq * dv) + hh * dv + dd;
                        y3d[dst] = y3[[bb * hq + hh, ii, dd]];
                    }
                }
            }
        }
        Ok((y3d, vec![b, sq, hq * dv]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_known_quarter_turn_modes_and_partial() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let c = [0.0f32, 0.0];
        let s = [1.0f32, 1.0];
        let (y, sh) = rope_f32(&x, &[1, 1, 1, 4], &c, &s, None, false, 0, None).unwrap();
        assert_eq!(sh, vec![1, 1, 1, 4]);
        for (a, b) in y.iter().zip([-3.0, -4.0, 1.0, 2.0]) {
            assert!((a - b).abs() < 1e-5);
        }
        let (yi, _) = rope_f32(&x, &[1, 1, 1, 4], &c, &s, None, true, 0, None).unwrap();
        for (a, b) in yi.iter().zip([-2.0, 1.0, -4.0, 3.0]) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn attention_uniform_scores_average_v_and_causal_and_gqa() {
        let q = [0.0f32, 0.0];
        let v = [2.0f32, 6.0];
        let (y, sh) = attention_f32(
            &q,
            &[1, 1, 2, 1],
            &q,
            &[1, 1, 2, 1],
            &v,
            &[1, 1, 2, 1],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(sh, vec![1, 1, 2, 1]);
        assert!((y[0] - 4.0).abs() < 1e-6 && (y[1] - 4.0).abs() < 1e-6);
        let (yc, _) = attention_f32(
            &q,
            &[1, 1, 2, 1],
            &q,
            &[1, 1, 2, 1],
            &v,
            &[1, 1, 2, 1],
            None,
            None,
            None,
            true,
            None,
        )
        .unwrap();
        assert!((yc[0] - 2.0).abs() < 1e-6 && (yc[1] - 4.0).abs() < 1e-6);
        let q3 = [0.0f32; 8];
        let k3 = [0.0f32; 4];
        let v3 = [1.0f32, 3.0, 5.0, 7.0];
        let (y3, sh3) = attention_f32(
            &q3,
            &[1, 2, 4],
            &k3,
            &[1, 2, 2],
            &v3,
            &[1, 2, 2],
            Some(2),
            Some(1),
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(sh3, vec![1, 2, 4]);
        assert!(y3
            .iter()
            .all(|&v| (v - 3.0).abs() < 1e-5 || (v - 5.0).abs() < 1e-5));
    }
}
