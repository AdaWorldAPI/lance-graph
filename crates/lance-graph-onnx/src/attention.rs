//! `RotaryEmbedding` (opset 23) and scaled-dot-product `Attention` (opset 23),
//! composing `ndarray::simd::gemm_f32_wide`, `nn::matmul_f32` and `bounded::softmax_axis_f32`. Layouts per ONNX
//! spec: 4-D inputs are `[batch, num_heads, sequence, head_size]`; 3-D inputs
//! are `[batch, sequence, hidden]` reshaped and transposed to 4-D.

use ndarray::{ArrayView2, ArrayView3, ArrayViewMut2, ArrayViewMut3, Axis};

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

    // Validate the mask once (same refusals as the unshared reference), then
    // pack K^T and V once per PHYSICAL KV head and reuse across its G query
    // heads. All auxiliary buffers depend on physical head dims and Sq/Skv,
    // never on the replication factor G = Hq / Hkv.
    let mut ms_aligned = [1usize; 4];
    let mut mstr = [1usize; 4];
    if let Some(m) = &mask {
        if m.shape.is_empty() || m.shape.len() > 4 {
            return Err(Refusal::Rank {
                what: "attn_mask",
                expected: 4,
                got: m.shape.len(),
            });
        }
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
        for d in (0..3).rev() {
            mstr[d] = mstr[d + 1] * ms_aligned[d + 1];
        }
        let mlen = m.shape.iter().product::<usize>();
        match &m.data {
            MaskData::Float(fm) if mlen > fm.len() => {
                return Err(Refusal::Length {
                    what: "attn_mask buffer",
                    expected: mlen,
                    got: fm.len(),
                });
            }
            MaskData::Bool(bm) if mlen > bm.len() => {
                return Err(Refusal::Length {
                    what: "bool mask buffer",
                    expected: mlen,
                    got: bm.len(),
                });
            }
            _ => {}
        }
    }

    let group = hq / hkv;
    let sc = scale.unwrap_or_else(|| 1.0 / (dq as f32).sqrt());
    let checked_area = |a: usize, c: usize| -> Result<usize, Refusal> {
        a.checked_mul(c).ok_or(Refusal::Window {
            extent: usize::MAX,
            padded: 0,
            what: "Attention dimension overflow",
        })
    };
    let q_len = checked_area(sq, dq)?;
    let kt_len = checked_area(dk, skv)?;
    let v_len = checked_area(skv, dv)?;
    let s_len = checked_area(sq, skv)?;
    let y_tile_len = checked_area(sq, dv)?;
    let out_len = checked_area(b, checked_area(hq, checked_area(sq, dv)?)?)?;
    if b == 0 || hq == 0 {
        // No query head will run: skip ALL per-head scratch allocations,
        // matching the baseline's inner per-head buffers on an empty batch.
        let y = vec![0.0f32; out_len];
        return if rank4 {
            Ok((y, vec![b, hq, sq, dv]))
        } else {
            Ok((y, vec![b, sq, hq * dv]))
        };
    }
    let mut q_buf = vec![0.0f32; q_len];
    let mut kt_buf = vec![0.0f32; kt_len];
    let mut v_buf = vec![0.0f32; v_len];
    let mut scores_buf = vec![0.0f32; s_len];
    let mut probs_buf = vec![0.0f32; s_len];
    let mut y_buf = vec![0.0f32; y_tile_len];
    let mut all_masked = vec![false; sq];
    let mut y = vec![0.0f32; out_len];

    for bb in 0..b {
        for kh in 0..hkv {
            // Pack physical K^T (dk x skv) and V (skv x dv) once per KV head.
            for j in 0..skv {
                for d in 0..dk {
                    let src = if rank4 {
                        ((bb * hkv + kh) * skv + j) * dk + d
                    } else {
                        (bb * skv + j) * (hkv * dk) + kh * dk + d
                    };
                    kt_buf[d * skv + j] = k[src];
                }
                for d in 0..dv {
                    let src = if rank4 {
                        ((bb * hkv + kh) * skv + j) * dv + d
                    } else {
                        (bb * skv + j) * (hkv * dv) + kh * dv + d
                    };
                    v_buf[j * dv + d] = v[src];
                }
            }
            let kt2 = ArrayView2::from_shape((dk, skv), kt_buf.as_slice())
                .map_err(|_| Refusal::EmptyReduction)?;
            let v3 = ArrayView3::from_shape((1, skv, dv), v_buf.as_slice())
                .map_err(|_| Refusal::EmptyReduction)?;

            for g in 0..group {
                let hh = kh * group + g;
                for i in 0..sq {
                    for d in 0..dq {
                        let src = if rank4 {
                            ((bb * hq + hh) * sq + i) * dq + d
                        } else {
                            (bb * sq + i) * (hq * dq) + hh * dq + d
                        };
                        q_buf[i * dq + d] = q[src];
                    }
                }
                let q2 = ArrayView2::from_shape((sq, dq), q_buf.as_slice())
                    .map_err(|_| Refusal::EmptyReduction)?;
                // Scaled in f64 and narrowed once: `Q K^T` alone may exceed f32.
                let s2 = ArrayViewMut2::from_shape((sq, skv), scores_buf.as_mut_slice())
                    .map_err(|_| Refusal::EmptyReduction)?;
                ndarray::simd::gemm_f32_wide(sc, q2, kt2, 0.0, None, s2);
                if let Some(m) = &mask {
                    for ii in 0..sq {
                        for jj in 0..skv {
                            let mc = [
                                if ms_aligned[0] == 1 { 0 } else { bb },
                                if ms_aligned[1] == 1 { 0 } else { hh },
                                if ms_aligned[2] == 1 { 0 } else { ii },
                                if ms_aligned[3] == 1 { 0 } else { jj },
                            ];
                            let mi = mc[0] * mstr[0]
                                + mc[1] * mstr[1]
                                + mc[2] * mstr[2]
                                + mc[3] * mstr[3];
                            match &m.data {
                                MaskData::Float(fm) => scores_buf[ii * skv + jj] += fm[mi],
                                MaskData::Bool(bm) => {
                                    if !bm[mi] {
                                        scores_buf[ii * skv + jj] = f32::NEG_INFINITY;
                                    }
                                }
                            }
                        }
                    }
                }
                if is_causal {
                    for ii in 0..sq {
                        for jj in (ii + 1)..skv {
                            scores_buf[ii * skv + jj] = f32::NEG_INFINITY;
                        }
                    }
                }
                for ii in 0..sq {
                    let row = &scores_buf[ii * skv..(ii + 1) * skv];
                    let am = (0..skv).all(|j| row[j] == f32::NEG_INFINITY);
                    all_masked[ii] = am;
                    if am {
                        for slot in &mut scores_buf[ii * skv..(ii + 1) * skv] {
                            *slot = 0.0;
                        }
                    }
                }
                probs_buf.fill(0.0);
                {
                    let s2 = ArrayView2::from_shape((sq, skv), scores_buf.as_slice())
                        .map_err(|_| Refusal::EmptyReduction)?;
                    let mut p2 = ArrayViewMut2::from_shape((sq, skv), probs_buf.as_mut_slice())
                        .map_err(|_| Refusal::EmptyReduction)?;
                    bounded::softmax_axis_f32(s2, p2.view_mut(), Axis(1));
                }
                for (ii, &am) in all_masked.iter().enumerate() {
                    if am {
                        for j in 0..skv {
                            probs_buf[ii * skv + j] = 0.0;
                        }
                    }
                }
                {
                    let p3 = ArrayView3::from_shape((1, sq, skv), probs_buf.as_slice())
                        .map_err(|_| Refusal::EmptyReduction)?;
                    let mut y3 = ArrayViewMut3::from_shape((1, sq, dv), y_buf.as_mut_slice())
                        .map_err(|_| Refusal::EmptyReduction)?;
                    nn::matmul_f32(p3, v3.view(), y3.view_mut());
                }
                if rank4 {
                    let off = (bb * hq + hh) * sq * dv;
                    y[off..off + sq * dv].copy_from_slice(&y_buf);
                } else {
                    for ii in 0..sq {
                        let dst = (bb * sq + ii) * (hq * dv) + hh * dv;
                        y[dst..dst + dv].copy_from_slice(&y_buf[ii * dv..(ii + 1) * dv]);
                    }
                }
            }
        }
    }
    if rank4 {
        Ok((y, vec![b, hq, sq, dv]))
    } else {
        Ok((y, vec![b, sq, hq * dv]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};

    #[allow(clippy::too_many_arguments)]
    fn attention_f32_ref(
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
        let sc = scale.unwrap_or_else(|| 1.0 / (dq as f32).sqrt());
        for (p, out) in scores.outer_iter_mut().enumerate() {
            let (q, kt) = (q_arr.index_axis(Axis(0), p), kt_arr.index_axis(Axis(0), p));
            ndarray::simd::gemm_f32_wide(sc, q, kt, 0.0, None, out);
        }

        let rows = pairs * sq;
        let mut flat_scores: Vec<f32> = scores.iter().copied().collect();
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
                            let mi = mc[0] * mstr[0]
                                + mc[1] * mstr[1]
                                + mc[2] * mstr[2]
                                + mc[3] * mstr[3];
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
        let s2 = Array2::from_shape_vec((rows, skv), flat_scores)
            .map_err(|_| Refusal::EmptyReduction)?;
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
    fn attention_scales_before_the_scores_are_narrowed() {
        // Q K^T is 1e40, no f32; times the scale it is 1e20.
        let s = [1usize, 1, 1, 1];
        let (y, _) = attention_f32(
            &[1e20],
            &s,
            &[1e20, 0.0],
            &[1, 1, 2, 1],
            &[2.0, 4.0],
            &[1, 1, 2, 1],
            None,
            None,
            Some(1e-20),
            false,
            None,
        )
        .unwrap();
        assert_eq!(y, [2.0]);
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
    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 33) as u32) & 0x00ff_ffff;
        (bits as f32 / 16777216.0) * 2.0 - 1.0
    }

    fn assert_same_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch at {i}: {x} vs {y}");
        }
    }

    #[test]
    fn attention_gqa_matches_baseline_bitwise_sweep() {
        let mut rng = 0x9e3779b97f4a7c15u64;
        let cases = [
            // (hq, hkv, sq, skv, dk, dv)
            (1, 1, 1, 1, 8, 8),
            (4, 4, 7, 7, 8, 8),
            (4, 1, 1, 7, 8, 16),
            (4, 1, 13, 5, 32, 32),
            (4, 2, 7, 11, 16, 8),
            (8, 2, 9, 9, 16, 32),
            (32, 1, 5, 17, 8, 8),
            (32, 8, 6, 13, 32, 16),
            (32, 8, 33, 31, 64, 64),
        ];
        for rank4 in [true, false] {
            for &(hq, hkv, sq, skv, dk, dv) in &cases {
                let (b, g) = (2usize, hq / hkv);
                assert_eq!(hq, hkv * g);
                let q_shape = if rank4 {
                    vec![b, hq, sq, dq_of(dk)]
                } else {
                    vec![b, sq, hq * dk]
                };
                let k_shape = if rank4 {
                    vec![b, hkv, skv, dk]
                } else {
                    vec![b, skv, hkv * dk]
                };
                let v_shape = if rank4 {
                    vec![b, hkv, skv, dv]
                } else {
                    vec![b, skv, hkv * dv]
                };
                let q: Vec<f32> = (0..q_shape.iter().product())
                    .map(|_| lcg(&mut rng))
                    .collect();
                let k: Vec<f32> = (0..k_shape.iter().product())
                    .map(|_| lcg(&mut rng))
                    .collect();
                let v: Vec<f32> = (0..v_shape.iter().product())
                    .map(|_| lcg(&mut rng))
                    .collect();
                // Per-head float and bool masks with fully masked rows and distinct
                // masks across query heads sharing the same physical KV head.
                let mut fmask = vec![0.0f32; b * hq * sq * skv];
                let mut bmask = vec![true; b * hq * sq * skv];
                for idx in 0..fmask.len() {
                    let r = rng_next(&mut rng) % 10;
                    fmask[idx] = if r == 0 {
                        f32::NEG_INFINITY
                    } else {
                        (r as f32) * -0.5
                    };
                    bmask[idx] = r != 0 && r != 3;
                }
                for bb in 0..b {
                    for hh in 0..hq {
                        // Row ii == 0 fully masked for both mask kinds.
                        let row0 = (((bb * hq + hh) * sq) * skv)..(((bb * hq + hh) * sq + 1) * skv);
                        for x in &mut fmask[row0.clone()] {
                            *x = f32::NEG_INFINITY;
                        }
                        for x in &mut bmask[row0] {
                            *x = false;
                        }
                    }
                }
                for is_causal in [false, true] {
                    for scale in [None, Some(0.37)] {
                        for mask_kind in 0..3 {
                            let mask = match mask_kind {
                                1 => Some(AttnMask {
                                    data: MaskData::Float(&fmask),
                                    shape: &[b, hq, sq, skv],
                                }),
                                2 => Some(AttnMask {
                                    data: MaskData::Bool(&bmask),
                                    shape: &[b, hq, sq, skv],
                                }),
                                _ => None,
                            };
                            let (got, gsh) = attention_f32(
                                &q,
                                &q_shape,
                                &k,
                                &k_shape,
                                &v,
                                &v_shape,
                                if rank4 { None } else { Some(hq as i64) },
                                if rank4 { None } else { Some(hkv as i64) },
                                scale,
                                is_causal,
                                mask,
                            )
                            .unwrap();
                            let mask2 = match mask_kind {
                                1 => Some(AttnMask {
                                    data: MaskData::Float(&fmask),
                                    shape: &[b, hq, sq, skv],
                                }),
                                2 => Some(AttnMask {
                                    data: MaskData::Bool(&bmask),
                                    shape: &[b, hq, sq, skv],
                                }),
                                _ => None,
                            };
                            let (exp, esh) = attention_f32_ref(
                                &q,
                                &q_shape,
                                &k,
                                &k_shape,
                                &v,
                                &v_shape,
                                if rank4 { None } else { Some(hq as i64) },
                                if rank4 { None } else { Some(hkv as i64) },
                                scale,
                                is_causal,
                                mask2,
                            )
                            .unwrap();
                            assert_eq!(gsh, esh);
                            assert_same_bits(&got, &exp);
                        }
                    }
                }
            }
        }
    }

    fn rng_next(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *s >> 32
    }

    fn dq_of(d: usize) -> usize {
        d
    }

    #[test]
    fn attention_shared_kv_head_masks_differ_across_query_heads() {
        // Two query heads share one KV head but receive opposite masks.
        let q = vec![0.0f32; 4]; // [1,2,1,2], G=2
        let k = vec![0.0f32; 4]; // [1,1,2,2]
        let v = vec![1.0f32, 2.0, 3.0, 4.0]; // V row0 avg=1.5? rows: [1,2],[3,4]
        let mask = [true, false, false, true]; // head 0 -> key0, head 1 -> key1
        let (y, sh) = attention_f32(
            &q,
            &[1, 2, 1, 2],
            &k,
            &[1, 1, 2, 2],
            &v,
            &[1, 1, 2, 2],
            None,
            None,
            None,
            false,
            Some(AttnMask {
                data: MaskData::Bool(&mask),
                shape: &[1, 2, 1, 2],
            }),
        )
        .unwrap();
        assert_eq!(sh, vec![1, 2, 1, 2]);
        assert_eq!(&y[..2], &[1.0, 2.0]);
        assert_eq!(&y[2..], &[3.0, 4.0]);
    }

    #[test]
    fn attention_context_reinterpretation_and_refusals_match_baseline() {
        // Identical flat buffers reinterpreted under different head layouts must
        // each recompute freshly and match the baseline bit-for-bit.
        let qbuf: Vec<f32> = (0..64).map(|i| (i as f32 - 31.0) * 0.05).collect();
        let kbuf = qbuf.clone();
        let vbuf: Vec<f32> = (0..64).map(|i| (i as f32 % 7.0) - 3.0).collect();
        let layouts = [
            (vec![1, 8, 2, 4], vec![1, 2, 4, 4]),
            (vec![1, 2, 8, 4], vec![1, 2, 4, 4]),
            (vec![2, 4, 2, 4], vec![2, 1, 4, 4]),
            (vec![1, 16, 1, 4], vec![1, 4, 2, 4]),
        ];
        for (qs, ks) in layouts {
            let ql: usize = qs.iter().product();
            let kl: usize = ks.iter().product();
            let vs = ks.clone();
            let (a, _) = attention_f32(
                &qbuf[..ql],
                &qs,
                &kbuf[..kl],
                &ks,
                &vbuf[..kl],
                &vs,
                None,
                None,
                None,
                false,
                None,
            )
            .unwrap();
            let (b, _) = attention_f32_ref(
                &qbuf[..ql],
                &qs,
                &kbuf[..kl],
                &ks,
                &vbuf[..kl],
                &vs,
                None,
                None,
                None,
                false,
                None,
            )
            .unwrap();
            assert_same_bits(&a, &b);
        }
        // Same row values under a changed interpretation (scale and causal mask)
        // must not reuse any value-only memoized result.
        let (plain, _) = attention_f32(
            &qbuf[..64],
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        let (scaled, _) = attention_f32(
            &qbuf[..64],
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            Some(3.5),
            true,
            None,
        )
        .unwrap();
        assert_ne!(plain, scaled);
        let fm = [0.0f32; 2];
        let bm = [true, false];
        let e1 = attention_f32(
            &qbuf,
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            Some(0.0),
            false,
            None,
        );
        assert!(e1.is_err());
        let e_new = attention_f32(
            &qbuf,
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            Some(AttnMask {
                data: MaskData::Float(&fm),
                shape: &[1, 3, 1, 1],
            }),
        )
        .unwrap_err();
        let e_ref = attention_f32_ref(
            &qbuf,
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            Some(AttnMask {
                data: MaskData::Float(&fm),
                shape: &[1, 3, 1, 1],
            }),
        )
        .unwrap_err();
        assert_eq!(e_new, e_ref);
        let b_new = attention_f32(
            &qbuf,
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            Some(AttnMask {
                data: MaskData::Bool(&bm),
                shape: &[1, 2, 1, 2],
            }),
        )
        .unwrap_err();
        let b_ref = attention_f32_ref(
            &qbuf,
            &[1, 8, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            Some(AttnMask {
                data: MaskData::Bool(&bm),
                shape: &[1, 2, 1, 2],
            }),
        )
        .unwrap_err();
        assert_eq!(b_new, b_ref);
        let r_new = attention_f32(
            &qbuf,
            &[1, 7, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap_err();
        let r_ref = attention_f32_ref(
            &qbuf,
            &[1, 7, 2, 4],
            &kbuf[..32],
            &[1, 2, 4, 4],
            &vbuf[..32],
            &[1, 2, 4, 4],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(r_new, r_ref);
    }

    #[test]
    fn attention_f32_empty_batch_skips_scratch_and_matches_reference() {
        for rank4 in [true, false] {
            let (qsh, ksh, vsh) = if rank4 {
                (vec![0, 8, 16, 64], vec![0, 1, 16, 64], vec![0, 1, 16, 64])
            } else {
                (vec![0, 16, 512], vec![0, 16, 64], vec![0, 16, 64])
            };
            let args = (
                &[][..],
                qsh.as_slice(),
                &[][..],
                ksh.as_slice(),
                &[][..],
                vsh.as_slice(),
            );
            let (q, qs, k, ks, v, vs) = args;
            let a =
                attention_f32(q, qs, k, ks, v, vs, Some(8), Some(1), None, false, None).unwrap();
            let b = attention_f32_ref(q, qs, k, ks, v, vs, Some(8), Some(1), None, false, None)
                .unwrap();
            assert_eq!(a.1, b.1);
            assert_eq!(a.0, b.0);
            assert!(a.0.is_empty());
        }
    }
}
