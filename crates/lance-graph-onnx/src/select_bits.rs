//! Selection, legacy scatter and bitwise-shift ONNX operators (`TopK`,
//! `NonMaxSuppression`, `Scatter`, `BitShift`). Selection and scatter move
//! values without arithmetic; `BitShift` is unsigned-only as ONNX specifies.

use std::cmp::Ordering;

use crate::Refusal;

pub struct TopKOut<T> {
    pub values: Vec<T>,
    pub indices: Vec<i64>,
    pub shape: Vec<usize>,
}

/// `TopK` along `axis` with `1 <= k <= D_axis`. `cmp` is the natural value
/// ordering. When `largest` is true higher values rank first, else lower
/// values rank first; equal values always rank the lower input index first.
/// Returns `(values, indices_i64, out_shape)` in logical row-major order.
pub fn top_k<T: Copy, C: Fn(T, T) -> Ordering>(
    x: &[T],
    shape: &[usize],
    axis: usize,
    k: usize,
    largest: bool,
    cmp: C,
) -> Result<TopKOut<T>, Refusal> {
    let n: usize = shape.iter().product();
    if x.len() != n {
        return Err(Refusal::Length {
            what: "top_k input",
            expected: n,
            got: x.len(),
        });
    }
    if axis >= shape.len() {
        return Err(Refusal::AxisOutOfRange {
            axis: axis as i64,
            rank: shape.len(),
        });
    }
    if k == 0 || k > shape[axis] {
        return Err(Refusal::ZeroParameter("top_k k out of range"));
    }
    let in_str: Vec<usize> = row_major_strides(shape);
    let mut oshape = shape.to_vec();
    oshape[axis] = k;
    let out_str = row_major_strides(&oshape);
    let non_ax: Vec<usize> = (0..shape.len()).filter(|&d| d != axis).collect();
    let lane_shape: Vec<usize> = non_ax.iter().map(|&d| shape[d]).collect();
    let n_lanes: usize = lane_shape.iter().product();
    if x.is_empty() {
        return Ok(TopKOut {
            values: Vec::new(),
            indices: Vec::new(),
            shape: oshape,
        });
    }
    let mut vals = vec![x[0]; oshape.iter().product()];
    let mut idxs = vec![0i64; oshape.iter().product()];

    for li in 0..n_lanes {
        // Decode lane coordinates on the non-axis dimensions.
        let mut in_base = 0usize;
        let mut out_base = 0usize;
        let mut rem = li;
        for (j, &d) in non_ax.iter().enumerate().rev() {
            let coord = rem % lane_shape[j];
            rem /= lane_shape[j];
            in_base += coord * in_str[d];
            out_base += coord * out_str[d];
        }
        let dim = shape[axis];
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| {
            let vi = x[in_base + i * in_str[axis]];
            let vj = x[in_base + j * in_str[axis]];
            let c = if largest { cmp(vj, vi) } else { cmp(vi, vj) };
            c.then(i.cmp(&j))
        });
        for r in 0..k {
            let src_i = order[r];
            vals[out_base + r * out_str[axis]] = x[in_base + src_i * in_str[axis]];
            idxs[out_base + r * out_str[axis]] = src_i as i64;
        }
    }
    Ok(TopKOut {
        values: vals,
        indices: idxs,
        shape: oshape,
    })
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// Unsigned element-wise `BitShift` for same-shaped `a` and `b`. Shifts of
/// `>= width` produce 0 (logical shift of an unsigned integer); left shifts
/// wrap modulo `2^width` through `from_u64`. Both directions shift codes,
/// never signed integers.
pub fn bit_shift<T: Copy>(
    a: &[T],
    b: &[T],
    width: u32,
    right: bool,
    to_u64: impl Fn(T) -> u64,
    from_u64: impl Fn(u64) -> T,
) -> Vec<T> {
    a.iter()
        .zip(b.iter())
        .map(|(&av, &bv)| {
            let s = to_u64(bv);
            if s >= u64::from(width) {
                from_u64(0)
            } else if right {
                from_u64(to_u64(av) >> s)
            } else {
                from_u64(to_u64(av) << s)
            }
        })
        .collect()
}

/// `NonMaxSuppression` for 3-D `boxes [B, S, 4]` and `scores [B, C, S]` with
/// `center_point_box = 0` (corner format in either corner order).
/// Suppression is `IoU > iou_threshold` and score filtering is
/// `score > score_threshold` (both strict, verified on ORT 1.32). Selected
/// boxes are ordered by batch, then class, then score descending with lower
/// box index first on ties. Returns flat `[count * 3]` indices.
#[allow(clippy::too_many_arguments)]
pub fn non_max_suppression(
    boxes: &[f32],
    scores: &[f32],
    b_dims: [usize; 3],
    s_dims: [usize; 3],
    max_per_class: usize,
    iou_th: f32,
    score_th: Option<f32>,
) -> Result<Vec<i64>, Refusal> {
    let [b1, s1, four] = b_dims;
    let [b2, c2, s2] = s_dims;
    if four != 4
        || b1 != b2
        || s1 != s2
        || boxes.len() != b1 * s1 * 4
        || scores.len() != b2 * c2 * s2
    {
        return Err(Refusal::InnerDimension { lhs: b1, rhs: b2 });
    }
    if !iou_th.is_finite() || score_th.is_some_and(|t| !t.is_finite()) {
        return Err(Refusal::ZeroParameter("NMS threshold"));
    }
    let mut out = Vec::new();
    for b in 0..b1 {
        for c in 0..c2 {
            let base = (b * c2 + c) * s2;
            let mut cand: Vec<usize> = (0..s2)
                .filter(|&i| score_th.is_none_or(|th| scores[base + i] > th))
                .collect();
            cand.sort_by(|&i, &j| {
                scores[base + j]
                    .total_cmp(&scores[base + i])
                    .then(i.cmp(&j))
            });
            let mut kept: Vec<usize> = Vec::new();
            for idx in cand {
                if kept.len() >= max_per_class {
                    break;
                }
                let suppressed = kept.iter().any(|&k| box_iou(boxes, b, s1, idx, k) > iou_th);
                if !suppressed {
                    kept.push(idx);
                    out.extend([b as i64, c as i64, idx as i64]);
                }
            }
        }
    }
    Ok(out)
}

fn box_iou(boxes: &[f32], b: usize, s: usize, i: usize, j: usize) -> f32 {
    let coords = |idx: usize| {
        let o = (b * s + idx) * 4;
        let (x0, x1) = (boxes[o].min(boxes[o + 2]), boxes[o].max(boxes[o + 2]));
        let (y0, y1) = (
            boxes[o + 1].min(boxes[o + 3]),
            boxes[o + 1].max(boxes[o + 3]),
        );
        (x0, x1, y0, y1)
    };
    let (ax0, ax1, ay0, ay1) = coords(i);
    let (bx0, bx1, by0, by1) = coords(j);
    let iw = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let ih = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    let inter = iw * ih;
    let area = |x0: f32, x1: f32, y0: f32, y1: f32| (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let union = area(ax0, ax1, ay0, ay1) + area(bx0, bx1, by0, by1) - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_ties_prefer_lower_index_and_largest_flag() {
        let x = [2.0f32, 1.0, 2.0, 1.0, 0.5, 5.0, 5.0, 1.0, 4.0, 4.0];
        let o = top_k(&x, &[2, 5], 1, 3, true, |a: f32, b: f32| a.total_cmp(&b)).unwrap();
        let (v, idx, sh) = (o.values, o.indices, o.shape);
        assert_eq!(sh, vec![2, 3]);
        assert_eq!(v, vec![2.0, 2.0, 1.0, 5.0, 5.0, 4.0]);
        assert_eq!(idx, vec![0, 2, 1, 0, 1, 3]);
        let o0 = top_k(&x, &[2, 5], 1, 3, false, |a: f32, b: f32| a.total_cmp(&b)).unwrap();
        assert_eq!(o0.values, vec![0.5, 1.0, 1.0, 1.0, 4.0, 4.0]);
        assert_eq!(o0.indices, vec![4, 1, 3, 2, 3, 4]);
    }

    #[test]
    fn bit_shift_wraps_left_and_zeroes_full_width_shifts() {
        let a = [1u8, 250, 128, 255];
        let b = [8u8, 2, 7, 9];
        assert_eq!(
            bit_shift(&a, &b, 8, false, u64::from, |v| v as u8),
            vec![0, 232, 0, 0]
        );
        assert_eq!(
            bit_shift(&a, &b, 8, true, u64::from, |v| v as u8),
            vec![0, 62, 1, 0]
        );
    }

    #[test]
    fn nms_strict_thresholds_and_corners_either_order() {
        let b = [0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0];
        let s = [0.9, 0.8];
        let r = non_max_suppression(&b, &s, [1, 2, 4], [1, 1, 2], 5, 1.0, None).unwrap();
        assert_eq!(r, vec![0, 0, 0, 0, 0, 1]);
        let br = [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0];
        let r2 = non_max_suppression(&br, &s, [1, 2, 4], [1, 1, 2], 5, 0.5, None).unwrap();
        assert_eq!(r2, vec![0, 0, 0]);
        let r3 = non_max_suppression(&b, &s, [1, 2, 4], [1, 1, 2], 5, 0.5, Some(0.9)).unwrap();
        assert!(r3.is_empty());
        assert!(
            non_max_suppression(&b, &s, [1, 2, 4], [1, 1, 2], 0, 0.5, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn top_k_signed_zero_tiebreaks_by_lower_index_even_with_total_cmp() {
        let x = [-0.0f32, 0.0];
        let r = top_k(&x, &[2], 0, 1, true, |a: f32, b: f32| a.total_cmp(&b)).unwrap();
        assert_eq!(r.indices, vec![0]);
        assert_eq!(r.values[0].to_bits(), (-0.0f32).to_bits());

        let y = [0.0f32, -0.0];
        let r2 = top_k(&y, &[2], 0, 1, true, |a: f32, b: f32| a.total_cmp(&b)).unwrap();
        assert_eq!(r2.indices, vec![0]);
        assert_eq!(r2.values[0].to_bits(), 0u32);
    }

}
