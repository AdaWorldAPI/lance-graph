//! ONNX normalization layers over `f32` tensors: shape rules, attribute
//! defaults' values and typed refusals around f64 moment passes and `ndarray`
//! broadcasting. `lance-graph-onnx` callers pass `stash_type = 1` (`tensor(float)`)
//! values; precision parameters for other stashes are refused by the field.
//!
//! Numeric contract: row moments accumulate in f64. `RMSNormalization` and
//! `GroupNormalization` stay in f64 through epsilon, root, scale and bias and
//! round to f32 once, at the end; the others narrow the moments and do stage two
//! in f32. The ONNX text rounds every step to f32, so results differ from it
//! where such a step overflows or cancels (`Norm*` fields are `Bounded` in the
//! probe, not bit-exact to any specific floating-point summation order).

use ndarray::{ArrayD, ArrayViewD, IxDyn};

use crate::elementwise::ReduceFn;
use crate::Refusal;

/// The three outputs of `LayerNormalization`; `mean` and `inv_std_dev` have
/// shape `[d0..axis, 1..]` (reduced dimensions kept at size 1).
pub struct LayerNormOut {
    pub y: ArrayD<f32>,
    pub mean: ArrayD<f32>,
    pub inv_std_dev: ArrayD<f32>,
}

fn axis_index(axis: i64, rank: usize) -> Result<usize, Refusal> {
    let r = rank as i64;
    (-r..r)
        .contains(&axis)
        .then(|| axis.rem_euclid(r) as usize)
        .ok_or(Refusal::AxisOutOfRange { axis, rank })
}

fn row_parts(shape: &[usize], axis: usize) -> (usize, usize) {
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis..].iter().product();
    (outer, inner)
}

/// One f64 pass per row (Welford): population variance, numerically stable
/// where `E[x^2] - E[x]^2` cancels.
fn mean_var_f64(row: &[f32]) -> (f64, f64) {
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for (i, &v) in row.iter().enumerate() {
        let n = (i + 1) as f64;
        let x = f64::from(v);
        let delta = x - mean;
        mean += delta / n;
        m2 += delta * (x - mean);
    }
    (mean, m2 / row.len() as f64)
}

fn broadcast_flat(p: ArrayViewD<'_, f32>, shape: &[usize]) -> Result<Vec<f32>, Refusal> {
    p.broadcast(IxDyn(shape))
        .map(|v| v.iter().copied().collect())
        .ok_or_else(|| Refusal::Broadcast {
            lhs: p.shape().to_vec(),
            rhs: shape.to_vec(),
        })
}

fn check_channel_shape(shape: &[usize], c: usize) -> Result<(), Refusal> {
    if shape == [c] {
        Ok(())
    } else {
        Err(Refusal::Broadcast {
            lhs: shape.to_vec(),
            rhs: vec![c],
        })
    }
}

fn output_array(shape: &[usize], v: Vec<f32>) -> Result<ArrayD<f32>, Refusal> {
    let got = v.len();
    ArrayD::from_shape_vec(IxDyn(shape), v).map_err(|_| Refusal::Length {
        what: "normalization output",
        expected: shape.iter().product(),
        got,
    })
}

/// `LayerNormalization` (opset 17 text): normalizes axes `axis..rank`,
/// `epsilon` inside the square root, unidirectional broadcast of `Scale` and
/// optional `B` to `X`. `axis` is the ONNX attribute (`-1` default).
pub fn layer_normalization(
    x: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    bias: Option<ArrayViewD<'_, f32>>,
    axis: i64,
    epsilon: f32,
) -> Result<LayerNormOut, Refusal> {
    let rank = x.ndim();
    let ax = axis_index(axis, rank)?;
    let (outer, inner) = row_parts(x.shape(), ax);
    if inner == 0 {
        return Err(Refusal::EmptyReduction);
    }
    let xs: Vec<f32> = x.iter().copied().collect();
    let sc = broadcast_flat(scale, x.shape())?;
    let bc = bias.map(|b| broadcast_flat(b, x.shape())).transpose()?;
    let mut y = Vec::with_capacity(xs.len());
    let mut means = Vec::with_capacity(outer);
    let mut invs = Vec::with_capacity(outer);
    for (r, row) in xs.chunks_exact(inner).enumerate() {
        // ONNX equations in f32 stages with f64 sums: Mean, D, Var, VarEps,
        // StdDev, InvStdDev — each intermediate tensor rounded once.
        let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
        let mean32 = (sum / inner as f64) as f32;
        let sq_sum: f64 = row
            .iter()
            .map(|&v| f64::from((v - mean32) * (v - mean32)))
            .sum();
        let var32 = (sq_sum / inner as f64) as f32;
        let std32 = (var32 + epsilon).sqrt();
        let inv32 = 1.0f32 / std32;
        means.push(mean32);
        invs.push(inv32);
        let base = r * inner;
        for (j, &v) in row.iter().enumerate() {
            let i = base + j;
            let n = (v - mean32) / std32;
            let s = n * sc[i];
            y.push(match &bc {
                Some(b) => s + b[i],
                None => s,
            });
        }
    }
    let mshape: Vec<usize> = (0..rank)
        .map(|d| if d < ax { x.shape()[d] } else { 1 })
        .collect();
    Ok(LayerNormOut {
        y: output_array(x.shape(), y)?,
        mean: output_array(&mshape, means)?,
        inv_std_dev: output_array(&mshape, invs)?,
    })
}

/// `RMSNormalization` (opset 23 text): no mean subtraction, `epsilon` inside
/// the root, `Scale` unidirectionally broadcastable to `X`. Computed in f64 and
/// rounded once, so a square above the f32 range still normalizes: `[1e20, 1e20]`
/// gives `[1, 1]`. ONNX Runtime 1.32 agrees for a broadcast `Scale`; for one of
/// the normalized shape it squares in f32, as the ONNX text does, and gives 0.
pub fn rms_normalization(
    x: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    axis: i64,
    epsilon: f32,
) -> Result<ArrayD<f32>, Refusal> {
    let rank = x.ndim();
    let ax = axis_index(axis, rank)?;
    let (_, inner) = row_parts(x.shape(), ax);
    if inner == 0 {
        return Err(Refusal::EmptyReduction);
    }
    let xs: Vec<f32> = x.iter().copied().collect();
    let sc = broadcast_flat(scale, x.shape())?;
    let mut y = Vec::with_capacity(xs.len());
    for row in xs.chunks_exact(inner) {
        let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rms = (sum_sq / inner as f64 + f64::from(epsilon)).sqrt();
        for &v in row {
            y.push((f64::from(v) / rms * f64::from(sc[y.len()])) as f32);
        }
    }
    output_array(x.shape(), y)
}

/// `InstanceNormalization` (schema 6): mean and variance per `(N, C)` over
/// spatial axes `2..`, `scale` and `bias` strictly shape `[C]`.
pub fn instance_normalization(
    x: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    bias: ArrayViewD<'_, f32>,
    epsilon: f32,
) -> Result<ArrayD<f32>, Refusal> {
    let rank = x.ndim();
    if rank < 3 {
        return Err(Refusal::Rank {
            what: "InstanceNormalization",
            expected: 3,
            got: rank,
        });
    }
    let (n, c) = (x.shape()[0], x.shape()[1]);
    check_channel_shape(scale.shape(), c)?;
    check_channel_shape(bias.shape(), c)?;
    let s = x.shape()[2..].iter().product::<usize>();
    if s == 0 {
        return Err(Refusal::EmptyReduction);
    }
    let xs: Vec<f32> = x.iter().copied().collect();
    let sc: Vec<f32> = scale.iter().copied().collect();
    let bc: Vec<f32> = bias.iter().copied().collect();
    let mut out = vec![0.0f32; xs.len()];
    for ni in 0..n {
        for ci in 0..c {
            let base = (ni * c + ci) * s;
            let (mean, var) = mean_var_f64(&xs[base..base + s]);
            let mean32 = mean as f32;
            let denom = ((var as f32) + epsilon).sqrt();
            for j in 0..s {
                out[base + j] = sc[ci] * (xs[base + j] - mean32) / denom + bc[ci];
            }
        }
    }
    output_array(x.shape(), out)
}

/// `GroupNormalization`: `per_channel = false` takes `scale`/`bias` of shape
/// `[num_groups]` (opset 18 schema); `per_channel = true` takes them of shape
/// `[C]` (opset 21 schema). Each group reduces over `C / G` channels and all
/// spatial axes, per instance.
pub fn group_normalization(
    x: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    bias: ArrayViewD<'_, f32>,
    num_groups: usize,
    epsilon: f32,
    per_channel: bool,
) -> Result<ArrayD<f32>, Refusal> {
    let rank = x.ndim();
    if rank < 2 {
        return Err(Refusal::Rank {
            what: "GroupNormalization",
            expected: 2,
            got: rank,
        });
    }
    if num_groups == 0 {
        return Err(Refusal::ZeroParameter("num_groups"));
    }
    let (n, c) = (x.shape()[0], x.shape()[1]);
    if c % num_groups != 0 {
        return Err(Refusal::Group {
            group: num_groups,
            channels: c,
            filters: c,
            filter_channels: c,
        });
    }
    if per_channel {
        check_channel_shape(scale.shape(), c)?;
        check_channel_shape(bias.shape(), c)?;
    } else {
        check_channel_shape(scale.shape(), num_groups)?;
        check_channel_shape(bias.shape(), num_groups)?;
    }
    let s = x.shape()[2..].iter().product::<usize>();
    if s == 0 {
        return Err(Refusal::EmptyReduction);
    }
    let cpg = c / num_groups;
    let sc1: Vec<f32> = scale.iter().copied().collect();
    let bc1: Vec<f32> = bias.iter().copied().collect();
    let sc_ch: Vec<f32> = (0..c)
        .map(|ch| if per_channel { sc1[ch] } else { sc1[ch / cpg] })
        .collect();
    let bc_ch: Vec<f32> = (0..c)
        .map(|ch| if per_channel { bc1[ch] } else { bc1[ch / cpg] })
        .collect();
    let xs: Vec<f32> = x.iter().copied().collect();
    let mut out = vec![0.0f32; xs.len()];
    let seg = cpg * s;
    for ni in 0..n {
        for gi in 0..num_groups {
            let base = (ni * c + gi * cpg) * s;
            let (mean, var) = mean_var_f64(&xs[base..base + seg]);
            let std = (var + f64::from(epsilon)).sqrt();
            for off in 0..seg {
                let ch = gi * cpg + off / s;
                let v = (f64::from(xs[base + off]) - mean) / std;
                out[base + off] = (v * f64::from(sc_ch[ch]) + f64::from(bc_ch[ch])) as f32;
            }
        }
    }
    output_array(x.shape(), out)
}

/// `MeanVarianceNormalization`: per-`axes` arithmetic mean and population
/// variance, `Y = (X - mean) / (sqrt(variance) + 1e-9)` as in the ONNX function
/// body. Input without variance gives 0; ONNX Runtime 1.32 leaves the 1e-9 out
/// and gives `0/0 = NaN`. `ReduceFn` sums in f64 and narrows once. Empty or
/// duplicate axes refuse.
pub fn mean_variance_normalization(
    x: ArrayViewD<'_, f32>,
    axes: &[i64],
) -> Result<ArrayD<f32>, Refusal> {
    if axes.is_empty() {
        return Err(Refusal::Axes(axes.to_vec()));
    }
    let rank = x.ndim();
    let mut ax: Vec<usize> = axes
        .iter()
        .map(|&a| axis_index(a, rank))
        .collect::<Result<_, _>>()?;
    ax.sort_unstable();
    if ax.windows(2).any(|w| w[0] == w[1]) {
        return Err(Refusal::Axes(axes.to_vec()));
    }
    let mean = ReduceFn::Mean.apply(&[], x.view(), &ax);
    let mv = broadcast_flat(mean.view(), x.shape())?;
    let xv: Vec<f32> = x.iter().copied().collect();
    let sq: Vec<f32> = xv
        .iter()
        .zip(&mv)
        .map(|(&v, &m)| (v - m) * (v - m))
        .collect();
    let sq_arr = output_array(x.shape(), sq)?;
    let var = ReduceFn::Mean.apply(&[], sq_arr.view(), &ax);
    let sv = broadcast_flat(var.view(), x.shape())?;
    let out: Vec<f32> = xv
        .iter()
        .zip(&mv)
        .zip(&sv)
        .map(|((&v, &m), &variance)| (v - m) / (variance.sqrt() + 1e-9))
        .collect();
    output_array(x.shape(), out)
}

/// `LRN` (opset 13 text): channels on axis 1, window `floor((size-1)/2)`
/// channels before and `ceil((size-1)/2)` after, `alpha` divided by `size`,
/// `Y = X / (bias + (alpha/size) * square_sum)^beta`. Each `square_sum` adds its
/// own window: a difference of running sums would lose channels much smaller than
/// one before the window.
pub fn lrn(
    x: ArrayViewD<'_, f32>,
    size: usize,
    alpha: f32,
    beta: f32,
    bias: f32,
) -> Result<ArrayD<f32>, Refusal> {
    let rank = x.ndim();
    if rank < 2 {
        return Err(Refusal::Rank {
            what: "LRN",
            expected: 2,
            got: rank,
        });
    }
    if size == 0 {
        return Err(Refusal::ZeroParameter("size"));
    }
    let (n, c) = (x.shape()[0], x.shape()[1]);
    let s = x.shape()[2..].iter().product::<usize>();
    let xs: Vec<f32> = x.iter().copied().collect();
    let mut out = vec![0.0f32; xs.len()];
    if n == 0 || c == 0 || s == 0 {
        return output_array(x.shape(), out);
    }
    let before = (size - 1) / 2;
    let after = size / 2;
    let mut squares = vec![0.0f64; c];
    let a_over_size = alpha / size as f32;
    for ni in 0..n {
        for pos in 0..s {
            for (ci, sq) in squares.iter_mut().enumerate() {
                let v = f64::from(xs[(ni * c + ci) * s + pos]);
                *sq = v * v;
            }
            for ci in 0..c {
                let lo = ci.saturating_sub(before);
                let hi = (ci + after + 1).min(c);
                let sum32 = squares[lo..hi].iter().sum::<f64>() as f32;
                let idx = (ni * c + ci) * s + pos;
                let denom = (bias + a_over_size * sum32).powf(beta);
                out[idx] = xs[idx] / denom;
            }
        }
    }
    output_array(x.shape(), out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{a} vs {b}");
    }

    #[test]
    fn layer_norm_matches_plain_reference_with_and_without_bias() {
        let x = array![[[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]]].into_dyn();
        let sc = array![1.5, 0.5].into_dyn();
        let b = array![0.25, -0.5].into_dyn();
        let out = layer_normalization(x.view(), sc.view(), Some(b.view()), -1, 1e-5).unwrap();
        for r in 0..3 {
            let row: Vec<f32> = x.iter().skip(r * 2).take(2).copied().collect();
            let m = row.iter().map(|&v| f64::from(v)).sum::<f64>() / 2.0;
            let var = row.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / 2.0;
            let mean_m = (m as f32, (1.0 / (var + 1e-5).sqrt()) as f32);
            close(out.mean.iter().nth(r).copied().unwrap(), mean_m.0);
            close(out.inv_std_dev.iter().nth(r).copied().unwrap(), mean_m.1);
            for j in 0..2 {
                let i = r * 2 + j;
                let want = ((row[j] - mean_m.0) * mean_m.1) * sc[j] + b[j];
                close(out.y.iter().nth(i).copied().unwrap(), want);
            }
        }
        assert_eq!(out.mean.shape(), &[1, 3, 1]);
        let no_b = layer_normalization(x.view(), sc.view(), None, -2, 1e-5).unwrap();
        assert_eq!(no_b.y.shape(), x.shape());
        assert!(layer_normalization(
            x.view(),
            array![1.0, 2.0, 3.0].into_dyn().view(),
            None,
            4,
            1e-5
        )
        .is_err());
        assert!(layer_normalization(
            x.view(),
            array![1.0, 2.0, 3.0, 4.0].into_dyn().view(),
            None,
            -1,
            1e-5
        )
        .is_err());
    }

    #[test]
    fn rms_and_instance_match_plain_reference() {
        let x = array![[3.0, 4.0], [0.0, 5.0]].into_dyn();
        let sc = array![2.0, 1.0].into_dyn();
        let y = rms_normalization(x.view(), sc.view(), -1, 1e-5).unwrap();
        close(y[[0, 0]], 3.0 / (12.5f32 + 1e-5).sqrt() * 2.0);
        close(y[[0, 1]], 4.0 / (12.5f32 + 1e-5).sqrt() * 1.0);

        let xi = array![[[1.0, 3.0], [10.0, 14.0]], [[2.0, 4.0], [0.0, 6.0]]].into_dyn();
        let si = array![2.0, -1.0].into_dyn();
        let bi = array![1.0, 0.5].into_dyn();
        let yi = instance_normalization(xi.view(), si.view(), bi.view(), 1e-5).unwrap();
        // Channel 0 of instance 0 is [1, 3]: mean 2, std 1 -> scale 2 -> -2 + 1 = -1.
        close(yi[[0, 0, 0]], -1.0);
        close(yi[[0, 0, 1]], 3.0);
        assert!(
            instance_normalization(xi.view(), array![1.0].into_dyn().view(), bi.view(), 1e-5)
                .is_err()
        );
    }

    #[test]
    fn group_norm_distinguishes_v18_group_scale_and_v21_channel_scale() {
        let x = ndarray::Array4::from_shape_vec(
            (1, 4, 2, 1),
            vec![1.0, 3.0, 1.0, 3.0, 10.0, 14.0, 10.0, 14.0],
        )
        .unwrap()
        .into_dyn();
        let sg = array![2.0, 3.0].into_dyn();
        let bg = array![0.0, 1.0].into_dyn();
        let g18 = group_normalization(x.view(), sg.view(), bg.view(), 2, 1e-5, false).unwrap();
        // Group 0 [1,3,1,3]: mean 2, std 1 -> standardized [-1,1,-1,1], group scale 2, bias 0.
        close(g18[[0, 0, 0, 0]], -2.0);
        close(g18[[0, 1, 1, 0]], 2.0);
        // Group 1 scale is 3 for every channel, so channel 3 must not use channel-3-specific scale.
        let sc = array![1.0, 1.0, 2.0, 5.0].into_dyn();
        let bc = array![0.0, 0.0, 0.0, 0.0].into_dyn();
        let g21 = group_normalization(x.view(), sc.view(), bc.view(), 2, 1e-5, true).unwrap();
        close(g21[[0, 2, 0, 0]], -2.0);
        close(g21[[0, 3, 0, 0]], -5.0);
        assert!(group_normalization(x.view(), sg.view(), bg.view(), 3, 1e-5, false).is_err());
    }

    #[test]
    fn mvn_matches_the_onnx_text_and_is_zero_without_variance() {
        let x = array![[[[1.0, 2.0, 3.0, 4.0]]]].into_dyn();
        let y = mean_variance_normalization(x.view(), &[0, 2, 3]).unwrap();
        let m = 2.5f32;
        let var = 1.25f32;
        for (i, &v) in [1.0, 2.0, 3.0, 4.0].iter().enumerate() {
            close(y.iter().nth(i).copied().unwrap(), (v - m) / var.sqrt());
        }
        let const_x = array![[[[7.0, 7.0]]]].into_dyn();
        let cy = mean_variance_normalization(const_x.view(), &[0, 2, 3]).unwrap();
        assert_eq!(cy.iter().copied().collect::<Vec<_>>(), [0.0, 0.0]);
        // Only missing variance is defined away: a NaN in the input stays one.
        let nan_x = array![[[[7.0, f32::NAN]]]].into_dyn();
        let ny = mean_variance_normalization(nan_x.view(), &[0, 2, 3]).unwrap();
        assert!(ny.iter().all(|v| v.is_nan()), "{ny:?}");
        assert!(mean_variance_normalization(x.view(), &[]).is_err());
    }

    #[test]
    fn lrn_even_and_odd_windows_use_floor_and_ceil_of_size_minus_one() {
        let x = ndarray::Array4::from_shape_vec((1, 3, 2, 1), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .into_dyn();
        for size in [2usize, 4] {
            let y = lrn(x.view(), size, 0.01, 0.5, 2.0).unwrap();
            let before = (size - 1) / 2;
            let after = size / 2;
            for ci in 0..3usize {
                let lo = ci.saturating_sub(before);
                let hi = (ci + after + 1).min(3);
                for pos in 0..2usize {
                    let mut ss = 0.0f32;
                    for cj in lo..hi {
                        let v = x[[0, cj, pos, 0]];
                        ss += v * v;
                    }
                    let idx = (ci * 2) + pos;
                    let got = y.iter().nth(idx).copied().unwrap();
                    let want = x[[0, ci, pos, 0]] / (2.0 + 0.01 / size as f32 * ss).powf(0.5);
                    close(got, want);
                }
            }
        }
        assert!(lrn(x.view(), 0, 0.0001, 0.75, 1.0).is_err());
    }

    #[test]
    fn lrn_window_sum_survives_a_much_larger_channel_outside_the_window() {
        let x = array![[[1e10f32], [1.0], [1.0]]].into_dyn();
        // Size 1: each channel sees only itself, so the last two are 1 / (1 + 1).
        let y = lrn(x.view(), 1, 1.0, 1.0, 1.0).unwrap();
        close(y[[0, 1, 0]], 0.5);
        close(y[[0, 2, 0]], 0.5);
        // Size 3: the middle window does hold the large channel, the last does not.
        let y = lrn(x.view(), 3, 3.0, 1.0, 1.0).unwrap();
        assert!(y[[0, 1, 0]] < 1e-19, "{y:?}");
        close(y[[0, 2, 0]], 1.0 / 3.0);
        // A window wider than the tensor covers every channel.
        let small = array![[[1.0f32], [2.0], [3.0]]].into_dyn();
        let y = lrn(small.view(), 99, 99.0, 1.0, 1.0).unwrap();
        close(y[[0, 0, 0]], 1.0 / 15.0);
        close(y[[0, 2, 0]], 3.0 / 15.0);
    }

    #[test]
    fn rms_keeps_a_square_that_overflows_f32() {
        // 1e20 squared is no f32; rounded once at the end, the row is still 1, 1.
        for v in [1e18f32, 1e20, -3e38] {
            let x = array![v, v].into_dyn();
            for sc in [array![1.0f32].into_dyn(), array![1.0f32, 1.0].into_dyn()] {
                let y = rms_normalization(x.view(), sc.view(), -1, 1e-5).unwrap();
                assert_eq!(y.iter().copied().collect::<Vec<_>>(), [v.signum(); 2]);
            }
        }
        // A scale brings a large quotient back into range before the rounding.
        let x = array![1e-30f32, 0.0].into_dyn();
        let sc = array![1e20f32, 1.0].into_dyn();
        let y = rms_normalization(x.view(), sc.view(), -1, 1e-20).unwrap();
        close(y[[0]], 1.0);
    }

    #[test]
    fn group_norm_rounds_only_the_result() {
        let x = array![[[-1.0f32, 1.0]]].into_dyn();
        let (sc, b) = (array![1e8f32].into_dyn(), array![-1e8f32].into_dyn());
        // 1e8 / sqrt(1 + 1e-8) - 1e8 is -0.5 to eight digits.
        for per_channel in [false, true] {
            let y =
                group_normalization(x.view(), sc.view(), b.view(), 1, 1e-8, per_channel).unwrap();
            close(y[[0, 0, 1]], -0.5);
        }
    }
}
