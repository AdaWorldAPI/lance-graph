//! ONNX Runtime's contributed operators that exported language models use:
//! `MatMulNBits`, `GatherBlockQuantized`, `GroupQueryAttention`,
//! `MultiHeadAttention` and `SkipSimplifiedLayerNormalization` (domain
//! `com.microsoft`). `SimplifiedLayerNormalization` is
//! [`norm::rms_normalization`](crate::norm::rms_normalization).
//!
//! The algebra is `ndarray::simd`; here are the leading axes, the indices, the
//! cache and the masks.

use ndarray::{Array2, ArrayD, ArrayViewD, Axis};

use crate::attention::{attention_f32, rope_f32, AttnMask, MaskData};
use crate::Refusal;

/// `MatMulNBits` with `bits = 4`, and the weights it and `GatherBlockQuantized`
/// take: `Blocks4::padded` and `Blocks4::packed`. Aliases of the
/// `ndarray::simd` functions of the same name. `_f32` keeps `A` as it is;
/// `_i8` rounds it to 8 bits per block, which `accuracy_level = 4` allows.
pub use ndarray::simd::{matmul_blocks4_f32, matmul_blocks4_i8, Blocks4, Blocks4Error};

impl From<Blocks4Error> for Refusal {
    fn from(e: Blocks4Error) -> Self {
        Refusal::Length {
            what: e.what,
            expected: e.expected,
            got: e.got,
        }
    }
}

/// `MatMulNBits` with `bits = 4`: `Y[.., n] = sum over k of A[.., k] * B[n, k]`
/// for any number of leading axes. `accuracy_level` 0 to 3 is
/// [`matmul_blocks4_f32`], 4 is [`matmul_blocks4_i8`].
pub fn matmul_4bits(
    a: ArrayViewD<'_, f32>,
    b: Blocks4<'_>,
    accuracy_level: i64,
) -> Result<ArrayD<f32>, Refusal> {
    let Some((&k, lead)) = a.shape().split_last() else {
        return Err(Refusal::Rank {
            what: "MatMulNBits A",
            expected: 1,
            got: 0,
        });
    };
    let (rows, cols) = b.dim();
    if k != cols {
        return Err(Refusal::InnerDimension { lhs: k, rhs: cols });
    }
    let m = lead.iter().product::<usize>();
    let shape = [lead, &[rows]].concat();
    let a = a.to_shape((m, k)).expect("same number of elements");
    let mut y = Array2::zeros((m, rows));
    let product = match accuracy_level {
        4 => matmul_blocks4_i8,
        _ => matmul_blocks4_f32,
    };
    product(a.view(), &b, y.view_mut());
    Ok(y.into_shape_with_order(shape).expect("same elements"))
}

/// `GatherBlockQuantized` with `gather_axis = 0` and `quantize_axis = 1` on a
/// matrix: whole rows by index, negative ones counted from the end.
pub fn gather_rows_4bits(
    b: Blocks4<'_>,
    indices: ArrayViewD<'_, i64>,
) -> Result<ArrayD<f32>, Refusal> {
    let (rows, cols) = b.dim();
    let mut y = ArrayD::zeros([indices.shape(), &[cols]].concat());
    if cols == 0 {
        return Ok(y);
    }
    let out = y.as_slice_mut().expect("standard layout");
    for (out, &i) in out.chunks_exact_mut(cols).zip(indices) {
        let r = if i < 0 { i + rows as i64 } else { i };
        if !(0..rows as i64).contains(&r) {
            return Err(Refusal::AxisOutOfRange {
                axis: i,
                rank: rows,
            });
        }
        b.unpack_row(r as usize, out);
    }
    Ok(y)
}

/// `[batch, sequence, heads * size]` as `[batch, heads, sequence, size]`.
fn split_heads(x: &ArrayViewD<'_, f32>, heads: usize) -> Result<ArrayD<f32>, Refusal> {
    let &[b, s, hidden] = x.shape() else {
        return Err(Refusal::Rank {
            what: "attention input",
            expected: 3,
            got: x.ndim(),
        });
    };
    if heads == 0 || !hidden.is_multiple_of(heads) {
        return Err(Refusal::InnerDimension {
            lhs: hidden,
            rhs: heads,
        });
    }
    let x = x
        .to_shape(vec![b, s, heads, hidden / heads])
        .expect("same number of elements")
        .permuted_axes(vec![0, 2, 1, 3]);
    Ok(x.as_standard_layout().into_owned())
}

/// The inverse of [`split_heads`].
fn join_heads(y: Vec<f32>, shape: &[usize]) -> ArrayD<f32> {
    let (b, h, s, d) = (shape[0], shape[1], shape[2], shape[3]);
    let y = ArrayD::from_shape_vec(shape, y).expect("the kernel's own shape");
    let y = y.permuted_axes(vec![0, 2, 1, 3]);
    let y = y.to_shape(vec![b, s, h * d]).expect("same elements");
    y.as_standard_layout().into_owned()
}

fn attend(
    q: &ArrayD<f32>,
    k: &ArrayD<f32>,
    v: &ArrayD<f32>,
    scale: f32,
    mask: Option<AttnMask<'_>>,
) -> Result<ArrayD<f32>, Refusal> {
    let flat = |x: &ArrayD<f32>| {
        x.as_standard_layout()
            .into_owned()
            .into_raw_vec_and_offset()
            .0
    };
    // An attribute of 0 asks for the default, `1 / sqrt(head size)`.
    let scale = (scale != 0.0).then_some(scale);
    let (qs, ks, vs) = (flat(q), flat(k), flat(v));
    let (y, shape) = attention_f32(
        &qs,
        q.shape(),
        &ks,
        k.shape(),
        &vs,
        v.shape(),
        None,
        None,
        scale,
        false,
        mask,
    )?;
    Ok(join_heads(y, &shape))
}

/// `MultiHeadAttention` with query, key and value only: `[batch, sequence,
/// hidden]` each, without bias, mask or cache.
pub fn multi_head_attention(
    q: ArrayViewD<'_, f32>,
    k: ArrayViewD<'_, f32>,
    v: ArrayViewD<'_, f32>,
    heads: usize,
    scale: f32,
) -> Result<ArrayD<f32>, Refusal> {
    let [q, k, v] = [q, k, v].map(|x| split_heads(&x, heads));
    attend(&q?, &k?, &v?, scale, None)
}

/// The rotary tables of `GroupQueryAttention`, `[positions, half]`: the first
/// `2 * half` elements of a head are turned, the rest stay.
#[derive(Clone, Copy)]
pub struct Rotary<'a> {
    pub half: usize,
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub interleaved: bool,
}

/// What `GroupQueryAttention` gives: the output and the grown cache.
pub struct Cached {
    pub y: ArrayD<f32>,
    pub key: ArrayD<f32>,
    pub value: ArrayD<f32>,
}

/// `GroupQueryAttention`: causal attention whose key and value are appended to
/// a cache `[batch, kv heads, past, head size]`. The cache holds exactly the
/// tokens seen so far, so the new ones are at `past..past + sequence` in every
/// row of the batch; padded rows and a cache with spare room are the caller's
/// to refuse.
#[allow(clippy::too_many_arguments)]
pub fn group_query_attention(
    q: ArrayViewD<'_, f32>,
    k: ArrayViewD<'_, f32>,
    v: ArrayViewD<'_, f32>,
    past: Option<(ArrayViewD<'_, f32>, ArrayViewD<'_, f32>)>,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    rotary: Option<Rotary<'_>>,
) -> Result<Cached, Refusal> {
    let mut q = split_heads(&q, heads)?;
    let mut k = split_heads(&k, kv_heads)?;
    let v = split_heads(&v, kv_heads)?;
    let (batch, new) = (q.shape()[0], q.shape()[2]);
    if k.shape()[2] != new {
        return Err(Refusal::InnerDimension {
            lhs: new,
            rhs: k.shape()[2],
        });
    }
    if k.shape() != v.shape() {
        return Err(Refusal::Broadcast {
            lhs: k.shape().to_vec(),
            rhs: v.shape().to_vec(),
        });
    }
    if rotary.is_some_and(|r| r.half == 0) {
        return Err(Refusal::ZeroParameter("rotary table width"));
    }
    let seen = past
        .as_ref()
        .map_or(0, |(k, _)| k.shape().get(2).copied().unwrap_or(0));
    if let Some(r) = rotary {
        let positions: Vec<i64> = (0..batch)
            .flat_map(|_| (seen..seen + new).map(|p| p as i64))
            .collect();
        for x in [&mut q, &mut k] {
            let (y, shape) = rope_f32(
                x.as_slice().expect("standard layout"),
                x.shape(),
                r.cos,
                r.sin,
                Some(&positions),
                r.interleaved,
                2 * r.half,
                None,
            )?;
            *x = ArrayD::from_shape_vec(shape, y).expect("the kernel's own shape");
        }
    }
    let (key, value) = match past {
        None => (k, v),
        Some((pk, pv)) => (append(pk, k)?, append(pv, v)?),
    };
    let all = seen + new;
    let visible: Vec<bool> = (0..new)
        .flat_map(|i| (0..all).map(move |j| j <= seen + i))
        .collect();
    let mask = AttnMask {
        data: MaskData::Bool(&visible),
        shape: &[new, all],
    };
    let y = attend(&q, &key, &value, scale, Some(mask))?;
    Ok(Cached { y, key, value })
}

/// `new` after `past` along the sequence axis.
fn append(past: ArrayViewD<'_, f32>, new: ArrayD<f32>) -> Result<ArrayD<f32>, Refusal> {
    let y = ndarray::concatenate(Axis(2), &[past.view(), new.view()]);
    y.map_err(|_| Refusal::Broadcast {
        lhs: past.shape().to_vec(),
        rhs: new.shape().to_vec(),
    })
}

/// `SkipSimplifiedLayerNormalization`: `input + skip` in f32, then
/// [`norm::rms_normalization`](crate::norm::rms_normalization) over the last
/// axis. Gives the normalized tensor and the sum.
pub fn skip_rms_normalization(
    input: ArrayViewD<'_, f32>,
    skip: ArrayViewD<'_, f32>,
    scale: ArrayViewD<'_, f32>,
    epsilon: f32,
) -> Result<(ArrayD<f32>, ArrayD<f32>), Refusal> {
    if input.shape() != skip.shape() {
        return Err(Refusal::Broadcast {
            lhs: input.shape().to_vec(),
            rhs: skip.shape().to_vec(),
        });
    }
    let sum = &input + &skip;
    let y = crate::norm::rms_normalization(sum.view(), scale, -1, epsilon)?;
    Ok((y, sum))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    /// Whole numbers and powers of two, so that every sum is exact.
    struct Weight {
        codes: Vec<u8>,
        zeros: Vec<u8>,
        scales: Vec<f32>,
    }

    fn some(i: usize) -> u8 {
        ((i * 7 + i / 5 + 3) % 16) as u8
    }

    /// Two codes to a byte, the earlier one low.
    fn pack(codes: &[u8]) -> Vec<u8> {
        codes
            .chunks(2)
            .map(|c| c[0] | c.get(1).map_or(0, |h| h << 4))
            .collect()
    }

    fn weight(rows: usize, row_codes: usize, blocks: usize, row_zeros: usize) -> Weight {
        let codes: Vec<u8> = (0..rows * row_codes).map(some).collect();
        let zeros: Vec<u8> = (0..rows * row_zeros).map(|i| some(i + 11)).collect();
        Weight {
            codes,
            zeros,
            scales: (0..rows * blocks)
                .map(|i| [0.5, 2.0, -1.0, 0.25, 4.0][i % 5])
                .collect(),
        }
    }

    #[test]
    fn a_4bit_product_is_the_sum_of_its_definition() {
        // A last block that is not full, an odd number of
        // blocks, and more than one leading axis.
        let (m, k, n, block) = (6, 2 * 16 + 5, 11, 16);
        let w = weight(n, 48, 3, 4);
        let (codes, zeros) = (pack(&w.codes), pack(&w.zeros));
        let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 - 6.0).collect();
        let av = ArrayD::from_shape_vec(vec![2, 3, k], a.clone()).unwrap();
        for given in [true, false] {
            let z = given.then_some(&zeros[..]);
            let b = Blocks4::padded(n, k, block, &codes, &w.scales, z).unwrap();
            let y = matmul_4bits(av.view(), b, 0).unwrap();
            assert_eq!(y.shape(), [2, 3, n]);
            // 4 allows rounding A, which these values show.
            let rounded = matmul_4bits(av.view(), b, 4).unwrap();
            assert_ne!(y, rounded);
            assert!(y.iter().zip(&rounded).all(|(y, r)| (y - r).abs() < 60.0));
            for (at, &y) in y.iter().enumerate() {
                let (i, r) = (at / n, at % n);
                let want: f32 = (0..k)
                    .map(|p| {
                        let zero = if given { w.zeros[r * 4 + p / block] } else { 8 };
                        let q = f32::from(w.codes[r * 48 + p]) - f32::from(zero);
                        a[i * k + p] * q * w.scales[r * 3 + p / block]
                    })
                    .sum();
                assert_eq!(y, want, "{i} {r} {given}");
            }
        }
    }

    #[test]
    fn gathered_rows_follow_each_other_without_padding() {
        // 37 codes a row: every second row starts in the middle of a byte.
        let (rows, cols, block) = (5, 37, 16);
        let w = weight(rows, cols, 3, 3);
        let (codes, zeros) = (pack(&w.codes), pack(&w.zeros));
        let at = ndarray::arr2(&[[4, 0], [-4, 1]]).into_dyn();
        for given in [true, false] {
            let z = given.then_some(&zeros[..]);
            let b = Blocks4::packed(rows, cols, block, &codes, &w.scales, z).unwrap();
            let y = gather_rows_4bits(b, at.view()).unwrap();
            assert_eq!(y.shape(), [2, 2, cols]);
            for (i, &y) in y.iter().enumerate() {
                let (r, c) = ([4, 0, 1, 1][i / cols], i % cols);
                let zero = if given { w.zeros[r * 3 + c / block] } else { 0 };
                let q = f32::from(w.codes[r * cols + c]) - f32::from(zero);
                assert_eq!(y, q * w.scales[r * 3 + c / block], "{r} {c} {given}");
            }
        }
        for outside in [5, -6] {
            let b = Blocks4::packed(rows, cols, block, &codes, &w.scales, None).unwrap();
            assert!(gather_rows_4bits(b, arr1(&[outside]).into_dyn().view()).is_err());
        }
    }

    #[test]
    fn a_buffer_of_another_size_is_refused() {
        let (c, s, z) = ([0u8; 32], [0f32; 4], [0u8; 2]);
        assert!(Blocks4::padded(2, 20, 16, &c, &s, Some(&z)).is_ok());
        assert!(Blocks4::padded(2, 20, 16, &c[1..], &s, Some(&z)).is_err());
        assert!(Blocks4::padded(2, 20, 16, &c, &s[1..], Some(&z)).is_err());
        assert!(Blocks4::padded(2, 20, 16, &c, &s, Some(&z[1..])).is_err());
        assert!(Blocks4::padded(2, 20, 0, &c, &s, None).is_err());
        assert!(Blocks4::packed(2, 20, 16, &c, &s, None).is_err());
        assert!(Blocks4::packed(2, 20, 16, &c[..20], &s, None).is_ok());
    }

    fn wave(shape: &[usize], step: f32) -> ArrayD<f32> {
        let n = shape.iter().product();
        ArrayD::from_shape_vec(shape, (0..n).map(|i| (i as f32 * step).sin()).collect()).unwrap()
    }

    /// Element by element from the definition, in f64.
    fn by_definition(
        x: [&ArrayD<f32>; 3],
        heads: [usize; 2],
        scale: f64,
        causal: bool,
    ) -> Vec<f64> {
        let [q, k, v] = x;
        let (batch, s, hidden) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let (d, t) = (hidden / heads[0], k.shape()[1]);
        let mut y = vec![];
        for b in 0..batch {
            for i in 0..s {
                for c in 0..hidden {
                    let (h, e) = (c / d, c % d);
                    let kv = h / (heads[0] / heads[1]);
                    let weight = |j: usize| -> f64 {
                        if causal && j > i {
                            return 0.0;
                        }
                        let dot: f64 = (0..d)
                            .map(|p| {
                                f64::from(q[[b, i, h * d + p]]) * f64::from(k[[b, j, kv * d + p]])
                            })
                            .sum();
                        (dot * scale).exp()
                    };
                    let all: f64 = (0..t).map(weight).sum();
                    let sum: f64 = (0..t)
                        .map(|j| weight(j) * f64::from(v[[b, j, kv * d + e]]))
                        .sum();
                    y.push(sum / all);
                }
            }
        }
        y
    }

    fn close(got: &ArrayD<f32>, want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((f64::from(*g) - w).abs() < 1e-6, "{g} for {w}");
        }
    }

    #[test]
    fn heads_attend_as_defined() {
        let (q, k, v) = (
            wave(&[2, 3, 12], 0.7),
            wave(&[2, 5, 12], 1.3),
            wave(&[2, 5, 12], 2.1),
        );
        for (scale, used) in [(0.0, 0.5), (0.125, 0.125)] {
            let y = multi_head_attention(q.view(), k.view(), v.view(), 3, scale).unwrap();
            assert_eq!(y.shape(), [2, 3, 12]);
            close(&y, &by_definition([&q, &k, &v], [3, 3], used, false));
        }
        assert!(multi_head_attention(q.view(), k.view(), v.view(), 5, 0.0).is_err());
    }

    /// Token by token over a growing cache is the whole sequence at once, and
    /// that is causal attention as defined.
    #[test]
    fn a_growing_cache_changes_nothing() {
        let (q, k, v) = (
            wave(&[2, 6, 16], 0.7),
            wave(&[2, 6, 8], 1.3),
            wave(&[2, 6, 8], 2.1),
        );
        let whole = group_query_attention(q.view(), k.view(), v.view(), None, 4, 2, 0.3, None);
        let whole = whole.unwrap();
        close(
            &whole.y,
            &by_definition([&q, &k, &v], [4, 2], f64::from(0.3f32), true),
        );
        assert_eq!(whole.key.shape(), [2, 2, 6, 4]);

        let (cos, sin) = (wave(&[9, 2], 0.31), wave(&[9, 2], 0.57));
        let turn = Rotary {
            half: 2,
            cos: cos.as_slice().unwrap(),
            sin: sin.as_slice().unwrap(),
            interleaved: false,
        };
        let whole =
            group_query_attention(q.view(), k.view(), v.view(), None, 4, 2, 0.0, Some(turn));
        let whole = whole.unwrap();
        let mut cache: Option<(ArrayD<f32>, ArrayD<f32>)> = None;
        for (from, to) in [(0, 3), (3, 4), (4, 6)] {
            let part = |x: &ArrayD<f32>| x.slice_axis(Axis(1), (from..to).into()).to_owned();
            let past = cache.as_ref().map(|(k, v)| (k.view(), v.view()));
            let (q, k, v) = (part(&q), part(&k), part(&v));
            let step =
                group_query_attention(q.view(), k.view(), v.view(), past, 4, 2, 0.0, Some(turn))
                    .unwrap();
            assert_eq!(step.key.shape(), [2, 2, to, 4]);
            let want: Vec<f64> = part(&whole.y).iter().map(|&y| f64::from(y)).collect();
            close(&step.y, &want);
            cache = Some((step.key, step.value));
        }
        let (key, value) = cache.unwrap();
        assert_eq!((key, value), (whole.key, whole.value));
    }

    #[test]
    fn the_sum_is_normalized_and_given_back() {
        let (x, skip) = (wave(&[2, 3, 4], 0.7), wave(&[2, 3, 4], 1.9));
        let scale = arr1(&[1.0, 2.0, -1.0, 0.5]).into_dyn();
        let (y, sum) = skip_rms_normalization(x.view(), skip.view(), scale.view(), 1e-6).unwrap();
        assert_eq!(sum, &x + &skip);
        for (row, y) in sum.rows().into_iter().zip(y.rows()) {
            let mean = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 4.0;
            for ((v, y), s) in row.iter().zip(y).zip(&scale) {
                let want = f64::from(*v) / (mean + f64::from(1e-6f32)).sqrt() * f64::from(*s);
                assert!((f64::from(*y) - want).abs() < 1e-6);
            }
        }
        let other = wave(&[1, 3, 4], 1.0);
        assert!(skip_rms_normalization(x.view(), other.view(), scale.view(), 1e-6).is_err());
    }
}
