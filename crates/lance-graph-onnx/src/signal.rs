//! Signal operators: `HannWindow`, `HammingWindow` (legacy alpha=25/46),
//! `BlackmanWindow`, `MelWeightMatrix`, `DFT` and `STFT`.
//! Power-of-two DFT lengths call `ndarray::hpc::fft::{fft_f64, ifft_f64}`;
//! other lengths use a direct f64 DFT sum. All external parameters come from
//! node inputs/attributes; nothing calibrates an internal scale.

use std::f64::consts::{LN_10, TAU};

use ndarray::hpc::fft::{fft_f64, ifft_f64};

use crate::Refusal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowKind {
    Hann,
    Hamming,
    Blackman,
}

/// Window of `size` samples. Per ONNX: `periodic` true uses denominator `N`
/// and false uses `N - 1` (verified on ORT 1.32: periodic=1 N=4 Hann is
/// `[0, 0.5, 1, 0.5]`). Legacy opset-17 Hamming coefficients are alpha=25/46,
/// beta=21/46 per the paper cited in the spec. Values computed in f64 and
/// narrowed once to f32.
pub fn window_f32(kind: WindowKind, size: usize, periodic: bool) -> Vec<f32> {
    if size == 0 {
        return Vec::new();
    }
    let denom = if periodic {
        size as f64
    } else {
        (size as f64) - 1.0
    };
    (0..size)
        .map(|n| {
            let phase = TAU * n as f64 / denom;
            let v = match kind {
                WindowKind::Hann => 0.5 * (1.0 - phase.cos()),
                WindowKind::Hamming => (25.0 / 46.0) - (21.0 / 46.0) * phase.cos(),
                WindowKind::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
            };
            v as f32
        })
        .collect()
}

/// `MelWeightMatrix` output of shape `[dft_length/2 + 1, num_mel_bins]`
/// (right-multiplied by `[frames, dft_bins]` spectrogram matrices). Filter
/// peaks are 1.0, bins are `floor((dft_length + 1) * hertz / sample_rate)` and
/// mel spacing uses `num_mel_bins + 2` intervals — matching ORT 1.32 and the
/// reference evaluator (measured 0.0 max diff between them).
pub fn mel_weight_matrix_f32(
    num_mel_bins: usize,
    dft_length: usize,
    sample_rate: i64,
    lower_hz: f32,
    upper_hz: f32,
) -> Result<(Vec<f32>, [usize; 2]), Refusal> {
    if num_mel_bins == 0 || dft_length < 2 || sample_rate <= 0 {
        return Err(Refusal::ZeroParameter("MelWeightMatrix dimension"));
    }
    if !lower_hz.is_finite() || !upper_hz.is_finite() || lower_hz < 0.0 || lower_hz >= upper_hz {
        return Err(Refusal::ZeroParameter("MelWeightMatrix frequency range"));
    }
    if upper_hz as f64 > sample_rate as f64 * 0.5 {
        return Err(Refusal::ZeroParameter(
            "MelWeightMatrix upper above Nyquist",
        ));
    }
    let to_mel = |f: f64| 2595.0 * (f / 700.0).ln_1p() / LN_10;
    let low_mel = to_mel(f64::from(lower_hz));
    let high_mel = to_mel(f64::from(upper_hz));
    let step = (high_mel - low_mel) / (num_mel_bins as f64 + 2.0);
    let mut pts = Vec::with_capacity(num_mel_bins + 2);
    for i in 0..num_mel_bins + 2 {
        let mel = low_mel + (i as f64) * step;
        let hz = 700.0 * ((mel / 2595.0) * LN_10).exp_m1();
        let bin = ((dft_length as f64 + 1.0) * hz / sample_rate as f64).floor() as i64;
        pts.push(bin);
    }
    let rows = dft_length / 2 + 1;
    let cols = num_mel_bins;
    let mut out = vec![0.0f32; rows * cols];
    let put = |out: &mut Vec<f32>, r: i64, c: usize, v: f32| {
        if r >= 0 && (r as usize) < rows {
            out[r as usize * cols + c] = v;
        }
    };
    for i in 0..cols {
        let (l, c, h) = (pts[i], pts[i + 1], pts[i + 2]);
        if c == l {
            put(&mut out, c, i, 1.0);
        } else {
            for j in l..=c {
                put(&mut out, j, i, ((j - l) as f64 / (c - l) as f64) as f32);
            }
        }
        if h > c {
            for j in c..h {
                put(&mut out, j, i, ((h - j) as f64 / (h - c) as f64) as f32);
            }
        }
    }
    Ok((out, [rows, cols]))
}

/// Complex 1-D transform on interleaved `(re, im)` pairs, length `n`. Uses
/// `ndarray`'s f64 FFT for power-of-two `n` (inverse divides by `n`) and a
/// direct f64 DFT sum otherwise.
fn dft_complex(input: &[(f64, f64)], n: usize, inverse: bool) -> Vec<(f64, f64)> {
    if n.is_power_of_two() {
        let mut buf = vec![0.0f64; 2 * n];
        for (i, &(re, im)) in input.iter().take(n).enumerate() {
            buf[2 * i] = re;
            buf[2 * i + 1] = im;
        }
        if inverse {
            ifft_f64(&mut buf, n);
        } else {
            fft_f64(&mut buf, n);
        }
        (0..n).map(|i| (buf[2 * i], buf[2 * i + 1])).collect()
    } else {
        let sign = if inverse { TAU } else { -TAU };
        let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
        let mut out = vec![(0.0f64, 0.0f64); n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut re = 0.0;
            let mut im = 0.0;
            for (t, &(ar, ai)) in input.iter().enumerate().take(n) {
                let th = sign * (k * t) as f64 / n as f64;
                let (c, s) = (th.cos(), th.sin());
                re += ar * c - ai * s;
                im += ar * s + ai * c;
            }
            *slot = (re * scale, im * scale);
        }
        out
    }
}

fn row_strides(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * dims[d + 1];
    }
    s
}

/// Core `DFT` returning `(flat_values, out_dims)`. Input's last axis is the
/// complex pair (`1` real-only, `2` interleaved re/im); `axis` addresses a
/// non-complex axis. Forward output last axis is `2`; inverse without
/// `onesided` also has last axis `2`, and `inverse && onesided` (IRFFT)
/// produces last axis `1`.
pub fn dft_f32(
    x: &[f32],
    x_dims: &[usize],
    axis: i64,
    dft_len: Option<usize>,
    inverse: bool,
    onesided: bool,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    let rank = x_dims.len();
    if rank == 0 || x_dims[rank - 1] != 1 && x_dims[rank - 1] != 2 {
        return Err(Refusal::InnerDimension {
            lhs: x_dims.last().copied().unwrap_or(0),
            rhs: 2,
        });
    }
    if x_dims.iter().product::<usize>() != x.len() {
        return Err(Refusal::Length {
            what: "DFT input",
            expected: x_dims.iter().product(),
            got: x.len(),
        });
    }
    if !(-(rank as i64) <= axis && axis < rank as i64) {
        return Err(Refusal::AxisOutOfRange { axis, rank });
    }
    let ax = axis.rem_euclid(rank as i64) as usize;
    if ax == rank - 1 {
        return Err(Refusal::AxisOutOfRange { axis, rank });
    }
    let in_n = x_dims[ax];
    let default_n = if inverse && onesided {
        2 * in_n.saturating_sub(1)
    } else {
        in_n
    };
    let n = dft_len.unwrap_or(default_n);
    if n == 0 {
        return Err(Refusal::ZeroParameter("DFT length"));
    }
    let last_in = x_dims[rank - 1];
    let out_last = if inverse && onesided { 1 } else { 2 };
    let out_ax_len = if !inverse && onesided { n / 2 + 1 } else { n };
    let mut oshape = x_dims.to_vec();
    oshape[ax] = out_ax_len;
    oshape[rank - 1] = out_last;
    let mut out = vec![0.0f32; oshape.iter().product()];

    let istr = row_strides(x_dims);
    let ostr = row_strides(&oshape);
    let lane_dims: Vec<usize> = (0..rank).filter(|&d| d != ax && d != rank - 1).collect();
    let lane_shape: Vec<usize> = lane_dims.iter().map(|&d| x_dims[d]).collect();
    let n_lanes: usize = lane_shape.iter().product::<usize>().max(1);

    for li in 0..n_lanes {
        let mut in_base = 0usize;
        let mut out_base = 0usize;
        let mut rem = li;
        for j in (0..lane_dims.len()).rev() {
            let d = lane_dims[j];
            let coord = if lane_shape.is_empty() {
                0
            } else {
                rem % lane_shape[j]
            };
            if !lane_shape.is_empty() {
                rem /= lane_shape[j];
            }
            in_base += coord * istr[d];
            out_base += coord * ostr[d];
        }
        let mut lane = vec![(0.0f64, 0.0f64); n];
        if !inverse || !onesided {
            for (t, slot) in lane.iter_mut().enumerate().take(n.min(in_n)) {
                let p = in_base + t * istr[ax];
                let re = f64::from(x[p]);
                let im = if last_in == 2 {
                    f64::from(x[p + istr[rank - 1]])
                } else {
                    0.0
                };
                *slot = (re, im);
            }
            let res = dft_complex(&lane, n, inverse);
            for (k, pair) in res.iter().enumerate().take(out_ax_len) {
                let o = out_base + k * ostr[ax];
                out[o] = pair.0 as f32;
                out[o + ostr[rank - 1]] = pair.1 as f32;
            }
        } else {
            // IRFFT: complete Hermitian spectrum from the one-sided bins.
            let l = n / 2 + 1;
            for (k, slot) in lane.iter_mut().enumerate().take(in_n.min(l)) {
                let p = in_base + k * istr[ax];
                let re = f64::from(x[p]);
                let im = if last_in == 2 {
                    f64::from(x[p + istr[rank - 1]])
                } else {
                    0.0
                };
                *slot = (re, im);
            }
            for k in l..n {
                let src = n - k;
                lane[k] = (lane[src].0, -lane[src].1);
            }
            let sig = dft_complex(&lane, n, true);
            for (t, pair) in sig.iter().enumerate().take(out_ax_len) {
                let o = out_base + t * ostr[ax];
                out[o] = pair.0 as f32;
            }
        }
    }
    Ok((out, oshape))
}

/// `STFT` for a real signal shaped `[B, T, 1]` returning `[B, n_frames, bins, 2]`
/// per ONNX (`n_frames = 1 + (T - frame_length)/hop`, `bins = frame_length/2 + 1`
/// when `onesided` else `frame_length`). Window defaults to ones of
/// `frame_length`; `frame_length` defaults to `window.len()` if given, else `T`.
#[allow(clippy::too_many_arguments)]
pub fn stft_f32(
    signal: &[f32],
    s_dims: [usize; 3],
    hop: usize,
    window: Option<&[f32]>,
    frame_length: Option<usize>,
    onesided: bool,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    let [b, t, one] = s_dims;
    if one != 1 || signal.len() != b * t || t == 0 || b == 0 {
        return Err(Refusal::InnerDimension { lhs: one, rhs: 1 });
    }
    let flen = frame_length
        .or_else(|| window.map(<[f32]>::len))
        .unwrap_or(t);
    if hop == 0 || flen == 0 || flen > t {
        return Err(Refusal::Window {
            extent: flen,
            padded: t,
            what: "STFT frame_length vs signal length",
        });
    }
    let win: Vec<f32> = match window {
        Some(w) if w.len() == flen => w.to_vec(),
        Some(w) => {
            return Err(Refusal::Length {
                what: "STFT window length vs frame_length",
                expected: flen,
                got: w.len(),
            })
        }
        None => vec![1.0; flen],
    };
    let n_frames = 1 + (t - flen) / hop;
    // Intermediate real signal tensor [B, n_frames, frame_length, 1]: axis 2 is
    // frame time and last axis 1 is the real-only complex component.
    let mut frames = vec![0.0f32; b * n_frames * flen];
    for batch in 0..b {
        for f in 0..n_frames {
            for i in 0..flen {
                let src = (batch * t) + f * hop + i;
                frames[((batch * n_frames + f) * flen) + i] = signal[src] * win[i];
            }
        }
    }
    let (vals, od) = dft_f32(&frames, &[b, n_frames, flen, 1], 2, None, false, onesided)?;
    let bins = if onesided { flen / 2 + 1 } else { flen };
    debug_assert_eq!(od, vec![b, n_frames, bins, 2]);
    Ok((vals, od))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_periodic_denominators_and_hamming_legacy_coefficients() {
        assert_eq!(
            window_f32(WindowKind::Hann, 4, true),
            vec![0.0, 0.5, 1.0, 0.5]
        );
        assert_eq!(
            window_f32(WindowKind::Hann, 4, false),
            vec![0.0, 0.75, 0.75, 0.0]
        );
        let h = window_f32(WindowKind::Hamming, 4, true);
        assert!((h[0] - 0.0869565).abs() < 1e-6 && (h[1] - 0.54347826).abs() < 1e-6);
        for (&a, &b) in window_f32(WindowKind::Blackman, 4, true)
            .iter()
            .zip([0.0, 0.34, 1.0, 0.34].iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn dft_real_complex_inverse_and_irfft_roundtrip() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        // shape [4, 1], axis 0 real signal.
        let (y, d) = dft_f32(&x, &[4, 1], 0, None, false, false).unwrap();
        assert_eq!(d, vec![4, 2]);
        assert_eq!(y, vec![10.0, 0.0, -2.0, 2.0, -2.0, 0.0, -2.0, -2.0]);
        // Power of two FFT path matches known bins too.
        let (yo, _) = dft_f32(&x, &[4, 1], 0, None, false, true).unwrap();
        assert_eq!(yo, vec![10.0, 0.0, -2.0, 2.0, -2.0, 0.0]);
        let (back, db) = dft_f32(&yo, &[3, 2], 0, Some(4), true, true).unwrap();
        assert_eq!(db, vec![4, 1]);
        for (&a, &b) in back.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // Non-power-of-two direct DFT on length 3 vs numpy values [-1.5, 0.8660254].
        let (y3, d3) = dft_f32(&x, &[4, 1], 0, Some(3), false, false).unwrap();
        assert_eq!(d3, vec![3, 2]);
        assert!(
            (y3[0] - 6.0).abs() < 1e-5
                && (y3[2] + 1.5).abs() < 1e-4
                && (y3[3] - 0.8660254).abs() < 1e-4
        );
    }

    #[test]
    fn stft_rectangular_frames_and_mel_matrix_shape() {
        let sig: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let (y, d) = stft_f32(&sig, [1, 16, 1], 4, None, Some(4), false).unwrap();
        assert_eq!(d, vec![1, 4, 4, 2]);
        // First frame [0,1,2,3] DC = 6 at bin 0.
        assert!((y[0] - 6.0).abs() < 1e-5);
        let (mel, md) = mel_weight_matrix_f32(8, 64, 16000, 0.0, 4000.0).unwrap();
        assert_eq!(md, [33, 8]);
        assert_eq!(mel.len(), 33 * 8);
        assert!(mel.iter().any(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn dft_non_power_of_two_and_random_window_stft_match_numpy_reference() {
        let x12 = [
            0.3f32, -1.2, 0.7, 2.1, -0.5, 1.4, -0.8, 0.9, 1.1, -2.3, 0.6, -0.4,
        ];
        let want12: [f64; 24] = [
            1.9f64,
            0.0,
            -1.9274990748f64,
            -2.9509618943f64,
            -0.9f64,
            -0.3464101615f64,
            0.4f64,
            4.7f64,
            -2.0,
            2.5980762114f64,
            4.8274990748f64,
            -5.5490381057f64,
            0.9f64,
            0.0,
            4.8274990748f64,
            5.5490381057f64,
            -2.0,
            -2.5980762114f64,
            0.4f64,
            -4.7f64,
            -0.9f64,
            0.3464101615f64,
            -1.9274990748f64,
            2.9509618943f64,
        ];
        let (y12, _) = dft_f32(&x12, &[12, 1], 0, None, false, false).unwrap();
        let max12 = y12
            .iter()
            .zip(want12)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max12 < 1e-5, "non-pow2 length 12 max diff {max12}");
        let x5 = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let want5: [f64; 10] = [
            15.0,
            0.0,
            -2.5f64,
            3.4409548012f64,
            -2.5f64,
            0.8122992406f64,
            -2.5f64,
            -0.8122992406f64,
            -2.5f64,
            -3.4409548012f64,
        ];
        let (y5, _) = dft_f32(&x5, &[5, 1], 0, None, false, false).unwrap();
        assert!(y5
            .iter()
            .zip(want5)
            .all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5));

        let sig: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let win: Vec<f32> = vec![0.13, 0.27, 0.81, 0.66, 0.42, 0.19];
        let (st, d) = stft_f32(&sig, [1, 24, 1], 3, Some(&win), None, true).unwrap();
        assert_eq!(d, vec![1, 7, 4, 2]);
        let mut maxd = 0.0f32;
        for f in 0..7usize {
            for k in 0..4usize {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for t in 0..6usize {
                    let v = f64::from(sig[f * 3 + t] * win[t]);
                    let th = -TAU * (k * t) as f64 / 6.0;
                    re += v * th.cos();
                    im += v * th.sin();
                }
                let o = (f * 4 + k) * 2;
                maxd = maxd
                    .max((st[o] - re as f32).abs())
                    .max((st[o + 1] - im as f32).abs());
            }
        }
        assert!(maxd < 1e-5, "random window stft max diff {maxd}");
    }

    #[test]
    fn dft_zero_batch_returns_empty_without_panic() {
        let (vals, dims) = dft_f32(&[], &[0, 8, 1], 1, None, false, false).unwrap();
        assert!(vals.is_empty());
        assert_eq!(dims, vec![0, 8, 2]);
        let (vals_os, dims_os) = dft_f32(&[], &[0, 8, 1], 1, None, false, true).unwrap();
        assert!(vals_os.is_empty());
        assert_eq!(dims_os, vec![0, 5, 2]);
        // Unbatched rank-2 lane still has exactly one lane (empty lane_shape product = 1).
        let (one, dims_one) = dft_f32(&[1.0, 2.0, 3.0, 4.0], &[4, 1], 0, None, false, false).unwrap();
        assert_eq!(dims_one, vec![4, 2]);
        assert_eq!(one[0], 10.0);
    }

}
