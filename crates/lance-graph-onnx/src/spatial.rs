//! ONNX convolutions over one to three spatial axes on the 2-D kernels
//! [`crate::nn::conv2d`] and [`crate::quant::conv_integer_core`].
//!
//! One axis is a 2-D convolution of height 1. With three, each output depth is
//! one 2-D convolution: the slices under the kernel become its channels. The
//! weight `[M, C/g, kD, kH, kW]` already lies in memory as
//! `[M, C/g * kD, kH, kW]`, so only the input slices are gathered, and every
//! result is still one sum with one rounding.

use std::borrow::Cow;

use crate::nn::{conv2d, Activation, Conv2d, FilterLayout, Floats, Layout};
use crate::quant::{conv_integer_core, EightBit, IntConvSpec};
use crate::Refusal;

/// `group`, `strides`, `dilations` and `pads` (all starts, then all ends) of a
/// convolution, one value per spatial axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvSpec {
    pub groups: usize,
    pub strides: Vec<usize>,
    pub dilations: Vec<usize>,
    pub pads: Vec<usize>,
}

/// A convolution as a 2-D one.
struct Flat<'a, T: Copy> {
    x: Cow<'a, [T]>,
    x_dims: [usize; 4],
    w_dims: [usize; 4],
    stride: [usize; 2],
    dilation: [usize; 2],
    pads: [usize; 4],
    /// Output depth, for three spatial axes.
    depth: Option<usize>,
    axes: usize,
}

/// `fill` stands for the padding before the first and after the last slice.
fn flatten<'a, T: Copy>(
    spec: &ConvSpec,
    x: &'a [T],
    x_dims: &[usize],
    w_dims: &[usize],
    fill: T,
) -> Result<Flat<'a, T>, Refusal> {
    let axes = x_dims.len().saturating_sub(2);
    for (what, expected, got) in [
        ("conv spatial axes, at most 3", axes.clamp(1, 3), axes),
        ("conv weight rank", x_dims.len(), w_dims.len()),
        ("conv strides", axes, spec.strides.len()),
        ("conv dilations", axes, spec.dilations.len()),
        ("conv pads", 2 * axes, spec.pads.len()),
        ("conv input", x_dims.iter().product(), x.len()),
    ] {
        if expected != got {
            return Err(Refusal::Length {
                what,
                expected,
                got,
            });
        }
    }
    let (s, d, p) = (&spec.strides, &spec.dilations, &spec.pads);
    let (n, c, m, cg) = (x_dims[0], x_dims[1], w_dims[0], w_dims[1]);
    let flat = |x, x_dims, w_dims, depth| Flat {
        x,
        x_dims,
        w_dims,
        stride: [if axes == 1 { 1 } else { s[axes - 2] }, s[axes - 1]],
        dilation: [if axes == 1 { 1 } else { d[axes - 2] }, d[axes - 1]],
        pads: match axes {
            1 => [0, p[0], 0, p[1]],
            _ => [p[axes - 2], p[axes - 1], p[2 * axes - 2], p[2 * axes - 1]],
        },
        depth,
        axes,
    };
    if axes < 3 {
        let hw = |s: &[usize]| if axes == 1 { [1, s[2]] } else { [s[2], s[3]] };
        let ([h, w], [kh, kw]) = (hw(x_dims), hw(w_dims));
        return Ok(flat(Cow::Borrowed(x), [n, c, h, w], [m, cg, kh, kw], None));
    }
    let (id, h, w) = (x_dims[2], x_dims[3], x_dims[4]);
    let (kd, kh, kw) = (w_dims[2], w_dims[3], w_dims[4]);
    if s[0] == 0 || d[0] == 0 || kd == 0 {
        return Err(Refusal::ZeroParameter("conv stride, dilation or kernel"));
    }
    let (span, padded) = (d[0] * (kd - 1) + 1, id + p[0] + p[3]);
    if padded < span {
        return Err(Refusal::Window {
            extent: span,
            padded,
            what: "conv kernel exceeds the padded depth",
        });
    }
    let od = (padded - span) / s[0] + 1;
    let plane = h * w;
    let mut slices = Vec::with_capacity(n * od * c * kd * plane);
    for b in 0..n {
        for o in 0..od {
            for ch in 0..c {
                for k in 0..kd {
                    match (o * s[0] + k * d[0]).checked_sub(p[0]) {
                        Some(z) if z < id => {
                            let at = ((b * c + ch) * id + z) * plane;
                            slices.extend_from_slice(&x[at..at + plane]);
                        }
                        _ => slices.resize(slices.len() + plane, fill),
                    }
                }
            }
        }
    }
    Ok(flat(
        Cow::Owned(slices),
        [n * od, c * kd, h, w],
        [m, cg * kd, kh, kw],
        Some(od),
    ))
}

impl<T: Copy> Flat<'_, T> {
    /// The 2-D result `[batch, M, OH, OW]` with the spatial axes of the input.
    fn restore<U: Copy>(&self, y: Vec<U>, dims: [usize; 4]) -> (Vec<U>, Vec<usize>) {
        let [b, m, h, w] = dims;
        match self.depth {
            None if self.axes == 1 => (y, vec![b, m, w]),
            None => (y, dims.to_vec()),
            // Depth is still part of the batch: `[N, OD, M, ..]`.
            Some(od) => {
                let (n, plane) = (b / od, h * w);
                let mut out = Vec::with_capacity(y.len());
                for (n, c) in (0..n).flat_map(|n| (0..m).map(move |c| (n, c))) {
                    for o in 0..od {
                        out.extend_from_slice(&y[((n * od + o) * m + c) * plane..][..plane]);
                    }
                }
                (out, vec![n, m, od, h, w])
            }
        }
    }
}

/// ONNX `Conv` for `x [N, C, ..]` and `w [M, C/group, ..]` with one to three
/// spatial axes, by [`conv2d`]: exact products, an f64 sum, one narrowing.
///
/// With three axes, padding in depth is multiplied as zeros, so an infinite
/// weight gives NaN there.
pub fn conv_f32(
    spec: &ConvSpec,
    x: &[f32],
    x_dims: &[usize],
    w: &[f32],
    w_dims: &[usize],
    bias: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<usize>), Refusal> {
    let flat = flatten(spec, x, x_dims, w_dims, 0.0)?;
    let conv = Conv2d {
        layout: Layout::Nchw,
        filter: FilterLayout::Oihw,
        group: spec.groups,
        stride: flat.stride,
        dilation: flat.dilation,
        pads: flat.pads,
        activation: Activation::None,
    };
    let y = conv2d(
        &conv,
        &flat.x,
        flat.x_dims,
        Floats::F32(w),
        flat.w_dims,
        bias.map(Floats::F32),
    )?;
    let dims = [y.shape[0], y.shape[1], y.shape[2], y.shape[3]];
    Ok(flat.restore(y.data, dims))
}

/// The integer accumulator of `ConvInteger` and `QLinearConv` with one to three
/// spatial axes, by [`conv_integer_core`]. Padding holds the zero point `zx`.
#[allow(clippy::too_many_arguments)]
pub fn conv_integer(
    spec: &ConvSpec,
    x: &[i32],
    x_dims: &[usize],
    x_kind: EightBit,
    w: &[i32],
    w_dims: &[usize],
    w_kind: EightBit,
    zx: i32,
    zw: &[i32],
) -> Result<(Vec<i32>, Vec<usize>), Refusal> {
    let flat = flatten(spec, x, x_dims, w_dims, zx)?;
    let conv = IntConvSpec {
        groups: spec.groups,
        pads: flat.pads,
        strides: flat.stride,
        dilations: flat.dilation,
        kernel: [flat.w_dims[2], flat.w_dims[3]],
    };
    let (y, dims) = conv_integer_core(
        &flat.x,
        flat.x_dims,
        x_kind,
        w,
        flat.w_dims,
        w_kind,
        zx,
        zw,
        &conv,
    )?;
    Ok(flat.restore(y, dims))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight from the definition, whole numbers only.
    fn direct(spec: &ConvSpec, x: &[i32], xd: [usize; 5], w: &[i32], wd: [usize; 5]) -> Vec<i32> {
        let out = |i: usize| {
            let span = spec.dilations[i] * (wd[2 + i] - 1) + 1;
            (xd[2 + i] + spec.pads[i] + spec.pads[i + 3] - span) / spec.strides[i] + 1
        };
        let (cg, mg) = (xd[1] / spec.groups, wd[0] / spec.groups);
        let mut y = vec![];
        for at in 0..xd[0] * wd[0] * out(0) * out(1) * out(2) {
            let (at, o2) = (at / out(2), at % out(2));
            let (at, o1) = (at / out(1), at % out(1));
            let (at, o0) = (at / out(0), at % out(0));
            let (n, m) = (at / wd[0], at % wd[0]);
            let mut sum = 0;
            for k in 0..cg * wd[2] * wd[3] * wd[4] {
                let (r, k2) = (k / wd[4], k % wd[4]);
                let (r, k1) = (r / wd[3], r % wd[3]);
                let (c, k0) = (r / wd[2], r % wd[2]);
                let mut i = (n * xd[1] + m / mg * cg + c) as i64;
                let mut inside = true;
                for (a, (o, k)) in [(o0, k0), (o1, k1), (o2, k2)].into_iter().enumerate() {
                    let z =
                        (o * spec.strides[a] + k * spec.dilations[a]) as i64 - spec.pads[a] as i64;
                    inside &= (0..xd[2 + a] as i64).contains(&z);
                    i = i * xd[2 + a] as i64 + z;
                }
                if inside {
                    sum += x[i as usize] * w[m * cg * wd[2] * wd[3] * wd[4] + k];
                }
            }
            y.push(sum);
        }
        y
    }

    #[test]
    fn three_axes_match_the_definition_and_one_axis_is_a_flat_three() {
        let (xd, wd) = ([2, 4, 5, 4, 6], [6, 2, 3, 2, 3]);
        let x: Vec<i32> = (0..960).map(|i| i * 37 % 199).collect();
        let w: Vec<i32> = (0..216).map(|i| i * 53 % 101 - 50).collect();
        let spec = ConvSpec {
            groups: 2,
            strides: vec![2, 1, 2],
            dilations: vec![2, 1, 1],
            pads: vec![1, 0, 2, 2, 1, 0],
        };
        let want = direct(&spec, &x, xd, &w, wd);
        let (u, i) = (EightBit::U8, EightBit::I8);
        let (y, dims) = conv_integer(&spec, &x, &xd, u, &w, &wd, i, 0, &[0]).unwrap();
        assert_eq!((dims.as_slice(), &y), ([2, 6, 2, 4, 3].as_slice(), &want));
        let f = |v: &[i32]| v.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let (y, dims) = conv_f32(&spec, &f(&x), &xd, &f(&w), &wd, None).unwrap();
        assert_eq!((dims.as_slice(), y), ([2, 6, 2, 4, 3].as_slice(), f(&want)));
        // Padding in depth is the zero point, not the code 0.
        let shifted: Vec<i32> = x.iter().map(|v| v + 9).collect();
        let (y, _) = conv_integer(&spec, &shifted, &xd, u, &w, &wd, i, 9, &[0]).unwrap();
        assert_eq!(y, want);

        let one = ConvSpec {
            groups: 2,
            strides: vec![3],
            dilations: vec![2],
            pads: vec![1, 4],
        };
        let three = ConvSpec {
            groups: 2,
            strides: vec![1, 1, 3],
            dilations: vec![1, 1, 2],
            pads: vec![0, 0, 1, 0, 0, 4],
        };
        let want = direct(
            &three,
            &x[..96],
            [2, 4, 1, 1, 12],
            &w[..36],
            [6, 2, 1, 1, 3],
        );
        let (y, dims) = conv_f32(
            &one,
            &f(&x[..96]),
            &[2, 4, 12],
            &f(&w[..36]),
            &[6, 2, 3],
            None,
        )
        .unwrap();
        assert_eq!((dims.as_slice(), y), ([2, 6, 5].as_slice(), f(&want)));
    }

    #[test]
    fn shapes_that_do_not_fit_are_refused() {
        let run = |axes: usize, x: &[usize], w: &[usize]| {
            let spec = ConvSpec {
                groups: 1,
                strides: vec![1; axes],
                dilations: vec![1; axes],
                pads: vec![0; 2 * axes],
            };
            let n = |s: &[usize]| vec![1.0; s.iter().product()];
            conv_f32(&spec, &n(x), x, &n(w), w, None).is_ok()
        };
        assert!(run(3, &[1, 1, 3, 3, 3], &[1, 1, 3, 1, 1]));
        assert!(!run(3, &[1, 1, 2, 3, 3], &[1, 1, 3, 1, 1]));
        assert!(!run(3, &[1, 1, 2, 3, 3], &[1, 1, 0, 1, 1]));
        assert!(!run(2, &[1, 1, 3, 3, 3], &[1, 1, 3, 1, 1]));
        assert!(!run(1, &[1, 1, 3], &[1, 1, 3, 1]));
        assert!(!run(0, &[1, 1], &[1, 1]));
        assert!(!run(4, &[1, 1, 1, 1, 1, 1], &[1, 1, 1, 1, 1, 1]));
    }
}
