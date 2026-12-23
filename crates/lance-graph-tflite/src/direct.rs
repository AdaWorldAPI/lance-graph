//! Direct addressing for the float parity kernels and the elementwise ones.
//!
//! The arithmetic is the reference's, operation for operation and in the same
//! order, so results are bit-identical. What changes is where an operand is
//! read: [`zip_map`] walks whole lines of both operands in place instead of
//! writing one index per element, and [`conv`] / [`depthwise`] compute one
//! address per filter tap for sixteen output channels
//! (`ndarray::simd::F32x16`) instead of one per channel. Each lane of the
//! vector is one output channel, so no sum is reordered.

use ndarray::simd::F32x16;

use crate::kernels::{broadcast, pad_dim};
use crate::model::Padding;
use crate::value::{KResult, KernelError};

/// Output channels computed together.
const LANES: usize = 16;
/// Output pixels computed together where the whole filter is inside the image.
const PIXELS: usize = 4;

/// An operand's row-major stride per output dimension; 0 where it broadcasts.
fn steps(out: &[usize], shape: &[usize]) -> Vec<usize> {
    let lead = out.len() - shape.len();
    let mut s = vec![0; out.len()];
    let mut run = 1;
    for (d, &n) in shape.iter().enumerate().rev() {
        if n != 1 {
            s[lead + d] = run;
        }
        run *= n;
    }
    s
}

/// `f(a, b)` for every output position of the numpy broadcast of two
/// row-major operands: the output shape and values.
///
/// The trailing dimensions along which each operand is either contiguous or
/// constant form one line; only the start of a line is an address computation.
///
/// # Errors
/// Shapes that do not broadcast, or an operand shorter than its shape.
pub(crate) fn zip_map<A: Copy, B: Copy, T>(
    (a, a_shape): (&[A], &[usize]),
    (b, b_shape): (&[B], &[usize]),
    mut f: impl FnMut(A, B) -> T,
) -> KResult<(Vec<usize>, Vec<T>)> {
    let out = broadcast(a_shape, b_shape).ok_or_else(|| {
        KernelError(format!(
            "shapes {a_shape:?} and {b_shape:?} do not broadcast"
        ))
    })?;
    if a.len() != a_shape.iter().product::<usize>() || b.len() != b_shape.iter().product::<usize>()
    {
        return Err(KernelError("operand length differs from its shape".into()));
    }
    let total: usize = out.iter().product();
    let mut data = Vec::with_capacity(total);
    if total == 0 {
        return Ok((out, data));
    }
    let (sa, sb) = (steps(&out, a_shape), steps(&out, b_shape));
    // Merge trailing dimensions into one line of `n`, stepping by 0 or 1.
    let (mut n, mut outer) = (1, out.len());
    let (mut ta, mut tb) = (0, 0);
    while let Some(d) = outer.checked_sub(1) {
        if out[d] != 1 {
            if n == 1 {
                (ta, tb) = (sa[d].min(1), sb[d].min(1));
            }
            if sa[d] != ta * n || sb[d] != tb * n {
                break;
            }
            n *= out[d];
        }
        outer = d;
    }
    let mut at = vec![0; outer];
    let (mut i, mut j) = (0, 0);
    loop {
        match (ta, tb) {
            (0, 0) => data.extend((0..n).map(|_| f(a[i], b[j]))),
            (0, _) => {
                let x = a[i];
                data.extend(b[j..j + n].iter().map(|&y| f(x, y)));
            }
            (_, 0) => {
                let y = b[j];
                data.extend(a[i..i + n].iter().map(|&x| f(x, y)));
            }
            _ => data.extend(a[i..i + n].iter().zip(&b[j..j + n]).map(|(&x, &y)| f(x, y))),
        }
        // Next line: advance the innermost outer dimension that has room.
        let Some(d) = (0..outer).rev().find(|&d| at[d] + 1 < out[d]) else {
            return Ok((out, data));
        };
        at[d] += 1;
        (i, j) = (i + sa[d], j + sb[d]);
        for e in d + 1..outer {
            (i, j) = (i - at[e] * sa[e], j - at[e] * sb[e]);
            at[e] = 0;
        }
    }
}

/// One spatial axis of a window operation: input and filter extent, stride,
/// leading padding and output extent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Axis {
    input: usize,
    filter: usize,
    stride: usize,
    pad: usize,
    pub out: usize,
}

impl Axis {
    /// # Errors
    /// Stride 0, or a VALID window larger than the input.
    pub fn new(padding: Padding, input: usize, filter: usize, stride: usize) -> KResult<Self> {
        let (out, pad) = pad_dim(padding, input, filter, stride)?;
        Ok(Self {
            input,
            filter,
            stride,
            pad,
            out,
        })
    }

    /// For output `o`: the first in-image input position its window reads, and
    /// the range of filter taps that are in the image.
    fn window(self, o: usize) -> (usize, usize, usize) {
        let at = o * self.stride;
        let first = self.pad.saturating_sub(at).min(self.filter);
        let start = (at + first).saturating_sub(self.pad);
        let last = first + (self.filter - first).min(self.input.saturating_sub(start));
        (start, first, last)
    }
}

/// `CONV_2D` on f32, NHWC input `[n, h, w, ci]` and OHWI filter: per output
/// `total += in * filter` over `(ky, kx, channel)`, then `+ bias`, then
/// `clamp`. Returns `[n, y.out, x.out, co]` values.
pub(crate) fn conv(
    input: &[f32],
    [n, ci]: [usize; 2],
    filter: &[f32],
    bias: Option<&[f32]>,
    co: usize,
    [y, x]: [Axis; 2],
    clamp: impl Fn(f32) -> f32,
) -> Vec<f32> {
    let taps = y.filter * x.filter * ci;
    let mut out = vec![0f32; n * y.out * x.out * co];
    // One block of LANES output channels, transposed to `[tap][lane]` so that
    // a tap is one load. The one buffer this kernel adds; reused per block.
    let mut block = vec![[0f32; LANES]; taps];
    for c0 in (0..co).step_by(LANES) {
        let m = LANES.min(co - c0);
        for l in 0..m {
            let row = &filter[(c0 + l) * taps..][..taps];
            for (t, &v) in block.iter_mut().zip(row) {
                t[l] = v;
            }
        }
        let mut b = [0f32; LANES];
        if let Some(v) = bias {
            b[..m].copy_from_slice(&v[c0..c0 + m]);
        }
        let b = F32x16::from_array(b);
        for image in 0..n {
            for oy in 0..y.out {
                let (iy, ky0, ky1) = y.window(oy);
                let mut ox = 0;
                while ox < x.out {
                    let (ix, kx0, kx1) = x.window(ox);
                    let at = Taps {
                        base: ((image * y.input + iy) * x.input + ix) * ci,
                        row: x.input * ci,
                        rows: (ky0, ky1),
                        cols: (kx0, kx1),
                        width: x.filter,
                        ci,
                    };
                    // PIXELS windows fully inside the row: same taps, inputs a
                    // stride apart.
                    let whole = ox * x.stride >= x.pad
                        && ox + PIXELS <= x.out
                        && ix + (PIXELS - 1) * x.stride + x.filter <= x.input;
                    let mut put = |p: usize, total: F32x16| {
                        let o = &mut out[((image * y.out + oy) * x.out + p) * co + c0..][..m];
                        for (o, v) in o.iter_mut().zip((total + b).to_array()) {
                            *o = clamp(v);
                        }
                    };
                    if whole {
                        let t = at.fold::<PIXELS>(input, &block, x.stride * ci);
                        for (p, t) in t.into_iter().enumerate() {
                            put(ox + p, t);
                        }
                        ox += PIXELS;
                    } else {
                        let [t] = at.fold::<1>(input, &block, 0);
                        put(ox, t);
                        ox += 1;
                    }
                }
            }
        }
    }
    out
}

/// The in-image taps of one window: where its first input lies and which
/// filter rows and columns take part.
struct Taps {
    base: usize,
    row: usize,
    rows: (usize, usize),
    cols: (usize, usize),
    width: usize,
    ci: usize,
}

impl Taps {
    /// The totals of `P` windows whose inputs lie `apart` floats apart.
    #[inline(always)]
    fn fold<const P: usize>(
        &self,
        input: &[f32],
        block: &[[f32; LANES]],
        apart: usize,
    ) -> [F32x16; P] {
        let mut total = [F32x16::splat(0.0); P];
        let len = (self.cols.1 - self.cols.0) * self.ci;
        for ky in self.rows.0..self.rows.1 {
            let from = self.base + (ky - self.rows.0) * self.row;
            // The in-image taps of a filter row are contiguous in both.
            let x: [&[f32]; P] = std::array::from_fn(|p| &input[from + p * apart..][..len]);
            let w = &block[(ky * self.width + self.cols.0) * self.ci..][..len];
            for (k, w) in w.iter().enumerate() {
                let w = F32x16::from_array(*w);
                for p in 0..P {
                    // A rounded product, then a rounded sum: no FMA here.
                    total[p] += F32x16::splat(x[p][k]) * w;
                }
            }
        }
        total
    }
}

/// `DEPTHWISE_CONV_2D` on f32 with multiplier 1, NHWC input `[n, h, w, c]` and
/// `[1, fh, fw, c]` filter: per output `total += in * filter` over `(ky, kx)`,
/// then `+ bias`, then `clamp`.
pub(crate) fn depthwise(
    input: &[f32],
    [n, c]: [usize; 2],
    filter: &[f32],
    bias: Option<&[f32]>,
    [y, x]: [Axis; 2],
    clamp: impl Fn(f32) -> f32,
) -> Vec<f32> {
    let mut out = vec![0f32; n * y.out * x.out * c];
    for (pixel, o) in out.chunks_exact_mut(c.max(1)).enumerate() {
        let (oy, ox) = (pixel / x.out % y.out, pixel % x.out);
        let image = pixel / (y.out * x.out);
        let (iy, ky0, ky1) = y.window(oy);
        let (ix, kx0, kx1) = x.window(ox);
        let base = ((image * y.input + iy) * x.input + ix) * c;
        // Input and filter offset of tap `(ky, kx)`, channel 0.
        let tap = |ky: usize, kx: usize| {
            (
                base + ((ky - ky0) * x.input + (kx - kx0)) * c,
                (ky * x.filter + kx) * c,
            )
        };
        let (blocks, rest) = o.as_chunks_mut::<LANES>();
        let tail = blocks.len() * LANES;
        for (i, o) in blocks.iter_mut().enumerate() {
            let ch = i * LANES;
            let mut total = F32x16::splat(0.0);
            for ky in ky0..ky1 {
                for kx in kx0..kx1 {
                    let (i, w) = tap(ky, kx);
                    total += F32x16::from_slice(&input[i + ch..][..LANES])
                        * F32x16::from_slice(&filter[w + ch..][..LANES]);
                }
            }
            let b = bias.map_or(F32x16::splat(0.0), |b| {
                F32x16::from_slice(&b[ch..][..LANES])
            });
            *o = (total + b).to_array().map(&clamp);
        }
        for (i, o) in rest.iter_mut().enumerate() {
            let ch = tail + i;
            let mut total = 0f32;
            for ky in ky0..ky1 {
                for kx in kx0..kx1 {
                    let (i, w) = tap(ky, kx);
                    total += input[i + ch] * filter[w + ch];
                }
            }
            *o = clamp(total + bias.map_or(0.0, |b| b[ch]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    //! Against the element-by-element loops these kernels replaced.
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Mixed magnitudes, so a reordered sum rounds differently.
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * [1.0, 1e-3, 300.0][(s >> 5) as usize % 3]
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    /// The flat operand index of every output position, by division.
    fn index(out: &[usize], shape: &[usize]) -> Vec<usize> {
        let coord = |flat: usize, d: usize| flat / out[d + 1..].iter().product::<usize>() % out[d];
        let lead = out.len() - shape.len();
        (0..out.iter().product())
            .map(|flat| {
                shape.iter().enumerate().fold(0, |i, (d, &n)| {
                    i * n + if n == 1 { 0 } else { coord(flat, lead + d) }
                })
            })
            .collect()
    }

    #[test]
    fn zip_map_reads_the_element_the_index_names() {
        let shapes: [&[usize]; 17] = [
            &[],
            &[1],
            &[4],
            &[5, 4],
            &[5, 1],
            &[1, 4],
            &[1, 1],
            &[3, 5, 4],
            &[3, 1, 4],
            &[3, 5, 1],
            &[1, 5, 4],
            &[3, 1, 1],
            &[1, 5, 1],
            &[2, 3, 5, 4],
            &[2, 1, 5, 1],
            &[1, 3, 1, 4],
            &[2, 3, 1, 1],
        ];
        let ids = |s: &[usize]| (0..s.iter().product()).collect::<Vec<usize>>();
        let mut pairs = 0;
        for a in shapes {
            for b in shapes {
                let got = zip_map((&ids(a), a), (&ids(b), b), |x, y| (x, y)).expect("broadcast");
                let want: Vec<_> = index(&got.0, a).into_iter().zip(index(&got.0, b)).collect();
                assert_eq!(got.1, want, "{a:?} with {b:?}");
                pairs += usize::from(got.1.len() > a.len().max(b.len()));
            }
        }
        assert!(pairs > 200, "{pairs} pairs with something to broadcast");
    }

    #[test]
    fn zip_map_refuses_and_handles_empty() {
        let v = [1f32; 6];
        assert!(zip_map((&v, &[2, 3]), (&v[..2], &[2]), |a, b| a + b).is_err());
        assert!(zip_map((&v[..5], &[2, 3]), (&v[..3], &[3]), |a, b| a + b).is_err());
        let (shape, data) = zip_map((&v[..0], &[0, 3]), (&v[..3], &[3]), |a, b| a + b).unwrap();
        assert_eq!((shape, data.len()), (vec![0, 3], 0));
    }

    fn axis(input: usize, filter: usize, stride: usize, same: bool) -> Axis {
        let p = if same { Padding::Same } else { Padding::Valid };
        Axis::new(p, input, filter, stride).expect("fits")
    }

    /// The in-image `(tap, input position)` pairs of output `o`.
    fn taps(a: Axis, o: usize) -> Vec<(usize, usize)> {
        (0..a.filter)
            .filter_map(|k| {
                let i = (o * a.stride + k).checked_sub(a.pad)?;
                (i < a.input).then_some((k, i))
            })
            .collect()
    }

    /// `(h, w, fh, fw, stride, same)`: 1x1, edges, strides, a filter larger
    /// than the image, one pixel, and widths around the pixel block.
    const WINDOWS: [(usize, usize, usize, usize, usize, bool); 9] = [
        (5, 9, 1, 1, 1, false),
        (6, 11, 3, 3, 1, true),
        (7, 13, 3, 3, 2, true),
        (8, 8, 2, 2, 2, false),
        (3, 4, 5, 5, 1, true),
        (9, 6, 5, 3, 2, true),
        (1, 1, 1, 1, 1, true),
        (4, 3, 1, 3, 1, true),
        (2, 17, 2, 4, 3, false),
    ];

    #[test]
    fn conv_equals_the_element_loop_bit_for_bit() {
        for (h, w, fh, fw, s, same) in WINDOWS {
            for (ci, co) in [(1, 1), (3, 16), (5, 17), (16, 40)] {
                for n in [1, 2] {
                    let (y, x) = (axis(h, fh, s, same), axis(w, fw, s, same));
                    let input = noise(n * h * w * ci, 1);
                    let filter = noise(co * fh * fw * ci, 2);
                    let bias = noise(co, 3);
                    for bias in [None, Some(&bias[..])] {
                        let relu = |v: f32| v.max(0.0);
                        let got = conv(&input, [n, ci], &filter, bias, co, [y, x], relu);
                        let mut want = Vec::new();
                        for b in 0..n {
                            for oy in 0..y.out {
                                for ox in 0..x.out {
                                    for c in 0..co {
                                        let mut t = 0f32;
                                        for (ky, iy) in taps(y, oy) {
                                            for (kx, ix) in taps(x, ox) {
                                                for k in 0..ci {
                                                    t += input[((b * h + iy) * w + ix) * ci + k]
                                                        * filter
                                                            [((c * fh + ky) * fw + kx) * ci + k];
                                                }
                                            }
                                        }
                                        want.push(relu(t + bias.map_or(0.0, |b| b[c])));
                                    }
                                }
                            }
                        }
                        assert!(
                            bits(&got) == bits(&want),
                            "{h}x{w} filter {fh}x{fw} stride {s} {ci}->{co} n {n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn depthwise_equals_the_element_loop_bit_for_bit() {
        for (h, w, fh, fw, s, same) in WINDOWS {
            for c in [1, 16, 19, 40] {
                for n in [1, 2] {
                    let (y, x) = (axis(h, fh, s, same), axis(w, fw, s, same));
                    let input = noise(n * h * w * c, 4);
                    let filter = noise(fh * fw * c, 5);
                    let bias = noise(c, 6);
                    for bias in [None, Some(&bias[..])] {
                        let got = depthwise(&input, [n, c], &filter, bias, [y, x], |v| v);
                        let mut want = Vec::new();
                        for b in 0..n {
                            for oy in 0..y.out {
                                for ox in 0..x.out {
                                    for ch in 0..c {
                                        let mut t = 0f32;
                                        for (ky, iy) in taps(y, oy) {
                                            for (kx, ix) in taps(x, ox) {
                                                t += input[((b * h + iy) * w + ix) * c + ch]
                                                    * filter[(ky * fw + kx) * c + ch];
                                            }
                                        }
                                        want.push(t + bias.map_or(0.0, |b| b[ch]));
                                    }
                                }
                            }
                        }
                        assert!(
                            bits(&got) == bits(&want),
                            "{h}x{w} filter {fh}x{fw} stride {s} channels {c} n {n}"
                        );
                    }
                }
            }
        }
    }
}
