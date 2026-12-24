//! Direct addressing for the float parity kernels and the elementwise ones.
//!
//! The arithmetic is the reference's, operation for operation and in the same
//! order, so results are bit-identical. What changes is where an operand is
//! read: [`Walk`] walks whole lines of both operands in place instead of
//! writing one index per element, and [`conv`] / [`depthwise`] compute one
//! address per filter tap for sixteen output channels
//! (`ndarray::simd::F32x16`) instead of one per channel. Each lane of the
//! vector is one output channel, so no sum is reordered.

use ndarray::hpc::quantized::F16;
use ndarray::simd::{cast_f16_to_f32_batch, F32x16};

use crate::kernels::{broadcast, pad_dim, prelu_f32};
use crate::model::Padding;
use crate::value::{KResult, KernelError};

/// Output channels computed together.
const LANES: usize = 16;
/// Output pixels computed together where the whole filter is inside the image.
const PIXELS: usize = 4;

/// The most dimensions a walk keeps after merging those that form one line. A
/// deliberate limit: it keeps a walk a plain value of fixed size. Only operands
/// of rank 10 and more can exceed it, and they are refused with an error; the
/// face models this crate is checked on have at most rank 4.
const OUTER: usize = 8;

/// How two row-major operands are read for every position of their numpy
/// broadcast: a trailing line along which each is contiguous or constant, and
/// the outer dimensions that move the line's start. A plain value: walking it
/// allocates nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Walk {
    /// Elements per line, and each operand's step along it (0 or 1).
    line: usize,
    step: (usize, usize),
    outer: usize,
    dims: [usize; OUTER],
    a: [usize; OUTER],
    b: [usize; OUTER],
    /// Elements of the first operand, the second and the output.
    pub len: [usize; 3],
}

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

impl Walk {
    /// The broadcast shape of `a` and `b`, and how to walk it.
    ///
    /// # Errors
    /// Shapes that do not broadcast, or more than [`OUTER`] dimensions that do
    /// not merge into the line.
    pub fn new(a: &[usize], b: &[usize]) -> KResult<(Vec<usize>, Self)> {
        let out = broadcast(a, b)
            .ok_or_else(|| KernelError(format!("shapes {a:?} and {b:?} do not broadcast")))?;
        let (sa, sb) = (steps(&out, a), steps(&out, b));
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
        if outer > OUTER {
            return Err(KernelError(format!(
                "{outer} outer dimensions, at most {OUTER}"
            )));
        }
        let first = |v: &[usize]| {
            let mut f = [0; OUTER];
            f[..outer].copy_from_slice(&v[..outer]);
            f
        };
        let count = |s: &[usize]| s.iter().product();
        let walk = Self {
            line: n,
            step: (ta, tb),
            outer,
            dims: first(&out),
            a: first(&sa),
            b: first(&sb),
            len: [count(a), count(b), count(&out)],
        };
        Ok((out, walk))
    }

    /// Refuses operands whose lengths differ from the shapes this walk was made
    /// for. [`Walk::zip`] and [`Walk::fold`] panic on them.
    ///
    /// # Errors
    /// See above.
    pub fn fits(&self, a: usize, b: usize) -> KResult<()> {
        if [a, b] != self.len[..2] {
            return Err(KernelError("operand length differs from its shape".into()));
        }
        Ok(())
    }

    /// The start of every line in both operands, in output order.
    pub fn lines(&self, mut f: impl FnMut(usize, usize)) {
        if self.len[2] == 0 {
            return;
        }
        let mut at = [0; OUTER];
        let (mut i, mut j) = (0, 0);
        loop {
            f(i, j);
            // Next line: advance the innermost outer dimension that has room.
            let Some(d) = (0..self.outer).rev().find(|&d| at[d] + 1 < self.dims[d]) else {
                return;
            };
            at[d] += 1;
            (i, j) = (i + self.a[d], j + self.b[d]);
            for (e, at) in at.iter_mut().enumerate().take(self.outer).skip(d + 1) {
                (i, j) = (i - *at * self.a[e], j - *at * self.b[e]);
                *at = 0;
            }
        }
    }

    /// `out[p] = f(a, b)` for every output position `p`. The operands and the
    /// output must have the lengths this walk was made for.
    pub fn zip<A: Copy, B: Copy, T>(
        &self,
        a: &[A],
        b: &[B],
        out: &mut [T],
        mut f: impl FnMut(A, B) -> T,
    ) {
        assert_eq!([a.len(), b.len(), out.len()], self.len, "operand lengths");
        let n = self.line;
        let mut rest = out;
        self.lines(|i, j| {
            let (o, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            match self.step {
                (0, 0) => o.iter_mut().for_each(|o| *o = f(a[i], b[j])),
                (0, _) => {
                    let x = a[i];
                    for (o, &y) in o.iter_mut().zip(&b[j..j + n]) {
                        *o = f(x, y);
                    }
                }
                (_, 0) => {
                    let y = b[j];
                    for (o, &x) in o.iter_mut().zip(&a[i..i + n]) {
                        *o = f(x, y);
                    }
                }
                _ => {
                    for ((o, &x), &y) in o.iter_mut().zip(&a[i..i + n]).zip(&b[j..j + n]) {
                        *o = f(x, y);
                    }
                }
            }
        });
    }

    /// `sum[slot] += x` for every element of the first operand in its row-major
    /// order, where the second operand's position is the slot.
    pub fn fold<A: Copy, T>(&self, a: &[A], sum: &mut [T], mut add: impl FnMut(&mut T, A)) {
        assert_eq!([a.len(), sum.len()], self.len[..2], "operand lengths");
        self.lines(|i, j| {
            for k in 0..self.line {
                add(&mut sum[j + k * self.step.1], a[i + k * self.step.0]);
            }
        });
    }
}

/// `f(a, b)` for every output position of the numpy broadcast of two
/// row-major operands: the output shape and values ([`Walk::zip`] into a new
/// vector).
///
/// # Errors
/// Shapes that do not broadcast, or an operand shorter than its shape.
pub(crate) fn zip_map<A: Copy, B: Copy, T: Copy + Default>(
    (a, a_shape): (&[A], &[usize]),
    (b, b_shape): (&[B], &[usize]),
    f: impl FnMut(A, B) -> T,
) -> KResult<(Vec<usize>, Vec<T>)> {
    let (out, walk) = Walk::new(a_shape, b_shape)?;
    walk.fits(a.len(), b.len())?;
    let mut data = vec![T::default(); walk.len[2]];
    walk.zip(a, b, &mut data, f);
    Ok((out, data))
}

/// Stored float weights, read in place: f32, or binary16 widened exactly where
/// they are used.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Floats<'a> {
    F32(&'a [f32]),
    F16(&'a [F16]),
}

impl<'a> Floats<'a> {
    /// Elements `at..at + n`: borrowed when they are f32, else widened into
    /// `room[..n]`.
    fn read(self, at: usize, n: usize, room: &'a mut [f32]) -> &'a [f32] {
        match self {
            Floats::F32(v) => &v[at..][..n],
            Floats::F16(v) => {
                let room = &mut room[..n];
                cast_f16_to_f32_batch(&v[at..][..n], room);
                room
            }
        }
    }
}

/// One spatial axis of a window operation: input and filter extent, stride,
/// leading padding and output extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Axis {
    pub input: usize,
    pub filter: usize,
    pub stride: usize,
    pub pad: usize,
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
    pub fn window(self, o: usize) -> (usize, usize, usize) {
        let at = o * self.stride;
        let first = self.pad.saturating_sub(at).min(self.filter);
        let start = (at + first).saturating_sub(self.pad);
        let last = first + (self.filter - first).min(self.input.saturating_sub(start));
        (start, first, last)
    }
}

/// `CONV_2D` on f32, NHWC input `[n, h, w, ci]` and OHWI filter: per output
/// `total += in * filter` over `(ky, kx, channel)`, then `+ bias`, then
/// `act`. Writes `[n, y.out, x.out, co]` values to `out`; `room` holds
/// [`conv_room`] floats whose content does not matter.
#[allow(clippy::too_many_arguments)] // operands, geometry and two caller buffers
pub(crate) fn conv(
    input: &[f32],
    [n, ci]: [usize; 2],
    filter: Floats,
    bias: Option<&[f32]>,
    co: usize,
    [y, x]: [Axis; 2],
    act: impl Fn(usize, F32x16) -> F32x16,
    out: &mut [f32],
    room: &mut [f32],
) {
    let taps = y.filter * x.filter * ci;
    assert_eq!(out.len(), n * y.out * x.out * co, "conv output length");
    // One block of LANES output channels, transposed to `[tap][lane]` so that
    // a tap is one load, then one filter row to widen into.
    let (block, line) = room.split_at_mut(taps * LANES);
    let block = block.as_chunks_mut::<LANES>().0;
    for c0 in (0..co).step_by(LANES) {
        let m = LANES.min(co - c0);
        for l in 0..m {
            let row = filter.read((c0 + l) * taps, taps, line);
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
                        o.copy_from_slice(&act(c0, total + b).to_array()[..m]);
                    };
                    if whole {
                        let t = at.fold::<PIXELS>(input, block, x.stride * ci);
                        for (p, t) in t.into_iter().enumerate() {
                            put(ox + p, t);
                        }
                        ox += PIXELS;
                    } else {
                        let [t] = at.fold::<1>(input, block, 0);
                        put(ox, t);
                        ox += 1;
                    }
                }
            }
        }
    }
}

/// An activation of [`conv`] that is one function of one element.
pub(crate) fn each(f: impl Fn(f32) -> f32) -> impl Fn(usize, F32x16) -> F32x16 {
    move |_, v| F32x16::from_array(v.to_array().map(&f))
}

/// PRELU as an activation: `v >= 0 ? v : v * alpha`, one `alpha` per channel.
/// The operator's own pass over the image, and the register it read, are gone.
pub(crate) fn sloped(alpha: &[f32]) -> impl Fn(usize, F32x16) -> F32x16 + '_ {
    move |c0, v| {
        let a = alpha[c0..].first_chunk().copied().unwrap_or_else(|| {
            let mut a = [0f32; LANES];
            a[..alpha.len() - c0].copy_from_slice(&alpha[c0..]);
            a
        });
        let a = F32x16::from_array(a);
        v.simd_ge(F32x16::splat(0.0)).select(v, v * a)
    }
}

/// `a + b` of two operands of one shape, then [`sloped`] over the last
/// dimension.
pub(crate) fn add_sloped(a: &[f32], b: &[f32], alpha: &[f32], out: &mut [f32]) {
    assert_eq!([a.len(), b.len()], [out.len(); 2], "operand lengths");
    let (c, act) = (alpha.len().max(1), sloped(alpha));
    let rows = a.chunks_exact(c).zip(b.chunks_exact(c));
    for (o, (a, b)) in out.chunks_exact_mut(c).zip(rows) {
        let (o, o_rest) = o.as_chunks_mut::<LANES>();
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
        for (k, (o, (a, b))) in o.iter_mut().zip(a.iter().zip(b)).enumerate() {
            let sum = F32x16::from_array(*a) + F32x16::from_array(*b);
            *o = act(k * LANES, sum).to_array();
        }
        let alpha = &alpha[a.len() * LANES..];
        for (k, o) in o_rest.iter_mut().enumerate() {
            *o = prelu_f32(a_rest[k] + b_rest[k], alpha[k]);
        }
    }
}

/// How many floats [`conv`] needs beside its operands.
pub(crate) fn conv_room(ci: usize, [y, x]: [Axis; 2]) -> usize {
    y.filter * x.filter * ci * (LANES + 1)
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
/// then `+ bias`, then `clamp`. Writes `[n, y.out, x.out, c]` values to `out`;
/// `room` holds [`depthwise_room`] floats whose content does not matter.
#[allow(clippy::too_many_arguments)] // operands, geometry and two caller buffers
pub(crate) fn depthwise(
    input: &[f32],
    [n, c]: [usize; 2],
    filter: Floats,
    bias: Option<&[f32]>,
    [y, x]: [Axis; 2],
    clamp: impl Fn(f32) -> f32,
    out: &mut [f32],
    room: &mut [f32],
) {
    assert_eq!(out.len(), n * y.out * x.out * c, "depthwise output length");
    let taps = y.filter * x.filter * c;
    let filter = filter.read(0, taps, room);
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
}

/// How many floats [`depthwise`] needs to widen a binary16 filter; none for one
/// stored as f32.
pub(crate) fn depthwise_room(c: usize, [y, x]: [Axis; 2]) -> usize {
    y.filter * x.filter * c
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

    /// What a walk cannot hold is an error, not a panic.
    #[test]
    fn a_walk_past_its_dimensions_is_refused() {
        let kept = |rank: usize| {
            let mut to = vec![2; rank];
            to[rank - 1] = 1;
            Walk::new(&vec![2; rank], &to).map(|(_, w)| w.outer)
        };
        assert_eq!(kept(OUTER + 1), Ok(OUTER));
        let e = kept(OUTER + 2).unwrap_err().0;
        assert!(e.contains("9 outer dimensions, at most 8"), "{e}");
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
                        let axes = [y, x];
                        let mut got = vec![f32::NAN; n * y.out * x.out * co];
                        let mut room = vec![f32::NAN; conv_room(ci, axes)];
                        conv(
                            &input,
                            [n, ci],
                            Floats::F32(&filter),
                            bias,
                            co,
                            axes,
                            each(relu),
                            &mut got,
                            &mut room,
                        );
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

    /// The slope applied by the producer is PRELU's own answer, at the edge
    /// cases too, for channel counts around the vector width.
    #[test]
    fn a_slope_in_the_producer_equals_prelu_after_it() {
        for c in [1, 5, 16, 19, 32, 40] {
            let alpha = noise(c, 9);
            let mut a = noise(7 * c, 10);
            let mut b = noise(7 * c, 11);
            for (k, v) in [-0.0, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
                .into_iter()
                .enumerate()
            {
                (a[k], b[k]) = (v, -0.0);
            }
            let want: Vec<f32> = (0..7 * c)
                .map(|i| prelu_f32(a[i] + b[i], alpha[i % c]))
                .collect();
            let mut got = vec![0f32; 7 * c];
            add_sloped(&a, &b, &alpha, &mut got);
            assert_eq!(bits(&got), bits(&want), "{c} channels");
            for c0 in (0..c).step_by(LANES) {
                let v = noise(LANES, 12);
                let mut x = [0f32; LANES];
                x.copy_from_slice(&v);
                let y = sloped(&alpha)(c0, F32x16::from_array(x)).to_array();
                for k in 0..LANES.min(c - c0) {
                    let want = prelu_f32(x[k], alpha[c0 + k]);
                    assert_eq!(y[k].to_bits(), want.to_bits());
                }
            }
        }
    }

    /// Binary16 weights widened inside the kernel give the bits of the same
    /// weights widened before it.
    #[test]
    fn binary16_weights_are_widened_exactly_where_they_are_read() {
        let (y, x) = (axis(7, 3, 2, true), axis(9, 3, 1, true));
        let axes = [y, x];
        let half = |n: usize, seed: u32| -> Vec<F16> {
            noise(n, seed)
                .iter()
                .map(|v| F16((v.to_bits() >> 13) as u16 & 0xBBFF))
                .collect()
        };
        let wide = |v: &[F16]| v.iter().map(|v| v.to_f32()).collect::<Vec<f32>>();
        let id = |v: f32| v;
        let same = |_, v: F32x16| v;
        for (ci, co) in [(5, 17), (16, 32)] {
            let input = noise(7 * 9 * ci, 1);
            let (f, b) = (half(co * 9 * ci, 2), noise(co.max(ci), 3));
            let wf = wide(&f);
            let mut got = vec![vec![0f32; y.out * x.out * co]; 2];
            for (o, f) in got.iter_mut().zip([Floats::F16(&f), Floats::F32(&wf)]) {
                let mut room = vec![f32::NAN; conv_room(ci, axes)];
                conv(
                    &input,
                    [1, ci],
                    f,
                    Some(&b[..co]),
                    co,
                    axes,
                    same,
                    o,
                    &mut room,
                );
            }
            assert!(bits(&got[0]) == bits(&got[1]) && got[0].iter().any(|&v| v != 0.0));
            let (f, b) = (Floats::F16(&f[..9 * ci]), &b[..ci]);
            let mut got = vec![0f32; y.out * x.out * ci];
            let mut room = vec![f32::NAN; depthwise_room(ci, axes)];
            depthwise(&input, [1, ci], f, Some(b), axes, id, &mut got, &mut room);
            let mut want = vec![0f32; y.out * x.out * ci];
            let f = Floats::F32(&wf[..9 * ci]);
            depthwise(&input, [1, ci], f, Some(b), axes, id, &mut want, &mut []);
            assert!(bits(&got) == bits(&want));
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
                        let (filter_in, bias_in) = (Floats::F32(&filter), bias);
                        let mut got = vec![f32::NAN; n * y.out * x.out * c];
                        depthwise(
                            &input,
                            [n, c],
                            filter_in,
                            bias_in,
                            [y, x],
                            |v| v,
                            &mut got,
                            &mut [],
                        );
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
