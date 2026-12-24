//! Planned programs against the interpreter they replace: the same bits, in
//! memory that is allocated once.
//!
//! The graphs here are built in code and cover every planned step: fan-out,
//! residuals, constants in binary16, outputs that alias inputs and constants,
//! loops whose state changes places, and int8 activations held as codes and as
//! Codec9 lanes. Every comparison runs several different inputs through one
//! scratch, with every register overwritten as soon as its last reader is done
//! (`Scratch::poison`), so a value read too late or never written shows.
//!
//! The last test does the same on model files:
//!
//! ```text
//! PROGRAM_MODELS=<a.tflite>,<b.tflite> \
//!   cargo test --release --test program -- --ignored --nocapture
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use lance_graph_tflite::exec::{Hook, Prepared, Reference};
use lance_graph_tflite::kernels::{Config, Math, Rounding};
use lance_graph_tflite::lanes::{Lane, LaneHook};
use lance_graph_tflite::model::{
    decode, Act, Builtin, DType, Model, Op, Options, Padding, Quant, Subgraph, Tensor,
};
use lance_graph_tflite::plan::{check, Live};
use lance_graph_tflite::program::{Arg, File, Ints, Outputs, Program, Scratch};
use lance_graph_tflite::value::{Data, Value};

/// Counts this thread's allocations.
struct Counting;
thread_local!(static CALLS: Cell<usize> = const { Cell::new(0) });

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.set(CALLS.get() + 1);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

// ── graphs ──────────────────────────────────────────────────────────────────

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let unit = |v: u64| (v >> 40) as f32 / (1 << 23) as f32 - 1.0;
        (0..n).map(|_| unit(self.next())).collect()
    }
    fn i8s(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| self.next() as i8).collect()
    }
}

#[derive(Default)]
struct Graph {
    tensors: Vec<Tensor>,
    ops: Vec<Op>,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
}

/// A model under construction; buffer 0 is the empty one.
struct Build {
    graphs: Vec<Graph>,
    buffers: Vec<Vec<u8>>,
}

impl Build {
    fn new(graphs: usize) -> Self {
        Self {
            graphs: (0..graphs).map(|_| Graph::default()).collect(),
            buffers: vec![Vec::new()],
        }
    }

    fn model(&self) -> Model<'_> {
        let graph = |g: &Graph| Subgraph {
            name: String::new(),
            tensors: g.tensors.clone(),
            inputs: g.inputs.clone(),
            outputs: g.outputs.clone(),
            ops: g.ops.clone(),
        };
        Model {
            subgraphs: self.graphs.iter().map(graph).collect(),
            buffers: self.buffers.iter().map(Vec::as_slice).collect(),
        }
    }

    fn at(&mut self, g: usize) -> At<'_> {
        At { b: self, g }
    }
}

/// One subgraph under construction.
struct At<'b> {
    b: &'b mut Build,
    g: usize,
}

impl At<'_> {
    fn tensor(&mut self, dtype: DType, shape: &[i32], q: Option<(&[f32], i64)>) -> i32 {
        let t = &mut self.b.graphs[self.g].tensors;
        t.push(Tensor {
            name: format!("t{}", t.len()),
            dtype,
            shape: shape.to_vec(),
            buffer: 0,
            quant: q.map(|(scale, zp)| Quant {
                scale: scale.to_vec(),
                zero_point: vec![zp; scale.len()],
                dim: 0,
            }),
        });
        t.len() as i32 - 1
    }

    fn input(&mut self, dtype: DType, shape: &[i32], q: Option<(&[f32], i64)>) -> i32 {
        let t = self.tensor(dtype, shape, q);
        self.b.graphs[self.g].inputs.push(t);
        t
    }

    fn bytes(&mut self, dtype: DType, shape: &[i32], q: Option<(&[f32], i64)>, b: Vec<u8>) -> i32 {
        let t = self.tensor(dtype, shape, q);
        self.b.buffers.push(b);
        let buffer = self.b.buffers.len() as u32 - 1;
        self.b.graphs[self.g].tensors[t as usize].buffer = buffer;
        t
    }

    fn f32s(&mut self, shape: &[i32], v: &[f32]) -> i32 {
        let b = v.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.bytes(DType::F32, shape, None, b)
    }

    fn i32s(&mut self, shape: &[i32], v: &[i32]) -> i32 {
        let b = v.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.bytes(DType::I32, shape, None, b)
    }

    fn i8s(&mut self, shape: &[i32], scale: &[f32], zp: i64, v: &[i8]) -> i32 {
        let b = v.iter().map(|&v| v as u8).collect();
        self.bytes(DType::I8, shape, Some((scale, zp)), b)
    }

    /// Binary16 weights behind a DEQUANTIZE, as the float exports store them.
    fn halves(&mut self, shape: &[i32], rng: &mut Rng) -> i32 {
        let n = shape.iter().product::<i32>() as usize;
        let half = |v: f32| {
            (v.to_bits() >> 16) as u16 & 0x8000 | 0x3000 | (v.to_bits() >> 13) as u16 & 0x0BFF
        };
        let b = rng
            .f32s(n)
            .iter()
            .flat_map(|&v| half(v).to_le_bytes())
            .collect();
        let x = self.bytes(DType::F16, shape, None, b);
        self.op(
            Builtin::Dequantize,
            &[x],
            Options::None,
            DType::F32,
            shape,
            None,
        )
    }

    fn op(
        &mut self,
        op: Builtin,
        ins: &[i32],
        options: Options,
        dtype: DType,
        shape: &[i32],
        q: Option<(&[f32], i64)>,
    ) -> i32 {
        let out = self.tensor(dtype, shape, q);
        self.push(op, ins, &[out], options);
        out
    }

    /// A float operator without options.
    fn f(&mut self, op: Builtin, ins: &[i32], shape: &[i32]) -> i32 {
        self.op(op, ins, Options::None, DType::F32, shape, None)
    }

    fn push(&mut self, op: Builtin, ins: &[i32], outs: &[i32], options: Options) {
        self.b.graphs[self.g].ops.push(Op {
            op,
            version: 1,
            inputs: ins.to_vec(),
            outputs: outs.to_vec(),
            options,
        });
    }

    fn outputs(&mut self, outs: &[i32]) {
        self.b.graphs[self.g].outputs = outs.to_vec();
    }
}

const CONV: Options = Options::Conv2d {
    padding: Padding::Same,
    stride: (1, 1),
    act: Act::Relu,
};
const DEPTHWISE: Options = Options::Depthwise {
    padding: Padding::Same,
    stride: (1, 1),
    act: Act::None,
};
const NONE: Options = Options::Elementwise { act: Act::None };
const KEEP: Options = Options::Reducer { keep_dims: true };
const DROP: Options = Options::Reducer { keep_dims: false };

fn pool(padding: Padding, stride: i32, filter: i32) -> Options {
    Options::Pool2d {
        padding,
        stride: (stride, stride),
        filter: (filter, filter),
        act: Act::None,
    }
}

/// A small convolutional network with every float step.
fn floats() -> Build {
    use Builtin as B;
    let mut b = Build::new(1);
    let mut rng = Rng(7);
    let mut g = b.at(0);
    let x = g.input(DType::F32, &[1, 6, 7, 3], None);
    let y = g.input(DType::F32, &[1, 1, 1, 20], None);
    // Residual: `c` is read by the depthwise branch and by the ADD after it.
    let (w, bias) = (
        g.halves(&[20, 3, 3, 3], &mut rng),
        g.halves(&[20], &mut rng),
    );
    let c = g.op(
        B::Conv2d,
        &[x, w, bias],
        CONV,
        DType::F32,
        &[1, 6, 7, 20],
        None,
    );
    let (w, bias) = (
        g.halves(&[1, 3, 3, 20], &mut rng),
        g.halves(&[20], &mut rng),
    );
    let d = g.op(
        B::DepthwiseConv2d,
        &[c, w, bias],
        DEPTHWISE,
        DType::F32,
        &[1, 6, 7, 20],
        None,
    );
    let r = g.op(B::Add, &[c, d], NONE, DType::F32, &[1, 6, 7, 20], None);
    // Fan-out of `r`: PReLU, a pool, the statistics below.
    let alpha = g.halves(&[1, 1, 20], &mut rng);
    let p = g.f(B::Prelu, &[r, alpha], &[1, 6, 7, 20]);
    let m = g.op(
        B::MaxPool2d,
        &[r],
        pool(Padding::Valid, 2, 2),
        DType::F32,
        &[1, 3, 3, 20],
        None,
    );
    // A 1x1 convolution with f32 weights and no bias.
    let w = rng.f32s(5 * 20);
    let w = g.f32s(&[5, 1, 1, 20], &w);
    let n = g.op(
        B::Conv2d,
        &[m, w, -1],
        CONV,
        DType::F32,
        &[1, 3, 3, 5],
        None,
    );
    let pads = g.i32s(&[4, 2], &[0, 0, 1, 2, 0, 1, 0, 3]);
    let n = g.f(B::Pad, &[n, pads], &[1, 6, 4, 8]);
    // Statistics: (r - mean)^2, mean, sqrt, rsqrt, division, and a square of
    // one tensor by itself.
    let axes = g.i32s(&[2], &[1, 2]);
    let mean = g.op(B::Mean, &[r, axes], KEEP, DType::F32, &[1, 1, 1, 20], None);
    let sq = g.f(B::SquaredDifference, &[r, mean], &[1, 6, 7, 20]);
    let var = g.op(B::Mean, &[sq, axes], KEEP, DType::F32, &[1, 1, 1, 20], None);
    let eps = g.halves(&[1], &mut rng);
    let var = g.op(B::Mul, &[var, var], NONE, DType::F32, &[1, 1, 1, 20], None);
    let var = g.op(B::Add, &[eps, var], NONE, DType::F32, &[1, 1, 1, 20], None);
    let var = g.op(B::Mul, &[var, var], NONE, DType::F32, &[1, 1, 1, 20], None);
    let (s, i) = (
        g.f(B::Sqrt, &[var], &[1, 1, 1, 20]),
        g.f(B::Rsqrt, &[var], &[1, 1, 1, 20]),
    );
    let q = g.op(B::Div, &[y, s], NONE, DType::F32, &[1, 1, 1, 20], None);
    let q = g.op(B::Sub, &[q, i], NONE, DType::F32, &[1, 1, 1, 20], None);
    let q = g.f(B::Neg, &[q], &[1, 1, 1, 20]);
    // Movement: transpose, reshape, slices, concatenation, split, pack.
    let perm = g.i32s(&[4], &[0, 3, 1, 2]);
    let t = g.f(B::Transpose, &[p, perm], &[1, 20, 6, 7]);
    let shape = g.i32s(&[3], &[4, 5, 42]);
    let t = g.f(B::Reshape, &[t, shape], &[4, 5, 42]);
    let (lo, hi, by) = (
        g.i32s(&[3], &[3, 0, -2]),
        g.i32s(&[3], &[0, 5, 0]),
        g.i32s(&[3], &[-2, 2, -5]),
    );
    let mask = Options::StridedSlice {
        begin_mask: 0,
        end_mask: 0,
        shrink_axis_mask: 0,
    };
    let u = g.op(
        B::StridedSlice,
        &[t, lo, hi, by],
        mask,
        DType::F32,
        &[2, 3, 8],
        None,
    );
    let axis = g.i32s(&[1], &[1]);
    let u = g.f(B::ReverseV2, &[u, axis], &[2, 3, 8]);
    let join = Options::Concatenation {
        axis: 1,
        act: Act::None,
    };
    let v = g.op(
        B::Concatenation,
        &[u, u, u],
        join,
        DType::F32,
        &[2, 9, 8],
        None,
    );
    let (from, size) = (g.i32s(&[3], &[0, 1, 2]), g.i32s(&[3], &[-1, 8, 6]));
    let v = g.f(B::Slice, &[v, from, size], &[2, 8, 6]);
    let axis = g.i32s(&[], &[2]);
    let halves = [
        g.tensor(DType::F32, &[2, 8, 3], None),
        g.tensor(DType::F32, &[2, 8, 3], None),
    ];
    g.push(
        B::Split,
        &[axis, v],
        &halves,
        Options::Split { num_splits: 2 },
    );
    let two = Options::Pack { count: 2, axis: 2 };
    let k = g.op(
        B::Pack,
        &[halves[1], halves[0]],
        two,
        DType::F32,
        &[2, 8, 2, 3],
        None,
    );
    // FULLY_CONNECTED, the remaining unaries, a reduction without keep_dims.
    let (w, bias) = (rng.f32s(4 * 20), rng.f32s(4));
    let (w, bias) = (g.f32s(&[4, 20], &w), g.f32s(&[4], &bias));
    let fc = Options::FullyConnected {
        act: Act::None,
        keep_num_dims: false,
    };
    let e = g.op(
        B::FullyConnected,
        &[q, w, bias],
        fc,
        DType::F32,
        &[1, 4],
        None,
    );
    let e = g.f(B::Tanh, &[e], &[1, 4]);
    let l = g.f(B::Logistic, &[n], &[1, 6, 4, 8]);
    let l = g.f(B::Relu, &[l], &[1, 6, 4, 8]);
    let z = g.op(B::Sum, &[l, axes], DROP, DType::F32, &[1, 8], None);
    // PReLUs a producer can apply itself: after a convolution, after an
    // addition. And two it must not: the producer's own output is read too, as
    // it is or under another shape.
    let plain = Options::Conv2d {
        padding: Padding::Same,
        stride: (1, 1),
        act: Act::None,
    };
    let small: &[i32] = &[1, 3, 3, 5];
    let mut conv = |g: &mut At| {
        let w = g.halves(&[5, 1, 1, 20], &mut rng);
        let alpha = g.halves(&[1, 1, 5], &mut rng);
        let c = g.op(
            B::Conv2d,
            &[m, w, -1],
            plain.clone(),
            DType::F32,
            small,
            None,
        );
        (c, alpha)
    };
    let (c1, alpha) = conv(&mut g);
    let c1 = g.f(B::Prelu, &[c1, alpha], small);
    let (c2, alpha) = conv(&mut g);
    let both = g.op(B::Add, &[c1, c2], NONE, DType::F32, small, None);
    let both = g.f(B::Prelu, &[both, alpha], small);
    let (c3, alpha) = conv(&mut g);
    let seen = g.f(B::Prelu, &[c3, alpha], small);
    let (c4, alpha) = conv(&mut g);
    let shape = g.i32s(&[3], &[3, 3, 5]);
    let turned = g.f(B::Reshape, &[c4, shape], &[3, 3, 5]);
    let turned = g.f(B::Prelu, &[turned, alpha], &[3, 3, 5]);
    // Outputs that are an input, a constant, another shape of an input, and one
    // tensor twice; `d` is an intermediate that is also an output.
    let shape = g.i32s(&[2], &[-1, 3]);
    let alias = g.f(B::Reshape, &[x, shape], &[42, 3]);
    g.outputs(&[z, e, k, d, y, w, alias, z, both, c3, seen, c4, turned]);
    b
}

const BOOL: DType = DType::Bool;

/// A recurrent graph: `h, prev = tanh(h/2 + x[i] + prev), h`, once inside
/// another loop. The state changes places between trips, `x` and a value made
/// before the loop are read in every trip, and the trip count is an input.
fn recurrent() -> Build {
    use Builtin as B;
    let mut b = Build::new(5);
    let x_shape = [5, 2, 3];
    // Subgraph 1 and 2: the inner loop; 3 and 4: the outer one.
    let one = |g: &mut At, extra: bool| {
        let i = g.input(DType::I32, &[1], None);
        let n = g.input(DType::I32, &[1], None);
        let h = g.input(DType::F32, &[2, 3], None);
        let p = g.input(DType::F32, &[2, 3], None);
        let x = g.input(DType::F32, &x_shape, None);
        let s = g.input(DType::F32, &[2, 3], None);
        let j = extra.then(|| g.input(DType::I32, &[1], None));
        (i, n, h, p, x, s, j)
    };
    let mut g = b.at(1);
    let (i, n, ..) = one(&mut g, false);
    let c = g.op(B::Less, &[i, n], Options::None, BOOL, &[1], None);
    g.outputs(&[c]);

    let mut g = b.at(2);
    let (i, n, h, p, x, s, _) = one(&mut g, false);
    let row = g.op(
        B::Gather,
        &[x, i],
        Options::Gather { axis: 0 },
        DType::F32,
        &[1, 2, 3],
        None,
    );
    let shape = g.i32s(&[2], &[2, 3]);
    let row = g.f(B::Reshape, &[row, shape], &[2, 3]);
    let half = g.f32s(&[1], &[0.5]);
    let a = g.op(B::Mul, &[h, half], NONE, DType::F32, &[2, 3], None);
    let a = g.op(B::Add, &[a, row], NONE, DType::F32, &[2, 3], None);
    let a = g.op(B::Add, &[a, p], NONE, DType::F32, &[2, 3], None);
    let a = g.op(B::Sub, &[a, s], NONE, DType::F32, &[2, 3], None);
    let a = g.f(B::Tanh, &[a], &[2, 3]);
    let step = g.i32s(&[1], &[1]);
    let i = g.op(B::Add, &[i, step], NONE, DType::I32, &[1], None);
    g.outputs(&[i, n, a, h, x, s]);

    let mut g = b.at(3);
    let (.., j) = one(&mut g, true);
    let two = g.i32s(&[1], &[2]);
    let c = g.op(B::Less, &[j.unwrap(), two], Options::None, BOOL, &[1], None);
    g.outputs(&[c]);

    let mut g = b.at(4);
    let (i, n, h, p, x, s, j) = one(&mut g, true);
    let outs: Vec<i32> = [
        (DType::I32, &[1][..]),
        (DType::I32, &[1]),
        (DType::F32, &[2, 3]),
    ]
    .into_iter()
    .chain([
        (DType::F32, &[2, 3][..]),
        (DType::F32, &x_shape),
        (DType::F32, &[2, 3]),
    ])
    .map(|(t, s)| g.tensor(t, s, None))
    .collect();
    let inner = Options::While { cond: 1, body: 2 };
    g.push(B::While, &[i, n, h, p, x, s], &outs, inner);
    let step = g.i32s(&[1], &[1]);
    let j2 = g.op(B::Add, &[j.unwrap(), step], NONE, DType::I32, &[1], None);
    // The second round starts again at 0 with the state left by the first.
    let zero = g.i32s(&[1], &[0]);
    g.outputs(&[zero, outs[1], outs[2], outs[3], outs[4], outs[5], j2]);

    let mut g = b.at(0);
    let n = g.input(DType::I32, &[1], None);
    let h = g.input(DType::F32, &[2, 3], None);
    let x = g.input(DType::F32, &x_shape, None);
    let (zero, start) = (g.i32s(&[1], &[0]), g.f32s(&[2, 3], &[0.25; 6]));
    let s = g.f(B::Neg, &[h], &[2, 3]);
    // Computed before the loop and read only after it.
    let kept = g.f(B::Tanh, &[x], &x_shape);
    let shapes: [(DType, &[i32]); 7] = [
        (DType::I32, &[1]),
        (DType::I32, &[1]),
        (DType::F32, &[2, 3]),
        (DType::F32, &[2, 3]),
        (DType::F32, &x_shape),
        (DType::F32, &[2, 3]),
        (DType::I32, &[1]),
    ];
    let outs = shapes.map(|(t, s)| g.tensor(t, s, None));
    let outer = Options::While { cond: 3, body: 4 };
    g.push(B::While, &[zero, n, h, start, x, s, zero], &outs, outer);
    let axes = g.i32s(&[1], &[0]);
    let kept = g.op(B::Sum, &[kept, axes], DROP, DType::F32, &[2, 3], None);
    let last = g.op(B::Sub, &[outs[2], kept], NONE, DType::F32, &[2, 3], None);
    g.outputs(&[last, outs[3], outs[6], s]);
    b
}

/// Per-tensor quantization.
fn q(scale: &[f32; 1], zp: i64) -> Option<(&[f32], i64)> {
    Some((scale, zp))
}

/// An int8 graph with every int8 step, among them conversions between codes
/// and lanes in both directions and a residual.
fn integers() -> Build {
    use Builtin as B;
    let i8t = DType::I8;
    let mut b = Build::new(1);
    let mut rng = Rng(11);
    let mut g = b.at(0);
    let x = g.input(i8t, &[1, 5, 6, 3], q(&[0.05], -3));
    let scales: Vec<f32> = (0..70).map(|c| 0.002 + 0.0001 * c as f32).collect();
    let w = rng.i8s(70 * 9 * 3);
    let w = g.i8s(&[70, 3, 3, 3], &scales, 0, &w);
    let bias: Vec<i32> = (0..70).map(|c| 40 * c - 900).collect();
    let bias = g.i32s(&[70], &bias);
    let c = g.op(
        B::Conv2d,
        &[x, w, bias],
        CONV,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.02], -100),
    );
    let w = rng.i8s(70 * 70);
    let w = g.i8s(&[70, 1, 1, 70], &[0.001], 0, &w);
    let d = g.op(
        B::Conv2d,
        &[c, w, -1],
        CONV,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.02], 5),
    );
    let r = g.op(B::Add, &[c, d], NONE, i8t, &[1, 5, 6, 70], q(&[0.04], -20));
    let m = g.op(
        B::MaxPool2d,
        &[r],
        pool(Padding::Same, 2, 3),
        i8t,
        &[1, 3, 3, 70],
        q(&[0.04], -20),
    );
    let a = g.op(
        B::AveragePool2d,
        &[d],
        pool(Padding::Valid, 1, 3),
        i8t,
        &[1, 3, 4, 70],
        q(&[0.02], 5),
    );
    let perm = g.i32s(&[4], &[0, 3, 1, 2]);
    let t = g.op(
        B::Transpose,
        &[a, perm],
        Options::None,
        i8t,
        &[1, 70, 3, 4],
        q(&[0.02], 5),
    );
    let axes = g.i32s(&[2], &[1, 2]);
    let mean = g.op(
        B::Mean,
        &[r, axes],
        KEEP,
        i8t,
        &[1, 1, 1, 70],
        q(&[0.03], 7),
    );
    let sq = g.op(
        B::SquaredDifference,
        &[r, mean],
        Options::None,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.1], -128),
    );
    let s = g.op(
        B::Sqrt,
        &[sq],
        Options::None,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.02], -128),
    );
    let i = g.op(
        B::Rsqrt,
        &[sq],
        Options::None,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.02], -128),
    );
    let l = g.op(
        B::Logistic,
        &[s],
        Options::None,
        i8t,
        &[1, 5, 6, 70],
        q(&[1.0 / 256.0], -128),
    );
    let mul = g.op(B::Mul, &[i, l], NONE, i8t, &[1, 5, 6, 70], q(&[0.02], -10));
    let sub = g.op(
        B::Sub,
        &[mul, mean],
        NONE,
        i8t,
        &[1, 5, 6, 70],
        q(&[0.05], 0),
    );
    let by = g.i8s(&[1], &[0.1], 0, &[13]);
    let div = g.op(B::Div, &[sub, by], NONE, i8t, &[1, 5, 6, 70], q(&[0.05], 2));
    let sum = g.op(B::Sum, &[div, axes], DROP, i8t, &[1, 70], q(&[0.5], 3));
    let flat = g.i32s(&[2], &[3, -1]);
    let f = g.op(
        B::Reshape,
        &[m, flat],
        Options::None,
        i8t,
        &[3, 210],
        q(&[0.04], -20),
    );
    let w = rng.i8s(4 * 210);
    let w = g.i8s(&[4, 210], &[0.001], 0, &w);
    let fc = Options::FullyConnected {
        act: Act::Relu,
        keep_num_dims: true,
    };
    let e = g.op(B::FullyConnected, &[f, w], fc, i8t, &[3, 4], q(&[0.03], -8));
    let u = g.op(
        B::Quantize,
        &[e],
        Options::None,
        DType::U8,
        &[3, 4],
        q(&[0.05], 100),
    );
    let back = g.op(
        B::Quantize,
        &[u],
        Options::None,
        i8t,
        &[3, 4],
        q(&[0.04], -1),
    );
    // A second reader of `c` and `d` as codes.
    let again = g.op(B::Mul, &[c, d], NONE, i8t, &[1, 5, 6, 70], q(&[0.05], 0));
    g.outputs(&[sum, t, u, back, d, mul, again]);
    b
}

// ── comparison ──────────────────────────────────────────────────────────────

fn args(values: &[Value]) -> Vec<Arg<'_>> {
    let arg = |v| match v {
        &Value {
            data: Data::F32(ref v),
            ..
        } => Arg::F32(v),
        &Value {
            data: Data::I8(ref v),
            ..
        } => Arg::I8(v),
        &Value {
            data: Data::U8(ref v),
            ..
        } => Arg::U8(v),
        &Value {
            data: Data::I32(ref v),
            ..
        } => Arg::I32(v),
        v => panic!("no input of type {:?}", v.dtype()),
    };
    values.iter().map(arg).collect()
}

/// Every output's shape and bits.
type Outs = Vec<(Vec<usize>, Vec<u32>)>;

fn bits(v: &Value) -> (Vec<usize>, Vec<u32>) {
    let bits = match &v.data {
        Data::F32(v) => v.iter().map(|v| v.to_bits()).collect(),
        Data::I8(v) => v.iter().map(|&v| v as u32).collect(),
        Data::U8(v) => v.iter().map(|&v| u32::from(v)).collect(),
        Data::I32(v) => v.iter().map(|&v| v as u32).collect(),
        d => panic!("{d:?}"),
    };
    (v.shape.clone(), bits)
}

fn planned(p: &Program, o: &Outputs) -> Outs {
    p.outputs()
        .enumerate()
        .map(|(k, port)| {
            let bits = match port.dtype {
                DType::F32 => o.f32(k).unwrap().iter().map(|v| v.to_bits()).collect(),
                DType::I8 => o.i8(k).unwrap().iter().map(|&v| v as u32).collect(),
                DType::U8 => o.u8(k).unwrap().iter().map(|&v| u32::from(v)).collect(),
                DType::I32 => o.i32(k).unwrap().iter().map(|&v| v as u32).collect(),
                d => panic!("{d:?}"),
            };
            (port.shape.clone(), bits)
        })
        .collect()
}

/// Random inputs for the main graph of `m`; the first set is all zero (a ramp
/// for int8).
fn inputs(m: &Model, sets: usize, i32s: std::ops::Range<i32>) -> Vec<Vec<Value>> {
    let g = &m.subgraphs[0];
    let mut rng = Rng(0xFACE);
    let mut set = |zero: bool| {
        let one = |&t: &i32| {
            let t = &g.tensors[t as usize];
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let n = shape.iter().product();
            let span = i32s.len() as u64;
            let data = match t.dtype {
                DType::F32 if zero => Data::F32(vec![0.0; n]),
                DType::F32 => Data::F32(rng.f32s(n)),
                // A ramp: one value everywhere has no spread to divide by.
                DType::I8 if zero => Data::I8((0..n).map(|i| i as i8).collect()),
                DType::I8 => Data::I8(rng.i8s(n)),
                DType::I32 => {
                    let v = |v: u64| i32s.start + if zero { 0 } else { (v % span) as i32 };
                    Data::I32((0..n).map(|_| v(rng.next())).collect())
                }
                d => panic!("{d:?}"),
            };
            Value { shape, data }
        };
        g.inputs.iter().map(one).collect()
    };
    (0..sets).map(|k| set(k == 0)).collect()
}

/// `p` gives the interpreter's bits on every input set, one scratch for all of
/// them, whatever the scratch held before.
fn agrees(p: &Program, want: &[Outs], sets: &[Vec<Value>]) {
    let mut scratch = Scratch::for_program(p);
    for pattern in [None, Some(0xFF), Some(0x55), Some(0), None] {
        scratch.poison(pattern);
        for (k, (x, want)) in sets.iter().zip(want).enumerate() {
            let o = p.run(&mut scratch, &args(x)).expect("run");
            let got = planned(p, &o);
            assert!(got == *want, "input set {k}, pattern {pattern:?}");
        }
    }
}

fn reference(m: &Model, sets: &[Vec<Value>], hook: &mut dyn Hook, r: Rounding) -> Vec<Outs> {
    let p = Prepared::new(m, Config::parity(r)).expect("prepare");
    let run = |x: &Vec<Value>| p.infer(x.clone(), hook).expect("infer");
    let plain = |v: Value| v.decoded().unwrap_or(v);
    let outs: Vec<Vec<Value>> = sets.iter().map(run).collect();
    outs.into_iter()
        .map(|o| o.into_iter().map(|v| bits(&plain(v))).collect())
        .collect()
}

fn compiled(m: &Model, r: Rounding, ints: Ints) -> Program {
    let p = Program::compile(m, Config::parity(r), ints).expect("compile");
    // The layout, checked again from what the program reports.
    for file in File::ALL {
        let of = || p.registers().iter().filter(|r| r.file == file);
        let lives: Vec<Live> = of()
            .map(|r| Live {
                len: r.len,
                first: r.first,
                last: r.last,
            })
            .collect();
        let at: Vec<usize> = of().map(|r| r.at).collect();
        let cells = p.capacity().cells(file);
        assert_eq!(
            check(&lives, &at, cells, 64 / file.bytes()),
            Ok(()),
            "{file:?}"
        );
    }
    p
}

// ── tests ───────────────────────────────────────────────────────────────────

#[test]
fn a_float_graph_keeps_every_bit_in_reused_memory() {
    let b = floats();
    let m = b.model();
    let sets = inputs(&m, 4, 0..1);
    let want = reference(&m, &sets, &mut Reference, Rounding::Double);
    assert_ne!(want[1], want[2], "the inputs matter");
    let p = compiled(&m, Rounding::Double, Ints::Codes);
    agrees(&p, &want, &sets);

    // Five PReLUs in the graph; two are applied by the step before them.
    let steps = format!("{p:?}");
    assert_eq!(steps.matches("slope: Some").count(), 2);
    assert_eq!(steps.matches("Prelu {").count(), 3);

    let f = p.footprint();
    let all: usize = p.registers().iter().map(|r| r.len * r.file.bytes()).sum();
    assert!(
        2 * f.capacity < all,
        "{} of {all} bytes: reused",
        f.capacity
    );
    assert_eq!(f.live + f.alignment + f.fragmentation, f.capacity);
    let files = File::ALL.map(|f| p.capacity().cells(f) > 0);
    assert_eq!(files, [true, false, false, false, false], "f32 only");
}

/// A producer takes one slope. The second of two PReLUs in a row stays a step
/// of its own and leaves the first one's slope alone.
#[test]
fn a_second_prelu_does_not_replace_the_slope_of_the_first() {
    let mut b = Build::new(1);
    let mut g = b.at(0);
    let shape: &[i32] = &[1, 2, 2, 3];
    let x = g.input(DType::F32, shape, None);
    let w = g.f32s(&[3, 1, 1, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    let conv = Options::Conv2d {
        padding: Padding::Same,
        stride: (1, 1),
        act: Act::None,
    };
    let made = [
        g.op(Builtin::Conv2d, &[x, w, -1], conv, DType::F32, shape, None),
        g.op(Builtin::Add, &[x, x], NONE, DType::F32, shape, None),
    ];
    let slopes = [
        g.f32s(&[1, 1, 3], &[0.5; 3]),
        g.f32s(&[1, 1, 3], &[0.25; 3]),
    ];
    let outs = made.map(|y| {
        slopes
            .iter()
            .fold(y, |y, &a| g.f(Builtin::Prelu, &[y, a], shape))
    });
    g.outputs(&outs);
    let m = b.model();
    let sets = inputs(&m, 3, 0..1);
    let want = reference(&m, &sets, &mut Reference, Rounding::Double);
    let p = compiled(&m, Rounding::Double, Ints::Codes);
    let steps = format!("{p:?}");
    assert_eq!(steps.matches("slope: Some").count(), 2);
    assert_eq!(steps.matches("Prelu {").count(), 2);
    agrees(&p, &want, &sets);
}

#[test]
fn loops_keep_their_state_and_what_they_read() {
    let b = recurrent();
    let m = b.model();
    // 0..=5 trips; the all-zero set makes none.
    let sets = inputs(&m, 9, 0..6);
    let trips: Vec<i32> = sets.iter().map(|s| s[0].i32().unwrap()[0]).collect();
    assert!(
        trips.contains(&0) && trips.iter().any(|&t| t > 2),
        "{trips:?}"
    );
    let want = reference(&m, &sets, &mut Reference, Rounding::Double);
    agrees(&compiled(&m, Rounding::Double, Ints::Codes), &want, &sets);
}

#[test]
fn an_integer_graph_gives_the_same_codes_in_both_representations() {
    let b = integers();
    let m = b.model();
    let sets = inputs(&m, 4, 0..1);
    for (r, lane) in [
        (Rounding::Double, Lane::ResidentDouble),
        (Rounding::Single, Lane::ResidentSingle),
    ] {
        let want = reference(&m, &sets, &mut Reference, r);
        assert_eq!(want, reference(&m, &sets, &mut LaneHook::new(lane), r));
        let codes = compiled(&m, r, Ints::Codes);
        assert_eq!(codes.conversions(), (0, 0));
        agrees(&codes, &want, &sets);
        let lanes = compiled(&m, r, Ints::Codec9);
        agrees(&lanes, &want, &sets);
        // Integer-native: not one f32 register in either.
        for p in [&codes, &lanes] {
            assert_eq!(p.capacity().cells(File::F32), 0);
        }
        assert!(lanes.capacity().cells(File::Plane) > 0);
        // The interpreter converts per reader, the plan once per value.
        let mut hook = LaneHook::new(lane);
        reference(&m, &sets[..1], &mut hook, r);
        let (e, d) = lanes.conversions();
        // It hands out resident outputs, the plan int8 codes: `t` and `d`.
        let resident_outputs = 2;
        let interpreter = hook.transitions.total() + resident_outputs;
        assert!(e > 0 && d > 0 && e + d < interpreter);
    }
}

#[test]
fn a_run_allocates_nothing() {
    for (b, ints) in [
        (floats(), Ints::Codes),
        (recurrent(), Ints::Codes),
        (integers(), Ints::Codes),
        (integers(), Ints::Codec9),
    ] {
        let m = b.model();
        let sets = inputs(&m, 3, 3..5);
        let p = compiled(&m, Rounding::Double, ints);
        let mut scratch = Scratch::for_program(&p);
        for x in &sets {
            let x = args(x);
            let before = CALLS.get();
            p.run(&mut scratch, &x).expect("run");
            assert_eq!(CALLS.get() - before, 0, "the first run included");
        }
        // The counter counts: the interpreter allocates.
        let before = CALLS.get();
        reference(&m, &sets[..1], &mut Reference, Rounding::Double);
        assert!(CALLS.get() > before + 20);
    }
}

#[test]
fn one_program_runs_in_many_contexts_at_once() {
    fn shared<T: Send + Sync>(_: &T) {}
    let b = floats();
    let m = b.model();
    let sets = inputs(&m, 8, 0..1);
    let want = reference(&m, &sets, &mut Reference, Rounding::Double);
    let p = compiled(&m, Rounding::Double, Ints::Codes);
    shared(&p);
    std::thread::scope(|s| {
        for (x, want) in sets.iter().zip(&want) {
            let p = &p;
            s.spawn(move || {
                let mut scratch = Scratch::for_program(p);
                for _ in 0..20 {
                    let o = p.run(&mut scratch, &args(x)).expect("run");
                    assert!(planned(p, &o) == *want);
                }
            });
        }
    });
}

#[test]
fn programs_in_turn_share_one_scratch() {
    let (a, b) = (floats(), integers());
    let (a, b) = (a.model(), b.model());
    let (xa, xb) = (inputs(&a, 3, 0..1), inputs(&b, 3, 0..1));
    let wa = reference(&a, &xa, &mut Reference, Rounding::Double);
    let wb = reference(&b, &xb, &mut Reference, Rounding::Double);
    let pa = compiled(&a, Rounding::Double, Ints::Codes);
    let pb = compiled(&b, Rounding::Double, Ints::Codec9);
    let mut scratch = Scratch::for_all(&[&pa, &pb]);
    assert_eq!(scratch.capacity(), pa.capacity().max(pb.capacity()));
    for k in 0..3 {
        // The outputs of one are gone before the other starts; the borrow of
        // `scratch` in `Outputs` is what makes that a compile error otherwise.
        let got = planned(&pa, &pa.run(&mut scratch, &args(&xa[k])).unwrap());
        assert!(got == wa[k]);
        let got = planned(&pb, &pb.run(&mut scratch, &args(&xb[k])).unwrap());
        assert!(got == wb[k]);
    }
}

#[test]
fn what_does_not_fit_is_refused_before_it_runs() {
    let (a, b) = (floats(), recurrent());
    let (a, b) = (a.model(), b.model());
    let (pa, pb) = (
        compiled(&a, Rounding::Double, Ints::Codes),
        compiled(&b, Rounding::Double, Ints::Codes),
    );
    let x = inputs(&a, 1, 0..1).remove(0);
    let refused = |r: Result<Outputs, lance_graph_tflite::value::KernelError>, what: &str| {
        let e = r.expect_err(what).0;
        assert!(e.contains(what), "{e}");
    };
    refused(
        pa.run(&mut Scratch::for_program(&pb), &args(&x)),
        "cells of",
    );
    let mut scratch = Scratch::for_program(&pa);
    refused(pa.run(&mut scratch, &args(&x)[..1]), "1 inputs for 2");
    let short = [0f32; 5];
    refused(
        pa.run(&mut scratch, &[Arg::F32(&short), args(&x)[1]]),
        "input 0",
    );
    let codes = [0i8; 126];
    refused(
        pa.run(&mut scratch, &[Arg::I8(&codes), args(&x)[1]]),
        "input 0",
    );
    assert!(pa.run(&mut scratch, &args(&x)).is_ok(), "and still runs");

    // A shape that is only known by running: at compile time.
    let mut g = Build::new(1);
    let mut s = g.at(0);
    let x = s.input(DType::F32, &[2, 3], None);
    let shape = s.input(DType::I32, &[2], None);
    let y = s.f(Builtin::Reshape, &[x, shape], &[3, 2]);
    s.outputs(&[y]);
    let e = Program::compile(&g.model(), Config::parity(Rounding::Double), Ints::Codes);
    assert!(e.unwrap_err().0.contains("decides a shape"));
    let mut g = Build::new(1);
    let mut s = g.at(0);
    let x = s.input(DType::F32, &[-1, 3], None);
    s.outputs(&[x]);
    let e = Program::compile(&g.model(), Config::parity(Rounding::Double), Ints::Codes);
    assert!(e.unwrap_err().0.contains("dynamic shape"));
    // The improved float lane has no plan.
    let improved = Config {
        rounding: Rounding::Double,
        math: Math::Improved,
    };
    assert!(Program::compile(&a, improved, Ints::Codes).is_err());
}

/// The interpreter takes values as they come: one with fewer elements than its
/// shape says is an error, not a panic.
#[test]
fn a_value_shorter_than_its_shape_is_refused_by_the_interpreter() {
    use Builtin as B;
    let codes = q(&[0.25], 0);
    let mut checked = 0;
    for (op, dtype) in [
        (B::Add, DType::F32),
        (B::Div, DType::F32),
        (B::Mean, DType::F32),
        (B::Div, DType::I8),
        (B::Mean, DType::I8),
    ] {
        let quant = codes.filter(|_| dtype == DType::I8);
        let mut b = Build::new(1);
        let mut g = b.at(0);
        let x = g.input(dtype, &[2, 3], quant);
        let y = if op == B::Mean {
            let axes = g.i32s(&[1], &[1]);
            g.op(op, &[x, axes], KEEP, dtype, &[2, 1], quant)
        } else {
            g.op(op, &[x, x], NONE, dtype, &[2, 3], quant)
        };
        g.outputs(&[y]);
        let m = b.model();
        let p = Prepared::new(&m, Config::parity(Rounding::Double)).unwrap();
        for (n, fits) in [(6, true), (5, false)] {
            let data = match dtype {
                DType::F32 => Data::F32(vec![1.0; n]),
                _ => Data::I8(vec![4; n]),
            };
            let x = Value {
                shape: vec![2, 3],
                data,
            };
            let got = p.infer(vec![x], &mut Reference);
            assert_eq!(got.is_ok(), fits, "{op:?} {dtype:?} on {n} elements");
            checked += 1;
        }
    }
    assert_eq!(checked, 10);
}

#[test]
fn a_code_outside_a_kernels_domain_is_refused_as_by_the_interpreter() {
    // SQRT of int8 with zero point 0 has no answer below 0; DIV none by 0.
    let mut b = Build::new(1);
    let mut g = b.at(0);
    let q = Some((&[0.25f32][..], 0));
    let x = g.input(DType::I8, &[4], q);
    let y = g.input(DType::I8, &[4], q);
    let s = g.op(Builtin::Sqrt, &[x], Options::None, DType::I8, &[4], q);
    let d = g.op(Builtin::Div, &[s, y], NONE, DType::I8, &[4], q);
    g.outputs(&[d]);
    let m = b.model();
    let p = compiled(&m, Rounding::Double, Ints::Codes);
    let old = Prepared::new(&m, Config::parity(Rounding::Double)).unwrap();
    let mut scratch = Scratch::for_program(&p);
    let mut answers = 0;
    for (x, y) in [
        ([4, 9, 0, 1], [4, 4, 4, 4]),
        ([4, -1, 0, 1], [4; 4]),
        ([4; 4], [4, 0, 4, 4]),
    ] {
        let v = |v: [i8; 4]| Value {
            shape: vec![4],
            data: Data::I8(v.to_vec()),
        };
        let x = [v(x), v(y)];
        let want = old.infer(x.to_vec(), &mut Reference);
        let got = p.run(&mut scratch, &args(&x));
        assert_eq!(want.is_ok(), got.is_ok());
        if let (Ok(want), Ok(got)) = (want, got) {
            assert_eq!(want[0].i8().unwrap(), got.i8(0).unwrap());
            answers += 1;
        }
    }
    assert_eq!(answers, 1);
}

#[test]
fn a_loop_that_does_not_end_is_an_error() {
    let mut b = Build::new(3);
    let mut g = b.at(1);
    g.input(DType::I32, &[1], None);
    let one = g.i32s(&[1], &[1]);
    let zero = g.i32s(&[1], &[0]);
    let c = g.op(Builtin::Less, &[zero, one], Options::None, BOOL, &[1], None);
    g.outputs(&[c]);
    let mut g = b.at(2);
    let x = g.input(DType::I32, &[1], None);
    g.outputs(&[x]);
    let mut g = b.at(0);
    let x = g.input(DType::I32, &[1], None);
    let y = g.tensor(DType::I32, &[1], None);
    g.push(
        Builtin::While,
        &[x],
        &[y],
        Options::While { cond: 1, body: 2 },
    );
    g.outputs(&[y]);
    let p = compiled(&b.model(), Rounding::Double, Ints::Codes);
    let mut scratch = Scratch::for_program(&p);
    let e = p.run(&mut scratch, &[Arg::I32(&[7])]).unwrap_err();
    assert!(e.0.contains("exceeded"), "{}", e.0);
}

#[test]
#[ignore = "needs model files (PROGRAM_MODELS)"]
fn model_files_keep_every_bit() {
    let paths = std::env::var("PROGRAM_MODELS").expect("PROGRAM_MODELS");
    let files: Vec<Vec<u8>> = paths
        .split(',')
        .map(|p| std::fs::read(p).expect(p))
        .collect();
    let models: Vec<Model> = files.iter().map(|b| decode(b).expect("decode")).collect();
    let mut programs = Vec::new();
    let mut runs = Vec::new();
    for (path, m) in paths.split(',').zip(&models) {
        let sets = inputs(m, 4, 0..1);
        let want = reference(m, &sets, &mut Reference, Rounding::Double);
        let g = &m.subgraphs[0];
        let int = |&t: &i32| g.tensors[t as usize].dtype == DType::I8;
        for ints in [Ints::Codes, Ints::Codec9] {
            let p = compiled(m, Rounding::Double, ints);
            agrees(&p, &want, &sets);
            let mut scratch = Scratch::for_program(&p);
            let x = args(&sets[1]);
            let before = CALLS.get();
            p.run(&mut scratch, &x).expect("run");
            assert_eq!(CALLS.get(), before, "a run allocates nothing");
            if g.inputs.iter().all(int) {
                assert_eq!(p.capacity().cells(File::F32), 0, "no f32 register");
                let want = reference(
                    m,
                    &sets,
                    &mut LaneHook::new(Lane::ResidentDouble),
                    Rounding::Double,
                );
                agrees(&p, &want, &sets);
            }
            let name = path.rsplit('/').next().unwrap();
            println!("{name} {ints:?}: {} steps, {:?}", p.steps(), p.footprint());
            programs.push(p);
            runs.push((sets.clone(), want.clone()));
        }
    }
    // All of them in turn in one scratch, and at once in one each.
    let all: Vec<&Program> = programs.iter().collect();
    let mut scratch = Scratch::for_all(&all);
    scratch.poison(Some(0x55));
    println!("shared: {} bytes", scratch.capacity().bytes());
    for k in 0..4 {
        for (p, (x, want)) in programs.iter().zip(&runs) {
            let o = p.run(&mut scratch, &args(&x[k])).expect("run");
            assert!(planned(p, &o) == want[k]);
        }
    }
    std::thread::scope(|s| {
        for (p, (x, want)) in programs.iter().zip(&runs) {
            s.spawn(move || {
                let mut scratch = Scratch::for_program(p);
                for (x, want) in x.iter().zip(want) {
                    let o = p.run(&mut scratch, &args(x)).expect("run");
                    assert!(planned(p, &o) == *want);
                }
            });
        }
    });
}
