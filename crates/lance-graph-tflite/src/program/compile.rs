//! From a decoded model to steps over registers.

use std::collections::HashMap;

use super::{At, Capacity, Codes, Const, Do, File, Ints, LaneReg, Move, Port, Program, Register};
use super::{Table, TableOut, Window, DEPTH};
use crate::direct::{self, Axis, Walk};
use crate::exec::Site;
use crate::kernels::{self, act_range, q1, Config, Operand};
use crate::kernels::{AddI8, ConvI8, FcI8, MulI8, Pool, Reduce};
use crate::kernels_i8::{DivI8, ReduceI8, SquaredDifferenceI8};
use crate::model::{Act, Builtin, DType, Model, Op, Options, Tensor};
use crate::value::{err, Data, KResult, KernelError, Value};
use ndarray::hpc::quantized::F16;

/// A tensor while compiling: its shape and every place its value is held.
#[derive(Debug, Clone)]
struct Val {
    shape: Vec<usize>,
    dtype: DType,
    /// Its value, when that is known without running anything.
    known: Option<Value>,
    /// Names the constant, so that one constant is stored once.
    key: Site,
    plain: Option<At>,
    lanes: Option<LaneReg>,
}

impl Val {
    fn new(shape: Vec<usize>, dtype: DType, plain: At) -> Self {
        Self {
            shape,
            dtype,
            known: None,
            key: (0, 0),
            plain: Some(plain),
            lanes: None,
        }
    }

    fn cells(&self) -> usize {
        self.shape.iter().product()
    }
}

struct Compiler<'m> {
    model: &'m Model<'m>,
    config: Config,
    ints: Ints,
    site: Site,
    depth: usize,
    program: Program,
    interned: HashMap<(Site, bool), usize>,
}

fn static_shape(t: &Tensor) -> KResult<Vec<usize>> {
    let shape = t.shape.iter().map(|&d| usize::try_from(d));
    shape.collect::<Result<_, _>>().map_err(|_| {
        KernelError(format!(
            "tensor '{}' has a dynamic shape {:?}",
            t.name, t.shape
        ))
    })
}

/// The steps and registers of `model`; no register has an address yet.
pub(super) fn steps(model: &Model, config: Config, ints: Ints) -> KResult<Program> {
    let mut c = Compiler {
        model,
        config,
        ints,
        site: (0, 0),
        depth: 0,
        program: Program {
            steps: Vec::new(),
            registers: Vec::new(),
            constants: Vec::new(),
            tables: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            capacity: Capacity::default(),
            layouts: Vec::new(),
        },
        interned: HashMap::new(),
    };
    c.main()?;
    Ok(c.program)
}

impl Compiler<'_> {
    fn main(&mut self) -> KResult<()> {
        let g = &self.model.subgraphs[0];
        let mut ins = Vec::new();
        for (k, &ti) in g.inputs.iter().enumerate() {
            let t = &g.tensors[ti as usize];
            let shape = static_shape(t)?;
            File::of(t.dtype)?;
            if t.dtype == DType::Bool {
                return err("a boolean model input");
            }
            self.program.inputs.push(Port {
                dtype: t.dtype,
                shape: shape.clone(),
            });
            ins.push(Val::new(shape, t.dtype, At::Input(k)));
        }
        let outs = self.graph(0, ins)?;
        for mut v in outs {
            let r = match self.plain(&mut v)? {
                At::Reg(r) => r,
                // An output that is an input or a constant is copied out.
                at => self.copied(&v, at)?,
            };
            let port = Port {
                dtype: v.dtype,
                shape: v.shape,
            };
            self.program.outputs.push((port, r));
        }
        let end = self.program.steps.len();
        for (_, r) in &self.program.outputs {
            self.program.registers[*r].last = end;
        }
        Ok(())
    }

    fn register(&mut self, file: File, len: usize) -> usize {
        self.program.registers.push(Register {
            file,
            at: 0,
            len,
            first: usize::MAX,
            last: 0,
            site: self.site,
        });
        self.program.registers.len() - 1
    }

    fn lane_register(&mut self, len: usize, zp: i32) -> LaneReg {
        LaneReg {
            mag: self.register(File::U8, len),
            pos: self.register(File::Plane, len.div_ceil(64)),
            zp,
        }
    }

    /// Append a step that reads and writes these registers.
    fn emit(&mut self, step: Do, reads: &[At], writes: &[usize]) {
        let now = self.program.steps.len();
        let read = reads.iter().filter_map(|a| match a {
            At::Reg(r) => Some(r),
            _ => None,
        });
        for &r in read.chain(writes) {
            let r = &mut self.program.registers[r];
            r.first = r.first.min(now);
            r.last = r.last.max(now);
        }
        self.program.steps.push(step);
    }

    /// A new register holding a copy of `v`, read at `at`.
    fn copied(&mut self, v: &Val, at: At) -> KResult<usize> {
        let out = self.register(File::of(v.dtype)?, v.cells());
        self.copy_to(v.cells(), at, out);
        Ok(out)
    }

    fn copy_to(&mut self, n: usize, x: At, out: usize) {
        let m = Move::line(n);
        self.emit(Do::Move { m, x, out }, &[x], &[out]);
    }

    /// The constant `v` is known to be, stored once. Binary16 is kept as it is
    /// when `half` is allowed, else widened.
    fn intern(&mut self, v: &Val, value: &Value, half: bool) -> KResult<At> {
        let half = half && matches!(value.data, Data::F16(_));
        if let Some(&k) = self.interned.get(&(v.key, half)) {
            return Ok(At::Const(k));
        }
        let c = match &value.data {
            Data::F16(b) if half => Const::F16(b.iter().map(|&b| F16(b)).collect()),
            Data::F16(_) => Const::F32(value.widened().f32()?.to_vec()),
            Data::F32(x) => Const::F32(x.clone()),
            Data::I8(x) => Const::I8(x.clone()),
            Data::U8(x) => Const::U8(x.clone()),
            Data::I32(x) => Const::I32(x.clone()),
            Data::Bool(x) => Const::U8(x.iter().map(|&b| u8::from(b)).collect()),
            Data::C9(r) => Const::I8(r.to_codes()),
        };
        self.program.constants.push(c);
        let k = self.program.constants.len() - 1;
        self.interned.insert((v.key, half), k);
        Ok(At::Const(k))
    }

    /// Where `v` is held as plain elements; decodes its lanes when that is the
    /// only place it is.
    fn plain(&mut self, v: &mut Val) -> KResult<At> {
        if let Some(at) = v.plain {
            return Ok(at);
        }
        let at = if let Some(value) = &v.known {
            self.intern(v, value, false)?
        } else if let Some(x) = v.lanes {
            let out = self.register(File::I8, v.cells());
            let reads = [At::Reg(x.mag), At::Reg(x.pos)];
            self.emit(Do::Decode { x, out }, &reads, &[out]);
            At::Reg(out)
        } else {
            return err("a tensor without a value");
        };
        v.plain = Some(at);
        Ok(at)
    }

    /// As [`Self::plain`], for a filter, which its kernel reads as binary16.
    /// Every other binary16 constant is small and read once per element of a
    /// large operand, so it is widened here, once.
    fn filter(&mut self, v: &mut Val) -> KResult<At> {
        match &v.known {
            Some(value) if matches!(value.data, Data::F16(_)) => self.intern(v, value, true),
            _ => self.plain(v),
        }
    }

    /// Where `v` is held as lanes relative to `zp`; encodes its codes when it
    /// is not.
    fn lanes(&mut self, v: &mut Val, zp: i32) -> KResult<LaneReg> {
        if let Some(l) = v.lanes.filter(|l| l.zp == zp) {
            return Ok(l);
        }
        let x = self.plain(v)?;
        let out = self.lane_register(v.cells(), zp);
        self.emit(Do::Encode { x, out }, &[x], &[out.mag, out.pos]);
        v.lanes = Some(out);
        Ok(out)
    }

    fn graph(&mut self, si: usize, ins: Vec<Val>) -> KResult<Vec<Val>> {
        let model = self.model;
        let g = &model.subgraphs[si];
        if ins.len() != g.inputs.len() {
            return err(format!("subgraph {si} takes {} inputs", g.inputs.len()));
        }
        let mut vals: Vec<Option<Val>> = vec![None; g.tensors.len()];
        for (&ti, v) in g.inputs.iter().zip(ins) {
            vals[ti as usize] = Some(v);
        }
        let load = |vals: &mut Vec<Option<Val>>, ti: usize| -> KResult<()> {
            if vals[ti].is_none() {
                let t = &g.tensors[ti];
                let bytes = model
                    .constant(t)
                    .ok_or_else(|| KernelError(format!("tensor {ti} of {si} has no value")))?;
                vals[ti] = Some(known(Value::from_constant(t, bytes)?, t.dtype, (si, ti)));
            }
            Ok(())
        };
        for (oi, op) in g.ops.iter().enumerate() {
            self.site = (si, oi);
            let at =
                |e: KernelError| KernelError(format!("subgraph {si} op {oi} {:?}: {}", op.op, e.0));
            // Each operand once: a tensor read twice is one value.
            let mut args: Vec<Val> = Vec::new();
            let mut place: Vec<Option<usize>> = Vec::new();
            let mut tensors: Vec<usize> = Vec::new();
            for &i in &op.inputs {
                let Ok(ti) = usize::try_from(i) else {
                    place.push(None);
                    continue;
                };
                load(&mut vals, ti).map_err(at)?;
                let k = tensors.iter().position(|&t| t == ti).unwrap_or_else(|| {
                    tensors.push(ti);
                    args.extend(vals[ti].clone());
                    args.len() - 1
                });
                place.push(Some(k));
            }
            // Whether operand 0 has no other reader in this subgraph, under
            // another shape included.
            let ti = op.inputs.first();
            let reads = g.ops.iter().flat_map(|o| &o.inputs).chain(&g.outputs);
            let mut site = Operands {
                only_reader: reads.filter(|&i| Some(i) == ti).count() == 1
                    && g.ops
                        .iter()
                        .any(|o| o.op != Builtin::Reshape && o.outputs.first() == ti),
                op,
                tensors: &g.tensors,
                args,
                place,
            };
            let outs = self.operator(&mut site, (si, oi)).map_err(at)?;
            if outs.len() != op.outputs.len() {
                return err(format!("subgraph {si} op {oi}: {} outputs", outs.len()));
            }
            // A conversion made for this operator serves the next reader too.
            for (ti, v) in tensors.into_iter().zip(site.args) {
                vals[ti] = Some(v);
            }
            for (&ti, v) in op.outputs.iter().zip(outs) {
                vals[ti as usize] = Some(v);
            }
        }
        g.outputs
            .iter()
            .map(|&ti| {
                load(&mut vals, ti as usize)?;
                Ok(vals[ti as usize].clone().expect("loaded"))
            })
            .collect()
    }

    /// One operator: its steps, and what its outputs are.
    #[allow(clippy::too_many_lines)] // one arm per operator
    fn operator(&mut self, s: &mut Operands, (si, _): Site) -> KResult<Vec<Val>> {
        let op = s.op;
        let r = self.config.rounding;
        if let Options::While { cond, body } = op.options {
            return self.repeat(s, cond, body);
        }
        // Known operands: evaluated here, once, by the reference kernels.
        if s.args.iter().all(|v| v.known.is_some()) {
            let half = |v: &Val| matches!(&v.known, Some(k) if matches!(k.data, Data::F16(_)));
            if op.op == Builtin::Dequantize && half(s.arg(0)?) {
                // Stays binary16; whoever reads it widens it there.
                let mut v = s.arg(0)?.clone();
                v.dtype = DType::F32;
                return Ok(vec![v]);
            }
            let outs = s.eval(None, self.config)?;
            return Ok(outs
                .into_iter()
                .zip(&op.outputs)
                .map(|(v, &ti)| {
                    let dtype = v.dtype();
                    known(v, dtype, (si, ti as usize))
                })
                .collect());
        }
        let act = match op.options {
            Options::Elementwise { act } => act,
            _ => Act::None,
        };
        let dtype = s.arg(0)?.dtype;
        let ints = dtype == DType::I8;
        let out_t = s.out(0)?;
        let one = |v: Val| Ok(vec![v]);
        match op.op {
            Builtin::Add
            | Builtin::Sub
            | Builtin::Mul
            | Builtin::Div
            | Builtin::SquaredDifference => {
                let (shape, walk) = Walk::new(s.shape(0)?, s.shape(1)?)?;
                if s.arg(1)?.dtype != dtype {
                    return err("operands of two types");
                }
                match dtype {
                    DType::F32 => {
                        let (a, b) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                        let out = self.register(File::F32, walk.len[2]);
                        let step = Do::Float {
                            op: op.op,
                            act,
                            walk,
                            a,
                            b,
                            slope: None,
                            out,
                        };
                        self.emit(step, &[a, b], &[out]);
                        one(Val::new(shape, dtype, At::Reg(out)))
                    }
                    DType::I8 => {
                        let (ta, tb) = (s.tensor(0)?, s.tensor(1)?);
                        let k = match op.op {
                            Builtin::Mul => Codes::Mul(MulI8::new(ta, tb, out_t, act, r)?),
                            Builtin::Div => Codes::Div(DivI8::new(ta, tb, out_t, act, r)?),
                            Builtin::SquaredDifference => {
                                let k = SquaredDifferenceI8::new(ta, tb, out_t, r)?;
                                Codes::SquaredDifference(k)
                            }
                            _ => {
                                let sub = op.op == Builtin::Sub;
                                Codes::Add(AddI8::new(ta, tb, out_t, act, sub, r)?)
                            }
                        };
                        let (a, b) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                        let out = self.register(File::I8, walk.len[2]);
                        self.emit(Do::Codes { k, walk, a, b, out }, &[a, b], &[out]);
                        one(Val::new(shape, dtype, At::Reg(out)))
                    }
                    DType::I32
                        if act == Act::None
                            && matches!(op.op, Builtin::Add | Builtin::Sub | Builtin::Mul) =>
                    {
                        let (a, b) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                        let out = self.register(File::I32, walk.len[2]);
                        let op = op.op;
                        self.emit(
                            Do::Int {
                                op,
                                walk,
                                a,
                                b,
                                out,
                            },
                            &[a, b],
                            &[out],
                        );
                        one(Val::new(shape, dtype, At::Reg(out)))
                    }
                    d => err(format!("operands of type {d:?}")),
                }
            }
            Builtin::Less => {
                let (shape, walk) = Walk::new(s.shape(0)?, s.shape(1)?)?;
                let same = s.arg(1)?.dtype == dtype;
                let (a, b) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                let out = self.register(File::U8, walk.len[2]);
                let step = match dtype {
                    DType::F32 if same => Do::LessF32 { walk, a, b, out },
                    DType::I32 if same => Do::LessI32 { walk, a, b, out },
                    d => return err(format!("operands of type {d:?}")),
                };
                self.emit(step, &[a, b], &[out]);
                one(Val::new(shape, DType::Bool, At::Reg(out)))
            }
            Builtin::Prelu => {
                let (shape, walk) = Walk::new(s.shape(0)?, s.shape(1)?)?;
                if shape != s.arg(0)?.shape || dtype != DType::F32 {
                    return err("alpha does not broadcast onto an f32 input");
                }
                let (x, alpha) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                if s.only_reader && self.absorb(x, alpha, s.shape(1)?, &shape) {
                    return one(Val::new(shape, dtype, x));
                }
                let out = self.register(File::F32, walk.len[2]);
                let step = Do::Prelu {
                    walk,
                    x,
                    alpha,
                    out,
                };
                self.emit(step, &[x, alpha], &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::Neg
            | Builtin::Sqrt
            | Builtin::Rsqrt
            | Builtin::Relu
            | Builtin::Logistic
            | Builtin::Tanh
                if dtype == DType::F32 =>
            {
                let v = s.arg(0)?;
                let x = self.plain(v)?;
                let out = self.register(File::F32, v.cells());
                self.emit(Do::Unary { op: op.op, x, out }, &[x], &[out]);
                one(Val::new(v.shape.clone(), dtype, At::Reg(out)))
            }
            Builtin::Quantize if dtype == DType::F32 => {
                let (scale, zp) = q1(out_t)?;
                let range = match out_t.dtype {
                    DType::I8 => (-128, 127),
                    DType::U8 => (0, 255),
                    d => return err(format!("to {d:?}")),
                };
                let v = s.arg(0)?;
                let x = self.plain(v)?;
                let out = self.register(File::of(out_t.dtype)?, v.cells());
                let step = Do::Quantize {
                    scale,
                    zp,
                    range,
                    x,
                    out,
                };
                self.emit(step, &[x], &[out]);
                one(Val::new(v.shape.clone(), out_t.dtype, At::Reg(out)))
            }
            Builtin::Quantize
            | Builtin::Dequantize
            | Builtin::Sqrt
            | Builtin::Rsqrt
            | Builtin::Logistic
                if matches!(dtype, DType::I8 | DType::U8) =>
            {
                let t = tabulate(s, dtype, self.config)?;
                let dtype = match t.out {
                    TableOut::F32(_) => DType::F32,
                    TableOut::I8(_) => DType::I8,
                    TableOut::U8(_) => DType::U8,
                };
                self.program.tables.push(t);
                let table = self.program.tables.len() - 1;
                let v = s.arg(0)?;
                let x = self.plain(v)?;
                let out = self.register(File::of(dtype)?, v.cells());
                self.emit(Do::Table { table, x, out }, &[x], &[out]);
                one(Val::new(v.shape.clone(), dtype, At::Reg(out)))
            }
            Builtin::Conv2d if ints => {
                let (xs, fs) = (s.shape(0)?.to_vec(), s.shape(1)?.to_vec());
                let (tx, tf) = (s.tensor(0)?, s.tensor(1)?);
                let k = Box::new(ConvI8::new((&xs, tx), (&fs, tf), out_t, &op.options, r)?);
                let (shape, n) = (k.shape().to_vec(), k.shape().iter().product());
                let (filter, bias) = self.int_weights(s, k.co)?;
                if self.ints == Ints::Codec9 {
                    let x = self.lanes(s.arg(0)?, k.zi)?;
                    let out = self.lane_register(n, k.zo);
                    let mut reads = vec![At::Reg(x.mag), At::Reg(x.pos), filter];
                    reads.extend(bias);
                    let step = Do::ConvLanes {
                        k,
                        x,
                        filter,
                        bias,
                        out,
                    };
                    self.emit(step, &reads, &[out.mag, out.pos]);
                    return one(in_lanes(shape, out));
                }
                let x = self.plain(s.arg(0)?)?;
                let out = self.register(File::I8, n);
                let mut reads = vec![x, filter];
                reads.extend(bias);
                let with = (x, filter, bias);
                self.emit(Do::ConvI8 { k, with, out }, &reads, &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::FullyConnected if ints => {
                let (xs, fs) = (s.shape(0)?.to_vec(), s.shape(1)?.to_vec());
                let (tx, tf) = (s.tensor(0)?, s.tensor(1)?);
                let (k, shape) = FcI8::new((&xs, tx), (&fs, tf), out_t, &op.options, r)?;
                let (k, n) = (Box::new(k), shape.iter().product());
                let (filter, bias) = self.int_weights(s, k.units)?;
                if self.ints == Ints::Codec9 {
                    let x = self.lanes(s.arg(0)?, k.zi)?;
                    let out = self.lane_register(n, k.zo);
                    let mut reads = vec![At::Reg(x.mag), At::Reg(x.pos), filter];
                    reads.extend(bias);
                    let step = Do::FcLanes {
                        k,
                        x,
                        filter,
                        bias,
                        out,
                    };
                    self.emit(step, &reads, &[out.mag, out.pos]);
                    return one(in_lanes(shape, out));
                }
                let x = self.plain(s.arg(0)?)?;
                let out = self.register(File::I8, n);
                let mut reads = vec![x, filter];
                reads.extend(bias);
                let with = (x, filter, bias);
                self.emit(Do::FcI8 { k, with, out }, &reads, &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::MaxPool2d | Builtin::AveragePool2d if ints => {
                let max = op.op == Builtin::MaxPool2d;
                let k = Pool::new(s.shape(0)?, &op.options, max)?;
                let range = act_range(k.act, out_t, -128, 127)?;
                let (shape, n) = (k.shape().to_vec(), k.shape().iter().product());
                if self.ints == Ints::Codec9 {
                    let zp = q1(s.tensor(0)?)?.1;
                    let x = self.lanes(s.arg(0)?, zp)?;
                    let out = self.lane_register(n, q1(out_t)?.1);
                    let reads = [At::Reg(x.mag), At::Reg(x.pos)];
                    let step = Do::PoolLanes { k, range, x, out };
                    self.emit(step, &reads, &[out.mag, out.pos]);
                    return one(in_lanes(shape, out));
                }
                let x = self.plain(s.arg(0)?)?;
                let out = self.register(File::I8, n);
                self.emit(Do::PoolI8 { k, range, x, out }, &[x], &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::Mean | Builtin::Sum => {
                let Options::Reducer { keep_dims } = op.options else {
                    return err("reducer options");
                };
                let axes = s.ints(1)?;
                let xs = s.shape(0)?.to_vec();
                let x = self.plain(s.arg(0)?)?;
                match dtype {
                    DType::F32 => {
                        let (k, shape) = Reduce::new(&xs, &axes, keep_dims)?;
                        let out = self.register(File::F32, k.walk.len[1]);
                        let mean = op.op == Builtin::Mean;
                        self.emit(Do::Reduce { k, mean, x, out }, &[x], &[out]);
                        one(Val::new(shape, dtype, At::Reg(out)))
                    }
                    DType::I8 => {
                        let on = (&xs[..], s.tensor(0)?);
                        let (k, shape) = ReduceI8::new(on, &axes, keep_dims, out_t, op.op, r)?;
                        let sum = self.register(File::I32, k.slots());
                        let out = self.register(File::I8, k.slots());
                        self.emit(Do::ReduceI8 { k, x, sum, out }, &[x], &[sum, out]);
                        one(Val::new(shape, dtype, At::Reg(out)))
                    }
                    d => err(format!("operand of type {d:?}")),
                }
            }
            Builtin::Conv2d | Builtin::DepthwiseConv2d if dtype == DType::F32 => {
                let (k, shape) = window(op, s.shape(0)?, s.shape(1)?)?;
                let x = self.plain(s.arg(0)?)?;
                let filter = self.filter(s.arg(1)?)?;
                let bias = self.float_bias(s, k.co)?;
                let half = matches!(filter, At::Const(c) if matches!(self.program.constants[c], Const::F16(_)));
                let room = if op.op == Builtin::Conv2d {
                    direct::conv_room(k.ci, k.axes)
                } else if half {
                    direct::depthwise_room(k.ci, k.axes)
                } else {
                    0
                };
                let out = self.register(File::F32, shape.iter().product());
                let room = self.register(File::F32, room);
                let mut reads = vec![x, filter];
                reads.extend(bias);
                let with = (x, filter, bias);
                let step = if op.op == Builtin::Conv2d {
                    Do::Conv {
                        k,
                        with,
                        slope: None,
                        out,
                        room,
                    }
                } else {
                    Do::Depthwise { k, with, out, room }
                };
                self.emit(step, &reads, &[out, room]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::FullyConnected if dtype == DType::F32 => {
                let Options::FullyConnected { act, keep_num_dims } = op.options else {
                    return err("fc options");
                };
                let [units, row] = s.arg(1)?.shape[..] else {
                    return err("fc weights rank");
                };
                let xs = s.shape(0)?.to_vec();
                let (_, shape) = kernels::fc_shape(&xs, row, units, keep_num_dims)?;
                let (x, filter) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                let bias = match s.has(2) {
                    true if s.arg(2)?.cells() != units => return err("fc bias length"),
                    true => Some(self.plain(s.arg(2)?)?),
                    false => None,
                };
                let out = self.register(File::F32, shape.iter().product());
                let mut reads = vec![x, filter];
                reads.extend(bias);
                let with = (x, filter, bias);
                let step = Do::Fc {
                    row,
                    act,
                    with,
                    out,
                };
                self.emit(step, &reads, &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::MaxPool2d if dtype == DType::F32 => {
                let k = Pool::new(s.shape(0)?, &op.options, true)?;
                let x = self.plain(s.arg(0)?)?;
                let shape = k.shape().to_vec();
                let out = self.register(File::F32, shape.iter().product());
                self.emit(Do::Pool { k, x, out }, &[x], &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::Pad if dtype == DType::F32 => {
                let xs = s.shape(0)?.to_vec();
                let p = s.ints(1)?;
                if p.len() != 2 * xs.len() || p.iter().any(|&v| v < 0) {
                    return err("paddings");
                }
                let p: Vec<usize> = p.iter().map(|&v| v as usize).collect();
                let shape: Vec<usize> = xs
                    .iter()
                    .enumerate()
                    .map(|(d, n)| p[2 * d] + n + p[2 * d + 1])
                    .collect();
                let (from, to) = (Value::strides(&xs), Value::strides(&shape));
                let first = (0..xs.len()).map(|d| p[2 * d] * to[d]).sum();
                let axes: Vec<_> = (0..xs.len())
                    .map(|d| (xs[d], from[d] as isize, to[d] as isize))
                    .collect();
                let m = Move::new(0, first, &axes)?;
                let x = self.plain(s.arg(0)?)?;
                let out = self.register(File::F32, shape.iter().product());
                self.emit(Do::Clear { out }, &[], &[out]);
                self.emit(Do::Move { m, x, out }, &[x], &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::Reshape => {
                // Another shape of the same value: nothing moves.
                let shape = s.eval(Some(0), self.config)?.remove(0).shape;
                let mut v = s.arg(0)?.clone();
                v.shape = shape;
                one(v)
            }
            Builtin::Transpose
            | Builtin::ReverseV2
            | Builtin::StridedSlice
            | Builtin::Slice
            | Builtin::Split => {
                let data = usize::from(op.op == Builtin::Split);
                let dtype = s.arg(data)?.dtype;
                let read = s.eval(Some(data), self.config)?;
                let mut outs = Vec::new();
                for ids in read {
                    let m = Move::reading(&ids.shape, ids.i32()?)?;
                    let v = s.arg(data)?;
                    if let (None, Some(x)) = (v.plain, v.lanes) {
                        let out = self.lane_register(ids.len(), x.zp);
                        let reads = [At::Reg(x.mag), At::Reg(x.pos)];
                        let step = Do::MoveLanes { m, x, out };
                        self.emit(step, &reads, &[out.mag, out.pos]);
                        outs.push(in_lanes(ids.shape, out));
                        continue;
                    }
                    let x = self.plain(v)?;
                    let out = self.register(File::of(dtype)?, ids.len());
                    self.emit(Do::Move { m, x, out }, &[x], &[out]);
                    outs.push(Val::new(ids.shape, dtype, At::Reg(out)));
                }
                Ok(outs)
            }
            Builtin::Concatenation | Builtin::Pack => {
                let n = op.inputs.len();
                let first = s.shape(0)?.to_vec();
                for k in 0..n {
                    if s.arg(k)?.dtype != dtype {
                        return err("operands of two types");
                    }
                }
                let (a, shape) = match op.options {
                    Options::Concatenation { axis, act } => {
                        let a = kernels::axis(axis, first.len())?;
                        if act != Act::None {
                            return err("an activation");
                        }
                        let mut shape = first.clone();
                        shape[a] = 0;
                        for k in 0..n {
                            let p = s.shape(k)?;
                            let other = |d: usize| d != a && p[d] != first[d];
                            if p.len() != first.len() || (0..p.len()).any(other) {
                                return err("shapes");
                            }
                            shape[a] += p[a];
                        }
                        (a, shape)
                    }
                    Options::Pack { count, axis } if count as usize == n => {
                        let a = kernels::axis(axis, first.len() + 1)?;
                        for k in 0..n {
                            if s.arg(k)?.shape != first {
                                return err("shapes differ");
                            }
                        }
                        let mut shape = first.clone();
                        shape.insert(a, n);
                        (a, shape)
                    }
                    _ => return err("options"),
                };
                let outer: usize = shape[..a].iter().product();
                let block: usize = shape[a..].iter().product();
                let out = self.register(File::of(dtype)?, outer * block);
                let mut to = 0;
                for k in 0..n {
                    let v = s.arg(k)?;
                    let part = v.cells() / outer.max(1);
                    let x = self.plain(v)?;
                    let axes = [(outer, part as isize, block as isize), (part, 1, 1)];
                    let m = Move::new(0, to, &axes)?;
                    self.emit(Do::Move { m, x, out }, &[x], &[out]);
                    to += part;
                }
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            Builtin::Gather => {
                let Options::Gather { axis } = op.options else {
                    return err("gather options");
                };
                let xs = s.shape(0)?.to_vec();
                let a = kernels::axis(axis, xs.len())?;
                if s.arg(1)?.dtype != DType::I32 {
                    return err("indices that are not i32");
                }
                let mut shape = xs[..a].to_vec();
                shape.extend_from_slice(s.shape(1)?);
                shape.extend_from_slice(&xs[a + 1..]);
                let (x, ids) = (self.plain(s.arg(0)?)?, self.plain(s.arg(1)?)?);
                let out = self.register(File::of(dtype)?, shape.iter().product());
                let step = Do::Gather {
                    dim: xs[a],
                    inner: xs[a + 1..].iter().product(),
                    x,
                    ids,
                    out,
                };
                self.emit(step, &[x, ids], &[out]);
                one(Val::new(shape, dtype, At::Reg(out)))
            }
            other => err(format!("no planned {other:?} on {dtype:?}")),
        }
    }

    /// Give a PRELU's slopes to the step that made its operand `x`, if
    /// that is a convolution or an addition without an activation of its own
    /// and there is one constant slope per channel. The PRELU is then no step.
    /// A producer takes one slope: a second PRELU in a row stays a step.
    fn absorb(&mut self, x: At, alpha: At, slopes: &[usize], shape: &[usize]) -> bool {
        let channels = shape.last().copied().unwrap_or(1);
        let per_channel = slopes.last() == Some(&channels)
            && slopes.iter().product::<usize>() == channels
            && matches!(alpha, At::Const(_));
        if !per_channel {
            return false;
        }
        let made = self.program.steps.iter_mut().rev().find_map(|s| match s {
            Do::Conv { k, slope, out, .. } if x == At::Reg(*out) => {
                Some((k.act == Act::None, slope))
            }
            Do::Float {
                op,
                act,
                walk,
                slope,
                out,
                ..
            } if x == At::Reg(*out) => {
                let same = walk.len == [walk.len[2]; 3];
                Some((*op == Builtin::Add && *act == Act::None && same, slope))
            }
            _ => None,
        });
        match made {
            Some((true, slope @ None)) => {
                *slope = Some(alpha);
                true
            }
            _ => false,
        }
    }

    /// The int8 filter and i32 bias of a weighted operator.
    fn int_weights(&mut self, s: &mut Operands, channels: usize) -> KResult<(At, Option<At>)> {
        if s.arg(1)?.dtype != DType::I8 {
            return err("a filter that is not int8");
        }
        let filter = self.plain(s.arg(1)?)?;
        let bias = if s.has(2) {
            let b = s.arg(2)?;
            if b.dtype != DType::I32 || b.cells() != channels {
                return err("a bias that is not one i32 per channel");
            }
            Some(self.plain(b)?)
        } else {
            None
        };
        Ok((filter, bias))
    }

    fn float_bias(&mut self, s: &mut Operands, channels: usize) -> KResult<Option<At>> {
        if !s.has(2) {
            return Ok(None);
        }
        let b = s.arg(2)?;
        if b.dtype != DType::F32 || b.cells() != channels {
            return err("a bias that is not one f32 per channel");
        }
        self.plain(b).map(Some)
    }

    /// WHILE: state registers written before the loop, the condition, the body,
    /// and the state written back.
    fn repeat(&mut self, s: &mut Operands, cond: usize, body: usize) -> KResult<Vec<Val>> {
        let depth = self.depth;
        if depth == DEPTH {
            return err(format!("loops nested deeper than {DEPTH}"));
        }
        let mut state = Vec::new();
        for k in 0..s.op.inputs.len() {
            let v = s.arg(k)?;
            let at = self.plain(v)?;
            let v = v.clone();
            let r = self.copied(&v, at)?;
            state.push(Val::new(v.shape, v.dtype, At::Reg(r)));
        }
        let register = |v: &Val| match v.plain {
            Some(At::Reg(r)) => r,
            _ => unreachable!("state is a register"),
        };
        self.depth += 1;
        let enter = self.program.steps.len();
        self.emit(Do::Enter { depth }, &[], &[]);
        let mut c = self.graph(cond, state.clone())?;
        let c = c
            .first_mut()
            .ok_or_else(|| KernelError("cond has no output".into()))?;
        if c.dtype != DType::Bool || c.cells() != 1 {
            return err("cond is not a boolean scalar");
        }
        let c = self.plain(c)?;
        let unless = self.program.steps.len();
        self.emit(Do::Unless { cond: c, to: 0 }, &[c], &[]);
        let outs = self.graph(body, state.clone())?;
        if outs.len() != state.len() {
            return err("body has another number of outputs than the loop has state");
        }
        let mut write = Vec::new();
        for (mut v, old) in outs.into_iter().zip(&state) {
            if (&v.shape, v.dtype) != (&old.shape, old.dtype) {
                return err(format!("loop state {:?} becomes {:?}", old.shape, v.shape));
            }
            let mut at = self.plain(&mut v)?;
            let to = register(old);
            // State that moves to another slot is set aside, so that no slot is
            // overwritten before it is read.
            if at != At::Reg(to) && state.iter().any(|o| At::Reg(register(o)) == at) {
                at = At::Reg(self.copied(&v, at)?);
            }
            write.push((v.cells(), at, to));
        }
        for (n, at, to) in write {
            if at != At::Reg(to) {
                self.copy_to(n, at, to);
            }
        }
        let to = enter + 1;
        self.emit(Do::Again { depth, to }, &[], &[]);
        let exit = self.program.steps.len();
        self.emit(Do::Exit, &[], &[]);
        self.program.steps[unless] = Do::Unless { cond: c, to: exit };
        self.depth -= 1;
        // What was there before the loop and is read in it is read again on
        // the next trip.
        for r in &mut self.program.registers {
            if r.first <= enter && r.last > enter {
                r.last = r.last.max(exit);
            }
        }
        Ok(state)
    }
}

fn known(value: Value, dtype: DType, key: Site) -> Val {
    Val {
        shape: value.shape.clone(),
        dtype,
        known: Some(value),
        key,
        plain: None,
        lanes: None,
    }
}

fn in_lanes(shape: Vec<usize>, lanes: LaneReg) -> Val {
    Val {
        shape,
        dtype: DType::I8,
        known: None,
        key: (0, 0),
        plain: None,
        lanes: Some(lanes),
    }
}

/// The extents of a float convolution and its output shape.
fn window(op: &Op, xs: &[usize], fs: &[usize]) -> KResult<(Window, Vec<usize>)> {
    let (padding, stride, act, depthwise) = match op.options {
        Options::Conv2d {
            padding,
            stride,
            act,
        } => (padding, stride, act, false),
        Options::Depthwise {
            padding,
            stride,
            act,
        } => (padding, stride, act, true),
        _ => return err("window options"),
    };
    let (&[n, h, w, ci], &[f0, fh, fw, f3]) = (xs, fs) else {
        return err("input or filter rank");
    };
    if f3 != ci || (depthwise && f0 != 1) {
        return err("filter channels");
    }
    let co = if depthwise { ci } else { f0 };
    let axes = [
        Axis::new(padding, h, fh, stride.0 as usize)?,
        Axis::new(padding, w, fw, stride.1 as usize)?,
    ];
    let shape = vec![n, axes[0].out, axes[1].out, co];
    let k = Window {
        n,
        ci,
        co,
        axes,
        act,
    };
    Ok((k, shape))
}

/// The operands of one operator while compiling it.
struct Operands<'g> {
    op: &'g Op,
    tensors: &'g [Tensor],
    args: Vec<Val>,
    /// Input position to `args`; `None` for an absent input.
    place: Vec<Option<usize>>,
    only_reader: bool,
}

impl<'g> Operands<'g> {
    fn has(&self, k: usize) -> bool {
        self.place.get(k).copied().flatten().is_some()
    }

    fn arg(&mut self, k: usize) -> KResult<&mut Val> {
        match self.place.get(k).copied().flatten() {
            Some(i) => Ok(&mut self.args[i]),
            None => err(format!("input {k} missing")),
        }
    }

    fn shape(&self, k: usize) -> KResult<&[usize]> {
        match self.place.get(k).copied().flatten() {
            Some(i) => Ok(&self.args[i].shape),
            None => err(format!("input {k} missing")),
        }
    }

    fn tensor(&self, k: usize) -> KResult<&'g Tensor> {
        match self.op.inputs.get(k) {
            Some(&i) if i >= 0 => Ok(&self.tensors[i as usize]),
            _ => err(format!("input {k} missing")),
        }
    }

    fn out(&self, k: usize) -> KResult<&'g Tensor> {
        match self.op.outputs.get(k) {
            Some(&i) => Ok(&self.tensors[i as usize]),
            None => err(format!("output {k} missing")),
        }
    }

    /// Input `k`, which decides a shape and must be known.
    fn ints(&mut self, k: usize) -> KResult<Vec<i32>> {
        match &self.arg(k)?.known {
            Some(v) => Ok(v.i32()?.to_vec()),
            None => err(format!("input {k} decides a shape and is computed")),
        }
    }

    /// The operator run by its reference kernel. With `data`, that input is
    /// replaced by the number of each of its elements, so the output says
    /// which element each position reads; every other input must be known.
    fn eval(&self, data: Option<usize>, config: Config) -> KResult<Vec<Value>> {
        let mut values = Vec::new();
        for (k, p) in self.place.iter().enumerate() {
            values.push(match p {
                None => None,
                Some(i) if Some(k) == data => {
                    let v = &self.args[*i];
                    let n = i32::try_from(v.cells()).map_err(|e| KernelError(e.to_string()))?;
                    Some(Value {
                        shape: v.shape.clone(),
                        data: Data::I32((0..n).collect()),
                    })
                }
                Some(i) => match &self.args[*i].known {
                    Some(v) => Some(v.widened()),
                    None => return err(format!("input {k} decides a shape and is computed")),
                },
            });
        }
        let ins: Vec<Option<Operand>> = values
            .iter()
            .zip(&self.op.inputs)
            .map(|(v, &i)| {
                v.as_ref().map(|value| Operand {
                    value,
                    tensor: &self.tensors[i as usize],
                })
            })
            .collect();
        let outs: Vec<&Tensor> = self
            .op
            .outputs
            .iter()
            .map(|&i| &self.tensors[i as usize])
            .collect();
        kernels::eval(self.op, &ins, &outs, config)
    }
}

/// The 256 answers of a unary operator on 8-bit codes, by its reference kernel.
fn tabulate(s: &Operands, dtype: DType, config: Config) -> KResult<Table> {
    let (x, out) = (s.tensor(0)?, s.out(0)?);
    let mut refused = [false; 256];
    let mut first = Ok(());
    let (mut f, mut i, mut u) = (Vec::new(), Vec::new(), Vec::new());
    for q in 0..=255u8 {
        let value = Value {
            shape: vec![1],
            data: match dtype {
                DType::U8 => Data::U8(vec![q]),
                _ => Data::I8(vec![q as i8]),
            },
        };
        let on = Operand {
            value: &value,
            tensor: x,
        };
        match kernels::eval(s.op, &[Some(on)], &[out], config) {
            Ok(v) => match &v[0].data {
                Data::F32(v) => f.push((q, v[0])),
                Data::I8(v) => i.push((q, v[0])),
                Data::U8(v) => u.push((q, v[0])),
                _ => return err("a table of another type"),
            },
            Err(e) => {
                refused[usize::from(q)] = true;
                if first.is_ok() {
                    first = Err(e);
                }
            }
        }
    }
    fn full<T: Copy + Default>(known: &[(u8, T)]) -> Vec<T> {
        let mut t = vec![T::default(); 256];
        known.iter().for_each(|&(q, v)| t[usize::from(q)] = v);
        t
    }
    let out = if !f.is_empty() {
        TableOut::F32(full(&f))
    } else if !i.is_empty() {
        TableOut::I8(full(&i))
    } else if !u.is_empty() {
        TableOut::U8(full(&u))
    } else {
        first?;
        return err("no code has an answer");
    };
    Ok(Table {
        op: s.op.op,
        out,
        refused,
    })
}
