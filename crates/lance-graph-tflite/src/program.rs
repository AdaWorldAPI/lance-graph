//! A model prepared to run in memory that is allocated once.
//!
//! [`Program::compile`] turns a decoded model into a list of steps over
//! registers, works out from first write and last read when each register is
//! needed, and gives it an address ([`crate::plan`]). [`Scratch`] is the
//! memory: allocated once per execution context, sized by the program, never
//! resized. [`Program::run`] then allocates nothing.
//!
//! The shape is `lance_graph_mask_risc`'s: a `Program` names slots and owns no
//! operand bytes, and the caller owns the `Scratch` it runs in. What is added
//! here is what tensors need and one-tile mask slots do not: registers of
//! different sizes, an address that is given to another register once its last
//! reader is done, and one file per element type.
//!
//! # Contracts
//!
//! - **Identity.** A [`Register`] is a value: which tensor it holds, from which
//!   step to which. Its address is storage. Two registers at one address are
//!   two values, and nothing a register held (cells or presence bits) is read
//!   as the next one's: every step writes its whole output before any reader.
//! - **Kinds of storage.** Constants belong to the program and are read in
//!   place. Inputs belong to the caller and are read in place. Loop state is a
//!   register that lives from before its loop until after it. Everything else
//!   is scratch. State across runs is the caller's: an output handed back in as
//!   an input. (The intake refuses TFLite variable tensors.)
//! - **Aliasing.** One step's registers are opened together by
//!   `slice::get_disjoint_mut`, which checks bounds and overlap on every step.
//!   There is no unsafe code.
//! - **Concurrency.** A program is immutable and may be shared. A context is
//!   one `Scratch`, borrowed for the whole run.
//! - **Lifetime of outputs.** [`Outputs`] borrows the scratch, so the next run
//!   in it does not compile while an output is still held.
//! - **Capacity.** A scratch that is too small, or an input of another type or
//!   length, is refused before the first step. A shape that depends on a
//!   computed value is refused at compile time.
//!
//! # What is not a step
//!
//! An operator on known operands is evaluated once, here. A RESHAPE is another
//! shape of the same register. An 8-bit operator with one operand (LOGISTIC,
//! SQRT, RSQRT, QUANTIZE, DEQUANTIZE) is one 256-entry table. A PRELU with one
//! slope per channel belongs to the convolution or addition before it, when
//! nothing else reads that result. A binary16 filter stays binary16 and its
//! convolution widens the row it is about to read.
//!
//! # Files
//!
//! Each element type has its own file. Codec9 magnitudes and presence planes
//! are therefore different storage, not different offsets, and an integer
//! program has no f32 cell at all, which its capacity shows.

use std::ops::Range;

use ndarray::hpc::quantized::F16;

use crate::direct::{self, Axis, Floats, Walk};
use crate::exec::{Site, MAX_TRIPS};
use crate::kernels::{self, affine_code, Config};
use crate::kernels::{AddI8, ConvI8, FcI8, MulI8, Pool, Reduce};
use crate::kernels_i8::{DivI8, ReduceI8, SquaredDifferenceI8};
use crate::model::{Act, Builtin, DType, Model};
use crate::plan::{self, Layout, Live};
use crate::resident::{self, Lanes, LanesMut};
use crate::value::{err, KResult, KernelError, Value};

mod compile;

/// Byte alignment of every register: one SIMD register, one cache line.
const ALIGN: usize = 64;
/// Loops inside loops.
const DEPTH: usize = 4;

/// The element type a register file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum File {
    F32,
    /// int8 codes.
    I8,
    /// uint8 codes, booleans and Codec9 magnitudes.
    U8,
    I32,
    /// Codec9 presence planes, 64 lanes per cell.
    Plane,
}

impl File {
    pub const ALL: [File; 5] = [File::F32, File::I8, File::U8, File::I32, File::Plane];

    /// Bytes of one cell.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            File::I8 | File::U8 => 1,
            File::F32 | File::I32 => 4,
            File::Plane => 8,
        }
    }

    fn of(t: DType) -> KResult<Self> {
        Ok(match t {
            DType::F32 => File::F32,
            DType::I8 => File::I8,
            DType::U8 | DType::Bool => File::U8,
            DType::I32 => File::I32,
            DType::F16 => return err("a computed binary16 tensor"),
        })
    }
}

/// How int8 activations are held between operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ints {
    /// As int8 codes.
    Codes,
    /// Convolutions, FULLY_CONNECTED and pools read and write Codec9 lanes
    /// ([`crate::resident`]); other operators read codes. Each conversion is a
    /// step of its own.
    Codec9,
}

/// One value and where it is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Register {
    pub file: File,
    /// First cell in its file.
    pub at: usize,
    /// Cells.
    pub len: usize,
    /// The step that first writes it and the last that needs it.
    pub first: usize,
    pub last: usize,
    /// The operator it was made for.
    pub site: Site,
}

impl Register {
    fn cells(&self) -> Range<usize> {
        if self.len == 0 {
            0..0
        } else {
            self.at..self.at + self.len
        }
    }
}

/// Cells per register file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capacity([usize; File::ALL.len()]);

impl Capacity {
    #[must_use]
    pub fn cells(&self, file: File) -> usize {
        self.0[file as usize]
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        File::ALL.iter().map(|&f| self.cells(f) * f.bytes()).sum()
    }

    /// Enough for either: what two programs need that run one after the other.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i].max(other.0[i])))
    }
}

/// One register file: its cells start at a multiple of [`ALIGN`] bytes.
#[derive(Debug)]
struct Cells<T> {
    buf: Vec<T>,
    start: usize,
    len: usize,
}

impl<T: Copy + Default> Cells<T> {
    fn new(len: usize) -> Self {
        if len == 0 {
            return Self {
                buf: Vec::new(),
                start: 0,
                len,
            };
        }
        let slack = ALIGN / size_of::<T>() - 1;
        let buf = vec![T::default(); len + slack];
        let start = buf.as_ptr().align_offset(ALIGN).min(slack);
        Self { buf, start, len }
    }

    fn open(&mut self) -> &mut [T] {
        &mut self.buf[self.start..][..self.len]
    }

    fn read(&self, r: Range<usize>) -> &[T] {
        &self.buf[self.start..][..self.len][r]
    }
}

/// The memory of one execution context. Allocated here and nowhere else.
#[derive(Debug)]
pub struct Scratch {
    f32: Cells<f32>,
    i8: Cells<i8>,
    u8: Cells<u8>,
    i32: Cells<i32>,
    plane: Cells<u64>,
    capacity: Capacity,
    poison: Option<u8>,
}

impl Scratch {
    /// Memory of the given capacity.
    #[must_use]
    pub fn new(capacity: Capacity) -> Self {
        Self {
            f32: Cells::new(capacity.cells(File::F32)),
            i8: Cells::new(capacity.cells(File::I8)),
            u8: Cells::new(capacity.cells(File::U8)),
            i32: Cells::new(capacity.cells(File::I32)),
            plane: Cells::new(capacity.cells(File::Plane)),
            capacity,
            poison: None,
        }
    }

    /// Exactly what `program` needs.
    #[must_use]
    pub fn for_program(program: &Program) -> Self {
        Self::new(program.capacity)
    }

    /// What the largest of `programs` needs, file by file: one memory for
    /// programs that run one after the other.
    #[must_use]
    pub fn for_all(programs: &[&Program]) -> Self {
        let all = programs.iter().map(|p| p.capacity);
        Self::new(all.fold(Capacity::default(), Capacity::max))
    }

    #[must_use]
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    /// Bytes taken from the heap, alignment slack included.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.f32.buf.len() * 4
            + self.i8.buf.len()
            + self.u8.buf.len()
            + self.i32.buf.len() * 4
            + self.plane.buf.len() * 8
    }

    /// Check mode: overwrite every register with `pattern` before a run and as
    /// soon as its last reader is done, so that a step reading a value that is
    /// not there reads the pattern. `None` turns it off.
    pub fn poison(&mut self, pattern: Option<u8>) {
        self.poison = pattern;
    }

    fn spoil(&mut self, r: Option<&Register>, p: u8) {
        let span = |file: File, len: usize| match r {
            None => 0..len,
            Some(r) if r.file == file => r.cells(),
            Some(_) => 0..0,
        };
        let word = u32::from_ne_bytes([p; 4]);
        let n = |f: File| span(f, self.capacity.cells(f));
        let [f, i, u, w, pl] = File::ALL.map(n);
        self.f32.open()[f].fill(f32::from_bits(word));
        self.i8.open()[i].fill(p as i8);
        self.u8.open()[u].fill(p);
        self.i32.open()[w].fill(word as i32);
        self.plane.open()[pl].fill(u64::from_ne_bytes([p; 8]));
    }
}

/// One input of a run, borrowed from the caller.
#[derive(Debug, Clone, Copy)]
pub enum Arg<'a> {
    F32(&'a [f32]),
    I8(&'a [i8]),
    U8(&'a [u8]),
    I32(&'a [i32]),
}

impl Arg<'_> {
    fn kind(&self) -> (DType, usize) {
        match self {
            Arg::F32(v) => (DType::F32, v.len()),
            Arg::I8(v) => (DType::I8, v.len()),
            Arg::U8(v) => (DType::U8, v.len()),
            Arg::I32(v) => (DType::I32, v.len()),
        }
    }
}

/// The type and shape of a model input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Port {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// The outputs of a run, read where the program left them.
#[derive(Debug)]
pub struct Outputs<'m> {
    program: &'m Program,
    scratch: &'m Scratch,
}

macro_rules! output {
    ($name:ident, $t:ty, $file:ident) => {
        /// Output `k`.
        ///
        /// # Errors
        /// No such output, or one of another type.
        pub fn $name(&self, k: usize) -> KResult<&'m [$t]> {
            let r = self.program.outputs.get(k).map(|(_, r)| *r);
            match r.map(|r| self.program.registers[r]) {
                Some(r) if r.file == File::$file => Ok(self.scratch.$name.read(r.cells())),
                _ => err(format!("no {} output {k}", stringify!($name))),
            }
        }
    };
}

impl<'m> Outputs<'m> {
    output!(f32, f32, F32);
    output!(i8, i8, I8);
    output!(u8, u8, U8);
    output!(i32, i32, I32);
}

/// The cells of one step in one file: written, read.
type Opened<'a, T> = ([&'a mut [T]; 2], [&'a [T]; 4]);

/// Where an operand is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Reg(usize),
    Const(usize),
    Input(usize),
}

/// Codec9 lanes: two registers and the zero point they are relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaneReg {
    mag: usize,
    pos: usize,
    zp: i32,
}

#[derive(Debug, Clone, PartialEq)]
enum Const {
    F32(Vec<f32>),
    F16(Vec<F16>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    I32(Vec<i32>),
}

/// An operator on one 8-bit code, tabulated by its reference kernel.
#[derive(Debug, Clone, PartialEq)]
struct Table {
    op: Builtin,
    out: TableOut,
    /// Codes the kernel refuses.
    refused: [bool; 256],
}

#[derive(Debug, Clone, PartialEq)]
enum TableOut {
    F32(Vec<f32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
}

const DIMS: usize = 8;

/// A copy between two strided readings of the same extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Move {
    rank: usize,
    dims: [usize; DIMS],
    from: usize,
    src: [isize; DIMS],
    to: usize,
    dst: [isize; DIMS],
}

impl Move {
    /// The copy over `(extent, source step, destination step)` per dimension,
    /// outermost first, with extents of one dropped and runs merged.
    fn new(from: usize, to: usize, axes: &[(usize, isize, isize)]) -> KResult<Self> {
        let mut kept: Vec<(usize, isize, isize)> = Vec::new();
        for &(n, s, d) in axes.iter().filter(|a| a.0 != 1) {
            match kept.last_mut() {
                Some(l) if l.1 == s * n as isize && l.2 == d * n as isize => {
                    *l = (l.0 * n, s, d);
                }
                _ => kept.push((n, s, d)),
            }
        }
        if kept.len() > DIMS {
            return err(format!("data movement over {} dimensions", kept.len()));
        }
        let mut m = Self {
            rank: kept.len(),
            dims: [1; DIMS],
            from,
            src: [0; DIMS],
            to,
            dst: [0; DIMS],
        };
        for (i, (n, s, d)) in kept.into_iter().enumerate() {
            (m.dims[i], m.src[i], m.dst[i]) = (n, s, d);
        }
        Ok(m)
    }

    /// `n` cells in order.
    fn line(n: usize) -> Self {
        Self::new(0, 0, &[(n, 1, 1)]).expect("one dimension")
    }

    /// The copy that reads element `ids[p]` for output position `p`, if that is
    /// a strided reading.
    fn reading(shape: &[usize], ids: &[i32]) -> KResult<Self> {
        let Some(&first) = ids.first() else {
            return Ok(Self::line(0));
        };
        let steps = Value::strides(shape);
        let axes: Vec<_> = shape
            .iter()
            .zip(&steps)
            .map(|(&n, &s)| {
                let src = if n > 1 { ids[s] - first } else { 0 };
                (n, src as isize, s as isize)
            })
            .collect();
        let m = Self::new(first as usize, 0, &axes)?;
        let mut same = true;
        m.runs(|s, d, n, ss, ds| {
            for k in 0..n as isize {
                let (s, d) = (s as isize + k * ss, d as isize + k * ds);
                same &= ids[d as usize] as isize == s;
            }
        });
        if same {
            Ok(m)
        } else {
            err("data movement that is not a strided reading")
        }
    }

    /// Every innermost run: `(source, destination, length, steps)`.
    fn runs(&self, mut f: impl FnMut(usize, usize, usize, isize, isize)) {
        if self.dims[..self.rank].contains(&0) {
            return;
        }
        let inner = self.rank.saturating_sub(1);
        let (n, ss, ds) = (self.dims[inner], self.src[inner], self.dst[inner]);
        let mut at = [0usize; DIMS];
        let (mut s, mut d) = (self.from as isize, self.to as isize);
        loop {
            f(s as usize, d as usize, n, ss, ds);
            let Some(a) = (0..inner).rev().find(|&a| at[a] + 1 < self.dims[a]) else {
                return;
            };
            at[a] += 1;
            (s, d) = (s + self.src[a], d + self.dst[a]);
            for (e, at) in at.iter_mut().enumerate().take(inner).skip(a + 1) {
                (s, d) = (
                    s - *at as isize * self.src[e],
                    d - *at as isize * self.dst[e],
                );
                *at = 0;
            }
        }
    }

    fn copy<T: Copy>(&self, x: &[T], o: &mut [T]) {
        self.runs(|s, d, n, ss, ds| {
            if (ss, ds) == (1, 1) {
                o[d..d + n].copy_from_slice(&x[s..s + n]);
            } else {
                for k in 0..n as isize {
                    let to = d as isize + k * ds;
                    o[to as usize] = x[(s as isize + k * ss) as usize];
                }
            }
        });
    }
}

/// The int8 binary kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Codes {
    Add(AddI8),
    Mul(MulI8),
    SquaredDifference(SquaredDifferenceI8),
    Div(DivI8),
}

/// Extents of a float window kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Window {
    n: usize,
    ci: usize,
    co: usize,
    axes: [Axis; 2],
    act: Act,
}

/// The operands of a weighted operator: input, filter, bias.
type Weighted = (At, At, Option<At>);

/// One step. Registers are named by number, resolved to cells when it runs.
#[derive(Debug, Clone, PartialEq)]
enum Do {
    /// `slope`: the PRELU that followed, applied to the result here.
    Float {
        op: Builtin,
        act: Act,
        walk: Walk,
        a: At,
        b: At,
        slope: Option<At>,
        out: usize,
    },
    Int {
        op: Builtin,
        walk: Walk,
        a: At,
        b: At,
        out: usize,
    },
    Codes {
        k: Codes,
        walk: Walk,
        a: At,
        b: At,
        out: usize,
    },
    LessF32 {
        walk: Walk,
        a: At,
        b: At,
        out: usize,
    },
    LessI32 {
        walk: Walk,
        a: At,
        b: At,
        out: usize,
    },
    Prelu {
        walk: Walk,
        x: At,
        alpha: At,
        out: usize,
    },
    Unary {
        op: Builtin,
        x: At,
        out: usize,
    },
    Table {
        table: usize,
        x: At,
        out: usize,
    },
    /// f32 to 8-bit codes.
    Quantize {
        scale: f32,
        zp: i32,
        range: (i32, i32),
        x: At,
        out: usize,
    },
    /// `slope` as in [`Do::Float`].
    Conv {
        k: Window,
        with: Weighted,
        slope: Option<At>,
        out: usize,
        room: usize,
    },
    Depthwise {
        k: Window,
        with: Weighted,
        out: usize,
        room: usize,
    },
    Fc {
        row: usize,
        act: Act,
        with: Weighted,
        out: usize,
    },
    Pool {
        k: Pool,
        x: At,
        out: usize,
    },
    Reduce {
        k: Reduce,
        mean: bool,
        x: At,
        out: usize,
    },
    ConvI8 {
        k: Box<ConvI8>,
        with: Weighted,
        out: usize,
    },
    ConvLanes {
        k: Box<ConvI8>,
        x: LaneReg,
        filter: At,
        bias: Option<At>,
        out: LaneReg,
    },
    FcI8 {
        k: Box<FcI8>,
        with: Weighted,
        out: usize,
    },
    FcLanes {
        k: Box<FcI8>,
        x: LaneReg,
        filter: At,
        bias: Option<At>,
        out: LaneReg,
    },
    PoolI8 {
        k: Pool,
        range: (i32, i32),
        x: At,
        out: usize,
    },
    PoolLanes {
        k: Pool,
        range: (i32, i32),
        x: LaneReg,
        out: LaneReg,
    },
    ReduceI8 {
        k: ReduceI8,
        x: At,
        sum: usize,
        out: usize,
    },
    Encode {
        x: At,
        out: LaneReg,
    },
    Decode {
        x: LaneReg,
        out: usize,
    },
    /// Zero every cell of a float register.
    Clear {
        out: usize,
    },
    Move {
        m: Move,
        x: At,
        out: usize,
    },
    MoveLanes {
        m: Move,
        x: LaneReg,
        out: LaneReg,
    },
    /// Rows of `inner` cells picked along an axis of `dim` by i32 indices.
    Gather {
        dim: usize,
        inner: usize,
        x: At,
        ids: At,
        out: usize,
    },
    /// Start counting the trips of the loop at this depth.
    Enter {
        depth: usize,
    },
    /// Leave the loop when the condition is false.
    Unless {
        cond: At,
        to: usize,
    },
    Again {
        depth: usize,
        to: usize,
    },
    /// Where a loop is left: its state and what it reads live until here.
    Exit,
}

/// A model prepared to run in a [`Scratch`].
#[derive(Debug, Clone)]
pub struct Program {
    steps: Vec<Do>,
    registers: Vec<Register>,
    constants: Vec<Const>,
    tables: Vec<Table>,
    inputs: Vec<Port>,
    outputs: Vec<(Port, usize)>,
    capacity: Capacity,
    layouts: Vec<Layout>,
}

/// What a program's memory is made of, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    pub registers: usize,
    /// The largest sum of registers live at one step, file by file: what no
    /// layout with these files can go below.
    pub live: usize,
    /// Alignment: the same sum with every register rounded up (never past the
    /// capacity), minus `live`. `live + alignment + fragmentation == capacity`.
    pub alignment: usize,
    /// Holes: the capacity minus the aligned sum.
    pub fragmentation: usize,
    /// What a [`Scratch`] for this program holds.
    pub capacity: usize,
    /// What one arena of untyped bytes would need instead of one per type.
    pub untyped: usize,
    /// Constants and tables the program owns.
    pub constants: usize,
}

impl Program {
    /// Prepare `model`.
    ///
    /// # Errors
    /// An operator the kernels refuse, a shape that depends on a computed
    /// value, or an improved float lane (only the parity lane is planned).
    pub fn compile(model: &Model, config: Config, ints: Ints) -> KResult<Self> {
        if config.math.is_improved() {
            return err("only the LiteRT-parity float lane has a memory plan");
        }
        let mut p = compile::steps(model, config, ints)?;
        for file in File::ALL {
            let mine = |r: &&mut Register| r.file == file;
            let lives: Vec<Live> = p
                .registers
                .iter_mut()
                .filter(mine)
                .map(|r| Live {
                    len: r.len,
                    first: r.first,
                    last: r.last,
                })
                .collect();
            let align = ALIGN / file.bytes();
            let l = plan::layout(&lives, align);
            plan::check(&lives, &l.at, l.capacity, align)
                .map_err(|c| KernelError(format!("{file:?} registers: {c:?}")))?;
            for (r, &at) in p.registers.iter_mut().filter(mine).zip(&l.at) {
                r.at = at;
            }
            p.capacity.0[file as usize] = l.capacity;
            p.layouts.push(l);
        }
        Ok(p)
    }

    #[must_use]
    pub fn inputs(&self) -> &[Port] {
        &self.inputs
    }

    pub fn outputs(&self) -> impl ExactSizeIterator<Item = &Port> {
        self.outputs.iter().map(|(p, _)| p)
    }

    /// Every value the program computes and where it is kept.
    #[must_use]
    pub fn registers(&self) -> &[Register] {
        &self.registers
    }

    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps.len()
    }

    /// Conversions between int8 codes and Codec9 lanes: `(encodes, decodes)`.
    #[must_use]
    pub fn conversions(&self) -> (usize, usize) {
        let count = |f: fn(&Do) -> bool| self.steps.iter().filter(|s| f(s)).count();
        (
            count(|s| matches!(s, Do::Encode { .. })),
            count(|s| matches!(s, Do::Decode { .. })),
        )
    }

    #[must_use]
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    #[must_use]
    pub fn footprint(&self) -> Footprint {
        let sum = |f: &dyn Fn(&Layout) -> usize| -> usize {
            let files = File::ALL.iter().zip(&self.layouts);
            files.map(|(file, l)| f(l) * file.bytes()).sum()
        };
        let bytes: Vec<Live> = self
            .registers
            .iter()
            .map(|r| Live {
                len: r.len * r.file.bytes(),
                first: r.first,
                last: r.last,
            })
            .collect();
        let constants: usize = self
            .constants
            .iter()
            .map(|c| match c {
                Const::F32(v) => v.len() * 4,
                Const::F16(v) => v.len() * 2,
                Const::I8(v) => v.len(),
                Const::U8(v) => v.len(),
                Const::I32(v) => v.len() * 4,
            })
            .sum();
        let tables: usize = self
            .tables
            .iter()
            .map(|t| match t.out {
                TableOut::F32(_) => 1024,
                TableOut::I8(_) | TableOut::U8(_) => 256,
            })
            .sum();
        Footprint {
            registers: self.registers.len(),
            live: sum(&|l| l.live),
            alignment: sum(&|l| l.aligned - l.live),
            fragmentation: sum(&|l| l.capacity - l.aligned),
            capacity: self.capacity.bytes(),
            untyped: plan::layout(&bytes, ALIGN).capacity,
            constants: constants + tables,
        }
    }

    /// Run on `inputs`, borrowed for the run, in `scratch`.
    ///
    /// # Errors
    /// A scratch that is too small, an input of another type or length, a code
    /// an int8 kernel refuses, or a loop past [`MAX_TRIPS`].
    pub fn run<'m>(&'m self, scratch: &'m mut Scratch, inputs: &[Arg]) -> KResult<Outputs<'m>> {
        for file in File::ALL {
            let (need, have) = (self.capacity.cells(file), scratch.capacity.cells(file));
            if have < need {
                return err(format!("scratch has {have} {file:?} cells of {need}"));
            }
        }
        if inputs.len() != self.inputs.len() {
            return err(format!("{} inputs for {}", inputs.len(), self.inputs.len()));
        }
        for (k, (a, p)) in inputs.iter().zip(&self.inputs).enumerate() {
            if a.kind() != (p.dtype, p.shape.iter().product()) {
                let (t, n) = a.kind();
                return err(format!(
                    "input {k}: {n} {t:?} for {:?} {:?}",
                    p.dtype, p.shape
                ));
            }
        }
        if let Some(p) = scratch.poison {
            scratch.spoil(None, p);
        }
        let mut trips = [0usize; DEPTH];
        let mut pc = 0;
        while let Some(step) = self.steps.get(pc) {
            let next = self.step(step, pc, scratch, inputs, &mut trips)?;
            if let Some(p) = scratch.poison {
                for r in self.registers.iter().filter(|r| r.last == pc) {
                    scratch.spoil(Some(r), p);
                }
            }
            pc = next;
        }
        Ok(Outputs {
            program: self,
            scratch,
        })
    }

    /// Open the registers of one step in one file: up to two written, up to
    /// four read, all disjoint except that a value may be read twice. Operands
    /// that are constants or inputs are read where they are.
    fn open<'a, T: Cell>(
        &'a self,
        file: &'a mut Cells<T>,
        inputs: &[Arg<'a>],
        write: [Option<usize>; 2],
        read: [Option<At>; 4],
    ) -> KResult<Opened<'a, T>> {
        let cells = |r: Option<usize>| {
            r.map(|r| &self.registers[r])
                .filter(|r| r.file == T::FILE)
                .map_or(0..0, Register::cells)
        };
        let reg = |a: Option<At>| match a {
            Some(At::Reg(r)) => Some(r),
            _ => None,
        };
        // A value read twice is opened once.
        let same: [usize; 4] = std::array::from_fn(|i| {
            let first = read.iter().position(|&a| a == read[i]);
            first.expect("it is itself")
        });
        let r: [Range<usize>; 4] = std::array::from_fn(|i| {
            if same[i] == i {
                cells(reg(read[i]))
            } else {
                0..0
            }
        });
        let [r0, r1, r2, r3] = r;
        let all = [cells(write[0]), cells(write[1]), r0, r1, r2, r3];
        let [w0, w1, r0, r1, r2, r3] = file
            .open()
            .get_disjoint_mut(all)
            .map_err(|e| KernelError(format!("registers of one step: {e}")))?;
        let r: [&'a [T]; 4] = [r0, r1, r2, r3];
        let read = std::array::from_fn(|i| match read[i] {
            Some(At::Const(k)) => T::constant(&self.constants[k]),
            Some(At::Input(k)) => T::input(inputs[k]),
            _ => r[same[i]],
        });
        Ok(([w0, w1], read))
    }

    /// A float filter: `v` where it was opened, or the binary16 constant.
    fn filter<'a>(&'a self, at: At, v: &'a [f32]) -> Floats<'a> {
        match at {
            At::Const(k) => match &self.constants[k] {
                Const::F16(v) => Floats::F16(v),
                _ => Floats::F32(v),
            },
            _ => Floats::F32(v),
        }
    }

    /// Run one step; returns the next.
    #[allow(clippy::too_many_lines)] // one arm per step
    fn step(
        &self,
        step: &Do,
        pc: usize,
        m: &mut Scratch,
        inputs: &[Arg],
        trips: &mut [usize; DEPTH],
    ) -> KResult<usize> {
        const NO: Option<usize> = None;
        match step {
            &Do::Float {
                op,
                act,
                ref walk,
                a,
                b,
                slope,
                out,
            } => {
                let read = [Some(a), Some(b), slope, None];
                let ([o, _], [x, y, s, _]) =
                    self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                if slope.is_some() {
                    direct::add_sloped(x, y, s, o);
                } else {
                    kernels::float_binary(walk, x, y, act, op, o)?;
                }
            }
            &Do::Int {
                op,
                ref walk,
                a,
                b,
                out,
            } => {
                let read = [Some(a), Some(b), None, None];
                let ([o, _], [x, y, ..]) = self.open(&mut m.i32, inputs, [Some(out), NO], read)?;
                walk.zip(x, y, o, |x, y| kernels::int_binary(op, x, y));
            }
            &Do::Codes {
                ref k,
                ref walk,
                a,
                b,
                out,
            } => {
                let read = [Some(a), Some(b), None, None];
                let ([o, _], [x, y, ..]) = self.open(&mut m.i8, inputs, [Some(out), NO], read)?;
                match k {
                    Codes::Add(k) => walk.zip(x, y, o, |x, y| k.apply(x, y)),
                    Codes::Mul(k) => walk.zip(x, y, o, |x, y| k.apply(x, y)),
                    Codes::SquaredDifference(k) => walk.zip(x, y, o, |x, y| k.apply(x, y)),
                    Codes::Div(k) => k.run(walk, x, y, o)?,
                }
            }
            &Do::LessF32 {
                ref walk,
                a,
                b,
                out,
            } => {
                let read = [Some(a), Some(b), None, None];
                let (_, [x, y, ..]) = self.open(&mut m.f32, inputs, [NO; 2], read)?;
                let ([o, _], _) = self.open(&mut m.u8, inputs, [Some(out), NO], [None; 4])?;
                walk.zip(x, y, o, |x, y| u8::from(x < y));
            }
            &Do::LessI32 {
                ref walk,
                a,
                b,
                out,
            } => {
                let read = [Some(a), Some(b), None, None];
                let (_, [x, y, ..]) = self.open(&mut m.i32, inputs, [NO; 2], read)?;
                let ([o, _], _) = self.open(&mut m.u8, inputs, [Some(out), NO], [None; 4])?;
                walk.zip(x, y, o, |x, y| u8::from(x < y));
            }
            &Do::Prelu {
                ref walk,
                x,
                alpha,
                out,
            } => {
                let read = [Some(x), Some(alpha), None, None];
                let ([o, _], [v, a, ..]) = self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                walk.zip(v, a, o, kernels::prelu_f32);
            }
            &Do::Unary { op, x, out } => {
                let read = [Some(x), None, None, None];
                let ([o, _], [x, ..]) = self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                let f = |x: &[f32], o: &mut [f32], f: fn(f32) -> f32| {
                    o.iter_mut().zip(x).for_each(|(o, &x)| *o = f(x));
                };
                match op {
                    Builtin::Neg => o.iter_mut().zip(x).for_each(|(o, x)| *o = -x),
                    Builtin::Sqrt => o.iter_mut().zip(x).for_each(|(o, x)| *o = x.sqrt()),
                    Builtin::Rsqrt => {
                        o.iter_mut().zip(x).for_each(|(o, x)| *o = 1.0 / x.sqrt());
                    }
                    Builtin::Relu => {
                        let relu = kernels::relu_f32;
                        o.iter_mut().zip(x).for_each(|(o, &x)| *o = relu(x));
                    }
                    Builtin::Logistic => f(x, o, kernels::logistic_f32),
                    Builtin::Tanh => f(x, o, f32::tanh),
                    other => return err(format!("{other:?} is not an f32 unary")),
                }
            }
            &Do::Table { table, x, out } => self.table(&self.tables[table], x, out, m, inputs)?,
            &Do::Quantize {
                scale,
                zp,
                range,
                x,
                out,
            } => {
                let read = [Some(x), None, None, None];
                let (_, [x, ..]) = self.open(&mut m.f32, inputs, [NO; 2], read)?;
                let ([i, _], _) = self.open(&mut m.i8, inputs, [Some(out), NO], [None; 4])?;
                let ([u, _], _) = self.open(&mut m.u8, inputs, [Some(out), NO], [None; 4])?;
                for (o, &x) in i.iter_mut().zip(x) {
                    *o = affine_code(x, scale, zp, range) as i8;
                }
                for (o, &x) in u.iter_mut().zip(x) {
                    *o = affine_code(x, scale, zp, range) as u8;
                }
            }
            &Do::Conv {
                ref k,
                with: (x, filter, bias),
                slope,
                out,
                room,
            } => {
                let read = [Some(x), Some(filter), bias, slope];
                let write = [Some(out), Some(room)];
                let ([o, room], [x, f, b, s]) = self.open(&mut m.f32, inputs, write, read)?;
                let (f, b, n) = (self.filter(filter, f), bias.map(|_| b), [k.n, k.ci]);
                if slope.is_some() {
                    direct::conv(x, n, f, b, k.co, k.axes, direct::sloped(s), o, room);
                } else {
                    let act = direct::each(|v| kernels::clamp_f32(k.act, v));
                    direct::conv(x, n, f, b, k.co, k.axes, act, o, room);
                }
            }
            &Do::Depthwise {
                ref k,
                with: (x, filter, bias),
                out,
                room,
            } => {
                let read = [Some(x), Some(filter), bias, None];
                let write = [Some(out), Some(room)];
                let ([o, room], [x, f, b, _]) = self.open(&mut m.f32, inputs, write, read)?;
                direct::depthwise(
                    x,
                    [k.n, k.ci],
                    self.filter(filter, f),
                    bias.map(|_| b),
                    k.axes,
                    |v| kernels::clamp_f32(k.act, v),
                    o,
                    room,
                );
            }
            &Do::Fc {
                row,
                act,
                with: (x, filter, bias),
                out,
            } => {
                let read = [Some(x), Some(filter), bias, None];
                let ([o, _], [x, f, b, _]) =
                    self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                kernels::fc_f32_into(x, f, bias.map(|_| b), row, act, o);
            }
            &Do::Pool { ref k, x, out } => {
                let read = [Some(x), None, None, None];
                let ([o, _], [x, ..]) = self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                k.run_f32(x, o);
            }
            &Do::Reduce {
                ref k,
                mean,
                x,
                out,
            } => {
                let read = [Some(x), None, None, None];
                let ([o, _], [x, ..]) = self.open(&mut m.f32, inputs, [Some(out), NO], read)?;
                k.run_f32(x, mean, o);
            }
            &Do::ConvI8 {
                ref k,
                with: (x, filter, bias),
                out,
            } => {
                let (_, [b, ..]) =
                    self.open(&mut m.i32, inputs, [NO; 2], [bias, None, None, None])?;
                let read = [Some(x), Some(filter), None, None];
                let ([o, _], [x, f, ..]) = self.open(&mut m.i8, inputs, [Some(out), NO], read)?;
                k.run(x, f, bias.map(|_| b), o);
            }
            &Do::ConvLanes {
                ref k,
                x,
                filter,
                bias,
                out,
            } => {
                let (_, [b, ..]) =
                    self.open(&mut m.i32, inputs, [NO; 2], [bias, None, None, None])?;
                let (_, [f, ..]) =
                    self.open(&mut m.i8, inputs, [NO; 2], [Some(filter), None, None, None])?;
                let (x, mut o) = self.lanes(&mut m.u8, &mut m.plane, x, out)?;
                resident::conv_lanes(k, x, f, bias.map(|_| b), &mut o);
            }
            &Do::FcI8 {
                ref k,
                with: (x, filter, bias),
                out,
            } => {
                let (_, [b, ..]) =
                    self.open(&mut m.i32, inputs, [NO; 2], [bias, None, None, None])?;
                let read = [Some(x), Some(filter), None, None];
                let ([o, _], [x, f, ..]) = self.open(&mut m.i8, inputs, [Some(out), NO], read)?;
                k.run(x, f, bias.map(|_| b), o);
            }
            &Do::FcLanes {
                ref k,
                x,
                filter,
                bias,
                out,
            } => {
                let (_, [b, ..]) =
                    self.open(&mut m.i32, inputs, [NO; 2], [bias, None, None, None])?;
                let (_, [f, ..]) =
                    self.open(&mut m.i8, inputs, [NO; 2], [Some(filter), None, None, None])?;
                let (x, mut o) = self.lanes(&mut m.u8, &mut m.plane, x, out)?;
                resident::fc_lanes(k, x, f, bias.map(|_| b), &mut o);
            }
            &Do::PoolI8 {
                ref k,
                range,
                x,
                out,
            } => {
                let read = [Some(x), None, None, None];
                let ([o, _], [x, ..]) = self.open(&mut m.i8, inputs, [Some(out), NO], read)?;
                k.run_i8(x, range, o);
            }
            &Do::PoolLanes {
                ref k,
                range,
                x,
                out,
            } => {
                let (x, mut o) = self.lanes(&mut m.u8, &mut m.plane, x, out)?;
                resident::pool_lanes(k, range, x, &mut o);
            }
            &Do::ReduceI8 { ref k, x, sum, out } => {
                let ([sum, _], _) = self.open(&mut m.i32, inputs, [Some(sum), NO], [None; 4])?;
                let read = [Some(x), None, None, None];
                let ([o, _], [x, ..]) = self.open(&mut m.i8, inputs, [Some(out), NO], read)?;
                k.run(x, sum, o);
            }
            &Do::Encode { x, out } => {
                let read = [Some(x), None, None, None];
                let (_, [x, ..]) = self.open(&mut m.i8, inputs, [NO; 2], read)?;
                let ([mag, _], _) = self.open(&mut m.u8, inputs, [Some(out.mag), NO], [None; 4])?;
                let ([pos, _], _) =
                    self.open(&mut m.plane, inputs, [Some(out.pos), NO], [None; 4])?;
                LanesMut::new(mag, pos, out.zp).encode(x);
            }
            &Do::Decode { x, out } => {
                let mag = [Some(At::Reg(x.mag)), None, None, None];
                let pos = [Some(At::Reg(x.pos)), None, None, None];
                let (_, [mag, ..]) = self.open(&mut m.u8, inputs, [NO; 2], mag)?;
                let (_, [pos, ..]) = self.open(&mut m.plane, inputs, [NO; 2], pos)?;
                let ([o, _], _) = self.open(&mut m.i8, inputs, [Some(out), NO], [None; 4])?;
                Lanes::new(mag, pos, x.zp).decode(o);
            }
            &Do::Clear { out } => {
                let ([o, _], _) = self.open(&mut m.f32, inputs, [Some(out), NO], [None; 4])?;
                o.fill(0.0);
            }
            &Do::Move { m: ref mv, x, out } => {
                fn go<T: Cell>(
                    p: &Program,
                    file: &mut Cells<T>,
                    inputs: &[Arg],
                    mv: &Move,
                    x: At,
                    out: usize,
                ) -> KResult<()> {
                    let read = [Some(x), None, None, None];
                    let ([o, _], [x, ..]) = p.open(file, inputs, [Some(out), None], read)?;
                    mv.copy(x, o);
                    Ok(())
                }
                match self.registers[out].file {
                    File::F32 => go(self, &mut m.f32, inputs, mv, x, out)?,
                    File::I8 => go(self, &mut m.i8, inputs, mv, x, out)?,
                    File::U8 => go(self, &mut m.u8, inputs, mv, x, out)?,
                    File::I32 => go(self, &mut m.i32, inputs, mv, x, out)?,
                    File::Plane => return err("a presence plane is moved with its lanes"),
                }
            }
            &Do::MoveLanes { m: ref mv, x, out } => {
                let (x, mut o) = self.lanes(&mut m.u8, &mut m.plane, x, out)?;
                mv.runs(|s, d, n, ss, ds| {
                    for k in 0..n as isize {
                        let (s, d) = (s as isize + k * ss, d as isize + k * ds);
                        o.copy(d as usize, &x, s as usize);
                    }
                });
            }
            &Do::Gather {
                dim,
                inner,
                x,
                ids,
                out,
            } => {
                fn pick<T: Copy>(
                    x: &[T],
                    ids: &[i32],
                    (dim, inner): (usize, usize),
                    o: &mut [T],
                ) -> KResult<()> {
                    if let Some(i) = ids.iter().find(|&&i| i < 0 || i as usize >= dim) {
                        return err(format!("GATHER index {i} outside {dim}"));
                    }
                    let block = (dim * inner).max(1);
                    let rows = x
                        .chunks_exact(block)
                        .flat_map(|x| ids.iter().map(move |&i| &x[i as usize * inner..][..inner]));
                    for (o, row) in o.chunks_exact_mut(inner.max(1)).zip(rows) {
                        o.copy_from_slice(row);
                    }
                    Ok(())
                }
                let (w, by) = ([Some(out), NO], (dim, inner));
                let both = [Some(x), Some(ids), None, None];
                let (only_x, only_ids) = ([both[0], None, None, None], [both[1], None, None, None]);
                if self.registers[out].file == File::I32 {
                    let ([o, _], [x, ids, ..]) = self.open(&mut m.i32, inputs, w, both)?;
                    pick(x, ids, by, o)?;
                } else {
                    let (_, [ids, ..]) = self.open(&mut m.i32, inputs, [NO; 2], only_ids)?;
                    let ([o, _], [v, ..]) = self.open(&mut m.f32, inputs, w, only_x)?;
                    pick(v, ids, by, o)?;
                    let ([o, _], [v, ..]) = self.open(&mut m.i8, inputs, w, only_x)?;
                    pick(v, ids, by, o)?;
                    let ([o, _], [v, ..]) = self.open(&mut m.u8, inputs, w, only_x)?;
                    pick(v, ids, by, o)?;
                }
            }
            &Do::Enter { depth } => trips[depth] = 0,
            &Do::Unless { cond, to } => {
                let read = [Some(cond), None, None, None];
                let (_, [c, ..]) = self.open(&mut m.u8, inputs, [NO; 2], read)?;
                if c == [0] {
                    return Ok(to);
                }
            }
            &Do::Again { depth, to } => {
                trips[depth] += 1;
                if trips[depth] >= MAX_TRIPS {
                    return err(format!("WHILE exceeded {MAX_TRIPS} iterations"));
                }
                return Ok(to);
            }
            Do::Exit => {}
        }
        Ok(pc + 1)
    }

    /// Two lane operands of one step: read `x`, write `out`.
    fn lanes<'a>(
        &'a self,
        mag: &'a mut Cells<u8>,
        pos: &'a mut Cells<u64>,
        x: LaneReg,
        out: LaneReg,
    ) -> KResult<(Lanes<'a>, LanesMut<'a>)> {
        let read = |r| [Some(At::Reg(r)), None, None, None];
        let ([om, _], [xm, ..]) = self.open(mag, &[], [Some(out.mag), None], read(x.mag))?;
        let ([op, _], [xp, ..]) = self.open(pos, &[], [Some(out.pos), None], read(x.pos))?;
        Ok((Lanes::new(xm, xp, x.zp), LanesMut::new(om, op, out.zp)))
    }

    fn table(&self, t: &Table, x: At, out: usize, m: &mut Scratch, inputs: &[Arg]) -> KResult<()> {
        /// `o[i] = table[codes[i]]`; whether a refused code was read.
        fn look<T: Copy>(
            t: &Table,
            table: &[T],
            o: &mut [T],
            codes: impl Iterator<Item = u8>,
        ) -> bool {
            let mut refused = false;
            for (o, q) in o.iter_mut().zip(codes) {
                refused |= t.refused[usize::from(q)];
                *o = table[usize::from(q)];
            }
            refused
        }
        let (r, w, none) = ([Some(x), None, None, None], [Some(out), None], [None; 4]);
        // The operand is in one of the two 8-bit files; the other reads empty.
        let refused = match &t.out {
            TableOut::F32(table) => {
                let ([o, _], _) = self.open(&mut m.f32, inputs, w, none)?;
                let (_, [i, ..]) = self.open(&mut m.i8, inputs, [None; 2], r)?;
                let (_, [u, ..]) = self.open(&mut m.u8, inputs, [None; 2], r)?;
                look(
                    t,
                    table,
                    o,
                    i.iter().map(|&q| q as u8).chain(u.iter().copied()),
                )
            }
            TableOut::I8(table) => {
                let ([o, _], [i, ..]) = self.open(&mut m.i8, inputs, w, r)?;
                let (_, [u, ..]) = self.open(&mut m.u8, inputs, [None; 2], r)?;
                look(
                    t,
                    table,
                    o,
                    i.iter().map(|&q| q as u8).chain(u.iter().copied()),
                )
            }
            TableOut::U8(table) => {
                let ([o, _], [u, ..]) = self.open(&mut m.u8, inputs, w, r)?;
                let (_, [i, ..]) = self.open(&mut m.i8, inputs, [None; 2], r)?;
                look(
                    t,
                    table,
                    o,
                    i.iter().map(|&q| q as u8).chain(u.iter().copied()),
                )
            }
        };
        if refused {
            return err(format!("{:?} of a code outside its domain", t.op));
        }
        Ok(())
    }
}

/// An element type and the file it lives in.
trait Cell: Copy + Default {
    const FILE: File;
    fn constant(c: &Const) -> &[Self];
    fn input(a: Arg<'_>) -> &[Self];
}

macro_rules! cell {
    ($t:ty, $file:ident, $constant:pat => $c:expr, $input:pat => $i:expr) => {
        impl Cell for $t {
            const FILE: File = File::$file;
            fn constant(c: &Const) -> &[Self] {
                match c {
                    $constant => $c,
                    _ => &[],
                }
            }
            fn input(a: Arg<'_>) -> &[Self] {
                match a {
                    $input => $i,
                    _ => &[],
                }
            }
        }
    };
}
cell!(f32, F32, Const::F32(v) => v, Arg::F32(v) => v);
cell!(i8, I8, Const::I8(v) => v, Arg::I8(v) => v);
cell!(u8, U8, Const::U8(v) => v, Arg::U8(v) => v);
cell!(i32, I32, Const::I32(v) => v, Arg::I32(v) => v);

impl Cell for u64 {
    const FILE: File = File::Plane;
    fn constant(_: &Const) -> &[Self] {
        &[]
    }
    fn input(_: Arg<'_>) -> &[Self] {
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `b = -a`, `c = -b`, `d = b + b` over 20 values.
    fn chain() -> Program {
        let live = |at, first, last| Register {
            file: File::F32,
            at,
            len: 20,
            first,
            last,
            site: (0, 0),
        };
        let neg = |x, out| Do::Unary {
            op: Builtin::Neg,
            x,
            out,
        };
        let port = Port {
            dtype: DType::F32,
            shape: vec![20],
        };
        let mut capacity = Capacity::default();
        capacity.0[File::F32 as usize] = 64;
        Program {
            steps: vec![
                neg(At::Input(0), 0),
                neg(At::Reg(0), 1),
                Do::Float {
                    op: Builtin::Add,
                    act: Act::None,
                    walk: Walk::new(&[20], &[20]).unwrap().1,
                    a: At::Reg(0),
                    b: At::Reg(0),
                    slope: None,
                    out: 2,
                },
            ],
            registers: vec![live(0, 0, 2), live(32, 1, 1), live(32, 2, 3)],
            constants: Vec::new(),
            tables: Vec::new(),
            inputs: vec![port.clone()],
            outputs: vec![(port, 2)],
            capacity,
            layouts: Vec::new(),
        }
    }

    #[test]
    fn registers_that_overlap_or_leave_the_file_are_refused_when_opened() {
        let x = [1.5f32; 20];
        let run = |p: &Program| {
            let mut m = Scratch::for_program(p);
            p.run(&mut m, &[Arg::F32(&x)])
                .map(|o| o.f32(0).unwrap().to_vec())
        };
        assert_eq!(run(&chain()), Ok(vec![-3.0; 20]), "one value read twice");
        for at in [0, 19, 50] {
            let mut p = chain();
            p.registers[1].at = at;
            let e = run(&p).unwrap_err().0;
            assert!(e.contains("registers of one step"), "{at}: {e}");
        }
    }

    #[test]
    fn a_value_read_after_its_last_step_shows_under_poison() {
        let x = [1.5f32; 20];
        let mut p = chain();
        p.registers[0].last = 1; // step 2 still reads it
        let mut m = Scratch::for_program(&p);
        let ok = |m: &mut Scratch| p.run(m, &[Arg::F32(&x)]).unwrap().f32(0).unwrap()[0];
        assert_eq!(ok(&mut m), -3.0, "unnoticed");
        m.poison(Some(0x55));
        assert_ne!(ok(&mut m), -3.0);
    }

    #[test]
    fn registers_start_on_a_cache_line() {
        let cells = Cells::<u8>::new(100);
        assert_eq!(cells.read(0..1).as_ptr().addr() % ALIGN, 0);
        let cells = Cells::<u64>::new(3);
        assert_eq!(cells.read(0..3).as_ptr().addr() % ALIGN, 0);
        assert_eq!(Cells::<f32>::new(0).buf.capacity(), 0);
    }

    #[test]
    fn a_move_merges_runs_and_refuses_what_is_not_strided() {
        let m = Move::reading(&[2, 1, 3], &[0, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!((m.rank, m.dims[0]), (1, 6), "one run");
        let m = Move::reading(&[3, 2], &[5, 2, 4, 1, 3, 0]).unwrap();
        let mut o = [0u8; 6];
        m.copy(&[10, 11, 12, 13, 14, 15], &mut o);
        assert_eq!(o, [15, 12, 14, 11, 13, 10]);
        assert!(Move::reading(&[4], &[0, 1, 2, 4]).is_err());
    }
}
