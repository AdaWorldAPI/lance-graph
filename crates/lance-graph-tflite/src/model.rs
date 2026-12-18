//! The cold TFLite intake: a `.tflite` FlatBuffer decoded into plain structs.
//!
//! Slot numbers and defaults are pinned from the generated schema shipped in
//! `ai_edge_litert` (`schema_py_generated.py`), the same schema the reference
//! interpreter reads. Every builtin operator, option value and tensor feature
//! this probe does not implement is a typed refusal ([`Refusal`]), never a
//! silent default: an unknown op, a custom op, a non-zero dilation that is not
//! handled, sparsity, variable tensors, a buffer offset outside the file, and
//! so on.

use crate::fb::{Buf, FbError, Table};

/// File identifier at bytes 4..8 of every TFLite FlatBuffer.
pub const FILE_ID: &[u8; 4] = b"TFL3";

/// Why the intake refused a model.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    Fb(FbError),
    NotTflite,
    /// Schema version other than 3.
    Version(u32),
    UnknownOperator {
        code: i32,
        version: i32,
    },
    CustomOperator(String),
    UnsupportedOption {
        op: Builtin,
        what: &'static str,
        value: i64,
    },
    UnsupportedTensor {
        subgraph: usize,
        tensor: usize,
        what: &'static str,
    },
    UnsupportedType(i8),
    BadIndex {
        what: &'static str,
        index: i64,
    },
}

impl From<FbError> for Refusal {
    fn from(e: FbError) -> Self {
        Refusal::Fb(e)
    }
}

/// The builtin operators this probe implements (`BuiltinOperator` codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Builtin {
    Add,
    AveragePool2d,
    Concatenation,
    Conv2d,
    Dequantize,
    FullyConnected,
    Logistic,
    MaxPool2d,
    Mul,
    Reshape,
    Tanh,
    Gather,
    Transpose,
    Sub,
    StridedSlice,
    Split,
    Less,
    Slice,
    Pack,
    ReverseV2,
    Quantize,
    While,
    // Float graph builtins (D-TFLP Blendshape V2 intake, EXO-628).
    Mean,
    Div,
    Neg,
    Sum,
    Sqrt,
    Rsqrt,
    SquaredDifference,
    // Face detector / FaceMesh V2 builtins (EXO-628, PR E).
    DepthwiseConv2d,
    Relu,
    Pad,
    Prelu,
}

impl Builtin {
    /// The `BuiltinOperator` code, as in the schema.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Builtin::Add => 0,
            Builtin::AveragePool2d => 1,
            Builtin::Concatenation => 2,
            Builtin::Conv2d => 3,
            Builtin::Dequantize => 6,
            Builtin::FullyConnected => 9,
            Builtin::Logistic => 14,
            Builtin::MaxPool2d => 17,
            Builtin::Mul => 18,
            Builtin::Reshape => 22,
            Builtin::Tanh => 28,
            Builtin::Gather => 36,
            Builtin::Transpose => 39,
            Builtin::Sub => 41,
            Builtin::StridedSlice => 45,
            Builtin::Split => 49,
            Builtin::Less => 58,
            Builtin::Slice => 65,
            Builtin::Pack => 83,
            Builtin::ReverseV2 => 105,
            Builtin::Quantize => 114,
            Builtin::While => 119,
            Builtin::Mean => 40,
            Builtin::Div => 42,
            Builtin::Neg => 59,
            Builtin::Sum => 74,
            Builtin::Sqrt => 75,
            Builtin::Rsqrt => 76,
            Builtin::SquaredDifference => 99,
            Builtin::DepthwiseConv2d => 4,
            Builtin::Relu => 19,
            Builtin::Pad => 34,
            Builtin::Prelu => 54,
        }
    }

    pub const ALL: [Builtin; 33] = [
        Builtin::Add,
        Builtin::AveragePool2d,
        Builtin::Concatenation,
        Builtin::Conv2d,
        Builtin::Dequantize,
        Builtin::FullyConnected,
        Builtin::Logistic,
        Builtin::MaxPool2d,
        Builtin::Mul,
        Builtin::Reshape,
        Builtin::Tanh,
        Builtin::Gather,
        Builtin::Transpose,
        Builtin::Sub,
        Builtin::StridedSlice,
        Builtin::Split,
        Builtin::Less,
        Builtin::Slice,
        Builtin::Pack,
        Builtin::ReverseV2,
        Builtin::Quantize,
        Builtin::While,
        Builtin::Mean,
        Builtin::Div,
        Builtin::Neg,
        Builtin::Sum,
        Builtin::Sqrt,
        Builtin::Rsqrt,
        Builtin::SquaredDifference,
        Builtin::DepthwiseConv2d,
        Builtin::Relu,
        Builtin::Pad,
        Builtin::Prelu,
    ];

    fn from_code(code: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.code() == code)
    }
}

/// Tensor element types this probe carries (`TensorType` codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    /// IEEE binary16 storage (constants only; widened by DEQUANTIZE).
    F16,
    I32,
    U8,
    Bool,
    I8,
}

impl DType {
    fn from_code(c: i8) -> Result<Self, Refusal> {
        Ok(match c {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::I32,
            3 => DType::U8,
            6 => DType::Bool,
            9 => DType::I8,
            other => return Err(Refusal::UnsupportedType(other)),
        })
    }
}

/// Affine quantization: `real = scale * (q - zero_point)`, per tensor or per
/// channel along `dim`.
#[derive(Debug, Clone, PartialEq)]
pub struct Quant {
    pub scale: Vec<f32>,
    pub zero_point: Vec<i64>,
    pub dim: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<i32>,
    /// Index into [`Model::buffers`]; buffer 0 is the empty sentinel.
    pub buffer: u32,
    pub quant: Option<Quant>,
}

/// TFLite `Padding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    Same,
    Valid,
}

/// TFLite fused activation (only the two the probe implements).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None,
    Relu,
}

/// The options this probe reads, per operator.
#[derive(Debug, Clone, PartialEq)]
pub enum Options {
    None,
    Conv2d {
        padding: Padding,
        stride: (i32, i32),
        act: Act,
    },
    /// DEPTHWISE_CONV_2D; `depth_multiplier` is 1 (others are refused).
    Depthwise {
        padding: Padding,
        stride: (i32, i32),
        act: Act,
    },
    Pool2d {
        padding: Padding,
        stride: (i32, i32),
        filter: (i32, i32),
        act: Act,
    },
    FullyConnected {
        act: Act,
        keep_num_dims: bool,
    },
    Elementwise {
        act: Act,
    },
    Concatenation {
        axis: i32,
        act: Act,
    },
    Split {
        num_splits: i32,
    },
    Gather {
        axis: i32,
    },
    Pack {
        count: i32,
        axis: i32,
    },
    StridedSlice {
        begin_mask: i32,
        end_mask: i32,
        /// Axes taken at `begin` only and removed from the output shape.
        shrink_axis_mask: i32,
    },
    While {
        cond: usize,
        body: usize,
    },
    /// MEAN / SUM (`ReducerOptions`): the axes come from input 1.
    Reducer {
        keep_dims: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Op {
    pub op: Builtin,
    pub version: i32,
    /// Tensor indices; `-1` is an absent optional input.
    pub inputs: Vec<i32>,
    pub outputs: Vec<i32>,
    pub options: Options,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Subgraph {
    pub name: String,
    pub tensors: Vec<Tensor>,
    pub inputs: Vec<i32>,
    pub outputs: Vec<i32>,
    pub ops: Vec<Op>,
}

/// A decoded model. Buffers borrow the file in place.
pub struct Model<'a> {
    pub subgraphs: Vec<Subgraph>,
    pub buffers: Vec<&'a [u8]>,
}

impl Model<'_> {
    /// The constant bytes of tensor `t`, or `None` when it has none.
    #[must_use]
    pub fn constant(&self, t: &Tensor) -> Option<&[u8]> {
        self.buffers
            .get(t.buffer as usize)
            .copied()
            .filter(|b| !b.is_empty())
    }
}

fn act(op: Builtin, raw: i8) -> Result<Act, Refusal> {
    match raw {
        0 => Ok(Act::None),
        1 => Ok(Act::Relu),
        v => Err(Refusal::UnsupportedOption {
            op,
            what: "fused_activation_function",
            value: v.into(),
        }),
    }
}

fn padding(op: Builtin, raw: i8) -> Result<Padding, Refusal> {
    match raw {
        0 => Ok(Padding::Same),
        1 => Ok(Padding::Valid),
        v => Err(Refusal::UnsupportedOption {
            op,
            what: "padding",
            value: v.into(),
        }),
    }
}

fn require(op: Builtin, what: &'static str, value: i64, ok: bool) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        Err(Refusal::UnsupportedOption { op, what, value })
    }
}

/// `BuiltinOptions` union tags this probe reads.
mod opt_tag {
    pub const NONE: u8 = 0;
    pub const CONV2D: u8 = 1;
    pub const POOL2D: u8 = 5;
    pub const FULLY_CONNECTED: u8 = 8;
    pub const CONCATENATION: u8 = 10;
    pub const ADD: u8 = 11;
    pub const RESHAPE: u8 = 17;
    pub const MUL: u8 = 21;
    pub const GATHER: u8 = 23;
    pub const TRANSPOSE: u8 = 26;
    pub const SUB: u8 = 28;
    pub const STRIDED_SLICE: u8 = 32;
    pub const SPLIT: u8 = 35;
    pub const DEQUANTIZE: u8 = 38;
    pub const LESS: u8 = 41;
    pub const SLICE: u8 = 48;
    pub const PACK: u8 = 59;
    pub const REVERSE_V2: u8 = 81;
    pub const QUANTIZE: u8 = 89;
    pub const WHILE: u8 = 93;
    pub const REDUCER: u8 = 27;
    pub const DIV: u8 = 29;
    pub const NEG: u8 = 42;
    pub const SQUARED_DIFFERENCE: u8 = 76;
    pub const DEPTHWISE_CONV2D: u8 = 2;
    pub const PAD: u8 = 22;
}

/// The options table, checked against the union tag the operator expects.
fn options(
    op: Builtin,
    tag: u8,
    t: Option<Table<'_>>,
    subgraphs: usize,
) -> Result<Options, Refusal> {
    use opt_tag as g;
    let expect = match op {
        Builtin::Conv2d => g::CONV2D,
        Builtin::AveragePool2d | Builtin::MaxPool2d => g::POOL2D,
        Builtin::FullyConnected => g::FULLY_CONNECTED,
        Builtin::Concatenation => g::CONCATENATION,
        Builtin::Add => g::ADD,
        Builtin::Mul => g::MUL,
        Builtin::Sub => g::SUB,
        Builtin::Gather => g::GATHER,
        Builtin::StridedSlice => g::STRIDED_SLICE,
        Builtin::Split => g::SPLIT,
        Builtin::Pack => g::PACK,
        Builtin::While => g::WHILE,
        // Option-free operators: the tag is NONE or the op's empty table.
        Builtin::Reshape => g::RESHAPE,
        Builtin::Transpose => g::TRANSPOSE,
        Builtin::Dequantize => g::DEQUANTIZE,
        Builtin::Less => g::LESS,
        Builtin::Slice => g::SLICE,
        Builtin::ReverseV2 => g::REVERSE_V2,
        Builtin::Quantize => g::QUANTIZE,
        Builtin::Mean | Builtin::Sum => g::REDUCER,
        Builtin::Div => g::DIV,
        Builtin::Neg => g::NEG,
        Builtin::SquaredDifference => g::SQUARED_DIFFERENCE,
        Builtin::DepthwiseConv2d => g::DEPTHWISE_CONV2D,
        // PAD carries an empty PadOptions table in some converters, none in others.
        Builtin::Pad => g::PAD,
        Builtin::Logistic
        | Builtin::Tanh
        | Builtin::Sqrt
        | Builtin::Rsqrt
        | Builtin::Relu
        | Builtin::Prelu => g::NONE,
    };
    if tag != g::NONE && tag != expect {
        return Err(Refusal::UnsupportedOption {
            op,
            what: "builtin_options_type",
            value: tag.into(),
        });
    }
    let Some(t) = t.filter(|_| tag != g::NONE) else {
        // Absent table: every field takes its schema default.
        return match op {
            Builtin::Conv2d
            | Builtin::DepthwiseConv2d
            | Builtin::AveragePool2d
            | Builtin::MaxPool2d
            | Builtin::Split
            | Builtin::Pack
            | Builtin::While => Err(Refusal::UnsupportedOption {
                op,
                what: "missing options",
                value: 0,
            }),
            Builtin::FullyConnected => Ok(Options::FullyConnected {
                act: Act::None,
                keep_num_dims: false,
            }),
            Builtin::Add | Builtin::Mul | Builtin::Sub | Builtin::Div => {
                Ok(Options::Elementwise { act: Act::None })
            }
            Builtin::Mean | Builtin::Sum => Ok(Options::Reducer { keep_dims: false }),
            Builtin::Concatenation => Ok(Options::Concatenation {
                axis: 0,
                act: Act::None,
            }),
            Builtin::Gather => Ok(Options::Gather { axis: 0 }),
            Builtin::StridedSlice => Ok(Options::StridedSlice {
                begin_mask: 0,
                end_mask: 0,
                shrink_axis_mask: 0,
            }),
            _ => Ok(Options::None),
        };
    };
    Ok(match op {
        Builtin::Conv2d => {
            // Conv2DOptions: padding 0, stride_w 1, stride_h 2, act 3, dilation_w 4 (=1), dilation_h 5 (=1), quantized_bias_type 6.
            let dw = t.i32_or(4, 1)?;
            let dh = t.i32_or(5, 1)?;
            require(op, "dilation", i64::from(dw.max(dh)), dw == 1 && dh == 1)?;
            let qbt = t.i8_or(6, 0)?;
            require(op, "quantized_bias_type", qbt.into(), qbt == 0)?;
            Options::Conv2d {
                padding: padding(op, t.i8_or(0, 0)?)?,
                stride: (t.i32_or(2, 0)?, t.i32_or(1, 0)?),
                act: act(op, t.i8_or(3, 0)?)?,
            }
        }
        Builtin::DepthwiseConv2d => {
            // DepthwiseConv2DOptions: padding 0, stride_w 1, stride_h 2, depth_multiplier 3 (=1),
            // fused_activation 4, dilation_w 5 (=1), dilation_h 6 (=1).
            let dm = t.i32_or(3, 1)?;
            require(op, "depth_multiplier", dm.into(), dm == 1)?;
            let dw = t.i32_or(5, 1)?;
            let dh = t.i32_or(6, 1)?;
            require(op, "dilation", i64::from(dw.max(dh)), dw == 1 && dh == 1)?;
            Options::Depthwise {
                padding: padding(op, t.i8_or(0, 0)?)?,
                stride: (t.i32_or(2, 0)?, t.i32_or(1, 0)?),
                act: act(op, t.i8_or(4, 0)?)?,
            }
        }
        Builtin::AveragePool2d | Builtin::MaxPool2d => Options::Pool2d {
            // Pool2DOptions: padding 0, stride_w 1, stride_h 2, filter_w 3, filter_h 4, act 5.
            padding: padding(op, t.i8_or(0, 0)?)?,
            stride: (t.i32_or(2, 0)?, t.i32_or(1, 0)?),
            filter: (t.i32_or(4, 0)?, t.i32_or(3, 0)?),
            act: act(op, t.i8_or(5, 0)?)?,
        },
        Builtin::FullyConnected => {
            // FullyConnectedOptions: act 0, weights_format 1, keep_num_dims 2, asymmetric_quantize_inputs 3, quantized_bias_type 4, quant_spec 5.
            let wf = t.i8_or(1, 0)?;
            require(op, "weights_format", wf.into(), wf == 0)?;
            let asym = t.bool_or(3, false)?;
            require(op, "asymmetric_quantize_inputs", asym.into(), !asym)?;
            let qbt = t.i8_or(4, 0)?;
            require(op, "quantized_bias_type", qbt.into(), qbt == 0)?;
            require(op, "quant_spec", 1, !t.has(5)?)?;
            Options::FullyConnected {
                act: act(op, t.i8_or(0, 0)?)?,
                keep_num_dims: t.bool_or(2, false)?,
            }
        }
        // Add/Sub: act 0, pot_scale_int16 1 (int16 only; int8 ignores it). Mul: act 0.
        Builtin::Add | Builtin::Mul | Builtin::Sub => Options::Elementwise {
            act: act(op, t.i8_or(0, 0)?)?,
        },
        // DivOptions: act 0.
        Builtin::Div => Options::Elementwise {
            act: act(op, t.i8_or(0, 0)?)?,
        },
        // ReducerOptions: keep_dims 0.
        Builtin::Mean | Builtin::Sum => Options::Reducer {
            keep_dims: t.bool_or(0, false)?,
        },
        Builtin::Concatenation => Options::Concatenation {
            axis: t.i32_or(0, 0)?,
            act: act(op, t.i8_or(1, 0)?)?,
        },
        Builtin::Split => Options::Split {
            num_splits: t.i32_or(0, 0)?,
        },
        Builtin::Gather => {
            let bd = t.i32_or(1, 0)?;
            require(op, "batch_dims", bd.into(), bd == 0)?;
            Options::Gather {
                axis: t.i32_or(0, 0)?,
            }
        }
        Builtin::Pack => Options::Pack {
            count: t.i32_or(0, 0)?,
            axis: t.i32_or(1, 0)?,
        },
        Builtin::StridedSlice => {
            // begin 0, end 1, ellipsis 2, new_axis 3, shrink_axis 4, offset 5.
            for (slot, what) in [(2u16, "ellipsis_mask"), (3, "new_axis_mask")] {
                let v = t.i32_or(slot, 0)?;
                require(op, what, v.into(), v == 0)?;
            }
            let off = t.bool_or(5, false)?;
            require(op, "offset", off.into(), !off)?;
            Options::StridedSlice {
                begin_mask: t.i32_or(0, 0)?,
                end_mask: t.i32_or(1, 0)?,
                shrink_axis_mask: t.i32_or(4, 0)?,
            }
        }
        Builtin::While => {
            let cond = t.i32_or(0, 0)?;
            let body = t.i32_or(1, 0)?;
            for (what, v) in [("cond_subgraph_index", cond), ("body_subgraph_index", body)] {
                if v <= 0 || v as usize >= subgraphs {
                    return Err(Refusal::BadIndex {
                        what,
                        index: v.into(),
                    });
                }
            }
            Options::While {
                cond: cond as usize,
                body: body as usize,
            }
        }
        _ => Options::None,
    })
}

/// Decode a `.tflite` file. Nothing is executed; every unsupported feature
/// is a [`Refusal`].
///
/// # Errors
/// Any [`Refusal`].
pub fn decode(bytes: &[u8]) -> Result<Model<'_>, Refusal> {
    if bytes.get(4..8) != Some(FILE_ID.as_slice()) {
        return Err(Refusal::NotTflite);
    }
    let root = Buf(bytes).root()?;
    // Model: version 0, operator_codes 1, subgraphs 2, description 3, buffers 4.
    let version = root.u32_or(0, 0)?;
    if version != 3 {
        return Err(Refusal::Version(version));
    }
    let mut codes = Vec::new();
    for c in root.tables(1)? {
        // OperatorCode: deprecated_builtin_code 0 (i8), custom_code 1, version 2 (=1), builtin_code 3 (i32).
        let custom = c.string(1)?;
        if !custom.is_empty() {
            return Err(Refusal::CustomOperator(custom));
        }
        let code = i32::from(c.i8_or(0, 0)?).max(c.i32_or(3, 0)?);
        let version = c.i32_or(2, 1)?;
        let op = Builtin::from_code(code).ok_or(Refusal::UnknownOperator { code, version })?;
        codes.push((op, version));
    }
    let mut buffers = Vec::new();
    for b in root.tables(4)? {
        // Buffer: data 0, offset 1, size 2. An offset above 1 means the data
        // follows the FlatBuffer in the same file (the layout `ai_edge_quantizer`
        // exports): `bytes[offset..offset + size]`, bounds-checked; 1 is the
        // schema's placeholder for an empty buffer.
        let off = b.u64_or(1, 0)?;
        if off != 0 {
            let size = b.u64_or(2, 0)?;
            if off == 1 && size != 0 {
                return Err(Refusal::BadIndex {
                    what: "placeholder buffer with a size",
                    index: size as i64,
                });
            }
            let slice = usize::try_from(off)
                .ok()
                .zip(usize::try_from(size).ok())
                .filter(|_| off > 1)
                .and_then(|(o, n)| bytes.get(o..o.checked_add(n)?));
            match (off, slice) {
                (1, _) => buffers.push(&bytes[..0]),
                (_, Some(s)) => buffers.push(s),
                _ => {
                    return Err(Refusal::BadIndex {
                        what: "external buffer outside the file",
                        index: off as i64,
                    })
                }
            }
            continue;
        }
        buffers.push(b.bytes(0)?);
    }
    let raw_subgraphs = root.tables(2)?;
    let n_subgraphs = raw_subgraphs.len();
    let mut subgraphs = Vec::with_capacity(n_subgraphs);
    for (si, g) in raw_subgraphs.iter().enumerate() {
        // SubGraph: tensors 0, inputs 1, outputs 2, operators 3, name 4.
        let mut tensors = Vec::new();
        for (ti, t) in g.tables(0)?.iter().enumerate() {
            // Tensor: shape 0, type 1, buffer 2, name 3, quantization 4, is_variable 5, sparsity 6.
            if t.bool_or(5, false)? {
                return Err(Refusal::UnsupportedTensor {
                    subgraph: si,
                    tensor: ti,
                    what: "is_variable",
                });
            }
            if t.has(6)? {
                return Err(Refusal::UnsupportedTensor {
                    subgraph: si,
                    tensor: ti,
                    what: "sparsity",
                });
            }
            let quant = match t.table(4)? {
                None => None,
                Some(q) => {
                    // QuantizationParameters: min 0, max 1, scale 2, zero_point 3, details_type 4, details 5, quantized_dimension 6.
                    if q.u8_or(4, 0)? != 0 {
                        return Err(Refusal::UnsupportedTensor {
                            subgraph: si,
                            tensor: ti,
                            what: "quantization details",
                        });
                    }
                    let scale = q.f32s(2)?;
                    let zero_point = q.i64s(3)?;
                    if scale.len() != zero_point.len() {
                        return Err(Refusal::UnsupportedTensor {
                            subgraph: si,
                            tensor: ti,
                            what: "scale/zero_point length",
                        });
                    }
                    (!scale.is_empty()).then(|| Quant {
                        scale,
                        zero_point,
                        dim: q.i32_or(6, 0).unwrap_or(0),
                    })
                }
            };
            let buffer = t.u32_or(2, 0)?;
            if buffer as usize >= buffers.len() {
                return Err(Refusal::BadIndex {
                    what: "tensor buffer",
                    index: buffer.into(),
                });
            }
            tensors.push(Tensor {
                name: t.string(3)?,
                dtype: DType::from_code(t.i8_or(1, 0)?)?,
                shape: t.i32s(0)?,
                buffer,
                quant,
            });
        }
        let check = |v: &[i32], what: &'static str, allow_absent: bool| -> Result<(), Refusal> {
            for &i in v {
                let ok = (allow_absent && i == -1) || (i >= 0 && (i as usize) < tensors.len());
                if !ok {
                    return Err(Refusal::BadIndex {
                        what,
                        index: i.into(),
                    });
                }
            }
            Ok(())
        };
        let inputs = g.i32s(1)?;
        let outputs = g.i32s(2)?;
        check(&inputs, "subgraph input", false)?;
        check(&outputs, "subgraph output", false)?;
        let mut ops = Vec::new();
        for o in g.tables(3)? {
            // Operator: opcode_index 0, inputs 1, outputs 2, builtin_options_type 3, builtin_options 4,
            // custom_options 5, custom_options_format 6, mutating_variable_inputs 7, intermediates 8,
            // large_custom_options_offset 9, large_custom_options_size 10, builtin_options_2_type 11.
            let idx = o.u32_or(0, 0)? as usize;
            let &(op, version) = codes.get(idx).ok_or(Refusal::BadIndex {
                what: "opcode_index",
                index: idx as i64,
            })?;
            for (slot, what) in [
                (5u16, "custom_options"),
                (7, "mutating_variable_inputs"),
                (8, "intermediates"),
            ] {
                if !o.bytes(slot)?.is_empty() {
                    return Err(Refusal::UnsupportedOption { op, what, value: 1 });
                }
            }
            let opt2 = o.u8_or(11, 0)?;
            require(op, "builtin_options_2_type", opt2.into(), opt2 == 0)?;
            let ins = o.i32s(1)?;
            let outs = o.i32s(2)?;
            check(&ins, "operator input", true)?;
            check(&outs, "operator output", false)?;
            ops.push(Op {
                op,
                version,
                inputs: ins,
                outputs: outs,
                options: options(op, o.u8_or(3, 0)?, o.table(4)?, n_subgraphs)?,
            });
        }
        subgraphs.push(Subgraph {
            name: g.string(4)?,
            tensors,
            inputs,
            outputs,
            ops,
        });
    }
    if subgraphs.is_empty() {
        return Err(Refusal::BadIndex {
            what: "subgraphs",
            index: 0,
        });
    }
    Ok(Model { subgraphs, buffers })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_without_the_identifier_is_refused() {
        assert_eq!(decode(&[0u8; 16]).err(), Some(Refusal::NotTflite));
    }

    #[test]
    fn builtin_codes_are_distinct_and_round_trip() {
        for b in Builtin::ALL {
            assert_eq!(Builtin::from_code(b.code()), Some(b));
        }
        assert_eq!(Builtin::from_code(4), Some(Builtin::DepthwiseConv2d));
        assert_eq!(
            Builtin::from_code(5),
            None,
            "LSH_PROJECTION is not implemented"
        );
    }

    #[test]
    fn the_face_builtins_have_their_schema_codes() {
        for (b, code) in [
            (Builtin::DepthwiseConv2d, 4),
            (Builtin::Relu, 19),
            (Builtin::Pad, 34),
            (Builtin::Prelu, 54),
        ] {
            assert_eq!(b.code(), code);
            assert_eq!(Builtin::from_code(code), Some(b));
        }
    }
}
