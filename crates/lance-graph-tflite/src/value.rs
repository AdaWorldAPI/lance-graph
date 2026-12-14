//! Runtime tensors: a shape and one typed element vector.

use crate::model::{DType, Tensor};
use crate::resident::Resident9;

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    /// IEEE binary16 bit patterns, as stored; only DEQUANTIZE reads them.
    F16(Vec<u16>),
    I32(Vec<i32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    Bool(Vec<bool>),
    /// An int8 tensor's values resident as Codec9 lanes (see [`crate::resident`]).
    C9(Resident9),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub shape: Vec<usize>,
    pub data: Data,
}

/// Why a kernel refused its operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelError(pub String);

pub type KResult<T> = Result<T, KernelError>;

pub fn err<T>(msg: impl Into<String>) -> KResult<T> {
    Err(KernelError(msg.into()))
}

/// A float operand read in place: f32 as stored, or IEEE binary16 bit patterns
/// that widen to f32 (exactly, one direction, never narrowed back) at the
/// point of use. This is how the improved lane consumes FP16 constants without
/// a per-inference DEQUANTIZE copy.
#[derive(Debug, Clone, Copy)]
pub enum F32Src<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

impl F32Src<'_> {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            F32Src::F32(v) => v.len(),
            F32Src::F16(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element `i` as f32 (binary16 widens exactly).
    #[inline]
    #[must_use]
    pub fn get(&self, i: usize) -> f32 {
        match self {
            F32Src::F32(v) => v[i],
            F32Src::F16(v) => ndarray::hpc::quantized::F16(v[i]).to_f32(),
        }
    }
}

impl Value {
    /// The float elements in place (f32 or binary16 storage).
    pub fn float_src(&self) -> KResult<F32Src<'_>> {
        match &self.data {
            Data::F32(v) => Ok(F32Src::F32(v)),
            Data::F16(v) => Ok(F32Src::F16(v)),
            _ => err(format!("expected f32 or f16, got {:?}", self.dtype())),
        }
    }

    /// Binary16 storage widened exactly into an f32 value; other types are
    /// cloned. Used only where an operator has no binary16-aware kernel.
    #[must_use]
    pub fn widened(&self) -> Self {
        match &self.data {
            Data::F16(v) => {
                let src: Vec<ndarray::hpc::quantized::F16> =
                    v.iter().map(|&b| ndarray::hpc::quantized::F16(b)).collect();
                let mut out = vec![0f32; src.len()];
                ndarray::simd::cast_f16_to_f32_batch(&src, &mut out);
                Self {
                    shape: self.shape.clone(),
                    data: Data::F32(out),
                }
            }
            _ => self.clone(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        match self.data {
            Data::F32(_) => DType::F32,
            Data::F16(_) => DType::F16,
            Data::I32(_) => DType::I32,
            Data::U8(_) => DType::U8,
            Data::I8(_) | Data::C9(_) => DType::I8,
            Data::Bool(_) => DType::Bool,
        }
    }

    pub fn f32(&self) -> KResult<&[f32]> {
        match &self.data {
            Data::F32(v) => Ok(v),
            _ => err(format!("expected f32, got {:?}", self.dtype())),
        }
    }

    pub fn i32(&self) -> KResult<&[i32]> {
        match &self.data {
            Data::I32(v) => Ok(v),
            _ => err(format!("expected i32, got {:?}", self.dtype())),
        }
    }

    pub fn i8(&self) -> KResult<&[i8]> {
        match &self.data {
            Data::I8(v) => Ok(v),
            Data::C9(_) => err("expected i8 codes, got resident Codec9 lanes"),
            _ => err(format!("expected i8, got {:?}", self.dtype())),
        }
    }

    pub fn u8(&self) -> KResult<&[u8]> {
        match &self.data {
            Data::U8(v) => Ok(v),
            _ => err(format!("expected u8, got {:?}", self.dtype())),
        }
    }

    pub fn bool(&self) -> KResult<&[bool]> {
        match &self.data {
            Data::Bool(v) => Ok(v),
            _ => err(format!("expected bool, got {:?}", self.dtype())),
        }
    }

    /// A scalar i32 (shape `[]` or one element).
    pub fn scalar_i32(&self) -> KResult<i32> {
        let v = self.i32()?;
        if v.len() != 1 {
            return err(format!("expected one i32, got {}", v.len()));
        }
        Ok(v[0])
    }

    /// Resident lanes decoded back into int8 codes (a representation
    /// transition); `None` when the value is not resident.
    #[must_use]
    pub fn decoded(&self) -> Option<Self> {
        match &self.data {
            Data::C9(r) => Some(Self {
                shape: self.shape.clone(),
                data: Data::I8(r.to_codes()),
            }),
            _ => None,
        }
    }

    /// Decode a constant buffer for `t`.
    pub fn from_constant(t: &Tensor, bytes: &[u8]) -> KResult<Self> {
        let shape: Vec<usize> = t.shape.iter().map(|&d| d.max(0) as usize).collect();
        let n: usize = shape.iter().product();
        let width = match t.dtype {
            DType::F32 | DType::I32 => 4,
            DType::F16 => 2,
            DType::U8 | DType::I8 | DType::Bool => 1,
        };
        if bytes.len() != n * width {
            return err(format!(
                "constant '{}' holds {} bytes, shape needs {}",
                t.name,
                bytes.len(),
                n * width
            ));
        }
        let le4 = |c: &[u8; 4]| u32::from_le_bytes(*c);
        let data = match t.dtype {
            DType::F32 => Data::F32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(le4(c)))
                    .collect(),
            ),
            DType::I32 => Data::I32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| le4(c) as i32)
                    .collect(),
            ),
            DType::F16 => Data::F16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
            DType::U8 => Data::U8(bytes.to_vec()),
            DType::I8 => Data::I8(bytes.iter().map(|&b| b as i8).collect()),
            DType::Bool => Data::Bool(bytes.iter().map(|&b| b != 0).collect()),
        };
        Ok(Self { shape, data })
    }

    /// Row-major strides of `shape`.
    #[must_use]
    pub fn strides(shape: &[usize]) -> Vec<usize> {
        let mut s = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * shape[i + 1];
        }
        s
    }

    /// Gather elements by flat index, keeping the element type.
    #[must_use]
    pub fn take(&self, idx: &[usize], shape: Vec<usize>) -> Self {
        let data = match &self.data {
            Data::F32(v) => Data::F32(idx.iter().map(|&i| v[i]).collect()),
            Data::F16(v) => Data::F16(idx.iter().map(|&i| v[i]).collect()),
            Data::I32(v) => Data::I32(idx.iter().map(|&i| v[i]).collect()),
            Data::U8(v) => Data::U8(idx.iter().map(|&i| v[i]).collect()),
            Data::I8(v) => Data::I8(idx.iter().map(|&i| v[i]).collect()),
            Data::Bool(v) => Data::Bool(idx.iter().map(|&i| v[i]).collect()),
            Data::C9(r) => Data::C9(r.take(idx)),
        };
        Self { shape, data }
    }

    /// Concatenate same-typed values' elements in order.
    pub fn concat_data(parts: &[&Value], shape: Vec<usize>) -> KResult<Self> {
        macro_rules! cat {
            ($variant:ident, $get:ident) => {{
                let mut out = Vec::new();
                for p in parts {
                    out.extend_from_slice(p.$get()?);
                }
                Data::$variant(out)
            }};
        }
        let first = parts
            .first()
            .ok_or_else(|| KernelError("concat of nothing".into()))?;
        let data = match first.data {
            Data::F32(_) => cat!(F32, f32),
            Data::I32(_) => cat!(I32, i32),
            Data::U8(_) => cat!(U8, u8),
            Data::I8(_) => cat!(I8, i8),
            Data::Bool(_) => cat!(Bool, bool),
            Data::C9(_) => return err("concatenation of resident lanes"),
            Data::F16(_) => return err("concatenation of float16 storage (DEQUANTIZE first)"),
        };
        Ok(Self { shape, data })
    }
}
