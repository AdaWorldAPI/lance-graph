//! Tensor values on Property positions, and the decoding of source tensors.
//!
//! `tensor(bool)` is the packed mask every `ndarray::simd` mask kernel uses
//! (bit `i % 64` of word `i / 64` is element `i`), the `lance-graph-onnx`
//! convention. A bool tensor in the source is decoded into that form here,
//! once, and the packing is the only conversion (falsifier 5 of #1802).

use ndarray::{ArrayD, IxDyn};
use tract_onnx::pb;

/// Element types a Property position can carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F32,
    F64,
    F16,
    I32,
    I64,
    Bool,
    U8,
    I8,
    U32,
    U64,
    /// `tensor(uint4)`.
    U4,
    /// Any other `TensorProto.DataType`, by its number.
    Other(i32),
}

impl DType {
    /// From `TensorProto.DataType`.
    pub fn from_onnx(t: i32) -> Self {
        match t {
            1 => DType::F32,
            2 => DType::U8,
            3 => DType::I8,
            6 => DType::I32,
            7 => DType::I64,
            9 => DType::Bool,
            10 => DType::F16,
            11 => DType::F64,
            12 => DType::U32,
            13 => DType::U64,
            21 => DType::U4,
            o => DType::Other(o),
        }
    }
}

/// A value bound to a Property position.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    F32(ArrayD<f32>),
    I32(ArrayD<i32>),
    I64(ArrayD<i64>),
    U8(ArrayD<u8>),
    I8(ArrayD<i8>),
    U32(ArrayD<u32>),
    U64(ArrayD<u64>),
    /// `tensor(uint4)` as ONNX stores it: logical shape plus two elements to a
    /// byte, the earlier one low.
    U4 {
        shape: Vec<usize>,
        bytes: Vec<u8>,
    },
    /// Packed `tensor(bool)`: logical shape plus mask words.
    Bool {
        shape: Vec<usize>,
        words: Vec<u64>,
    },
}

impl Value {
    pub fn dtype(&self) -> DType {
        match self {
            Value::F32(_) => DType::F32,
            Value::I32(_) => DType::I32,
            Value::I64(_) => DType::I64,
            Value::U8(_) => DType::U8,
            Value::I8(_) => DType::I8,
            Value::U32(_) => DType::U32,
            Value::U64(_) => DType::U64,
            Value::U4 { .. } => DType::U4,
            Value::Bool { .. } => DType::Bool,
        }
    }

    pub fn shape(&self) -> Vec<usize> {
        match self {
            Value::F32(a) => a.shape().to_vec(),
            Value::I32(a) => a.shape().to_vec(),
            Value::I64(a) => a.shape().to_vec(),
            Value::U8(a) => a.shape().to_vec(),
            Value::I8(a) => a.shape().to_vec(),
            Value::U32(a) => a.shape().to_vec(),
            Value::U64(a) => a.shape().to_vec(),
            Value::U4 { shape, .. } | Value::Bool { shape, .. } => shape.clone(),
        }
    }

    /// Every element as `f32`, for reading a small constant (an exponent, an
    /// epsilon); `None` for a non-float value.
    pub fn f32s(&self) -> Option<Vec<f32>> {
        match self {
            Value::F32(a) => Some(a.iter().copied().collect()),
            _ => None,
        }
    }

    /// Every element as `i64` for an integer value (axes, indices).
    pub fn i64s(&self) -> Option<Vec<i64>> {
        match self {
            Value::I64(a) => Some(a.iter().copied().collect()),
            Value::I32(a) => Some(a.iter().map(|&v| i64::from(v)).collect()),
            _ => None,
        }
    }
}

fn le<const N: usize>(raw: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    raw.as_chunks::<N>().0.iter().copied()
}

/// Decode an inline `TensorProto` into a [`Value`]. `None` for external data
/// (its bytes are not in the protobuf) or a dtype no Property carries.
pub fn decode(t: &pb::TensorProto) -> Option<Value> {
    if t.data_location == Some(pb::tensor_proto::DataLocation::External as i32) {
        return None;
    }
    let shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    let raw = &t.raw_data;
    let arr = |n: usize| shape.iter().product::<usize>() == n;
    match DType::from_onnx(t.data_type) {
        DType::F32 => {
            let v: Vec<f32> = if raw.is_empty() {
                t.float_data.clone()
            } else {
                le::<4>(raw).map(f32::from_le_bytes).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v)
                .ok()
                .map(Value::F32)
        }
        DType::I32 => {
            let v: Vec<i32> = if raw.is_empty() {
                t.int32_data.clone()
            } else {
                le::<4>(raw).map(i32::from_le_bytes).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v)
                .ok()
                .map(Value::I32)
        }
        DType::I64 => {
            let v: Vec<i64> = if raw.is_empty() {
                t.int64_data.clone()
            } else {
                le::<8>(raw).map(i64::from_le_bytes).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v)
                .ok()
                .map(Value::I64)
        }
        DType::U8 => {
            // Narrow integers use int32_data in TensorProto when raw_data is absent.
            let v: Vec<u8> = if raw.is_empty() {
                t.int32_data.iter().map(|&v| v as u8).collect()
            } else {
                raw.to_vec()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v).ok().map(Value::U8)
        }
        DType::I8 => {
            let v: Vec<i8> = if raw.is_empty() {
                t.int32_data.iter().map(|&v| v as i8).collect()
            } else {
                raw.iter().map(|&b| b as i8).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v).ok().map(Value::I8)
        }
        DType::U32 => {
            // onnx.proto field 11: non-raw uint32 and uint64 values use uint64_data.
            let v: Vec<u32> = if raw.is_empty() {
                t.uint64_data
                    .iter()
                    .map(|&v| u32::try_from(v).ok())
                    .collect::<Option<_>>()?
            } else {
                le::<4>(raw).map(u32::from_le_bytes).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v)
                .ok()
                .map(Value::U32)
        }
        DType::U64 => {
            let v: Vec<u64> = if raw.is_empty() {
                t.uint64_data.clone()
            } else {
                le::<8>(raw).map(u64::from_le_bytes).collect()
            };
            ArrayD::from_shape_vec(IxDyn(&shape), v)
                .ok()
                .map(Value::U64)
        }
        DType::U4 => {
            // Without raw_data, each int32 holds one such byte.
            let bytes: Vec<u8> = if raw.is_empty() {
                t.int32_data.iter().map(|&v| v as u8).collect()
            } else {
                raw.to_vec()
            };
            let len = shape.iter().product::<usize>().div_ceil(2);
            (bytes.len() == len).then_some(Value::U4 { shape, bytes })
        }
        DType::Bool => {
            // ONNX stores bool as one byte per element (raw) or int32_data.
            let bits: Vec<bool> = if raw.is_empty() {
                t.int32_data.iter().map(|&v| v != 0).collect()
            } else {
                raw.iter().map(|&b| b != 0).collect()
            };
            if !arr(bits.len()) {
                return None;
            }
            let mut words = vec![0u64; bits.len().div_ceil(64)];
            for (i, b) in bits.iter().enumerate() {
                words[i / 64] |= u64::from(*b) << (i % 64);
            }
            Some(Value::Bool { shape, words })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_codes_and_tensor_proto_encodings_decode_the_byte_carriers() {
        for (code, dt) in [
            (2, DType::U8),
            (3, DType::I8),
            (12, DType::U32),
            (13, DType::U64),
        ] {
            assert_eq!(DType::from_onnx(code), dt);
        }
        let mut u8t = pb::TensorProto {
            data_type: 2,
            dims: vec![3],
            ..Default::default()
        };
        u8t.int32_data = vec![0, 128, 255];
        assert_eq!(
            decode(&u8t).and_then(|v| match v {
                Value::U8(a) => Some(a.into_raw_vec_and_offset().0),
                _ => None,
            }),
            Some(vec![0, 128, 255])
        );
        u8t.int32_data.clear();
        u8t.raw_data = vec![0, 128, 255];
        assert_eq!(decode(&u8t).map(|v| v.dtype()), Some(DType::U8));

        let mut i8t = pb::TensorProto {
            data_type: 3,
            dims: vec![3],
            ..Default::default()
        };
        i8t.int32_data = vec![-128, -1, 127];
        assert_eq!(
            decode(&i8t).and_then(|v| match v {
                Value::I8(a) => Some(a.into_raw_vec_and_offset().0),
                _ => None,
            }),
            Some(vec![-128, -1, 127])
        );
        i8t.int32_data.clear();
        i8t.raw_data = vec![128, 255, 127];
        assert_eq!(
            decode(&i8t).and_then(|v| match v {
                Value::I8(a) => Some(a[0]),
                _ => None,
            }),
            Some(-128)
        );

        let mut u32t = pb::TensorProto {
            data_type: 12,
            dims: vec![2],
            ..Default::default()
        };
        u32t.raw_data = [u32::MAX.to_le_bytes(), 7u32.to_le_bytes()].concat();
        assert_eq!(
            decode(&u32t).and_then(|v| match v {
                Value::U32(a) => Some(a.iter().copied().collect::<Vec<_>>()),
                _ => None,
            }),
            Some(vec![u32::MAX, 7])
        );
        u32t.raw_data.clear();
        u32t.uint64_data = vec![u64::from(u32::MAX), 7];
        assert_eq!(
            decode(&u32t).and_then(|v| match v {
                Value::U32(a) => Some(a.iter().copied().collect::<Vec<_>>()),
                _ => None,
            }),
            Some(vec![u32::MAX, 7])
        );
        // A uint64_data entry outside the u32 range does not decode silently.
        u32t.uint64_data[0] = u64::from(u32::MAX) + 1;
        assert!(decode(&u32t).is_none());

        let mut u64t = pb::TensorProto {
            data_type: 13,
            dims: vec![2],
            ..Default::default()
        };
        u64t.uint64_data = vec![u64::MAX, 9];
        assert_eq!(
            decode(&u64t).and_then(|v| match v {
                Value::U64(a) => Some(a.iter().copied().collect::<Vec<_>>()),
                _ => None,
            }),
            Some(vec![u64::MAX, 9])
        );
        u64t.uint64_data.clear();
        u64t.raw_data = [u64::MAX.to_le_bytes(), 9u64.to_le_bytes()].concat();
        assert_eq!(
            decode(&u64t).and_then(|v| match v {
                Value::U64(a) => Some(a[0]),
                _ => None,
            }),
            Some(u64::MAX)
        );

        // Wrong element count does not decode.
        u8t.raw_data = vec![1, 2];
        assert!(decode(&u8t).is_none());
    }
}
