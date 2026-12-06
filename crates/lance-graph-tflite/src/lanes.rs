//! Candidate realizations of the operators: the W thought lanes.
//!
//! W0 is the givens (the LiteRT reference output); every other lane is one
//! way to realize the same operator on native kernels:
//!
//! | W | lane | realization |
//! |---|---|---|
//! | 1 | [`Lane::Double`] | reference kernels, TFLM double-rounding requantization |
//! | 2 | [`Lane::Single`] | reference kernels, `TFLITE_SINGLE_ROUNDING` requantization |
//! | 3 | [`Lane::Lut`] | W1, with every unary int8 operator as a 256-entry table applied by `ndarray::simd::lut_u8` |
//! | 4 | [`Lane::SimdFc`] | W1, with f32 FULLY_CONNECTED on `ndarray::simd::matmul_f32_batched` |
//! | 5 | [`Lane::Lut9`] | W1, with every unary int8 operator whose table is odd evaluated by `ndarray::simd::lut9` on the sign-magnitude form |
//! | 6 | [`Lane::ResidentDouble`] | int8 activations resident as Codec9 lanes ([`crate::resident`]), double rounding |
//! | 7 | [`Lane::ResidentSingle`] | the same, single rounding |
//!
//! The resident lanes realize CONV_2D, FULLY_CONNECTED, the two pools,
//! QUANTIZE (from f32, or out of resident lanes), DEQUANTIZE, TRANSPOSE and
//! RESHAPE on Codec9 lanes: their outputs stay resident, and the next
//! operator in the same lane reads them without a conversion. Every other
//! operator gets its resident inputs decoded into int8 codes, and each
//! decode or encode is counted ([`Transitions`]).
//!
//! A lane that changes nothing at a site (W3 where no unary int8 operator
//! runs, W4 where no f32 FC runs) is not judged there: absence, never a
//! zero verdict.

use std::collections::HashMap;

use ndarray::simd::{lut9, lut_u8};
// `matmul_f32_batched` is exported on x86_64 only; elsewhere W4 is not judged.
#[cfg(target_arch = "x86_64")]
use ndarray::simd::matmul_f32_batched;
#[cfg(target_arch = "x86_64")]
use ndarray::{ArrayView3, ArrayViewMut3};

use crate::exec::{Hook, Site};
use crate::kernels::{self, Config, Operand, Rounding};
#[cfg(target_arch = "x86_64")]
use crate::model::{Act, Options};
use crate::model::{Builtin, DType, Op, Tensor};
use crate::resident::{self, Transitions};
use crate::value::{err, Data, KResult, KernelError, Value};

/// A candidate realization. The discriminant is its W lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lane {
    Double = 1,
    Single = 2,
    Lut = 3,
    SimdFc = 4,
    Lut9 = 5,
    ResidentDouble = 6,
    ResidentSingle = 7,
}

impl Lane {
    pub const ALL: [Lane; 7] = [
        Lane::Double,
        Lane::Single,
        Lane::Lut,
        Lane::SimdFc,
        Lane::Lut9,
        Lane::ResidentDouble,
        Lane::ResidentSingle,
    ];

    /// The W lane (1..=63).
    #[must_use]
    pub const fn w(self) -> u8 {
        self as u8
    }

    /// The rounding every integer kernel in this lane uses.
    #[must_use]
    pub const fn rounding(self) -> Rounding {
        match self {
            Lane::Single | Lane::ResidentSingle => Rounding::Single,
            Lane::Double | Lane::Lut | Lane::SimdFc | Lane::Lut9 | Lane::ResidentDouble => {
                Rounding::Double
            }
        }
    }

    /// Whether the lane keeps int8 activations resident as Codec9 lanes.
    #[must_use]
    pub const fn is_resident(self) -> bool {
        matches!(self, Lane::ResidentDouble | Lane::ResidentSingle)
    }
}

/// A unary int8 operator: one int8/uint8 input whose value varies, every
/// other input a one-element constant. Its output is a function of one code.
fn unary_int8(op: &Op, ins: &[Option<Operand>]) -> bool {
    let varying: Vec<&Operand> = ins
        .iter()
        .flatten()
        .filter(|o| o.value.len() != 1)
        .collect();
    let int_in = |o: &Operand| matches!(o.value.dtype(), DType::I8 | DType::U8);
    match op.op {
        Builtin::Quantize | Builtin::Dequantize => {
            ins.len() == 1 && varying.len() == 1 && int_in(varying[0])
        }
        Builtin::Sub | Builtin::Mul | Builtin::Add => {
            varying.len() == 1 && ins.iter().flatten().all(int_in)
        }
        _ => false,
    }
}

/// Every code of `dtype`, in table order (index = code as an unsigned byte).
fn all_codes(dtype: DType) -> KResult<Data> {
    Ok(match dtype {
        DType::U8 => Data::U8((0..=255).collect()),
        // Table index of an int8 code is its two's-complement byte.
        DType::I8 => Data::I8((0..=255u8).map(|b| b as i8).collect()),
        d => return err(format!("no code table for {d:?}")),
    })
}

/// The byte a code indexes the table with.
fn index_bytes(v: &Value) -> KResult<Vec<u8>> {
    Ok(match &v.data {
        Data::U8(x) => x.clone(),
        Data::I8(x) => x.iter().map(|&c| c as u8).collect(),
        _ => return err("table input is not int8/uint8"),
    })
}

/// Whether a 256-entry int8 table is an odd function in real terms, which is
/// the only shape `ndarray::simd::lut9` evaluates: input and output zero
/// points 0 and `f(-q) = -f(q)`.
fn odd(table: &[i8; 256], zin: i32, zout: i32) -> bool {
    zin == 0
        && zout == 0
        && table[0] == 0
        // Code -128 has no positive twin; its output must keep the sign.
        && table[0x80] <= 0
        && (1..=127i32).all(|q| i32::from(table[(q as i8) as u8 as usize]) == -i32::from(table[(-q as i8) as u8 as usize]))
}

/// Apply an odd int8 table through `lut9`: the code's magnitude indexes the
/// magnitude table, one presence/polarity bit per code (set = positive or
/// +0). A negative input whose output magnitude is 0 comes back as valid +0.
fn apply_lut9(codes: &[i8], table: &[i8; 256]) -> Vec<i8> {
    // Magnitude table: |f(m)| for m = 0..=127 from the positive codes, and
    // m = 128 (only reachable from code -128) from f(-128).
    let mut mag = [0u8; 256];
    for m in 0..=127usize {
        mag[m] = i32::from(table[m]).unsigned_abs() as u8;
    }
    mag[128] = i32::from(table[0x80]).unsigned_abs() as u8;
    let magnitudes: Vec<u8> = codes
        .iter()
        .map(|&q| i32::from(q).unsigned_abs() as u8)
        .collect();
    let words = codes.len().div_ceil(64);
    let mut presences = vec![0u64; words];
    for (i, &q) in codes.iter().enumerate() {
        if q >= 0 {
            presences[i / 64] |= 1 << (i % 64);
        }
    }
    let mut out_mag = vec![0u8; codes.len()];
    let mut out_p = vec![0u64; words];
    lut9(&magnitudes, &presences, &mag, &mut out_mag, &mut out_p);
    out_mag
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            if out_p[i / 64] >> (i % 64) & 1 == 1 {
                m as i8
            } else {
                (-i32::from(m)) as i8
            }
        })
        .collect()
}

/// Evaluate a unary int8 operator through a table built by running the base
/// kernel once over all 256 codes. With `odd_only`, only an odd int8 table
/// is applied (through `lut9`); anything else returns `Ok(None)`.
fn lut_eval(
    op: &Op,
    ins: &[Option<Operand>],
    outs: &[&Tensor],
    cfg: Config,
    stats: &mut LutStats,
    odd_only: bool,
) -> KResult<Option<Vec<Value>>> {
    let (vi, x) = ins
        .iter()
        .enumerate()
        .find_map(|(i, o)| o.as_ref().filter(|o| o.value.len() != 1).map(|o| (i, o)))
        .ok_or_else(|| KernelError("LUT: no varying operand".into()))?;
    let domain = Value {
        shape: vec![256],
        data: all_codes(x.value.dtype())?,
    };
    let gen_ins: Vec<Option<Operand>> = ins
        .iter()
        .enumerate()
        .map(|(i, o)| {
            o.as_ref().map(|o| Operand {
                value: if i == vi { &domain } else { o.value },
                tensor: o.tensor,
            })
        })
        .collect();
    let table_out = kernels::eval(op, &gen_ins, outs, cfg)?.remove(0);
    let idx = index_bytes(x.value)?;
    let shape = x.value.shape.clone();
    stats.tables += 1;
    let data = match &table_out.data {
        Data::I8(t) => {
            let table: [i8; 256] = t
                .as_slice()
                .try_into()
                .map_err(|_| KernelError("table length".into()))?;
            let zin = x
                .tensor
                .quant
                .as_ref()
                .map_or(0, |q| q.zero_point[0] as i32);
            let zout = outs[0].quant.as_ref().map_or(0, |q| q.zero_point[0] as i32);
            let is_odd = odd(&table, zin, zout);
            if is_odd {
                stats.lut9_eligible += 1;
            } else {
                stats.lut9_refused += 1;
            }
            if odd_only {
                if !is_odd {
                    return Ok(None);
                }
                return Ok(Some(vec![Value {
                    shape,
                    data: Data::I8(apply_lut9(x.value.i8()?, &table)),
                }]));
            }
            let bytes: [u8; 256] = core::array::from_fn(|i| table[i] as u8);
            let mut out = vec![0u8; idx.len()];
            lut_u8(&idx, &bytes, &mut out);
            Data::I8(out.into_iter().map(|b| b as i8).collect())
        }
        _ if odd_only => {
            stats.lut9_refused += 1;
            return Ok(None);
        }
        Data::U8(t) => {
            let bytes: [u8; 256] = t
                .as_slice()
                .try_into()
                .map_err(|_| KernelError("table length".into()))?;
            stats.lut9_refused += 1; // uint8 codes carry no sign: not an SM9 odd table
            let mut out = vec![0u8; idx.len()];
            lut_u8(&idx, &bytes, &mut out);
            Data::U8(out)
        }
        Data::F32(t) => {
            // DEQUANTIZE: a 256-entry f32 table, indexed in place.
            stats.lut9_refused += 1;
            Data::F32(idx.iter().map(|&b| t[usize::from(b)]).collect())
        }
        _ => return err("LUT output type"),
    };
    Ok(Some(vec![Value { shape, data }]))
}

/// f32 FULLY_CONNECTED on `ndarray::simd::matmul_f32_batched`.
#[cfg(target_arch = "x86_64")]
fn simd_fc(
    op: &Op,
    ins: &[Option<Operand>],
    cache: &mut HashMap<u32, Vec<f32>>,
) -> KResult<Vec<Value>> {
    let Options::FullyConnected { act, keep_num_dims } = op.options else {
        return err("fc options");
    };
    let x = ins[0]
        .as_ref()
        .ok_or_else(|| KernelError("fc input".into()))?;
    let f = ins[1]
        .as_ref()
        .ok_or_else(|| KernelError("fc weights".into()))?;
    let [units, k] = f.value.shape[..] else {
        return err("fc weights rank");
    };
    let xv = x.value.f32()?;
    if k == 0 || xv.len() % k != 0 {
        return err("fc input");
    }
    let batches = xv.len() / k;
    // Weights [units, k] transposed once to [k, units] (cached per buffer).
    let wt = cache.entry(f.tensor.buffer).or_insert_with(|| {
        let w = f.value.f32().expect("f32 weights");
        let mut t = vec![0f32; k * units];
        for u in 0..units {
            for d in 0..k {
                t[d * units + u] = w[u * k + d];
            }
        }
        t
    });
    let lhs =
        ArrayView3::from_shape((1, batches, k), xv).map_err(|e| KernelError(e.to_string()))?;
    let rhs = ArrayView3::from_shape((1, k, units), wt.as_slice())
        .map_err(|e| KernelError(e.to_string()))?;
    let mut o = vec![0f32; batches * units];
    {
        let out = ArrayViewMut3::from_shape((1, batches, units), o.as_mut_slice())
            .map_err(|e| KernelError(e.to_string()))?;
        matmul_f32_batched(lhs, rhs, out).map_err(|e| KernelError(format!("{e:?}")))?;
    }
    if let Some(b) = ins.get(2).and_then(Option::as_ref) {
        let bv = b.value.f32()?;
        for (i, v) in o.iter_mut().enumerate() {
            *v += bv[i % units];
        }
    }
    if act == Act::Relu {
        o.iter_mut().for_each(|v| *v = v.max(0.0));
    }
    let shape = if keep_num_dims {
        let mut s = x.value.shape.clone();
        *s.last_mut()
            .ok_or_else(|| KernelError("rank-0 FC input".into()))? = units;
        s
    } else {
        vec![batches, units]
    };
    Ok(vec![Value {
        shape,
        data: Data::F32(o),
    }])
}

/// An int8 or resident operand.
fn int_or_resident(o: Option<&Operand>) -> bool {
    o.is_some_and(|o| matches!(o.value.data, Data::I8(_) | Data::C9(_)))
}

/// A resident operand.
fn is_resident(o: Option<&Operand>) -> bool {
    o.is_some_and(|o| matches!(o.value.data, Data::C9(_)))
}

/// The resident realization of `op`, or `None` when the lane has none for it.
fn resident_eval(
    op: &Op,
    ins: &[Option<Operand>],
    outs: &[&Tensor],
    r: Rounding,
    t: &mut Transitions,
) -> Option<KResult<Vec<Value>>> {
    let x = ins.first().and_then(Option::as_ref);
    let one = |v: KResult<Value>| v.map(|v| vec![v]);
    let out0 = outs.first().copied()?;
    // The resident CONV_2D / FULLY_CONNECTED kernels read the filter as int8.
    // An absent weight or a resident (C9) one takes the reference kernel
    // instead, which reports the error or decodes both operands.
    let int8_w = ins
        .get(1)
        .and_then(Option::as_ref)
        .is_some_and(|o| matches!(o.value.data, Data::I8(_)));
    let w = || ins[1].as_ref().expect("weights");
    let bias = || ins.get(2).and_then(Option::as_ref);
    Some(match op.op {
        Builtin::Conv2d if int8_w && int_or_resident(x) => {
            one(resident::conv2d(x?, w(), bias(), out0, &op.options, r, t))
        }
        Builtin::FullyConnected if int8_w && int_or_resident(x) => one(resident::fully_connected(
            x?,
            w(),
            bias(),
            out0,
            &op.options,
            r,
            t,
        )),
        Builtin::MaxPool2d | Builtin::AveragePool2d if int_or_resident(x) => one(resident::pool(
            x?,
            out0,
            &op.options,
            op.op == Builtin::MaxPool2d,
            t,
        )),
        Builtin::Quantize
            if x.is_some_and(|o| matches!(o.value.data, Data::F32(_) | Data::C9(_)))
                && matches!(out0.dtype, DType::I8 | DType::U8) =>
        {
            if matches!(x?.value.data, Data::F32(_)) && out0.dtype != DType::I8 {
                return None;
            }
            one(resident::quantize(x?, out0, r))
        }
        // Data movement and DEQUANTIZE run on lanes that are already
        // resident; encoding int8 here would add a transition the reference
        // does not need (inside a WHILE body, one per loop step).
        Builtin::Dequantize if is_resident(x) => one(resident::dequantize(x?)),
        Builtin::Transpose | Builtin::Reshape if is_resident(x) => {
            kernels::eval(op, ins, outs, Config { rounding: r })
        }
        _ => return None,
    })
}

/// `ins` with every resident value decoded into int8 codes, for a kernel that
/// reads codes; each decode is counted.
fn decode_inputs(ins: &[Option<Operand>], t: &mut Transitions) -> Vec<Option<Value>> {
    ins.iter()
        .map(|o| {
            o.as_ref()
                .and_then(|o| o.value.decoded())
                .inspect(|_| t.decodes += 1)
        })
        .collect()
}

/// What the LUT lane did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LutStats {
    /// Operators evaluated through a table.
    pub tables: usize,
    /// Tables `lut9` could evaluate (odd functions).
    pub lut9_eligible: usize,
    /// Tables `lut9` refuses (not odd: a zero point or an asymmetric map).
    pub lut9_refused: usize,
}

/// Runs every operator of a site in one lane.
pub struct LaneHook {
    pub lane: Lane,
    /// Operators where the lane's own realization ran (not the W1 base).
    pub specific: usize,
    pub lut: LutStats,
    /// Codec9 encodes and decodes this hook performed or was handed.
    pub transitions: Transitions,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    weights: HashMap<u32, Vec<f32>>,
}

impl LaneHook {
    #[must_use]
    pub fn new(lane: Lane) -> Self {
        Self {
            lane,
            specific: 0,
            lut: LutStats::default(),
            transitions: Transitions::default(),
            weights: HashMap::new(),
        }
    }
}

impl Hook for LaneHook {
    fn resident(&self) -> bool {
        self.lane.is_resident()
    }

    fn decoded(&mut self, n: usize) {
        self.transitions.decodes += n;
    }

    fn replace(
        &mut self,
        _site: Site,
        op: &Op,
        ins: &[Option<Operand>],
        outs: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        let cfg = Config {
            rounding: self.lane.rounding(),
        };
        if self.lane.is_resident() {
            if let Some(r) = resident_eval(op, ins, outs, cfg.rounding, &mut self.transitions) {
                self.specific += 1;
                return Some(r);
            }
            // No resident realization: the reference kernel on int8 codes.
            let dec = decode_inputs(ins, &mut self.transitions);
            let ins: Vec<Option<Operand>> = ins
                .iter()
                .zip(&dec)
                .map(|(o, d)| {
                    o.as_ref().map(|o| Operand {
                        value: d.as_ref().unwrap_or(o.value),
                        tensor: o.tensor,
                    })
                })
                .collect();
            return Some(kernels::eval(op, &ins, outs, cfg));
        }
        Some(match self.lane {
            Lane::Lut if unary_int8(op, ins) => {
                self.specific += 1;
                lut_eval(op, ins, outs, cfg, &mut self.lut, false)
                    .map(|v| v.expect("table lane always applies"))
            }
            Lane::Lut9 if unary_int8(op, ins) => {
                match lut_eval(op, ins, outs, cfg, &mut self.lut, true) {
                    Ok(Some(v)) => {
                        self.specific += 1;
                        Ok(v)
                    }
                    Ok(None) => kernels::eval(op, ins, outs, cfg),
                    Err(e) => Err(e),
                }
            }
            #[cfg(target_arch = "x86_64")]
            Lane::SimdFc
                if op.op == Builtin::FullyConnected
                    && ins[0]
                        .as_ref()
                        .is_some_and(|o| o.value.dtype() == DType::F32) =>
            {
                self.specific += 1;
                simd_fc(op, ins, &mut self.weights)
            }
            _ => kernels::eval(op, ins, outs, cfg),
        })
    }
}
