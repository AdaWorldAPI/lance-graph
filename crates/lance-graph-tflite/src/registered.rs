//! Execution gated by DT64 registration (PR D, `D-TFLP-F3-1`).
//!
//! The TFLite float32 builtins are a hardcoded behaviour lens,
//! `0xFFFF :: 0xF301` ([`lance_graph_dt64::tflite`]). [`RegisteredF32`] holds
//! a [`BindStore`] with that lens declared and admits an operator site only if
//! its builtin resolves to a registered word whose arity equals the site's
//! present-input count. [`RegisteredF32::run`] executes a model only after
//! every site of subgraph 0 is admitted, and a [`RegisteredHook`] asserts at
//! each site that the evaluated operator still maps to the admitted word.
//! Kernels are untouched: the registered path computes the same bits.
//!
//! The datatype belongs to the lens: [`RegisteredF32::admit_model`] also checks
//! each site's present inputs and its output against the word's signature
//! ([`F32_SIGNATURES`]), so a quantized operator with the same builtin code is
//! refused rather than authorized by the float32 registration.
//!
//! Not done: WHILE bodies (subgraphs other than 0) are not admitted; this lens
//! has no WHILE word and the Blendshape graph has none.

use lance_graph_dt64::tflite::{declare_tflite_f32, position_of_builtin, TFLITE_F32_LENS};
use lance_graph_dt64::{AlgebraRef, BindStore};

use crate::exec::{Hook, Prepared, Site};
use crate::kernels::{Math, Operand};
use crate::model::{Builtin, DType, Model, Op, Tensor};
use crate::value::{err, KResult, Value};

/// The float32 lens's operand and output types, by word position (the same
/// positions as [`lance_graph_dt64::tflite::TFLITE_F32_WORDS`]). Data operands are `F32` (`F16` only for
/// DEQUANTIZE, whose input this lens defines as binary16); auxiliary operands
/// (MEAN/SUM axes, TRANSPOSE permutation, RESHAPE shape, STRIDED_SLICE
/// begin/end/strides) are `I32`. Every output is `F32`.
pub const F32_SIGNATURES: [&[DType]; 17] = {
    use DType::{F16, F32, I32};
    [
        &[F32, F32],           // ADD
        &[F32, F32],           // SUB
        &[F32, F32],           // MUL
        &[F32, F32],           // DIV
        &[F32, F32],           // SQUARED_DIFFERENCE
        &[F32],                // NEG
        &[F32],                // SQRT
        &[F32],                // RSQRT
        &[F32],                // LOGISTIC
        &[F32, I32],           // MEAN (input, axes)
        &[F32, I32],           // SUM (input, axes)
        &[F32, F32, F32],      // CONV_2D (input, filter, bias)
        &[F16],                // DEQUANTIZE (float16 -> float32)
        &[F32, I32],           // TRANSPOSE (input, perm)
        &[F32, I32],           // RESHAPE (input, shape)
        &[F32, I32, I32, I32], // STRIDED_SLICE (input, begin, end, strides)
        &[F32, F32],           // CONCATENATION (binary)
    ]
};

/// The output type of every word of the float32 lens.
pub const F32_OUTPUT: DType = DType::F32;

/// Why a site was not admitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegisteredRefusal {
    /// The builtin has no word in the lens.
    Unregistered { builtin: Builtin },
    /// The site's present-input count is not the word's arity.
    ArityMismatch {
        builtin: Builtin,
        word: AlgebraRef,
        declared: u8,
        found: usize,
    },
    /// An operand or output does not have the type the word declares.
    /// `operand` is the present-input position, or `None` for the output.
    DtypeMismatch {
        builtin: Builtin,
        word: AlgebraRef,
        operand: Option<usize>,
        found: DType,
        expected: DType,
    },
    /// The site names a tensor the subgraph does not have.
    MissingTensor { builtin: Builtin, tensor: i32 },
    /// The lens is certified on the LiteRT `BUILTIN_REF` kernels only; a run
    /// configured for another float arithmetic is refused before any kernel.
    NonReferenceMath { math: Math },
    /// `Prepared::new` ran with improved math and forwarded `skipped` FP16
    /// DEQUANTIZE sites at prepare time. Those sites never reach the hook, so
    /// switching `config.math` back to parity afterwards is refused as well;
    /// re-prepare with [`Math::LiteRtParity`].
    ImprovedPreparation { skipped: usize },
    /// The lens could not be declared.
    Declare(String),
    /// A site of the model was refused.
    Site {
        site: Site,
        why: Box<RegisteredRefusal>,
    },
}

/// A run's outputs and the final value of every main-graph tensor.
pub type RunOutput = (Vec<Value>, Vec<Option<Value>>);

/// A store holding the TFLite float32 lens.
pub struct RegisteredF32 {
    store: BindStore,
}

impl RegisteredF32 {
    /// Declare the lens in a fresh store.
    ///
    /// # Errors
    /// The store refuses the declaration.
    pub fn new() -> Result<Self, RegisteredRefusal> {
        let mut store = BindStore::new();
        declare_tflite_f32(&mut store).map_err(|e| RegisteredRefusal::Declare(format!("{e:?}")))?;
        Ok(Self { store })
    }

    /// Admit one operator: its builtin must be a word of the lens and its
    /// present-input count (inputs not `-1`) the word's arity.
    ///
    /// # Errors
    /// `Unregistered` or `ArityMismatch`.
    pub fn admit_site(&self, op: &Op) -> Result<AlgebraRef, RegisteredRefusal> {
        let word = position_of_builtin(op.op.code())
            .map(|word| AlgebraRef {
                lens: TFLITE_F32_LENS,
                word,
            })
            .ok_or(RegisteredRefusal::Unregistered { builtin: op.op })?;
        let found = op.inputs.iter().filter(|&&i| i != -1).count();
        let declared = self
            .store
            .arity(word)
            .ok_or(RegisteredRefusal::Unregistered { builtin: op.op })?;
        if usize::from(declared) != found {
            return Err(RegisteredRefusal::ArityMismatch {
                builtin: op.op,
                word,
                declared,
                found,
            });
        }
        Ok(word)
    }

    /// [`Self::admit_site`], then the site's types against the word's
    /// signature: each present input in order against [`F32_SIGNATURES`], and
    /// every output against [`F32_OUTPUT`].
    ///
    /// # Errors
    /// `Unregistered`, `ArityMismatch`, `DtypeMismatch` or `MissingTensor`.
    pub fn admit_typed_site(
        &self,
        op: &Op,
        tensors: &[Tensor],
    ) -> Result<AlgebraRef, RegisteredRefusal> {
        let word = self.admit_site(op)?;
        let dtype = |t: i32| {
            usize::try_from(t)
                .ok()
                .and_then(|i| tensors.get(i))
                .map(|t| t.dtype)
                .ok_or(RegisteredRefusal::MissingTensor {
                    builtin: op.op,
                    tensor: t,
                })
        };
        let sig = F32_SIGNATURES[usize::from(word.word)];
        let present = op.inputs.iter().copied().filter(|&i| i != -1);
        for (k, (t, &expected)) in present.zip(sig).enumerate() {
            let found = dtype(t)?;
            if found != expected {
                return Err(RegisteredRefusal::DtypeMismatch {
                    builtin: op.op,
                    word,
                    operand: Some(k),
                    found,
                    expected,
                });
            }
        }
        for &t in &op.outputs {
            let found = dtype(t)?;
            if found != F32_OUTPUT {
                return Err(RegisteredRefusal::DtypeMismatch {
                    builtin: op.op,
                    word,
                    operand: None,
                    found,
                    expected: F32_OUTPUT,
                });
            }
        }
        Ok(word)
    }

    /// Admit every site of subgraph 0, in order, by builtin, arity and types
    /// ([`Self::admit_typed_site`]); the first refusal is reported with its
    /// site.
    ///
    /// # Errors
    /// The first refused site.
    pub fn admit_model(&self, m: &Model) -> Result<Vec<AlgebraRef>, RegisteredRefusal> {
        let Some(g) = m.subgraphs.first() else {
            return Ok(Vec::new());
        };
        g.ops
            .iter()
            .enumerate()
            .map(|(oi, op)| {
                self.admit_typed_site(op, &g.tensors)
                    .map_err(|why| RegisteredRefusal::Site {
                        site: (0, oi),
                        why: Box::new(why),
                    })
            })
            .collect()
    }

    /// Run `prepared` on `inputs` only after the whole model is admitted; each
    /// site then evaluates through a [`RegisteredHook`] that checks its word.
    ///
    /// The lens's semantics are the LiteRT `BUILTIN_REF` float32 kernels, so
    /// `prepared.config.math` must be [`Math::LiteRtParity`]. It is checked
    /// here, at run time, because `Prepared::config` is a public field.
    ///
    /// # Errors
    /// The outer error is a refused model or a non-reference configuration
    /// (nothing ran); the inner is a kernel or interpreter error.
    pub fn run(
        &self,
        prepared: &Prepared<'_>,
        inputs: Vec<Value>,
    ) -> Result<KResult<RunOutput>, RegisteredRefusal> {
        if prepared.config.math != Math::LiteRtParity {
            return Err(RegisteredRefusal::NonReferenceMath {
                math: prepared.config.math,
            });
        }
        // The reverse change: prepared improved, then set to parity. The
        // forwarded sites would be skipped, never evaluated or checked.
        let skipped = prepared.skipped_ops();
        if skipped != 0 {
            return Err(RegisteredRefusal::ImprovedPreparation { skipped });
        }
        let admitted = self.admit_model(prepared.model)?;
        let mut hook = RegisteredHook {
            reg: self,
            admitted,
        };
        Ok(prepared.run(inputs, &mut hook))
    }
}

/// The reference lane, gated: at each site of subgraph 0 the operator's word
/// must equal the admitted word, else the site errors instead of computing.
pub struct RegisteredHook<'r> {
    reg: &'r RegisteredF32,
    admitted: Vec<AlgebraRef>,
}

impl Hook for RegisteredHook<'_> {
    fn replace(
        &mut self,
        site: Site,
        op: &Op,
        _ins: &[Option<Operand>],
        _outs: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        if site.0 != 0 {
            return None;
        }
        let now = self.reg.admit_site(op);
        match (self.admitted.get(site.1), now) {
            (Some(a), Ok(w)) if *a == w => None,
            (a, now) => Some(err(format!(
                "site {site:?}: admitted {a:?}, now {now:?}: not executed"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Options;

    fn op(b: Builtin, inputs: &[i32]) -> Op {
        Op {
            op: b,
            version: 1,
            inputs: inputs.to_vec(),
            outputs: vec![9],
            options: Options::None,
        }
    }

    #[test]
    fn a_registered_binary_op_is_admitted_with_its_word() {
        let r = RegisteredF32::new().unwrap();
        let w = r.admit_site(&op(Builtin::Add, &[0, 1])).unwrap();
        assert_eq!(
            w,
            AlgebraRef {
                lens: TFLITE_F32_LENS,
                word: 0
            }
        );
        let w = r.admit_site(&op(Builtin::Conv2d, &[0, 1, 2])).unwrap();
        assert_eq!(w.word, 11);
    }

    #[test]
    fn an_absent_optional_input_is_not_counted() {
        let r = RegisteredF32::new().unwrap();
        assert!(r.admit_site(&op(Builtin::Conv2d, &[0, 1, -1])).is_err());
        assert!(r.admit_site(&op(Builtin::Add, &[0, 1, -1])).is_ok());
    }

    #[test]
    fn tanh_and_max_pool_are_not_in_this_lens() {
        let r = RegisteredF32::new().unwrap();
        for b in [Builtin::Tanh, Builtin::MaxPool2d, Builtin::Quantize] {
            assert_eq!(
                r.admit_site(&op(b, &[0])),
                Err(RegisteredRefusal::Unregistered { builtin: b })
            );
        }
    }

    fn t(dtype: DType) -> Tensor {
        Tensor {
            name: String::new(),
            dtype,
            shape: vec![1],
            buffer: 0,
            quant: None,
        }
    }

    #[test]
    fn every_signature_has_its_words_arity() {
        use lance_graph_dt64::tflite::TFLITE_F32_WORDS;
        for (p, (sig, w)) in F32_SIGNATURES.iter().zip(&TFLITE_F32_WORDS).enumerate() {
            assert_eq!(sig.len(), usize::from(w.arity), "word {p} {}", w.aliases[0]);
        }
    }

    #[test]
    fn quantized_sites_are_refused_by_the_float32_lens() {
        use DType::{F16, F32, I32, I8};
        let r = RegisteredF32::new().unwrap();
        // tensors: 0 f32, 1 f32, 2 f32, 3 i8, 4 i8, 5 i32 (bias), 6 f16, 7 i32
        let ts = [t(F32), t(F32), t(F32), t(I8), t(I8), t(I32), t(F16), t(I32)];
        let mismatch = |o: Op| r.admit_typed_site(&o, &ts);
        // int8 DEQUANTIZE (Codex P2 on #2385): admitted before, refused now.
        let mut dq = op(Builtin::Dequantize, &[3]);
        dq.outputs = vec![0];
        assert!(matches!(
            mismatch(dq),
            Err(RegisteredRefusal::DtypeMismatch {
                operand: Some(0),
                found: I8,
                expected: F16,
                ..
            })
        ));
        // int8 ADD.
        let mut add = op(Builtin::Add, &[3, 4]);
        add.outputs = vec![4];
        assert!(matches!(
            mismatch(add),
            Err(RegisteredRefusal::DtypeMismatch {
                operand: Some(0),
                ..
            })
        ));
        // int8 CONV_2D with an int32 bias.
        let mut conv = op(Builtin::Conv2d, &[3, 4, 5]);
        conv.outputs = vec![4];
        assert!(mismatch(conv).is_err());
        // An f32 site with an int8 output is refused on the output.
        let mut out8 = op(Builtin::Mul, &[0, 1]);
        out8.outputs = vec![3];
        assert!(matches!(
            mismatch(out8),
            Err(RegisteredRefusal::DtypeMismatch { operand: None, .. })
        ));
        // Can stay silent: the float32 forms are admitted, auxiliary I32 included.
        let mut ok = op(Builtin::Add, &[0, 1]);
        ok.outputs = vec![2];
        assert!(mismatch(ok).is_ok());
        let mut mean = op(Builtin::Mean, &[0, 7]);
        mean.outputs = vec![2];
        assert!(mismatch(mean).is_ok());
        let mut dq16 = op(Builtin::Dequantize, &[6]);
        dq16.outputs = vec![0];
        assert!(mismatch(dq16).is_ok());
        // An f32 MEAN with float axes is refused on the auxiliary operand.
        let mut mean_f = op(Builtin::Mean, &[0, 1]);
        mean_f.outputs = vec![2];
        assert!(matches!(
            mismatch(mean_f),
            Err(RegisteredRefusal::DtypeMismatch {
                operand: Some(1),
                expected: I32,
                ..
            })
        ));
        // A tensor index outside the subgraph is refused, not a panic.
        assert!(matches!(
            mismatch(op(Builtin::Neg, &[99])),
            Err(RegisteredRefusal::MissingTensor { tensor: 99, .. })
        ));
    }

    #[test]
    fn admit_model_refuses_an_int8_site_with_its_position() {
        use crate::model::Subgraph;
        let mut add = op(Builtin::Add, &[0, 1]);
        add.outputs = vec![2];
        let mut add8 = op(Builtin::Add, &[3, 4]);
        add8.outputs = vec![4];
        let graph = |ops: Vec<Op>| Model {
            subgraphs: vec![Subgraph {
                name: String::new(),
                tensors: vec![
                    t(DType::F32),
                    t(DType::F32),
                    t(DType::F32),
                    t(DType::I8),
                    t(DType::I8),
                ],
                inputs: vec![0],
                outputs: vec![2],
                ops,
            }],
            buffers: Vec::new(),
        };
        let r = RegisteredF32::new().unwrap();
        assert_eq!(r.admit_model(&graph(vec![add.clone()])).unwrap().len(), 1);
        assert!(matches!(
            r.admit_model(&graph(vec![add, add8])),
            Err(RegisteredRefusal::Site { site: (0, 1), .. })
        ));
    }

    #[test]
    fn run_refuses_a_non_reference_math_lane() {
        use crate::exec::Prepared;
        use crate::kernels::{Config, Rounding};
        use crate::model::Subgraph;
        use crate::value::Data;
        let mut neg = op(Builtin::Neg, &[0]);
        neg.outputs = vec![1];
        let model = Model {
            subgraphs: vec![Subgraph {
                name: String::new(),
                tensors: vec![t(DType::F32), t(DType::F32)],
                inputs: vec![0],
                outputs: vec![1],
                ops: vec![neg],
            }],
            buffers: Vec::new(),
        };
        let r = RegisteredF32::new().unwrap();
        let x = || {
            vec![Value {
                shape: vec![1],
                data: Data::F32(vec![2.0]),
            }]
        };
        // Can stay silent: the reference lane runs.
        let mut p = Prepared::new(&model, Config::parity(Rounding::Double)).unwrap();
        let (outs, _) = r.run(&p, x()).unwrap().unwrap();
        assert_eq!(outs[0].f32().unwrap(), [-2.0]);
        // Can fire, also after construction: the public config is checked at run time.
        for math in [Math::Improved, Math::ImprovedSequentialSum] {
            p.config.math = math;
            assert!(matches!(
                r.run(&p, x()),
                Err(RegisteredRefusal::NonReferenceMath { math: m }) if m == math
            ));
        }
    }

    #[test]
    fn run_refuses_a_value_prepared_with_improved_math() {
        use crate::exec::Prepared;
        use crate::kernels::{Config, Rounding};
        use crate::model::Subgraph;
        // DEQUANTIZE of an FP16 constant 1.0 (0x3C00): an improved
        // preparation forwards it, so the site would never run or be checked.
        let mut dq = op(Builtin::Dequantize, &[0]);
        dq.outputs = vec![1];
        let mut c16 = t(DType::F16);
        c16.buffer = 1;
        let one: &[u8] = &[0x00, 0x3C];
        let model = Model {
            subgraphs: vec![Subgraph {
                name: String::new(),
                tensors: vec![c16, t(DType::F32)],
                inputs: vec![],
                outputs: vec![1],
                ops: vec![dq],
            }],
            buffers: vec![&[], one],
        };
        let r = RegisteredF32::new().unwrap();
        // Can stay silent: prepared and run as parity, DEQUANTIZE executes.
        let p = Prepared::new(&model, Config::parity(Rounding::Double)).unwrap();
        assert_eq!(p.skipped_ops(), 0);
        let (outs, _) = r.run(&p, vec![]).unwrap().unwrap();
        assert_eq!(outs[0].f32().unwrap(), [1.0]);
        // Can fire: prepared improved, then switched to parity (CodeRabbit on #2385).
        let mut cfg = Config::parity(Rounding::Double);
        cfg.math = Math::Improved;
        let mut p = Prepared::new(&model, cfg).unwrap();
        assert_eq!(p.skipped_ops(), 1);
        p.config.math = Math::LiteRtParity;
        assert_eq!(
            r.run(&p, vec![]).err(),
            Some(RegisteredRefusal::ImprovedPreparation { skipped: 1 })
        );
    }

    #[test]
    fn add_with_three_inputs_is_an_arity_mismatch() {
        let r = RegisteredF32::new().unwrap();
        assert!(matches!(
            r.admit_site(&op(Builtin::Add, &[0, 1, 2])),
            Err(RegisteredRefusal::ArityMismatch {
                builtin: Builtin::Add,
                declared: 2,
                found: 3,
                ..
            })
        ));
    }
}
