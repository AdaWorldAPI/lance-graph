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
//! Not done: WHILE bodies (subgraphs other than 0) are not admitted; this lens
//! has no WHILE word and the Blendshape graph has none.

use lance_graph_dt64::tflite::{declare_tflite_f32, position_of_builtin, TFLITE_F32_LENS};
use lance_graph_dt64::{AlgebraRef, BindStore};

use crate::exec::{Hook, Prepared, Site};
use crate::kernels::Operand;
use crate::model::{Builtin, Model, Op, Tensor};
use crate::value::{err, KResult, Value};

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

    /// Admit every site of subgraph 0, in order; the first refusal is
    /// reported with its site.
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
                self.admit_site(op).map_err(|why| RegisteredRefusal::Site {
                    site: (0, oi),
                    why: Box::new(why),
                })
            })
            .collect()
    }

    /// Run `prepared` on `inputs` only after the whole model is admitted; each
    /// site then evaluates through a [`RegisteredHook`] that checks its word.
    ///
    /// # Errors
    /// The outer error is a refused model (nothing ran); the inner is a
    /// kernel or interpreter error.
    pub fn run(
        &self,
        prepared: &Prepared<'_>,
        inputs: Vec<Value>,
    ) -> Result<KResult<RunOutput>, RegisteredRefusal> {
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
