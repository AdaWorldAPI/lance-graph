//! The interpreter: runs a decoded model's subgraphs in operator order.
//!
//! WHILE runs its cond and body subgraphs until cond is false, with an
//! iteration bound ([`MAX_TRIPS`]); exceeding it is an error, never a hang.
//! A [`Hook`] may replace any operator's kernel (a certification lane, or an
//! intervention for a disable run) and observe every operator's outputs.

use crate::kernels::{self, Config, Operand};
use crate::model::{Builtin, Model, Op, Options};
use crate::value::{err, KResult, KernelError, Value};

/// Upper bound on WHILE iterations.
pub const MAX_TRIPS: usize = 1 << 16;

/// Where an operator sits: `(subgraph, operator index)`.
pub type Site = (usize, usize);

/// Replaces or observes operators.
pub trait Hook {
    /// Return `Some` to replace the reference kernel at `site`.
    fn replace(
        &mut self,
        _site: Site,
        _op: &Op,
        _ins: &[Option<Operand>],
        _outs: &[&crate::model::Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        None
    }
    /// Called with every operator's outputs.
    fn observe(&mut self, _site: Site, _op: &Op, _outs: &[Value]) {}
    /// Whether this hook's kernels read resident Codec9 lanes. When `false`,
    /// a resident input is decoded into int8 codes before the hook or the
    /// reference kernel sees it.
    fn resident(&self) -> bool {
        false
    }
    /// Told of every decode the interpreter performs on the hook's behalf.
    fn decoded(&mut self, _n: usize) {}
}

/// The hook that does nothing: the reference lane.
pub struct Reference;
impl Hook for Reference {}

/// Constants of every subgraph, decoded once.
pub struct Prepared<'m> {
    pub model: &'m Model<'m>,
    pub config: Config,
    constants: Vec<Vec<Option<Value>>>,
}

impl<'m> Prepared<'m> {
    /// Decode every constant tensor.
    ///
    /// # Errors
    /// A constant whose bytes do not fit its shape and type.
    pub fn new(model: &'m Model<'m>, config: Config) -> KResult<Self> {
        let constants = model
            .subgraphs
            .iter()
            .map(|g| {
                g.tensors
                    .iter()
                    .map(|t| {
                        model
                            .constant(t)
                            .map(|b| Value::from_constant(t, b))
                            .transpose()
                    })
                    .collect::<KResult<Vec<_>>>()
            })
            .collect::<KResult<Vec<_>>>()?;
        Ok(Self {
            model,
            config,
            constants,
        })
    }

    /// Run the main subgraph on `inputs`; returns its outputs and the final
    /// value of every main-graph tensor (constants included).
    ///
    /// # Errors
    /// Any kernel or interpreter error.
    pub fn run(
        &self,
        inputs: Vec<Value>,
        hook: &mut dyn Hook,
    ) -> KResult<(Vec<Value>, Vec<Option<Value>>)> {
        self.subgraph(0, inputs, hook)
    }

    fn subgraph(
        &self,
        si: usize,
        inputs: Vec<Value>,
        hook: &mut dyn Hook,
    ) -> KResult<(Vec<Value>, Vec<Option<Value>>)> {
        let g = &self.model.subgraphs[si];
        if inputs.len() != g.inputs.len() {
            return err(format!(
                "subgraph {si} takes {} inputs, got {}",
                g.inputs.len(),
                inputs.len()
            ));
        }
        let mut vals: Vec<Option<Value>> = self.constants[si].clone();
        for (&ti, v) in g.inputs.iter().zip(inputs) {
            vals[ti as usize] = Some(v);
        }
        for (oi, op) in g.ops.iter().enumerate() {
            let outs = self.eval_site(si, oi, &vals, hook)?;
            for (&ti, v) in op.outputs.iter().zip(outs) {
                vals[ti as usize] = Some(v);
            }
        }
        let outputs = g
            .outputs
            .iter()
            .map(|&i| {
                vals[i as usize]
                    .clone()
                    .ok_or_else(|| KernelError(format!("subgraph {si} output {i} unset")))
            })
            .collect::<KResult<Vec<_>>>()?;
        Ok((outputs, vals))
    }

    /// Evaluate one operator site with the tensor values in `vals` (indexed by
    /// the subgraph's tensor index; a `None` for a constant falls back to the
    /// decoded constant). The hook may replace the kernel; it observes the result.
    ///
    /// # Errors
    /// A missing input, a kernel error or a wrong output count.
    pub fn eval_site(
        &self,
        si: usize,
        oi: usize,
        vals: &[Option<Value>],
        hook: &mut dyn Hook,
    ) -> KResult<Vec<Value>> {
        let g = &self.model.subgraphs[si];
        let op = &g.ops[oi];
        let value_of = |ti: usize| vals[ti].as_ref().or(self.constants[si][ti].as_ref());
        let outs = if op.op == Builtin::While {
            self.run_while(si, oi, op, &value_of, hook)?
        } else {
            // A hook that does not read resident lanes gets int8 codes.
            let decoded: Vec<Option<Value>> = if hook.resident() {
                Vec::new()
            } else {
                op.inputs
                    .iter()
                    .map(|&i| {
                        (i >= 0)
                            .then(|| value_of(i as usize).and_then(Value::decoded))
                            .flatten()
                    })
                    .collect()
            };
            let n = decoded.iter().flatten().count();
            if n > 0 {
                hook.decoded(n);
            }
            let ins: Vec<Option<Operand>> = op
                .inputs
                .iter()
                .enumerate()
                .map(|(k, &i)| {
                    if i < 0 {
                        Ok(None)
                    } else {
                        let ti = i as usize;
                        let value = match decoded.get(k).and_then(Option::as_ref) {
                            Some(d) => d,
                            None => value_of(ti).ok_or_else(|| {
                                KernelError(format!(
                                    "subgraph {si} op {oi}: tensor {ti} has no value"
                                ))
                            })?,
                        };
                        Ok(Some(Operand {
                            value,
                            tensor: &g.tensors[ti],
                        }))
                    }
                })
                .collect::<KResult<_>>()?;
            let out_t: Vec<&crate::model::Tensor> =
                op.outputs.iter().map(|&i| &g.tensors[i as usize]).collect();
            match hook.replace((si, oi), op, &ins, &out_t) {
                Some(r) => r?,
                None => kernels::eval(op, &ins, &out_t, self.config).map_err(|e| {
                    KernelError(format!("subgraph {si} op {oi} {:?}: {}", op.op, e.0))
                })?,
            }
        };
        if outs.len() != op.outputs.len() {
            return err(format!(
                "subgraph {si} op {oi}: {} outputs for {}",
                outs.len(),
                op.outputs.len()
            ));
        }
        hook.observe((si, oi), op, &outs);
        Ok(outs)
    }

    fn run_while<'v>(
        &self,
        si: usize,
        oi: usize,
        op: &Op,
        value_of: &dyn Fn(usize) -> Option<&'v Value>,
        hook: &mut dyn Hook,
    ) -> KResult<Vec<Value>> {
        let Options::While { cond, body } = op.options else {
            return err("while options");
        };
        let mut state: Vec<Value> = op
            .inputs
            .iter()
            .map(|&i| {
                let v = value_of(i as usize).ok_or_else(|| {
                    KernelError(format!(
                        "subgraph {si} op {oi}: WHILE input {i} has no value"
                    ))
                })?;
                // Loop state enters the cond and body subgraphs as int8 codes.
                Ok(match v.decoded() {
                    Some(d) => {
                        hook.decoded(1);
                        d
                    }
                    None => v.clone(),
                })
            })
            .collect::<KResult<_>>()?;
        for _ in 0..MAX_TRIPS {
            let (c, _) = self.subgraph(cond, state.clone(), hook)?;
            let go = c
                .first()
                .ok_or_else(|| KernelError("WHILE cond has no output".into()))?
                .bool()?;
            if go.len() != 1 {
                return err("WHILE cond is not a scalar");
            }
            if !go[0] {
                return Ok(state);
            }
            state = self.subgraph(body, state, hook)?.0;
        }
        err(format!(
            "WHILE at subgraph {si} op {oi} exceeded {MAX_TRIPS} iterations"
        ))
    }
}
