//! Row folds: a chain of element-wise nodes run row by row, without a
//! full-size array between them.
//!
//! A LayerNorm or a GELU reaches the plan as five to nine nodes. Run one at a
//! time, each allocates and fills an array the size of its input, only for the
//! next node to read it back. [`plan`] groups such nodes; [`RowFold::run`]
//! computes a whole group for one row (or one tile of a row) in a small buffer
//! before it moves to the next, and writes an array only for a value something
//! outside the group reads.
//!
//! Folding changes where values live, not what is computed: every node keeps
//! its own f32 operation, so the outputs are bit-identical to running the
//! nodes one by one (`tests/row_fold.rs`), except which payload survives when
//! both operands are NaN.
//!
//! Admitted: f32 `Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Erf`, `Pow` with
//! exponent 2, and `ReduceMean` over the last axis, on fully known shapes.
//! The operation is chosen by the ONNX op type, so a registry that binds one of
//! these names to a different f32 function must not be run with folds.
//!
//! An operand is read in place if it is in standard layout; otherwise each fold
//! that reads it copies it once.

use std::borrow::Cow;

use ndarray::{ArrayD, ArrayView1, ArrayViewMut1, CowArray, IxDyn};

use crate::dr3::OnnxGraph;
use crate::registry::{Dim, Refusal, Registration};
use crate::source::SourceNode;
use crate::value::{DType, Value};

/// Elements per tile where no node needs a whole row.
const TILE: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOp {
    Add,
    Sub,
    Mul,
    Div,
    Square,
    Sqrt,
    Erf,
    /// Mean of the row, one value: the f64 sum in input order, one narrowing.
    Mean,
}

#[derive(Debug, Clone, Copy)]
enum Operand {
    /// Position in [`RowFold::reads`].
    Read(usize),
    /// Position in [`RowFold::values`].
    Value(usize),
}

#[derive(Debug, Clone)]
struct Member {
    node: usize,
    op: RowOp,
    args: Vec<Operand>,
    /// Position in [`RowFold::values`].
    out: usize,
}

/// An array the fold reads in place.
#[derive(Debug, Clone)]
struct Read {
    prop: usize,
    shape: Vec<usize>,
    /// Step per row dimension, 0 where the dimension is broadcast.
    strides: Vec<usize>,
    /// One value per row element, or one for the whole row.
    per_element: bool,
}

/// A value a member computes.
#[derive(Debug, Clone)]
struct Computed {
    prop: usize,
    shape: Vec<usize>,
    per_element: bool,
    /// Read outside the fold, so written to an array.
    escapes: bool,
}

/// A group of nodes executed together.
#[derive(Debug, Clone)]
pub struct RowFold {
    members: Vec<Member>,
    reads: Vec<Read>,
    values: Vec<Computed>,
    /// The dimensions the rows run over, and the length of a row.
    rows: Vec<usize>,
    len: usize,
    tile: usize,
}

/// What the grouping knows about a scheduled node: its operation and shapes.
struct Candidate {
    op: RowOp,
    args: Vec<usize>,
    out: usize,
    shape: Vec<usize>,
}

fn known(shape: &[Dim]) -> Option<Vec<usize>> {
    shape
        .iter()
        .map(|d| match d {
            Dim::Known(v) => Some(*v),
            Dim::Symbol(_) => None,
        })
        .collect()
}

fn shape_of(g: &OnnxGraph, p: usize) -> Option<Vec<usize>> {
    match &g.consts[p] {
        Some(v) => Some(v.shape()),
        None => known(g.facts[p].shape.as_ref()?),
    }
}

/// Do these shapes broadcast to exactly `to`?
fn broadcast_to(shapes: &[Vec<usize>], to: &[usize]) -> bool {
    shapes.iter().map(Vec::len).max() == Some(to.len())
        && to.iter().rev().enumerate().all(|(i, &t)| {
            let mut dims = shapes.iter().filter_map(|s| s.iter().rev().nth(i));
            dims.clone().all(|&d| d == t || d == 1) && (t == 1 || dims.any(|&d| d == t))
        })
}

fn candidate(g: &OnnxGraph, n: usize, node: &SourceNode, reg: &Registration) -> Option<Candidate> {
    if reg.dtype != DType::F32 || !node.default_domain() {
        return None;
    }
    let op = match reg.op_type {
        "Add" => RowOp::Add,
        "Sub" => RowOp::Sub,
        "Mul" => RowOp::Mul,
        "Div" => RowOp::Div,
        "Sqrt" => RowOp::Sqrt,
        "Erf" => RowOp::Erf,
        // The registered `Pow` admits the exponent 2 only.
        "Pow" => RowOp::Square,
        "ReduceMean" => RowOp::Mean,
        _ => return None,
    };
    let args: Vec<usize> = g.args[n].iter().copied().collect::<Option<_>>()?;
    let &[out] = g.outs[n].as_slice() else {
        return None;
    };
    let input = shape_of(g, *args.first()?)?;
    let shape = shape_of(g, out)?;
    let arity = match op {
        RowOp::Add | RowOp::Sub | RowOp::Mul | RowOp::Div => 2,
        _ => 1,
    };
    let args = args.get(..arity)?.to_vec();
    if op == RowOp::Mean {
        let (last, lead) = input.split_last()?;
        // Only the last axis has size 1 afterwards, so that is the one reduced
        // (a further axis of size 1 changes nothing).
        let kept = [lead, &[1]].concat();
        if *last == 0 || shape != kept {
            return None;
        }
    } else {
        // All inputs count here, the exponent of a `Pow` too: its shape can
        // raise the output's rank.
        let shapes: Vec<_> = g.args[n]
            .iter()
            .flatten()
            .map(|&a| shape_of(g, a))
            .collect::<Option<_>>()?;
        if !broadcast_to(&shapes, &shape) {
            return None;
        }
    }
    (!shape.is_empty() && shape.iter().all(|&d| d > 0)).then_some(Candidate {
        op,
        args,
        out,
        shape,
    })
}

/// A group under construction, by position in the schedule.
struct Group {
    at: Vec<usize>,
    lead: Vec<usize>,
    /// Row length; 1 until a member or an operand is longer.
    len: usize,
}

/// Group the scheduled nodes. `steps` is the schedule as `(node, registration)`;
/// the result lists, for each fold, the schedule positions it replaces (it runs
/// at the last of them).
pub fn plan(
    g: &OnnxGraph,
    nodes: &[SourceNode],
    steps: &[(usize, &Registration)],
) -> Vec<(Vec<usize>, RowFold)> {
    let cand: Vec<Option<Candidate>> = steps
        .iter()
        .map(|&(n, reg)| candidate(g, n, &nodes[n], reg))
        .collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); g.props.len()];
    for (at, &(n, _)) in steps.iter().enumerate() {
        for p in g.args[n].iter().flatten() {
            readers[*p].push(at);
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut group_of: Vec<Option<usize>> = vec![None; steps.len()];
    let mut made_by: Vec<Option<usize>> = vec![None; g.props.len()];
    for (at, c) in cand.iter().enumerate() {
        let Some(c) = c else { continue };
        let (last, lead) = c.shape.split_last().expect("not empty");
        // A mean reads whole rows and writes one value for each.
        let need = match c.op {
            RowOp::Mean => shape_of(g, c.args[0]).map_or(1, |s| s[s.len() - 1]),
            _ => *last,
        };
        let joins = |i: usize| {
            let h: &Group = &groups[i];
            h.lead == lead
                && (h.len == need || h.len == 1 || need == 1)
                // The fold runs where its last member stood. A node outside it
                // that reads one of its values earlier would run too soon.
                && h.at.iter().all(|&m| {
                    let out = cand[m].as_ref().expect("a member").out;
                    readers[out].iter().all(|&r| r >= at || group_of[r] == Some(i))
                })
        };
        let found = c
            .args
            .iter()
            .filter_map(|&p| made_by[p])
            .filter(|&i| joins(i))
            .max();
        let i = found.unwrap_or_else(|| {
            groups.push(Group {
                at: Vec::new(),
                lead: lead.to_vec(),
                len: 1,
            });
            groups.len() - 1
        });
        groups[i].at.push(at);
        groups[i].len = groups[i].len.max(need);
        group_of[at] = Some(i);
        made_by[c.out] = Some(i);
    }
    groups
        .into_iter()
        .filter(|h| h.at.len() > 1)
        .map(|h| {
            let members: Vec<(usize, &Candidate)> =
                h.at.iter()
                    .map(|&m| (steps[m].0, cand[m].as_ref().expect("a member")))
                    .collect();
            let escapes =
                |p: usize| g.outputs.contains(&p) || readers[p].iter().any(|r| !h.at.contains(r));
            let fold = RowFold::new(g, &members, h.lead, h.len, escapes);
            (h.at, fold)
        })
        .collect()
}

impl RowFold {
    fn new(
        g: &OnnxGraph,
        nodes: &[(usize, &Candidate)],
        lead: Vec<usize>,
        len: usize,
        escapes: impl Fn(usize) -> bool,
    ) -> Self {
        let mut f = RowFold {
            members: Vec::new(),
            reads: Vec::new(),
            values: Vec::new(),
            rows: lead,
            len,
            tile: TILE,
        };
        for &(node, c) in nodes {
            let args = c
                .args
                .iter()
                .map(|&p| {
                    if let Some(i) = f.values.iter().position(|v| v.prop == p) {
                        return Operand::Value(i);
                    }
                    if let Some(i) = f.reads.iter().position(|r| r.prop == p) {
                        return Operand::Read(i);
                    }
                    let shape = shape_of(g, p).expect("a candidate's shapes are known");
                    f.reads.push(f.read(p, shape));
                    Operand::Read(f.reads.len() - 1)
                })
                .collect();
            f.values.push(Computed {
                prop: c.out,
                per_element: c.shape[c.shape.len() - 1] == len,
                shape: c.shape.clone(),
                escapes: escapes(c.out),
            });
            f.members.push(Member {
                node,
                op: c.op,
                args,
                out: f.values.len() - 1,
            });
        }
        if f.members.iter().any(|m| m.op == RowOp::Mean) {
            f.tile = len;
        }
        f.join_rows();
        f
    }

    fn read(&self, prop: usize, shape: Vec<usize>) -> Read {
        let mut step = 1;
        let mut full = vec![0; self.rows.len() + 1];
        for (i, &d) in shape.iter().rev().enumerate() {
            if d > 1 {
                full[self.rows.len() - i] = step;
            }
            step *= d;
        }
        let last = full.pop().expect("one entry per dimension");
        Read {
            prop,
            shape,
            strides: full,
            per_element: last == 1 || self.len == 1,
        }
    }

    /// Take the last row dimension into the row itself while every array is
    /// either contiguous across it or the same for all of it.
    fn join_rows(&mut self) {
        while let Some(&d) = self.rows.last() {
            let k = self.rows.len() - 1;
            let whole = |per: bool, step: usize| {
                if per {
                    d == 1 || step == self.len
                } else {
                    step == 0
                }
            };
            let fits = self
                .reads
                .iter()
                .all(|r| whole(r.per_element, r.strides[k]))
                && self.members.iter().all(|m| m.op != RowOp::Mean);
            if !fits {
                break;
            }
            self.rows.pop();
            self.len *= d;
            for r in &mut self.reads {
                r.strides.pop();
            }
        }
    }

    /// The nodes this fold computes, in order.
    pub fn nodes(&self) -> impl Iterator<Item = usize> + '_ {
        self.members.iter().map(|m| m.node)
    }

    /// The values it reads, by Property position.
    pub fn read_props(&self) -> impl Iterator<Item = usize> + '_ {
        self.reads.iter().map(|r| r.prop)
    }

    /// Compute the group. Returns the values read outside it.
    pub fn run(
        &self,
        vals: &[Option<Cow<'_, Value>>],
        nodes: &[SourceNode],
    ) -> Result<Vec<(usize, Value)>, Refusal> {
        let refuse = |what: String| Refusal::Runtime {
            node: nodes[self.members[0].node].name.clone(),
            what,
        };
        let arrays: Vec<CowArray<'_, f32, IxDyn>> = self
            .reads
            .iter()
            .map(|r| match vals[r.prop].as_deref() {
                Some(Value::F32(a)) if a.shape() == r.shape => Ok(a.as_standard_layout()),
                Some(v) => Err(refuse(format!(
                    "{:?} {:?}, resolved for f32 {:?}",
                    v.dtype(),
                    v.shape(),
                    r.shape
                ))),
                None => Err(refuse("an operand is unbound".into())),
            })
            .collect::<Result<_, _>>()?;
        let reads: Vec<&[f32]> = arrays
            .iter()
            .map(|a| a.as_slice().expect("standard layout"))
            .collect();
        let tile = self.tile.min(self.len);
        let mut bufs: Vec<Vec<f32>> = self
            .values
            .iter()
            .map(|v| match (v.escapes, v.per_element) {
                (true, _) => vec![0.0; v.shape.iter().product()],
                (false, true) => vec![0.0; tile],
                (false, false) => vec![0.0; 1],
            })
            .collect();
        let mut at = vec![0usize; self.rows.len()];
        let mut start = vec![0usize; self.reads.len()];
        for row in 0..self.rows.iter().product() {
            for t in (0..self.len).step_by(tile) {
                self.tile(row, t, tile.min(self.len - t), &reads, &start, &mut bufs);
            }
            for k in (0..self.rows.len()).rev() {
                at[k] += 1;
                let wrap = at[k] == self.rows[k];
                for (s, r) in start.iter_mut().zip(&self.reads) {
                    *s += r.strides[k];
                    if wrap {
                        *s -= r.strides[k] * self.rows[k];
                    }
                }
                if !wrap {
                    break;
                }
                at[k] = 0;
            }
        }
        Ok(self
            .values
            .iter()
            .zip(bufs)
            .filter(|(v, _)| v.escapes)
            .map(|(v, b)| {
                let a = ArrayD::from_shape_vec(IxDyn(&v.shape), b).expect("sized for its shape");
                (v.prop, Value::F32(a))
            })
            .collect())
    }

    /// Every member for elements `t..t + n` of one row.
    fn tile(
        &self,
        row: usize,
        t: usize,
        n: usize,
        reads: &[&[f32]],
        start: &[usize],
        bufs: &mut [Vec<f32>],
    ) {
        let span = |i: usize| {
            let v = &self.values[i];
            match (v.escapes, v.per_element) {
                (true, true) => row * self.len + t..row * self.len + t + n,
                (true, false) => row..row + 1,
                (false, true) => 0..n,
                (false, false) => 0..1,
            }
        };
        for m in &self.members {
            // Moved out so the operands can be borrowed; no value reads itself.
            let mut out = std::mem::take(&mut bufs[m.out]);
            let arg = |i: usize| match m.args[i] {
                Operand::Read(r) if self.reads[r].per_element => &reads[r][start[r] + t..][..n],
                Operand::Read(r) => &reads[r][start[r]..][..1],
                Operand::Value(v) => &bufs[v][span(v)],
            };
            let o = &mut out[span(m.out)];
            match m.op {
                RowOp::Add => binary(arg(0), arg(1), o, |a, b| a + b),
                RowOp::Sub => binary(arg(0), arg(1), o, |a, b| a - b),
                RowOp::Mul => binary(arg(0), arg(1), o, |a, b| a * b),
                RowOp::Div => binary(arg(0), arg(1), o, |a, b| a / b),
                RowOp::Square => binary(arg(0), arg(0), o, |a, b| a * b),
                RowOp::Sqrt => {
                    lance_graph_onnx::sqrt_f32(ArrayView1::from(arg(0)), ArrayViewMut1::from(o));
                }
                RowOp::Erf => {
                    lance_graph_onnx::bounded::erf_f32(
                        ArrayView1::from(arg(0)),
                        ArrayViewMut1::from(o),
                    );
                }
                RowOp::Mean => o[0] = lance_graph_onnx::nn::mean_f32(arg(0)),
            }
            bufs[m.out] = out;
        }
    }
}

/// `o[i] = f(a[i], b[i])`; an operand of one element applies to all of `o`.
#[inline(always)]
fn binary(a: &[f32], b: &[f32], o: &mut [f32], f: impl Fn(f32, f32) -> f32) {
    match (a, b) {
        (&[a], &[b]) => o.fill(f(a, b)),
        (&[a], b) => o.iter_mut().zip(b).for_each(|(o, &b)| *o = f(a, b)),
        (a, &[b]) => o.iter_mut().zip(a).for_each(|(o, &a)| *o = f(a, b)),
        (a, b) => o
            .iter_mut()
            .zip(a)
            .zip(b)
            .for_each(|((o, &a), &b)| *o = f(a, b)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node is folded only if its declared shape is its operands' broadcast.
    #[test]
    fn a_shape_is_the_broadcast_of_its_operands() {
        let fits = |shapes: &[&[usize]], to: &[usize]| {
            broadcast_to(&shapes.iter().map(|s| s.to_vec()).collect::<Vec<_>>(), to)
        };
        assert!(fits(&[&[3, 5], &[5]], &[3, 5]));
        assert!(fits(&[&[3, 1], &[1, 5]], &[3, 5]));
        assert!(fits(&[&[3, 5], &[1, 1, 1]], &[1, 3, 5]));
        assert!(fits(&[&[]], &[]));
        // Wider than any operand, in size or in rank; or not their broadcast.
        assert!(!fits(&[&[1, 1], &[1, 1]], &[3, 1]));
        assert!(!fits(&[&[3, 5]], &[1, 3, 5]));
        assert!(!fits(&[&[3, 5], &[3, 4]], &[3, 5]));
    }
}
