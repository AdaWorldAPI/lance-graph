//! Resolve once, then route: every Identity position of the DR#3 graph is
//! bound to the registration of its op signature, its WHEN is evaluated over
//! the cold facts, and the result is a schedule of `(node, method key, DO)` read
//! off the `dep` relation. Execution routes each node to its DO, or runs a
//! chain of them as one [`RowFold`] with the same result; it never consults
//! Tract.
//!
//! The plan is sealed in a [`Frame`] whose revisions are (source digest,
//! registry version, coordinate assignment). A plan whose frame is not the
//! store's current seal refuses to run (stale generation, D-DT64-6 D8).

use std::borrow::Cow;
use std::collections::HashMap;

use dr_math_binding_probe::{Frame, FrameRevisions, FrameStore};
use sha2::{Digest, Sha256};

use crate::dr3::OnnxGraph;
use crate::registry::{
    render_signature, signature_dtype, MethodKey, NodeView, Numeric, Refusal, Registry, K3,
};
use crate::row_fold::RowFold;
use crate::source::SourceInventory;
use crate::value::Value;

/// One resolved Identity position.
#[derive(Debug, Clone)]
pub struct Bound {
    pub node: usize,
    pub name: String,
    /// The codebook item: the registry's lens and the item's ordinal.
    pub key: MethodKey,
    pub method: &'static str,
    pub numeric: Numeric,
    reg: usize,
}

pub struct Plan<'r> {
    pub graph: OnnxGraph,
    /// In schedule order.
    pub steps: Vec<Bound>,
    /// Nodes executed once at resolution (see [`crate::fold`]): their outputs
    /// are constants of the plan and they are not steps of a run.
    pub folded: Vec<Bound>,
    /// The row folds [`Plan::run`] executes in place of their nodes.
    pub row_folds: Vec<RowFold>,
    /// What a run executes, with the values nothing reads afterwards.
    folded_run: Vec<(Act, Vec<usize>)>,
    node_run: Vec<(Act, Vec<usize>)>,
    registry: &'r Registry,
    nodes: Vec<crate::source::SourceNode>,
    frame: Frame,
}

/// One thing a run executes.
#[derive(Debug, Clone, Copy)]
enum Act {
    /// Position in [`Plan::steps`].
    Step(usize),
    /// Position in [`Plan::row_folds`].
    Fold(usize),
}

/// The graph's constants, read where the graph holds them.
fn constants(g: &OnnxGraph) -> Vec<Option<Cow<'_, Value>>> {
    let borrow = |c| Option::map(c, Cow::Borrowed);
    g.consts.iter().map(|c| borrow(c.as_ref())).collect()
}

/// Pair each act with the Property positions it is the last to read or write,
/// graph outputs excepted.
fn with_drops(
    g: &OnnxGraph,
    steps: &[Bound],
    folds: &[RowFold],
    acts: Vec<Act>,
) -> Vec<(Act, Vec<usize>)> {
    let mut last = vec![None; g.props.len()];
    for (i, act) in acts.iter().enumerate() {
        let mut touch = |p: usize| last[p] = Some(i);
        match *act {
            Act::Step(s) => {
                let n = steps[s].node;
                g.args[n]
                    .iter()
                    .flatten()
                    .chain(&g.outs[n])
                    .for_each(|&p| touch(p));
            }
            Act::Fold(f) => {
                folds[f].read_props().for_each(&mut touch);
                folds[f]
                    .nodes()
                    .flat_map(|n| &g.outs[n])
                    .for_each(|&p| touch(p));
            }
        }
    }
    let mut out: Vec<_> = acts.into_iter().map(|a| (a, Vec::new())).collect();
    for (p, i) in last.into_iter().enumerate() {
        if let Some(i) = i.filter(|_| !g.outputs.contains(&p)) {
            out[i].1.push(p);
        }
    }
    out
}

pub(crate) fn digest64(parts: &[&[u8]]) -> u64 {
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    u64::from_le_bytes(h.finalize()[..8].try_into().expect("8 bytes"))
}

/// The revisions a plan of this source under this registry is sealed at.
pub fn revisions(src: &SourceInventory, registry: &Registry, graph: &OnnxGraph) -> FrameRevisions {
    let coords: Vec<&[u8]> = graph.props.iter().map(|p| p.as_bytes()).collect();
    FrameRevisions {
        source: digest64(
            &std::iter::once(src.model_sha256.as_bytes())
                .chain(src.inlined.iter().map(|d| d.as_bytes()))
                .collect::<Vec<_>>(),
        ),
        relation_map: registry.revision(),
        coordinates: digest64(&coords),
    }
}

/// Bind every node of `graph` against `registry`, in schedule order.
pub fn resolve<'r>(
    src: &SourceInventory,
    mut graph: OnnxGraph,
    registry: &'r Registry,
    store: &FrameStore,
) -> Result<Plan<'r>, Refusal> {
    let opset = src.default_opset().unwrap_or(0);
    let order = graph.schedule()?;
    // Cold folding over the tile's own facts: a folded output becomes a
    // constant before any guard below reads it.
    let names: HashMap<String, crate::registry::Fact> = graph
        .props
        .iter()
        .cloned()
        .zip(graph.facts.iter().cloned())
        .collect();
    let fold = crate::fold::fold(src, &names, registry);
    if let Some((_, e)) = fold.refused.first() {
        return Err(e.clone());
    }
    for (p, name) in graph.props.iter().enumerate() {
        if let Some(v) = fold.values.get(name) {
            graph.consts[p] = Some(v.clone());
        }
    }
    let mut steps = Vec::with_capacity(order.len());
    let mut folded = Vec::new();
    for &n in &order {
        let node = &src.nodes[n];
        let args: Vec<_> = graph.args[n]
            .iter()
            .map(|p| p.map(|p| &graph.facts[p]))
            .collect();
        let reg = registry
            .lookup(node, &args)
            .ok_or_else(|| Refusal::Unregistered {
                node: node.name.clone(),
                signature: render_signature(node, signature_dtype(node, &args, Some(0))),
            })?;
        if node.default_domain() && !reg.opsets.contains(&opset) {
            return Err(Refusal::Opset {
                node: node.name.clone(),
                opset,
            });
        }
        let reg_ix = registry
            .regs
            .iter()
            .position(|r| std::ptr::eq(r, reg))
            .expect("from the table");
        let bound = Bound {
            node: n,
            name: node.name.clone(),
            key: registry.key_of(reg),
            method: registry.method(reg).name,
            numeric: registry.method(reg).numeric,
            reg: reg_ix,
        };
        if fold.nodes.contains(&n) {
            folded.push(bound);
            continue;
        }
        let consts = graph.args[n]
            .iter()
            .map(|p| p.and_then(|p| graph.consts[p].as_ref()))
            .collect();
        let truth = (reg.when)(&NodeView { node, args, consts });
        if truth != K3::True {
            return Err(Refusal::When {
                node: node.name.clone(),
                key: registry.key_of(reg),
                truth,
                guard: reg.guard,
            });
        }
        steps.push(bound);
    }
    if store.revisions() != revisions(src, registry, &graph) {
        return Err(Refusal::Frame(
            dr_math_binding_probe::Refusal::SourceChanged,
        ));
    }
    let scheduled: Vec<_> = steps
        .iter()
        .map(|s| (s.node, &registry.regs[s.reg]))
        .collect();
    let (at, row_folds): (Vec<_>, Vec<_>) = crate::row_fold::plan(&graph, &src.nodes, &scheduled)
        .into_iter()
        .unzip();
    let mut acts: Vec<Option<Act>> = (0..steps.len()).map(|s| Some(Act::Step(s))).collect();
    for (f, at) in at.iter().enumerate() {
        at.iter().for_each(|&s| acts[s] = None);
        acts[at[at.len() - 1]] = Some(Act::Fold(f));
    }
    let folded_run = with_drops(
        &graph,
        &steps,
        &row_folds,
        acts.into_iter().flatten().collect(),
    );
    let node_run = with_drops(
        &graph,
        &steps,
        &row_folds,
        (0..steps.len()).map(Act::Step).collect(),
    );
    Ok(Plan {
        graph,
        steps,
        folded,
        row_folds,
        folded_run,
        node_run,
        registry,
        nodes: src.nodes.clone(),
        frame: store.seal(),
    })
}

impl Plan<'_> {
    /// Run the plan: bind the caller's inputs by name, execute the schedule
    /// with its row folds, return the graph outputs by name. Refuses first if
    /// the frame is stale.
    ///
    /// Inputs and weights are read where they are; a computed value is freed
    /// after its last reader.
    pub fn run(
        &self,
        store: &FrameStore,
        inputs: &[(&str, Value)],
    ) -> Result<HashMap<String, Value>, Refusal> {
        self.execute(store, inputs, &self.folded_run)
    }

    /// [`Plan::run`] with every node executed on its own. The outputs are the
    /// same bits; it exists to check the folds against.
    pub fn run_node_by_node(
        &self,
        store: &FrameStore,
        inputs: &[(&str, Value)],
    ) -> Result<HashMap<String, Value>, Refusal> {
        self.execute(store, inputs, &self.node_run)
    }

    fn execute(
        &self,
        store: &FrameStore,
        inputs: &[(&str, Value)],
        acts: &[(Act, Vec<usize>)],
    ) -> Result<HashMap<String, Value>, Refusal> {
        store.check(&self.frame).map_err(Refusal::Frame)?;
        let g = &self.graph;
        let mut vals = constants(g);
        for (name, v) in inputs {
            let p = g
                .props
                .iter()
                .position(|p| p == name)
                .ok_or_else(|| Refusal::Runtime {
                    node: (*name).into(),
                    what: "no such graph input".into(),
                })?;
            if !g.inputs.contains(&p) {
                return Err(Refusal::Runtime {
                    node: (*name).into(),
                    what: "not a graph input".into(),
                });
            }
            check_against_fact(name, v, &g.facts[p])?;
            vals[p] = Some(Cow::Borrowed(v));
        }
        for (act, drops) in acts {
            match *act {
                Act::Fold(f) => {
                    for (p, v) in self.row_folds[f].run(&vals, &self.nodes)? {
                        vals[p] = Some(Cow::Owned(v));
                    }
                }
                Act::Step(s) => {
                    let s = &self.steps[s];
                    let node = &self.nodes[s.node];
                    let args: Vec<&Value> = g.args[s.node]
                        .iter()
                        .flatten()
                        .map(|&p| {
                            vals[p].as_deref().ok_or_else(|| Refusal::Runtime {
                                node: node.name.clone(),
                                what: format!("value {} unbound", g.props[p]),
                            })
                        })
                        .collect::<Result<_, _>>()?;
                    let do_ = self.registry.method(&self.registry.regs[s.reg]).do_;
                    let out = do_(&args, node)?;
                    for (&p, v) in g.outs[s.node].iter().zip(out) {
                        vals[p] = Some(Cow::Owned(v));
                    }
                }
            }
            for &p in drops {
                vals[p] = None;
            }
        }
        Ok(g.outputs
            .iter()
            .filter_map(|&p| Some((g.props[p].clone(), vals[p].take()?.into_owned())))
            .collect())
    }

    /// `(method key, method)` per scheduled node, for receipts. A node in one
    /// of [`Plan::row_folds`] is listed with the method its fold stands for.
    pub fn census(&self) -> Vec<(MethodKey, &'static str)> {
        self.steps.iter().map(|s| (s.key, s.method)).collect()
    }
}

/// The value each input of each node has before execution, by position: the
/// second input of node 7 is at `[7][1]`. Known are initializers with data,
/// `Constant` outputs, and what [`crate::fold::fold`] computed.
pub fn constant_inputs<'a>(
    src: &'a SourceInventory,
    fold: &'a crate::fold::Folded,
) -> Vec<Vec<Option<&'a Value>>> {
    let mut consts: HashMap<&str, &Value> = src
        .initializers
        .iter()
        .filter_map(|i| i.value.as_ref().map(|v| (i.name.as_str(), v)))
        .collect();
    for n in src
        .nodes
        .iter()
        .filter(|n| n.op_type == "Constant" && n.default_domain())
    {
        if let (Some(crate::source::Attr::Tensor(Some(v))), Some(o)) =
            (n.attr("value"), n.outputs.first())
        {
            consts.insert(o.as_str(), v);
        }
    }
    for (k, v) in &fold.values {
        consts.insert(k.as_str(), v);
    }
    let of = |i: &String| consts.get(i.as_str()).copied();
    let nodes = src.nodes.iter();
    nodes.map(|n| n.inputs.iter().map(of).collect()).collect()
}

/// Registration coverage of a graph too large for one tile: per op type, how
/// many nodes have a registered signature with WHEN TRUE, a registered
/// signature with WHEN not TRUE, or no registration. Facts and constants are
/// looked up by value name, as [`OnnxGraph::build`] does; the constants
/// include the values [`crate::fold::fold`] computes, so a guard over a
/// folded shape (a `Reshape` target) reads it. A folded node counts as WHEN
/// TRUE.
pub fn coverage(
    src: &SourceInventory,
    facts: &HashMap<String, crate::registry::Fact>,
    registry: &Registry,
) -> std::collections::BTreeMap<String, [usize; 3]> {
    let facts = &crate::fold::with_initializer_facts(src, facts);
    let fold = crate::fold::fold(src, facts, registry);
    let constants = constant_inputs(src, &fold);
    let mut out = std::collections::BTreeMap::new();
    for (node, consts) in src.nodes.iter().zip(constants) {
        let args: Vec<_> = node.inputs.iter().map(|i| facts.get(i)).collect();
        let k = match registry.lookup(node, &args) {
            None => 2,
            Some(reg) => usize::from((reg.when)(&NodeView { node, args, consts }) != K3::True),
        };
        let key = if node.default_domain() {
            node.op_type.clone()
        } else {
            format!("{}:{}", node.domain, node.op_type)
        };
        out.entry(key).or_insert([0; 3])[k] += 1;
    }
    out
}

/// A run-time input must satisfy the facts the plan was resolved on: its
/// dtype, rank and every known dimension. Otherwise the WHEN guards that held
/// at resolution say nothing about this run.
fn check_against_fact(name: &str, v: &Value, f: &crate::registry::Fact) -> Result<(), Refusal> {
    use crate::registry::Dim;
    let refuse = |what: String| Refusal::Runtime {
        node: name.into(),
        what,
    };
    if let Some(dt) = f.dtype {
        if dt != v.dtype() {
            return Err(refuse(format!(
                "dtype {:?}, resolved for {dt:?}",
                v.dtype()
            )));
        }
    }
    if let Some(shape) = &f.shape {
        let got = v.shape();
        let fits = got.len() == shape.len()
            && got.iter().zip(shape).all(|(g, d)| match d {
                Dim::Known(k) => g == k,
                Dim::Symbol(_) => true,
            });
        if !fits {
            return Err(refuse(format!("shape {got:?}, resolved for {shape:?}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dr3::tract_facts;
    use crate::registry::registry;

    /// The tiny `base` graph, which has a fold and weights.
    fn with_base(f: impl Fn(&Plan<'_>)) {
        let bytes = include_bytes!("../fixtures/tiny/base.onnx");
        let src = SourceInventory::from_bytes(bytes).unwrap();
        let g = OnnxGraph::build(&src, &tract_facts(bytes, &[]).unwrap()).unwrap();
        let reg = registry();
        let store = FrameStore::new(revisions(&src, &reg, &g));
        f(&resolve(&src, g, &reg, &store).unwrap());
    }

    /// Binding the constants borrows each of them. (A single DO, `Identity` for
    /// one, may still copy its operand.)
    #[test]
    fn constants_are_bound_where_the_graph_holds_them() {
        with_base(|p| {
            let bound = constants(&p.graph);
            assert!(bound.iter().flatten().count() > 0);
            for (v, c) in bound.iter().zip(&p.graph.consts) {
                match (v, c) {
                    (Some(Cow::Borrowed(v)), Some(c)) => assert!(std::ptr::eq(*v, c)),
                    (None, None) => {}
                    other => panic!("{other:?}"),
                }
            }
        });
    }

    /// Every value an act reads or writes is dropped once, after the last act
    /// that touches it; graph outputs never are.
    #[test]
    fn a_value_is_dropped_once_after_its_last_use() {
        with_base(|p| {
            assert!(!p.row_folds.is_empty());
            let g = &p.graph;
            for run in [&p.folded_run, &p.node_run] {
                let touched: Vec<Vec<usize>> = run
                    .iter()
                    .map(|(act, _)| {
                        let nodes: Vec<usize> = match *act {
                            Act::Step(s) => vec![p.steps[s].node],
                            Act::Fold(f) => p.row_folds[f].nodes().collect(),
                        };
                        nodes
                            .iter()
                            .flat_map(|&n| g.args[n].iter().flatten().chain(&g.outs[n]).copied())
                            .collect()
                    })
                    .collect();
                for v in 0..g.props.len() {
                    let last = touched.iter().rposition(|t| t.contains(&v));
                    let dropped: Vec<usize> =
                        (0..run.len()).filter(|&i| run[i].1.contains(&v)).collect();
                    let want: Vec<usize> = last
                        .filter(|_| !g.outputs.contains(&v))
                        .into_iter()
                        .collect();
                    assert_eq!(dropped, want, "{}", g.props[v]);
                }
            }
        });
    }
}
