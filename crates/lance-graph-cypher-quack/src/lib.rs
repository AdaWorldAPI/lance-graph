//! **Experimental.** Cypher → Quack over TABULAR inputs, beside DataFusion,
//! routed nowhere.
//!
//! ```text
//! Cypher text
//!   │ lance_graph_cypher::parser::parse_cypher_query
//!   │ lance_graph_cypher::semantic::SemanticAnalyzer::analyze  ($params substituted)
//!   │ lance_graph_cypher::logical_plan::LogicalPlanner::plan   → bound LogicalOperator
//!   │ demand::classify                                         → which carrier
//!   │ lower_plan                    (this crate)               → quack::Query   (names → Col here, once)
//!   │ lance_graph_quack::lower                                 → mask_risc::Program
//!   ▼
//! Compiled::execute  (mask_risc::execute_into over borrowed lanes)  → Answer
//! ```
//!
//! # The seam, and why it is this one
//!
//! The input is the BOUND `LogicalOperator`, not the AST:
//! - `SemanticAnalyzer` already validates variables and substitutes
//!   parameters, and `LogicalPlanner` already normalises patterns into
//!   `ScanByLabel` / `Filter` / `Expand` / `Project`. Lowering from the AST
//!   would repeat that binding; this crate binds only what those stages do
//!   not: names to lanes ([`Binding`]).
//! - Those stages are `lance-graph-cypher`, which builds no engine, so
//!   neither does this crate (`tests/no_engine.rs`).
//!
//! # What lowers today (every other shape is a typed [`Refusal`])
//!
//! | shape | demand | carrier |
//! |---|---|---|
//! | `MATCH (n:L) [WHERE p] RETURN count(*) / count(n) / sum / min / max` | `TerminalSet` | one program over the node table |
//! | `MATCH (a:L)-[:R]->(b:L) RETURN count(*)` | `TerminalCount` | count over the edge rows, both endpoints semijoined |
//! | `… RETURN count(DISTINCT b)` / `count(DISTINCT b.<id>)` | `TerminalSet` | `CountDistinctOrderedU32` over `dst`, only if the edge table is stored in `dst` order |
//! | `(a:L)-[:R1]->(b:L)-[:R2]->(c:L) RETURN count(*)` | `TerminalCount` | `Σ_b in(b)·out(b)`: one grouped count per edge table, keyed by `b` ([`Compiled::execute_two_hops`]) |
//! | `MATCH (n:L) [WHERE p] RETURN n.p1, n.p2, …` | `TerminalSet` | the kept mask over the node table, and where each column lives ([`Compiled::execute_rows`]) |
//!
//! Semantics are WALK, as in DataFusion: one hop counts edge rows, so
//! parallel edges and self-loops each count, and one edge may serve both of
//! two hops. A third hop, variable length and every other shape refuse with
//! the named reason (the gaps are listed on [`Refusal`]).
//!
//! A `WHERE`, or a property map on a node (`(a {age: 50})`), filters any of
//! them. After a hop each `AND` term must be about one node: it is read
//! through the edge's endpoint, in the pass over the edge table
//! ([`Filter::range_i32_via`]), so no mask over the nodes is built for it.
//!
//! # Missing properties
//!
//! Cypher's `null` is a cleared bit in a column's validity plane, never a
//! value in the lane. [`NodeTable::nullable`] names the columns that have one
//! and [`TableLanes::validity`] supplies the planes. `WHERE` is then
//! three-valued ([`Filter::sql_where`]: `null` is neither `=` nor `<>`),
//! `IS NULL` / `IS NOT NULL` read the plane, and `count(n.p)`, `sum`, `min`
//! and `max` skip the rows where `p` is missing. After a hop `count(b.p)`
//! semijoins the edge's endpoint with `p`'s resident validity plane.
//!
//! # What this is not
//!
//! Not a second evaluator: it builds a `quack::Query` and calls
//! `lance_graph_quack::lower`; execution is mask-risc's. Not a fallback
//! router: nothing here calls DataFusion, and a refusal is never retried
//! elsewhere.

#![forbid(unsafe_code)]

pub mod demand;

use std::collections::HashMap;

use lance_graph_cypher::ast::{
    BooleanExpression, ComparisonOperator, PropertyRef, PropertyValue, RelationshipDirection,
    ValueExpression,
};
use lance_graph_cypher::config::GraphConfig;
use lance_graph_cypher::logical_plan::{LogicalOperator, LogicalPlanner, ProjectionItem};
use lance_graph_cypher::parser::parse_cypher_query;
use lance_graph_cypher::semantic::SemanticAnalyzer;
use lance_graph_mask_risc::{
    execute_into, words_for, ExecError, Foreign, ForeignPlane, LaneRef, Out, Planes, Program,
    Scratch, Value,
};
use lance_graph_quack::{
    lower, Agg, Cmp, Col, Filter, ForeignLane, ForeignPlane as FP, GroupAddr, GroupAgg, Mask, Query,
};

pub use demand::{classify, Demand};

// ---------------------------------------------------------------- binding

/// What a property lane holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A signed `i32` lane: every comparison and `sum`/`min`/`max`.
    I32,
    /// A `u32` lane: `=` and `<>` only (an ordered `u32` compare is a gap).
    U32,
}

/// One node label's table: its row space, its properties' lanes.
///
/// The label's id property must hold the ROW ORDINAL (`0..n_rows`), because
/// the edge table's endpoint columns are row-ordinal foreign keys into it.
#[derive(Debug, Clone)]
pub struct NodeTable {
    /// The Cypher label.
    pub label: String,
    /// The property the label is keyed by (`GraphConfig`'s id field).
    pub id_property: String,
    /// `(property, lane, kind)`; the lane index is the position in the
    /// `lanes` slice handed to [`Compiled::execute`].
    pub properties: Vec<(String, Col, Kind)>,
    /// The columns whose value may be missing. Entry `i` is the column whose
    /// validity plane is [`TableLanes::validity`]`[i]`. A column not named
    /// here has a value on every row. The id property may not be named.
    pub nullable: Vec<Col>,
}

/// One relationship type's edge table: one row per edge.
#[derive(Debug, Clone)]
pub struct EdgeTable {
    /// The Cypher relationship type.
    pub rel_type: String,
    /// The node label both endpoints index (one population per mask).
    pub label: String,
    /// The `u32` lane of source row ordinals.
    pub src: Col,
    /// The `u32` lane of target row ordinals.
    pub dst: Col,
    /// Whether the rows are stored in non-decreasing `dst` order — the
    /// physical precondition of an exact `count(DISTINCT dst)`. The executor
    /// checks it again and refuses a lane out of order.
    pub dst_ordered: bool,
}

/// The consumer's resolution of names to lanes. Passed beside the query,
/// never inside `GraphConfig` (an upstream type).
#[derive(Debug, Clone, Default)]
pub struct Binding {
    /// Node tables, one per label.
    pub nodes: Vec<NodeTable>,
    /// Edge tables, one per relationship type.
    pub edges: Vec<EdgeTable>,
}

impl Binding {
    /// The `GraphConfig` the upstream planner needs: one node label per node
    /// table and one relationship per edge table. Its source/target field
    /// names are placeholders the lowering never reads.
    pub fn graph_config(&self) -> Result<GraphConfig, Refusal> {
        let mut b = GraphConfig::builder();
        for n in &self.nodes {
            b = b.with_node_label(&n.label, &n.id_property);
        }
        for e in &self.edges {
            b = b.with_relationship(e.rel_type.as_str(), "src", "dst");
        }
        b.build()
            .map_err(|e| Refusal::InvalidBinding(e.to_string()))
    }

    fn node(&self, label: &str) -> Option<&NodeTable> {
        self.nodes
            .iter()
            .find(|n| n.label.eq_ignore_ascii_case(label))
    }

    fn edge(&self, rel: &str) -> Option<&EdgeTable> {
        self.edges
            .iter()
            .find(|e| e.rel_type.eq_ignore_ascii_case(rel))
    }
}

impl NodeTable {
    /// The position of `col` in [`Self::nullable`]: which validity plane.
    fn validity(&self, col: Col) -> Option<u16> {
        let i = self.nullable.iter().position(|&c| c == col)?;
        u16::try_from(i).ok()
    }

    /// The mask that holds where `col` has a value: its validity plane, or
    /// the live plane for a column that always has one.
    fn present(&self, col: Col) -> Mask {
        self.validity(col).map_or(LIVE, |i| Mask(LIVE.0 + 1 + i))
    }

    /// The same, for this table read as the foreign side of a hop.
    fn present_foreign(&self, col: Col) -> FP {
        self.validity(col).map_or(NODES, |i| FP(NODES.0 + 1 + i))
    }

    fn property(&self, name: &str) -> Option<(Col, Kind)> {
        self.properties
            .iter()
            .find(|(p, _, _)| p.eq_ignore_ascii_case(name))
            .map(|&(_, c, k)| (c, k))
    }
}

// ---------------------------------------------------------------- refusals

/// Why a query does not lower. Each variant carries the offending construct.
/// A refusal is the answer, not a cue to fall back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// The [`Binding`] cannot form a valid `GraphConfig` (e.g. an empty id
    /// property), or names a node table's id property as nullable.
    InvalidBinding(String),
    /// The upstream parser rejected the text.
    Unparsed(String),
    /// Semantic analysis or logical planning failed.
    Unplanned(String),
    /// A label, relationship type or property has no [`Binding`] entry.
    Unbound(String),
    /// The consumer needs the identity of two or more variables.
    Bindings,
    /// A shape this lowering does not (yet) recognise.
    Shape(String),
    /// A known gap. The current ones:
    /// - an ordered compare on a `u32` property;
    /// - three or more hops: the walk count needs a foreign-value sum;
    /// - rows after a hop: only a node table's rows are answered;
    /// - variable length: a hop chain over a computed frontier.
    Gap(String),
    /// `count(DISTINCT b)` over an edge table not stored in `dst` order.
    Layout(String),
    /// A value the lanes cannot hold (`avg`, a non-integer literal, an
    /// integer out of `i32` range, a value-`DISTINCT`, a string).
    Value(String),
}

// ---------------------------------------------------------------- compile

/// What a compiled query returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultShape {
    /// `count` or `sum`: an integer.
    Int,
    /// `min` / `max`: an integer, or `None` over no rows (Cypher `null`).
    OptInt,
    /// Rows: the kept mask and [`Compiled::columns`]
    /// ([`Compiled::execute_rows`]).
    Rows,
}

/// Where one returned column lives. Nothing is copied: the caller reads
/// `lanes[col]` at each kept row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    /// The alias, or `variable.property`.
    pub name: String,
    /// The lane in [`TableLanes::lanes`].
    pub col: Col,
    /// What the lane holds.
    pub kind: Kind,
    /// The plane in [`TableLanes::validity`] whose clear bits are `null`;
    /// `None` for a column with a value on every row.
    pub validity: Option<usize>,
}

/// The table a compiled program runs over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum On {
    /// The node table of this label.
    Nodes(String),
    /// The edge table of this relationship type, whose endpoints index the
    /// node table of `label` (supplied as foreign plane 0).
    Edges { rel_type: String, label: String },
    /// Two hops: [`Compiled::program`] runs over the edge table of `first`,
    /// [`Compiled::second`] over that of `second`; both index the node table
    /// of `label`.
    TwoHops {
        first: String,
        second: String,
        label: String,
    },
}

/// Lowered once; executed any number of times.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// The mask-risc program.
    pub program: Program,
    /// The second edge table's program ([`On::TwoHops`] only).
    pub second: Option<Program>,
    /// What [`ResultShape::Rows`] returns, in `RETURN` order; else empty.
    pub columns: Vec<Column>,
    /// Which table it runs over.
    pub on: On,
    /// What it returns.
    pub result: ResultShape,
    /// The carrier the demand selected.
    pub demand: Demand,
}

/// A scalar answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// `count` / `sum`.
    Int(i64),
    /// `min` / `max`; `None` = no rows.
    OptInt(Option<i64>),
}

/// Parse, bind, plan (upstream, read-only), classify and lower.
pub fn compile(
    text: &str,
    params: &HashMap<String, serde_json::Value>,
    bind: &Binding,
) -> Result<Compiled, Refusal> {
    let ast = parse_cypher_query(text).map_err(|e| Refusal::Unparsed(e.to_string()))?;
    let cfg = bind.graph_config()?;
    let sem = SemanticAnalyzer::new(cfg.clone())
        .analyze(&ast, params)
        .map_err(|e| Refusal::Unplanned(e.to_string()))?;
    if !sem.errors.is_empty() {
        return Err(Refusal::Unplanned(sem.errors.join("; ")));
    }
    let plan = LogicalPlanner::new(&cfg)
        .plan(&sem.ast)
        .map_err(|e| Refusal::Unplanned(e.to_string()))?;
    lower_plan(&plan, bind)
}

/// Lower a bound plan. Exposed so a caller holding a plan need not re-plan.
pub fn lower_plan(plan: &LogicalOperator, bind: &Binding) -> Result<Compiled, Refusal> {
    for n in &bind.nodes {
        if n.property(&n.id_property)
            .is_some_and(|(c, _)| n.validity(c).is_some())
        {
            return Err(Refusal::InvalidBinding(format!(
                "id property {}.{} is nullable",
                n.label, n.id_property
            )));
        }
    }
    let demand = classify(plan);
    if demand == Demand::Bindings {
        return Err(Refusal::Bindings);
    }
    let (input, projections) = peel(plan)?;
    if projections
        .iter()
        .all(|p| matches!(p.expression, ValueExpression::Property(_)))
    {
        // `peel` strips what changes nothing about one row; over rows each
        // of those is part of the answer.
        if !matches!(plan, LogicalOperator::Project { .. }) {
            return Err(Refusal::Shape(format!("{} over rows", op_name(plan))));
        }
        return rows(input, projections, bind, demand);
    }
    let [item] = projections else {
        return Err(Refusal::Shape(format!(
            "{} RETURN items; one is supported",
            projections.len()
        )));
    };
    let agg = aggregate(item)?;

    let pattern = Pattern::of(input, bind)?;
    if !pattern.hops.is_empty() {
        return hops(&pattern, &agg, bind, demand);
    }
    let table = pattern.table(bind)?;
    let (agg, result, over) = node_agg(&agg, pattern.start, table)?;
    finish(
        Query {
            filter: pattern.node_filter(over, table)?,
            agg,
        },
        On::Nodes(table.label.clone()),
        result,
        demand,
    )
}

const LIVE: Mask = Mask(0);
const NODES: FP = FP(0);

fn finish(query: Query, on: On, result: ResultShape, demand: Demand) -> Result<Compiled, Refusal> {
    let program = lower(&query).map_err(|e| Refusal::Shape(format!("quack lowering: {e}")))?;
    Ok(Compiled {
        program,
        second: None,
        columns: Vec::new(),
        on,
        result,
        demand,
    })
}

/// The rows of one population, each `RETURN` item a bound property.
fn rows(
    input: &LogicalOperator,
    items: &[ProjectionItem],
    bind: &Binding,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    let pattern = Pattern::of(input, bind)?;
    if !pattern.hops.is_empty() {
        return Err(Refusal::Gap("rows after a hop".into()));
    }
    let var = pattern.start;
    let table = pattern.table(bind)?;
    let columns = items
        .iter()
        .map(|item| {
            let ValueExpression::Property(p) = &item.expression else {
                unreachable!("rows is called on properties")
            };
            if p.variable != var {
                return Err(Refusal::Shape(format!(
                    "RETURN {}, pattern binds {var}",
                    p.variable
                )));
            }
            let (col, kind) = bound(table, &p.property)?;
            Ok(Column {
                name: item
                    .alias
                    .clone()
                    .unwrap_or_else(|| format!("{}.{}", p.variable, p.property)),
                col,
                kind,
                validity: table.validity(col).map(usize::from),
            })
        })
        .collect::<Result<_, _>>()?;
    let query = Query {
        filter: pattern.node_filter(None, table)?,
        agg: Agg::Rows,
    };
    let on = On::Nodes(table.label.clone());
    Ok(Compiled {
        columns,
        ..finish(query, on, ResultShape::Rows, demand)?
    })
}

/// Strip `Distinct` / `Sort` / `Limit ≥ 1` above a one-row aggregate (no-ops
/// on a single row) and return the projection. `Offset` and `LIMIT 0` change
/// a one-row result and are refused.
fn peel(plan: &LogicalOperator) -> Result<(&LogicalOperator, &[ProjectionItem]), Refusal> {
    let mut op = plan;
    loop {
        op = match op {
            LogicalOperator::Distinct { input } | LogicalOperator::Sort { input, .. } => input,
            LogicalOperator::Limit { input, count } if *count >= 1 => input,
            LogicalOperator::Limit { .. } | LogicalOperator::Offset { .. } => {
                return Err(Refusal::Shape("SKIP / LIMIT 0".into()))
            }
            LogicalOperator::Project { input, projections } => return Ok((input, projections)),
            other => return Err(Refusal::Shape(format!("{} at the top", op_name(other)))),
        };
    }
}

/// A RETURN aggregate, as this crate understands it.
enum AggItem<'a> {
    /// `count(*)`, `count(n)` (`None`), `count(n.p)` (`Some((n, p))`): one per
    /// binding, or one per binding whose `p` is not null. An unbound `p` is
    /// refused (it would otherwise answer the row count for a column that
    /// does not exist).
    Count(Option<(&'a str, &'a str)>),
    /// `count(DISTINCT n)` (`None`) or `count(DISTINCT n.p)` (`Some(p)`).
    /// It counts distinct NODES only when `p` is the label's id property;
    /// [`distinct_node`] refuses any other `p` as a value-`DISTINCT`.
    CountDistinctNode(&'a str, Option<&'a str>),
    Sum(&'a str, &'a str),
    Min(&'a str, &'a str),
    Max(&'a str, &'a str),
}

fn aggregate(item: &ProjectionItem) -> Result<AggItem<'_>, Refusal> {
    let ValueExpression::AggregateFunction {
        name,
        args,
        distinct,
    } = &item.expression
    else {
        return Err(Refusal::Shape(
            "a RETURN item that is neither a property nor an aggregate".into(),
        ));
    };
    let name = name.to_ascii_lowercase();
    use ValueExpression::{Property as P, Variable as V};
    match (name.as_str(), args.as_slice(), *distinct) {
        ("count", [V(_)], false) => Ok(AggItem::Count(None)),
        ("count", [P(p)], false) => Ok(AggItem::Count(Some((&p.variable, &p.property)))),
        ("count", [V(v)], true) if v != "*" => Ok(AggItem::CountDistinctNode(v, None)),
        ("count", [P(p)], true) => Ok(AggItem::CountDistinctNode(&p.variable, Some(&p.property))),
        ("sum", [P(p)], false) => Ok(AggItem::Sum(&p.variable, &p.property)),
        // min/max see only the support, so DISTINCT changes nothing
        ("min", [P(p)], _) => Ok(AggItem::Min(&p.variable, &p.property)),
        ("max", [P(p)], _) => Ok(AggItem::Max(&p.variable, &p.property)),
        _ => Err(Refusal::Value(format!(
            "aggregate {name}{} not lowered",
            if *distinct { " DISTINCT" } else { "" }
        ))),
    }
}

/// What a plan matches: a start node, the hops from it, and what must hold.
struct Pattern<'a> {
    start: &'a str,
    label: &'a str,
    hops: Vec<Hop<'a>>,
    /// Every `WHERE`, and every property map on a node; all must hold.
    predicates: Vec<BooleanExpression>,
}

impl<'a> Pattern<'a> {
    /// Read the operators under a `RETURN`, last hop first.
    fn of(mut op: &'a LogicalOperator, bind: &'a Binding) -> Result<Self, Refusal> {
        let mut hops = Vec::new();
        let mut predicates = Vec::new();
        loop {
            op = match op {
                LogicalOperator::Filter { input, predicate } => {
                    predicates.push(predicate.clone());
                    input
                }
                LogicalOperator::Expand {
                    input,
                    target_variable,
                    target_properties,
                    ..
                } => {
                    hops.push(hop(op, bind)?);
                    predicates.extend(node_map(target_variable, target_properties));
                    input
                }
                LogicalOperator::ScanByLabel {
                    variable,
                    label,
                    properties,
                } => {
                    predicates.extend(node_map(variable, properties));
                    hops.reverse();
                    return Ok(Pattern {
                        start: variable,
                        label,
                        hops,
                        predicates,
                    });
                }
                LogicalOperator::VariableLengthExpand { .. } => {
                    return Err(Refusal::Gap(
                        "variable length: a hop chain over a computed frontier".into(),
                    ))
                }
                other => {
                    return Err(Refusal::Shape(format!("{} in a pattern", op_name(other))));
                }
            };
        }
    }

    fn table(&self, bind: &'a Binding) -> Result<&'a NodeTable, Refusal> {
        bind.node(self.label)
            .ok_or_else(|| Refusal::Unbound(format!("label {}", self.label)))
    }

    /// With no hop: the live rows every predicate admits that have a value
    /// in `over`, if one is read.
    fn node_filter(&self, over: Option<Col>, t: &NodeTable) -> Result<Filter, Refusal> {
        let mut parts = vec![Filter::plane(LIVE)];
        parts.extend(
            over.filter(|&c| t.validity(c).is_some())
                .map(|c| Filter::is_not_null(t.present(c))),
        );
        let nullable: Vec<(Col, Mask)> = t.nullable.iter().map(|&c| (c, t.present(c))).collect();
        for p in &self.predicates {
            parts.push(filter(p, self.start, t)?.sql_where(&nullable));
        }
        Ok(Filter::and(parts))
    }

    /// After a hop: for each of the pattern's nodes, in order, what must hold
    /// of it, one entry per `AND` term.
    fn per_node(&self) -> Result<Vec<Vec<&BooleanExpression>>, Refusal> {
        let vars: Vec<&str> = std::iter::once(self.start)
            .chain(self.hops.iter().map(|h| h.to_var))
            .collect();
        let mut held = vec![Vec::new(); vars.len()];
        for term in self.predicates.iter().flat_map(demand::terms) {
            let at = match demand::variables(term).as_slice() {
                [v] => vars.iter().position(|x| x == v),
                _ => None,
            };
            let at = at.ok_or_else(|| {
                Refusal::Shape(format!("after a hop, a term not about one node: {term:?}"))
            })?;
            held[at].push(term);
        }
        Ok(held)
    }
}

/// `(v {k: 1, l: 2})` is `v.k = 1 AND v.l = 2`.
fn node_map<'a>(
    variable: &'a str,
    properties: &'a HashMap<String, PropertyValue>,
) -> impl Iterator<Item = BooleanExpression> + 'a {
    properties
        .iter()
        .map(move |(property, value)| BooleanExpression::Comparison {
            left: ValueExpression::Property(PropertyRef {
                variable: variable.into(),
                property: property.clone(),
            }),
            operator: ComparisonOperator::Equal,
            right: ValueExpression::Literal(value.clone()),
        })
}

/// The aggregate, what it returns, and the column whose missing values it
/// skips, if it reads one.
fn node_agg(
    agg: &AggItem<'_>,
    var: &str,
    t: &NodeTable,
) -> Result<(Agg, ResultShape, Option<Col>), Refusal> {
    let col = |v: &str, p: &str| -> Result<Col, Refusal> {
        if v != var {
            return Err(Refusal::Shape(format!(
                "aggregate over {v}, pattern binds {var}"
            )));
        }
        match bound(t, p)? {
            (c, Kind::I32) => Ok(c),
            (_, Kind::U32) => Err(Refusal::Value(format!("{p} is u32; sum/min/max need i32"))),
        }
    };
    Ok(match *agg {
        AggItem::Count(None) => (Agg::Count, ResultShape::Int, None),
        AggItem::Count(Some((v, p))) => {
            if v != var {
                return Err(Refusal::Shape(format!(
                    "aggregate over {v}, pattern binds {var}"
                )));
            }
            (Agg::Count, ResultShape::Int, Some(bound(t, p)?.0))
        }
        // one row per node: a distinct-node count is the row count
        AggItem::CountDistinctNode(v, p) => {
            distinct_node(v, p, var, t)?;
            (Agg::Count, ResultShape::Int, None)
        }
        AggItem::Sum(v, p) => {
            let c = col(v, p)?;
            (Agg::SumI32(c), ResultShape::Int, Some(c))
        }
        AggItem::Min(v, p) => {
            let c = col(v, p)?;
            (Agg::MinI32(c), ResultShape::OptInt, Some(c))
        }
        AggItem::Max(v, p) => {
            let c = col(v, p)?;
            (Agg::MaxI32(c), ResultShape::OptInt, Some(c))
        }
    })
}

/// A property's lane, or [`Refusal::Unbound`].
fn bound(t: &NodeTable, p: &str) -> Result<(Col, Kind), Refusal> {
    t.property(p)
        .ok_or_else(|| Refusal::Unbound(format!("property {}.{p}", t.label)))
}

/// `count(DISTINCT v[.p])` counts distinct nodes of `t` bound to `want`:
/// `v` must be that variable, and `p`, if given, its id property.
fn distinct_node(v: &str, p: Option<&str>, want: &str, t: &NodeTable) -> Result<(), Refusal> {
    if v != want {
        return Err(Refusal::Shape(format!(
            "count(DISTINCT {v}) where the carrier is over {want}"
        )));
    }
    match p {
        Some(p) if !p.eq_ignore_ascii_case(&t.id_property) => Err(Refusal::Value(format!(
            "count(DISTINCT {v}.{p}) is a value DISTINCT"
        ))),
        _ => Ok(()),
    }
}

/// `WHERE` over one variable's integer properties, not yet three-valued: the
/// caller applies [`Filter::sql_where`] to the whole.
fn filter(e: &BooleanExpression, var: &str, t: &NodeTable) -> Result<Filter, Refusal> {
    let property = |p: &PropertyRef| -> Result<(Col, Kind), Refusal> {
        if p.variable != var {
            return Err(Refusal::Shape(format!(
                "predicate on {}, pattern binds {var}",
                p.variable
            )));
        }
        bound(t, &p.property)
    };
    Ok(match e {
        BooleanExpression::IsNull(ValueExpression::Property(p)) => {
            Filter::is_null(t.present(property(p)?.0))
        }
        BooleanExpression::IsNotNull(ValueExpression::Property(p)) => {
            Filter::is_not_null(t.present(property(p)?.0))
        }
        BooleanExpression::And(a, b) => Filter::and([filter(a, var, t)?, filter(b, var, t)?]),
        BooleanExpression::Or(a, b) => Filter::or([filter(a, var, t)?, filter(b, var, t)?]),
        BooleanExpression::Not(a) => Filter::negate(filter(a, var, t)?),
        BooleanExpression::Comparison { .. } => {
            let (p, op, value) = comparison(e)?;
            let (col, kind) = property(p)?;
            use ComparisonOperator as C;
            match kind {
                Kind::I32 => {
                    let v = integer(value, "i32")?;
                    Filter::cmp(
                        col,
                        match op {
                            C::Equal => Cmp::EqI32(v),
                            C::NotEqual => Cmp::NeI32(v),
                            C::LessThan => Cmp::LtI32(v),
                            C::LessThanOrEqual => Cmp::LeI32(v),
                            C::GreaterThan => Cmp::GtI32(v),
                            C::GreaterThanOrEqual => Cmp::GeI32(v),
                        },
                    )
                }
                Kind::U32 => {
                    let v = integer(value, "u32")?;
                    match op {
                        C::Equal => Filter::cmp(col, Cmp::EqU32(v)),
                        C::NotEqual => Filter::cmp(col, Cmp::NeU32(v)),
                        _ => return Err(Refusal::Gap(ORDERED_U32.into())),
                    }
                }
            }
        }
        other => return Err(Refusal::Shape(format!("predicate {other:?}"))),
    })
}

const ORDERED_U32: &str = "ordered compare on a u32 lane";

/// `property OP literal`, or `literal OP property` with the operator turned.
fn comparison(
    e: &BooleanExpression,
) -> Result<(&PropertyRef, ComparisonOperator, &PropertyValue), Refusal> {
    use ValueExpression::{Literal, Property};
    match e {
        BooleanExpression::Comparison {
            left: Property(p),
            operator,
            right: Literal(l),
        } => Ok((p, operator.clone(), l)),
        BooleanExpression::Comparison {
            left: Literal(l),
            operator,
            right: Property(p),
        } => Ok((p, mirror(operator.clone()), l)),
        _ => Err(Refusal::Shape(
            "a comparison that is not property-vs-literal".into(),
        )),
    }
}

/// An integer literal that fits the lane.
fn integer<T: TryFrom<i64>>(value: &PropertyValue, lane: &str) -> Result<T, Refusal> {
    let PropertyValue::Integer(v) = value else {
        return Err(Refusal::Value(format!("literal {value:?}")));
    };
    T::try_from(*v).map_err(|_| Refusal::Value(format!("{v} out of {lane}")))
}

/// The edges whose endpoint `fk` is a node for which `e` is TRUE, or FALSE
/// when `want` is false. A missing property makes a comparison neither.
///
/// The caller also requires the endpoint to be a node, so a leaf need not.
/// `NOT` flips `want` instead of complementing, because the edges for which
/// `e` is not true include those for which it is unknown.
fn reached(e: &BooleanExpression, want: bool, fk: Col, t: &NodeTable) -> Result<Filter, Refusal> {
    use BooleanExpression as B;
    let with_value = |p: &PropertyRef| -> Result<Filter, Refusal> {
        Ok(Filter::semijoin(
            fk,
            t.present_foreign(bound(t, &p.property)?.0),
        ))
    };
    Ok(match e {
        B::Not(a) => reached(a, !want, fk, t)?,
        B::And(a, b) | B::Or(a, b) => {
            let both = [reached(a, want, fk, t)?, reached(b, want, fk, t)?];
            if matches!(e, B::And(..)) == want {
                Filter::and(both)
            } else {
                Filter::or(both)
            }
        }
        B::IsNull(ValueExpression::Property(p)) if want => Filter::negate(with_value(p)?),
        B::IsNull(ValueExpression::Property(p)) => with_value(p)?,
        B::IsNotNull(ValueExpression::Property(p)) if want => with_value(p)?,
        B::IsNotNull(ValueExpression::Property(p)) => Filter::negate(with_value(p)?),
        B::Comparison { .. } => {
            let (p, op, value) = comparison(e)?;
            let op = if want { op } else { opposite(op) };
            let (col, kind) = bound(t, &p.property)?;
            let holds = match kind {
                Kind::I32 => ranges(fk, ForeignLane(col.0), op, integer(value, "i32")?),
                Kind::U32 => {
                    let equal = Filter::eq_u32_via(fk, ForeignLane(col.0), integer(value, "u32")?);
                    match op {
                        ComparisonOperator::Equal => equal,
                        ComparisonOperator::NotEqual => Filter::negate(equal),
                        _ => return Err(Refusal::Gap(ORDERED_U32.into())),
                    }
                }
            };
            match t.validity(col) {
                Some(_) => Filter::and([with_value(p)?, holds]),
                None => holds,
            }
        }
        other => return Err(Refusal::Shape(format!("predicate {other:?}"))),
    })
}

/// `lane[fk] OP v` as an inclusive range; `<>` as the complement of one,
/// which also holds where `fk` is no node or its value is missing, both
/// excluded by the caller.
fn ranges(fk: Col, lane: ForeignLane, op: ComparisonOperator, v: i32) -> Filter {
    use ComparisonOperator as C;
    let within = |lo, hi| Filter::range_i32_via(fk, lane, lo, hi);
    let below = || {
        v.checked_sub(1)
            .map_or(within(1, 0), |hi| within(i32::MIN, hi))
    };
    let above = || {
        v.checked_add(1)
            .map_or(within(1, 0), |lo| within(lo, i32::MAX))
    };
    match op {
        C::Equal => within(v, v),
        C::NotEqual => Filter::negate(within(v, v)),
        C::LessThan => below(),
        C::LessThanOrEqual => within(i32::MIN, v),
        C::GreaterThan => above(),
        C::GreaterThanOrEqual => within(v, i32::MAX),
    }
}

/// The operator that holds exactly where `op` does not, over present values.
fn opposite(op: ComparisonOperator) -> ComparisonOperator {
    use ComparisonOperator as C;
    match op {
        C::Equal => C::NotEqual,
        C::NotEqual => C::Equal,
        C::LessThan => C::GreaterThanOrEqual,
        C::GreaterThanOrEqual => C::LessThan,
        C::GreaterThan => C::LessThanOrEqual,
        C::LessThanOrEqual => C::GreaterThan,
    }
}

fn mirror(op: ComparisonOperator) -> ComparisonOperator {
    use ComparisonOperator as C;
    match op {
        C::LessThan => C::GreaterThan,
        C::LessThanOrEqual => C::GreaterThanOrEqual,
        C::GreaterThan => C::LessThan,
        C::GreaterThanOrEqual => C::LessThanOrEqual,
        same => same,
    }
}

/// One hop of a pattern: its edge table, and which of its columns holds the
/// row ordinal of the node the hop comes from and of the node it reaches.
struct Hop<'a> {
    edge: &'a EdgeTable,
    rel_var: Option<&'a str>,
    from: Col,
    to: Col,
    to_var: &'a str,
}

/// The hop an `Expand` adds.
fn hop<'a>(op: &'a LogicalOperator, bind: &'a Binding) -> Result<Hop<'a>, Refusal> {
    let LogicalOperator::Expand {
        target_variable,
        target_label,
        relationship_types,
        direction,
        relationship_variable,
        properties,
        ..
    } = op
    else {
        unreachable!("hop is called on an Expand")
    };
    if !properties.is_empty() {
        return Err(Refusal::Shape(
            "a property map on a relationship: an edge table has no properties".into(),
        ));
    }
    let [rel] = relationship_types.as_slice() else {
        return Err(Refusal::Shape(
            "a hop over zero or several relationship types".into(),
        ));
    };
    let edge = bind
        .edge(rel)
        .ok_or_else(|| Refusal::Unbound(format!("relationship {rel}")))?;
    indexes(edge, target_label)?;
    let (from, to) = match direction {
        RelationshipDirection::Outgoing => (edge.src, edge.dst),
        RelationshipDirection::Incoming => (edge.dst, edge.src),
        RelationshipDirection::Undirected => {
            return Err(Refusal::Shape(
                "an undirected hop (each edge would count twice)".into(),
            ))
        }
    };
    Ok(Hop {
        edge,
        rel_var: relationship_variable.as_deref(),
        from,
        to,
        to_var: target_variable,
    })
}

/// Both endpoints of an edge table index one label; the pattern must name it.
fn indexes(e: &EdgeTable, label: &str) -> Result<(), Refusal> {
    if e.label.eq_ignore_ascii_case(label) {
        return Ok(());
    }
    Err(Refusal::Shape(format!(
        "{} indexes {}, pattern names {label}",
        e.rel_type, e.label
    )))
}

/// One hop or two, re-anchored on the edge tables.
fn hops(
    pattern: &Pattern<'_>,
    agg: &AggItem<'_>,
    bind: &Binding,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    indexes(pattern.hops[0].edge, pattern.label)?;
    let nodes = pattern.table(bind)?;
    // What must hold of each node, read through the edge column `fk`.
    let held = pattern.per_node()?;
    let at = |node: usize, fk: Col| -> Result<Vec<Filter>, Refusal> {
        let terms = held[node].iter();
        terms.map(|e| reached(e, true, fk, nodes)).collect()
    };
    match pattern.hops.as_slice() {
        [hop] => {
            let mut held = at(0, hop.from)?;
            held.extend(at(1, hop.to)?);
            one_hop(pattern.start, hop, held, nodes, agg, demand)
        }
        [first, second] => {
            let arriving = at(0, first.from)?;
            let mut leaving = at(1, second.from)?;
            leaving.extend(at(2, second.to)?);
            let held = [arriving, leaving];
            two_hops(pattern.start, [first, second], held, nodes, agg, demand)
        }
        _ => Err(Refusal::Gap(
            "three or more hops: the walk count needs a foreign-value sum".into(),
        )),
    }
}

/// `count` over `(a)-[:R1]->(b)-[:R2]->(c)`: `Σ_b in(b)·out(b)`, where
/// `in(b)` counts `R1`'s edges at `b` and `out(b)` counts `R2`'s.
///
/// Each side is one grouped count over its own edge table, and neither reads
/// the other. An edge whose far end is no node, or lacks the counted
/// property, is filtered out; one whose `b` end is no node has no group.
/// `held` filters each side; what must hold of `b` is on the second, where
/// one zero factor is enough.
fn two_hops(
    a: &str,
    [first, second]: [&Hop<'_>; 2],
    [arriving, leaving]: [Vec<Filter>; 2],
    nodes: &NodeTable,
    agg: &AggItem<'_>,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    indexes(second.edge, &first.edge.label)?;
    if first.rel_var.is_some() && first.rel_var == second.rel_var {
        return Err(Refusal::Shape(
            "one relationship variable on two hops".into(),
        ));
    }
    let (b, c) = (first.to_var, second.to_var);
    let AggItem::Count(counted) = agg else {
        return Err(Refusal::Gap(
            "two hops answer count only, and not count(DISTINCT)".into(),
        ));
    };
    // The nodes an end may be: those with `p`, at the end that carries it.
    let mut ends = [NODES; 3];
    if let Some((v, p)) = *counted {
        let at = [a, b, c]
            .iter()
            .position(|&x| x == v)
            .ok_or_else(|| Refusal::Shape(format!("count over {v}, not a pattern variable")))?;
        ends[at] = nodes.present_foreign(bound(nodes, p)?.0);
    }
    let side = |b_end: Col, far: Col, far_nodes: FP, b_nodes: FP, held: Vec<Filter>| {
        let mut parts = vec![Filter::plane(LIVE), Filter::semijoin(far, far_nodes)];
        if b_nodes != NODES {
            parts.push(Filter::semijoin(b_end, b_nodes));
        }
        parts.extend(held);
        lower(&Query {
            filter: Filter::and(parts),
            agg: Agg::GroupReduce {
                key: GroupAddr::Local(b_end),
                agg: GroupAgg::Count,
            },
        })
        .map_err(|e| Refusal::Shape(format!("quack lowering: {e}")))
    };
    Ok(Compiled {
        program: side(first.to, first.from, ends[0], NODES, arriving)?,
        second: Some(side(second.from, second.to, ends[2], ends[1], leaving)?),
        columns: Vec::new(),
        on: On::TwoHops {
            first: first.edge.rel_type.clone(),
            second: second.edge.rel_type.clone(),
            label: nodes.label.clone(),
        },
        result: ResultShape::Int,
        demand,
    })
}

/// `(a:L)-[:R]->(b:L)`, re-anchored on the edge table.
fn one_hop(
    src_var: &str,
    hop: &Hop<'_>,
    held: Vec<Filter>,
    nodes: &NodeTable,
    agg: &AggItem<'_>,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    let (e, src_col, dst_col, target) = (hop.edge, hop.from, hop.to, hop.to_var);
    let mut parts = vec![
        Filter::plane(LIVE),
        Filter::semijoin(src_col, NODES),
        Filter::semijoin(dst_col, NODES),
    ];
    parts.extend(held);
    let agg = match (demand, agg) {
        // one edge row is one walk: the bag count is exact (#1311)
        (Demand::TerminalCount | Demand::EarlierCount, AggItem::Count(prop)) => {
            if let Some((v, p)) = prop {
                if *v != src_var && *v != target {
                    return Err(Refusal::Shape(format!(
                        "count over {v}, not a pattern variable"
                    )));
                }
                // `p`'s validity plane is resident node state, so reading it
                // through the endpoint is a semijoin, not a second program.
                let (col, _) = bound(nodes, p)?;
                if nodes.validity(col).is_some() {
                    let end = if *v == src_var { src_col } else { dst_col };
                    parts.push(Filter::semijoin(end, nodes.present_foreign(col)));
                }
            }
            Agg::Count
        }
        (Demand::TerminalSet, AggItem::CountDistinctNode(v, p)) if *v == target => {
            distinct_node(v, *p, target, nodes)?;
            if dst_col != e.dst || !e.dst_ordered {
                return Err(Refusal::Layout(format!(
                    "count(DISTINCT {v}) needs {} stored in target-column order",
                    e.rel_type
                )));
            }
            Agg::CountDistinctOrderedU32 { key: dst_col }
        }
        (Demand::EarlierSet, AggItem::CountDistinctNode(v, _)) if *v == src_var => {
            return Err(Refusal::Layout(format!(
                "count(DISTINCT {v}) needs {} stored in source-column order",
                e.rel_type
            )))
        }
        _ => {
            return Err(Refusal::Shape(format!(
                "after a hop, demand {demand:?} with this aggregate is not lowered"
            )))
        }
    };
    finish(
        Query {
            filter: Filter::and(parts),
            agg,
        },
        On::Edges {
            rel_type: e.rel_type.clone(),
            label: nodes.label.clone(),
        },
        ResultShape::Int,
        demand,
    )
}

fn op_name(op: &LogicalOperator) -> &'static str {
    match op {
        LogicalOperator::ScanByLabel { .. } => "ScanByLabel",
        LogicalOperator::Unwind { .. } => "Unwind",
        LogicalOperator::Filter { .. } => "Filter",
        LogicalOperator::Expand { .. } => "Expand",
        LogicalOperator::VariableLengthExpand { .. } => "VariableLengthExpand",
        LogicalOperator::Project { .. } => "Project",
        LogicalOperator::Join { .. } => "Join",
        LogicalOperator::Distinct { .. } => "Distinct",
        LogicalOperator::Sort { .. } => "Sort",
        LogicalOperator::Offset { .. } => "Offset",
        LogicalOperator::Limit { .. } => "Limit",
    }
}

// ---------------------------------------------------------------- execute

/// The borrowed lanes of one table, in [`Col`] order, and its row count.
/// Every row is live (the live plane is all-ones over `n_rows`).
#[derive(Clone, Copy)]
pub struct TableLanes<'a> {
    /// Row count.
    pub n_rows: usize,
    /// Lanes, indexed by `Col`.
    pub lanes: &'a [LaneRef<'a>],
    /// The validity planes of the table's nullable columns, in
    /// [`NodeTable::nullable`] order: bit `r` is set where row `r` has a
    /// value, bits past `n_rows` are clear. Empty for a table without one.
    pub validity: &'a [&'a [u64]],
}

/// Why a compiled query did not run. Nothing is answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RunError {
    /// mask-risc refused the lanes.
    Exec(ExecError),
    /// The tables do not fit the query, or this is not its execute method.
    Tables(&'static str),
    /// The count does not fit an `i64`.
    Overflow,
}

impl From<ExecError> for RunError {
    fn from(e: ExecError) -> Self {
        RunError::Exec(e)
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Exec(e) => write!(f, "{e:?}"),
            RunError::Tables(why) => f.write_str(why),
            RunError::Overflow => f.write_str("the count does not fit an i64"),
        }
    }
}

impl std::error::Error for RunError {}

impl TableLanes<'_> {
    /// Every lane and validity plane of this node table covers exactly its
    /// rows. mask-risc checks that for the table a program runs over, but a
    /// foreign lane or plane may have any length: a row past its end reads as
    /// no match.
    fn check_foreign(&self) -> Result<(), RunError> {
        let live = ones(self.n_rows);
        let fits = |p: &&[u64]| {
            p.len() == live.len() && p.last().is_none_or(|w| w & !live[live.len() - 1] == 0)
        };
        if !self.validity.iter().all(fits) {
            return Err(RunError::Tables("a validity plane of another row count"));
        }
        if self.lanes.iter().any(|l| l.len() != self.n_rows) {
            return Err(RunError::Tables("a lane of another row count"));
        }
        Ok(())
    }
}

impl Compiled {
    /// Execute a one-row query over `on`'s lanes. For an edge program,
    /// `nodes` is the node table its endpoints index (its row count bounds
    /// the semijoins).
    pub fn execute(
        &self,
        on: TableLanes<'_>,
        nodes: Option<TableLanes<'_>>,
    ) -> Result<Answer, RunError> {
        if self.second.is_some() {
            return Err(RunError::Tables("two hops: call execute_two_hops"));
        }
        if self.result == ResultShape::Rows {
            return Err(RunError::Tables("rows: call execute_rows"));
        }
        Ok(
            match (self.result, run(&self.program, on, nodes, Out::None)?) {
                (ResultShape::Int, Value::Count(c)) => Answer::Int(c as i64),
                (ResultShape::Int, Value::SumI64(s)) => Answer::Int(s),
                (ResultShape::OptInt, Value::OptI32(m)) => Answer::OptInt(m.map(i64::from)),
                (shape, v) => unreachable!("{shape:?} program returned {v:?}"),
            },
        )
    }

    /// Execute an [`On::TwoHops`] count over its two edge tables (the same
    /// table twice when both hops share a relationship type) and the node
    /// table they index.
    ///
    /// It allocates two `i64` per node row, 16 bytes, for the two grouped
    /// counts. With no node rows the answer is 0, no program runs, and the
    /// edge tables are not checked.
    pub fn execute_two_hops(
        &self,
        first: TableLanes<'_>,
        second: TableLanes<'_>,
        nodes: TableLanes<'_>,
    ) -> Result<Answer, RunError> {
        let Some(out) = &self.second else {
            return Err(RunError::Tables("not a two-hop query"));
        };
        nodes.check_foreign()?;
        if nodes.n_rows == 0 {
            return Ok(Answer::Int(0));
        }
        let mut arriving = vec![0i64; nodes.n_rows];
        let mut leaving = vec![0i64; nodes.n_rows];
        run(&self.program, first, Some(nodes), Out::I64(&mut arriving))?;
        run(out, second, Some(nodes), Out::I64(&mut leaving))?;
        dot(&arriving, &leaving).map(Answer::Int)
    }

    /// Execute a [`ResultShape::Rows`] query: `out` receives the kept mask,
    /// one bit per row of `on`, and the number of kept rows is returned.
    ///
    /// Nothing else is copied. The answer is read in place: for each set bit
    /// `r` and each of [`Self::columns`], `lanes[col]` at `r`, or `null`
    /// where the column's validity plane is clear at `r`.
    pub fn execute_rows(&self, on: TableLanes<'_>, out: &mut [u64]) -> Result<usize, RunError> {
        if self.result != ResultShape::Rows {
            return Err(RunError::Tables("not a row query"));
        }
        // The program names only what the filter reads, so a column that is
        // merely returned is checked here.
        for c in &self.columns {
            let lane = on.lanes.get(usize::from(c.col.0));
            if !matches!(
                (c.kind, lane),
                (Kind::I32, Some(LaneRef::I32(_))) | (Kind::U32, Some(LaneRef::U32(_)))
            ) {
                return Err(RunError::Tables("a returned column has no such lane"));
            }
            if c.validity.is_some_and(|i| i >= on.validity.len()) {
                return Err(RunError::Tables("a returned column's validity is absent"));
            }
        }
        run(&self.program, on, None, Out::Mask(out))?;
        Ok(out.iter().map(|w| w.count_ones() as usize).sum())
    }
}

/// `Σ in(b)·out(b)`. The sum is at most the product of the two edge counts,
/// which an `i128` holds.
fn dot(arriving: &[i64], leaving: &[i64]) -> Result<i64, RunError> {
    let walks: i128 = arriving
        .iter()
        .zip(leaving)
        .map(|(&i, &o)| i128::from(i) * i128::from(o))
        .sum();
    i64::try_from(walks).map_err(|_| RunError::Overflow)
}

/// Plane 0 is the live plane, plane `1 + i` validity plane `i`; the foreign
/// planes of a hop follow the same rule.
fn run(
    program: &Program,
    on: TableLanes<'_>,
    nodes: Option<TableLanes<'_>>,
    out: Out<'_>,
) -> Result<Value, RunError> {
    if let Some(n) = nodes {
        n.check_foreign()?;
    }
    let live = ones(on.n_rows);
    let node_live = nodes.map(|n| ones(n.n_rows)).unwrap_or_default();
    let masks: Vec<&[u64]> = [&live[..]]
        .into_iter()
        .chain(on.validity.iter().copied())
        .collect();
    let planes = Planes {
        n_rows: on.n_rows,
        masks: &masks,
        lanes: on.lanes,
    };
    let fplanes: Vec<ForeignPlane<'_>> = nodes.map_or_else(Vec::new, |n| {
        [&node_live[..]]
            .into_iter()
            .chain(n.validity.iter().copied())
            .map(|words| ForeignPlane {
                words,
                rows: n.n_rows,
            })
            .collect()
    });
    let foreign = Foreign {
        planes: &fplanes,
        lanes: nodes.map_or(&[], |n| n.lanes),
    };
    let mut scratch = Scratch::for_program(program, on.n_rows)?;
    Ok(execute_into(program, &planes, &foreign, &mut scratch, out)?)
}

fn ones(n: usize) -> Vec<u64> {
    let mut w = vec![u64::MAX; words_for(n)];
    if !n.is_multiple_of(64) {
        if let Some(last) = w.last_mut() {
            *last = (1u64 << (n % 64)) - 1;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_walk_count_past_i64_is_an_overflow() {
        let big = 1i64 << 32;
        assert_eq!(dot(&[big, 3], &[big >> 2, 5]), Ok((1 << 62) + 15));
        assert_eq!(dot(&[big], &[big]), Err(RunError::Overflow));
    }
}
