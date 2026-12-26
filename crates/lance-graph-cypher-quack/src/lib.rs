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
//! two hops. A hop with a `WHERE`, a third hop, variable length and every
//! other shape refuse with the named reason (the gaps are listed on
//! [`Refusal`]).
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
    lower, Agg, Cmp, Col, Filter, ForeignPlane as FP, GroupAddr, GroupAgg, Mask, Query,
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
    /// - `WHERE` with a hop: ordered compare through an fk (only
    ///   `EqU32Via` exists), and a node-table `Keep` mask fed to the edge
    ///   table's `Semijoin` is the forbidden two-program shape;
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

    match input {
        LogicalOperator::ScanByLabel { .. } | LogicalOperator::Filter { .. } => {
            let (var, label, pred) = single_population(input)?;
            let table = bind
                .node(label)
                .ok_or_else(|| Refusal::Unbound(format!("label {label}")))?;
            let (agg, result, over) = node_agg(&agg, var, table)?;
            finish(
                Query {
                    filter: node_filter(pred, over, var, table)?,
                    agg,
                },
                On::Nodes(table.label.clone()),
                result,
                demand,
            )
        }
        LogicalOperator::Expand { .. } => hops(input, &agg, bind, demand),
        LogicalOperator::VariableLengthExpand { .. } => Err(Refusal::Gap(
            "variable length: a hop chain over a computed frontier".into(),
        )),
        other => Err(Refusal::Shape(format!("{} under RETURN", op_name(other)))),
    }
}

const WHERE_WITH_HOP: &str =
    "WHERE with a hop: ordered compare through an fk / Keep→Semijoin is forbidden";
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
    if matches!(input, LogicalOperator::Expand { .. }) {
        return Err(Refusal::Gap("rows after a hop".into()));
    }
    let (var, label, pred) = single_population(input)?;
    let table = bind
        .node(label)
        .ok_or_else(|| Refusal::Unbound(format!("label {label}")))?;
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
        filter: node_filter(pred, None, var, table)?,
        agg: Agg::Rows,
    };
    let on = On::Nodes(table.label.clone());
    Ok(Compiled {
        columns,
        ..finish(query, on, ResultShape::Rows, demand)?
    })
}

/// The live rows `pred` admits that have a value in `over`, if one is read.
fn node_filter(
    pred: Option<&BooleanExpression>,
    over: Option<Col>,
    var: &str,
    t: &NodeTable,
) -> Result<Filter, Refusal> {
    let mut parts = vec![Filter::plane(LIVE)];
    parts.extend(
        over.filter(|&c| t.validity(c).is_some())
            .map(|c| Filter::is_not_null(t.present(c))),
    );
    if let Some(p) = pred {
        let nullable: Vec<(Col, Mask)> = t.nullable.iter().map(|&c| (c, t.present(c))).collect();
        parts.push(filter(p, var, t)?.sql_where(&nullable));
    }
    Ok(Filter::and(parts))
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

/// `ScanByLabel` with at most one `Filter` above it.
fn single_population(
    op: &LogicalOperator,
) -> Result<(&str, &str, Option<&BooleanExpression>), Refusal> {
    match op {
        LogicalOperator::ScanByLabel {
            variable,
            label,
            properties,
        } => {
            if !properties.is_empty() {
                return Err(Refusal::Shape("inline pattern properties".into()));
            }
            Ok((variable, label, None))
        }
        // The planner puts a WHERE above the hops it filters.
        LogicalOperator::Filter { input, .. }
            if matches!(
                input.as_ref(),
                LogicalOperator::Expand { .. } | LogicalOperator::VariableLengthExpand { .. }
            ) =>
        {
            Err(Refusal::Gap(WHERE_WITH_HOP.into()))
        }
        LogicalOperator::Filter { input, predicate } => match single_population(input)? {
            (v, l, None) => Ok((v, l, Some(predicate))),
            _ => Err(Refusal::Shape("stacked filters".into())),
        },
        other => Err(Refusal::Shape(format!(
            "{} in a single population",
            op_name(other)
        ))),
    }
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
        BooleanExpression::Comparison {
            left,
            operator,
            right,
        } => {
            // property OP literal, or literal OP property (operator mirrored)
            let (p, op, lit) = match (left, right) {
                (ValueExpression::Property(p), ValueExpression::Literal(l)) => {
                    (p, operator.clone(), l)
                }
                (ValueExpression::Literal(l), ValueExpression::Property(p)) => {
                    (p, mirror(operator.clone()), l)
                }
                _ => {
                    return Err(Refusal::Shape(
                        "a comparison that is not property-vs-literal".into(),
                    ))
                }
            };
            let (col, kind) = property(p)?;
            let PropertyValue::Integer(v) = lit else {
                return Err(Refusal::Value(format!("literal {lit:?}")));
            };
            use ComparisonOperator as C;
            match kind {
                Kind::I32 => {
                    let v =
                        i32::try_from(*v).map_err(|_| Refusal::Value(format!("{v} out of i32")))?;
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
                    let v =
                        u32::try_from(*v).map_err(|_| Refusal::Value(format!("{v} out of u32")))?;
                    match op {
                        C::Equal => Filter::cmp(col, Cmp::EqU32(v)),
                        C::NotEqual => Filter::cmp(col, Cmp::NeU32(v)),
                        _ => return Err(Refusal::Gap("ordered compare on a u32 lane".into())),
                    }
                }
            }
        }
        other => return Err(Refusal::Shape(format!("predicate {other:?}"))),
    })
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

/// The outermost hop of `op`, and the plan it starts from.
fn hop<'a>(
    op: &'a LogicalOperator,
    bind: &'a Binding,
) -> Result<(Hop<'a>, &'a LogicalOperator), Refusal> {
    let LogicalOperator::Expand {
        input,
        source_variable: _,
        target_variable,
        target_label,
        relationship_types,
        direction,
        relationship_variable,
        properties,
        target_properties,
    } = op
    else {
        unreachable!("hop is called on an Expand")
    };
    if !properties.is_empty() || !target_properties.is_empty() {
        return Err(Refusal::Shape("inline pattern properties".into()));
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
    let hop = Hop {
        edge,
        rel_var: relationship_variable.as_deref(),
        from,
        to,
        to_var: target_variable,
    };
    Ok((hop, input))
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

/// One hop or two with no filter, re-anchored on the edge tables.
fn hops(
    op: &LogicalOperator,
    agg: &AggItem<'_>,
    bind: &Binding,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    let (last, input) = hop(op, bind)?;
    let (first, input) = match input {
        LogicalOperator::Expand { .. } => {
            let (first, input) = hop(input, bind)?;
            (Some(first), input)
        }
        _ => (None, input),
    };
    let (start, label) = match input {
        LogicalOperator::ScanByLabel {
            variable,
            label,
            properties,
        } if properties.is_empty() => (variable.as_str(), label.as_str()),
        LogicalOperator::ScanByLabel { .. } => {
            return Err(Refusal::Shape("inline pattern properties".into()))
        }
        LogicalOperator::Expand { .. } => {
            return Err(Refusal::Gap(
                "three or more hops: the walk count needs a foreign-value sum".into(),
            ))
        }
        LogicalOperator::VariableLengthExpand { .. } => {
            return Err(Refusal::Gap(
                "variable length: a hop chain over a computed frontier".into(),
            ))
        }
        LogicalOperator::Filter { .. } => return Err(Refusal::Gap(WHERE_WITH_HOP.into())),
        other => return Err(Refusal::Shape(format!("{} under a hop", op_name(other)))),
    };
    indexes(first.as_ref().unwrap_or(&last).edge, label)?;
    let nodes = bind
        .node(&last.edge.label)
        .ok_or_else(|| Refusal::Unbound(format!("label {}", last.edge.label)))?;
    match first {
        None => one_hop(start, &last, nodes, agg, demand),
        Some(first) => two_hops(start, &first, &last, nodes, agg, demand),
    }
}

/// `count` over `(a)-[:R1]->(b)-[:R2]->(c)`: `Σ_b in(b)·out(b)`, where
/// `in(b)` counts `R1`'s edges at `b` and `out(b)` counts `R2`'s.
///
/// Each side is one grouped count over its own edge table, and neither reads
/// the other. An edge whose far end is no node, or lacks the counted
/// property, is filtered out; one whose `b` end is no node has no group.
fn two_hops(
    a: &str,
    first: &Hop<'_>,
    second: &Hop<'_>,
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
    let side = |b_end: Col, far: Col, far_nodes: FP, b_nodes: FP| {
        let mut parts = vec![Filter::plane(LIVE), Filter::semijoin(far, far_nodes)];
        if b_nodes != NODES {
            parts.push(Filter::semijoin(b_end, b_nodes));
        }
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
        program: side(first.to, first.from, ends[0], NODES)?,
        second: Some(side(second.from, second.to, ends[2], ends[1])?),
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
    /// Every validity plane of this node table covers exactly its rows.
    /// mask-risc checks that for the table a program runs over, but accepts
    /// a foreign plane that is too long, which would be another table's.
    fn check_foreign(&self) -> Result<(), RunError> {
        let live = ones(self.n_rows);
        let fits = |p: &&[u64]| {
            p.len() == live.len() && p.last().is_none_or(|w| w & !live[live.len() - 1] == 0)
        };
        if self.validity.iter().all(fits) {
            Ok(())
        } else {
            Err(RunError::Tables("a validity plane of another row count"))
        }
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
        lanes: &[],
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
