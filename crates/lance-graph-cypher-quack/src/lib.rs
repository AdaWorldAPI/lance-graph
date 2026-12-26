//! **Experimental.** Cypher → Quack over TABULAR inputs, beside DataFusion,
//! routed nowhere.
//!
//! ```text
//! Cypher text
//!   │ lance_graph_cypher::parser::parse_cypher_query
//!   │ lance_graph_cypher::semantic::SemanticAnalyzer::analyze  ($params substituted)
//!   │ lance_graph_cypher::logical_plan::LogicalPlanner::plan   → bound LogicalOperator
//!   │ demand::classify                                         → which carrier
//!   │ lower_plan                    (this crate)               → quack::bind::Draft  (still names)
//!   │ Draft::bind                                              → quack::Query   (names → Col here, once)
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
//! | `MATCH (a:L)-[:R]->(b:L) RETURN count(*)` | `TerminalCount` | count over the edge rows that join two nodes |
//! | `… RETURN count(b.p) / sum / min / max` of either node | by the node | the same fold over the edge rows |
//! | `… RETURN count(DISTINCT b)` / `count(DISTINCT b.<id>)` | `TerminalSet` | `CountDistinctOrderedU32` over `dst`, only if the edge table is stored in `dst` order |
//! | `(a:L)-[:R1]->(b:L)-[:R2]->(c:L) RETURN count(*)` | `TerminalCount` | one masked sum over one edge table of the number of edges its walks go on by ([`Degree`]) |
//! | `MATCH (n:L) [WHERE p] RETURN n.p1, n.p2, …` | `TerminalSet` | the kept mask over the node table, and where each column lives ([`Compiled::execute_rows`]) |
//!
//! Semantics are WALK, as in DataFusion: one hop counts edge rows, so
//! parallel edges and self-loops each count, and one edge may serve both of
//! two hops. A third hop, variable length and every other shape refuse with
//! the named reason (the gaps are listed on [`Refusal`]).
//!
//! A `WHERE`, or a property map on a node (`(a {age: 50})`), filters any of
//! them. After a hop an `AND` term may be about either node of that hop or
//! about both (`a.age < b.age`), and it is read from the edge's own row.
//!
//! # Presence bit × selection vector
//!
//! A condition is a vector compare over a lane, ANDed with that lane's
//! presence plane. The result is the selection, one bit per row; the
//! aggregate folds under it. It is never a list of positions.
//!
//! A hop is no different. What a query asks of an edge's two nodes lies at
//! the edge's own row:
//! - [`TableLanes::live`]: which edge rows join two nodes;
//! - [`EdgeTable::src_properties`] / [`EdgeTable::dst_properties`]: the lanes
//!   that hold a node's property at each edge, and
//!   [`EdgeTable::nullable`] their presence.
//!
//! No value is ever used as a read position, so no program here gathers, and
//! [`Compiled::execute`] takes one table. Keeping those lanes in step with
//! the node table is their owner's work, outside this crate; a property an
//! edge table does not carry is refused.
//!
//! # Missing properties
//!
//! Cypher's `null` is a cleared bit in a column's validity plane, never a
//! value in the lane. [`NodeTable::nullable`] names the columns that have one
//! and [`TableLanes::validity`] supplies the planes. `WHERE` is then
//! three-valued (Quack's `Filter::sql_where`: `null` is neither `=` nor `<>`),
//! `IS NULL` / `IS NOT NULL` read the plane, and `count(n.p)`, `sum`, `min`
//! and `max` skip the rows where `p` is missing. The same holds of a node's
//! property carried by an edge table ([`EdgeTable::nullable`]).
//!
//! # What this is not
//!
//! Not a second evaluator, binder or filter language: a query becomes a
//! [`Draft`] over one table, the crate is only that table's [`Binder`], and
//! execution is mask-risc's. Not a fallback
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
    execute_into, words_for, ExecError, Foreign, LaneRef, Out, Planes, Program, Scratch, Value,
};
pub use lance_graph_quack::bind::FieldKind;
use lance_graph_quack::bind::{
    table, BindError, Binder, BoundField, Draft, Literal, Op, Predicate, TableId,
};
use lance_graph_quack::{lower, Col, Mask};

pub use demand::{classify, Demand};

// ---------------------------------------------------------------- binding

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
    /// `lanes` slice handed to [`Compiled::execute`]. The kinds are Quack's:
    /// `I32` takes every comparison and `sum`/`min`/`max`, `Code` (a `u32`
    /// identity) and `Bool` (a `u32`, `1` or `0`) take `=` and `<>`.
    pub properties: Vec<(String, Col, FieldKind)>,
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
    /// The properties of an edge's source node that this table carries: at
    /// row `e`, `lanes[col]` is that property of the node `src[e]`. The id
    /// property needs no entry; it is `src` itself.
    pub src_properties: Vec<(String, Col, FieldKind)>,
    /// The same for the target node, `dst[e]`.
    pub dst_properties: Vec<(String, Col, FieldKind)>,
    /// The carried columns whose value may be missing, as in
    /// [`NodeTable::nullable`]. A column is listed exactly when the node
    /// table lists the property it carries.
    pub nullable: Vec<Col>,
    /// How many edges a walk can go on by from this table's rows.
    pub degrees: Vec<Degree>,
}

/// An `i32` lane of an edge table: at row `e`, how many live edges of the
/// table `rel_type` have the node `lane[at]` of row `e` at their end `by`.
///
/// It is what makes a two-hop count one masked sum: a walk is an edge, times
/// the edges it can go on by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Degree {
    /// This table's endpoint column ([`EdgeTable::src`] or `dst`).
    pub at: Col,
    /// The relationship type whose edges are counted.
    pub rel_type: String,
    /// That table's endpoint column.
    pub by: Col,
    /// The lane that holds the count.
    pub lane: Col,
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

    fn labelled(&self, label: &str) -> Result<&NodeTable, Refusal> {
        self.node(label)
            .ok_or_else(|| Refusal::Unbound(format!("label {label}")))
    }

    fn edge(&self, rel: &str) -> Option<&EdgeTable> {
        self.edges
            .iter()
            .find(|e| e.rel_type.eq_ignore_ascii_case(rel))
    }
}

impl NodeTable {
    /// This table's lanes, as a query over `(var:Label)` names them.
    fn scope(&self, var: &str) -> Scope {
        let mut t = Scope::new(&self.label);
        t.add(var, self.properties.iter().cloned(), &self.nullable);
        t
    }

    fn property(&self, name: &str) -> Option<(Col, FieldKind)> {
        self.properties
            .iter()
            .find(|(p, _, _)| p.eq_ignore_ascii_case(name))
            .map(|&(_, c, k)| (c, k))
    }
}

impl EdgeTable {
    /// This table's lanes, as a query over one hop names them: at each edge's
    /// row, what its two nodes hold. A node's id is the endpoint column itself.
    fn scope(&self, node: &NodeTable, ends: [(&str, Col); 2]) -> Scope {
        let mut t = Scope::new(&self.rel_type);
        for (var, at) in ends {
            let carried = if at == self.src {
                &self.src_properties
            } else {
                &self.dst_properties
            };
            let id = (node.id_property.clone(), at, FieldKind::Code);
            let lanes = carried.iter().cloned().chain([id]);
            t.add(var, lanes, &self.nullable);
        }
        t
    }

    /// Each carried property is the node table's, of the same kind, and may
    /// be missing exactly where the node table says so.
    fn check(&self, node: &NodeTable) -> Result<(), Refusal> {
        for (p, col, kind) in self.src_properties.iter().chain(&self.dst_properties) {
            let same = node.property(p).is_some_and(|(c, k)| {
                k == *kind && node.nullable.contains(&c) == self.nullable.contains(col)
            });
            if !same || p.eq_ignore_ascii_case(&node.id_property) {
                return Err(Refusal::InvalidBinding(format!(
                    "{} carries {p} otherwise than {} has it",
                    self.rel_type, node.label
                )));
            }
        }
        Ok(())
    }
}

/// One table, as Quack's binder sees it for one query: the pattern's variables
/// are read from its rows, and `v.p` is a field of it.
///
/// This is all a Cypher query adds to Quack. Conditions, their three-valued
/// logic and the folds are [`Draft`]'s.
struct Scope {
    table: String,
    /// `(variable, property, lane)`
    fields: Vec<(String, String, BoundField)>,
}

/// Plane 0 of every program: the live rows.
const LIVE: Mask = Mask(0);

impl Scope {
    fn new(table: &str) -> Self {
        let (table, fields) = (table.to_string(), Vec::new());
        Scope { table, fields }
    }

    /// `var`'s properties. Entry `i` of `nullable` is the lane whose presence
    /// is plane `1 + i`.
    fn add(
        &mut self,
        var: &str,
        lanes: impl Iterator<Item = (String, Col, FieldKind)>,
        nullable: &[Col],
    ) {
        for (property, col, kind) in lanes {
            let i = nullable.iter().position(|&c| c == col);
            let validity = i
                .and_then(|i| u16::try_from(i).ok())
                .map(|i| Mask(LIVE.0 + 1 + i));
            let lane = BoundField {
                col,
                kind,
                validity,
            };
            self.fields.push((var.to_string(), property, lane));
        }
    }

    /// The field `v.p`, or [`Refusal::Unbound`].
    fn get(&self, name: &str) -> Result<BoundField, Refusal> {
        self.field(TableId(0), name).ok_or_else(|| {
            self.refuse(BindError::UnknownField {
                table: self.table.clone(),
                field: name.to_string(),
            })
        })
    }

    /// Quack's reason, in this crate's vocabulary.
    fn refuse(&self, e: BindError) -> Refusal {
        match e {
            BindError::UnknownField { table, field } => {
                Refusal::Unbound(format!("{field} on a {table} row"))
            }
            BindError::Unordered { field } => Refusal::Gap(format!(
                "ordered compare of {field}, a u32 identity or a boolean"
            )),
            BindError::FieldCompare { field, other } => {
                Refusal::Gap(format!("{field} compared with {other}: not two i32 lanes"))
            }
            BindError::KindMismatch { field } => {
                Refusal::Value(format!("{field} holds another kind of value"))
            }
            BindError::OutOfRange { field } => {
                Refusal::Value(format!("a number out of {field}'s i32 range"))
            }
            BindError::UnknownValue { field, value } => {
                Refusal::Value(format!("{value} is no u32, as {field} is"))
            }
            other => Refusal::Shape(format!("quack binding: {other:?}")),
        }
    }
}

impl Binder for Scope {
    fn table(&self, name: &str) -> Option<TableId> {
        (name == self.table).then_some(TableId(0))
    }
    fn live(&self, _: TableId) -> Mask {
        LIVE
    }
    /// `v.p`: a variable is spelled exactly, a property in any case.
    fn field(&self, _: TableId, name: &str) -> Option<BoundField> {
        let (var, property) = name.split_once('.')?;
        let named =
            |f: &&(String, String, BoundField)| f.0 == var && f.1.eq_ignore_ascii_case(property);
        self.fields.iter().find(named).map(|f| f.2)
    }
    /// A `u32` property's domain is the numbers themselves.
    fn code(&self, _: TableId, _: Col, literal: &str) -> Option<u32> {
        literal.parse().ok()
    }
}

/// How `v.p` is named to [`Scope`].
fn name(p: &PropertyRef) -> String {
    format!("{}.{}", p.variable, p.property)
}

// ---------------------------------------------------------------- refusals

/// Why a query does not lower. Each variant carries the offending construct.
/// A refusal is the answer, not a cue to fall back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// The [`Binding`] cannot form a valid `GraphConfig` (e.g. an empty id
    /// property), names a node table's id property as nullable, or carries a
    /// node property on an edge table otherwise than the node table has it.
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
    /// - an ordered compare on a `u32` property, and one of two properties
    ///   that are not both `i32`;
    /// - three or more hops, and two with a condition on both far ends: how many
    ///   edges a walk goes on by is then not one lane at the edge's row;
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
    pub kind: FieldKind,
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
    /// node table of `label`.
    Edges { rel_type: String, label: String },
}

/// Lowered once; executed any number of times.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// The mask-risc program.
    pub program: Program,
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
            .is_some_and(|(c, _)| n.nullable.contains(&c))
        {
            return Err(Refusal::InvalidBinding(format!(
                "id property {}.{} is nullable",
                n.label, n.id_property
            )));
        }
    }
    for e in &bind.edges {
        if let Some(n) = bind.node(&e.label) {
            e.check(n)?;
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
    if let [first, second] = pattern.hops.as_slice() {
        return two_hops([first, second], &pattern, &agg, demand);
    }
    let (scope, on) = pattern.one_table(bind)?;
    let query = conditions(&scope, &pattern.predicates)?;
    // One row is one node, or one walk over one edge: a fold of the rows is a
    // fold of the bindings.
    let (query, result) = match agg {
        AggItem::Count(None) => (query.count(), ResultShape::Int),
        AggItem::Count(Some(p)) => (query.count_of(&name(p)), ResultShape::Int),
        AggItem::CountDistinctNode(v, p) => {
            (pattern.count_distinct(query, v, p, bind)?, ResultShape::Int)
        }
        AggItem::Sum(p) => (query.sum(&name(p)), ResultShape::Int),
        AggItem::Min(p) => (query.min(&name(p)), ResultShape::OptInt),
        AggItem::Max(p) => (query.max(&name(p)), ResultShape::OptInt),
    };
    finish(query, &scope, on, result, demand)
}

/// The rows of `scope` for which every one of `all` is TRUE.
fn conditions<'e>(
    scope: &Scope,
    all: impl IntoIterator<Item = &'e BooleanExpression>,
) -> Result<Draft, Refusal> {
    all.into_iter()
        .flat_map(demand::terms)
        .try_fold(table(&scope.table), |query, e| {
            Ok(query.where_(condition(e, scope)?))
        })
}

fn finish(
    query: Draft,
    scope: &Scope,
    on: On,
    result: ResultShape,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    let query = query.bind(scope).map_err(|e| scope.refuse(e))?;
    let program = lower(&query).map_err(|e| Refusal::Shape(format!("quack lowering: {e}")))?;
    Ok(Compiled {
        program,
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
    let (scope, on) = pattern.one_table(bind)?;
    let columns = items
        .iter()
        .map(|item| {
            let ValueExpression::Property(p) = &item.expression else {
                unreachable!("rows is called on properties")
            };
            let BoundField {
                col,
                kind,
                validity,
            } = scope.get(&name(p))?;
            Ok(Column {
                name: item.alias.clone().unwrap_or_else(|| name(p)),
                col,
                kind,
                // plane 0 is the live plane
                validity: validity.map(|v| usize::from(v.0 - 1)),
            })
        })
        .collect::<Result<_, _>>()?;
    let query = conditions(&scope, &pattern.predicates)?.rows();
    Ok(Compiled {
        columns,
        ..finish(query, &scope, on, ResultShape::Rows, demand)?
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
    /// `count(*)`, `count(n)` (`None`), `count(n.p)` (`Some(n.p)`): one per
    /// binding, or one per binding whose `p` is not null. An unbound `p` is
    /// refused (it would otherwise answer the row count for a column that
    /// does not exist).
    Count(Option<&'a PropertyRef>),
    /// `count(DISTINCT n)` (`None`) or `count(DISTINCT n.p)` (`Some(p)`).
    /// It counts distinct NODES only when `p` is the label's id property;
    /// any other `p` is refused as a value-`DISTINCT`.
    CountDistinctNode(&'a str, Option<&'a str>),
    Sum(&'a PropertyRef),
    Min(&'a PropertyRef),
    Max(&'a PropertyRef),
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
        ("count", [P(p)], false) => Ok(AggItem::Count(Some(p))),
        ("count", [V(v)], true) if v != "*" => Ok(AggItem::CountDistinctNode(v, None)),
        ("count", [P(p)], true) => Ok(AggItem::CountDistinctNode(&p.variable, Some(&p.property))),
        ("sum", [P(p)], false) => Ok(AggItem::Sum(p)),
        // min/max see only the support, so DISTINCT changes nothing
        ("min", [P(p)], _) => Ok(AggItem::Min(p)),
        ("max", [P(p)], _) => Ok(AggItem::Max(p)),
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

    /// The one table a pattern without a second hop is read from: the label's,
    /// or the edge table of its hop.
    fn one_table(&self, bind: &Binding) -> Result<(Scope, On), Refusal> {
        match self.hops.as_slice() {
            [] => {
                let node = bind.labelled(self.label)?;
                Ok((node.scope(self.start), On::Nodes(node.label.clone())))
            }
            [hop] => {
                indexes(hop.edge, self.label)?;
                Ok((hop.scope(self.start), hop.on()))
            }
            _ => Err(Refusal::Gap(
                "three or more hops: how many walks go on is not a lane".into(),
            )),
        }
    }

    /// `count(DISTINCT v)` or `count(DISTINCT v.<id>)`.
    fn count_distinct(
        &self,
        query: Draft,
        v: &str,
        property: Option<&str>,
        bind: &Binding,
    ) -> Result<Draft, Refusal> {
        let id = &bind.labelled(self.label)?.id_property;
        if let Some(p) = property.filter(|p| !p.eq_ignore_ascii_case(id)) {
            return Err(Refusal::Value(format!(
                "count(DISTINCT {v}.{p}) is a value DISTINCT"
            )));
        }
        // one row per node: a distinct-node count is the row count
        let Some(hop) = self.hops.first() else {
            return Ok(query.count());
        };
        let (column, e) = (if v == hop.to_var { hop.to } else { hop.from }, hop.edge);
        if column != e.dst || !e.dst_ordered {
            return Err(Refusal::Layout(format!(
                "count(DISTINCT {v}) needs {} stored in the order of {v}'s column",
                e.rel_type
            )));
        }
        Ok(query.count_distinct(&format!("{v}.{id}")))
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

/// A `WHERE`, as Quack's: the rows of `t` where it is TRUE, three-valued.
fn condition(e: &BooleanExpression, t: &Scope) -> Result<Predicate, Refusal> {
    use BooleanExpression as B;
    use ValueExpression::{Literal as L, Property as P};
    let compare = |p: &PropertyRef, o: &ComparisonOperator, l: &PropertyValue| {
        Ok(Predicate::cmp(&name(p), op(o), literal(p, l, t)?))
    };
    Ok(match e {
        B::And(a, b) => condition(a, t)?.and(condition(b, t)?),
        B::Or(a, b) => condition(a, t)?.or(condition(b, t)?),
        B::Not(a) => condition(a, t)?.negate(),
        B::IsNull(P(p)) => Predicate::is_null(&name(p)),
        B::IsNotNull(P(p)) => Predicate::is_not_null(&name(p)),
        B::Comparison {
            left,
            operator,
            right,
        } => match (left, right) {
            (P(p), L(l)) => return compare(p, operator, l),
            (L(l), P(p)) => return compare(p, &mirror(operator.clone()), l),
            (P(p), P(q)) => Predicate::cmp_field(&name(p), op(operator), &name(q)),
            _ => {
                return Err(Refusal::Shape(
                    "a comparison that reads no property, or computes one".into(),
                ))
            }
        },
        other => return Err(Refusal::Shape(format!("predicate {other:?}"))),
    })
}

/// A literal, as Quack compares the property `p` with it.
fn literal(p: &PropertyRef, value: &PropertyValue, t: &Scope) -> Result<Literal, Refusal> {
    let kind = t.get(&name(p))?.kind;
    Ok(match value {
        // a `u32` identity is named, and `Scope::code` resolves the name
        PropertyValue::Integer(v) if kind == FieldKind::Code => v.to_string().into(),
        PropertyValue::Integer(v) => (*v).into(),
        PropertyValue::Boolean(b) => (*b).into(),
        other => return Err(Refusal::Value(format!("literal {other:?}"))),
    })
}

fn op(o: &ComparisonOperator) -> Op {
    use ComparisonOperator as C;
    match o {
        C::Equal => Op::Eq,
        C::NotEqual => Op::Ne,
        C::LessThan => Op::Lt,
        C::LessThanOrEqual => Op::Le,
        C::GreaterThan => Op::Gt,
        C::GreaterThanOrEqual => Op::Ge,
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
    node: &'a NodeTable,
    rel_var: Option<&'a str>,
    from: Col,
    to: Col,
    to_var: &'a str,
}

impl Hop<'_> {
    /// The edge table, as a walk from `from_var` names it.
    fn scope(&self, from_var: &str) -> Scope {
        let ends = [(from_var, self.from), (self.to_var, self.to)];
        self.edge.scope(self.node, ends)
    }
    fn on(&self) -> On {
        On::Edges {
            rel_type: self.edge.rel_type.clone(),
            label: self.edge.label.clone(),
        }
    }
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
        node: bind.labelled(&edge.label)?,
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

/// The number of edges a walk goes on by, as [`two_hops`] names it to Quack: a
/// property of no variable, so no query can name it.
const GOES_ON_BY: &str = ".goes_on_by";

/// `count` over `(a)-[:R1]->(b)-[:R2]->(c)`: each edge of one hop, times the
/// number of edges the walk goes on by at `b`. One masked sum over one edge
/// table, whose rows hold that number ([`Degree`]).
///
/// The hop at the other end is only counted, so nothing may be asked of the
/// node there. A condition on `a` sums over `R1`'s rows, one on `c` over
/// `R2`'s, and one on both is refused.
fn two_hops(
    [first, second]: [&Hop<'_>; 2],
    pattern: &Pattern<'_>,
    agg: &AggItem<'_>,
    demand: Demand,
) -> Result<Compiled, Refusal> {
    indexes(first.edge, pattern.label)?;
    indexes(second.edge, &first.edge.label)?;
    if first.rel_var.is_some() && first.rel_var == second.rel_var {
        return Err(Refusal::Shape(
            "one relationship variable on two hops".into(),
        ));
    }
    let AggItem::Count(counted) = *agg else {
        return Err(Refusal::Gap(
            "two hops answer count only, and not count(DISTINCT)".into(),
        ));
    };
    let (a, b, c) = (pattern.start, first.to_var, second.to_var);
    let (from_a, from_b) = (first.scope(a), second.scope(b));
    let predicates = pattern.predicates.iter();
    let mut terms: Vec<_> = predicates.flat_map(demand::terms).cloned().collect();
    if let Some(p) = counted {
        let field = from_a.get(&name(p)).or_else(|_| from_b.get(&name(p)))?;
        if field.validity.is_some() {
            let value = ValueExpression::Property(p.clone());
            terms.push(BooleanExpression::IsNotNull(value));
        }
    }
    let over = |hop: &Hop<'_>, mut scope: Scope, at: Col, other: &Hop<'_>, by: Col| {
        let degree = hop.edge.degrees.iter().find(|d| {
            d.at == at && d.by == by && d.rel_type.eq_ignore_ascii_case(&other.edge.rel_type)
        });
        let degree = degree.ok_or_else(|| {
            Refusal::Unbound(format!(
                "how many {} edges go on from a {} row",
                other.edge.rel_type, hop.edge.rel_type
            ))
        })?;
        let lane = (GOES_ON_BY[1..].to_string(), degree.lane, FieldKind::I32);
        scope.add("", std::iter::once(lane), &[]);
        let query = conditions(&scope, &terms)?.sum(GOES_ON_BY);
        finish(query, &scope, hop.on(), ResultShape::Int, demand)
    };
    // The far node of the hop that is only counted must be free.
    let free = |v: &str| !terms.iter().any(|t| demand::variables(t).contains(&v));
    match (free(c), free(a)) {
        (true, true) => over(first, from_a, first.to, second, second.from)
            .or_else(|why| over(second, from_b, second.from, first, first.to).map_err(|_| why)),
        (true, false) => over(first, from_a, first.to, second, second.from),
        (false, true) => over(second, from_b, second.from, first, first.to),
        (false, false) => Err(Refusal::Gap(
            "two hops with a condition on both ends".into(),
        )),
    }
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
#[derive(Clone, Copy)]
pub struct TableLanes<'a> {
    /// Row count.
    pub n_rows: usize,
    /// Which rows count, one bit each; `None` for every row.
    ///
    /// For an edge table this must be stated: bit `e` is set where `src[e]`
    /// and `dst[e]` both name a node. `None` is refused there, because an
    /// edge that ends nowhere would be counted.
    pub live: Option<&'a [u64]>,
    /// Lanes, indexed by `Col`.
    pub lanes: &'a [LaneRef<'a>],
    /// The validity planes of the table's nullable columns, in
    /// [`NodeTable::nullable`] (or [`EdgeTable::nullable`]) order: bit `r` is set where row `r` has a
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
        }
    }
}

impl std::error::Error for RunError {}

impl TableLanes<'_> {
    /// Every plane covers exactly the rows and names none past them.
    fn check(&self) -> Result<(), RunError> {
        let past = !last_word(self.n_rows);
        let fits =
            |p: &[u64]| p.len() == words_for(self.n_rows) && p.last().is_none_or(|w| w & past == 0);
        if self
            .live
            .into_iter()
            .chain(self.validity.iter().copied())
            .all(fits)
        {
            return Ok(());
        }
        Err(RunError::Tables("a plane of another row count"))
    }
}

impl Compiled {
    /// Execute a one-row query over the lanes of the table [`Self::on`] names.
    pub fn execute(&self, on: TableLanes<'_>) -> Result<Answer, RunError> {
        if self.result == ResultShape::Rows {
            return Err(RunError::Tables("rows: call execute_rows"));
        }
        Ok(match (self.result, self.run(on, Out::None)?) {
            (ResultShape::Int, Value::Count(c)) => Answer::Int(c as i64),
            (ResultShape::Int, Value::SumI64(s)) => Answer::Int(s),
            (ResultShape::OptInt, Value::OptI32(m)) => Answer::OptInt(m.map(i64::from)),
            (shape, v) => unreachable!("{shape:?} program returned {v:?}"),
        })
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
                (FieldKind::I32, Some(LaneRef::I32(_)))
                    | (FieldKind::Code | FieldKind::Bool, Some(LaneRef::U32(_)))
            ) {
                return Err(RunError::Tables("a returned column has no such lane"));
            }
            if c.validity.is_some_and(|i| i >= on.validity.len()) {
                return Err(RunError::Tables("a returned column's validity is absent"));
            }
        }
        self.run(on, Out::Mask(out))?;
        Ok(out.iter().map(|w| w.count_ones() as usize).sum())
    }

    /// Plane 0 is the live plane, plane `1 + i` validity plane `i`. There is
    /// no foreign side: a program reads its own table's rows only.
    fn run(&self, on: TableLanes<'_>, out: Out<'_>) -> Result<Value, RunError> {
        on.check()?;
        let every;
        let live = match (on.live, &self.on) {
            (Some(live), _) => live,
            (None, On::Nodes(_)) => {
                every = ones(on.n_rows);
                &every[..]
            }
            (None, _) => return Err(RunError::Tables("an edge table without its live plane")),
        };
        let masks: Vec<&[u64]> = [live]
            .into_iter()
            .chain(on.validity.iter().copied())
            .collect();
        let planes = Planes {
            n_rows: on.n_rows,
            masks: &masks,
            lanes: on.lanes,
        };
        let foreign = Foreign {
            planes: &[],
            lanes: &[],
        };
        let mut scratch = Scratch::for_program(&self.program, on.n_rows)?;
        Ok(execute_into(
            &self.program,
            &planes,
            &foreign,
            &mut scratch,
            out,
        )?)
    }
}

fn ones(n: usize) -> Vec<u64> {
    let mut w = vec![u64::MAX; words_for(n)];
    if let Some(last) = w.last_mut() {
        *last = last_word(n);
    }
    w
}

/// The bits of `n` rows' last word that name a row.
fn last_word(n: usize) -> u64 {
    match n % 64 {
        0 => u64::MAX,
        rest => (1 << rest) - 1,
    }
}
