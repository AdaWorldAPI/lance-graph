//! The developer world: names and textual literals, bound ONCE into a
//! numeric [`Query`].
//!
//! ```text
//!   table("users").where_eq("smtp", "alice@x.de").count()     ← may hold text
//!          │  bind(&binder)            names → TableId / Col
//!          │                            literals → the field's own numeric id
//!          ▼
//!   Query { filter: and([Plane(live), Cmp(Col(k), EqU32(id))]), agg: Count }
//!          │  lower                     ← no text exists past this line
//!          ▼
//!   Program → mask-risc → ndarray
//! ```
//!
//! **Describe once, resolve once, canonicalize once, execute numeric.** [`Query`] is already
//! the resolved form: every type in it is fixed-width. So there is no
//! separate "resolved query"; binding produces a `Query`, and a `Query` can
//! be lowered and executed any number of times without touching a name, a
//! label or a codebook again. This module is the only part of the crate
//! that holds text (`tests/string_fence.rs`).
//!
//! **Quack is ID-agnostic after binding.** A [`Binder`] is the consumer's
//! resolution membrane: its catalog names tables and fields, and its own
//! codebook turns a textual literal into whatever numeric identity that
//! field uses — a report CAM ordinal (a category whose label can be
//! renamed), an IAM `ValueId` (the exact text) or `KeyId` (its comparison
//! form), a batch-local SAP code. All of them arrive here as a `u32` in an
//! `EqU32`; their meaning, and what survives a rename or a re-observation,
//! stays with the binder that issued them.
//!
//! **Canonicalize once.** The membrane also fixes the physical
//! representation. A `Cmp::EqU32(v)` is a semantic number, not bytes, and
//! carries no byte order; `U32`/`I32`/`U64` lanes hand already-bound numbers
//! to the executor. Byte order exists only where a fixed-width integer is
//! read from or written to raw bytes, and there it is little-endian:
//!
//! - `u8`/`i8` and byte arrays: order-neutral, the sequence is the value
//!   (`Dn128 = [u8; 16]`, `MatchFacet16Strided` pattern/care bytes);
//! - `u16`/`u32`/`u64`/`u128` and signed twins: little-endian;
//! - a byte array's sub-field read as an integer: little-endian;
//! - `Register128`: four little-endian `u32` words.
//!
//! `0x1234_5678` therefore lives on the substrate as `[0x78, 0x56, 0x34,
//! 0x12]` (`tests/canonical_le.rs`, through `EqU32Strided`). This is
//! substrate policy, not application vocabulary: no query, table
//! declaration or `Cmp` names an endianness. Population execution sees no
//! names, no strings, no catalog or label lookup and no ambiguous byte
//! order.
//!
//! The same lifecycle as `lance_graph_contract::hotplug`'s
//! `SlabDeclaration → resolve_for_context → ResolvedReading`: an external
//! description is resolved at one boundary into a stable numeric contract,
//! which is then executed over a population as often as needed.
//!
//! Schema declarations follow the same shape ([`create_table`] →
//! [`ResolvedTable`]); no crate owns a table catalog or storage allocation
//! yet, so [`Registrar`] has no production implementation.

use crate::{Agg, Cmp, Col, Filter, GroupAddr, GroupAgg, Mask, Query};

/// A table, after its name has been resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TableId(pub u32);

/// What literal a bound field compares against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldKind {
    /// A signed integer lane (`I32`).
    I32,
    /// A `U32` lane of numeric identities issued by the binder's codebook.
    /// Textual literals for it are resolved by [`Binder::code`].
    Code,
    /// A `U32` lane of established booleans, `1` true and `0` false. An
    /// absent value is untouched: its validity bit decides it, never its
    /// stored `0`, so it is not an established false.
    Bool,
}

/// A field, after its name has been resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundField {
    /// The lane the executor reads.
    pub col: Col,
    /// What it compares against.
    pub kind: FieldKind,
    /// The field's resident validity plane when it is NULLABLE, `None` when
    /// every live row has a value. NULL is that plane's clear bit; the value
    /// lane's payload there is never read as an answer. The binder owns this
    /// because it owns the schema: a frontend cannot know it, and
    /// [`Draft::bind`] needs it to make the bound `WHERE` three-valued.
    pub validity: Option<Mask>,
}

/// A consumer's resolution membrane: catalog plus codebook. Called only by
/// [`Draft::bind`]; nothing in execution holds or calls it.
pub trait Binder {
    /// A table by name.
    fn table(&self, name: &str) -> Option<TableId>;
    /// The plane every row of the table must pass (its validity plane).
    fn live(&self, table: TableId) -> Mask;
    /// A field of the table by name.
    fn field(&self, table: TableId, name: &str) -> Option<BoundField>;
    /// The numeric identity of a textual literal in a field's domain.
    /// Never mints: a literal the domain has never seen matches nothing and
    /// is reported as [`BindError::UnknownValue`], unless the binder answers
    /// [`Binder::vacant_code`].
    fn code(&self, table: TableId, field: Col, literal: &str) -> Option<u32>;
    /// The code after the last one issued in `field`: no row holds it now,
    /// and every row's code is below it. A binder that names one asks for
    /// SQL's answer to a literal the domain has never seen: the literal binds
    /// to this code, so `=` is FALSE and `<>` is TRUE where the field has a
    /// value, and both are UNKNOWN where it has none. `None` (the default)
    /// keeps such a literal a [`BindError::UnknownValue`].
    ///
    /// The code is only vacant until the domain grows, so the bound query is
    /// tied to the code space like any other coded literal ([`CodeWitness`]).
    fn vacant_code(&self, table: TableId, field: Col) -> Option<u32> {
        let _ = (table, field);
        None
    }
    /// The numeric identities of every value in a field's domain that
    /// `pattern` matches. The binder owns the codebook, so it walks its own
    /// values and asks [`Pattern::matches`]; nothing is minted, and no text
    /// leaves the binder. `None` (the default) means this binder cannot
    /// enumerate that domain, reported as [`BindError::PatternUnsupported`].
    /// An empty list is an answer: the pattern names no member.
    fn codes_matching(&self, table: TableId, field: Col, pattern: &Pattern) -> Option<Vec<u32>> {
        let _ = (table, field, pattern);
        None
    }
}

/// One element of a [`Pattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Piece {
    /// Any run of characters, the empty one included.
    Run,
    /// Exactly one character.
    One,
    /// This character.
    Char(char),
}

/// A text with holes, matched against whole values of a coded field at bind
/// time. It exists only here, in the developer world: binding turns it into
/// the set of numeric identities it covers ([`Binder::codes_matching`]), and
/// the bound [`Query`] holds that set as an ordinary membership filter. No
/// pattern, and no text, reaches `lower` or the executor.
///
/// What a pattern does with a value that is not there is fixed, and differs
/// from `=` on purpose: `field = 'x'` for an `x` the domain has never seen is
/// refused ([`BindError::UnknownValue`]) unless the binder names a
/// [`Binder::vacant_code`], while a pattern that covers no
/// value binds to a filter that keeps no row. A pattern states a shape, not
/// a member, so an empty cover is an answer and not a mistake.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Pattern {
    pieces: Vec<Piece>,
}

impl Pattern {
    /// SQL's `LIKE` spelling: `%` is any run, `_` is one character, `\`
    /// makes the next character literal. Case-sensitive. `None` when the
    /// text ends in an unfinished escape.
    pub fn like(text: &str) -> Option<Pattern> {
        let mut pieces = Vec::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            pieces.push(match c {
                '%' => Piece::Run,
                '_' => Piece::One,
                '\\' => Piece::Char(chars.next()?),
                other => Piece::Char(other),
            });
        }
        Some(Pattern { pieces })
    }

    /// Whether the WHOLE of `value` matches.
    pub fn matches(&self, value: &str) -> bool {
        let text: Vec<char> = value.chars().collect();
        let (mut p, mut t) = (0, 0);
        // The last run seen and how far into `text` it has been stretched.
        let mut run: Option<(usize, usize)> = None;
        while t < text.len() {
            match self.pieces.get(p) {
                Some(Piece::Run) => {
                    run = Some((p, t));
                    p += 1;
                    continue;
                }
                Some(Piece::One) => {}
                Some(Piece::Char(c)) if *c == text[t] => {}
                _ => {
                    let Some((at, from)) = run else {
                        return false;
                    };
                    run = Some((at, from + 1));
                    (p, t) = (at + 1, from + 1);
                    continue;
                }
            }
            p += 1;
            t += 1;
        }
        self.pieces[p..].iter().all(|piece| *piece == Piece::Run)
    }
}

/// A literal as a developer writes it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Literal {
    /// Text, resolved by the field's codebook.
    Text(String),
    /// An integer.
    Int(i64),
    /// A boolean.
    Bool(bool),
}

impl From<bool> for Literal {
    fn from(v: bool) -> Self {
        Literal::Bool(v)
    }
}

impl From<&str> for Literal {
    fn from(s: &str) -> Self {
        Literal::Text(s.to_string())
    }
}
impl From<String> for Literal {
    fn from(s: String) -> Self {
        Literal::Text(s)
    }
}
impl From<i64> for Literal {
    fn from(v: i64) -> Self {
        Literal::Int(v)
    }
}
impl From<i32> for Literal {
    fn from(v: i32) -> Self {
        Literal::Int(i64::from(v))
    }
}

/// A comparison operator a frontend can express on any field kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// `=`
    Eq,
    /// `<>`
    Ne,
    /// `<`, on an integer field.
    Lt,
    /// `<=`, on an integer field.
    Le,
    /// `>`, on an integer field.
    Gt,
    /// `>=`, on an integer field.
    Ge,
    /// `LIKE`, on a coded field: the literal is a [`Pattern::like`] text.
    Like,
}

/// One unbound condition: a test of a field (`field <op> literal`,
/// `field <op> other`, `field IS [NOT] NULL`), or `AND` / `OR` / `NOT` over
/// conditions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Predicate(Node);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Node {
    Test {
        table: Option<String>,
        field: String,
        test: Test,
    },
    All(Vec<Predicate>),
    Any(Vec<Predicate>),
    Not(Box<Predicate>),
}

impl Predicate {
    /// `field <op> value`, on a field of the query's own table.
    pub fn cmp(field: &str, op: Op, value: impl Into<Literal>) -> Self {
        Self::test(field, Test::Value(op, value.into()))
    }
    /// `field <op> other`. See [`Draft::where_fields`].
    pub fn cmp_field(field: &str, op: Op, other: &str) -> Self {
        let (table, other) = (None, other.to_string());
        Self::test(field, Test::Field { op, table, other })
    }
    /// `field IS NULL`. See [`Draft::where_null`].
    pub fn is_null(field: &str) -> Self {
        Self::test(field, Test::Null(true))
    }
    /// `field IS NOT NULL`.
    pub fn is_not_null(field: &str) -> Self {
        Self::test(field, Test::Null(false))
    }
    /// `self AND other`.
    pub fn and(self, other: Predicate) -> Self {
        Predicate(Node::All(vec![self, other]))
    }
    /// `self OR other`.
    pub fn or(self, other: Predicate) -> Self {
        Predicate(Node::Any(vec![self, other]))
    }
    /// Every one of `parts`, in one flat `AND`; `None` without any.
    pub fn all(parts: Vec<Predicate>) -> Option<Self> {
        Self::junction(parts, Node::All)
    }
    /// At least one of `parts`, in one flat `OR` (SQL's `IN`); `None` without
    /// any.
    pub fn any(parts: Vec<Predicate>) -> Option<Self> {
        Self::junction(parts, Node::Any)
    }
    fn junction(mut parts: Vec<Predicate>, of: fn(Vec<Predicate>) -> Node) -> Option<Self> {
        match parts.len() {
            0 | 1 => parts.pop(),
            _ => Some(Predicate(of(parts))),
        }
    }
    /// `NOT self`: UNKNOWN stays UNKNOWN, so a row whose tested field is
    /// NULL is kept by neither a comparison nor its negation.
    pub fn negate(self) -> Self {
        Predicate(Node::Not(Box::new(self)))
    }
    fn test(field: &str, test: Test) -> Self {
        Predicate(Node::Test {
            table: None,
            field: field.to_string(),
            test,
        })
    }
}

/// What a [`Predicate`] asks of one field.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Test {
    /// `<op> literal`.
    Value(Op, Literal),
    /// `<op> other`, a second field of the same table.
    Field {
        op: Op,
        table: Option<String>,
        other: String,
    },
    /// `IS NULL`, or `IS NOT NULL` when `false`.
    Null(bool),
}

/// A typed field descriptor, for a schema written down in code
/// (`const SMTP: FieldRef = FieldRef::new("users", "smtp");`). It holds
/// names only; binding resolves them like any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FieldRef {
    table: &'static str,
    field: &'static str,
}

impl FieldRef {
    /// A field of a table.
    pub const fn new(table: &'static str, field: &'static str) -> Self {
        Self { table, field }
    }
    /// `field = value`.
    pub fn eq(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Eq, value)
    }
    /// `field <> value`.
    pub fn ne(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Ne, value)
    }
    /// `field < value`.
    pub fn lt(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Lt, value)
    }
    /// `field <= value`.
    pub fn le(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Le, value)
    }
    /// `field > value`.
    pub fn gt(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Gt, value)
    }
    /// `field >= value`.
    pub fn ge(self, value: impl Into<Literal>) -> Predicate {
        self.pred(Op::Ge, value)
    }
    /// `field LIKE pattern`, in SQL's spelling ([`Pattern::like`]).
    pub fn like(self, pattern: &str) -> Predicate {
        self.pred(Op::Like, pattern)
    }
    /// `lo <= field AND field <= hi`, both ends included.
    pub fn between(self, lo: impl Into<Literal>, hi: impl Into<Literal>) -> [Predicate; 2] {
        [self.ge(lo), self.le(hi)]
    }
    /// `field <op> other`: two integer fields of one table, row by row. See
    /// [`Draft::where_fields`].
    pub fn cmp_field(self, op: Op, other: FieldRef) -> Predicate {
        self.test(Test::Field {
            op,
            table: Some(other.table.to_string()),
            other: other.field.to_string(),
        })
    }
    /// `field IS NULL`. See [`Draft::where_null`].
    pub fn is_null(self) -> Predicate {
        self.test(Test::Null(true))
    }
    /// `field IS NOT NULL`.
    pub fn is_not_null(self) -> Predicate {
        self.test(Test::Null(false))
    }
    fn pred(self, op: Op, value: impl Into<Literal>) -> Predicate {
        self.test(Test::Value(op, value.into()))
    }
    fn test(self, test: Test) -> Predicate {
        Predicate(Node::Test {
            table: Some(self.table.to_string()),
            field: self.field.to_string(),
            test,
        })
    }
}

/// What the query returns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Want {
    Count,
    Rows,
    /// `GROUP BY <field> COUNT(*)`.
    CountBy(String),
    /// `<fold>(<field>)` over the kept rows where the field has a value.
    Fold(Fold, String),
}

/// A fold of one field, as SQL spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Fold {
    Count,
    CountDistinct,
    Sum,
    Min,
    Max,
}

/// An unbound query over one table. Holds text; [`Draft::bind`] is the only
/// way out of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Draft {
    table: String,
    preds: Vec<Predicate>,
    want: Want,
}

/// Start a query over a table.
pub fn table(name: impl Into<String>) -> Draft {
    Draft {
        table: name.into(),
        preds: Vec::new(),
        want: Want::Rows,
    }
}

/// Why a draft did not bind. Each names the developer-world term that
/// failed, so the error is reported in the developer's vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// No such table.
    UnknownTable(String),
    /// No such field in the table.
    UnknownField {
        /// Table.
        table: String,
        /// Field.
        field: String,
    },
    /// The field's domain has no such value (nothing is minted), and its
    /// binder names no [`Binder::vacant_code`].
    UnknownValue {
        /// Field.
        field: String,
        /// The literal.
        value: String,
    },
    /// A text literal for an integer field, or an integer for a coded one; or
    /// a `sum` / `min` / `max` of a field that holds no integers.
    KindMismatch {
        /// Field.
        field: String,
    },
    /// An integer literal outside the field's lane.
    OutOfRange {
        /// Field.
        field: String,
    },
    /// A typed descriptor of another table used on this one.
    WrongTable {
        /// The query's table.
        query: String,
        /// The descriptor's table.
        field: String,
    },
    /// [`Draft::bind_typed`]: a coded field the binder cannot witness. Fails
    /// closed: a query over a code space nobody vouches for is not admitted.
    Unwitnessed {
        /// Field.
        field: String,
    },
    /// A range comparison on a coded field. Codes are identities issued by
    /// the binder's codebook; their numeric order means nothing.
    Unordered {
        /// Field.
        field: String,
    },
    /// Two fields compared by an operator their lanes have no comparison for.
    /// Only two integer fields compare. Codes of two fields are identities
    /// issued per domain, so equal numbers do not mean equal values.
    FieldCompare {
        /// The left field.
        field: String,
        /// The right field.
        other: String,
    },
    /// [`Draft::count_by`] or [`Draft::count_distinct`]: the key is not a
    /// non-nullable coded field.
    /// An integer lane has no group universe the binder can size, and a
    /// NULL key would be counted into the group of code 0.
    GroupKey {
        /// Field.
        field: String,
    },
    /// A `LIKE` text that is not a pattern (it ends in an unfinished escape).
    BadPattern {
        /// Field.
        field: String,
    },
    /// A pattern on a field whose binder cannot enumerate its domain
    /// ([`Binder::codes_matching`] answered `None`).
    PatternUnsupported {
        /// Field.
        field: String,
    },
    /// [`TypedQuery::admit`]: a code space this query was bound under has
    /// since been renumbered, so its literal codes no longer mean what they
    /// meant at bind time.
    StaleCodeSpace,
}

impl Draft {
    /// `AND field = value`.
    pub fn where_eq(self, field: &str, value: impl Into<Literal>) -> Self {
        self.where_cmp(field, Op::Eq, value)
    }
    /// `AND field <op> value`, for any [`Op`].
    pub fn where_cmp(self, field: &str, op: Op, value: impl Into<Literal>) -> Self {
        self.where_(Predicate::cmp(field, op, value))
    }
    /// `AND field <op> other`: two integer fields of this table, row by row.
    /// UNKNOWN, so not kept, where either is NULL. Any other pair of kinds,
    /// and [`Op::Like`], is refused ([`BindError::FieldCompare`]).
    pub fn where_fields(self, field: &str, op: Op, other: &str) -> Self {
        self.where_(Predicate::cmp_field(field, op, other))
    }
    /// `AND field IS NULL`: the live rows whose validity bit is clear, for a
    /// field of any kind. A field without a validity plane has a value in
    /// every live row, so this keeps none of them.
    pub fn where_null(self, field: &str) -> Self {
        self.where_(Predicate::is_null(field))
    }
    /// `AND field IS NOT NULL`.
    pub fn where_not_null(self, field: &str) -> Self {
        self.where_(Predicate::is_not_null(field))
    }
    /// `AND field LIKE pattern`, in SQL's spelling ([`Pattern::like`]).
    pub fn where_like(self, field: &str, pattern: &str) -> Self {
        self.where_cmp(field, Op::Like, pattern)
    }
    /// `AND lo <= field AND field <= hi`, both ends included.
    pub fn where_between(
        self,
        field: &str,
        lo: impl Into<Literal>,
        hi: impl Into<Literal>,
    ) -> Self {
        self.where_cmp(field, Op::Ge, lo)
            .where_cmp(field, Op::Le, hi)
    }
    /// `AND predicate` (e.g. from a [`FieldRef`]).
    pub fn where_(mut self, p: Predicate) -> Self {
        self.preds.push(p);
        self
    }
    /// Return the number of matching rows.
    pub fn count(mut self) -> Self {
        self.want = Want::Count;
        self
    }
    /// Return the number of matching rows per value of `field`: `GROUP BY
    /// field COUNT(*)`. `field` must be a non-nullable coded field
    /// ([`BindError::GroupKey`] otherwise). The bound query is an
    /// [`Agg::GroupReduce`] count keyed by the field's lane: the caller's
    /// `Out::I64` sink is the group universe, one slot per code, and a code
    /// past it is dropped.
    pub fn count_by(mut self, field: &str) -> Self {
        self.want = Want::CountBy(field.to_string());
        self
    }
    /// Return `COUNT(field)`: the matching rows where `field` has a value.
    pub fn count_of(self, field: &str) -> Self {
        self.fold(Fold::Count, field)
    }
    /// Return `COUNT(DISTINCT field)`, for a non-nullable coded field
    /// ([`BindError::GroupKey`] otherwise) whose lane is stored in
    /// non-decreasing order ([`Agg::CountDistinctOrderedU32`]; the executor
    /// refuses a lane that is not).
    pub fn count_distinct(self, field: &str) -> Self {
        self.fold(Fold::CountDistinct, field)
    }
    /// Return `SUM(field)` of an integer field; `0` over no value.
    pub fn sum(self, field: &str) -> Self {
        self.fold(Fold::Sum, field)
    }
    /// Return `MIN(field)` of an integer field.
    pub fn min(self, field: &str) -> Self {
        self.fold(Fold::Min, field)
    }
    /// Return `MAX(field)` of an integer field.
    pub fn max(self, field: &str) -> Self {
        self.fold(Fold::Max, field)
    }
    fn fold(mut self, fold: Fold, field: &str) -> Self {
        self.want = Want::Fold(fold, field.to_string());
        self
    }
    /// Return the matching rows (the default).
    pub fn rows(mut self) -> Self {
        self.want = Want::Rows;
        self
    }

    /// Resolve every name and literal once and produce the numeric
    /// [`Query`]. Calls the binder once per table, field and textual
    /// literal; the result holds none of them.
    ///
    /// The bound filter is SQL three-valued over every nullable field a
    /// predicate reads ([`BoundField::validity`]): it is passed through
    /// [`Filter::sql_where`], so a NULL row is never kept by `=` or `<>`. A
    /// query over non-nullable fields binds to exactly the filter it bound to
    /// before.
    ///
    /// # Errors
    ///
    /// The first [`BindError`]; nothing is minted or registered on failure.
    pub fn bind(&self, b: &dyn Binder) -> Result<Query, BindError> {
        self.bind_with(b, &mut |_, _, _| {})
    }

    /// [`Draft::bind`], reporting `(table, lane, field name)` of every coded
    /// field it binds a literal against. Calls the binder exactly as `bind`
    /// does.
    fn bind_with(
        &self,
        b: &dyn Binder,
        on_code: &mut dyn FnMut(TableId, Col, &str),
    ) -> Result<Query, BindError> {
        let t = b
            .table(&self.table)
            .ok_or_else(|| BindError::UnknownTable(self.table.clone()))?;
        let mut parts = vec![Filter::plane(b.live(t))];
        let mut nullable = Vec::new();
        let mut vacant = Vec::new();
        for p in &self.preds {
            let bound = self.bind_predicate(b, t, p, &mut nullable, &mut vacant, on_code)?;
            parts.push(if vacant.is_empty() {
                bound
            } else {
                drop_vacant(bound, &vacant)
            });
        }
        let agg = match &self.want {
            Want::Count => Agg::Count,
            Want::Rows => Agg::Rows,
            Want::CountBy(field) => {
                let key = self.field(b, t, field)?;
                if key.kind != FieldKind::Code || key.validity.is_some() {
                    return Err(BindError::GroupKey {
                        field: field.clone(),
                    });
                }
                // The counts are indexed by code, so they mean what the code
                // space meant at bind time.
                on_code(t, key.col, field);
                Agg::GroupReduce {
                    key: GroupAddr::Local(key.col),
                    agg: GroupAgg::Count,
                }
            }
            Want::Fold(fold, name) => {
                let f = self.field(b, t, name)?;
                // a missing value is not folded; the gate stands beside `live`
                parts.splice(1..1, f.validity.map(Filter::is_not_null));
                bind_fold(*fold, f, name)?
            }
        };
        Ok(Query {
            filter: Filter::and(parts).sql_where(&nullable),
            agg,
        })
    }

    /// One condition, not yet three-valued: every nullable field it reads is
    /// added to `nullable`, for [`Filter::sql_where`] over the whole.
    fn bind_predicate(
        &self,
        b: &dyn Binder,
        t: TableId,
        p: &Predicate,
        nullable: &mut Vec<(Col, Mask)>,
        vacant: &mut Vec<(Col, u32)>,
        on_code: &mut dyn FnMut(TableId, Col, &str),
    ) -> Result<Filter, BindError> {
        let (table, name, test) = match &p.0 {
            Node::Test { table, field, test } => (table, field, test),
            Node::Not(inner) => {
                let inner = self.bind_predicate(b, t, inner, nullable, vacant, on_code)?;
                return Ok(Filter::negate(inner));
            }
            Node::All(parts) | Node::Any(parts) => {
                let bound = parts
                    .iter()
                    .map(|p| self.bind_predicate(b, t, p, nullable, vacant, on_code))
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(match &p.0 {
                    Node::All(_) => Filter::and(bound),
                    _ => Filter::or(bound),
                });
            }
        };
        self.own(table)?;
        let f = self.field(b, t, name)?;
        nullable.extend(f.validity.map(|valid| (f.col, valid)));
        Ok(match test {
            Test::Value(op, value) => {
                let leaf = self.bind_value(b, t, name, f, *op, value, vacant)?;
                if f.kind == FieldKind::Code {
                    on_code(t, f.col, name);
                }
                leaf
            }
            Test::Field { op, table, other } => {
                self.own(table)?;
                let g = self.field(b, t, other)?;
                nullable.extend(g.validity.map(|valid| (g.col, valid)));
                bind_fields(f, *op, g).ok_or_else(|| BindError::FieldCompare {
                    field: name.clone(),
                    other: other.clone(),
                })?
            }
            // Known on every row: a plane leaf, which `sql_where` leaves
            // alone. Without a validity plane every live row has a value.
            Test::Null(null) => {
                let valid = f.validity.unwrap_or_else(|| b.live(t));
                if *null {
                    Filter::is_null(valid)
                } else {
                    Filter::is_not_null(valid)
                }
            }
        })
    }

    /// Refuse a descriptor of another table.
    fn own(&self, owner: &Option<String>) -> Result<(), BindError> {
        match owner {
            Some(owner) if owner != &self.table => Err(BindError::WrongTable {
                query: self.table.clone(),
                field: owner.clone(),
            }),
            _ => Ok(()),
        }
    }

    fn field(&self, b: &dyn Binder, t: TableId, name: &str) -> Result<BoundField, BindError> {
        b.field(t, name).ok_or_else(|| BindError::UnknownField {
            table: self.table.clone(),
            field: name.to_string(),
        })
    }

    /// `name <op> value`, where `f` is `name` resolved. A literal bound to a
    /// vacant code is noted in `vacant`.
    #[allow(clippy::too_many_arguments)]
    fn bind_value(
        &self,
        b: &dyn Binder,
        t: TableId,
        name: &str,
        f: BoundField,
        op: Op,
        value: &Literal,
        vacant: &mut Vec<(Col, u32)>,
    ) -> Result<Filter, BindError> {
        let field = || name.to_string();
        let mismatch = || BindError::KindMismatch { field: field() };
        let cmp = match (f.kind, value) {
            (FieldKind::I32, Literal::Int(v)) => {
                let v = i32::try_from(*v).map_err(|_| BindError::OutOfRange { field: field() })?;
                match op {
                    Op::Eq => Cmp::EqI32(v),
                    Op::Ne => Cmp::NeI32(v),
                    Op::Lt => Cmp::LtI32(v),
                    Op::Le => Cmp::LeI32(v),
                    Op::Gt => Cmp::GtI32(v),
                    Op::Ge => Cmp::GeI32(v),
                    Op::Like => return Err(mismatch()),
                }
            }
            (FieldKind::Code, Literal::Text(s)) if op == Op::Like => {
                let pattern =
                    Pattern::like(s).ok_or_else(|| BindError::BadPattern { field: field() })?;
                let codes = b
                    .codes_matching(t, f.col, &pattern)
                    .ok_or_else(|| BindError::PatternUnsupported { field: field() })?;
                // Every row's code is below the vacant one, so a pattern that
                // covers most of them is the shorter list it does not cover.
                if let Some(end) = b.vacant_code(t, f.col) {
                    if codes.len() > end as usize / 2 {
                        let mut covered = codes;
                        covered.sort_unstable();
                        covered.dedup();
                        let mut covered = covered.into_iter().peekable();
                        let mut others: Vec<u32> = (0..end)
                            .filter(|c| covered.next_if_eq(c).is_none())
                            .collect();
                        if others.is_empty() {
                            others.push(end);
                        }
                        let ne = |c| Filter::cmp(f.col, Cmp::NeU32(c));
                        return Ok(Filter::and(others.into_iter().map(ne)));
                    }
                }
                // `x IN ()` has no lowering; a pattern that covers no value
                // keeps no row of the table. On a nullable field it must still
                // read the lane, or `NOT` would keep the rows without a value.
                let no_value = [Cmp::EqU32(0), Cmp::NeU32(0)].map(|c| Filter::cmp(f.col, c));
                return Ok(if codes.is_empty() {
                    match f.validity {
                        Some(_) => Filter::and(no_value),
                        None => Filter::negate(Filter::plane(b.live(t))),
                    }
                } else {
                    Filter::in_u32(f.col, codes)
                });
            }
            (FieldKind::Code, Literal::Text(s)) => {
                // Refused before the codebook is asked: no order to resolve.
                if !matches!(op, Op::Eq | Op::Ne) {
                    return Err(BindError::Unordered { field: field() });
                }
                let id = match b.code(t, f.col, s) {
                    Some(id) => id,
                    None => {
                        let id =
                            b.vacant_code(t, f.col)
                                .ok_or_else(|| BindError::UnknownValue {
                                    field: field(),
                                    value: s.clone(),
                                })?;
                        if !vacant.contains(&(f.col, id)) {
                            vacant.push((f.col, id));
                        }
                        id
                    }
                };
                match op {
                    Op::Ne => Cmp::NeU32(id),
                    _ => Cmp::EqU32(id),
                }
            }
            (FieldKind::Bool, Literal::Bool(v)) => {
                let v = u32::from(*v);
                match op {
                    Op::Eq => Cmp::EqU32(v),
                    Op::Ne => Cmp::NeU32(v),
                    _ => return Err(BindError::Unordered { field: field() }),
                }
            }
            _ => return Err(mismatch()),
        };
        Ok(Filter::cmp(f.col, cmp))
    }
}

/// `filter` without the comparisons against a vacant code that change nothing.
///
/// Where the field has a value, `field = vacant` is FALSE, the identity of
/// `OR`, and `field <> vacant` is TRUE, the identity of `AND`. Where it has
/// none, both are UNKNOWN, and so is every other comparison of that field
/// beside them. So either one is dropped exactly when its own junction still
/// compares the same field: `ip IN ('seen', 'never', 'never too')` is
/// `ip = 'seen'`, for a NULL `ip` and under `NOT` as well. The last one of a
/// field stays, because it alone still says UNKNOWN.
fn drop_vacant(filter: Filter, vacant: &[(Col, u32)]) -> Filter {
    /// The parts of nested junctions of one kind, in order, each simplified.
    fn gather(parts: Vec<Filter>, any: bool, vacant: &[(Col, u32)], out: &mut Vec<Filter>) {
        for p in parts {
            match p {
                Filter::Or(inner) if any => gather(inner, any, vacant, out),
                Filter::And(inner) if !any => gather(inner, any, vacant, out),
                p => out.push(drop_vacant(p, vacant)),
            }
        }
    }
    let (parts, any) = match filter {
        Filter::Or(parts) => (parts, true),
        Filter::And(parts) => (parts, false),
        Filter::Not(inner) => return Filter::negate(drop_vacant(*inner, vacant)),
        leaf => return leaf,
    };
    let mut kept = Vec::with_capacity(parts.len());
    gather(parts, any, vacant, &mut kept);
    for &(col, code) in vacant {
        let idle = Filter::cmp(
            col,
            if any {
                Cmp::EqU32(code)
            } else {
                Cmp::NeU32(code)
            },
        );
        let mut spoken = kept
            .iter()
            .any(|p| matches!(p, Filter::Cmp(c, _) if *c == col) && *p != idle);
        kept.retain(|p| *p != idle || !std::mem::replace(&mut spoken, true));
    }
    match kept.len() {
        1 => kept.swap_remove(0),
        _ if any => Filter::or(kept),
        _ => Filter::and(kept),
    }
}

/// `f <op> g`, for the pairs the lanes have a comparison for.
fn bind_fields(f: BoundField, op: Op, g: BoundField) -> Option<Filter> {
    if (f.kind, g.kind) != (FieldKind::I32, FieldKind::I32) {
        return None;
    }
    let (a, b) = (f.col, g.col);
    Some(match op {
        Op::Eq => Filter::eq_lanes(a, b),
        Op::Ne => Filter::ne_lanes(a, b),
        Op::Lt => Filter::lt_lanes(a, b),
        Op::Le => Filter::le_lanes(a, b),
        Op::Gt => Filter::gt_lanes(a, b),
        Op::Ge => Filter::ge_lanes(a, b),
        Op::Like => return None,
    })
}

/// `fold` of the field `name`, resolved to `f`.
fn bind_fold(fold: Fold, f: BoundField, name: &str) -> Result<Agg, BindError> {
    let field = || name.to_string();
    Ok(match (fold, f.kind) {
        (Fold::Count, _) => Agg::Count,
        (Fold::CountDistinct, FieldKind::Code) if f.validity.is_none() => {
            Agg::CountDistinctOrderedU32 { key: f.col }
        }
        (Fold::CountDistinct, _) => return Err(BindError::GroupKey { field: field() }),
        (Fold::Sum, FieldKind::I32) => Agg::SumI32(f.col),
        (Fold::Min, FieldKind::I32) => Agg::MinI32(f.col),
        (Fold::Max, FieldKind::I32) => Agg::MaxI32(f.col),
        _ => return Err(BindError::KindMismatch { field: field() }),
    })
}

// ---- code-space admission --------------------------------------------------

/// A binder that owns code spaces and can vouch that they have not been
/// renumbered. Quack never interprets the witness: it only holds it from
/// [`Draft::bind_typed`] to [`TypedQuery::admit`] and hands it back. A
/// binder backed by a versioned store hands out that store's frame; one
/// without a store hands out whatever owner-local generation it keeps.
pub trait CodeWitness {
    /// What the owner holds to recognise the code space it bound under.
    type Witness: Clone;
    /// The witness of the code space of the coded field `col` of `table`
    /// now, or `None` if the owner cannot vouch for it.
    fn code_witness(&self, table: TableId, col: Col) -> Option<Self::Witness>;
    /// `Ok` iff the code space of `col` is still the one `held` witnessed.
    ///
    /// # Errors
    ///
    /// [`BindError::StaleCodeSpace`] if it has been renumbered since.
    fn admit_code(&self, table: TableId, col: Col, held: &Self::Witness) -> Result<(), BindError>;
}

/// A bound [`Query`] together with the witness of every code space its
/// literals were resolved in. The query is reachable only through
/// [`TypedQuery::admit`], which re-checks each witness against the owner.
#[derive(Debug, Clone)]
pub struct TypedQuery<W> {
    query: Query,
    held: Vec<(TableId, Col, W)>,
}

impl Draft {
    /// [`Draft::bind`], plus a witness for every coded field the draft
    /// compares. The bound query is identical to `bind`'s.
    ///
    /// # Errors
    ///
    /// Any error of `bind`, and [`BindError::Unwitnessed`] for a coded field
    /// whose owner returns no witness.
    ///
    /// Witnesses are read after the literals are resolved. A binder that can
    /// renumber a dictionary while this call runs must make `code` and
    /// `code_witness` agree on one generation.
    pub fn bind_typed<B: Binder + CodeWitness>(
        &self,
        b: &B,
    ) -> Result<TypedQuery<B::Witness>, BindError> {
        let mut fields: Vec<(TableId, Col, String)> = Vec::new();
        let query = self.bind_with(b, &mut |t, c, name| {
            if !fields.iter().any(|(t2, c2, _)| *t2 == t && *c2 == c) {
                fields.push((t, c, name.to_string()));
            }
        })?;
        let mut held = Vec::with_capacity(fields.len());
        for (t, c, field) in fields {
            let w = b
                .code_witness(t, c)
                .ok_or(BindError::Unwitnessed { field })?;
            held.push((t, c, w));
        }
        Ok(TypedQuery { query, held })
    }
}

impl<W> TypedQuery<W> {
    /// The query, iff every code space it was bound under is unchanged.
    ///
    /// # Errors
    ///
    /// [`BindError::StaleCodeSpace`] if the owner no longer vouches for any
    /// one of them.
    pub fn admit<B: Binder + CodeWitness<Witness = W>>(&self, b: &B) -> Result<&Query, BindError> {
        for (t, c, w) in &self.held {
            b.admit_code(*t, *c, w)
                .map_err(|_| BindError::StaleCodeSpace)?;
        }
        Ok(&self.query)
    }
}

// ---- schema: the same lifecycle for declarations ---------------------------

/// An unbound table declaration: `CREATE TABLE <name> WIDTH <bytes>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TableDeclaration {
    name: String,
    width: u32,
}

/// `CREATE TABLE name`; set the row width with [`TableDeclaration::width`].
pub fn create_table(name: impl Into<String>) -> TableDeclaration {
    TableDeclaration {
        name: name.into(),
        width: 0,
    }
}

/// A table after registration: the name is gone, only the id and the
/// physical declaration remain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResolvedTable {
    /// The table's id; every later query and write addresses this.
    pub id: TableId,
    /// Declared row width in bytes.
    pub width: u32,
}

/// Why a declaration did not register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegisterError {
    /// No width, or zero.
    NoWidth(String),
    /// The name is taken.
    Exists(String),
    /// The owner refused the physical declaration (e.g. an unsupported width).
    Refused {
        /// Table.
        table: String,
        /// Width asked for.
        width: u32,
    },
}

/// The owner of a table catalog and its physical allocation. No crate owns
/// that today; this trait names the seam, and only tests implement it.
pub trait Registrar {
    /// Register a new table, minting its id, or refuse.
    ///
    /// # Errors
    ///
    /// [`RegisterError::Exists`] or [`RegisterError::Refused`].
    fn register(&mut self, name: &str, width: u32) -> Result<TableId, RegisterError>;
}

impl TableDeclaration {
    /// `WIDTH bytes`.
    pub fn width(mut self, bytes: u32) -> Self {
        self.width = bytes;
        self
    }
    /// Register once; the result carries no name.
    ///
    /// # Errors
    ///
    /// [`RegisterError::NoWidth`], or whatever the registrar refuses.
    pub fn register(&self, r: &mut dyn Registrar) -> Result<ResolvedTable, RegisterError> {
        if self.width == 0 {
            return Err(RegisterError::NoWidth(self.name.clone()));
        }
        Ok(ResolvedTable {
            id: r.register(&self.name, self.width)?,
            width: self.width,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower;
    use lance_graph_mask_risc::{
        execute_into, materialize_rows, words_for, Foreign, LaneRef, Out, Planes, Scratch, Value,
    };
    use std::cell::Cell;

    /// FAILS IF: a list of predicates loses one, its order or its junction, or
    /// one alone is wrapped.
    #[test]
    fn a_list_of_predicates_is_one_flat_junction() {
        let p = |n: i64| Predicate::cmp("a", Op::Eq, n);
        assert_eq!(Predicate::all(vec![]), None);
        assert_eq!(Predicate::any(vec![]), None);
        assert_eq!(Predicate::all(vec![p(1)]), Some(p(1)));
        assert_eq!(Predicate::any(vec![p(1)]), Some(p(1)));
        assert_eq!(Predicate::all(vec![p(1), p(2)]), Some(p(1).and(p(2))));
        assert_eq!(Predicate::any(vec![p(1), p(2)]), Some(p(1).or(p(2))));
        let three = Predicate(Node::Any(vec![p(1), p(2), p(3)]));
        assert_eq!(Predicate::any(vec![p(1), p(2), p(3)]), Some(three));
    }

    /// FAILS IF: a dropped comparison changes any truth value, for a NULL
    /// field or under NOT, or one that alone says UNKNOWN is dropped.
    #[test]
    fn dropping_vacant_comparisons_keeps_every_truth_value() {
        const VACANT: u32 = 3;
        type Row = [Option<u32>; 2];
        // Kleene: None is UNKNOWN.
        fn truth(f: &Filter, row: &Row) -> Option<bool> {
            let all = |parts: &[Filter], end: bool| {
                let seen: Vec<_> = parts.iter().map(|p| truth(p, row)).collect();
                if seen.contains(&Some(end)) {
                    Some(end)
                } else if seen.contains(&None) {
                    None
                } else {
                    Some(!end)
                }
            };
            match f {
                Filter::Cmp(c, Cmp::EqU32(v)) => row[usize::from(c.0)].map(|x| x == *v),
                Filter::Cmp(c, Cmp::NeU32(v)) => row[usize::from(c.0)].map(|x| x != *v),
                Filter::And(p) => all(p, false),
                Filter::Or(p) => all(p, true),
                Filter::Not(p) => truth(p, row).map(|b| !b),
                other => unreachable!("{other:?}"),
            }
        }
        fn random(seed: &mut u64, depth: u32) -> Filter {
            let mut below = |n: u64| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *seed % n
            };
            let kind = if depth == 0 { 0 } else { below(5) };
            let parts = 1 + below(3);
            let (col, v) = (Col(below(2) as u16), 1 + below(3) as u32);
            match kind {
                0 if below(2) == 0 => Filter::cmp(col, Cmp::EqU32(v)),
                0 => Filter::cmp(col, Cmp::NeU32(v)),
                1 | 2 => Filter::or((0..parts).map(|_| random(seed, depth - 1))),
                3 => Filter::and((0..parts).map(|_| random(seed, depth - 1))),
                _ => Filter::negate(random(seed, depth - 1)),
            }
        }
        let vacant = [(Col(0), VACANT), (Col(1), VACANT)];
        let (mut seed, mut shorter) = (7, 0);
        for _ in 0..5_000 {
            let f = random(&mut seed, 4);
            let g = drop_vacant(f.clone(), &vacant);
            shorter += usize::from(format!("{g:?}").len() < format!("{f:?}").len());
            for a in [None, Some(1), Some(2)] {
                for b in [None, Some(1), Some(2)] {
                    assert_eq!(truth(&f, &[a, b]), truth(&g, &[a, b]), "{f:?} -> {g:?}");
                }
            }
        }
        assert!(shorter > 1_000, "anti-vacuity: {shorter}");

        let eq = |c, v| Filter::cmp(Col(c), Cmp::EqU32(v));
        let ne = |c, v| Filter::cmp(Col(c), Cmp::NeU32(v));
        let slim = |f| drop_vacant(f, &vacant);
        // `x IN ('seen', 'never', 'never too')`, as nested `OR`s.
        let list = Filter::or([Filter::or([eq(0, VACANT), eq(0, 1)]), eq(0, VACANT)]);
        assert_eq!(slim(list), eq(0, 1));
        assert_eq!(slim(Filter::and([ne(0, VACANT), ne(0, 1)])), ne(0, 1));
        // The last one stays: it alone is UNKNOWN for a NULL.
        assert_eq!(
            slim(Filter::or([eq(0, VACANT), eq(0, VACANT)])),
            eq(0, VACANT)
        );
        let two = Filter::or([eq(0, VACANT), eq(1, 1)]);
        assert_eq!(slim(two.clone()), two);
    }

    /// A users table: plane 0 = live rows, lane 0 = smtp key (coded),
    /// lane 1 = age (i32). Every binder call is counted.
    struct Users {
        smtp: Vec<&'static str>,
        calls: Cell<u32>,
    }
    impl Users {
        fn new() -> Self {
            Self {
                smtp: vec!["alice@x.de", "bob@x.de", "carol@x.de"],
                calls: Cell::new(0),
            }
        }
        fn tick(&self) {
            self.calls.set(self.calls.get() + 1);
        }
    }
    impl Binder for Users {
        fn table(&self, name: &str) -> Option<TableId> {
            self.tick();
            (name == "users").then_some(TableId(7))
        }
        fn live(&self, _: TableId) -> Mask {
            self.tick();
            Mask(0)
        }
        fn field(&self, _: TableId, name: &str) -> Option<BoundField> {
            self.tick();
            match name {
                "smtp" => Some(BoundField {
                    col: Col(0),
                    kind: FieldKind::Code,
                    validity: None,
                }),
                "age" => Some(BoundField {
                    col: Col(1),
                    kind: FieldKind::I32,
                    validity: None,
                }),
                "nsmtp" => Some(BoundField {
                    col: Col(0),
                    kind: FieldKind::Code,
                    validity: Some(Mask(1)),
                }),
                // The same lane, declared nullable: plane 1 is its validity.
                "nage" => Some(BoundField {
                    col: Col(1),
                    kind: FieldKind::I32,
                    validity: Some(Mask(1)),
                }),
                _ => None,
            }
        }
        fn code(&self, _: TableId, _: Col, literal: &str) -> Option<u32> {
            self.tick();
            self.smtp
                .iter()
                .position(|s| *s == literal.to_ascii_lowercase())
                .map(|i| i as u32)
        }
        fn codes_matching(&self, _: TableId, _: Col, pattern: &Pattern) -> Option<Vec<u32>> {
            self.tick();
            Some(
                (0u32..)
                    .zip(&self.smtp)
                    .filter(|(_, s)| pattern.matches(s))
                    .map(|(code, _)| code)
                    .collect(),
            )
        }
    }

    /// 200 rows: smtp code = i % 3, age = 20 + i % 50, row 13 not live.
    /// Plane 1 is `nage`'s validity: rows `i % 7 == 0` are NULL there, and
    /// keep their age payload (so row 63 is NULL with payload 33).
    fn run(q: &Query) -> (Value, Vec<usize>) {
        let n = 200;
        let codes: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
        let ages: Vec<i32> = (0..n).map(|i| 20 + (i % 50) as i32).collect();
        let mut live = vec![u64::MAX; words_for(n)];
        live[3] &= (1u64 << (n % 64)) - 1;
        live[0] &= !(1 << 13);
        let mut valid = vec![0u64; words_for(n)];
        for i in (0..n).filter(|i| !i.is_multiple_of(7)) {
            valid[i / 64] |= 1 << (i % 64);
        }
        let lanes = [LaneRef::U32(&codes), LaneRef::I32(&ages)];
        let masks: [&[u64]; 2] = [&live, &valid];
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let p = lower(q).unwrap();
        let mut scratch = Scratch::for_program(&p, n).unwrap();
        let mut bits = vec![0u64; words_for(n)];
        let out = if q.agg == Agg::Rows {
            Out::Mask(&mut bits)
        } else {
            Out::None
        };
        let v = execute_into(&p, &planes, &Foreign::NONE, &mut scratch, out).unwrap();
        (v, materialize_rows(&bits, n))
    }

    /// Rows of [`run`]'s table a pattern keeps, counted without the binder:
    /// row `i` holds `smtp[i % 3]` and row 13 is not live.
    fn like_oracle(smtp: &[&str], keep: impl Fn(&str) -> bool) -> usize {
        (0..200).filter(|&i| i != 13 && keep(smtp[i % 3])).count()
    }

    /// FAILS IF: a pattern binds to another set of identities than the
    /// values it matches, or the bound query holds anything but a membership
    /// filter over those identities.
    #[test]
    fn a_pattern_binds_to_the_identities_it_covers() {
        let users = Users::new();
        type Case = (&'static str, fn(&str) -> bool);
        let cases: [Case; 5] = [
            ("alice%", |s| s.starts_with("alice")),
            ("%@x.de", |s| s.ends_with("@x.de")),
            ("_ob@x.de", |s| s == "bob@x.de"),
            ("%o%", |s| s.contains('o')),
            ("carol@x.de", |s| s == "carol@x.de"),
        ];
        let mut counts = Vec::new();
        for (pattern, keep) in cases {
            let q = table("users")
                .where_like("smtp", pattern)
                .count()
                .bind(&users)
                .unwrap();
            let (v, _) = run(&q);
            let want = like_oracle(&users.smtp, keep);
            assert_eq!(v, Value::Count(want), "{pattern}");
            counts.push(want);
        }
        // Anti-vacuity: the patterns keep different numbers of rows, none of
        // them every row but the one that should.
        assert_eq!(counts, [67, 199, 66, 132, 66]);

        // The bound query is the membership filter an expert writes.
        let by_pattern = table("users")
            .where_like("smtp", "%o%")
            .count()
            .bind(&users)
            .unwrap();
        let by_hand = Query {
            filter: Filter::and([Filter::plane(Mask(0)), Filter::in_u32(Col(0), [1, 2])]),
            agg: Agg::Count,
        };
        assert_eq!(by_pattern, by_hand);
    }

    /// FAILS IF: a pattern that covers no value is refused, or keeps a row.
    /// The twin: `=` on a value the domain has never seen IS refused.
    #[test]
    fn a_pattern_that_covers_nothing_keeps_no_row_and_equality_is_refused() {
        let users = Users::new();
        let q = table("users")
            .where_like("smtp", "dave%")
            .count()
            .bind(&users)
            .unwrap();
        assert_eq!(run(&q).0, Value::Count(0));
        let rows = table("users")
            .where_like("smtp", "dave%")
            .rows()
            .bind(&users)
            .unwrap();
        assert!(run(&rows).1.is_empty());
        assert_eq!(
            table("users")
                .where_eq("smtp", "dave@x.de")
                .count()
                .bind(&users),
            Err(BindError::UnknownValue {
                field: "smtp".into(),
                value: "dave@x.de".into(),
            })
        );
    }

    /// FAILS IF: under a binder that names a vacant code, a value the domain
    /// has never seen or a pattern that covers most of it answers other than
    /// SQL, for a NULL and under NOT too, or keeps a comparison it can drop.
    #[test]
    fn a_vacant_code_answers_unseen_values_and_broad_patterns() {
        struct Named(Users);
        impl Binder for Named {
            fn table(&self, name: &str) -> Option<TableId> {
                self.0.table(name)
            }
            fn live(&self, t: TableId) -> Mask {
                self.0.live(t)
            }
            fn field(&self, t: TableId, name: &str) -> Option<BoundField> {
                self.0.field(t, name)
            }
            fn code(&self, t: TableId, c: Col, literal: &str) -> Option<u32> {
                self.0.code(t, c, literal)
            }
            fn codes_matching(&self, t: TableId, c: Col, p: &Pattern) -> Option<Vec<u32>> {
                self.0.codes_matching(t, c, p)
            }
            fn vacant_code(&self, _: TableId, _: Col) -> Option<u32> {
                Some(self.0.smtp.len() as u32)
            }
        }
        let users = Named(Users::new());
        type Case = (fn(&str) -> Predicate, fn(&str) -> bool, Filter);
        let eq = |c| Filter::cmp(Col(0), Cmp::EqU32(c));
        let ne = |c| Filter::cmp(Col(0), Cmp::NeU32(c));
        let cases: [Case; 6] = [
            (|f| Predicate::cmp(f, Op::Eq, "dave"), |_| false, eq(3)),
            (|f| Predicate::cmp(f, Op::Ne, "dave"), |_| true, ne(3)),
            (
                |f| {
                    let is = |v| Predicate::cmp(f, Op::Eq, v);
                    is("dave").or(is("bob@x.de")).or(is("erin"))
                },
                |s| s == "bob@x.de",
                eq(1),
            ),
            // Every value is covered: only a missing one is not.
            (
                |f| Predicate::cmp(f, Op::Like, "%"),
                |_| true,
                Filter::and([ne(3)]),
            ),
            // Two of three: the one that is not covered.
            (
                |f| Predicate::cmp(f, Op::Like, "%o%"),
                |s| s.contains('o'),
                Filter::and([ne(0)]),
            ),
            // One of three stays the shorter list.
            (
                |f| Predicate::cmp(f, Op::Like, "alice%"),
                |s| s.starts_with("alice"),
                Filter::in_u32(Col(0), [0]),
            ),
        ];
        for (i, (predicate, keep, leaf)) in cases.into_iter().enumerate() {
            let q = table("users")
                .where_(predicate("smtp"))
                .bind(&users)
                .unwrap();
            let want = Filter::and([Filter::plane(Mask(0)), leaf]);
            assert_eq!(q.filter, want, "case {i}");
            for (field, nullable) in [("smtp", false), ("nsmtp", true)] {
                for negated in [false, true] {
                    let p = predicate(field);
                    let p = if negated { p.negate() } else { p };
                    let q = table("users").where_(p).bind(&users).unwrap();
                    let want: Vec<usize> = (0..200usize)
                        .filter(|&r| r != 13 && !(nullable && r.is_multiple_of(7)))
                        .filter(|&r| keep(users.0.smtp[r % 3]) != negated)
                        .collect();
                    assert_eq!(run(&q).1, want, "case {i}, {field}, NOT {negated}");
                }
            }
        }
    }

    /// FAILS IF: `LIKE` semantics drift from SQL's: `%` any run, `_` exactly
    /// one character, `\` escapes, whole value, case-sensitive.
    #[test]
    fn like_matches_as_sql_does() {
        let m = |p: &str, v: &str| Pattern::like(p).unwrap().matches(v);
        for (pattern, value, want) in [
            ("a.%", "a.b", true),
            ("a.%", "a.", true),
            ("a.%", "a", false),
            ("a.%", "ab.c", false),
            ("a_", "ab", true),
            ("a_", "a", false),
            ("a_", "abc", false),
            ("%", "", true),
            ("", "", true),
            ("", "a", false),
            ("%a%b%", "xaxbx", true),
            ("%a%b%", "xbxax", false),
            ("a%a", "aba", true),
            ("a%a", "a", false),
            ("A%", "abc", false),
            ("50\\%", "50%", true),
            ("50\\%", "500", false),
            ("a\\_b", "a_b", true),
            ("a\\_b", "axb", false),
            ("%é", "café", true),
            ("_", "é", true),
        ] {
            assert_eq!(m(pattern, value), want, "{pattern:?} against {value:?}");
        }
        assert_eq!(Pattern::like("abc\\"), None, "an unfinished escape");
    }

    /// FAILS IF: a pattern is accepted where it cannot be resolved.
    #[test]
    fn a_pattern_is_refused_where_it_cannot_be_resolved() {
        let users = Users::new();
        let field = || "smtp".to_string();
        assert_eq!(
            table("users")
                .where_like("smtp", "x\\")
                .count()
                .bind(&users),
            Err(BindError::BadPattern { field: field() })
        );
        assert_eq!(
            table("users").where_like("age", "2%").count().bind(&users),
            Err(BindError::KindMismatch {
                field: "age".into()
            })
        );
        // A binder that cannot enumerate its domain: the default.
        struct Blind(Users);
        impl Binder for Blind {
            fn table(&self, name: &str) -> Option<TableId> {
                self.0.table(name)
            }
            fn live(&self, t: TableId) -> Mask {
                self.0.live(t)
            }
            fn field(&self, t: TableId, name: &str) -> Option<BoundField> {
                self.0.field(t, name)
            }
            fn code(&self, t: TableId, c: Col, literal: &str) -> Option<u32> {
                self.0.code(t, c, literal)
            }
        }
        let blind = Blind(Users::new());
        assert_eq!(
            table("users").where_like("smtp", "a%").count().bind(&blind),
            Err(BindError::PatternUnsupported { field: field() })
        );
        // The twin: the same binder still binds an equality.
        assert!(table("users")
            .where_eq("smtp", "bob@x.de")
            .count()
            .bind(&blind)
            .is_ok());
    }

    #[test]
    fn a_text_literal_binds_once_to_the_query_an_expert_writes() {
        let users = Users::new();
        let draft = table("users").where_eq("smtp", "Alice@X.de").count();
        let bound = draft.bind(&users).unwrap();
        // table + live + field + code: one call each, no more.
        assert_eq!(users.calls.get(), 4);
        let expert = Query {
            filter: Filter::and([Filter::plane(Mask(0)), Filter::cmp(Col(0), Cmp::EqU32(0))]),
            agg: Agg::Count,
        };
        assert_eq!(bound, expert);
        assert_eq!(lower(&bound).unwrap(), lower(&expert).unwrap());
        // Execute twice: the binder is not reachable from here, and the
        // counter proves it was not called.
        let first = run(&bound).0;
        let second = run(&bound).0;
        assert_eq!(first, second);
        // Rows with code 0 are i % 3 == 0: 67 of 200, minus none (row 13 is
        // code 1, the dead row is not one of them).
        assert_eq!(first, Value::Count(67));
        assert_eq!(users.calls.get(), 4);
    }

    #[test]
    fn a_typed_descriptor_binds_to_the_same_query() {
        const SMTP: FieldRef = FieldRef::new("users", "smtp");
        const AGE: FieldRef = FieldRef::new("users", "age");
        let users = Users::new();
        let by_name = table("users")
            .where_eq("smtp", "carol@x.de")
            .where_eq("age", 21)
            .rows()
            .bind(&users)
            .unwrap();
        let typed = table("users")
            .where_(SMTP.eq("carol@x.de"))
            .where_(AGE.eq(21))
            .bind(&users)
            .unwrap();
        assert_eq!(by_name, typed);
        // smtp code 2 ⇔ i % 3 == 2; age 21 ⇔ i % 50 == 1. i ≡ 101 (mod 150).
        assert_eq!(run(&typed).1, vec![101]);
        // The dead row is excluded by the bound live plane.
        let row13 = table("users")
            .where_eq("age", 33)
            .rows()
            .bind(&users)
            .unwrap();
        assert_eq!(run(&row13).1, vec![63, 113, 163]);
    }

    /// FAILS IF: a typed comparison is spelled as another one (`<` as `<=`
    /// or `>`), or `LIKE` / `IS NOT NULL` keeps other rows than SQL.
    #[test]
    fn every_typed_comparison_keeps_the_rows_it_names() {
        const SMTP: FieldRef = FieldRef::new("users", "smtp");
        const AGE: FieldRef = FieldRef::new("users", "nage");
        let users = Users::new();
        // 33 is an age in the table, so each boundary shows.
        type Case = (Predicate, fn(i32) -> bool);
        let cases: [Case; 7] = [
            (AGE.eq(33), |a| a == 33),
            (AGE.ne(33), |a| a != 33),
            (AGE.lt(33), |a| a < 33),
            (AGE.le(33), |a| a <= 33),
            (AGE.gt(33), |a| a > 33),
            (AGE.ge(33), |a| a >= 33),
            (AGE.is_not_null(), |_| true),
        ];
        let rows = |p: Predicate| run(&table("users").where_(p).bind(&users).unwrap()).1;
        for (i, (p, keep)) in cases.into_iter().enumerate() {
            let want: Vec<usize> = (0..200usize)
                .filter(|&r| r != 13 && !r.is_multiple_of(7))
                .filter(|&r| keep(20 + (r % 50) as i32))
                .collect();
            assert_eq!(rows(p), want, "case {i}");
        }
        let bobs: Vec<usize> = (0..200).filter(|r| r % 3 == 1 && *r != 13).collect();
        assert_eq!(rows(SMTP.like("bob%")), bobs);
    }

    /// A nullable field binds three-valued: a NULL row is kept by neither
    /// `=` nor `<>`, even when its stale payload would match. Without the
    /// binder's validity, `<>` keeps every NULL row whose payload differs.
    #[test]
    fn a_nullable_field_binds_three_valued() {
        let users = Users::new();
        let live = |i: usize| i != 13;
        let valid = |i: usize| !i.is_multiple_of(7);
        let age = |i: usize| 20 + (i % 50) as i32;
        let eq = table("users").where_eq("nage", 33).bind(&users).unwrap();
        // Row 63 has payload 33 but is NULL: SQL drops it.
        assert_eq!(run(&eq).1, vec![113, 163]);
        let ne = table("users")
            .where_(FieldRef::new("users", "nage").ne(33))
            .bind(&users)
            .unwrap();
        let want: Vec<usize> = (0..200)
            .filter(|&i| live(i) && valid(i) && age(i) != 33)
            .collect();
        assert_eq!(run(&ne).1, want);
        // Can-fire: the same predicate on the non-nullable twin of the lane
        // reads the payload of NULL rows and keeps them.
        let raw = table("users")
            .where_(FieldRef::new("users", "age").ne(33))
            .bind(&users)
            .unwrap();
        let raw_rows = run(&raw).1;
        assert!(raw_rows.iter().any(|&i| !valid(i)));
        assert_ne!(raw_rows, want);
    }

    #[test]
    fn binding_fails_in_the_developers_vocabulary_and_never_mints() {
        let users = Users::new();
        let err = |d: Draft| d.bind(&users).unwrap_err();
        assert_eq!(
            err(table("people")),
            BindError::UnknownTable("people".into())
        );
        assert_eq!(
            err(table("users").where_eq("mail", "a")),
            BindError::UnknownField {
                table: "users".into(),
                field: "mail".into()
            }
        );
        assert_eq!(
            err(table("users").where_eq("smtp", "dave@x.de")),
            BindError::UnknownValue {
                field: "smtp".into(),
                value: "dave@x.de".into()
            }
        );
        assert_eq!(
            err(table("users").where_eq("age", "old")),
            BindError::KindMismatch {
                field: "age".into()
            }
        );
        assert_eq!(
            err(table("users").where_eq("age", i64::MAX)),
            BindError::OutOfRange {
                field: "age".into()
            }
        );
        const OTHER: FieldRef = FieldRef::new("groups", "smtp");
        assert_eq!(
            err(table("users").where_(OTHER.eq("alice@x.de"))),
            BindError::WrongTable {
                query: "users".into(),
                field: "groups".into()
            }
        );
        assert_eq!(users.smtp.len(), 3, "an unknown value minted nothing");
    }

    #[test]
    fn create_table_registers_once_and_keeps_no_name() {
        #[derive(Default)]
        struct Mem(Vec<(String, u32)>);
        impl Registrar for Mem {
            fn register(&mut self, name: &str, width: u32) -> Result<TableId, RegisterError> {
                if self.0.iter().any(|(n, _)| n == name) {
                    return Err(RegisterError::Exists(name.into()));
                }
                if width != 512 {
                    return Err(RegisterError::Refused {
                        table: name.into(),
                        width,
                    });
                }
                self.0.push((name.into(), width));
                Ok(TableId(self.0.len() as u32 - 1))
            }
        }
        let mut mem = Mem::default();
        let users = create_table("users").width(512).register(&mut mem).unwrap();
        assert_eq!(
            users,
            ResolvedTable {
                id: TableId(0),
                width: 512
            }
        );
        assert_eq!(
            create_table("users").width(512).register(&mut mem),
            Err(RegisterError::Exists("users".into()))
        );
        assert_eq!(
            create_table("groups").register(&mut mem),
            Err(RegisterError::NoWidth("groups".into()))
        );
        assert!(matches!(
            create_table("groups").width(100).register(&mut mem),
            Err(RegisterError::Refused { .. })
        ));
    }

    // ---- NULL tests and field-to-field comparisons -------------------------

    /// FAILS IF: `IS NULL` reads a value instead of the validity plane, keeps
    /// a dead row, or a field without a plane is anything but always present.
    #[test]
    fn null_tests_read_the_validity_plane() {
        const NAGE: FieldRef = FieldRef::new("users", "nage");
        let users = Users::new();
        let rows = |d: Draft| run(&d.rows().bind(&users).unwrap()).1;
        let null = rows(table("users").where_null("nage"));
        assert_eq!(null, oracle(|i| i.is_multiple_of(7)));
        assert!(!null.is_empty() && null.len() * 3 < 200);
        assert_eq!(
            rows(table("users").where_not_null("nage")),
            oracle(|i| !i.is_multiple_of(7))
        );
        assert_eq!(rows(table("users").where_(NAGE.is_null())), null);
        // Beside a comparison on the same field: never both.
        assert!(rows(
            table("users")
                .where_null("nage")
                .where_cmp("nage", Op::Ge, 0)
        )
        .is_empty());
        // Every live row of a field without a plane has a value, coded too.
        for field in ["age", "smtp"] {
            assert!(rows(table("users").where_null(field)).is_empty(), "{field}");
            assert_eq!(rows(table("users").where_not_null(field)), oracle(|_| true));
        }
        assert_eq!(
            table("users").where_null("nope").bind(&users),
            Err(BindError::UnknownField {
                table: "users".into(),
                field: "nope".into()
            })
        );
    }

    /// FAILS IF: `OR` / `NOT` bind to another connective, or a comparison
    /// with a missing value is anything but UNKNOWN below them.
    #[test]
    fn conditions_combine_three_valued() {
        let users = Users::new();
        let nage = |op, v: i32| Predicate::cmp("nage", op, v);
        let coded = |v: &str| Predicate::cmp("smtp", Op::Eq, v);
        let null = |i: usize| i.is_multiple_of(7);
        type Keep = fn(i32, usize) -> bool; // of a row with a value
        type Case = (Predicate, Keep, bool); // and: is a NULL row kept
        let cases: [Case; 7] = [
            (
                nage(Op::Lt, 30).or(nage(Op::Gt, 60)),
                |a, _| !(30..=60).contains(&a),
                false,
            ),
            (
                nage(Op::Ge, 30).and(nage(Op::Lt, 40)),
                |a, _| (30..40).contains(&a),
                false,
            ),
            (nage(Op::Ge, 30).negate(), |a, _| a < 30, false),
            (
                nage(Op::Lt, 30).or(nage(Op::Gt, 60)).negate(),
                |a, _| (30..=60).contains(&a),
                false,
            ),
            (
                nage(Op::Gt, 60).or(Predicate::is_null("nage")),
                |a, _| a > 60,
                true,
            ),
            (Predicate::is_not_null("nage").negate(), |_, _| false, true),
            // NOT (age < 30 AND smtp = 'alice'), two different fields
            (
                nage(Op::Lt, 30)
                    .and(nage(Op::Ne, 25))
                    .or(coded("bob@x.de"))
                    .negate(),
                |a, i| (a >= 30 || a == 25) && i % 3 != 1,
                false,
            ),
        ];
        for (p, keep, keeps_null) in cases {
            let q = table("users")
                .where_(p.clone())
                .rows()
                .bind(&users)
                .unwrap();
            let want = oracle(|i| if null(i) { keeps_null } else { keep(age(i), i) });
            assert!(!want.is_empty() && want.len() < 190, "{p:?}");
            assert_eq!(run(&q).1, want, "{p:?}");
        }
        // A pattern that covers no value: false where there is one, UNKNOWN
        // where there is none, so its negation keeps exactly the present rows.
        let none = |field| Predicate::cmp(field, Op::Like, "dave%");
        let rows = |p| run(&table("users").where_(p).rows().bind(&users).unwrap()).1;
        assert!(rows(none("nsmtp")).is_empty());
        assert_eq!(rows(none("nsmtp").negate()), oracle(|i| !null(i)));
        assert_eq!(rows(none("smtp").negate()), oracle(|_| true));
        // An unknown name below a connective is still an error.
        let bad = coded("bob@x.de").or(Predicate::is_null("nope").negate());
        let r = table("users").where_(bad).bind(&users);
        assert!(matches!(r, Err(BindError::UnknownField { .. })), "{r:?}");
    }

    /// FAILS IF: a fold reads a missing value's payload, ignores the filter,
    /// or accepts a field it cannot fold.
    #[test]
    fn folds_of_one_field() {
        let users = Users::new();
        let some = || table("users").where_cmp("age", Op::Lt, 40);
        let fold = |d: Draft| run(&d.bind(&users).unwrap()).0;
        let ages = |keep: &dyn Fn(usize) -> bool| -> Vec<i32> {
            oracle(|i| age(i) < 40 && keep(i))
                .into_iter()
                .map(age)
                .collect()
        };
        for (name, a) in [
            ("age", ages(&|_| true)),
            ("nage", ages(&|i| !i.is_multiple_of(7))),
        ] {
            let sum = a.iter().map(|&a| i64::from(a)).sum();
            assert_eq!(fold(some().count_of(name)), Value::Count(a.len()), "{name}");
            assert_eq!(fold(some().sum(name)), Value::SumI64(sum), "{name}");
            assert_eq!(
                fold(some().min(name)),
                Value::OptI32(a.iter().copied().min())
            );
            assert_eq!(
                fold(some().max(name)),
                Value::OptI32(a.iter().copied().max())
            );
        }
        // row 0 is the youngest and has no `nage`: min must not see it
        let youngest = || table("users").where_cmp("age", Op::Le, 20);
        assert_eq!(fold(youngest().count_of("nage")), Value::Count(3));
        let q = table("users").count_distinct("smtp").bind(&users).unwrap();
        assert_eq!(q.agg, Agg::CountDistinctOrderedU32 { key: Col(0) });
        for field in ["age", "nsmtp"] {
            let r = table("users").count_distinct(field).bind(&users);
            assert!(
                matches!(r, Err(BindError::GroupKey { .. })),
                "{field}: {r:?}"
            );
        }
        for d in [some().sum("smtp"), some().min("smtp"), some().max("smtp")] {
            let r = d.bind(&users);
            assert!(matches!(r, Err(BindError::KindMismatch { .. })), "{r:?}");
        }
    }

    /// FAILS IF: an operator binds to another relation, the second field's
    /// validity is dropped, or a pair the lanes cannot compare is accepted.
    #[test]
    fn two_fields_compare_row_by_row() {
        const AGE: FieldRef = FieldRef::new("users", "age");
        const NAGE: FieldRef = FieldRef::new("users", "nage");
        let users = Users::new();
        let bind = |op, a: &str, b: &str| table("users").where_fields(a, op, b).bind(&users);
        // `age` and `nage` are one lane, so only the second field's plane
        // tells the relations apart: `=` keeps exactly the non-NULL rows.
        let present = oracle(|i| !i.is_multiple_of(7));
        for (op, want) in [
            (Op::Eq, present.clone()),
            (Op::Ge, present.clone()),
            (Op::Le, present.clone()),
            (Op::Lt, vec![]),
            (Op::Gt, vec![]),
            (Op::Ne, vec![]),
        ] {
            assert_eq!(
                run(&bind(op, "age", "nage").unwrap()).1,
                want,
                "age {op:?} nage"
            );
            assert_eq!(
                run(&bind(op, "nage", "age").unwrap()).1,
                want,
                "nage {op:?} age"
            );
        }
        // Operand order, on the query an expert writes.
        let (a, b) = (Col(1), Col(1));
        for (op, leaf) in [
            (Op::Lt, Filter::lt_lanes(a, b)),
            (Op::Ne, Filter::ne_lanes(a, b)),
        ] {
            assert_eq!(
                bind(op, "age", "age").unwrap().filter,
                Filter::and([Filter::plane(Mask(0)), leaf])
            );
        }
        assert_eq!(
            table("users")
                .where_(AGE.cmp_field(Op::Eq, NAGE))
                .bind(&users),
            bind(Op::Eq, "age", "nage")
        );

        for (op, f, g) in [
            (Op::Eq, "smtp", "smtp"),
            (Op::Eq, "age", "smtp"),
            (Op::Like, "age", "nage"),
        ] {
            assert_eq!(
                bind(op, f, g),
                Err(BindError::FieldCompare {
                    field: f.into(),
                    other: g.into()
                })
            );
        }
        assert!(matches!(
            bind(Op::Eq, "age", "nope"),
            Err(BindError::UnknownField { field, .. }) if field == "nope"
        ));
        assert!(matches!(
            table("users")
                .where_(AGE.cmp_field(Op::Eq, FieldRef::new("groups", "age")))
                .bind(&users),
            Err(BindError::WrongTable { field, .. }) if field == "groups"
        ));
    }

    // ---- ranges and grouped counts (EXO-292, R7) ---------------------------

    /// The fixture of [`run`], read row by row: the oracle shares no code
    /// with the lowering.
    fn oracle(keep: impl Fn(usize) -> bool) -> Vec<usize> {
        (0..200).filter(|&i| i != 13 && keep(i)).collect()
    }
    fn age(i: usize) -> i32 {
        20 + (i % 50) as i32
    }

    /// [`run`] for a grouped count: one slot per smtp code.
    fn run_groups(q: &Query, groups: usize) -> Vec<i64> {
        let n = 200;
        let codes: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
        let ages: Vec<i32> = (0..n).map(age).collect();
        let mut live = vec![u64::MAX; words_for(n)];
        live[3] &= (1u64 << (n % 64)) - 1;
        live[0] &= !(1 << 13);
        let lanes = [LaneRef::U32(&codes), LaneRef::I32(&ages)];
        let masks: [&[u64]; 1] = [&live];
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let p = lower(q).unwrap();
        let mut scratch = Scratch::for_program(&p, n).unwrap();
        let mut sink = vec![0i64; groups];
        let v = execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::I64(&mut sink),
        )
        .unwrap();
        assert_eq!(v, Value::GroupReduced);
        crate::normalize_group_sink(GroupAgg::Count.fold(), &mut sink);
        sink
    }

    /// Each range operator binds to the comparison an expert writes and
    /// selects exactly the rows a scalar reading selects. The thresholds sit
    /// on values the lane holds, so `<` and `<=` (and `>` and `>=`) differ.
    #[test]
    fn range_operators_bind_to_the_comparisons_an_expert_writes() {
        let users = Users::new();
        type Case = (Op, Cmp, fn(i32) -> bool);
        let cases: [Case; 4] = [
            (Op::Lt, Cmp::LtI32(33), |a| a < 33),
            (Op::Le, Cmp::LeI32(33), |a| a <= 33),
            (Op::Gt, Cmp::GtI32(33), |a| a > 33),
            (Op::Ge, Cmp::GeI32(33), |a| a >= 33),
        ];
        let mut kept = Vec::new();
        for (op, cmp, scalar) in cases {
            let bound = table("users")
                .where_cmp("age", op, 33)
                .rows()
                .bind(&users)
                .unwrap();
            let expert = Query {
                filter: Filter::and([Filter::plane(Mask(0)), Filter::cmp(Col(1), cmp)]),
                agg: Agg::Rows,
            };
            assert_eq!(bound, expert, "{op:?}");
            let rows = run(&bound).1;
            assert_eq!(rows, oracle(|i| scalar(age(i))), "{op:?}");
            kept.push(rows.len());
        }
        // Not vacuous: every operator keeps some rows and drops some, and
        // the inclusive forms keep the three live rows aged 33 more.
        assert_eq!(kept, [52, 55, 144, 147]);
    }

    /// `between` is both ends included, by name and through a descriptor.
    #[test]
    fn between_includes_both_ends() {
        const AGE: FieldRef = FieldRef::new("users", "age");
        let users = Users::new();
        let by_name = table("users")
            .where_between("age", 30, 33)
            .rows()
            .bind(&users)
            .unwrap();
        let [lo, hi] = AGE.between(30, 33);
        let typed = table("users")
            .where_(lo)
            .where_(hi)
            .rows()
            .bind(&users)
            .unwrap();
        assert_eq!(by_name, typed);
        let rows = run(&by_name).1;
        assert_eq!(rows, oracle(|i| (30..=33).contains(&age(i))));
        assert_eq!(rows.len(), 15);
        // An empty range is empty, not an error.
        let none = table("users")
            .where_between("age", 34, 33)
            .rows()
            .bind(&users)
            .unwrap();
        assert!(run(&none).1.is_empty());
    }

    /// A range over a nullable field is three-valued: a NULL row is dropped
    /// although its stale payload passes the comparison.
    #[test]
    fn a_range_over_a_nullable_field_drops_null_rows() {
        let users = Users::new();
        let valid = |i: usize| !i.is_multiple_of(7);
        let q = table("users")
            .where_cmp("nage", Op::Gt, 60)
            .rows()
            .bind(&users)
            .unwrap();
        let rows = run(&q).1;
        assert_eq!(rows, oracle(|i| valid(i) && age(i) > 60));
        // The NULL rows whose payload passes: without validity they are kept.
        let stale = oracle(|i| !valid(i) && age(i) > 60);
        assert_eq!(stale.len(), 6);
        assert!(stale.iter().all(|i| !rows.contains(i)));
        let two_valued = table("users")
            .where_cmp("age", Op::Gt, 60)
            .rows()
            .bind(&users)
            .unwrap();
        assert_eq!(run(&two_valued).1.len(), rows.len() + stale.len());
    }

    /// Codes carry no order: a range over a coded field is refused before
    /// the codebook is asked, while `=` on the same field binds.
    #[test]
    fn a_range_over_a_coded_field_is_refused() {
        let users = Users::new();
        for op in [Op::Lt, Op::Le, Op::Gt, Op::Ge] {
            let before = users.calls.get();
            assert_eq!(
                table("users")
                    .where_cmp("smtp", op, "bob@x.de")
                    .bind(&users),
                Err(BindError::Unordered {
                    field: "smtp".into()
                })
            );
            // table + live + field; `code` was not called.
            assert_eq!(users.calls.get(), before + 3);
        }
        assert!(table("users")
            .where_cmp("smtp", Op::Eq, "bob@x.de")
            .bind(&users)
            .is_ok());
        // An integer outside the lane is refused for a range as for `=`.
        assert_eq!(
            table("users")
                .where_cmp("age", Op::Ge, i64::from(i32::MAX) + 1)
                .bind(&users),
            Err(BindError::OutOfRange {
                field: "age".into()
            })
        );
    }

    /// `count_by` is one grouped fold: its slots are the counts a scalar
    /// reading gives per code, under the same filter, and they sum to the
    /// plain count.
    #[test]
    fn count_by_counts_each_code_under_the_filter() {
        let users = Users::new();
        let draft = table("users").where_cmp("age", Op::Ge, 40);
        let grouped = draft.clone().count_by("smtp").bind(&users).unwrap();
        assert_eq!(
            grouped.agg,
            Agg::GroupReduce {
                key: GroupAddr::Local(Col(0)),
                agg: GroupAgg::Count
            }
        );
        let counts = run_groups(&grouped, 3);
        let want: Vec<i64> = (0..3)
            .map(|c| oracle(|i| i % 3 == c && age(i) >= 40).len() as i64)
            .collect();
        assert_eq!(counts, want);
        assert_eq!(counts, [40, 40, 40]);
        let plain = draft.count().bind(&users).unwrap();
        assert_eq!(run(&plain).0, Value::Count(120));
        // A sink shorter than the code space drops the codes past it.
        assert_eq!(run_groups(&grouped, 2), [40, 40]);
    }

    /// The group key must be a non-nullable coded field; an unknown field is
    /// reported as such.
    #[test]
    fn count_by_refuses_a_key_it_cannot_group() {
        let users = Users::new();
        for field in ["age", "nage"] {
            assert_eq!(
                table("users").count_by(field).bind(&users),
                Err(BindError::GroupKey {
                    field: field.into()
                })
            );
        }
        assert_eq!(
            table("users").count_by("nope").bind(&users),
            Err(BindError::UnknownField {
                table: "users".into(),
                field: "nope".into()
            })
        );
        assert!(table("users").count_by("smtp").bind(&users).is_ok());
    }

    // ---- bind_typed / admit ------------------------------------------------

    /// An orders table whose `state` dictionary is renumbered by generation:
    /// generation 1 has 3 = shipped, 7 = cancelled; generation 2 swaps them.
    /// `n` is a plain `I32` lane and `tag` a coded lane the owner does not
    /// vouch for.
    struct Orders {
        generation: Cell<u32>,
    }
    const LOGICAL: [&str; 4] = ["shipped", "cancelled", "cancelled", "cancelled"];
    impl Orders {
        fn dict(&self) -> [(u32, &'static str); 2] {
            if self.generation.get() == 1 {
                [(3, "shipped"), (7, "cancelled")]
            } else {
                [(7, "shipped"), (3, "cancelled")]
            }
        }
        /// The lane the owner publishes in the current generation.
        fn lane(&self) -> Vec<u32> {
            LOGICAL
                .iter()
                .map(|l| self.dict().iter().find(|(_, k)| k == l).unwrap().0)
                .collect()
        }
    }
    impl Binder for Orders {
        fn table(&self, name: &str) -> Option<TableId> {
            (name == "orders").then_some(TableId(1))
        }
        fn live(&self, _: TableId) -> Mask {
            Mask(0)
        }
        fn field(&self, _: TableId, name: &str) -> Option<BoundField> {
            let (col, kind) = match name {
                "state" => (Col(0), FieldKind::Code),
                "n" => (Col(1), FieldKind::I32),
                "tag" => (Col(2), FieldKind::Code),
                _ => return None,
            };
            Some(BoundField {
                col,
                kind,
                validity: None,
            })
        }
        fn code(&self, _: TableId, col: Col, literal: &str) -> Option<u32> {
            match col {
                Col(0) => self
                    .dict()
                    .iter()
                    .find(|(_, k)| *k == literal)
                    .map(|(c, _)| *c),
                _ => Some(0),
            }
        }
    }
    impl CodeWitness for Orders {
        type Witness = u32;
        fn code_witness(&self, _: TableId, col: Col) -> Option<u32> {
            (col == Col(0)).then(|| self.generation.get())
        }
        fn admit_code(&self, _: TableId, _: Col, held: &u32) -> Result<(), BindError> {
            if *held == self.generation.get() {
                Ok(())
            } else {
                Err(BindError::StaleCodeSpace)
            }
        }
    }

    /// Rows matching `q` over a `state` lane (plane 0 = all four rows live).
    fn count_state(q: &Query, lane: &[u32]) -> usize {
        let n = lane.len();
        let live = vec![(1u64 << n) - 1];
        let lanes = [LaneRef::U32(lane)];
        let masks: [&[u64]; 1] = [&live];
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let p = lower(q).unwrap();
        let mut scratch = Scratch::for_program(&p, n).unwrap();
        match execute_into(&p, &planes, &Foreign::NONE, &mut scratch, Out::None).unwrap() {
            Value::Count(c) => c,
            other => panic!("count expected, got {other:?}"),
        }
    }

    /// q1 (the red oracle, ported): a query bound under generation 1 would
    /// execute on generation-2 lanes and answer 3 where the logical answer
    /// is 1. `admit` refuses it; a fresh bind answers the oracle.
    #[test]
    fn a_query_bound_before_a_renumbering_is_not_admitted_after_it() {
        let o = Orders {
            generation: Cell::new(1),
        };
        let draft = table("orders").where_eq("state", "shipped").count();
        let oracle = LOGICAL.iter().filter(|l| **l == "shipped").count();
        assert_eq!(oracle, 1);

        let typed = draft.bind_typed(&o).unwrap();
        let q1 = typed.admit(&o).expect("fresh under its own generation");
        assert_eq!(count_state(q1, &o.lane()), oracle);

        o.generation.set(2);
        assert_eq!(typed.admit(&o).err(), Some(BindError::StaleCodeSpace));
        // What admission prevents: the stale literal (code 3) on the
        // renumbered lane counts the three cancelled rows.
        let stale = draft.bind(&Orders {
            generation: Cell::new(1),
        });
        assert_eq!(count_state(&stale.unwrap(), &o.lane()), 3);

        let fresh = draft.bind_typed(&o).unwrap();
        let q2 = fresh.admit(&o).expect("bound under generation 2");
        assert_eq!(count_state(q2, &o.lane()), oracle);
    }

    /// q2: a coded field the owner cannot witness refuses to bind typed. The
    /// same draft still binds with `bind`.
    #[test]
    fn a_code_field_without_a_witness_is_refused() {
        let o = Orders {
            generation: Cell::new(1),
        };
        let draft = table("orders").where_eq("tag", "x");
        assert!(draft.bind(&o).is_ok());
        assert_eq!(
            draft.bind_typed(&o).err(),
            Some(BindError::Unwitnessed {
                field: "tag".into()
            })
        );
    }

    /// q3: with the generation unchanged, `admit` returns exactly the query
    /// `bind` produces, and holds one witness per coded lane however many
    /// predicates read it.
    #[test]
    fn an_unchanged_generation_admits_the_query_bind_produces() {
        let o = Orders {
            generation: Cell::new(1),
        };
        let draft = table("orders")
            .where_eq("state", "shipped")
            .where_(FieldRef::new("orders", "state").ne("cancelled"))
            .where_eq("n", 5);
        let typed = draft.bind_typed(&o).unwrap();
        assert_eq!(typed.held.len(), 1);
        assert_eq!(typed.admit(&o).unwrap(), &draft.bind(&o).unwrap());
    }

    /// q4: a draft over no coded field holds no witness, so a renumbering of
    /// the code space does not touch it.
    #[test]
    fn a_draft_without_coded_fields_is_unaffected_by_a_renumbering() {
        let o = Orders {
            generation: Cell::new(1),
        };
        let typed = table("orders").where_eq("n", 5).bind_typed(&o).unwrap();
        assert!(typed.held.is_empty());
        o.generation.set(2);
        assert!(typed.admit(&o).is_ok());
    }

    /// A grouped count is indexed by code, so its key field is witnessed
    /// even when no literal is compared against it: bound before a
    /// renumbering, it is not admitted after it. A key the owner cannot
    /// witness is refused.
    #[test]
    fn a_grouped_count_is_bound_under_its_keys_code_space() {
        let o = Orders {
            generation: Cell::new(1),
        };
        let typed = table("orders").count_by("state").bind_typed(&o).unwrap();
        assert!(typed.admit(&o).is_ok());
        o.generation.set(2);
        assert_eq!(typed.admit(&o).err(), Some(BindError::StaleCodeSpace));
        assert_eq!(
            table("orders").count_by("tag").bind_typed(&o).err(),
            Some(BindError::Unwitnessed {
                field: "tag".into()
            })
        );
        // A range over the plain integer lane holds no code space.
        let plain = table("orders")
            .where_cmp("n", Op::Gt, 0)
            .count()
            .bind_typed(&o)
            .unwrap();
        o.generation.set(3);
        assert!(plain.admit(&o).is_ok());
    }
}
