//! A columnar query surface whose **operators are masking ops**.
//!
//! # What this is, and the shape it deliberately does NOT have
//!
//! DuckDB's operator set — scan, filter, project, aggregate, group — expressed
//! so that every operator LOWERS to a [`Program`] and is executed by the one
//! evaluator in `lance-graph-mask-risc`, which sits on `ndarray::simd`'s
//! masking algebra.
//!
//! What a columnar engine normally grows, and what is absent here on purpose:
//!
//! | the usual shape | why it is absent |
//! |---|---|
//! | an expression interpreter (`Expr` tree walked per batch) | a filter IS a `Pred`; walking a tree per batch is the second evaluator |
//! | a row iterator / `next()` volcano loop | the unit is a mask over `n_rows`, never a row |
//! | a per-operator kernel library | every operator is a `MaskOp` composition; a new operator is a new LOWERING, never a new kernel |
//! | a physical-plan `dyn Operator` chain | a plan is a `Program` — one flat op list, one terminal |
//! | a validity bitmap beside the data | the table's validity IS a resident mask plane ([`Filter::Plane`]); there is no separate NULL. A column's NULLs are ITS validity plane, and [`Filter::sql_where`] makes `WHERE` over them SQL three-valued |
//! | a hash table for GROUP BY | a group is a mask; K groups are K gated equalities over the kept filter ([`lower_group_by`]) |
//!
//! The rule that keeps it honest: **this crate may build a [`Program`] and
//! must never evaluate one.** `execute` is called by the consumer, on a
//! scratch the consumer owns. A single `match` over operators here that
//! computed anything would be the duplicate evaluator the whole arc exists to
//! avoid.
//!
//! # The survivor skip — where a scan under a validity plane gets its cost model
//!
//! An `AND` whose children include a resident plane `g` (alpha, focus, a class
//! mask) is lowered so that every comparison beneath it is evaluated `under
//! g`: the predicate runs only over the 64-row words where `g` has a survivor
//! ([`MaskOp::Pred`]'s `under`). The rewrite is sound for ANY Boolean
//! remainder — `g ∧ rest(X₁..Xₙ) = g ∧ rest(g∧X₁, .., g∧Xₙ)`, since a row with
//! `g = 0` gives 0 on both sides and a row with `g = 1` leaves every leaf
//! unchanged — so gating passes through `NOT` and `OR` alike as long as `g`
//! itself stays a leaf. The plane leaf is DROPPED only when the gated
//! remainder is identically zero wherever `g` is zero: a gated comparison is;
//! an `AND` is if any child is; an `OR` is if every child is; a `NOT` never
//! is. `alpha & ((A & B) | C)` therefore costs three gated predicates and one
//! Boolean pass, with alpha never read as an operand at all.
//!
//! # Two lowerings, one meaning
//!
//! [`lower`] evaluates predicates IN PLACE and folds a junction's children
//! into its first child's slot — a filter of depth `d` costs `d + 1` slots,
//! width is free. [`lower_fused`] gives every predicate its own slot and hands
//! the Boolean skeleton to the fuser, which turns any subtree over three
//! leaves into one [`MaskOp::Ternlog`] — fewer mask passes, more slots. The
//! differential suite runs both against the same per-row oracle; a consumer
//! picks by whether it is scratch-bound or pass-bound.
//!
//! **They also differ in a way neither name suggests: only [`lower`] can
//! skip.** [`lower`] chains — the first predicate is ungated and each later
//! one gates on the running accumulator, so a conjunct narrows the input its
//! successors read. [`lower_fused`] gives every predicate its own slot and
//! gates it on the caller's resident plane ONLY (`under.map(Operand::Plane)`),
//! never on an accumulator, because the Boolean combination is deferred to the
//! ternlog — and [`MaskOp::Ternlog`] has no `under` field at all. So the fused
//! program has no progressive narrowing, and **term order cannot change its
//! skipped-word count.** The saving the gated form buys is physical, not
//! bookkeeping: `pack_under` does `if gate == 0 { continue }` before loading
//! the 64 values, so a dead word's column read never happens.
//!
//! This matters because it is the whole of what survives from DuckDB's
//! `AdaptiveFilter` (matrix row A1 / §8a). Ordering is worth up to 99.61
//! percentage points of skipped words — and of skipped 256-row blocks, the
//! tier tile's 2-nibble cell — on a clustered conjunction under [`lower`], and
//! exactly zero under [`lower_fused`], on the same query.
//! [`Filter::and_by_skip`]'s lever is therefore alive in one configuration:
//! gated lowering, plane-free conjunction, contiguous survivors. Under a
//! plane it is inert too (`ISS-QUACK-AND-BY-SKIP-IS-INERT-UNDER-A-PLANE`).
//!
//! # Provenance — this is harvest-driven, not remembered
//!
//! Every operator below answers to a row of
//! `.claude/plans/duckdb-to-v3-translation-matrix-v1.md`, which reads DuckDB's
//! own source with `file:line` and rules each concept KEEP / ADAPT /
//! ELIMINATE / V3 BETTER / NEEDS FALSIFIER. The matrix is the specification;
//! this crate is one reading of it.
//!
//! | operator here | matrix row | verdict there |
//! |---|---|---|
//! | no `SelectionVector` in a [`Program`]; [`lower_sel`] for two folds | R1 | ADAPT since 2026-11-12 (was ELIMINATE) — the row's falsifier fired; a borrowed position list is an admitted operand form for `SUM(i32)` and `COUNT(i32 > t)`, never a carrier a program composes |
//! | [`Col`] over a borrowed lane | R2 | KEEP — a flat vector IS an SoA lane |
//! | [`Cmp`] taking a scalar | R3 | ELIMINATE `ConstantVector` — a constant never acquires a representation |
//! | [`Filter::Plane`] | R6 | KEEP the representation, ELIMINATE the role — same packed `u64`, no NULL plane |
//! | [`Filter::prefix_u32`] / [`Filter::prefix_u64`] | R5 | ADAPT — *"the closest DuckDB comes to the V3 address"* |
//! | [`Query`] → [`Program`] | E1 | ADAPT — a state tree with per-node scratch becomes straight-line code over numbered slots |
//! | [`Agg`] as one terminal | E2 | ADAPT — Select-vs-Execute's two carriers collapse to one mask + one terminal tag |
//! | the six `i32` comparisons + two `u32`, and [`Filter::Lanes`] over two `i32` columns | E4 | ADAPT — DuckDB's 14-way physical-type switch narrows to what the lanes actually hold |
//! | `And` / `Or` | E5, E6 | ADAPT / **V3 BETTER** — DuckDB must SORT after OR to restore row order (`execute_conjunction.cpp:139`); a mask never lost it |
//! | [`Agg::BlendI32`] | E7 | ADAPT — CASE's narrowing false-set becomes a blend |
//! | [`Agg::Any`] / [`Agg::All`] | C7 | V3 BETTER — `HasNull`/`HasNotNull` are literally `mask_any`/`mask_all` |
//! | [`lower_group_by`] | A3 | V3 BETTER for the addressed case — a mask plane where the hash table would be |
//! | [`Filter::Plane`] as a gate, [`Filter::present_in_record`] | R6, R1 | **PRESENCE STRIDE** (`ndarray::simd_presence`): presence is a bit plane beside the lane, or a bit inside the record, applied by one AND in the same pass; never a `SelectionVector` |
//!
//! The harvest itself was re-run on 2026-09-14 and its first pass was
//! **repaired**, which is why the table above can cite what it cites. The
//! matrix's own §6 recorded the failure honestly: the `ruff_cpp_spo` harvest
//! had been pointed at 22 `.cpp` translation units, **seven of which came back
//! 100 % `Empty`**, because DuckDB's execution is template-dispatched and lives
//! in headers — so *"no row in this matrix cites a harvest TSV as evidence"*.
//! Pointing the same harvester at the headers (`scalar_executor.hpp`,
//! `comparison_operators.hpp`, `validity_mask.hpp`, `selection_vector.hpp`,
//! `ht_entry.hpp`, `vector.hpp`) yields **123 methods and 1,622 events** where
//! the `.cpp` pass yielded none.
//!
//! # What the header harvest changed here
//!
//! Two things, and both are in the code rather than only in this comment.
//!
//! **`Pred::MatchU64` was reachable from nothing.** It had been in the IR since
//! PR3, and this crate had no spelling for it, so a borrowed `LaneRef::U64` —
//! edge targets, ids, addresses — was queryable by no query. [`Cmp::MatchU64`]
//! closes that, and it is what the prefix operator over a 64-bit address needs.
//!
//! **The range primitive is real, and DuckDB's own bit-plane has it.** The
//! matrix files `mask_set_range` as T1 gap G6 on the strength of V3's
//! trie-reveal measurement. The header harvest shows the same operation on the
//! other side: `TemplatedValidityMask::SetRangeInvalid`, on the same packed-`u64`
//! carrier V3 uses. So [`Filter::prefix_u32`] lowers to a ternary-match SWEEP
//! today and says so plainly; the range WRITE waits on the primitive, per the
//! missing-capability STOP rule, rather than being hand-rolled one layer up.
//!
//! # What DuckDB has that this does not: the measurement loop
//!
//! `AdaptiveFilter` (matrix row A1) permutes a conjunction's terms at RUNTIME,
//! seeded from a static selectivity heuristic and then adapted by measured
//! RUNTIME. This crate cannot do that, and the reason is structural rather
//! than unfinished: it never executes, so there is nothing for it to measure.
//!
//! Order is still a real cost lever here — under the survivor skip a conjunct
//! whose survivors die in whole WORDS — or whole 256-row blocks —
//! shrinks every later predicate's live
//! count — so [`Filter::and_by_skip`] takes the ordering decision as an INPUT.
//! The measurement that licensed even that much is
//! `examples/adaptive_order_probe.rs`; read [`Filter::and_by_skip`] for what it
//! does and does not establish.
//!
//! ⊘ This section previously called A1 "its only NEEDS-FALSIFIER of this kind"
//! and said "the caller currently owns it with no help". Both were true when
//! written and stopped being true in the same branch: A1 left that column and
//! `and_by_skip` is the help.
//!
//! # Status
//!
//! Filter (`=`/`<>`/`<`/`<=`/`>`/`>=` against a constant or a second `i32`
//! column, ternary match, `IN`, `AND`/`OR`/`NOT`, resident planes), the aggregates `COUNT`/`EXISTS`/`ALL`/`SUM`/`MIN`/`MAX`,
//! projection ([`Agg::Rows`] keeps the mask, [`Agg::BlendI32`] is the `CASE`
//! shape), a two-phase `GROUP BY` over a categorical key, and TWO fk join
//! shapes: [`Filter::EqU32Via`] reads the foreign predicate THROUGH the fk
//! in one facade pass (`lance-graph-mask-risc`'s [`Pred::EqU32Via`];
//! [`Filter::RangeI32Via`] is its ordered `i32` sibling), no
//! foreign plane and no gathered mask; [`Filter::Semijoin`] lowers to
//! [`MaskOp::Gather`] over a caller-supplied RESIDENT foreign plane — never
//! a mask another `Program` produced — alongside [`Agg::ScatterOrU32`] for
//! the one-to-many hop back (`Terminal::ScatterOrU32`).
//! The one-terminal `GROUP BY SUM` is ONE program either way now:
//! [`Agg::GroupSumI32`] for a key on THIS table, [`Agg::GroupSumViaI32`] for
//! a key resolved through a foreign table's [`ForeignLane`]
//! (`SUM(l.amount) GROUP BY p.country`) — the indirect-key group-sum is no
//! longer a gap. `WHERE` over nullable columns is SQL three-valued through
//! [`Filter::sql_where`]: each column's resident validity plane is the NULL
//! carrier, and UNKNOWN survives `NOT`/`AND`/`OR` up to the `WHERE`. Absent,
//! and everything the IR itself excludes: `ORDER BY`, strings, a NULL literal
//! and NULL-aware value expressions (`COALESCE`, `NULLIF`, nullable
//! arithmetic).

#![forbid(unsafe_code)]

pub mod bind;
pub mod set;

use std::cmp::Reverse;

use lance_graph_contract::facet::{SemanticAperture, SemanticPrefix};
use lance_graph_contract::ordered_lane::{OrderedLaneWitness, SealedFacetLane};
use lance_graph_mask_risc::{
    fuse, BoolExpr, FuseError, GroupFold, GroupKey, MaskOp, Operand, Pred, Program, SelFold,
    Terminal, MAX_SCRATCH_SLOTS,
};

/// A column reference — an index into [`Planes::lanes`](lance_graph_mask_risc::Planes).
///
/// Not a name: name resolution is the catalogue's job and this crate has no
/// catalogue. A consumer that has names resolves them before it gets here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Col(pub u16);

/// A resident mask plane — an index into
/// [`Planes::masks`](lance_graph_mask_risc::Planes): alpha, focus, a class
/// mask, a kept filter. The table's validity lives here, not in a NULL bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mask(pub u16);

/// A FOREIGN table's kept mask — an index into
/// [`Foreign::planes`](lance_graph_mask_risc::Foreign): a RESIDENT plane of
/// the foreign table, supplied by the caller alongside its `Planes`. See
/// [`Filter::Semijoin`] for the precondition this index carries — it must
/// never be a mask this crate's own [`lower`]/[`lower_fused`] produced for
/// another `Program`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ForeignPlane(pub u16);

/// A FOREIGN table's VALUE lane — an index into
/// [`Foreign::lanes`](lance_graph_mask_risc::Foreign). Addressed through
/// [`Agg::GroupSumViaI32`] (`SUM(l.amount) GROUP BY p.country`) and
/// [`Filter::EqU32Via`] (`p.country = 3` read through `l.partner_id`) — both
/// resolve through THIS table's own fk column, never as an ordinary [`Col`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ForeignLane(pub u16);

/// A predicate over one column — the filter's whole vocabulary.
///
/// One variant per masking op that produces a mask from a value lane. That is
/// not a coincidence and not a coding convenience: **the query language's
/// predicate set IS the masking algebra's predicate set**, so a predicate this
/// crate cannot spell is one the substrate cannot run, and adding one here
/// without adding it below would be the first crack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    /// `col == v` over a signed lane.
    EqI32(i32),
    /// `col != v`.
    NeI32(i32),
    /// `col < v`.
    LtI32(i32),
    /// `col <= v`.
    LeI32(i32),
    /// `col > v`.
    GtI32(i32),
    /// `col >= v`.
    GeI32(i32),
    /// `col == v` over an unsigned lane, exact bitwise.
    EqU32(u32),
    /// `col != v`.
    NeU32(u32),
    /// `(col ^ pattern) & care == 0` — the ternary match, which SQL has no
    /// spelling for and the substrate has had all along.
    MatchU32 {
        /// The bits to compare.
        pattern: u32,
        /// Which bits participate; zero means "don't care".
        care: u32,
    },
    /// The ternary match over a 64-bit lane — edge targets, ids, addresses.
    ///
    /// `Pred::MatchU64` has been in the IR since PR3 and was unreachable from
    /// this crate, so a `LaneRef::U64` lane could be borrowed and never
    /// queried. That is the whole of the gap this closes; there is no new
    /// primitive underneath.
    MatchU64 {
        /// The bits to compare.
        pattern: u64,
        /// Which bits participate; zero means "don't care".
        care: u64,
    },
    /// `u32_le(field_i) == v` over a strided field view — the classid of a
    /// `NodeRow` read where it sits, no extracted column
    /// (`Pred::EqU32Strided`). The `Col` must name a `LaneRef::Strided` lane.
    EqU32Strided(u32),
    /// `u32_le(field_i) != v` over a strided field view (`Pred::NeU32Strided`).
    NeU32Strided(u32),
    /// `((field_i[k] ^ pattern[k]) & care[k]) == 0` for every `k < 12` over a
    /// strided view of the 12 facet tier bytes, in their stored order
    /// (`[t0.lo, t0.hi, …, t5.lo, t5.hi]`), in place
    /// (`Pred::MatchFacetStrided`). The `Col` must name a `LaneRef::Strided`
    /// lane.
    MatchFacetStrided {
        /// The byte values to compare.
        pattern: [u8; 12],
        /// Which bits of each byte participate; zero means "don't care".
        care: [u8; 12],
    },
    /// `((field_i[k] ^ pattern[k]) & care[k]) == 0` for every `k < 16` over a
    /// 16-byte strided field view (`Pred::MatchFacet16Strided`): the same
    /// ternary match over all 16 bytes of the field. The `Col` must name a
    /// `LaneRef::Strided` lane whose field is 16 bytes wide.
    MatchFacet16Strided {
        /// The byte values to compare.
        pattern: [u8; 16],
        /// Which bits of each byte participate; zero means "don't care".
        care: [u8; 16],
    },
    /// `lo <= row < hi` — a predicate on the ROW ORDINAL, reading no lane
    /// (`Pred::Range`, `mask_set_range`). The `Col` it is attached to is the
    /// ORDERED lane the range was bound on, kept for provenance so the leaf
    /// reads as "addr IN [lo, hi)"; the executor never touches it.
    ///
    /// This leaf is minted ONLY by [`Filter::prefix_facet`] from a validated
    /// [`OrderedLaneWitness`](lance_graph_contract::ordered_lane::OrderedLaneWitness)
    /// (D-DIAMOND-1 R2): a prefix is a range only on a lane in numeric
    /// projection order, and this crate does not infer that — storage attests
    /// it, the planner consumes it. Constructing it by hand on an unordered
    /// lane yields a plausible wrong mask, which is exactly what the witness
    /// gate exists to make unreachable.
    Range {
        /// First row in the range.
        lo: u32,
        /// One past the last row.
        hi: u32,
    },
}

/// How [`Filter::Lanes`] relates its two columns. Three relations are enough:
/// `<` and `<=` swap the columns ([`Filter::lt_lanes`], [`Filter::le_lanes`])
/// and `<>` negates `=` ([`Filter::ne_lanes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneCmp {
    /// `a > b`.
    GtI32,
    /// `a >= b`.
    GeI32,
    /// `a = b`.
    EqI32,
}

/// How [`Filter::prefix_facet`] lowered a facet prefix — reported beside the
/// filter so a caller (and a probe) can see WHICH fold it got and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixLowering {
    /// A validated witness: the prefix is the contiguous row range `[lo, hi)`
    /// and lowers to one [`Cmp::Range`] — locate the interval once, then paint.
    Bound {
        /// First row.
        lo: u32,
        /// One past the last row.
        hi: u32,
        /// The sealed lane's version the range is expressed in.
        ///
        /// `lo`/`hi` are ORDINALS IN THAT LANE'S ORDER, not row ids. They are
        /// only meaningful against planes that are the same rows in the same
        /// order. This crate cannot check that — a `Planes` value carries no
        /// order identity — so the version and digest are carried out here for
        /// the execution side to check against whatever it knows about its own
        /// row order. See the precondition on [`Filter::prefix_facet`] and
        /// `ISSUES.md` `ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER`.
        lane_version: u64,
        /// The sealed lane's order-sensitive digest at that version.
        lane_digest: u64,
    },
    /// No witness was offered: the prefix lowers to the [`Cmp::MatchU64`]
    /// sweep over the semantic `u64` planes.
    SweepNoWitness,
    /// A witness was offered and REJECTED by the sealed lane; the prefix
    /// lowers to the sweep and the reason is carried.
    SweepInvalidWitness(lance_graph_contract::ordered_lane::WitnessError),
}

/// A filter expression: predicates over columns and resident planes, composed
/// with AND/OR/NOT.
///
/// Deliberately a tree HERE and never at run time — it is lowered once into a
/// flat [`Program`] and the tree is gone before anything executes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Filter {
    /// A leaf comparison on one column.
    Cmp(Col, Cmp),
    /// A resident mask plane read as a predicate — the scan's validity, a
    /// focus, a class mask. `Filter::Plane(alpha)` alone is `SELECT … FROM t`
    /// with no `WHERE`: the table is its validity plane, and a query over
    /// every row of it lowers to zero ops.
    Plane(Mask),
    /// The fk join predicate in FACTORED form — `p.country = 3` read
    /// through `l.partner_id`, lowered to [`Pred::EqU32Via`] over the
    /// caller-supplied [`Foreign`](lance_graph_mask_risc::Foreign). A LEAF,
    /// like [`Filter::Cmp`] / [`Filter::Plane`]: `Pred::EqU32Via` already
    /// carries its own `under`, so this lowers exactly the way
    /// [`Filter::Cmp(col, Cmp::EqU32(v))`](Cmp::EqU32) lowers to
    /// [`Pred::EqU32`] — one `Node::Pred`, one gate, no second emitter arm.
    /// No foreign plane is ever built and no mask is ever gathered: the
    /// predicate is evaluated once per row, through the fk, in one facade
    /// pass.
    EqU32Via {
        /// The foreign-key column on THIS table.
        fk: Col,
        /// Which foreign table's value lane the fk resolves into.
        key: ForeignLane,
        /// The value the resolved lane entry must equal.
        v: u32,
    },
    /// `lo <= f.v <= hi` read through the fk, signed: the ordered sibling of
    /// [`Filter::EqU32Via`], lowered to [`Pred::RangeI32Via`]. An fk that
    /// names no foreign row is in no range, so [`Filter::Not`] of this keeps
    /// such rows; for "outside the range" use the two outer ranges.
    RangeI32Via {
        /// The foreign-key column on THIS table.
        fk: Col,
        /// Which foreign table's `i32` value lane the fk resolves into.
        key: ForeignLane,
        /// The least value kept.
        lo: i32,
        /// The greatest value kept; `lo > hi` keeps nothing.
        hi: i32,
    },
    /// The fk SEMIJOIN — `EXISTS(SELECT 1 FROM foreign f WHERE f.rid =
    /// this.fk AND <pred on f>)`, lowered to [`MaskOp::Gather`] over the
    /// caller-supplied [`Foreign`](lance_graph_mask_risc::Foreign). A LEAF,
    /// like [`Filter::Cmp`] / [`Filter::Plane`]: it composes with
    /// `And`/`Or`/`Not` normally, and both [`lower`] and [`lower_fused`]
    /// treat it as opaque — the fuser never looks inside it, it only sees
    /// the scratch slot its `Gather` wrote (or, when `lower_fused` gives it
    /// its own slot, `AND`ed with a resident gate as a `BoolExpr::And`,
    /// exactly what happens to a gated `Cmp`).
    ///
    /// # Precondition: `foreign` names a RESIDENT plane, never a produced one
    ///
    /// `foreign` must index a plane the caller supplied in its own right —
    /// the foreign table's validity, a focus, a class mask — never a mask
    /// another `Program`'s `Keep` terminal just computed. `Gather` may
    /// survive as a masking op only when its source is already legitimate
    /// resident state, its output is tile-local, and no dynamically-created
    /// population mask feeds it; a `Keep`-then-`Gather` pipeline across two
    /// programs is exactly the forbidden shape — see [`Filter::EqU32Via`]
    /// for the factored form that reads the foreign predicate directly and
    /// needs no such mask at all.
    Semijoin {
        /// The foreign-key column on THIS table.
        fk: Col,
        /// Which foreign table's RESIDENT kept plane the fk resolves into.
        foreign: ForeignPlane,
    },
    /// `a <cmp> b` over two signed `i32` columns of THIS table, row by row
    /// ([`Pred::GtI32Lanes`] and its siblings). A leaf like [`Filter::Cmp`],
    /// and a variant of its own rather than a [`Cmp`] because it reads two
    /// columns: a NULL in either makes it UNKNOWN, so [`Filter::sql_where`]
    /// gates it on both validity planes.
    ///
    /// Unlike a comparison with a constant it reads both lanes at every row;
    /// a gate masks the result and skips nothing.
    Lanes {
        /// The left column.
        a: Col,
        /// The relation.
        cmp: LaneCmp,
        /// The right column.
        b: Col,
    },
    /// Every child must hold.
    And(Vec<Filter>),
    /// Some child must hold.
    Or(Vec<Filter>),
    /// The child must not hold.
    Not(Box<Filter>),
}

impl Filter {
    /// `col <cmp>` — the leaf builder, so call sites read as the query does.
    pub fn cmp(col: Col, cmp: Cmp) -> Self {
        Filter::Cmp(col, cmp)
    }

    /// `a > b` over two `i32` columns; see [`Filter::Lanes`].
    pub fn gt_lanes(a: Col, b: Col) -> Self {
        let cmp = LaneCmp::GtI32;
        Filter::Lanes { a, cmp, b }
    }

    /// `a >= b` over two `i32` columns.
    pub fn ge_lanes(a: Col, b: Col) -> Self {
        let cmp = LaneCmp::GeI32;
        Filter::Lanes { a, cmp, b }
    }

    /// `a < b` over two `i32` columns.
    pub fn lt_lanes(a: Col, b: Col) -> Self {
        Filter::gt_lanes(b, a)
    }

    /// `a <= b` over two `i32` columns.
    pub fn le_lanes(a: Col, b: Col) -> Self {
        Filter::ge_lanes(b, a)
    }

    /// `a = b` over two `i32` columns.
    pub fn eq_lanes(a: Col, b: Col) -> Self {
        let cmp = LaneCmp::EqI32;
        Filter::Lanes { a, cmp, b }
    }

    /// `a <> b` over two `i32` columns.
    pub fn ne_lanes(a: Col, b: Col) -> Self {
        Filter::negate(Filter::eq_lanes(a, b))
    }

    /// A resident plane as a predicate.
    pub fn plane(mask: Mask) -> Self {
        Filter::Plane(mask)
    }

    /// The ordered fk join leaf — see [`Filter::RangeI32Via`].
    pub fn range_i32_via(fk: Col, key: ForeignLane, lo: i32, hi: i32) -> Self {
        Filter::RangeI32Via { fk, key, lo, hi }
    }

    /// The fk join leaf, factored — see [`Filter::EqU32Via`].
    pub fn eq_u32_via(fk: Col, key: ForeignLane, v: u32) -> Self {
        Filter::EqU32Via { fk, key, v }
    }

    /// The fk semijoin leaf — see [`Filter::Semijoin`], including the
    /// precondition on `foreign`.
    pub fn semijoin(fk: Col, foreign: ForeignPlane) -> Self {
        Filter::Semijoin { fk, foreign }
    }

    /// A 16-byte strided field match AND a presence flag stored INSIDE the
    /// record, as ONE leaf: [`Cmp::MatchFacet16Strided`] with bit `bit` of
    /// byte `byte` added to `pattern` and `care`
    /// (`lance_graph_mask_risc::presence_in_record`, the PRESENCE STRIDE form
    /// of `ndarray::simd_presence`). One strided pass tests the field and its
    /// presence; the presence byte rides in the cache line the field read
    /// already loads. `pattern` / `care` all zero tests presence alone. The
    /// `Col` must name a 16-byte `LaneRef::Strided` view that covers `byte`.
    ///
    /// The same selection with presence as a resident plane beside the lane
    /// is `Filter::and([Filter::plane(presence), Filter::cmp(col, ..)])`,
    /// which lowers the match `under` the plane.
    ///
    /// # Panics
    ///
    /// If `byte >= 16` or `bit >= 8`.
    pub fn present_in_record(
        col: Col,
        pattern: [u8; 16],
        care: [u8; 16],
        byte: usize,
        bit: u8,
    ) -> Self {
        let (pattern, care) = lance_graph_mask_risc::presence_in_record(pattern, care, byte, bit);
        Filter::Cmp(col, Cmp::MatchFacet16Strided { pattern, care })
    }

    /// Conjunction.
    pub fn and(parts: impl IntoIterator<Item = Filter>) -> Self {
        Filter::And(parts.into_iter().collect())
    }

    /// Disjunction.
    pub fn or(parts: impl IntoIterator<Item = Filter>) -> Self {
        Filter::Or(parts.into_iter().collect())
    }

    /// Negation.
    ///
    /// Named `negate` rather than `not`: an inherent `not` shadows
    /// `std::ops::Not` and reads ambiguously at a call site that also uses the
    /// operator. Clippy's `should_implement_trait` is right here.
    pub fn negate(inner: Filter) -> Self {
        Filter::Not(Box::new(inner))
    }

    /// `col IN (set)` over an unsigned lane — a disjunction of equalities,
    /// which is exactly what it is; there is no IN-list kernel because none
    /// is needed. An empty set is `x IN ()`, refused at lowering for the same
    /// reason an empty `OR` is: it is that `OR`.
    pub fn in_u32(col: Col, set: impl IntoIterator<Item = u32>) -> Self {
        Filter::Or(
            set.into_iter()
                .map(|v| Filter::Cmp(col, Cmp::EqU32(v)))
                .collect(),
        )
    }

    /// `col IN (set)` over a signed lane. See [`Filter::in_u32`].
    pub fn in_i32(col: Col, set: impl IntoIterator<Item = i32>) -> Self {
        Filter::Or(
            set.into_iter()
                .map(|v| Filter::Cmp(col, Cmp::EqI32(v)))
                .collect(),
        )
    }

    /// `x IS NOT NULL`, where `valid` is `x`'s resident validity plane.
    ///
    /// The validity plane IS the NULL carrier: a row is NULL in `x` exactly
    /// when its bit in `valid` is clear, whatever its value lane holds there.
    /// This test is never UNKNOWN, so it is an ordinary plane leaf.
    pub fn is_not_null(valid: Mask) -> Self {
        Filter::Plane(valid)
    }

    /// `x IS NULL`, where `valid` is `x`'s resident validity plane. Never
    /// UNKNOWN. A table whose rows can be deleted still conjoins its liveness
    /// plane as for any other filter: a deleted row has no `x` at all.
    pub fn is_null(valid: Mask) -> Self {
        Filter::Not(Box::new(Filter::Plane(valid)))
    }

    /// This filter read as a SQL `WHERE` clause over nullable columns,
    /// returned as an ordinary two-valued filter that keeps exactly the rows
    /// for which SQL three-valued logic yields TRUE.
    ///
    /// `nullable` names each nullable column together with its resident
    /// validity plane. Nothing else carries NULL: the value lane keeps
    /// whatever payload it has at a NULL row (`0`, garbage, a stale value),
    /// and that payload never takes part in the answer. `value 0, valid 1` is
    /// a real zero; `value 0, valid 0` is NULL. There is no NULL value, no
    /// tagged representation and no second bitmap.
    ///
    /// # Why a rewrite, and why both polarities
    ///
    /// Plain lowering is two-valued: [`Filter::Not`] complements its operand.
    /// Gating a comparison on its validity plane is not enough on its own:
    /// `NOT (valid(x) AND x = 5)` holds on every NULL row, but SQL's
    /// `NOT (x = 5)` is UNKNOWN there and `WHERE` rejects it. UNKNOWN must
    /// survive composition up to the `WHERE`.
    ///
    /// Each subformula `φ` is therefore lowered to one of two masks:
    /// `T(φ)`, the rows where `φ` is TRUE, or `F(φ)`, the rows where it is
    /// FALSE. A row in neither is UNKNOWN, so `known = T ∪ F`, and the result
    /// is `T(self)`. The laws are the SQL ones:
    ///
    /// | `φ` | `T(φ)` | `F(φ)` |
    /// |---|---|---|
    /// | leaf on nullable `x` | `valid(x) ∧ leaf` | `valid(x) ∧ ¬leaf` |
    /// | `Semijoin` on nullable `fk` | `valid(fk) ∧ leaf` | `¬(valid(fk) ∧ leaf)` |
    /// | leaf on no nullable column, or a plane | `leaf` | `¬leaf` |
    /// | `NOT ψ` | `F(ψ)` | `T(ψ)` |
    /// | `ψ₁ AND … AND ψₙ` | `⋀ T(ψᵢ)` | `⋁ F(ψᵢ)` |
    /// | `ψ₁ OR … OR ψₙ` | `⋁ T(ψᵢ)` | `⋀ F(ψᵢ)` |
    ///
    /// Each node is visited once, and `NOT` only flips polarity, so the
    /// rewrite is linear in the size of `self`. The
    /// output is built from the same `Cmp` / `Plane` / `And` / `Or` / `Not`
    /// leaves the input uses, so [`lower`] and [`lower_fused`] run it with no
    /// new op, and a `valid(x)` conjunct is an ordinary resident-plane gate
    /// that the survivor skip uses.
    ///
    /// # Which leaves are nullable
    ///
    /// - [`Filter::Cmp`]: nullable when its column is listed. That includes
    ///   [`Cmp::Range`]: the executor reads only the row ordinal, but the
    ///   range stands for a comparison on its provenance lane, so a NULL in
    ///   that lane is UNKNOWN there too and the range is gated on its
    ///   validity.
    /// - [`Filter::Lanes`]: nullable when EITHER column is listed, and gated on
    ///   the validity plane of each one that is.
    /// - [`Filter::EqU32Via`] and [`Filter::RangeI32Via`]: nullable when the
    ///   `fk` is listed. It is a comparison of `f.v` through the fk, and a NULL fk reaches no foreign
    ///   row, so the comparison is UNKNOWN there: `T = valid(fk) ∧ leaf`,
    ///   `F = valid(fk) ∧ ¬leaf`.
    /// - [`Filter::Semijoin`]: NOT three-valued. It is
    ///   `EXISTS(SELECT 1 FROM foreign f WHERE f.rid = this.fk AND …)`, and with
    ///   a NULL fk the inner `f.rid = NULL` matches no row, so `EXISTS` is
    ///   FALSE — known, never UNKNOWN. Its `Gather` would still read the
    ///   foreign plane at the NULL row's stale payload, so a listed `fk` is
    ///   gated without becoming UNKNOWN: `T = valid(fk) ∧ leaf`,
    ///   `F = ¬(valid(fk) ∧ leaf)`.
    /// - A NULL in the FOREIGN value lane is not modelled here.
    /// - [`Filter::Plane`]: never nullable. A plane is a known Boolean, which
    ///   is what makes [`Filter::is_null`] / [`Filter::is_not_null`] exact.
    ///
    /// A filter that reads no listed column comes back unchanged, so a
    /// non-nullable query lowers to exactly the program it lowered to
    /// before. A subtree that reads no listed column is reused as written.
    ///
    /// Out of scope here: a NULL literal (`x = NULL`, `x NOT IN (1, NULL)`),
    /// `COALESCE`/`NULLIF`, and nullable arithmetic. Aggregates are
    /// unchanged: `COUNT(x)`, `SUM(x)` and the rest still take `valid(x)` in
    /// their filter, as before.
    pub fn sql_where(&self, nullable: &[(Col, Mask)]) -> Filter {
        self.rewrite(nullable, true).unwrap_or_else(|| self.clone())
    }

    /// `Some(T(self))` when `want_true`, else `Some(F(self))`; `None` when
    /// this subtree reads no nullable column, so it is two-valued and the
    /// caller reuses it as written. Each node is visited once, so the
    /// rewrite is linear even down a long `NOT` chain. See
    /// [`Filter::sql_where`].
    fn rewrite(&self, nullable: &[(Col, Mask)], want_true: bool) -> Option<Filter> {
        match self {
            Filter::Not(inner) => inner.rewrite(nullable, !want_true),
            Filter::And(parts) | Filter::Or(parts) => {
                let mapped: Vec<Option<Filter>> = parts
                    .iter()
                    .map(|p| p.rewrite(nullable, want_true))
                    .collect();
                if mapped.iter().all(Option::is_none) {
                    return None;
                }
                let mapped = mapped
                    .into_iter()
                    .zip(parts)
                    .map(|(m, p)| m.unwrap_or_else(|| p.polar(want_true)))
                    .collect();
                // `T` keeps the connective and `F` takes its De Morgan dual.
                Some(match (self, want_true) {
                    (Filter::And(_), true) | (Filter::Or(_), false) => Filter::And(mapped),
                    _ => Filter::Or(mapped),
                })
            }
            leaf => {
                let valid = leaf.leaf_validity(nullable);
                if valid.is_empty() {
                    return None;
                }
                let gate = |leaf: Filter| {
                    let planes = valid.iter().map(|&m| Filter::Plane(m));
                    Filter::And(planes.chain([leaf]).collect())
                };
                // `EXISTS` over a NULL fk is FALSE, not UNKNOWN: gate the
                // leaf, then complement the gated leaf for `F`.
                Some(match leaf {
                    Filter::Semijoin { .. } => gate(leaf.clone()).polar(want_true),
                    _ => gate(leaf.polar(want_true)),
                })
            }
        }
    }

    /// `self` when `want_true`, else `NOT self` — a two-valued subtree's `T`/`F`.
    fn polar(&self, want_true: bool) -> Filter {
        if want_true {
            self.clone()
        } else {
            Filter::Not(Box::new(self.clone()))
        }
    }

    /// The validity planes of the nullable columns this LEAF reads, each once.
    fn leaf_validity(&self, nullable: &[(Col, Mask)]) -> Vec<Mask> {
        let (first, second) = match *self {
            Filter::Cmp(col, _) => (col, None),
            Filter::Lanes { a, b, .. } => (a, Some(b)),
            Filter::EqU32Via { fk, .. }
            | Filter::RangeI32Via { fk, .. }
            | Filter::Semijoin { fk, .. } => (fk, None),
            Filter::Plane(_) | Filter::And(_) | Filter::Or(_) | Filter::Not(_) => return vec![],
        };
        let mut valid = Vec::new();
        for col in [Some(first), second].into_iter().flatten() {
            if let Some(&(_, m)) = nullable.iter().find(|(c, _)| *c == col) {
                if !valid.contains(&m) {
                    valid.push(m);
                }
            }
        }
        valid
    }

    /// An `AND` whose children are ordered by how much of the gate each one
    /// KILLS — the V3 answer to DuckDB's `AdaptiveFilter`, and deliberately
    /// not DuckDB's algorithm.
    ///
    /// `parts` is `(skip_score, child)`; children sort by DESCENDING score,
    /// stably, so equal scores keep the caller's order.
    ///
    /// # Why the score is dead WORDS and not selectivity
    ///
    /// DuckDB orders conjunction terms by a static selectivity heuristic and
    /// then adapts by measured RUNTIME (`adaptive_filter.cpp`: swap two
    /// neighbours, measure 10 iterations, keep if mean runtime dropped). It
    /// can rank that way because there term `k` runs only on the survivors of
    /// `1..k-1` — a selective term
    /// first literally shrinks the input. In V3 a predicate sweep costs the
    /// full column wherever it sits, so ordering can only pay by AVOIDANCE:
    /// the survivor skip drops a 64-row WORD when the gate has no survivor in
    /// it — and a 256-row block (four words, the OGAR tier tile's 2-nibble
    /// cell) is the coarser unit an executor may skip in; on scattered
    /// survivors the two units disagree, so the probe reports both. A `u8:u8`
    /// rail itself is neither: it is the exact row ADDRESS of a 64k table —
    /// 256 × 256, every value a row, no remainder — not a mask and not a skip
    /// unit (operator, 2026-09-15: *"64k sind 2 byte … für Maske über 64k als
    /// Fläche bräuchte es entsprechend mehr"*). The matrix (row A1) said so
    /// and required the measurement before any port.
    /// `examples/adaptive_order_probe.rs` is that measurement, over 65,536
    /// rows, five conjuncts, all 120 orderings, four regimes, in both units:
    ///
    /// | regime | survivors | words, worst → best order | 256-row blocks, worst → best |
    /// |---|---|---|---|
    /// | permissive | 94.3 % | **0.00 % → 0.00 %** | 0.00 % → 0.00 % |
    /// | moderate | 21.8 % | **0.00 % → 0.00 %** | 0.00 % → 0.00 % |
    /// | selective | 0.055 % | 5.66 % → **80.66 %** (14.2×) | 0.00 % → **61.91 %** |
    /// | clustered (an address prefix: one block) | 0.177 % | 0.00 % → **99.61 %** | 0.00 % → **99.61 %** |
    ///
    /// (An earlier run cut the clustered prefix at `/50` — the radius at which
    /// the word-skip saturates: one live word, 31 survivors, 99.90 % =
    /// 1023/1024. The radius is stepless — the operator's V3 variant masks a
    /// unit by its own facet × a distance from root of 0–96 bits — and the
    /// probe's sweep walks 40..=56.)
    ///
    /// Two findings, and a third that is a correction rather than a result.
    ///
    /// **Order does move the skip fraction, so A1 is not ELIMINATE** — but
    /// only where there is anything to skip. At 21.8 % survival with
    /// survivors SCATTERED, a 64-row word is all-dead with probability
    /// `0.78163^64 ≈ 1.4e-7`, so NO ordering skips anything and the whole
    /// question is moot. Word granularity needs the accumulator to die in
    /// whole words, not merely to be small — scattering is the condition,
    /// not density, and a dense-but-contiguous population has plenty of dead
    /// words.
    ///
    /// **Which means selectivity cannot tell you WHETHER reordering is worth
    /// anything.** The clustered regime has three times the selective
    /// regime's survivors — 116 against 36 rows — and skips MORE, not less:
    /// 99.61 % against 80.66 % of words, 99.61 % against 61.91 % of blocks,
    /// because one conjunct's survivors fill one block and the other's are
    /// scattered. Ranked by selectivity the two come out backwards; a
    /// selectivity-only cost model cannot separate those two cases. And in
    /// the 256-row block unit the selective regime's written order skips NOTHING
    /// (232 dead words, 0 dead blocks): scattered survivors leave no block
    /// empty until the two selective conjuncts have run. That is also why V3 has this lever at all: an address
    /// prefix selects a contiguous subtree ([`Filter::prefix_u64`]), which is
    /// the clustered row of that table.
    ///
    /// Note what that does NOT say. An earlier version of this paragraph read
    /// *"rank by selectivity and those two look the same; rank by DEAD WORDS
    /// and they do not"* — a claim about the right SORT KEY. The probe does
    /// not support it: it enumerates all 120 permutations and reports
    /// min/max, never computing a selectivity-ranked order, never computing a
    /// dead-word-ranked order, never comparing two ranking rules, and never
    /// calling this function. Whether dead words is the better key to sort by
    /// is **untested**; what is measured is the between-regime diagnostic
    /// above.
    ///
    /// # Why the score is the CALLER's, and why there is no hill-climb
    ///
    /// The shipped surface of this crate builds programs and never evaluates
    /// one, so there is no point at which it could measure a score; it comes
    /// from a previous execution the caller ran.
    ///
    /// DuckDB's adjacent-transposition hill-climb is not ported — **and the
    /// reason first given here was measured FALSE, so it is worth stating
    /// correctly.** The claim was that "the quantity being optimised is a step
    /// function of clustering … so a local search over adjacent swaps is
    /// exploring the wrong landscape". The probe walks the clustered
    /// regime's prefix term through every index (its `term 0 at index` line)
    /// and prints `[4080, 3060, 2040, 1020, 0]` words — adjacent deltas all
    /// exactly `-1020` — and `[1020, 765, 510, 255, 0]` blocks, deltas
    /// `-255`: a monotone linear ramp in both units, because the prefix
    /// term's mask is one live block of 256 (four live words of 1024) and
    /// each gated position past it skips the other 255 blocks. Every forward
    /// adjacent swap improves it by the same amount. That is the friendliest
    /// possible hill-climb landscape, not the wrong one.
    ///
    /// The step-like behaviour is BETWEEN regimes (does this conjunction
    /// contain a clustered term at all); the search space is WITHIN one
    /// permutation set. The original argument reasoned from the first to the
    /// second.
    ///
    /// The real reason is narrower: this crate never executes, so there is no
    /// runtime for a hill-climb to measure. Whether a consumer that DOES
    /// execute should run one is unanswered here — and DuckDB's loop adapts
    /// on measured RUNTIME, seeded from a static selectivity heuristic, not
    /// on measured selectivity, so the comparison would have to be against
    /// that.
    ///
    /// # This lever is INERT on a conjunction that carries a resident plane
    ///
    /// Measured, and it is the price of the `emit_gated` fix in `b7e6cef`:
    /// once an `AND` carries a plane, every `Pred` inside it gates on that
    /// same FIXED plane regardless of position, so the skipped-word count is
    /// order-independent and this ordering buys exactly zero. Plane-free
    /// conjunctions are unaffected — their preds still chain on the running
    /// accumulator, which is where `adaptive_order_probe` measured the lever
    /// and the only place it claims one. Since the crate's own headline shape
    /// (`Filter::Plane(alpha)` = `SELECT … FROM t`) IS planed, that is most
    /// real queries. Recorded as `ISS-QUACK-AND-BY-SKIP-IS-INERT-UNDER-A-PLANE`
    /// with the measurement and the way out.
    ///
    /// # One caveat, because it is a real override
    ///
    /// When this `AND` also carries a resident plane that the gate walk
    /// DROPS as implied, a child whose result is a subset of that plane is
    /// rotated to the front regardless of score, so the ordering here applies
    /// among the children the rotation leaves alone.
    ///
    /// ⊘ That rotation was called "a correctness requirement, not a
    /// preference" until 2026-09-15. It WAS one before the `emit_gated` fix;
    /// afterwards the plane gates every child wherever it sits, so what the
    /// rotation still buys is SLOT ECONOMY (a plane first makes the
    /// accumulator a plane operand, costing no scratch slot: 1 vs 2 on
    /// `alpha AND focus AND v < 50`). Disable-verified — rotation removed,
    /// 120,000 differential cases, 65,919 of them planed, zero divergences, on
    /// a harness proven able to see this class of regression by restoring the
    /// pre-fix gate line and watching it fail 2,668 of the same cases.
    pub fn and_by_skip(parts: impl IntoIterator<Item = (u32, Filter)>) -> Self {
        let mut scored: Vec<(u32, Filter)> = parts.into_iter().collect();
        // `sort_by_key` is stable, so equal scores keep the caller's order
        // rather than being permuted by an implementation detail. `Reverse`
        // rather than a reversed comparator: a stable sort over a reversed KEY
        // keeps ties in caller order, while reversing the COMPARISON of a
        // stable sort would too — but clippy rejects the latter spelling, and
        // the two are only equivalent because the key is `Copy`.
        scored.sort_by_key(|&(score, _)| Reverse(score));
        Filter::And(scored.into_iter().map(|(_, f)| f).collect())
    }

    /// Rows whose 32-bit address lane starts with the top `bits` of `prefix` —
    /// the operator SQL has no name for and the V3 address was built around.
    ///
    /// # Why this is not just another equality
    ///
    /// On an address-ordered lane a prefix names a CONTIGUOUS RANGE: every row
    /// under one trie node is `2^(32 - bits)` consecutive addresses. DuckDB
    /// arrives at the same shape and then discards it — `SequenceVector`
    /// compresses a range to three scalars (`vector.cpp:498-500`) and
    /// `ToUnifiedFormat` flattens it to N materialised values before any kernel
    /// runs (`vector.cpp:461-465`), after which `DataChunk::Slice` re-manufactures
    /// the range as a per-row index loop (`data_chunk.cpp:394-397`). That round
    /// trip is the matrix's R5/R8, and it is what "better than faithful" means
    /// here: the range is kept, not rebuilt.
    ///
    /// # What this actually lowers to today, stated exactly
    ///
    /// A ternary match — a full sweep of the lane, one pass, no allocation. It
    /// is NOT yet a range WRITE. The range write is `mask_set_range`, the
    /// matrix's T1 gap G6. ~~and it is absent from `ndarray::simd`; per the
    /// missing-capability STOP rule a consumer does not hand-roll it one layer
    /// up, so this crate spells the PREDICATE and waits for the primitive.~~
    /// ⊘ STRUCK — that clause is false as of the note below, which says the
    /// opposite; it is kept struck rather than deleted so the reason the
    /// lowering was once blocked stays legible. The STOP rule still applies;
    /// what changed is that the capability is no longer missing.
    ///
    /// ⊘ 2026-09-17 (`ISS-MASK-RISC-HAD-NO-RANGE-OP`): both halves of that
    /// paragraph have moved. `mask_set_range` IS on `ndarray::simd`
    /// (`simd_masking_ops.rs`), and mask-risc now names it —
    /// `Pred::Range { lo, hi }`, validated `lo <= hi <= n_rows`, gate-aware.
    /// What this crate still lacks is the one thing the IR deliberately does
    /// not carry: whether the lane is ADDRESS-ORDERED. A prefix is a range
    /// only on an ordered lane, and `Filter` has no ordering evidence to
    /// lower on, so this still lowers to the sweep. The lowering waits on
    /// the planner's ordering knowledge now, not on any primitive.
    ///
    /// That the primitive is real rather than wished for is the harvest's
    /// evidence, not this crate's opinion: DuckDB's own bit-plane carries
    /// `TemplatedValidityMask::SetRangeInvalid` (`validity_mask.hpp`, harvested
    /// 2026-09-14 from the headers) — the same packed-`u64` representation V3
    /// uses, with the range operation already on it.
    ///
    /// `bits` is clamped to 32; `bits == 0` matches every row (care is empty),
    /// which is the honest reading of "no significant bits" rather than an
    /// error, and `bits == 32` matches exactly one address.
    pub fn prefix_u32(col: Col, prefix: u32, bits: u32) -> Self {
        let care = match bits.min(32) {
            0 => 0,
            b => u32::MAX << (32 - b),
        };
        Filter::Cmp(
            col,
            Cmp::MatchU32 {
                pattern: prefix & care,
                care,
            },
        )
    }

    /// [`Filter::prefix_u32`] over a 64-bit address lane.
    ///
    /// This is the one that reaches the canonical GUID's own prefix: classid,
    /// then HEEL/HIP/TWIG, each a nibble-addressed tier of the cascade. A
    /// `bits` that lands on a tier boundary selects exactly that subtree.
    pub fn prefix_u64(col: Col, prefix: u64, bits: u32) -> Self {
        let care = match bits.min(64) {
            0 => 0,
            b => u64::MAX << (64 - b),
        };
        Filter::Cmp(
            col,
            Cmp::MatchU64 {
                pattern: prefix & care,
                care,
            },
        )
    }

    /// **The witnessed prefix → bound lowering (D-DIAMOND-1 R2).**
    ///
    /// A [`SemanticPrefix`] over a facet lane lowers to ONE of two folds:
    ///
    /// - **bound** — `Some((lane, witness))` and
    ///   [`SealedFacetLane::bound`] validates the witness against the lane:
    ///   the prefix is the contiguous row range `[lo, hi)` and the filter is a
    ///   single [`Cmp::Range`] (`mask_set_range`, no per-row compare);
    /// - **sweep** — no witness, or a witness the lane rejects: the filter is
    ///   the [`Cmp::MatchU64`] ternary match over the two semantic `u64`
    ///   planes ([`FacetCascade::semantic_u64_halves`]): `hi_col` carries
    ///   tiles 0..4 and `lo_col` tiles 4..8, so a prefix of `d` tiles is
    ///   `care = u64::MAX << (64 − 16·d)` on `hi_col`, plus the same on
    ///   `lo_col` for `d > 4`. Depth 0 matches every row.
    ///
    /// The two lower the SAME predicate (the planes order exactly as the
    /// tuple — tested in the contract), so a caller can run either and the
    /// probe can time both. **This function never infers ordering**: it
    /// cannot see column placement or schema, only a witness storage minted,
    /// and a rejected witness is reported, never silently accepted.
    ///
    /// `lane_col` is the column the range is bound on (provenance on the
    /// `Range` leaf).
    ///
    /// # Precondition the caller owns — not checked here
    ///
    /// A `Bound` lowering emits `[lo, hi)` as ORDINALS IN THE SEALED LANE'S
    /// ORDER. `SealedFacetLane::seal` sorts its own private key vector; if the
    /// `Planes` the program executes over are in their original order, or come
    /// from any other same-sized lane, the range selects unrelated rows. The
    /// witness attests the LANE, not the execution row order; `lane_col` is
    /// provenance only, and `Pred::Range` reads no lane at all, so nothing in
    /// this crate or in `mask-risc` can detect the mismatch.
    ///
    /// **The caller must guarantee that the planes are the sealed lane's rows
    /// in the sealed lane's order** — i.e. apply the seal's permutation to
    /// every aligned plane, or seal from planes already in that order. To make
    /// a violation detectable one level up, [`PrefixLowering::Bound`] carries
    /// the lane's `version` and order-sensitive `digest`; an execution layer
    /// that knows its own row order should check them before running the
    /// range. Tracked as `ISSUES.md`
    /// `ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER` — sealing does not yet
    /// expose the permutation, so today this is a documented obligation with
    /// carried evidence, not an enforced invariant.
    #[must_use]
    pub fn prefix_facet(
        witnessed: Option<(&SealedFacetLane, &OrderedLaneWitness)>,
        lane_col: Col,
        hi_col: Col,
        lo_col: Col,
        prefix: &SemanticPrefix,
    ) -> (Self, PrefixLowering) {
        let sweep = |how: PrefixLowering| {
            let (p_hi, p_lo) = prefix.lo_key().semantic_u64_halves();
            let d = u32::from(prefix.depth());
            let f = if d <= 4 {
                Filter::prefix_u64(hi_col, p_hi, 16 * d)
            } else {
                Filter::And(vec![
                    Filter::prefix_u64(hi_col, p_hi, 64),
                    Filter::prefix_u64(lo_col, p_lo, 16 * (d - 4)),
                ])
            };
            (f, how)
        };
        match witnessed {
            None => sweep(PrefixLowering::SweepNoWitness),
            Some((lane, w)) => match lane.bound(w, prefix) {
                Ok((lo, hi)) => (
                    Filter::Cmp(lane_col, Cmp::Range { lo, hi }),
                    PrefixLowering::Bound {
                        lo,
                        hi,
                        lane_version: w.version(),
                        lane_digest: w.digest(),
                    },
                ),
                Err(e) => sweep(PrefixLowering::SweepInvalidWitness(e)),
            },
        }
    }

    /// **The aperture → bound lowering.** A [`SemanticAperture`] is the
    /// byte- or bit-granular form of a facet prefix: a HHTL partial mask
    /// ("HEEL + HIP, TWIG free", "rail 0's coarse byte") that a whole-tile
    /// [`SemanticPrefix`] cannot state.
    ///
    /// - a **prefix** aperture (care is a run of ones from the coarse end, in
    ///   semantic order) selects a closed key interval. Under a witness the
    ///   sealed lane validates, it lowers to a single [`Cmp::Range`] — no row is
    ///   compared; otherwise to the sweep, with the reason
    ///   ([`ApertureLowering::Prefix`]);
    /// - an aperture **with a hole** is a predicate, not an interval, and
    ///   always sweeps ([`ApertureLowering::SweepNotAPrefix`]).
    ///
    /// The sweep is the [`Cmp::MatchU64`] ternary match over the two semantic
    /// `u64` planes (`hi_col`, `lo_col`), one per half the care touches; an
    /// empty care matches every row. The precondition on
    /// [`Filter::prefix_facet`] applies unchanged: a `Range` is ordinals in the
    /// sealed lane's order, and the planes must be in that order.
    #[must_use]
    pub fn aperture_facet(
        witnessed: Option<(&SealedFacetLane, &OrderedLaneWitness)>,
        lane_col: Col,
        hi_col: Col,
        lo_col: Col,
        aperture: &SemanticAperture,
    ) -> (Self, ApertureLowering) {
        let sweep = || {
            let ((p_hi, p_lo), (c_hi, c_lo)) = aperture.semantic_halves();
            let leg = |col, pattern, care| Filter::Cmp(col, Cmp::MatchU64 { pattern, care });
            match (c_hi != 0, c_lo != 0) {
                (_, false) => leg(hi_col, p_hi, c_hi),
                (false, true) => leg(lo_col, p_lo, c_lo),
                (true, true) => Filter::And(vec![leg(hi_col, p_hi, c_hi), leg(lo_col, p_lo, c_lo)]),
            }
        };
        Self::aperture_with(witnessed, lane_col, aperture, sweep)
    }

    /// [`Filter::aperture_facet`] with the sweep read IN PLACE from the stored
    /// facet bytes, so a caller that holds only `NodeRow` bytes (or any record
    /// carrying a facet at a fixed offset) never extracts the semantic planes.
    ///
    /// `classid_col` must name a `LaneRef::Strided` view at the facet's first
    /// byte (the little-endian `facet_classid`), and `tiers_col` one four bytes
    /// later (the 12 tier bytes, `[t0.lo, t0.hi, …]`). Two views over the same
    /// buffer. The sweep is `EqU32Strided` on the classid plus
    /// `MatchFacetStrided` on the tiers, each included only when the aperture
    /// cares about that part.
    ///
    /// Returns `None` when the aperture cares about only PART of the classid:
    /// the strided classid reader is an equality, and there is no strided u32
    /// ternary match to express the rest. Such an aperture lowers through
    /// [`Filter::aperture_facet`] instead. The bound path and its report are
    /// the same as there.
    #[must_use]
    pub fn aperture_facet_strided(
        witnessed: Option<(&SealedFacetLane, &OrderedLaneWitness)>,
        lane_col: Col,
        classid_col: Col,
        tiers_col: Col,
        aperture: &SemanticAperture,
    ) -> Option<(Self, ApertureLowering)> {
        let p = aperture.pattern().to_bytes();
        let c = aperture.care().to_bytes();
        let class_care = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let class_leg = match class_care {
            0 => None,
            u32::MAX => Some(Filter::Cmp(
                classid_col,
                Cmp::EqU32Strided(u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            )),
            _ => return None,
        };
        let mut pattern = [0u8; 12];
        let mut care = [0u8; 12];
        pattern.copy_from_slice(&p[4..16]);
        care.copy_from_slice(&c[4..16]);
        let tier_leg = Filter::Cmp(tiers_col, Cmp::MatchFacetStrided { pattern, care });
        let sweep = || match (&class_leg, care.iter().any(|&b| b != 0)) {
            (Some(cl), true) => Filter::And(vec![cl.clone(), tier_leg.clone()]),
            (Some(cl), false) => cl.clone(),
            // An empty care matches every row: the tier match with no cared
            // byte is that predicate.
            (None, _) => tier_leg.clone(),
        };
        Some(Self::aperture_with(witnessed, lane_col, aperture, sweep))
    }

    /// The bound-or-sweep decision shared by the aperture lowerings: a prefix
    /// aperture under a validated witness becomes one `Cmp::Range`; anything
    /// else takes `sweep()`, and the report says why.
    fn aperture_with(
        witnessed: Option<(&SealedFacetLane, &OrderedLaneWitness)>,
        lane_col: Col,
        aperture: &SemanticAperture,
        sweep: impl Fn() -> Filter,
    ) -> (Self, ApertureLowering) {
        if aperture.prefix_bits().is_none() {
            return (sweep(), ApertureLowering::SweepNotAPrefix);
        }
        let how = match witnessed {
            None => PrefixLowering::SweepNoWitness,
            Some((lane, w)) => match lane.bound_aperture(w, aperture) {
                Ok(Some((lo, hi))) => {
                    return (
                        Filter::Cmp(lane_col, Cmp::Range { lo, hi }),
                        ApertureLowering::Prefix(PrefixLowering::Bound {
                            lo,
                            hi,
                            lane_version: w.version(),
                            lane_digest: w.digest(),
                        }),
                    );
                }
                // `prefix_bits` was checked above, so a prefix always has an
                // interval; kept total rather than unreachable.
                Ok(None) => return (sweep(), ApertureLowering::SweepNotAPrefix),
                Err(e) => PrefixLowering::SweepInvalidWitness(e),
            },
        };
        (sweep(), ApertureLowering::Prefix(how))
    }
}

/// How [`Filter::aperture_facet`] lowered a facet aperture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApertureLowering {
    /// The aperture's care is a prefix run in semantic order, so it is the
    /// same question as a facet prefix: bound to a [`Cmp::Range`] under a
    /// validated witness, otherwise swept. The inner value says which, exactly
    /// as [`Filter::prefix_facet`] reports it.
    Prefix(PrefixLowering),
    /// The care has a hole (e.g. a content byte without the address bytes
    /// above it): the matches are not an interval of any order, so the
    /// aperture is swept whatever witness is offered.
    SweepNotAPrefix,
}

/// Why a query could not be lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LowerError {
    /// An `And`/`Or` with no children. Refused rather than folded to a
    /// constant: an empty conjunction is `true` and an empty disjunction is
    /// `false`, and a caller that built one by accident wants to hear about it
    /// rather than receive whichever identity this crate happened to pick.
    EmptyJunction,
    /// The program would need more scratch slots than a `u16` can name.
    TooManySlots {
        /// The count that overflowed.
        needed: usize,
    },
    /// A `GROUP BY` asked for [`Agg::BlendI32`]. Every group program writes
    /// the WHOLE `out` slice, so K groups would leave the last group's blend
    /// and silently discard K − 1 — refused rather than answered wrongly.
    GroupedBlend,
    /// A `HAVING` predicate names an aggregate index the plan does not
    /// carry, or the plan carries no aggregate at all.
    HavingAggOutOfRange {
        /// The index named.
        index: usize,
        /// How many aggregates the plan carries.
        aggs: usize,
    },
    /// A grouped plan over an empty group universe (`groups == 0`). Every
    /// sink program must run with an `Out::I64` of exactly `groups` slots, and
    /// the executor refuses a zero-length sink — so the plan would be
    /// unexecutable. Refused here, where the caller can see why.
    EmptyGroupUniverse,
    /// [`lower_sel`] was given a query that is not one of the two shapes a
    /// position selection admits.
    NotASelectionFold,
}

impl core::fmt::Display for LowerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LowerError::EmptyJunction => {
                write!(f, "an AND/OR with no children has no non-arbitrary meaning")
            }
            LowerError::TooManySlots { needed } => {
                write!(f, "needs {needed} scratch slots; the address space is u16")
            }
            LowerError::GroupedBlend => {
                write!(f, "a blend writes the whole output; it cannot be grouped")
            }
            LowerError::HavingAggOutOfRange { index, aggs } => {
                write!(f, "HAVING names aggregate {index}; the plan carries {aggs}")
            }
            LowerError::EmptyGroupUniverse => {
                write!(f, "a grouped plan needs at least one group (groups == 0)")
            }
            LowerError::NotASelectionFold => {
                write!(
                    f,
                    "a position selection admits only SUM(i32) and COUNT(i32 > t)"
                )
            }
        }
    }
}

/// `LowerError` is public, so it must be usable as an error: without this a
/// caller cannot `?` it into `Box<dyn Error>` and no wrapper can surface it
/// through `source()`. Empty body — the variants carry no nested cause — which
/// is the shape eight sibling crates already use (`cognitive-shader-driver`,
/// `elixir-template`, `lance-graph-callcenter`, …).
impl std::error::Error for LowerError {}

/// What a query asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agg {
    /// How many rows survive the filter.
    Count,
    /// Whether any row survives.
    Any,
    /// Whether every row survives.
    All,
    /// Σ over a signed lane, restricted to surviving rows.
    SumI32(Col),
    /// min over surviving rows.
    MinI32(Col),
    /// max over surviving rows.
    MaxI32(Col),
    /// The surviving rows themselves — projection. Nothing is reduced and
    /// nothing is copied: the result is the final mask
    /// ([`Terminal::Keep`]), and the projected columns are the resident
    /// lanes the caller already holds. The one materialiser is
    /// `lance_graph_mask_risc::materialize_rows`, and it is the caller's
    /// to invoke.
    Rows,
    /// `CASE WHEN filter THEN then ELSE els END` — written per row into a
    /// caller-supplied `out` slice, no compaction ([`Terminal::BlendI32`]).
    BlendI32 {
        /// The lane read where the filter holds.
        then: Col,
        /// The lane read where it does not.
        els: Col,
    },
    /// The one-to-many hop back AS THE DEMANDED RESULT: for every surviving
    /// row, sets bit `fk[row]` of a caller-supplied `Out::Mask` buffer of
    /// `words_for(out_rows)` — `Terminal::ScatterOrU32`. Legal only when
    /// that target mask IS what the query asks for (a `hop`). A query that
    /// asks for a COUNT over the targets is [`Agg::CountDistinctU32`] /
    /// [`Agg::CountDistinctOrderedU32`]; handing this mask to a second
    /// program is the forbidden population intermediate.
    ScatterOrU32 {
        /// The foreign-key column naming the target row on the OTHER table.
        fk: Col,
        /// The target table's row count — the caller's `Out::Mask` buffer
        /// must be exactly `words_for(out_rows)` long.
        out_rows: u32,
    },
    /// `COUNT(DISTINCT key)` — `Terminal::CountKeyRunsU32`, two words of
    /// state, `Out::None`. The physical precondition is a key lane stored
    /// in KEY ORDER — non-decreasing over EVERY row, selected or not (the
    /// address order a projection stores a child population under its
    /// parent); the executor ENFORCES it in the fold's own pass and refuses
    /// a lane out of order with `ExecError::LaneNotOrdered`, so a wrong
    /// count is impossible. ORDERED, not merely "clustered": contiguity of
    /// equal keys is not O(1)-checkable, order is. Quack cannot see lanes, so it does not pre-judge:
    /// the lowering always succeeds and the refusal is physical. There is
    /// deliberately NO other spelling of exact DISTINCT here — an
    /// unordered physical layout is a lowering limitation, not permission
    /// to fold through a population seen-set (`Terminal::ScatterCountU32`
    /// is held, never emitted).
    CountDistinctOrderedU32 {
        /// The key column (`u32`), stored in key order.
        key: Col,
    },
    /// The one-terminal `GROUP BY key SUM(val)` — `Terminal::GroupSumI32`,
    /// ONE program instead of `lower_group_by`'s K. The caller supplies an
    /// `Out::I64` buffer whose length IS the group universe; a `key` at or
    /// past that length is dropped, not an error (the same zero-fallback
    /// `Agg::ScatterOrU32`'s out-of-range fk gets).
    GroupSumI32 {
        /// The group key column (`u32`).
        key: Col,
        /// The value column summed per group.
        val: Col,
    },
    /// The FK-KEYED `GROUP BY … SUM` — `Terminal::GroupSumViaI32`:
    /// `SUM(line.amount) GROUP BY partner.country` is `Agg::GroupSumViaI32 {
    /// fk: partner_id, key: ForeignLane(0), val: amount }` over a foreign
    /// [`ForeignLane`] carrying `partner.country`. Same zero-fallback at
    /// BOTH hops as [`Agg::GroupSumI32`]'s single-hop drop (an fk naming no
    /// foreign row, or a resolved key at or past the group universe, are
    /// both dropped, not errors). The indirection is fused — no remapped
    /// key lane is ever materialised.
    GroupSumViaI32 {
        /// The foreign-key column on THIS table.
        fk: Col,
        /// The group key column on the FOREIGN table.
        key: ForeignLane,
        /// The value column summed per group, on THIS table.
        val: Col,
    },
    /// The rest of the one-terminal `GROUP BY` family — `COUNT(*)`,
    /// `MIN(val)`, `MAX(val)` — as ONE program
    /// (`Terminal::GroupReduce`), keyed either by a column of this table or
    /// through an fk into a foreign one. Same `Out::I64` contract as
    /// [`Agg::GroupSumI32`]: the buffer's length IS the group universe, and
    /// a key past it (or an fk naming no foreign row) is dropped. The
    /// executor seeds the buffer itself: `0` for a count, `i64::MAX` for a
    /// minimum and `i64::MIN` for a maximum, so a MIN/MAX slot still
    /// holding its seed is an empty group — SQL `NULL`. That raw buffer is
    /// internal encoding: pass it through [`normalize_group_sink`] before any
    /// code treats its slots as plain integers.
    GroupReduce {
        /// Where each row's group lives.
        key: GroupAddr,
        /// What is folded per group.
        agg: GroupAgg,
    },
}

/// Where an [`Agg::GroupReduce`] reads each row's group — the same two
/// address shapes lgj-abi's `plan_lower::GroupKey` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupAddr {
    /// A `u32` key column of this table.
    Local(Col),
    /// `key[fk[row]]`: a `u32` key column of a FOREIGN table, reached through
    /// the fk column `fk` of this one. The two hops are fused.
    Via {
        /// The foreign-key column on THIS table.
        fk: Col,
        /// The group key column on the FOREIGN table.
        key: ForeignLane,
    },
    /// `hi[row] * stride + lo[row]` — a two-column `GROUP BY` over a
    /// composite address, both `hi` and `lo` `u32` columns of this table.
    /// Fused: no composite key column is ever materialised. Same
    /// zero-fallback as [`GroupKey::Pair`]: a minor key `lo[row] >= stride`
    /// names no group and drops the row.
    Pair {
        /// The major key column (`u32`).
        hi: Col,
        /// The minor key column (`u32`), valid only in `0..stride`.
        lo: Col,
        /// The minor key's cardinality: `group = hi * stride + lo`.
        stride: u32,
    },
}

/// What an [`Agg::GroupReduce`] folds per group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupAgg {
    /// `COUNT(*)`.
    Count,
    /// `MIN(col)` over a signed column.
    MinI32(Col),
    /// `MAX(col)` over a signed column.
    MaxI32(Col),
    /// `SUM(col)` over a signed column, NULL-preserving: an empty group
    /// reads SQL `NULL`, never `0`, so a group whose values cancel stays
    /// distinguishable from a group no row reached. This is the `SUM` a
    /// `HAVING` must see; the coalescing `GROUP BY … SUM` stays
    /// [`Agg::GroupSumI32`].
    SumI32(Col),
}

impl GroupAgg {
    /// The mask-risc fold this aggregate lowers to.
    pub const fn fold(self) -> GroupFold {
        match self {
            GroupAgg::Count => GroupFold::Count,
            GroupAgg::MinI32(c) => GroupFold::MinI32(c.0),
            GroupAgg::MaxI32(c) => GroupFold::MaxI32(c.0),
            GroupAgg::SumI32(c) => GroupFold::SumSymI32(c.0),
        }
    }
}

/// One query: a filter and what to ask of the rows that pass it.
///
/// The filter is required. There is no unfiltered table in the substrate —
/// every table IS its validity plane — so "every row" is spelled
/// [`Filter::Plane`]`(alpha)`, which lowers to zero ops and reads the plane
/// straight from the terminal. (A first draft of this crate tried to spell it
/// without a plane, as a predicate over lane 0 followed by a constant
/// ternlog; that typechecked only when lane 0 happened to be `U32` — a latent
/// lane-kind bug. The plane leaf is the spelling that is correct by
/// construction.)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    /// The filter.
    pub filter: Filter,
    /// The aggregate.
    pub agg: Agg,
}

/// `GROUP BY key` over a low-cardinality unsigned key lane whose values are
/// `0..groups` — the dictionary-encoded / categorical shape.
///
/// The filter is required for the same reason [`Query`]'s is; the whole
/// table is `Filter::Plane(alpha)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupBy {
    /// Rows admitted to any group.
    pub filter: Filter,
    /// The key lane (`u32`).
    pub key: Col,
    /// Number of key values; group `g` is the rows whose key equals `g`.
    pub groups: u32,
    /// The aggregate computed per group. [`Agg::BlendI32`] is refused.
    pub agg: Agg,
}

/// The two-phase plan a [`GroupBy`] lowers to — DuckDB's pipeline break,
/// with a mask plane where the hash table would be.
///
/// The caller runs `filter` (a [`Terminal::Keep`]) through `execute_into`
/// with an `Out::Mask` buffer of `words_for(n_rows)` — the kept bits land
/// there (tiled execution never leaves them sitting in a scratch slot the
/// caller must chase down by `Value::Mask`'s operand, which for `filter`
/// names a scratch slot or, for a bare-plane filter, the plane itself),
/// presents that buffer as `planes.masks[filter_plane]`, and runs each
/// program in `groups` over the widened planes. Each group program is ONE
/// gated equality and a terminal: the key lane is compared once per group,
/// but only over the live words of the kept filter (the survivor skip), which
/// is the bitmap-index cost model rather than the hash-table one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupPlan {
    /// Phase 1: the filter, kept.
    pub filter: Program,
    /// The plane index phase 2 reads the kept filter at.
    pub filter_plane: u16,
    /// Phase 2: one program per key value, in key order.
    pub groups: Vec<Program>,
}

/// The scheduler-facing result of lowering one categorical `GROUP BY`.
///
/// Algebraic compression is attempted BEFORE physical fan-out. A caller only
/// sees a [`Forest`](Self::Forest) when no exact one-program primitive exists;
/// that residue is then free to use Rayon or any other execution policy
/// without teaching the thread scheduler semantic equivalences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupLowering {
    /// One mathematically equivalent mask-risc program replaced the K-program
    /// forest. `groups` is the demanded O(K) output width.
    Folded {
        /// The single executable program.
        program: Program,
        /// The group universe K, i.e. the required output length.
        groups: u32,
    },
    /// No exact algebraic fold exists yet; preserve the existing two-phase
    /// lowering byte-for-byte.
    Forest(GroupPlan),
}

/// Lower a query to a [`Program`], evaluating predicates in place.
///
/// # The allocation rule
///
/// Slots are assigned by a strict post-order walk, and a junction's children
/// are folded left-to-right into the FIRST child's slot. So a filter of depth
/// `d` costs `d + 1` slots, never one per leaf — which is what keeps a wide
/// conjunction from asking for a scratch arena proportional to its width. A
/// resident plane costs nothing: it is read as an operand where it stands.
///
/// # Errors
///
/// [`LowerError::EmptyJunction`] for an `And`/`Or` with no children;
/// [`LowerError::TooManySlots`] if the walk needs more than `u16::MAX + 1`.
pub fn lower(q: &Query) -> Result<Program, LowerError> {
    lower_with(&q.filter, q.agg, |node, ops| emit_inplace(node, 0, ops))
}

/// Lower a query to a [`Program`] whose Boolean skeleton is fused into
/// ternlogs.
///
/// Every comparison gets its own slot, then the fuser reduces the skeleton —
/// any subtree over three leaves is one [`MaskOp::Ternlog`]. Fewer mask passes
/// than [`lower`]; more slots, proportional to the number of comparisons.
///
/// # Errors
///
/// As [`lower`].
pub fn lower_fused(q: &Query) -> Result<Program, LowerError> {
    lower_with(&q.filter, q.agg, emit_fused)
}

/// Lower a query whose `selection` plane is supplied in POSITION form.
///
/// The query is written exactly as for [`lower`], with the selection as a
/// resident plane. This says: the consumer holds that selection as a borrowed
/// list of row positions instead of a mask, and asks for the fold to run over
/// the list (`lance_graph_mask_risc::execute_sel`). It is the same algebra
/// with one more operand form, never a second query language. Two shapes are
/// admitted (decision D-DR-SELECT-K-SV):
///
/// | query | fold |
/// |---|---|
/// | `Plane(selection)` with [`Agg::SumI32`]`(c)` | [`SelFold::SumI32`] |
/// | `And([Plane(selection), Cmp(c, GtI32(t))])` (either order) with [`Agg::Count`] | [`SelFold::CountGtI32`] |
///
/// For a selection that is a set the fold answers exactly what [`lower`]'s
/// program answers over the mask. A position list may also be a bag (a row
/// listed twice); the fold then counts that row twice, which no mask can
/// express, so the caller must not obtain the list by expanding a mask if
/// multiplicity matters, nor collapse a bag into a mask.
///
/// # Errors
///
/// [`LowerError::NotASelectionFold`] for every other query: another
/// aggregate, another comparison, a different plane, more conjuncts.
pub fn lower_sel(q: &Query, selection: Mask) -> Result<SelFold, LowerError> {
    let is_selection = |f: &Filter| *f == Filter::Plane(selection);
    match (&q.filter, q.agg) {
        (f, Agg::SumI32(c)) if is_selection(f) => Ok(SelFold::SumI32 { lane: c.0 }),
        (Filter::And(parts), Agg::Count) => match parts.as_slice() {
            [a, Filter::Cmp(c, Cmp::GtI32(t))] | [Filter::Cmp(c, Cmp::GtI32(t)), a]
                if is_selection(a) =>
            {
                Ok(SelFold::CountGtI32 { lane: c.0, t: *t })
            }
            _ => Err(LowerError::NotASelectionFold),
        },
        _ => Err(LowerError::NotASelectionFold),
    }
}

/// Lower a `GROUP BY` to its two-phase [`GroupPlan`]; `filter_plane` is the
/// plane index the caller will bind the kept filter at.
///
/// # Errors
///
/// As [`lower`], plus [`LowerError::GroupedBlend`].
pub fn lower_group_by(g: &GroupBy, filter_plane: u16) -> Result<GroupPlan, LowerError> {
    if matches!(g.agg, Agg::BlendI32 { .. }) {
        return Err(LowerError::GroupedBlend);
    }
    let filter = lower_with(&g.filter, Agg::Rows, |node, ops| emit_inplace(node, 0, ops))?;
    let groups = (0..g.groups)
        .map(|v| {
            Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::EqU32 { lane: g.key.0, v },
                    under: Some(Operand::Plane(filter_plane)),
                    dst: 0,
                }],
                terminal_of(g.agg, Operand::Scratch(0)),
            )
        })
        .collect();
    Ok(GroupPlan {
        filter,
        filter_plane,
        groups,
    })
}

/// Try to collapse a categorical `GROUP BY` forest into ONE program before
/// the two-phase lowering above materialises its filter population.
///
/// This is deliberately a semantic rule, not a cost heuristic. It returns
/// `Some` only where mask-risc already has a terminal whose algebra is
/// exactly the K-program forest:
///
/// ```text
/// K × SUM(val WHERE filter && key == k)
///     ==
/// GROUP_SUM(filter, key, val)
/// ```
///
/// The law holds for every aggregate the executing algebra has a grouped
/// terminal for: [`Agg::SumI32`] lowers to [`Terminal::GroupSumI32`], and
/// [`Agg::Count`] / [`Agg::MinI32`] / [`Agg::MaxI32`] lower to
/// [`Terminal::GroupReduce`]. Projection, blend, `Any`/`All` and the rest
/// have no grouped terminal, so they return `None` and the caller keeps
/// [`lower_group_by`]'s two-phase path. No speculative fallback is minted.
///
/// One encoding difference the caller must honour: where the K-program
/// forest answers an empty group's MIN/MAX with `Value::OptI32(None)`, the
/// folded program leaves that group's slot at its seed (`i64::MAX` /
/// `i64::MIN`). Both are SQL `NULL`.
///
/// The caller already owns `g.groups`; when this returns `Some(program)`,
/// execute it with [`lance_graph_mask_risc::Out::I64`] of exactly that
/// length. The O(K) sink is the demanded result. No O(N) kept-mask crosses a
/// program boundary.
///
/// # Errors
///
/// The same filter-lowering errors as [`lower`] when the semantic fold is
/// available. Unsupported grouped aggregates return `Ok(None)`, not an
/// error.
pub fn lower_group_by_semantic(g: &GroupBy) -> Result<Option<Program>, LowerError> {
    // K == 0 is a real boundary, not an optimization corner: the legacy
    // lowering has zero group programs, while GroupSumI32 deliberately
    // refuses an empty Out::I64 because there is no group universe to name.
    if g.groups == 0 {
        return Ok(None);
    }
    let key = GroupAddr::Local(g.key);
    let agg = match g.agg {
        Agg::SumI32(val) => Agg::GroupSumI32 { key: g.key, val },
        Agg::Count => Agg::GroupReduce {
            key,
            agg: GroupAgg::Count,
        },
        Agg::MinI32(val) => Agg::GroupReduce {
            key,
            agg: GroupAgg::MinI32(val),
        },
        Agg::MaxI32(val) => Agg::GroupReduce {
            key,
            agg: GroupAgg::MaxI32(val),
        },
        _ => return Ok(None),
    };
    lower(&Query {
        filter: g.filter.clone(),
        agg,
    })
    .map(Some)
}

/// `AVG(val)` over the rows `filter` keeps: two folds over the SAME filter,
/// finished outside the hot path by [`avg_finish`].
///
/// AVG is not a new primitive. It is `SUM(val) / COUNT(val)`, and both halves
/// already have exact terminals. What makes it `AVG(val)` rather than
/// `SUM/COUNT(*)` is the filter the CALLER composes: for a nullable column the
/// caller ANDs its validity plane into `filter`, so both folds skip the NULL
/// rows and the denominator is `COUNT(val)`, exactly as SQL requires.
///
/// Two programs cost two passes over the filter. That is correct but not yet
/// minimal; a fused sum+count sink is a later keyed-reduction member, not a
/// correctness requirement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvgPlan {
    /// `SUM(val)` under the filter — [`Terminal::MaskedSumI32`].
    pub sum: Program,
    /// `COUNT(*)` under the same filter — [`Terminal::Count`].
    pub count: Program,
}

/// Lower `AVG(val) WHERE filter` to its [`AvgPlan`].
///
/// # Errors
///
/// As [`lower`].
pub fn lower_avg(filter: &Filter, val: Col) -> Result<AvgPlan, LowerError> {
    Ok(AvgPlan {
        sum: lower(&Query {
            filter: filter.clone(),
            agg: Agg::SumI32(val),
        })?,
        count: lower(&Query {
            filter: filter.clone(),
            agg: Agg::Count,
        })?,
    })
}

/// `SUM(val)` with SQL's NULL result: the same two folds as [`AvgPlan`],
/// finished by [`sum_finish`] instead of [`avg_finish`].
///
/// A lone [`Agg::SumI32`] answers `0` for a selection with no non-NULL
/// `val`, because [`Terminal::MaskedSumI32`] starts from the additive
/// identity. SQL answers NULL there, and `0` is also the answer for a
/// selection whose values really sum to zero. The count fold is what tells
/// the two apart.
pub type SumPlan = AvgPlan;

/// Lower `SUM(val) WHERE filter` to its [`SumPlan`], with `valid` the
/// validity plane of `val` when `val` is nullable.
///
/// `filter` is the caller's `WHERE`, already read through
/// [`Filter::sql_where`] if it touches nullable columns. Both folds run over
/// `filter ∧ valid`, so a NULL `val` neither adds its payload to the sum nor
/// counts as a contribution. Taking `valid` here rather than leaving it to
/// the caller's filter (as [`lower_avg`] does) means the NULL gate cannot be
/// forgotten on one half and kept on the other.
///
/// # Errors
///
/// As [`lower`].
pub fn lower_sum(filter: &Filter, val: Col, valid: Option<Mask>) -> Result<SumPlan, LowerError> {
    let gated = match valid {
        Some(v) => Filter::and([filter.clone(), Filter::is_not_null(v)]),
        None => filter.clone(),
    };
    lower_avg(&gated, val)
}

/// Finish a sum: `Some(sum)`, or `None` (SQL `NULL`) when no row
/// contributed a value. `count` is the [`SumPlan::count`] fold.
pub fn sum_finish(sum: i64, count: u64) -> Option<i64> {
    (count != 0).then_some(sum)
}

/// `GROUP BY key AVG(val)`: the grouped form of [`AvgPlan`], one K-slot
/// sum sink and one K-slot count sink over the same filter. Both programs
/// take an `Out::I64` of exactly `groups` slots; finish each group with
/// [`avg_finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupAvgPlan {
    /// `GROUP BY key SUM(val)`. For [`GroupAddr::Local`] / [`GroupAddr::Via`]
    /// this is `GroupSumI32` / `GroupSumViaI32`. For [`GroupAddr::Pair`]
    /// there is no dedicated pair-key SUM terminal, so this is instead
    /// `GroupReduce { agg: GroupAgg::SumI32(val) }` — the NULL-preserving
    /// grouped sum, which already lowers for a Pair key via `GroupKey::Pair`.
    /// Consequence: for a Pair key, a group NO selected row reached holds the
    /// NULL marker (the fold's empty-slot seed) in this sink rather than `0`.
    /// [`avg_finish`] never observes it, because that group's `count` half is
    /// `0` too.
    pub sum: Program,
    /// `GROUP BY key COUNT(*)` — `GroupReduce { fold: Count }`.
    pub count: Program,
    /// The group universe K both sinks are sized to.
    pub groups: u32,
}

/// Lower `GROUP BY key AVG(val) WHERE filter` to its [`GroupAvgPlan`].
/// `key` may be a column of this table, reached through an fk, or a
/// two-column [`GroupAddr::Pair`].
///
/// For [`GroupAddr::Local`] / [`GroupAddr::Via`] the sum half lowers to the
/// dedicated `GroupSumI32` / `GroupSumViaI32` terminal, unchanged. For
/// [`GroupAddr::Pair`] there is no such terminal, so the sum half instead
/// lowers as `Agg::GroupReduce { key, agg: GroupAgg::SumI32(val) }` — see the
/// [`GroupAvgPlan::sum`] doc for the NULL-vs-empty-group consequence that
/// falls out of it.
///
/// # Errors
///
/// [`LowerError::EmptyGroupUniverse`] when `groups == 0`, for every key kind:
/// the count half is a `GroupReduce`, whose sink must be a non-empty
/// `Out::I64`, so a K = 0 plan could never execute. Otherwise as [`lower`].
pub fn lower_group_avg(
    filter: &Filter,
    key: GroupAddr,
    val: Col,
    groups: u32,
) -> Result<GroupAvgPlan, LowerError> {
    if groups == 0 {
        return Err(LowerError::EmptyGroupUniverse);
    }
    let sum_agg = match key {
        GroupAddr::Local(k) => Agg::GroupSumI32 { key: k, val },
        GroupAddr::Via { fk, key } => Agg::GroupSumViaI32 { fk, key, val },
        GroupAddr::Pair { .. } => Agg::GroupReduce {
            key,
            agg: GroupAgg::SumI32(val),
        },
    };
    Ok(GroupAvgPlan {
        sum: lower(&Query {
            filter: filter.clone(),
            agg: sum_agg,
        })?,
        count: lower(&Query {
            filter: filter.clone(),
            agg: Agg::GroupReduce {
                key,
                agg: GroupAgg::Count,
            },
        })?,
        groups,
    })
}

/// Finish an average: `sum / count`, or `None` (SQL `NULL`) when no row
/// contributed. While `|sum| < 2^53` (e.g. up to `2^22` rows of any `i32`)
/// both operands convert to `f64` exactly and this is ONE correctly-rounded
/// divide. Past that the `i64 -> f64` conversion rounds first; the sum
/// itself is still exact up to [`lance_graph_mask_risc::MASKED_SUM_I32_MAX_ROWS`].
pub fn avg_finish(sum: i64, count: u64) -> Option<f64> {
    (count != 0).then(|| sum as f64 / count as f64)
}

/// One `HAVING` comparison: aggregate `agg` (an index into
/// [`GroupHaving::aggs`]) against an `i64` constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HavingCmp {
    /// `agg > v`
    Gt(i64),
    /// `agg >= v`
    Ge(i64),
    /// `agg < v`
    Lt(i64),
    /// `agg <= v`
    Le(i64),
    /// `agg = v`
    Eq(i64),
    /// `agg <> v`
    Ne(i64),
}

impl HavingCmp {
    const fn holds(self, x: i64) -> bool {
        match self {
            HavingCmp::Gt(v) => x > v,
            HavingCmp::Ge(v) => x >= v,
            HavingCmp::Lt(v) => x < v,
            HavingCmp::Le(v) => x <= v,
            HavingCmp::Eq(v) => x == v,
            HavingCmp::Ne(v) => x != v,
        }
    }
}

/// `SELECT key, aggs… FROM t WHERE filter GROUP BY key HAVING p₀ AND p₁ …`.
///
/// HAVING is not a new primitive and not a population operation. Every
/// aggregate is one K-slot sink program over the SAME filter and key; HAVING
/// is the O(K) finalization over those sinks ([`GroupHavingPlan::finish`]),
/// which yields the demanded result — a K-bit mask of surviving groups. No
/// O(N) mask crosses a program boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupHaving {
    /// The row filter (SQL `WHERE`).
    pub filter: Filter,
    /// Where each row's group lives.
    pub key: GroupAddr,
    /// The group universe K.
    pub groups: u32,
    /// The aggregates the query computes, in `SELECT` order.
    pub aggs: Vec<GroupAgg>,
    /// The `HAVING` conjunction: `(index into aggs, comparison)`.
    pub having: Vec<(usize, HavingCmp)>,
}

/// The lowered [`GroupHaving`]: one program per aggregate, each executed
/// with an `Out::I64` of exactly `groups` slots, then [`Self::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupHavingPlan {
    /// One `Terminal::GroupReduce` program per aggregate, in `aggs` order.
    pub programs: Vec<Program>,
    /// The fold each program runs — what [`Self::finish`] reads emptiness by.
    pub folds: Vec<GroupFold>,
    /// The `HAVING` conjunction, carried through.
    pub having: Vec<(usize, HavingCmp)>,
    /// The group universe K every sink is sized to.
    pub groups: u32,
}

/// Lower a [`GroupHaving`].
///
/// # Errors
///
/// [`LowerError::EmptyGroupUniverse`] when `groups == 0`;
/// [`LowerError::HavingAggOutOfRange`] when `aggs` is empty or a predicate
/// names a missing aggregate; otherwise as [`lower`].
pub fn lower_group_having(q: &GroupHaving) -> Result<GroupHavingPlan, LowerError> {
    if q.groups == 0 {
        return Err(LowerError::EmptyGroupUniverse);
    }
    if q.aggs.is_empty() {
        return Err(LowerError::HavingAggOutOfRange { index: 0, aggs: 0 });
    }
    if let Some(&(index, _)) = q.having.iter().find(|(i, _)| *i >= q.aggs.len()) {
        return Err(LowerError::HavingAggOutOfRange {
            index,
            aggs: q.aggs.len(),
        });
    }
    let programs = q
        .aggs
        .iter()
        .map(|&agg| {
            lower(&Query {
                filter: q.filter.clone(),
                agg: Agg::GroupReduce { key: q.key, agg },
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GroupHavingPlan {
        programs,
        folds: q.aggs.iter().map(|a| a.fold()).collect(),
        having: q.having.clone(),
        groups: q.groups,
    })
}

/// Why [`GroupHavingPlan::finish`] refused its sinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HavingFinishError {
    /// Not one sink per program.
    SinkCount {
        /// Programs in the plan.
        expected: usize,
        /// Sinks supplied.
        found: usize,
    },
    /// A sink is not exactly `groups` slots long.
    SinkLen {
        /// Which sink.
        index: usize,
        /// `groups`.
        expected: usize,
        /// Its length.
        found: usize,
    },
    /// The plan itself is inconsistent — only reachable for a plan built by
    /// hand rather than by [`lower_group_having`], whose fields are public:
    /// no programs, `folds` not one per program, or a `HAVING` index past the
    /// aggregates.
    MalformedPlan {
        /// Which rule the plan breaks.
        reason: &'static str,
    },
}

impl core::fmt::Display for HavingFinishError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            HavingFinishError::SinkCount { expected, found } => {
                write!(f, "expected {expected} sinks, got {found}")
            }
            HavingFinishError::SinkLen {
                index,
                expected,
                found,
            } => write!(f, "sink {index} has {found} slots, expected {expected}"),
            HavingFinishError::MalformedPlan { reason } => write!(f, "malformed plan: {reason}"),
        }
    }
}

impl std::error::Error for HavingFinishError {}

impl GroupHavingPlan {
    /// Finish the query in place: map every sink through
    /// [`normalize_group_sink`] and return which groups exist and which
    /// survive the `HAVING` conjunction.
    ///
    /// A group survives when (a) at least one selected row reached it — SQL
    /// `GROUP BY` never produces a group from no rows — and (b) every
    /// `HAVING` comparison holds. Reachedness is one fact read off any sink,
    /// because every program shares the filter and the key: it is taken from
    /// the first. SQL's "a comparison against `NULL` is false" needs no
    /// separate check: an unreached group is already gone, and a reached one
    /// is non-empty in every sink.
    ///
    /// After this returns, every sink holds plain full-range integers: no
    /// fold's internal marker survives, and an absent group's slot is `0`.
    ///
    /// # Errors
    ///
    /// [`HavingFinishError`] when the plan is malformed or the sinks do not
    /// match its shape.
    /// Nothing is modified in that case.
    pub fn finish(&self, sinks: &mut [&mut [i64]]) -> Result<GroupHavingOutput, HavingFinishError> {
        // Every shape rule is checked BEFORE the first write, so an error
        // really does leave the sinks untouched.
        let malformed = |reason| Err(HavingFinishError::MalformedPlan { reason });
        if self.programs.is_empty() {
            return malformed("no aggregate programs");
        }
        if self.folds.len() != self.programs.len() {
            return malformed("folds must be one per program");
        }
        if self.having.iter().any(|&(i, _)| i >= self.folds.len()) {
            return malformed("a HAVING index names a missing aggregate");
        }
        if sinks.len() != self.programs.len() {
            return Err(HavingFinishError::SinkCount {
                expected: self.programs.len(),
                found: sinks.len(),
            });
        }
        let k = self.groups as usize;
        if let Some((index, s)) = sinks.iter().enumerate().find(|(_, s)| s.len() != k) {
            return Err(HavingFinishError::SinkLen {
                index,
                expected: k,
                found: s.len(),
            });
        }
        let present = normalize_group_sink(self.folds[0], sinks[0]);
        for (fold, sink) in self.folds.iter().zip(sinks.iter_mut()).skip(1) {
            normalize_group_sink(*fold, sink);
        }
        let mut keep = present.clone();
        for g in 0..k {
            let bit = 1u64 << (g % 64);
            if keep[g / 64] & bit != 0
                && !self.having.iter().all(|&(i, cmp)| cmp.holds(sinks[i][g]))
            {
                keep[g / 64] &= !bit;
            }
        }
        Ok(GroupHavingOutput { present, keep })
    }
}

/// What [`GroupHavingPlan::finish`] returns: two K-bit masks, bit `g` of word
/// `g / 64`, LSB first — the same bit order as every row mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupHavingOutput {
    /// Groups at least one selected row reached.
    pub present: Vec<u64>,
    /// Groups that are present AND pass every `HAVING` comparison. Always a
    /// subset of `present`.
    pub keep: Vec<u64>,
}

/// The consumer boundary of a grouped sink. Returns a K-bit presence mask
/// (bit `g` set ⇔ some selected row reached group `g`) and rewrites the sink
/// IN PLACE so every slot is a plain full-range integer: an absent group's
/// slot becomes `0`.
///
/// Why this exists: a `GroupReduce` sink is internal encoding. MIN/MAX leave
/// an empty group at a seed outside the `i32` range, and the symmetric-range
/// SUM ([`GroupAgg::SumI32`]) leaves it at `ndarray::simd::SYM_EMPTY_I64` —
/// a value that code assuming full range would read as −9.2·10¹⁸ and then
/// sum, sort, or negate (`-i64::MIN` overflows). NULL leaves this crate the
/// way row NULL already does: as a mask beside the values, never as a
/// reserved value inside them. It also works for a future fold with no spare
/// value to reserve.
///
/// For `COUNT` a slot is present exactly when it is non-zero, and its value
/// is untouched.
pub fn normalize_group_sink(fold: GroupFold, sink: &mut [i64]) -> Vec<u64> {
    let mut present = vec![0u64; sink.len().div_ceil(64)];
    for (g, slot) in sink.iter_mut().enumerate() {
        let reached = match fold {
            GroupFold::Count => *slot != 0,
            other => !other.is_empty_slot(*slot),
        };
        if reached {
            present[g / 64] |= 1 << (g % 64);
        } else {
            *slot = 0;
        }
    }
    present
}

/// Lower one categorical `GROUP BY` with semantic compression before any
/// execution scheduling.
///
/// This is the narrow scheduler seam: exact algebra first, forest second.
/// It never chooses thread counts, chunk sizes or Rayon lanes. Those are
/// execution concerns and see only the irreducible [`GroupLowering::Forest`]
/// residue.
///
/// # Errors
///
/// Propagates the selected lowering path's [`LowerError`].
pub fn lower_group_by_auto(g: &GroupBy, filter_plane: u16) -> Result<GroupLowering, LowerError> {
    if let Some(program) = lower_group_by_semantic(g)? {
        return Ok(GroupLowering::Folded {
            program,
            groups: g.groups,
        });
    }
    lower_group_by(g, filter_plane).map(GroupLowering::Forest)
}

/// **`Range ∧ Range → Range`.** Inside each `AND`, the direct children
/// `Cmp(col, Range { lo, hi })` that share a `col` collapse into the one
/// range `[max(lo), max(max(lo), min(hi)))`, kept at the first one's position.
///
/// Three passes (two range writes and an `And`) become a property of two
/// boundaries. Under a `Count` or `Any` that leaves the single range
/// mask-risc answers from `hi - lo` without visiting a row; under any other
/// terminal the survivors are still visited, minus two passes and two slots.
///
/// - **Empty intersections stay empty and valid**: disjoint ranges become
///   `Range { lo: x, hi: x }`, never `lo > hi`.
/// - **Row-order identity**: a `Range` is row ordinals in the order of the
///   lane it was bound against, and `col` is the only order identity a
///   [`Filter`] carries, so only ranges on the same `col` merge. Ranges on
///   different columns are left as they are.
/// - **Scope**: the conjuncts of one `AND`. A range under an `OR` or a `NOT`
///   is never merged with one outside it.
/// - **Nested `AND`s**: one that holds a range directly is spliced into its
///   parent first. [`Filter::sql_where`] gates each leaf on a nullable column
///   as `valid ∧ leaf`, so without this two ranges on one nullable column
///   would never be siblings. A plane already among the parent's conjuncts is
///   not repeated. An `AND` without a range stays nested, so every filter that
///   holds no range lowers exactly as written.
/// - **Refusals**: a range with `lo > hi` is not merged, so mask-risc still
///   refuses it. A bound past `n_rows` cannot be checked here (the filter
///   carries no row count); if it is on the side the intersection drops, the
///   merged range is in bounds and runs. The bounded producers
///   ([`Filter::prefix_facet`], [`Filter::aperture_facet`]) never emit one.
fn fold_ranges(f: &Filter) -> Filter {
    match f {
        Filter::And(parts) => {
            let mut out: Vec<Filter> = Vec::with_capacity(parts.len());
            for p in parts {
                match fold_ranges(p) {
                    Filter::And(inner) if inner.iter().any(|q| range_of(q).is_some()) => {
                        for q in inner {
                            if !(matches!(q, Filter::Plane(_)) && out.contains(&q)) {
                                push_conjunct(&mut out, q);
                            }
                        }
                    }
                    p => push_conjunct(&mut out, p),
                }
            }
            Filter::And(out)
        }
        Filter::Or(parts) => Filter::Or(parts.iter().map(fold_ranges).collect()),
        Filter::Not(inner) => Filter::Not(Box::new(fold_ranges(inner))),
        leaf => leaf.clone(),
    }
}

/// The column and bounds of a range that [`fold_ranges`] may merge.
fn range_of(f: &Filter) -> Option<(Col, u32, u32)> {
    match *f {
        Filter::Cmp(col, Cmp::Range { lo, hi }) if lo <= hi => Some((col, lo, hi)),
        _ => None,
    }
}

/// Append `p` to the conjuncts `out`, or intersect it into the range already
/// there on the same column.
fn push_conjunct(out: &mut Vec<Filter>, p: Filter) {
    if let Some((col, lo, hi)) = range_of(&p) {
        for q in out.iter_mut() {
            if let Some((c, l0, h0)) = range_of(q) {
                if c == col {
                    let l = l0.max(lo);
                    let h = h0.min(hi).max(l);
                    *q = Filter::Cmp(col, Cmp::Range { lo: l, hi: h });
                    return;
                }
            }
        }
    }
    out.push(p);
}

/// The shared front half of every lowering: gate the tree, emit it, read the
/// aggregate off wherever the result landed.
fn lower_with(
    filter: &Filter,
    agg: Agg,
    emit: impl FnOnce(&Node, &mut Vec<MaskOp>) -> Result<Operand, LowerError>,
) -> Result<Program, LowerError> {
    let filter = fold_ranges(filter);
    let (node, _) = gate_walk(&filter, None)?;
    let mut ops = Vec::new();
    let mask = emit(&node, &mut ops)?;
    Ok(Program::new(ops, terminal_of(agg, mask)))
}

/// The filter after the survivor-skip pass, before any slot is assigned.
enum Node {
    /// A comparison, evaluated under `under` when there is a gate. The fk
    /// join leaf ([`Filter::EqU32Via`]) lowers here too — `Pred::EqU32Via`
    /// is just another `Pred` variant, so it needs no `Node` shape of its
    /// own.
    Pred {
        pred: Pred,
        under: Option<Mask>,
    },
    /// A resident plane read as an operand.
    Plane(Mask),
    /// The fk semijoin leaf ([`Filter::Semijoin`]), gated by `under` when
    /// there is one — same shape as `Pred`: both emitters bake the gate into
    /// `MaskOp::Gather { under }`, so rows the gate rejects are never
    /// gathered.
    Gather {
        fk: u16,
        foreign: u16,
        under: Option<Mask>,
    },
    And(Vec<Node>),
    Or(Vec<Node>),
    Not(Box<Node>),
}

/// Rotate a child whose result is a SUBSET of the gate to the front, and say
/// whether one was found.
///
/// `flags[i]` is `gate_walk`'s "vanishes with the gate", which is exactly
/// "this child's result is a subset of the gate". Putting such a child first
/// makes the running accumulator a subset of the gate from the first fold
/// onward, which keeps the accumulator a plane operand and costs no scratch
/// slot.
///
/// ⊘ This read "that is the precondition [`emit_gated`] needs before it may
/// narrow later comparisons onto the accumulator instead of onto the gate".
/// Since `b7e6cef` `emit_gated` does not narrow onto the accumulator at all
/// while a plane gate is live — the plane always wins — so the rotation is an
/// optimisation, not a precondition. See the disable run recorded on
/// [`Filter::and_by_skip`].
///
/// Shared by BOTH `AND` arms of [`gate_walk`] — the already-gated one and the
/// one that establishes a gate — because a first version rotated only in the
/// second, and a gated `AND` nested inside a gated `AND` reproduced the same
/// wrong answer one level down. Two spellings of one rule is how that happens
/// twice.
fn hoist_gate_subset(nodes: &mut [Node], flags: &mut [bool]) -> bool {
    match flags.iter().position(|&v| v) {
        Some(i) => {
            nodes.swap(0, i);
            flags.swap(0, i);
            true
        }
        None => false,
    }
}

/// Walk `f` under `gate`, establishing at most one gate per `AND` path.
///
/// Returns the node and whether it is identically zero wherever the gate is
/// zero — the condition under which an `AND` may drop its gate plane as a
/// leaf (see the crate doc's soundness argument).
fn gate_walk(f: &Filter, gate: Option<Mask>) -> Result<(Node, bool), LowerError> {
    Ok(match f {
        Filter::Cmp(col, cmp) => (
            Node::Pred {
                pred: pred_of(*col, *cmp),
                under: gate,
            },
            gate.is_some(),
        ),
        Filter::Lanes { a, cmp, b } => {
            let (a, b) = (a.0, b.0);
            let pred = match cmp {
                LaneCmp::GtI32 => Pred::GtI32Lanes { a, b },
                LaneCmp::GeI32 => Pred::GeI32Lanes { a, b },
                LaneCmp::EqI32 => Pred::EqI32Lanes { a, b },
            };
            (Node::Pred { pred, under: gate }, gate.is_some())
        }
        Filter::Plane(m) => (Node::Plane(*m), gate == Some(*m)),
        // Exactly the `Cmp` arm above: `Pred::EqU32Via` carries its own
        // `under`, so this is a single `Node::Pred`, not a second `Node`
        // shape — "vanishes with the gate" for the same reason a gated
        // `Cmp` does.
        Filter::EqU32Via { fk, key, v } => (
            Node::Pred {
                pred: Pred::EqU32Via {
                    fk: fk.0,
                    key: key.0,
                    v: *v,
                },
                under: gate,
            },
            gate.is_some(),
        ),
        Filter::RangeI32Via { fk, key, lo, hi } => (
            Node::Pred {
                pred: Pred::RangeI32Via {
                    fk: fk.0,
                    key: key.0,
                    lo: *lo,
                    hi: *hi,
                },
                under: gate,
            },
            gate.is_some(),
        ),
        // Same "vanishes with the gate" reasoning as `Cmp` above: both
        // emitters bake `under` into `MaskOp::Gather { under }`, so the
        // emitted value is literally `gather & gate` whenever `under` is
        // `Some` — a real subset of the gate, not a conservative guess.
        Filter::Semijoin { fk, foreign } => (
            Node::Gather {
                fk: fk.0,
                foreign: foreign.0,
                under: gate,
            },
            gate.is_some(),
        ),
        // Gating passes THROUGH a negation (the rewrite is sound for any
        // remainder while the gate stays a leaf), but `!x` is 1 where the
        // gate is 0, so a negation never lets the gate be dropped.
        Filter::Not(inner) => (Node::Not(Box::new(gate_walk(inner, gate)?.0)), false),
        Filter::Or(parts) => {
            let (nodes, flags) = walk_all(parts, gate)?;
            (Node::Or(nodes), flags.iter().all(|&v| v))
        }
        Filter::And(parts) => {
            if let Some(g) = gate {
                // Already gated from above: this AND's own planes are plain
                // leaves; one gate per comparison is all `under` can carry.
                let (mut nodes, mut flags) = walk_all(parts, Some(g))?;
                let subset = hoist_gate_subset(&mut nodes, &mut flags);
                (Node::And(nodes), subset)
            } else {
                let found = parts.iter().find_map(|p| match p {
                    Filter::Plane(m) => Some(*m),
                    _ => None,
                });
                let Some(g) = found else {
                    let (nodes, _) = walk_all(parts, None)?;
                    return Ok((Node::And(nodes), false));
                };
                let mut nodes = Vec::with_capacity(parts.len());
                let mut flags = Vec::with_capacity(parts.len());
                let mut gate_taken = false;
                for p in parts {
                    if !gate_taken && matches!(p, Filter::Plane(m) if *m == g) {
                        gate_taken = true;
                        continue;
                    }
                    let (n, v) = gate_walk(p, Some(g))?;
                    nodes.push(n);
                    flags.push(v);
                }
                // The gate is implied by any child that vanishes with it;
                // otherwise it must be read as a leaf of its own.
                //
                // When it IS implied, the vanishing child is rotated to the
                // FRONT, and that is load-bearing rather than tidy. `vanishes`
                // means exactly "this child's result is a subset of the gate",
                // so putting one first makes the running accumulator a subset
                // of the gate from the first fold onward — which is what lets
                // [`emit_gated`] narrow later comparisons onto the accumulator
                // without losing the gate.
                //
                // ⊘ This said "Without the rotation this is a silent WRONG
                // ANSWER, not a missed optimisation". TRUE BEFORE `b7e6cef`,
                // FALSE AFTER: the plane now gates every child wherever it
                // sits, so the `AND` emits `⋂ children` where each flagged
                // child is `plane & pred ⊆ plane`, and `⋂ children ⊆ plane`
                // holds for ANY ordering. What survives is slot economy.
                // The original measurement, kept because it is what the
                // rotation was built from:
                // `alpha AND focus AND v < 50`, the foreign plane `focus` sat
                // first, the accumulator therefore started as `focus` (which is
                // NOT a subset of `alpha`), the comparison was gated on that
                // instead of on `alpha`, and `alpha` — already dropped as
                // "implied" — was nowhere in the program. The per-row oracle
                // caught it immediately.
                //
                // AND is commutative, so the rotation costs nothing
                // semantically. It is also the first place in this crate where
                // term ORDER changes the emitted program, which is the
                // mechanism row A1 is about.
                if !hoist_gate_subset(&mut nodes, &mut flags) {
                    nodes.insert(0, Node::Plane(g));
                }
                (Node::And(nodes), false)
            }
        }
    })
}

/// [`gate_walk`] over every child of a junction, refusing an empty one.
///
/// One of THREE spellings of that refusal — the others are the
/// `acc.ok_or(EmptyJunction)` in [`emit_inplace`] and in [`assign_slots`].
/// Measured: disabling any ONE leaves the suite green, because the other two
/// still catch it; disabling all three turns
/// `an_empty_junction_is_refused_rather_than_folded_to_an_identity` red. So
/// the refusal is load-bearing and the redundancy is deliberate — each
/// spelling guards a different stage (the gate walk, the in-place emitter,
/// the fused emitter) and none may be removed as "obviously dead" on the
/// strength of its own disable run coming back green.
///
/// The early one is not merely belt-and-braces: without it an empty `Or`
/// reaches `flags.iter().all(..)` over an EMPTY vector, which is vacuously
/// `true`, and reports that it vanishes with the gate — letting a parent
/// `AND` drop a gate plane it should have kept. The program is refused
/// downstream either way, so nothing observable changes today; it is a
/// vacuous-truth corner not worth leaving open.
fn walk_all(parts: &[Filter], gate: Option<Mask>) -> Result<(Vec<Node>, Vec<bool>), LowerError> {
    if parts.is_empty() {
        return Err(LowerError::EmptyJunction);
    }
    let mut nodes = Vec::with_capacity(parts.len());
    let mut flags = Vec::with_capacity(parts.len());
    for p in parts {
        let (n, v) = gate_walk(p, gate)?;
        nodes.push(n);
        flags.push(v);
    }
    Ok((nodes, flags))
}

/// Emit `n` with its result in `dst` (or, for a plane, where it already is),
/// folding junction children into the first child's slot.
fn emit_inplace(n: &Node, dst: u16, ops: &mut Vec<MaskOp>) -> Result<Operand, LowerError> {
    emit_gated(n, dst, None, ops)
}

/// [`emit_inplace`] with a RUNNING gate: an operand every comparison beneath
/// `n` is evaluated `under`.
///
/// # The accumulator gate, and why it is the one that makes order matter
///
/// The plane gate ([`gate_walk`]) skips words where a RESIDENT mask is empty.
/// This is the other one: inside an `AND`, once the first `k` conjuncts have
/// been folded into `dst`, conjunct `k + 1` is only consulted where that
/// partial result still has a survivor. So the gate NARROWS as the conjunction
/// proceeds, and a selective term early shrinks the live-word count of every
/// term after it.
///
/// Soundness is the same identity the plane gate uses — `g ∧ rest(X) =
/// g ∧ rest(g ∧ X)` — so it passes through `OR` and `NOT` alike. What it may
/// NOT do is let anything be dropped: the accumulator is a real operand of the
/// `AND`, never elided, so there is no analog here of the plane's
/// vanishes-with-the-gate rule.
///
/// It applies to `AND` only. Under an `OR`, `acc | p` depends on `p` exactly
/// where `acc` is ZERO — gating there would discard the bits that matter and
/// quietly answer `acc`. That asymmetry is the same one `lgj-abi`'s
/// `plan_lower` documents, and it is the correctness question in both.
fn emit_gated(
    n: &Node,
    dst: u16,
    acc_gate: Option<Operand>,
    ops: &mut Vec<MaskOp>,
) -> Result<Operand, LowerError> {
    match n {
        Node::Pred { pred, under } => {
            // A `Pred` carries exactly ONE `under`, so when both a plane gate
            // and an accumulator are available this is a choice, not a union
            // — and the choice is the PLANE, always.
            //
            // An earlier version preferred the accumulator on the reasoning
            // that it is strictly narrower, "because the plane was the AND's
            // first conjunct, so it is already folded into the accumulator".
            // That holds only inside the AND that ESTABLISHED the plane,
            // where [`hoist_gate_subset`] arranges it. It is false the moment
            // an OUTER conjunction with no plane of its own wraps an inner one
            // that has:
            //
            // ```text
            // P1 AND (Plane(focus) AND P2)
            // ```
            //
            // The outer AND finds no plane among its own parts, so it
            // establishes no gate and simply folds; the inner AND establishes
            // `focus`, gates P2 under it, sees P2 vanish and DROPS the plane
            // as implied. Then the outer emitter hands its accumulator `P1`
            // down, this line preferred it over `focus`, and `focus` — already
            // elided — appeared nowhere in the program. Measured on a 512-row
            // fixture: the oracle selects 29 rows, the emitted program
            // selected 204, and the op list was `GtI32 AND NeU32` with no
            // trace of the plane. A silent wrong answer, not a slow one.
            // Pinned by `a_nested_plane_survives_an_outer_accumulator`.
            //
            // Preferring the plane is sound unconditionally: the emitted mask
            // is `plane & pred`, and the enclosing junction intersects the
            // accumulator afterwards anyway, so `acc & (plane & pred)` is
            // exactly the wanted value. What it costs is the EXTRA narrowing
            // the accumulator would have given inside a plane's own AND — the
            // plane still gates there, just less tightly than it could. That
            // cost is named in `ISSUES.md` rather than traded against a
            // correctness hole, and A1's lever is untouched because a
            // conjunction of plain comparisons carries no plane at all: those
            // preds take the `None` arm below and gate on the accumulator.
            let gate = under.map(|m| Operand::Plane(m.0)).or(acc_gate);
            ops.push(MaskOp::Pred {
                pred: *pred,
                under: gate,
                dst,
            });
            Ok(Operand::Scratch(dst))
        }
        Node::Plane(m) => Ok(Operand::Plane(m.0)),
        Node::Gather { fk, foreign, under } => {
            // Same choice as `Pred` above: the plane gate `under` wins over
            // the accumulator when both are available. The gate is baked
            // into the op, so the fk lane is read only at rows the earlier
            // conjuncts kept (`mask_gather_u32_under`), instead of gathering
            // every row and masking afterwards.
            let gate = under.map(|m| Operand::Plane(m.0)).or(acc_gate);
            ops.push(MaskOp::Gather {
                lane: *fk,
                foreign: *foreign,
                under: gate,
                dst,
            });
            Ok(Operand::Scratch(dst))
        }
        Node::Not(inner) => {
            let a = emit_gated(inner, dst, acc_gate, ops)?;
            ops.push(MaskOp::Not { a, dst });
            Ok(Operand::Scratch(dst))
        }
        Node::And(parts) | Node::Or(parts) => {
            let is_and = matches!(n, Node::And(_));
            let mut acc: Option<Operand> = None;
            for part in parts {
                // The first child lands in `dst`; every sibling after it
                // borrows the next slot up in turn, so width costs one slot,
                // not one per child.
                let slot = if acc.is_none() {
                    dst
                } else {
                    dst.checked_add(1).ok_or(LowerError::TooManySlots {
                        needed: usize::from(dst) + 2,
                    })?
                };
                // Inside an AND, every child after the first is gated on the
                // partial result. Inside an OR the inherited gate is passed
                // through unchanged — an OR may not gate on its own
                // accumulator, but it is still inside whatever AND encloses
                // it, and that gate remains sound.
                let child_gate = match (is_and, acc) {
                    (true, Some(a)) => Some(a),
                    _ => acc_gate,
                };
                let b = emit_gated(part, slot, child_gate, ops)?;
                acc = Some(match acc {
                    None => b,
                    Some(a) => {
                        ops.push(if is_and {
                            MaskOp::And { a, b, dst }
                        } else {
                            MaskOp::Or { a, b, dst }
                        });
                        Operand::Scratch(dst)
                    }
                });
            }
            acc.ok_or(LowerError::EmptyJunction)
        }
    }
}

/// Emit `n` with every comparison in its own slot and the skeleton fused.
fn emit_fused(n: &Node, ops: &mut Vec<MaskOp>) -> Result<Operand, LowerError> {
    let expr = assign_slots(n, ops)?;
    let first_free = u16::try_from(ops.len()).map_err(|_| LowerError::TooManySlots {
        needed: ops.len() + 1,
    })?;
    match fuse(&expr, first_free) {
        Ok(fused) => {
            ops.extend(fused.ops);
            Ok(fused.result)
        }
        Err(FuseError::SlotOverflow) => Err(LowerError::TooManySlots {
            needed: MAX_SCRATCH_SLOTS as usize + 1,
        }),
    }
}

/// Give each comparison the next slot and mirror the skeleton as a
/// [`BoolExpr`] over the resulting operands (n-ary junctions left-folded).
fn assign_slots(n: &Node, ops: &mut Vec<MaskOp>) -> Result<BoolExpr, LowerError> {
    match n {
        Node::Pred { pred, under } => {
            let dst = u16::try_from(ops.len()).map_err(|_| LowerError::TooManySlots {
                needed: ops.len() + 1,
            })?;
            ops.push(MaskOp::Pred {
                pred: *pred,
                under: under.map(|m| Operand::Plane(m.0)),
                dst,
            });
            Ok(BoolExpr::Leaf(Operand::Scratch(dst)))
        }
        Node::Plane(m) => Ok(BoolExpr::Leaf(Operand::Plane(m.0))),
        Node::Gather { fk, foreign, under } => {
            let dst = u16::try_from(ops.len()).map_err(|_| LowerError::TooManySlots {
                needed: ops.len() + 1,
            })?;
            // Baked into the op exactly like `Pred` above: the plane gate
            // decides which rows are gathered at all, so it is not left for
            // the fuser to AND in afterwards.
            ops.push(MaskOp::Gather {
                lane: *fk,
                foreign: *foreign,
                under: under.map(|m| Operand::Plane(m.0)),
                dst,
            });
            Ok(BoolExpr::Leaf(Operand::Scratch(dst)))
        }
        Node::Not(inner) => Ok(BoolExpr::Not(Box::new(assign_slots(inner, ops)?))),
        Node::And(parts) | Node::Or(parts) => {
            let is_and = matches!(n, Node::And(_));
            let mut acc: Option<BoolExpr> = None;
            for part in parts {
                let e = assign_slots(part, ops)?;
                acc = Some(match acc {
                    None => e,
                    Some(a) => {
                        if is_and {
                            BoolExpr::And(Box::new(a), Box::new(e))
                        } else {
                            BoolExpr::Or(Box::new(a), Box::new(e))
                        }
                    }
                });
            }
            acc.ok_or(LowerError::EmptyJunction)
        }
    }
}

/// `agg` read over `mask`.
fn terminal_of(agg: Agg, mask: Operand) -> Terminal {
    match agg {
        Agg::Count => Terminal::Count { mask },
        Agg::Any => Terminal::Any { mask },
        Agg::All => Terminal::All { mask },
        Agg::SumI32(c) => Terminal::MaskedSumI32 { mask, lane: c.0 },
        Agg::MinI32(c) => Terminal::MaskedMinI32 { mask, lane: c.0 },
        Agg::MaxI32(c) => Terminal::MaskedMaxI32 { mask, lane: c.0 },
        Agg::Rows => Terminal::Keep { mask },
        Agg::BlendI32 { then, els } => Terminal::BlendI32 {
            mask,
            then: then.0,
            els: els.0,
        },
        Agg::ScatterOrU32 { fk, out_rows } => Terminal::ScatterOrU32 {
            mask,
            lane: fk.0,
            out_rows,
        },
        Agg::CountDistinctOrderedU32 { key } => Terminal::CountKeyRunsU32 { mask, lane: key.0 },
        Agg::GroupSumI32 { key, val } => Terminal::GroupSumI32 {
            mask,
            key: key.0,
            val: val.0,
        },
        Agg::GroupSumViaI32 { fk, key, val } => Terminal::GroupSumViaI32 {
            mask,
            fk: fk.0,
            key: key.0,
            val: val.0,
        },
        Agg::GroupReduce { key, agg } => Terminal::GroupReduce {
            mask,
            key: match key {
                GroupAddr::Local(c) => GroupKey::Lane(c.0),
                GroupAddr::Via { fk, key } => GroupKey::Via {
                    fk: fk.0,
                    key: key.0,
                },
                GroupAddr::Pair { hi, lo, stride } => GroupKey::Pair {
                    hi: hi.0,
                    lo: lo.0,
                    stride,
                },
            },
            fold: agg.fold(),
        },
    }
}

/// One comparison → one `Pred`. Exhaustive, and the compiler keeps it so.
fn pred_of(col: Col, cmp: Cmp) -> Pred {
    let lane = col.0;
    match cmp {
        Cmp::EqI32(v) => Pred::EqI32 { lane, v },
        Cmp::NeI32(v) => Pred::NeI32 { lane, v },
        Cmp::LtI32(t) => Pred::LtI32 { lane, t },
        Cmp::LeI32(t) => Pred::LeI32 { lane, t },
        Cmp::GtI32(t) => Pred::GtI32 { lane, t },
        Cmp::GeI32(t) => Pred::GeI32 { lane, t },
        Cmp::EqU32(v) => Pred::EqU32 { lane, v },
        Cmp::NeU32(v) => Pred::NeU32 { lane, v },
        Cmp::MatchU32 { pattern, care } => Pred::MatchU32 {
            lane,
            pattern,
            care,
        },
        Cmp::MatchU64 { pattern, care } => Pred::MatchU64 {
            lane,
            pattern,
            care,
        },
        Cmp::EqU32Strided(v) => Pred::EqU32Strided { lane, v },
        Cmp::NeU32Strided(v) => Pred::NeU32Strided { lane, v },
        Cmp::MatchFacetStrided { pattern, care } => Pred::MatchFacetStrided {
            lane,
            pattern,
            care,
        },
        Cmp::MatchFacet16Strided { pattern, care } => Pred::MatchFacet16Strided {
            lane,
            pattern,
            care,
        },
        // Reads no lane: `lane` is provenance only (see `Cmp::Range`).
        Cmp::Range { lo, hi } => Pred::Range { lo, hi },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_graph_mask_risc::{
        execute_into, materialize_rows, reference_execute, words_for, Foreign, LaneRef, Out,
        Planes, Scratch, Value,
    };

    /// FAILS IF: `present_in_record` changes any byte but the named flag, or
    /// drops the caller's field pattern.
    #[test]
    fn present_in_record_adds_exactly_the_flag_bit() {
        let mut pattern = [0u8; 16];
        let mut care = [0u8; 16];
        pattern[0] = 0x05;
        care[0] = 0x0F;
        match Filter::present_in_record(Col(3), pattern, care, 12, 2) {
            Filter::Cmp(
                Col(3),
                Cmp::MatchFacet16Strided {
                    pattern: p,
                    care: c,
                },
            ) => {
                let (mut wp, mut wc) = (pattern, care);
                wp[12] = 1 << 2;
                wc[12] = 1 << 2;
                assert_eq!((p, c), (wp, wc));
            }
            other => panic!("unexpected leaf {other:?}"),
        }
    }

    /// FAILS IF: a flag outside the 16-byte register is accepted.
    #[test]
    #[should_panic(expected = "byte must be below 16")]
    fn present_in_record_refuses_byte_16() {
        let _ = Filter::present_in_record(Col(0), [0; 16], [0; 16], 16, 0);
    }

    /// FAILS IF: a bit past 7 is accepted.
    #[test]
    #[should_panic(expected = "bit must be below 8")]
    fn present_in_record_refuses_bit_8() {
        let _ = Filter::present_in_record(Col(0), [0; 16], [0; 16], 0, 8);
    }

    /// FAILS IF: `lower_sel` and `lower` disagree. For a selection that is a
    /// set, the fold over its positions must answer what the lowered program
    /// answers over its mask, for both admitted shapes and either conjunct
    /// order; every other query must be refused.
    #[test]
    fn lower_sel_answers_like_lower_for_a_set_and_refuses_the_rest() {
        use lance_graph_mask_risc::execute_sel;
        let n = 1000usize;
        let values: Vec<i32> = (0..n as i32).map(|i| (i * 37) % 201 - 100).collect();
        let positions: Vec<u32> = (0..n as u32).filter(|p| p % 7 == 3).collect();
        let mut mask = vec![0u64; words_for(n)];
        for &p in &positions {
            mask[p as usize / 64] |= 1u64 << (p % 64);
        }
        let lanes = [LaneRef::I32(&values)];
        let masks: [&[u64]; 1] = [&mask];
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let sel = Mask(0);
        let by_mask = |q: &Query| {
            let p = lower(q).unwrap();
            let mut scratch = Scratch::for_program(&p, n).unwrap();
            execute_into(&p, &planes, &Foreign::NONE, &mut scratch, Out::None).unwrap()
        };
        let by_positions =
            |q: &Query| execute_sel(lower_sel(q, sel).unwrap(), &planes, &positions).unwrap();

        let sum = Query {
            filter: Filter::plane(sel),
            agg: Agg::SumI32(Col(0)),
        };
        assert_eq!(by_positions(&sum), by_mask(&sum));
        assert_ne!(
            by_mask(&sum),
            Value::SumI64(0),
            "the corpus sums to something"
        );

        let mut some_counted = false;
        for t in [-101, -1, 0, 50, 100] {
            let gt = Filter::cmp(Col(0), Cmp::GtI32(t));
            for parts in [
                vec![Filter::plane(sel), gt.clone()],
                vec![gt.clone(), Filter::plane(sel)],
            ] {
                let q = Query {
                    filter: Filter::And(parts),
                    agg: Agg::Count,
                };
                assert_eq!(by_positions(&q), by_mask(&q), "t={t}");
                some_counted |= !matches!(by_mask(&q), Value::Count(0));
            }
        }
        assert!(some_counted);

        // Everything else is refused: the admission is two shapes, not a door.
        let gt = Filter::cmp(Col(0), Cmp::GtI32(0));
        let refused = [
            Query {
                filter: Filter::plane(sel),
                agg: Agg::Count,
            },
            Query {
                filter: Filter::plane(Mask(1)),
                agg: Agg::SumI32(Col(0)),
            },
            Query {
                filter: Filter::plane(sel),
                agg: Agg::MinI32(Col(0)),
            },
            Query {
                filter: gt.clone(),
                agg: Agg::Count,
            },
            Query {
                filter: Filter::And(vec![Filter::plane(sel), gt.clone()]),
                agg: Agg::SumI32(Col(0)),
            },
            Query {
                filter: Filter::And(vec![Filter::plane(sel), Filter::cmp(Col(0), Cmp::LtI32(0))]),
                agg: Agg::Count,
            },
            Query {
                filter: Filter::And(vec![Filter::plane(sel), gt.clone(), gt.clone()]),
                agg: Agg::Count,
            },
            Query {
                filter: Filter::And(vec![Filter::plane(Mask(1)), gt.clone()]),
                agg: Agg::Count,
            },
            Query {
                filter: Filter::Or(vec![Filter::plane(sel), gt]),
                agg: Agg::Count,
            },
        ];
        for q in &refused {
            assert_eq!(
                lower_sel(q, sel),
                Err(LowerError::NotASelectionFold),
                "{q:?}"
            );
        }
    }

    /// FAILS IF: the consumer boundary lets a fold's internal marker through,
    /// or mistakes a real value for an empty group. The `_sym` SUM case is the
    /// one a full-range consumer would misread: a group cancelling to `0` is
    /// present, a group left at `SYM_EMPTY_I64` is absent and becomes `0`.
    /// FAILS IF: `finish` normalizes only the sink it reads reachedness from.
    /// Here COUNT is first and the `_sym` SUM second, so the SUM's markers
    /// can only be cleared by the loop over the remaining sinks.
    #[test]
    fn finish_normalizes_every_sink_not_just_the_first() {
        let plan = lower_group_having(&GroupHaving {
            filter: Filter::cmp(Col(0), Cmp::EqU32(1)),
            key: GroupAddr::Local(Col(1)),
            groups: 3,
            aggs: vec![GroupAgg::Count, GroupAgg::SumI32(Col(2))],
            having: vec![(1, HavingCmp::Ge(0))],
        })
        .expect("lowers");
        let e = GroupFold::SumSymI32(0).seed();
        let mut count = [2i64, 0, 1];
        let mut sum = [0i64, e, -4];
        let out = plan
            .finish(&mut [&mut count[..], &mut sum[..]])
            .expect("shapes match");
        assert_eq!(out.present, vec![0b101]);
        assert_eq!(
            out.keep,
            vec![0b001],
            "group 0 sums to 0 (>= 0), group 2 to -4"
        );
        assert_eq!(sum, [0, 0, -4], "the second sink's marker is gone");
    }

    /// FAILS IF a zero-group HAVING lowers to programs the executor would
    /// refuse, instead of being refused at lowering with a named error.
    #[test]
    fn lower_group_avg_refuses_an_empty_group_universe_for_every_key_kind() {
        // The count half is `GroupReduce Count` for every key kind, and that
        // terminal needs a non-empty `Out::I64`: a K = 0 plan could never run.
        let filter = Filter::cmp(Col(0), Cmp::EqU32(1));
        let keys = [
            GroupAddr::Local(Col(1)),
            GroupAddr::Pair {
                hi: Col(1),
                lo: Col(2),
                stride: 3,
            },
        ];
        for key in keys {
            assert_eq!(
                lower_group_avg(&filter, key, Col(3), 0).map(|_| ()),
                Err(LowerError::EmptyGroupUniverse),
                "{key:?}"
            );
            // One group lowers: the refusal is about K alone.
            assert!(lower_group_avg(&filter, key, Col(3), 1).is_ok(), "{key:?}");
        }
    }

    #[test]
    fn lower_group_having_refuses_an_empty_group_universe() {
        let q = GroupHaving {
            filter: Filter::cmp(Col(0), Cmp::EqU32(1)),
            key: GroupAddr::Local(Col(1)),
            groups: 0,
            aggs: vec![GroupAgg::Count],
            having: vec![],
        };
        assert_eq!(lower_group_having(&q), Err(LowerError::EmptyGroupUniverse));
        // The same query with one group lowers: the refusal is about K alone.
        assert!(lower_group_having(&GroupHaving { groups: 1, ..q }).is_ok());
    }

    /// FAILS IF `finish` panics on a hand-built plan, or modifies the sinks
    /// before refusing one. Each case breaks exactly one shape rule; the
    /// sink carries a `_sym` marker that a premature normalization would
    /// have rewritten to 0.
    #[test]
    fn finish_refuses_a_malformed_plan_without_touching_the_sinks() {
        let good = lower_group_having(&GroupHaving {
            filter: Filter::cmp(Col(0), Cmp::EqU32(1)),
            key: GroupAddr::Local(Col(1)),
            groups: 2,
            aggs: vec![GroupAgg::SumI32(Col(2))],
            having: vec![(0, HavingCmp::Ge(0))],
        })
        .expect("lowers");
        let e = GroupFold::SumSymI32(0).seed();
        let cases = [
            GroupHavingPlan {
                programs: vec![],
                folds: vec![],
                having: vec![],
                ..good.clone()
            },
            // folds short, no HAVING: only the folds rule can refuse it
            // (otherwise `folds[0]` panics).
            GroupHavingPlan {
                folds: vec![],
                having: vec![],
                ..good.clone()
            },
            // folds long, no HAVING: only the folds rule can refuse it
            // (otherwise it silently succeeds with a fold matching no sink).
            GroupHavingPlan {
                folds: vec![GroupFold::SumSymI32(2), GroupFold::Count],
                having: vec![],
                ..good.clone()
            },
            GroupHavingPlan {
                having: vec![(1, HavingCmp::Ge(0))],
                ..good.clone()
            },
        ];
        for (n, plan) in cases.iter().enumerate() {
            let mut sink = [e, 5];
            let sinks: &mut [&mut [i64]] = if plan.programs.is_empty() {
                &mut []
            } else {
                &mut [&mut sink[..]]
            };
            let got = plan.finish(sinks);
            assert!(
                matches!(got, Err(HavingFinishError::MalformedPlan { .. })),
                "case {n}: {got:?}"
            );
            assert_eq!(sink, [e, 5], "case {n}: sinks modified before refusal");
        }
        // Silence half: the well-formed plan still finishes.
        let mut sink = [e, 5];
        assert!(good.finish(&mut [&mut sink[..]]).is_ok());
        assert_eq!(sink, [0, 5]);
    }

    #[test]
    fn normalize_group_sink_maps_every_marker_to_a_presence_bit() {
        let e = GroupFold::SumSymI32(0).seed();
        assert_eq!(e, i64::MIN, "the _sym marker");
        let mut sum = [0, e, 7, e];
        let p = normalize_group_sink(GroupFold::SumSymI32(0), &mut sum);
        assert_eq!(p, vec![0b0101]);
        assert_eq!(sum, [0, 0, 7, 0]);

        let mut min = [i64::MAX, -3];
        assert_eq!(
            normalize_group_sink(GroupFold::MinI32(0), &mut min),
            vec![0b10]
        );
        assert_eq!(min, [0, -3]);

        // COUNT: present iff non-zero, value untouched.
        let mut count = [0, 4];
        assert_eq!(
            normalize_group_sink(GroupFold::Count, &mut count),
            vec![0b10]
        );
        assert_eq!(count, [0, 4]);

        // Word boundary: group 64 lands in the second word.
        let mut wide = vec![e; 65];
        wide[64] = -1;
        assert_eq!(
            normalize_group_sink(GroupFold::SumSymI32(0), &mut wide),
            vec![0, 1]
        );
        assert!(!wide.contains(&e));
    }

    const N: usize = 1000;

    const VALS: Col = Col(0);
    const CLASS: Col = Col(1);
    const ALT: Col = Col(2);
    const ADDR: Col = Col(3);
    const ALPHA: Mask = Mask(0);
    const FOCUS: Mask = Mask(1);

    /// Three lanes and two resident planes, every tail bit clean.
    struct Fx {
        vals: Vec<i32>,
        classes: Vec<u32>,
        alt: Vec<i32>,
        /// An ADDRESS-ORDERED lane: row `i` holds address `i << 8`, so the
        /// top bits are a trie prefix and a prefix predicate must select a
        /// contiguous row range. That ordering is the fixture's whole point —
        /// on an unordered lane a prefix is just an equality with holes, and
        /// the range claim would be untestable.
        addr: Vec<u64>,
        masks: Vec<Vec<u64>>,
        /// Foreign tables' kept RESIDENT planes, indexed by
        /// `ForeignPlane.0` — empty for every single-table fixture;
        /// populated only by the two-table semijoin test, via a hand-built
        /// plane fixture (never a mask this module's own `lower` produced).
        foreign: Vec<Vec<u64>>,
        /// The EXACT row count each `foreign[i]` spans — needed because a
        /// word-rounded length alone cannot distinguish "row 63 of a 64-row
        /// table" from "the dirty tail of a 60-row one".
        foreign_rows: Vec<usize>,
        /// Foreign `u32` VALUE lanes, indexed by [`ForeignLane`] — opt-in and
        /// EMPTY for every single-table fixture, populated only by the
        /// `GroupSumViaI32` and `EqU32Via` tests via [`Fx::push_foreign_lane`].
        /// No existing fixture's shape moves.
        foreign_lanes: Vec<Vec<u32>>,
    }

    fn plane(n: usize, set: impl Fn(usize) -> bool) -> Vec<u64> {
        let mut words = vec![0u64; words_for(n)];
        for r in (0..n).filter(|&r| set(r)) {
            words[r / 64] |= 1u64 << (r % 64);
        }
        words
    }

    impl Fx {
        fn new(n: usize) -> Self {
            let vals = (0..n)
                .map(|i| ((i as i64 * 7) % 401 - 200) as i32)
                .collect();
            let classes = (0..n).map(|i| (i % 5) as u32).collect();
            let alt = (0..n).map(|i| ((i as i64 * 13) % 89 - 44) as i32).collect();
            let addr = (0..n).map(|i| (i as u64) << 8).collect();
            let masks = vec![plane(n, |r| r % 3 != 0), plane(n, |r| r % 7 == 0)];
            Fx {
                vals,
                classes,
                alt,
                addr,
                masks,
                foreign: Vec::new(),
                foreign_rows: Vec::new(),
                foreign_lanes: Vec::new(),
            }
        }

        /// Register a foreign table's kept RESIDENT plane at the next
        /// `ForeignPlane` index (`0`, `1`, …, in call order) and return that
        /// index. A hand-built fixture, never a mask [`lower`]/[`lower_fused`]
        /// produced — that is precisely what [`Filter::Semijoin`]'s
        /// precondition forbids.
        fn push_foreign(&mut self, bits: Vec<u64>, rows: usize) -> ForeignPlane {
            let idx = self.foreign.len() as u16;
            self.foreign.push(bits);
            self.foreign_rows.push(rows);
            ForeignPlane(idx)
        }

        /// Register a foreign `u32` VALUE lane at the next `ForeignLane`
        /// index (`0`, `1`, …, in call order) and return that index — used
        /// by both [`Agg::GroupSumViaI32`] and [`Filter::EqU32Via`].
        fn push_foreign_lane(&mut self, values: Vec<u32>) -> ForeignLane {
            let idx = self.foreign_lanes.len() as u16;
            self.foreign_lanes.push(values);
            ForeignLane(idx)
        }

        fn n(&self) -> usize {
            self.vals.len()
        }

        fn i32_at(&self, col: Col, row: usize) -> i32 {
            match col {
                VALS => self.vals[row],
                ALT => self.alt[row],
                other => panic!("{other:?} is not a signed lane of the fixture"),
            }
        }

        fn u32_at(&self, col: Col, row: usize) -> u32 {
            match col {
                CLASS => self.classes[row],
                other => panic!("{other:?} is not an unsigned lane of the fixture"),
            }
        }

        fn u64_at(&self, col: Col, row: usize) -> u64 {
            match col {
                ADDR => self.addr[row],
                other => panic!("{other:?} is not a 64-bit lane of the fixture"),
            }
        }

        fn bit(&self, m: Mask, row: usize) -> bool {
            (self.masks[usize::from(m.0)][row / 64] >> (row % 64)) & 1 == 1
        }

        /// The INDEPENDENT reading — a plain row loop that shares no code
        /// with the lowering. This is the oracle: a filter tree walked per
        /// row, which is exactly the shape this crate refuses to ship,
        /// written here because a test oracle is the one place it is
        /// licensed.
        fn oracle(&self, f: &Filter, row: usize) -> bool {
            match f {
                Filter::Cmp(col, cmp) => match *cmp {
                    Cmp::EqI32(x) => self.i32_at(*col, row) == x,
                    Cmp::NeI32(x) => self.i32_at(*col, row) != x,
                    Cmp::LtI32(x) => self.i32_at(*col, row) < x,
                    Cmp::LeI32(x) => self.i32_at(*col, row) <= x,
                    Cmp::GtI32(x) => self.i32_at(*col, row) > x,
                    Cmp::GeI32(x) => self.i32_at(*col, row) >= x,
                    Cmp::EqU32(x) => self.u32_at(*col, row) == x,
                    Cmp::NeU32(x) => self.u32_at(*col, row) != x,
                    Cmp::MatchU32 { pattern, care } => {
                        (self.u32_at(*col, row) ^ pattern) & care == 0
                    }
                    Cmp::MatchU64 { pattern, care } => {
                        (self.u64_at(*col, row) ^ pattern) & care == 0
                    }
                    Cmp::Range { lo, hi } => (lo as usize) <= row && row < (hi as usize),
                    Cmp::EqU32Strided(_)
                    | Cmp::NeU32Strided(_)
                    | Cmp::MatchFacetStrided { .. }
                    | Cmp::MatchFacet16Strided { .. } => {
                        panic!("this fixture has no strided lane (see strided_leaf_tests)")
                    }
                },
                Filter::Lanes { a, cmp, b } => {
                    let (a, b) = (self.i32_at(*a, row), self.i32_at(*b, row));
                    match cmp {
                        LaneCmp::GtI32 => a > b,
                        LaneCmp::GeI32 => a >= b,
                        LaneCmp::EqI32 => a == b,
                    }
                }
                Filter::Plane(m) => self.bit(*m, row),
                Filter::EqU32Via { fk, key, v } => {
                    let idx = self.u32_at(*fk, row) as usize;
                    let lane = &self.foreign_lanes[usize::from(key.0)];
                    idx < lane.len() && lane[idx] == *v
                }
                Filter::RangeI32Via { .. } => {
                    unreachable!("no foreign i32 lane in this fixture; see tests/sql_null_3vl.rs")
                }
                Filter::Semijoin { fk, foreign } => {
                    let idx = self.u32_at(*fk, row) as usize;
                    let bits = &self.foreign[usize::from(foreign.0)];
                    let rows = self.foreign_rows[usize::from(foreign.0)];
                    idx < rows && (bits[idx / 64] >> (idx % 64)) & 1 == 1
                }
                Filter::And(ps) => ps.iter().all(|p| self.oracle(p, row)),
                Filter::Or(ps) => ps.iter().any(|p| self.oracle(p, row)),
                Filter::Not(p) => !self.oracle(p, row),
            }
        }

        fn rows(&self, f: &Filter) -> Vec<usize> {
            (0..self.n()).filter(|&r| self.oracle(f, r)).collect()
        }

        fn with_planes<R>(&self, extra: &[Vec<u64>], f: impl FnOnce(&Planes<'_>) -> R) -> R {
            let lanes = [
                LaneRef::I32(&self.vals),
                LaneRef::U32(&self.classes),
                LaneRef::I32(&self.alt),
                LaneRef::U64(&self.addr),
            ];
            let masks: Vec<&[u64]> = self.masks.iter().chain(extra).map(Vec::as_slice).collect();
            f(&Planes {
                n_rows: self.n(),
                masks: &masks,
                lanes: &lanes,
            })
        }

        /// The executor, tiled per [`Scratch::for_program`]. A `Keep`
        /// terminal is handed an owned `Out::Mask` buffer (discarded here —
        /// `exec_mask` is the caller that wants the bits); every other
        /// terminal gets the caller's `out` or `Out::None`.
        fn exec(&self, program: &Program, extra: &[Vec<u64>], out: Option<&mut [i32]>) -> Value {
            self.with_planes(extra, |planes| {
                let mut scratch = Scratch::for_program(program, self.n()).expect("carves");
                let mut kept_buf = vec![0u64; words_for(self.n())];
                let dst = if matches!(program.terminal, Terminal::Keep { .. }) {
                    Out::Mask(&mut kept_buf)
                } else if let Some(o) = out {
                    Out::I32(o)
                } else {
                    Out::None
                };
                execute_into(program, planes, &Foreign::NONE, &mut scratch, dst).expect("runs")
            })
        }

        /// The executor on a `Keep` program: tiled execution lands the kept
        /// bits in the `Out::Mask` buffer this owns and returns, never in a
        /// scratch slot the caller must chase down by `Value::Mask`'s
        /// operand.
        fn exec_mask(&self, program: &Program, extra: &[Vec<u64>]) -> Vec<u64> {
            self.with_planes(extra, |planes| {
                let mut scratch = Scratch::for_program(program, self.n()).expect("carves");
                let mut kept = vec![0u64; words_for(self.n())];
                match execute_into(
                    program,
                    planes,
                    &Foreign::NONE,
                    &mut scratch,
                    Out::Mask(&mut kept),
                )
                .expect("runs")
                {
                    Value::Mask(_) => kept,
                    other => panic!("not a kept mask: {other:?}"),
                }
            })
        }

        /// mask-risc's own row-at-a-time oracle — a second independent arm.
        fn reference(&self, program: &Program, out: Option<&mut [i32]>) -> Value {
            self.with_planes(&[], |planes| {
                reference_execute(program, planes, out).expect("runs")
            })
        }

        fn count(&self, f: &Filter) -> usize {
            let q = Query {
                filter: f.clone(),
                agg: Agg::Count,
            };
            match self.exec(&lower(&q).expect("lowers"), &[], None) {
                Value::Count(c) => c,
                other => panic!("not a count: {other:?}"),
            }
        }
    }

    /// FAILS IF: an outer conjunction's accumulator replaces a plane gate
    /// established by an INNER conjunction, so the plane — already elided as
    /// implied — vanishes from the program entirely.
    ///
    /// The shape is `P1 AND (Plane(focus) AND P2)`. It is the one the survivor
    /// skip's own machinery cannot reach by the route the other gate tests
    /// take: the OUTER `AND` finds no plane among its parts, so it establishes
    /// no gate, while the INNER one establishes `focus`, sees `P2` vanish
    /// under it and drops it. Nothing in the outer scope then carries `focus`.
    ///
    /// Reported as a P1 by codex on PR #1235 and reproduced before it was
    /// believed: the oracle selected **29** rows of 512 and the emitted
    /// program selected **204**, its op list `GtI32 AND NeU32` with no trace
    /// of the plane. That is the failure mode this asserts against, and the
    /// op-list half is what distinguishes "the answer happened to match" from
    /// "the gate is actually there".
    #[test]
    fn a_nested_plane_survives_an_outer_accumulator() {
        let fx = Fx::new(512);
        let f = Filter::and([
            Filter::cmp(VALS, Cmp::GtI32(0)),
            Filter::and([Filter::plane(FOCUS), Filter::cmp(CLASS, Cmp::NeU32(0))]),
        ]);

        // Anti-vacuity, two-sided: the plane must actually exclude rows the
        // rest admits, or a lost gate would be invisible in the count.
        let without_plane = fx
            .rows(&Filter::and([
                Filter::cmp(VALS, Cmp::GtI32(0)),
                Filter::cmp(CLASS, Cmp::NeU32(0)),
            ]))
            .len();
        let expected = fx.rows(&f).len();
        assert!(
            expected > 0 && expected * 2 < without_plane,
            "the fixture must make the plane load-bearing: {expected} with it, \
             {without_plane} without"
        );

        assert_eq!(
            fx.count(&f),
            expected,
            "the plane was lost from the program"
        );

        // ...and structurally: SOME operand must still read `FOCUS`. A count
        // that happens to agree is not evidence the gate survived.
        let prog = lower(&Query {
            filter: f,
            agg: Agg::Count,
        })
        .expect("lowers");
        let reads_focus = prog.ops.iter().any(
            |op| matches!(op, MaskOp::Pred { under: Some(Operand::Plane(p)), .. } if *p == FOCUS.0),
        );
        assert!(
            reads_focus,
            "no op reads FOCUS — the nested plane is gone: {:?}",
            prog.ops
        );
    }

    /// `alpha & ((A & B) | C)` — the vertical slice.
    fn slice_filter() -> Filter {
        Filter::and([
            Filter::plane(ALPHA),
            Filter::or([
                Filter::and([
                    Filter::cmp(VALS, Cmp::GtI32(0)),
                    Filter::cmp(CLASS, Cmp::NeU32(0)),
                ]),
                Filter::cmp(VALS, Cmp::LtI32(-190)),
            ]),
        ])
    }

    /// FAILS IF: either lowering and an independent per-row reading of the
    /// same filter disagree.
    ///
    /// This is the whole claim of the crate — that a query expressed as
    /// masking ops answers what the query means — so it is checked against an
    /// oracle that never sees a `Program`, for the in-place AND the fused
    /// lowering, over shapes that exercise every gate rule: a gate over a
    /// nested `OR`, a gate that must survive a negation, a gate that must
    /// survive a foreign plane, two planes, a plane alone, an IN-list.
    #[test]
    fn every_lowered_filter_agrees_with_an_independent_per_row_reading() {
        let fx = Fx::new(N);
        let cases: Vec<(&str, Filter)> = vec![
            ("one leaf", Filter::cmp(VALS, Cmp::GtI32(0))),
            ("u32 leaf", Filter::cmp(CLASS, Cmp::EqU32(2))),
            ("a plane alone", Filter::plane(ALPHA)),
            (
                "and of two",
                Filter::and([
                    Filter::cmp(VALS, Cmp::GtI32(-50)),
                    Filter::cmp(CLASS, Cmp::NeU32(0)),
                ]),
            ),
            (
                "or of two",
                Filter::or([
                    Filter::cmp(VALS, Cmp::LtI32(-150)),
                    Filter::cmp(CLASS, Cmp::EqU32(4)),
                ]),
            ),
            ("not", Filter::negate(Filter::cmp(VALS, Cmp::GeI32(0)))),
            (
                "and of four — the width case",
                Filter::and([
                    Filter::cmp(VALS, Cmp::GtI32(-180)),
                    Filter::cmp(VALS, Cmp::LtI32(180)),
                    Filter::cmp(CLASS, Cmp::NeU32(3)),
                    Filter::cmp(CLASS, Cmp::NeU32(1)),
                ]),
            ),
            (
                "nested — or inside and, with a not",
                Filter::and([
                    Filter::cmp(VALS, Cmp::GeI32(-100)),
                    Filter::or([
                        Filter::cmp(CLASS, Cmp::EqU32(1)),
                        Filter::negate(Filter::cmp(VALS, Cmp::GtI32(100))),
                    ]),
                ]),
            ),
            (
                "ternary match — no SQL spelling, the substrate had it all along",
                Filter::cmp(
                    CLASS,
                    Cmp::MatchU32 {
                        pattern: 0b100,
                        care: 0b110,
                    },
                ),
            ),
            ("gate over a comparison", {
                Filter::and([Filter::plane(ALPHA), Filter::cmp(VALS, Cmp::GtI32(0))])
            }),
            ("gate over a nested or — the slice", slice_filter()),
            (
                "gate over a negation — the gate must stay a leaf",
                Filter::and([
                    Filter::plane(ALPHA),
                    Filter::negate(Filter::cmp(VALS, Cmp::GtI32(0))),
                ]),
            ),
            (
                "gate over an or with a negated arm",
                Filter::and([
                    Filter::plane(ALPHA),
                    Filter::or([
                        Filter::cmp(CLASS, Cmp::EqU32(3)),
                        Filter::negate(Filter::cmp(VALS, Cmp::GtI32(-100))),
                    ]),
                ]),
            ),
            (
                "gate beside a foreign plane — the foreign plane is a leaf",
                Filter::and([
                    Filter::plane(ALPHA),
                    Filter::plane(FOCUS),
                    Filter::cmp(VALS, Cmp::LtI32(50)),
                ]),
            ),
            (
                "two planes or'd, then a comparison",
                Filter::and([
                    Filter::or([Filter::plane(ALPHA), Filter::plane(FOCUS)]),
                    Filter::cmp(VALS, Cmp::NeI32(0)),
                ]),
            ),
            ("plane after the comparisons", {
                Filter::and([
                    Filter::cmp(VALS, Cmp::GtI32(-100)),
                    Filter::cmp(VALS, Cmp::LtI32(100)),
                    Filter::plane(FOCUS),
                ])
            }),
            (
                "a gated and nested under a gated and",
                Filter::and([
                    Filter::plane(ALPHA),
                    Filter::and([Filter::plane(FOCUS), Filter::cmp(VALS, Cmp::GtI32(-100))]),
                ]),
            ),
            ("not of a plane", Filter::negate(Filter::plane(ALPHA))),
            (
                "in-list over the class lane",
                Filter::in_u32(CLASS, [1, 3, 3]),
            ),
            (
                "in-list over the value lane",
                Filter::in_i32(VALS, [-200, 5, 100, 12]),
            ),
        ];

        for (label, f) in cases {
            let expected = fx.rows(&f).len();
            let q = Query {
                filter: f,
                agg: Agg::Count,
            };
            let inplace = lower(&q).expect("lowers in place");
            let fused = lower_fused(&q).expect("lowers fused");
            assert_eq!(
                fx.exec(&inplace, &[], None),
                Value::Count(expected),
                "{label}: the in-place program and the per-row oracle disagree"
            );
            assert_eq!(
                fx.exec(&fused, &[], None),
                Value::Count(expected),
                "{label}: the fused program and the per-row oracle disagree"
            );
            // Anti-vacuity: agreement on "nothing" or "everything" would hold
            // for a lowering that ignored the filter entirely.
            assert!(
                expected > 0 && expected < N,
                "{label} selects {expected}/{N} — a degenerate case proves nothing"
            );
        }
    }

    /// How `p` gates its comparisons, and whether `g` survives as an operand.
    ///
    /// Returns `(every comparison gated, some comparison gated on the
    /// ACCUMULATOR, g is never read as a Boolean operand)`.
    ///
    /// The middle field did not exist before accumulator gating: a gate that is
    /// a scratch slot is the partial result of the conjunction so far, so it
    /// NARROWS as the conjunction proceeds, where a plane gate is fixed. That
    /// narrowing is the mechanism row A1 is about.
    fn gate_shape(p: &Program, g: Mask) -> (bool, bool, bool) {
        let gate = Operand::Plane(g.0);
        let mut all_gated = true;
        let mut on_accumulator = false;
        let mut read_as_leaf = false;
        for op in &p.ops {
            match *op {
                MaskOp::Pred { under, .. } => match under {
                    Some(Operand::Scratch(_)) => on_accumulator = true,
                    Some(_) => {}
                    None => all_gated = false,
                },
                MaskOp::And { a, b, .. }
                | MaskOp::Or { a, b, .. }
                | MaskOp::Xor { a, b, .. }
                | MaskOp::AndNot { a, b, .. } => read_as_leaf |= a == gate || b == gate,
                MaskOp::Not { a, .. } => read_as_leaf |= a == gate,
                MaskOp::Ternlog { a, b, c, .. } => {
                    read_as_leaf |= a == gate || b == gate || c == gate;
                }
                // `lane` and `foreign` are plain indices; the only operand a
                // `Gather` reads is its gate, classified exactly as `Pred`'s.
                MaskOp::Gather { under, .. } => match under {
                    Some(Operand::Scratch(_)) => on_accumulator = true,
                    Some(_) => {}
                    None => all_gated = false,
                },
            }
        }
        let terminal_reads_gate = matches!(
            p.terminal,
            Terminal::Count { mask }
                | Terminal::Any { mask }
                | Terminal::All { mask }
                | Terminal::MaskedSumI32 { mask, .. }
                | Terminal::MaskedMinI32 { mask, .. }
                | Terminal::MaskedMaxI32 { mask, .. }
                | Terminal::BlendI32 { mask, .. }
                | Terminal::ScatterOrU32 { mask, .. }
                | Terminal::ScatterCountU32 { mask, .. }
                | Terminal::CountKeyRunsU32 { mask, .. }
                | Terminal::GroupSumI32 { mask, .. }
                | Terminal::GroupSumViaI32 { mask, .. }
                | Terminal::Keep { mask } if mask == gate
        );
        (
            all_gated,
            on_accumulator,
            !read_as_leaf && !terminal_reads_gate,
        )
    }

    /// FAILS IF: the survivor skip gates the wrong leaves, drops the gate where
    /// the drop is unsound, or stops narrowing onto the accumulator.
    ///
    /// - **can-fire.** Under `alpha & ((A & B) | C)` every comparison is gated
    ///   and alpha is never read as a Boolean operand; under the in-place
    ///   lowering at least one comparison is gated on the ACCUMULATOR.
    /// - **can-stay-silent.** Under `alpha & !X` the comparison is still gated,
    ///   but alpha IS read as a leaf — `!(alpha & X)` is 1 exactly where alpha
    ///   is 0, so dropping it would be unsound.
    /// - **the foreign plane.** A second plane beside the gate stays an
    ///   ordinary leaf; it does not become a second gate.
    ///
    /// The differential holds either way; this pins the SHAPE, so a walk that
    /// dropped the gate under a negation — or one that quietly stopped gating
    /// on the accumulator, which no count would ever notice — fails here.
    #[test]
    fn the_gate_reaches_every_comparison_and_is_dropped_only_where_it_vanishes() {
        for (is_inplace, lowering) in [(true, lower as fn(&Query) -> _), (false, lower_fused)] {
            let slice = lowering(&Query {
                filter: slice_filter(),
                agg: Agg::Count,
            })
            .expect("lowers");
            let (gated, on_acc, dropped) = gate_shape(&slice, ALPHA);
            assert!(
                gated && dropped,
                "the slice: every predicate gated, alpha implied: {:?}",
                slice.ops
            );
            // ⊘ RE-PINNED. This asserted `on_acc` for the in-place lowering:
            // inside a plane's own AND, later comparisons narrowed onto the
            // running accumulator rather than onto the plane. That override
            // is what the codex P1 on PR #1235 showed to be UNSOUND once an
            // outer conjunction supplies an unrelated accumulator, so
            // [`emit_gated`] now always prefers the plane and the assertion
            // became false. It is inverted rather than deleted, because the
            // property is load-bearing in the other direction: a plane gate
            // must never be silently replaced.
            //
            // A1's lever is untouched and is pinned separately by
            // `skip_ordering_moves_the_work_and_never_the_answer`, whose
            // conjunction carries no plane — those preds still gate on the
            // accumulator.
            //
            // ⊘ AND IT IS A REAL FALSIFIER ON ONE ARM ONLY. `assign_slots`
            // never emits a `Scratch` gate at all, so on the FUSED arm no
            // input can make this fail — it passes structurally, not because
            // the property holds. The in-place arm is where it bites, and
            // where restoring the pre-fix gate line turns it red. Asserting
            // the two separately is the point: a single `assert!` run over
            // both arms reads as twice the evidence and is once.
            if is_inplace {
                assert!(
                    !on_acc,
                    "a plane-gated comparison narrowed onto the accumulator \
                     instead of the plane — the codex-P1 override is back: {:?}",
                    slice.ops
                );
            } else {
                assert!(
                    !slice.ops.iter().any(|op| matches!(
                        op,
                        MaskOp::Pred {
                            under: Some(Operand::Scratch(_)),
                            ..
                        }
                    )),
                    "the fused arm is expected to carry no scratch gate at \
                     all; if that ever changes, the in-place assertion above \
                     stops being the only place this is tested: {:?}",
                    slice.ops
                );
            }

            let negated = lowering(&Query {
                filter: Filter::and([
                    Filter::plane(ALPHA),
                    Filter::negate(Filter::cmp(VALS, Cmp::GtI32(0))),
                ]),
                agg: Agg::Count,
            })
            .expect("lowers");
            let (gated, _, dropped) = gate_shape(&negated, ALPHA);
            assert!(
                gated && !dropped,
                "under a negation: still gated, but alpha stays a leaf: {:?}",
                negated.ops
            );

            let foreign = lowering(&Query {
                filter: Filter::and([
                    Filter::plane(ALPHA),
                    Filter::plane(FOCUS),
                    Filter::cmp(VALS, Cmp::LtI32(50)),
                ]),
                agg: Agg::Count,
            })
            .expect("lowers");
            let (gated, _, dropped) = gate_shape(&foreign, ALPHA);
            assert!(gated && dropped, "the first plane gates: {:?}", foreign.ops);
            assert!(
                !gate_shape(&foreign, FOCUS).2,
                "the foreign plane is read as a leaf, not gated away: {:?}",
                foreign.ops
            );
        }
    }

    /// FAILS IF: a resident plane costs an op or a slot.
    ///
    /// `SELECT count(*) FROM t` is the plane's population; the program is
    /// empty, the terminal reads the plane, and projection returns the plane
    /// itself rather than a copy of it.
    #[test]
    fn a_resident_plane_alone_is_a_zero_op_program() {
        let fx = Fx::new(N);
        let expected = fx.rows(&Filter::plane(ALPHA)).len();
        assert!(expected > 0 && expected < N);
        for lowering in [lower, lower_fused] {
            let count = lowering(&Query {
                filter: Filter::plane(ALPHA),
                agg: Agg::Count,
            })
            .expect("lowers");
            assert!(count.ops.is_empty(), "{:?}", count.ops);
            assert_eq!(count.scratch_slots, 0);
            assert_eq!(
                count.terminal,
                Terminal::Count {
                    mask: Operand::Plane(0)
                }
            );
            assert_eq!(fx.exec(&count, &[], None), Value::Count(expected));

            let rows = lowering(&Query {
                filter: Filter::plane(ALPHA),
                agg: Agg::Rows,
            })
            .expect("lowers");
            assert_eq!(
                fx.exec(&rows, &[], None),
                Value::Mask(Operand::Plane(0)),
                "projection of a plane is the plane, not a copy"
            );
        }
    }

    /// FAILS IF: the fused lowering does not buy passes with slots — or buys
    /// nothing.
    ///
    /// On the slice, in place is two Boolean passes (an AND, then an OR) in
    /// two slots; fused is one ternlog in four. Both are pinned, so a fuser
    /// that stopped fusing OR an in-place emitter that started allocating per
    /// leaf would each fail their own line.
    #[test]
    fn the_fused_lowering_trades_slots_for_passes() {
        let q = Query {
            filter: slice_filter(),
            agg: Agg::Count,
        };
        let inplace = lower(&q).expect("lowers");
        let fused = lower_fused(&q).expect("lowers");

        assert_eq!(inplace.op_histogram().predicates, 3);
        assert_eq!(fused.op_histogram().predicates, 3);
        assert_eq!(inplace.op_histogram().mask_passes(), 2);
        assert_eq!(fused.op_histogram().mask_passes(), 1);
        assert_eq!(fused.op_histogram().ternlog, 1);
        assert_eq!(inplace.scratch_slots, 2);
        assert_eq!(fused.scratch_slots, 4);
    }

    /// FAILS IF: a junction allocates a slot per child in the in-place form.
    ///
    /// Children fold left-to-right into the first child's slot, so width is
    /// free and only DEPTH costs. Without this a 64-wide conjunction would ask
    /// for a 64-slot arena — a scratch allocation proportional to the query's
    /// text rather than to its shape. The fused form DOES pay width, and that
    /// is pinned too: it is the trade, not a defect.
    #[test]
    fn a_wide_conjunction_costs_one_extra_slot_not_one_per_child() {
        let wide = Query {
            filter: Filter::and((0..32).map(|i| Filter::cmp(VALS, Cmp::NeI32(i)))),
            agg: Agg::Count,
        };
        let p = lower(&wide).expect("lowers");
        assert_eq!(
            p.scratch_slots, 2,
            "32 children must cost depth-2, not 32 slots"
        );
        let pf = lower_fused(&wide).expect("lowers");
        assert!(
            pf.scratch_slots >= 32,
            "fused pays one slot per comparison: {}",
            pf.scratch_slots
        );

        // Paired: DEPTH does cost, or the constant above would be vacuous.
        let deep = Query {
            filter: Filter::and([
                Filter::cmp(VALS, Cmp::GtI32(0)),
                Filter::or([
                    Filter::cmp(CLASS, Cmp::EqU32(1)),
                    Filter::and([
                        Filter::cmp(VALS, Cmp::LtI32(50)),
                        Filter::cmp(CLASS, Cmp::NeU32(2)),
                    ]),
                ]),
            ]),
            agg: Agg::Count,
        };
        let pd = lower(&deep).expect("lowers");
        assert!(
            pd.scratch_slots > p.scratch_slots,
            "depth must cost more than width: deep={} wide={}",
            pd.scratch_slots,
            p.scratch_slots
        );
    }

    /// FAILS IF: an empty AND/OR — or the `IN ()` that is one — is folded to
    /// a constant instead of refused.
    ///
    /// An empty conjunction is `true` and an empty disjunction is `false`, so
    /// whichever identity the code picked would silently be the answer to a
    /// query the caller built by accident.
    ///
    /// Disable note, because a single-site run misreads: the refusal is
    /// spelled at THREE sites ([`walk_all`], [`emit_inplace`],
    /// [`assign_slots`]) and disabling any one leaves this green — not
    /// because the test is vacuous but because the other two still catch it.
    /// Disabling all three together is what turns it red. A future session
    /// measuring one site and concluding "not load-bearing" would be reading
    /// the redundancy, not the guard.
    #[test]
    fn an_empty_junction_is_refused_rather_than_folded_to_an_identity() {
        for f in [
            Filter::And(vec![]),
            Filter::Or(vec![]),
            Filter::in_u32(CLASS, []),
            Filter::in_i32(VALS, []),
            Filter::and([Filter::plane(ALPHA), Filter::Or(vec![])]),
        ] {
            let q = Query {
                filter: f.clone(),
                agg: Agg::Count,
            };
            assert_eq!(lower(&q), Err(LowerError::EmptyJunction), "{f:?}");
            assert_eq!(lower_fused(&q), Err(LowerError::EmptyJunction), "{f:?}");
        }
    }

    /// FAILS IF: an IN-list is anything other than the disjunction it claims
    /// to be.
    ///
    /// Structural equality with the hand-built OR, and agreement with the
    /// oracle; duplicates in the set are harmless because they are harmless
    /// in an OR.
    #[test]
    fn an_in_list_is_a_disjunction_of_equalities() {
        let fx = Fx::new(N);
        let by_hand = Filter::or([
            Filter::cmp(CLASS, Cmp::EqU32(1)),
            Filter::cmp(CLASS, Cmp::EqU32(3)),
            Filter::cmp(CLASS, Cmp::EqU32(3)),
        ]);
        let in_list = Filter::in_u32(CLASS, [1, 3, 3]);
        assert_eq!(in_list, by_hand);
        let expected = (0..N).filter(|&r| [1, 3].contains(&fx.classes[r])).count();
        assert_eq!(fx.count(&in_list), expected);
        assert!(expected > 0 && expected < N);
    }

    /// FAILS IF: the aggregates and the projections do not read the filter's
    /// mask.
    ///
    /// `Count`/`Any`/`All`/`Sum`/`Min`/`Max`/`Rows`/`Blend` over the SAME
    /// filter must be mutually consistent with the per-row oracle — an
    /// aggregate wired to the wrong operand would still return a plausible
    /// number, and a blend wired to the wrong lane a plausible column.
    #[test]
    fn every_aggregate_and_projection_reads_the_same_filter_mask() {
        let fx = Fx::new(N);
        let f = Filter::and([
            Filter::plane(ALPHA),
            Filter::cmp(VALS, Cmp::GtI32(-100)),
            Filter::cmp(CLASS, Cmp::EqU32(3)),
        ]);
        let rows = fx.rows(&f);
        assert!(
            !rows.is_empty() && rows.len() < N,
            "fixture must be a proper subset"
        );

        let sum: i64 = rows.iter().map(|&r| i64::from(fx.vals[r])).sum();
        let min = rows.iter().map(|&r| fx.vals[r]).min();
        let max = rows.iter().map(|&r| fx.vals[r]).max();

        let q = |agg| Query {
            filter: f.clone(),
            agg,
        };
        let run = |agg| fx.exec(&lower(&q(agg)).expect("lowers"), &[], None);
        assert_eq!(run(Agg::Count), Value::Count(rows.len()));
        assert_eq!(run(Agg::Any), Value::Bool(true));
        assert_eq!(run(Agg::All), Value::Bool(false));
        assert_eq!(run(Agg::SumI32(VALS)), Value::SumI64(sum));
        assert_eq!(run(Agg::MinI32(VALS)), Value::OptI32(min));
        assert_eq!(run(Agg::MaxI32(VALS)), Value::OptI32(max));

        // Projection: the kept mask materialises to exactly the oracle's rows.
        let kept = fx.exec_mask(&lower(&q(Agg::Rows)).expect("lowers"), &[]);
        assert_eq!(materialize_rows(&kept, N), rows);

        // CASE: every row reads `then` where the filter holds, `els` where not.
        let mut out = vec![0i32; N];
        assert_eq!(
            fx.exec(
                &lower(&q(Agg::BlendI32 {
                    then: VALS,
                    els: ALT
                }))
                .expect("lowers"),
                &[],
                Some(&mut out),
            ),
            Value::Blended
        );
        let expected: Vec<i32> = (0..N)
            .map(|r| {
                if fx.oracle(&f, r) {
                    fx.vals[r]
                } else {
                    fx.alt[r]
                }
            })
            .collect();
        assert_eq!(out, expected);
        assert!(
            out.iter().zip(&fx.vals).any(|(o, v)| o != v),
            "the blend must actually pick from `els` somewhere"
        );
    }

    /// FAILS IF: the two-phase GROUP BY does not partition the filtered rows
    /// by key.
    ///
    /// Per-group counts and sums equal the oracle's, and the counts sum to
    /// the ungrouped filtered count: a group program that ignored the key
    /// would report the total K times, one that ignored the kept filter
    /// would report the unfiltered class sizes, and either breaks the
    /// partition identity.
    #[test]
    fn a_group_by_partitions_the_filtered_rows_by_key() {
        let fx = Fx::new(N);
        let filter = Filter::and([Filter::plane(ALPHA), Filter::cmp(VALS, Cmp::GtI32(0))]);
        let rows = fx.rows(&filter);
        let groups = 5u32;
        let filter_plane = u16::try_from(fx.masks.len()).expect("fits");

        for agg in [Agg::Count, Agg::SumI32(VALS)] {
            let plan = lower_group_by(
                &GroupBy {
                    filter: filter.clone(),
                    key: CLASS,
                    groups,
                    agg,
                },
                filter_plane,
            )
            .expect("lowers");
            assert_eq!(plan.groups.len(), groups as usize);
            assert_eq!(plan.filter_plane, filter_plane);

            let kept = fx.exec_mask(&plan.filter, &[]);
            let extra = vec![kept];
            let results: Vec<Value> = plan
                .groups
                .iter()
                .map(|p| fx.exec(p, &extra, None))
                .collect();

            for (g, value) in results.iter().enumerate() {
                let members: Vec<usize> = rows
                    .iter()
                    .copied()
                    .filter(|&r| fx.classes[r] == g as u32)
                    .collect();
                let expected = match agg {
                    Agg::Count => Value::Count(members.len()),
                    Agg::SumI32(_) => {
                        Value::SumI64(members.iter().map(|&r| i64::from(fx.vals[r])).sum())
                    }
                    other => unreachable!("{other:?}"),
                };
                assert_eq!(*value, expected, "group {g}");
                assert!(!members.is_empty(), "group {g} must be non-empty to count");
            }
            if agg == Agg::Count {
                let total: usize = results
                    .iter()
                    .map(|v| match v {
                        Value::Count(c) => *c,
                        other => panic!("{other:?}"),
                    })
                    .sum();
                assert_eq!(total, rows.len(), "the groups partition the filter");
                assert!(rows.len() < N);
            }
        }

        assert_eq!(
            lower_group_by(
                &GroupBy {
                    filter,
                    key: CLASS,
                    groups,
                    agg: Agg::BlendI32 {
                        then: VALS,
                        els: ALT
                    },
                },
                filter_plane,
            ),
            Err(LowerError::GroupedBlend)
        );
    }

    /// FAILS IF: the semantic fold changes a single group sum, or silently
    /// starts claiming an aggregate for which the executing algebra has no
    /// grouped terminal.
    ///
    /// The old spelling is intentionally exercised in full:
    ///
    /// `filter -> Keep/Out::Mask -> K gated SUM programs`.
    ///
    /// The semantic spelling is:
    ///
    /// `filter -> GroupSumI32/Out::I64`.
    ///
    /// Identical answers make the rewrite lawful. The structural assertions
    /// pin why it is scheduler work rather than merely another API: K+1
    /// programs and an O(N) intermediate become one program and the demanded
    /// O(K) result sink.
    #[test]
    fn semantic_group_sum_collapses_the_materialized_k_fold_forest() {
        let fx = Fx::new(N);
        let groups = 5u32;
        let filter = Filter::and([Filter::plane(ALPHA), Filter::cmp(VALS, Cmp::GtI32(0))]);
        let grouped = GroupBy {
            filter,
            key: CLASS,
            groups,
            agg: Agg::SumI32(ALT),
        };

        // Reference shape: the existing two-phase lowering.
        let filter_plane = u16::try_from(fx.masks.len()).expect("fits");
        let forest = lower_group_by(&grouped, filter_plane).expect("forest lowers");
        assert_eq!(forest.groups.len(), groups as usize);
        assert!(
            matches!(forest.filter.terminal, Terminal::Keep { .. }),
            "the old path must materialise its kept population between phases"
        );
        let kept = fx.exec_mask(&forest.filter, &[]);
        assert_eq!(
            kept.len(),
            words_for(N),
            "the old bridge is population-sized"
        );
        let extra = vec![kept];
        let forest_sums: Vec<i64> = forest
            .groups
            .iter()
            .map(|p| match fx.exec(p, &extra, None) {
                Value::SumI64(n) => n,
                other => panic!("group SUM returned {other:?}"),
            })
            .collect();

        // Semantic shape: one program, no kept mask handed to a second one.
        let folded = lower_group_by_semantic(&grouped)
            .expect("semantic lowering itself succeeds")
            .expect("SUM has an exact grouped terminal");
        let scheduled = lower_group_by_auto(&grouped, filter_plane).expect("auto lowering");
        match scheduled {
            GroupLowering::Folded {
                program,
                groups: scheduled_groups,
            } => {
                assert_eq!(scheduled_groups, groups);
                assert_eq!(program, folded);
            }
            GroupLowering::Forest(_) => {
                panic!("a proved GROUP_SUM law must be applied before fan-out")
            }
        }
        assert!(
            matches!(
                folded.terminal,
                Terminal::GroupSumI32 {
                    key,
                    val,
                    ..
                } if key == CLASS.0 && val == ALT.0
            ),
            "the rewrite must land on the executing grouped primitive"
        );
        let mut scratch = Scratch::for_program(&folded, fx.n()).expect("carves");
        let mut folded_sums = vec![0i64; groups as usize];
        let value = fx.with_planes(&[], |planes| {
            execute_into(
                &folded,
                planes,
                &Foreign::NONE,
                &mut scratch,
                Out::I64(&mut folded_sums),
            )
            .expect("folded group sum runs")
        });
        assert_eq!(value, Value::GroupSummed);
        assert_eq!(folded_sums, forest_sums);

        // The scheduler is rule-driven, not aspirational: no grouped
        // primitive means no rewrite.
        let zero_groups = GroupBy {
            filter: grouped.filter.clone(),
            key: CLASS,
            groups: 0,
            agg: Agg::SumI32(ALT),
        };
        assert!(
            lower_group_by_semantic(&zero_groups)
                .expect("zero groups is not an error")
                .is_none(),
            "K=0 is not equivalent to GroupSumI32 with an empty sink"
        );

        // COUNT / MIN / MAX now have an exact grouped primitive
        // (`Terminal::GroupReduce`), so they fold too — and the folded sink
        // must agree with the K-program forest group by group. An empty
        // MIN/MAX group is `OptI32(None)` on the forest and the fold's seed
        // in the sink; that correspondence is asserted, not assumed.
        for agg in [Agg::Count, Agg::MinI32(ALT), Agg::MaxI32(ALT)] {
            let g = GroupBy {
                filter: grouped.filter.clone(),
                key: CLASS,
                groups,
                agg,
            };
            let forest = lower_group_by(&g, filter_plane).expect("forest lowers");
            let kept = fx.exec_mask(&forest.filter, &[]);
            let extra = vec![kept];
            let program = match lower_group_by_auto(&g, filter_plane).expect("auto lowering") {
                GroupLowering::Folded { program, groups: k } => {
                    assert_eq!(k, groups);
                    program
                }
                GroupLowering::Forest(_) => panic!("{agg:?} has a grouped law and must fold"),
            };
            let fold = match program.terminal {
                Terminal::GroupReduce {
                    key: GroupKey::Lane(k),
                    fold,
                    ..
                } => {
                    assert_eq!(k, CLASS.0);
                    fold
                }
                other => panic!("{agg:?} folded onto {other:?}, not GroupReduce"),
            };
            let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
            let mut sink = vec![0x5a5a_5a5a_i64; groups as usize];
            let value = fx.with_planes(&[], |planes| {
                execute_into(
                    &program,
                    planes,
                    &Foreign::NONE,
                    &mut scratch,
                    Out::I64(&mut sink),
                )
                .expect("folded group reduce runs")
            });
            assert_eq!(value, Value::GroupReduced);
            let mut non_empty = 0;
            for (gi, p) in forest.groups.iter().enumerate() {
                let expect = match fx.exec(p, &extra, None) {
                    Value::Count(n) => n as i64,
                    Value::OptI32(Some(v)) => {
                        non_empty += 1;
                        i64::from(v)
                    }
                    Value::OptI32(None) => fold.seed(),
                    other => panic!("forest {agg:?} returned {other:?}"),
                };
                assert_eq!(sink[gi], expect, "{agg:?} group {gi}");
            }
            if !matches!(agg, Agg::Count) {
                assert!(non_empty > 0, "{agg:?}: fixture must populate some group");
            }
        }

        // ROWS has no keyed-reduction law: it stays irreducible forest residue.
        let rows = GroupBy {
            filter: grouped.filter.clone(),
            key: CLASS,
            groups,
            agg: Agg::Rows,
        };
        assert!(lower_group_by_semantic(&rows)
            .expect("unsupported is not an error")
            .is_none());
        assert!(
            matches!(
                lower_group_by_auto(&rows, filter_plane).expect("valid fallback lowering"),
                GroupLowering::Forest(_)
            ),
            "Rows must remain executable as irreducible forest residue"
        );

        let invalid = GroupBy {
            filter: grouped.filter.clone(),
            key: CLASS,
            groups,
            agg: Agg::BlendI32 {
                then: VALS,
                els: ALT,
            },
        };
        assert!(lower_group_by_semantic(&invalid)
            .expect("semantic pass merely declines Blend")
            .is_none());
        assert_eq!(
            lower_group_by_auto(&invalid, filter_plane),
            Err(LowerError::GroupedBlend),
            "automatic scheduling must preserve the legacy invalid-shape refusal"
        );
    }

    /// FAILS IF: an address prefix does not select a CONTIGUOUS row range, or
    /// the range is not the size the prefix arithmetic says it is.
    ///
    /// This is the matrix's §5.1 claim — *the address IS the trie, so a prefix
    /// predicate is a range rather than a sweep* — made checkable instead of
    /// asserted. It matters because the whole "better than faithful" argument
    /// rests on it: DuckDB has the compressed range in `SequenceVector` and
    /// throws it away at `ToUnifiedFormat`, then rebuilds it as a per-row index
    /// loop in `DataChunk::Slice`. If V3's prefix did not actually select a
    /// range, keeping the range would be keeping nothing.
    ///
    /// Two-sided, because "selects a contiguous run" alone would hold for a
    /// predicate that selected everything: each additional significant bit must
    /// HALVE the run, and the widest prefix must select exactly one row.
    #[test]
    fn an_address_prefix_selects_exactly_a_contiguous_trie_subtree() {
        // A POWER-OF-TWO population, deliberately: a subtree can only halve
        // cleanly while it still fits inside the population. At N = 1000 the
        // widest prefix here selects 1000 rather than 1024, and the halving
        // claim then reads as a defect when it is a fixture artifact — which
        // is exactly what the first version of this test measured.
        const POW2: usize = 1024;
        let fx = Fx::new(POW2);
        // The lane is `row << 8`, so bit 8 + k of the address is bit k of the
        // row index: a prefix of `24 + b` significant bits pins the top `b`
        // bits of the row index and leaves `24 - 8 = 16`... stated the way the
        // arithmetic actually runs, `care = !0 << (64 - bits)`, and a row
        // survives when its address agrees on those bits.
        let base_row = 384usize;
        let base = fx.addr[base_row];
        // The arithmetic, stated so the expected sizes are DERIVED and not
        // fitted to what the code happened to return: row `r` sits at address
        // `r << 8`, so row bit `k` is address bit `8 + k`. A prefix of `bits`
        // significant bits pins address bits `[64 - bits, 63]`, hence row bits
        // `k >= 56 - bits`, leaving `clamp(56 - bits, 0, 10)` of them free — a
        // subtree of `2^free` consecutive rows.
        let subtree_of = |bits: u32| 1usize << (56u32.saturating_sub(bits).min(10));

        let mut previous: Option<usize> = None;
        for bits in [46u32, 47, 48, 49, 50] {
            let f = Filter::prefix_u64(ADDR, base, bits);
            let rows = fx.rows(&f);
            assert!(!rows.is_empty(), "bits={bits} selected nothing");

            // Contiguous: the selected rows are consecutive, with no holes.
            // A sweep over an unordered lane could not satisfy this, which is
            // exactly the property being claimed.
            let first = rows[0];
            assert!(
                rows.iter().enumerate().all(|(i, &r)| r == first + i),
                "bits={bits} selected a non-contiguous set: {:?}..",
                &rows[..rows.len().min(8)]
            );
            assert!(
                rows.contains(&base_row),
                "bits={bits} must contain the row the prefix was taken from"
            );

            // Each extra significant bit halves the subtree. That is the
            // arithmetic the prefix IS; a care mask built wrongly would still
            // select a contiguous run, just the wrong one.
            assert_eq!(
                rows.len(),
                subtree_of(bits),
                "bits={bits} selected {} rows; the prefix arithmetic says {}",
                rows.len(),
                subtree_of(bits)
            );
            if let Some(prev) = previous {
                assert_eq!(
                    rows.len() * 2,
                    prev,
                    "bits={bits} selected {} rows against {prev} for one bit fewer \
                     — a trie level must halve",
                    rows.len()
                );
            }
            previous = Some(rows.len());
        }
        // 48 is the byte boundary — the row index's hi byte, one 256-row
        // block, a 2-nibble cell of the OGAR tier tile. 46, 47, 49 and 50 are
        // not nibble-aligned: not cells of the codebook's 4-ary-per-byte
        // cascade, but every one a legal, exact selection radius — the V3
        // variant masks a unit by its own facet × a STEPLESS distance from
        // root (operator, 2026-09-15). The comparator is a ternary match on
        // any care mask; the halving is its arithmetic and holds through
        // every boundary.
        assert_eq!(
            previous,
            Some(64),
            "the 50-bit prefix pins the row index down to 64 rows — a quarter of \
             the 256-row block that /48 selects"
        );

        // The widest prefix is a single address; the empty one is every row.
        assert_eq!(fx.count(&Filter::prefix_u64(ADDR, base, 64)), 1);
        assert_eq!(fx.count(&Filter::prefix_u64(ADDR, base, 0)), POW2);
    }

    /// FAILS IF: the 64-bit ternary match disagrees with an independent per-row
    /// reading, or the lowered program does not reach the `U64` lane at all.
    ///
    /// `Pred::MatchU64` shipped with the IR in PR3 and this crate could not
    /// spell it, so a borrowed `LaneRef::U64` — edge targets, ids, addresses —
    /// was queryable by nothing. The anti-vacuity half matters more than usual
    /// here: a care mask of zero matches every row, which is a real answer and
    /// a useless test.
    #[test]
    fn the_64_bit_ternary_match_agrees_with_a_per_row_reading() {
        let fx = Fx::new(N);
        let cases: [(&str, u64, u64); 3] = [
            ("one low nibble of the address", 0x300, 0xF00),
            ("a sparse care mask", 0x2_0100, 0x3_0100),
            ("every bit — exact equality", fx.addr[7], u64::MAX),
        ];
        for (label, pattern, care) in cases {
            let f = Filter::cmp(ADDR, Cmp::MatchU64 { pattern, care });
            let expected = fx.rows(&f).len();
            assert_eq!(fx.count(&f), expected, "{label}");
            assert!(
                expected > 0 && expected < N,
                "{label} selects {expected}/{N} — a degenerate case proves nothing"
            );
        }
        // Composed with the rest of the vocabulary, so the U64 lane is not a
        // second world that only works alone.
        // 48 significant bits, not 56: at 56 the subtree is a SINGLE row, and
        // whether the conjunction is non-empty then turns on whether that one
        // row happens to satisfy the other two conjuncts — which it does not,
        // so the first version measured 0/1000 and looked like a defect. A
        // 256-row subtree is what makes this a composition test rather than a
        // coin flip.
        let mixed = Filter::and([
            Filter::plane(ALPHA),
            Filter::prefix_u64(ADDR, fx.addr[500], 48),
            Filter::cmp(CLASS, Cmp::NeU32(0)),
        ]);
        let expected = fx.rows(&mixed).len();
        assert!(expected > 0 && expected < N, "{expected}/{N}");
        assert_eq!(fx.count(&mixed), expected);
    }

    /// FAILS IF: skip-ordering changes the ANSWER, or does not change the
    /// ORDER, or stops being stable for equal scores.
    ///
    /// The safety property is the one that matters most: `AND` is commutative,
    /// so reordering may move work and must never move the result. A lowering
    /// that reordered children but got the gate chain wrong would produce a
    /// different count, and the per-row oracle would catch it — which is why
    /// the answer is checked against the oracle and not merely against the
    /// unordered lowering.
    ///
    /// Then the can-fire half: the emitted program must actually differ. A
    /// builder that sorted and then lost the order somewhere in `gate_walk`
    /// would pass the safety half perfectly.
    #[test]
    fn skip_ordering_moves_the_work_and_never_the_answer() {
        let fx = Fx::new(N);
        // Written worst-first on purpose: the permissive term leads, which is
        // the shape DuckDB's AdaptiveFilter exists to fix.
        let permissive = Filter::cmp(VALS, Cmp::GtI32(-900));
        let moderate = Filter::cmp(CLASS, Cmp::NeU32(0));
        let selective = Filter::cmp(CLASS, Cmp::EqU32(3));

        let written = Filter::and([permissive.clone(), moderate.clone(), selective.clone()]);
        // Scores are the caller's evidence — here, dead words each term would
        // leave behind, highest first.
        let ordered = Filter::and_by_skip([
            (1, permissive.clone()),
            (7, moderate.clone()),
            (900, selective.clone()),
        ]);

        // Same answer, and the oracle — not the other lowering — is the judge.
        let expected = fx.rows(&written).len();
        assert!(
            expected > 0 && expected < N,
            "{expected}/{N} — a degenerate conjunction proves nothing"
        );
        assert_eq!(fx.rows(&ordered).len(), expected);
        assert_eq!(fx.count(&written), expected);
        assert_eq!(fx.count(&ordered), expected);

        // The order really moved: the most selective term now leads.
        assert_eq!(
            ordered,
            Filter::and([selective.clone(), moderate.clone(), permissive.clone()]),
            "and_by_skip must sort descending by score"
        );
        assert_ne!(ordered, written, "the fixture must not already be ordered");

        // ...and the emitted program reflects it: the FIRST predicate is the
        // one that was scored highest. Without this the sort could be undone
        // between the builder and the lowering and nothing would notice.
        let program = lower(&Query {
            filter: ordered.clone(),
            agg: Agg::Count,
        })
        .expect("lowers");
        assert_eq!(
            program.ops.first(),
            Some(&MaskOp::Pred {
                pred: Pred::EqU32 {
                    lane: CLASS.0,
                    v: 3
                },
                under: None,
                dst: 0,
            }),
            "the highest-scored term must be the ungated seed: {:?}",
            program.ops
        );

        // Stability: equal scores keep the caller's order, so a scorer with no
        // information cannot silently permute a hand-tuned conjunction.
        assert_eq!(
            Filter::and_by_skip([
                (5, permissive.clone()),
                (5, moderate.clone()),
                (5, selective.clone()),
            ]),
            written,
            "equal scores must be stable"
        );
    }

    /// FAILS IF: any arm of the vertical slice disagrees on a 64k slab.
    ///
    /// `COUNT(alpha & ((A & B) | C))` over 65,536 rows through the per-row
    /// oracle, the in-place program on the executor, the fused program on the
    /// executor, and both programs on mask-risc's reference evaluator — five
    /// readings, one number. Anti-vacuity: the gate binds (the count is
    /// strictly below the ungated remainder's) and the answer is a proper
    /// subset of alpha.
    #[test]
    fn the_vertical_slice_agrees_across_every_arm_on_a_64k_slab() {
        let fx = Fx::new(1 << 16);
        let f = slice_filter();
        let expected = fx.rows(&f).len();
        let alpha = fx.rows(&Filter::plane(ALPHA)).len();
        let ungated = fx
            .rows(&Filter::or([
                Filter::and([
                    Filter::cmp(VALS, Cmp::GtI32(0)),
                    Filter::cmp(CLASS, Cmp::NeU32(0)),
                ]),
                Filter::cmp(VALS, Cmp::LtI32(-190)),
            ]))
            .len();
        assert!(expected > 0 && expected < alpha, "{expected} of {alpha}");
        assert!(
            expected < ungated,
            "the gate must bind: {expected} vs {ungated}"
        );

        let q = Query {
            filter: f,
            agg: Agg::Count,
        };
        let inplace = lower(&q).expect("lowers");
        let fused = lower_fused(&q).expect("lowers");
        assert_eq!(fx.exec(&inplace, &[], None), Value::Count(expected));
        assert_eq!(fx.exec(&fused, &[], None), Value::Count(expected));
        assert_eq!(fx.reference(&inplace, None), Value::Count(expected));
        assert_eq!(fx.reference(&fused, None), Value::Count(expected));
    }

    /// FAILS IF: `Filter::EqU32Via` disagrees with an independent per-row
    /// reading (the oracle's `EqU32Via` arm), in EITHER lowering — the fk
    /// join in FACTORED form: `CLASS` is the fk into a 4-row foreign VALUE
    /// lane (shorter than `CLASS`'s own `0..5` range, so class 4 drops as
    /// out-of-range), the resolved value compared against `3`. Anti-vacuity:
    /// the bare predicate alone is selective (neither 0 nor every row),
    /// composing it with `AND` narrows further still, and the fixture
    /// exercises an out-of-range fk.
    #[test]
    fn eq_u32_via_matches_an_independent_per_row_reading() {
        let mut fx = Fx::new(N);
        let remap = vec![3u32, 1, 3, 2];
        let foreign_rows = remap.len();
        let foreign_lane = fx.push_foreign_lane(remap);

        let bare = Filter::eq_u32_via(CLASS, foreign_lane, 3);
        let bare_expected = fx.rows(&bare).len();
        assert!(
            bare_expected > 0 && bare_expected < N,
            "the bare eq_u32_via selects {bare_expected}/{N} — not selective"
        );
        assert!(
            (0..fx.n()).any(|r| fx.classes[r] as usize >= foreign_rows),
            "the fixture never exercises an out-of-range fk"
        );

        let f = Filter::and([Filter::cmp(VALS, Cmp::GtI32(0)), bare.clone()]);
        let expected: i64 = (0..fx.n())
            .filter(|&r| fx.oracle(&f, r))
            .map(|r| i64::from(fx.alt[r]))
            .sum();
        let narrowed = fx.rows(&f).len();
        assert!(
            narrowed > 0 && narrowed < bare_expected,
            "composing with AND must narrow: {narrowed} vs {bare_expected}"
        );

        let q = Query {
            filter: f,
            agg: Agg::SumI32(ALT),
        };
        let remap = &fx.foreign_lanes[usize::from(foreign_lane.0)];
        let foreign_lanes = [LaneRef::U32(remap)];
        let mask_risc_foreign = lance_graph_mask_risc::Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        for (label, program) in [
            ("in place", lower(&q).expect("lowers in place")),
            ("fused", lower_fused(&q).expect("lowers fused")),
        ] {
            let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
            let value = fx.with_planes(&[], |planes| {
                lance_graph_mask_risc::execute_into(
                    &program,
                    planes,
                    &mask_risc_foreign,
                    &mut scratch,
                    lance_graph_mask_risc::Out::None,
                )
                .expect("runs")
            });
            assert_eq!(value, Value::SumI64(expected), "{label}: value");
        }
    }

    /// FAILS IF: `Filter::Semijoin` disagrees with an independent per-row
    /// reading (the oracle's `Semijoin` arm), in EITHER lowering — a
    /// two-table shape: `CLASS` is the fk into a 5-row foreign RESIDENT
    /// plane whose kept mask selects classes `{1, 3}`. Anti-vacuity: the
    /// semijoin alone is selective (neither 0 nor every row), and composing
    /// it with `AND` narrows further still.
    #[test]
    fn semijoin_matches_an_independent_per_row_reading() {
        let mut fx = Fx::new(N);
        let foreign_rows = 5usize;
        let foreign_bits = plane(foreign_rows, |r| r == 1 || r == 3);
        let foreign = fx.push_foreign(foreign_bits.clone(), foreign_rows);

        let bare = Filter::semijoin(CLASS, foreign);
        let bare_expected = fx.rows(&bare).len();
        assert!(
            bare_expected > 0 && bare_expected < N,
            "the bare semijoin selects {bare_expected}/{N} — not selective"
        );

        let f = Filter::and([Filter::cmp(VALS, Cmp::GtI32(0)), bare.clone()]);
        let expected: i64 = (0..fx.n())
            .filter(|&r| fx.oracle(&f, r))
            .map(|r| i64::from(fx.alt[r]))
            .sum();
        let narrowed = fx.rows(&f).len();
        assert!(
            narrowed > 0 && narrowed < bare_expected,
            "composing with AND must narrow: {narrowed} vs {bare_expected}"
        );

        let q = Query {
            filter: f,
            agg: Agg::SumI32(ALT),
        };
        let mask_risc_foreign = lance_graph_mask_risc::Foreign {
            planes: &[lance_graph_mask_risc::ForeignPlane {
                words: &foreign_bits,
                rows: foreign_rows,
            }],
            lanes: &[],
        };
        for (label, program) in [
            ("in place", lower(&q).expect("lowers in place")),
            ("fused", lower_fused(&q).expect("lowers fused")),
        ] {
            let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
            let value = fx.with_planes(&[], |planes| {
                lance_graph_mask_risc::execute_into(
                    &program,
                    planes,
                    &mask_risc_foreign,
                    &mut scratch,
                    lance_graph_mask_risc::Out::None,
                )
                .expect("runs")
            });
            assert_eq!(value, Value::SumI64(expected), "{label}: value");
        }
    }

    /// FAILS IF: `Agg::ScatterOrU32` disagrees with an independent per-row
    /// reading — CLASS is the fk, out_rows = 5 (the same "foreign" row
    /// space, addressed as a plain OWNED `Out::Mask` this time, not a
    /// foreign read). Anti-vacuity: the scattered mask is neither empty nor
    /// full, and more rows survive the filter than bits end up set (a real
    /// union of repeats — CLASS only takes 5 values over 1000 rows).
    #[test]
    fn scatter_or_u32_matches_an_independent_per_row_reading() {
        let fx = Fx::new(N);
        let out_rows = 5u32;
        let f = Filter::cmp(VALS, Cmp::GtI32(0));
        let selected = fx.rows(&f);
        assert!(!selected.is_empty() && selected.len() < N);

        let mut want = vec![0u64; words_for(out_rows as usize)];
        for &r in &selected {
            let idx = fx.classes[r] as usize;
            if idx < out_rows as usize {
                want[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        let want_bits: u32 = want.iter().map(|w| w.count_ones()).sum();
        assert!(
            want_bits > 0 && (selected.len() as u32) > want_bits,
            "expected a real union of repeats: {} rows -> {want_bits} bits",
            selected.len()
        );

        let q = Query {
            filter: f,
            agg: Agg::ScatterOrU32 {
                fk: CLASS,
                out_rows,
            },
        };
        let program = lower(&q).expect("lowers");
        let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
        let mut got = vec![0u64; words_for(out_rows as usize)];
        let value = fx.with_planes(&[], |planes| {
            lance_graph_mask_risc::execute_into(
                &program,
                planes,
                &lance_graph_mask_risc::Foreign::NONE,
                &mut scratch,
                lance_graph_mask_risc::Out::Mask(&mut got),
            )
            .expect("runs")
        });
        assert_eq!(value, Value::Scattered);
        assert_eq!(got, want);
    }

    /// FAILS IF: `Agg::GroupSumI32` disagrees with an independent per-row
    /// reading. `groups = 3` while `CLASS` ranges `0..5`, so classes 3 and 4
    /// are DROPPED — exercised deliberately, not incidentally.
    #[test]
    fn group_sum_i32_matches_an_independent_per_row_reading() {
        let fx = Fx::new(N);
        let groups = 3usize;
        let f = Filter::cmp(VALS, Cmp::GtI32(-50));
        let selected = fx.rows(&f);
        assert!(!selected.is_empty() && selected.len() < N);
        let dropped = selected.iter().any(|&r| fx.classes[r] as usize >= groups);
        assert!(dropped, "the fixture never drops a key at all");

        let mut want = vec![0i64; groups];
        for &r in &selected {
            let k = fx.classes[r] as usize;
            if k < groups {
                want[k] = want[k].wrapping_add(i64::from(fx.alt[r]));
            }
        }
        let distinct: std::collections::HashSet<i64> = want.iter().copied().collect();
        assert!(distinct.len() > 1, "every group summed to the same value");

        let q = Query {
            filter: f,
            agg: Agg::GroupSumI32 {
                key: CLASS,
                val: ALT,
            },
        };
        let program = lower(&q).expect("lowers");
        let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
        let mut got = vec![0i64; groups];
        let value = fx.with_planes(&[], |planes| {
            lance_graph_mask_risc::execute_into(
                &program,
                planes,
                &lance_graph_mask_risc::Foreign::NONE,
                &mut scratch,
                lance_graph_mask_risc::Out::I64(&mut got),
            )
            .expect("runs")
        });
        assert_eq!(value, Value::GroupSummed);
        assert_eq!(got, want);
    }

    /// FAILS IF: `Agg::GroupSumViaI32` disagrees with an independent per-row
    /// reading. `CLASS` is the fk into a 4-row foreign table (shorter than
    /// `CLASS`'s own `0..5` range, so class 4 drops at the FIRST hop); its
    /// `remap` lane resolves to `0..4`, while `groups = 3` drops some
    /// resolved keys at the SECOND hop. Both drop kinds are exercised
    /// deliberately, alongside negatives in the summed lane.
    #[test]
    fn group_sum_via_i32_matches_an_independent_per_row_reading() {
        let mut fx = Fx::new(N);
        let remap = vec![0u32, 3, 1, 3];
        let foreign_rows = remap.len();
        let foreign_lane = fx.push_foreign_lane(remap);

        let f = Filter::cmp(VALS, Cmp::GtI32(-50));
        let selected = fx.rows(&f);
        assert!(!selected.is_empty() && selected.len() < N);

        let groups = 3usize;
        let remap = &fx.foreign_lanes[usize::from(foreign_lane.0)];
        let mut want = vec![0i64; groups];
        let mut first_hop_dropped = false;
        let mut second_hop_dropped = false;
        for &r in &selected {
            let fk = fx.classes[r] as usize;
            if fk >= foreign_rows {
                first_hop_dropped = true;
                continue;
            }
            let k = remap[fk] as usize;
            if k >= groups {
                second_hop_dropped = true;
                continue;
            }
            want[k] = want[k].wrapping_add(i64::from(fx.alt[r]));
        }
        assert!(
            first_hop_dropped,
            "the fixture never drops at the first hop"
        );
        assert!(
            second_hop_dropped,
            "the fixture never drops at the second hop"
        );
        let distinct: std::collections::HashSet<i64> = want.iter().copied().collect();
        assert!(distinct.len() > 1, "every group summed to the same value");

        let q = Query {
            filter: f,
            agg: Agg::GroupSumViaI32 {
                fk: CLASS,
                key: foreign_lane,
                val: ALT,
            },
        };
        let program = lower(&q).expect("lowers");
        let mut scratch = Scratch::for_program(&program, fx.n()).expect("carves");
        let mut got = vec![0i64; groups];
        let foreign_lanes = [LaneRef::U32(remap)];
        let mask_risc_foreign = lance_graph_mask_risc::Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        let value = fx.with_planes(&[], |planes| {
            lance_graph_mask_risc::execute_into(
                &program,
                planes,
                &mask_risc_foreign,
                &mut scratch,
                lance_graph_mask_risc::Out::I64(&mut got),
            )
            .expect("runs")
        });
        assert_eq!(value, Value::GroupSummed);
        assert_eq!(got, want);
    }
}

/// D-DIAMOND-1 R2 — the witnessed prefix lowering, differential against the
/// sweep and against a row oracle; the two witness-less paths.
#[cfg(test)]
mod diamond_lowering_tests {
    use super::*;
    use lance_graph_contract::facet::FacetCascade;
    use lance_graph_contract::ordered_lane::WitnessError;
    use lance_graph_mask_risc::{
        execute_into, materialize_rows, words_for, Foreign, LaneRef, Out, Planes, Scratch, Value,
    };

    const LANE: Col = Col(0); // provenance only
    const HI: Col = Col(0);
    const LO: Col = Col(1);

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn skewed(n: usize, seed: u64) -> Vec<FacetCascade> {
        let mut r = SplitMix64(seed);
        (0..n)
            .map(|_| {
                let t = [
                    (r.next() % 3) as u16,
                    (r.next() % 2) as u16,
                    (r.next() % 4) as u16,
                    (r.next() % 3) as u16,
                    (r.next() % 5) as u16,
                    (r.next() % 3) as u16,
                    (r.next() % 7) as u16,
                    (r.next() % 2) as u16,
                ];
                FacetCascade::from_semantic_tiles(t)
            })
            .collect()
    }

    /// A sealed lane plus its two semantic u64 planes in sealed order.
    struct Fx {
        lane: SealedFacetLane,
        hi: Vec<u64>,
        lo: Vec<u64>,
        alpha: Vec<u64>,
    }

    impl Fx {
        fn new(n: usize, seed: u64) -> Self {
            let lane = SealedFacetLane::seal(skewed(n, seed), 1).expect("seals");
            let (hi, lo): (Vec<u64>, Vec<u64>) =
                lane.keys().iter().map(|k| k.semantic_u64_halves()).unzip();
            let mut alpha = vec![0u64; words_for(n)];
            for r in 0..n {
                alpha[r / 64] |= 1u64 << (r % 64);
            }
            Fx {
                lane,
                hi,
                lo,
                alpha,
            }
        }

        fn n(&self) -> usize {
            self.lane.keys().len()
        }

        fn rows_of(&self, f: &Filter) -> Vec<usize> {
            let q = Query {
                filter: Filter::And(vec![Filter::Plane(Mask(0)), f.clone()]),
                agg: Agg::Rows,
            };
            let program = lower(&q).expect("lowers");
            let lanes = [LaneRef::U64(&self.hi), LaneRef::U64(&self.lo)];
            let masks: Vec<&[u64]> = vec![&self.alpha];
            let planes = Planes {
                n_rows: self.n(),
                masks: &masks,
                lanes: &lanes,
            };
            let mut scratch = Scratch::for_program(&program, self.n()).expect("carves");
            let mut mask = vec![0u64; words_for(self.n())];
            match execute_into(
                &program,
                &planes,
                &Foreign::NONE,
                &mut scratch,
                Out::Mask(&mut mask),
            )
            .expect("runs")
            {
                Value::Mask(_) => {}
                other => panic!("not a mask: {other:?}"),
            }
            materialize_rows(&mask, self.n())
        }

        fn oracle(&self, p: &SemanticPrefix) -> Vec<usize> {
            (0..self.n())
                .filter(|&i| p.matches(self.lane.keys()[i]))
                .collect()
        }
    }

    /// F5 at the lowering: for every depth 0..=8 the BOUND lowering, the SWEEP
    /// lowering and the row oracle select the same rows — and the bound is a
    /// single `Cmp::Range` while the sweep is MatchU64(s).
    #[test]
    fn witnessed_bound_and_sweep_lower_the_same_predicate_at_every_depth() {
        let fx = Fx::new(3000, 11);
        let w = fx.lane.witness();
        for &pick in &[0usize, 700, 1500, 2999] {
            let probe = fx.lane.keys()[pick];
            for depth in 0..=8u8 {
                let p = SemanticPrefix::of(probe, depth);
                let (bound, how_b) = Filter::prefix_facet(Some((&fx.lane, &w)), LANE, HI, LO, &p);
                let (sweep, how_s) = Filter::prefix_facet(None, LANE, HI, LO, &p);
                assert!(
                    matches!(how_b, PrefixLowering::Bound { .. }),
                    "depth {depth}: {how_b:?}"
                );
                assert_eq!(how_s, PrefixLowering::SweepNoWitness);
                assert!(matches!(bound, Filter::Cmp(_, Cmp::Range { .. })));
                let truth = fx.oracle(&p);
                assert_eq!(
                    fx.rows_of(&bound),
                    truth,
                    "bound, pick {pick} depth {depth}"
                );
                assert_eq!(
                    fx.rows_of(&sweep),
                    truth,
                    "sweep, pick {pick} depth {depth}"
                );
                if let PrefixLowering::Bound {
                    lo,
                    hi,
                    lane_version,
                    lane_digest,
                } = how_b
                {
                    assert_eq!((lo as usize..hi as usize).collect::<Vec<_>>(), truth);
                    // The evidence a downstream executor needs to detect a
                    // plane-order mismatch must actually reach it.
                    assert_eq!(lane_version, w.version(), "carried lane version");
                    assert_eq!(lane_digest, w.digest(), "carried lane digest");
                }
            }
        }
    }

    /// F3 at the lowering: a rejected witness never yields a `Range`; the
    /// prefix lowers to the sweep and the rejection is reported.
    #[test]
    fn invalid_witness_lowers_to_the_sweep_and_says_why() {
        let fx = Fx::new(500, 12);
        let w = fx.lane.witness();
        let p = SemanticPrefix::of(fx.lane.keys()[250], 3);
        let forged = OrderedLaneWitness::forged(w.version() + 5, w.n_rows(), w.digest());
        let (f, how) = Filter::prefix_facet(Some((&fx.lane, &forged)), LANE, HI, LO, &p);
        assert!(matches!(
            how,
            PrefixLowering::SweepInvalidWitness(WitnessError::VersionMismatch { .. })
        ));
        assert!(
            !matches!(f, Filter::Cmp(_, Cmp::Range { .. })),
            "no Range leaf from a rejected witness"
        );
        assert_eq!(fx.rows_of(&f), fx.oracle(&p), "the sweep is still correct");
    }

    /// The `Range` leaf itself: lowered, executed, and the reference oracle agree.
    #[test]
    fn range_leaf_selects_exactly_the_ordinal_interval() {
        let fx = Fx::new(1000, 13);
        let f = Filter::Cmp(LANE, Cmp::Range { lo: 100, hi: 300 });
        assert_eq!(fx.rows_of(&f), (100..300).collect::<Vec<_>>());
        let empty = Filter::Cmp(LANE, Cmp::Range { lo: 42, hi: 42 });
        assert!(fx.rows_of(&empty).is_empty());
    }

    fn care_bits(bits: u32) -> FacetCascade {
        let care: u128 = if bits == 0 {
            0
        } else {
            u128::MAX << (128 - bits)
        };
        let (hi, lo) = ((care >> 64) as u64, care as u64);
        FacetCascade::from_semantic_tiles([
            (hi >> 48) as u16,
            (hi >> 32) as u16,
            (hi >> 16) as u16,
            hi as u16,
            (lo >> 48) as u16,
            (lo >> 32) as u16,
            (lo >> 16) as u16,
            lo as u16,
        ])
    }

    fn aperture_oracle(fx: &Fx, a: &SemanticAperture) -> Vec<usize> {
        (0..fx.n())
            .filter(|&i| a.matches(fx.lane.keys()[i]))
            .collect()
    }

    /// Every bit-prefix aperture — including ones that end inside a tile —
    /// lowers to ONE `Range` under a witness, and the Range, the sweep and the
    /// row oracle select the same rows.
    #[test]
    fn a_prefix_aperture_lowers_to_a_range_and_agrees_with_the_sweep() {
        let fx = Fx::new(2000, 31);
        let w = fx.lane.witness();
        let mut sub_tile_cuts = 0;
        for &pick in &[0usize, 777, 1999] {
            let probe = fx.lane.keys()[pick];
            for bits in (0..=128u32).step_by(3).chain([16, 32, 40, 48, 128]) {
                let a = SemanticAperture::new(probe, care_bits(bits));
                let (bound, how_b) = Filter::aperture_facet(Some((&fx.lane, &w)), LANE, HI, LO, &a);
                let (sweep, how_s) = Filter::aperture_facet(None, LANE, HI, LO, &a);
                assert!(
                    matches!(
                        how_b,
                        ApertureLowering::Prefix(PrefixLowering::Bound { .. })
                    ),
                    "bits {bits}: {how_b:?}"
                );
                assert_eq!(
                    how_s,
                    ApertureLowering::Prefix(PrefixLowering::SweepNoWitness)
                );
                assert!(
                    matches!(bound, Filter::Cmp(_, Cmp::Range { .. })),
                    "bits {bits}"
                );
                let truth = aperture_oracle(&fx, &a);
                assert_eq!(fx.rows_of(&bound), truth, "bound, bits {bits}");
                assert_eq!(fx.rows_of(&sweep), truth, "sweep, bits {bits}");
                if bits % 16 != 0 && !truth.is_empty() && truth.len() < fx.n() {
                    sub_tile_cuts += 1;
                }
            }
        }
        assert!(sub_tile_cuts > 10, "anti-vacuity: {sub_tile_cuts}");
    }

    /// An aperture with a hole never becomes a `Range`, even with a valid
    /// witness: its matches are not an interval.
    #[test]
    fn an_aperture_with_a_hole_sweeps_even_under_a_witness() {
        let fx = Fx::new(2000, 32);
        let w = fx.lane.witness();
        for care in [
            [0, 0xFFFF, 0, 0, 0, 0, 0, 0],
            [0xFFFF, 0, 0xFFFF, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0x00FF],
        ] {
            let a =
                SemanticAperture::new(fx.lane.keys()[300], FacetCascade::from_semantic_tiles(care));
            let (f, how) = Filter::aperture_facet(Some((&fx.lane, &w)), LANE, HI, LO, &a);
            assert_eq!(how, ApertureLowering::SweepNotAPrefix);
            assert!(!matches!(f, Filter::Cmp(_, Cmp::Range { .. })));
            let truth = aperture_oracle(&fx, &a);
            assert_eq!(fx.rows_of(&f), truth);
            // anti-vacuity: the hole matters — its rows are not one run.
            assert!(truth.windows(2).any(|p| p[1] != p[0] + 1), "{care:?}");
        }
    }

    /// A rejected witness never yields a `Range` from an aperture.
    #[test]
    fn a_prefix_aperture_under_a_stale_witness_sweeps_and_says_why() {
        let fx = Fx::new(500, 33);
        let w = fx.lane.witness();
        let forged = OrderedLaneWitness::forged(w.version() + 5, w.n_rows(), w.digest());
        let a = SemanticAperture::new(fx.lane.keys()[250], care_bits(40));
        let (f, how) = Filter::aperture_facet(Some((&fx.lane, &forged)), LANE, HI, LO, &a);
        assert!(matches!(
            how,
            ApertureLowering::Prefix(PrefixLowering::SweepInvalidWitness(
                WitnessError::VersionMismatch { .. }
            ))
        ));
        assert!(!matches!(f, Filter::Cmp(_, Cmp::Range { .. })));
        assert_eq!(fx.rows_of(&f), aperture_oracle(&fx, &a));
    }

    /// A tile-aligned aperture is the prefix: it lowers to the same bound.
    #[test]
    fn a_tile_aligned_aperture_lowers_like_the_prefix() {
        let fx = Fx::new(1500, 34);
        let w = fx.lane.witness();
        for depth in 0..=8u8 {
            let p = SemanticPrefix::of(fx.lane.keys()[900], depth);
            let (fp, hp) = Filter::prefix_facet(Some((&fx.lane, &w)), LANE, HI, LO, &p);
            let (fa, ha) = Filter::aperture_facet(
                Some((&fx.lane, &w)),
                LANE,
                HI,
                LO,
                &SemanticAperture::of_prefix(p),
            );
            assert_eq!(fa, fp, "depth {depth}");
            assert_eq!(ha, ApertureLowering::Prefix(hp), "depth {depth}");
        }
    }
}

/// The strided leaves (`EqU32Strided`, `NeU32Strided`, `MatchFacetStrided`)
/// and the in-place aperture sweep, over facets stored inside wider records.
#[cfg(test)]
mod strided_leaf_tests {
    use super::*;
    use lance_graph_contract::facet::FacetCascade;
    use lance_graph_mask_risc::{
        execute_into, materialize_rows, words_for, Foreign, LaneRef, Out, Planes, Scratch,
        StridedRef, Value,
    };

    const RANGE_COL: Col = Col(0); // provenance only
    const HI: Col = Col(0);
    const LO: Col = Col(1);
    const CLASSID: Col = Col(2);
    const TIERS: Col = Col(3);
    const AT: usize = 8; // the facet's offset inside each record

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Small alphabets at the coarse tiles, so apertures at every depth cut
    /// the population into non-trivial parts, and several classids.
    fn skewed(n: usize, seed: u64) -> Vec<FacetCascade> {
        let mut r = Rng(seed);
        (0..n)
            .map(|_| {
                let t = [
                    (r.next() % 3) as u16,
                    (r.next() % 2) as u16,
                    (r.next() % 4) as u16,
                    (r.next() % 3) as u16,
                    (r.next() % 300) as u16,
                    (r.next() % 3) as u16,
                    (r.next() % 7) as u16,
                    (r.next() % 2) as u16,
                ];
                FacetCascade::from_semantic_tiles(t)
            })
            .collect()
    }

    /// Records of `stride` bytes, each carrying its facet at `AT` and junk
    /// everywhere else, plus the two semantic planes, all in sealed order.
    struct Fx {
        lane: SealedFacetLane,
        records: Vec<u8>,
        stride: usize,
        hi: Vec<u64>,
        lo: Vec<u64>,
        alpha: Vec<u64>,
    }

    impl Fx {
        fn new(n: usize, seed: u64, stride: usize) -> Self {
            let lane = SealedFacetLane::seal(skewed(n, seed), 1).expect("seals");
            let mut r = Rng(seed ^ 0xA5A5);
            let mut records: Vec<u8> = (0..n * stride).map(|_| r.next() as u8).collect();
            for (i, k) in lane.keys().iter().enumerate() {
                records[i * stride + AT..i * stride + AT + 16].copy_from_slice(&k.to_bytes());
            }
            let (hi, lo) = lane.keys().iter().map(|k| k.semantic_u64_halves()).unzip();
            let mut alpha = vec![0u64; words_for(n)];
            for i in 0..n {
                alpha[i / 64] |= 1u64 << (i % 64);
            }
            Fx {
                lane,
                records,
                stride,
                hi,
                lo,
                alpha,
            }
        }

        fn n(&self) -> usize {
            self.lane.keys().len()
        }

        fn rows_of(&self, f: &Filter) -> Vec<usize> {
            let q = Query {
                filter: Filter::And(vec![Filter::Plane(Mask(0)), f.clone()]),
                agg: Agg::Rows,
            };
            let program = lower(&q).expect("lowers");
            let view = |off| {
                LaneRef::Strided(StridedRef {
                    bytes: &self.records,
                    first_offset: off,
                    stride: self.stride,
                    records: self.n(),
                })
            };
            let lanes = [
                LaneRef::U64(&self.hi),
                LaneRef::U64(&self.lo),
                view(AT),
                view(AT + 4),
            ];
            let masks: Vec<&[u64]> = vec![&self.alpha];
            let planes = Planes {
                n_rows: self.n(),
                masks: &masks,
                lanes: &lanes,
            };
            let mut scratch = Scratch::for_program(&program, self.n()).expect("carves");
            let mut mask = vec![0u64; words_for(self.n())];
            match execute_into(
                &program,
                &planes,
                &Foreign::NONE,
                &mut scratch,
                Out::Mask(&mut mask),
            )
            .expect("runs")
            {
                Value::Mask(_) => {}
                other => panic!("not a mask: {other:?}"),
            }
            materialize_rows(&mask, self.n())
        }

        fn oracle(&self, keep: impl Fn(FacetCascade) -> bool) -> Vec<usize> {
            (0..self.n())
                .filter(|&i| keep(self.lane.keys()[i]))
                .collect()
        }
    }

    /// Random care over the tiers (whole bytes, empty bytes, and bytes with
    /// holes) and a classid care that is either empty or full.
    fn random_aperture(fx: &Fx, r: &mut Rng) -> SemanticAperture {
        let key = fx.lane.keys()[(r.next() as usize) % fx.n()];
        let mut care = [0u8; 16];
        if r.next().is_multiple_of(2) {
            care[..4].fill(0xFF);
        }
        for b in care[4..].iter_mut() {
            *b = match r.next() % 4 {
                0 => 0,
                1 => 0xFF,
                _ => r.next() as u8,
            };
        }
        SemanticAperture::new(key, FacetCascade::from_bytes(&care))
    }

    /// The three leaves select exactly the rows a plain reading of the stored
    /// bytes selects, at a 40-byte and at the real 512-byte stride.
    #[test]
    fn strided_leaves_agree_with_a_plain_reading() {
        for stride in [40usize, 512] {
            let fx = Fx::new(1500, 41, stride);
            let mut r = Rng(42);
            let mut nontrivial = 0;
            for _ in 0..60 {
                let key = fx.lane.keys()[(r.next() as usize) % fx.n()];
                let class = key.facet_classid;
                assert_eq!(
                    fx.rows_of(&Filter::Cmp(CLASSID, Cmp::EqU32Strided(class))),
                    fx.oracle(|k| k.facet_classid == class),
                    "eq, stride {stride}"
                );
                assert_eq!(
                    fx.rows_of(&Filter::Cmp(CLASSID, Cmp::NeU32Strided(class))),
                    fx.oracle(|k| k.facet_classid != class),
                    "ne, stride {stride}"
                );
                let mut care = [0u8; 12];
                for b in &mut care {
                    *b = r.next() as u8 & r.next() as u8;
                }
                let kb = key.to_bytes();
                let mut pattern = [0u8; 12];
                pattern.copy_from_slice(&kb[4..16]);
                let truth = fx.oracle(|k| {
                    let b = k.to_bytes();
                    (0..12).all(|i| (b[4 + i] ^ pattern[i]) & care[i] == 0)
                });
                assert_eq!(
                    fx.rows_of(&Filter::Cmp(
                        TIERS,
                        Cmp::MatchFacetStrided { pattern, care }
                    )),
                    truth,
                    "match, stride {stride}"
                );
                if !truth.is_empty() && truth.len() < fx.n() {
                    nontrivial += 1;
                }
            }
            assert!(nontrivial > 20, "anti-vacuity: {nontrivial}");
        }
    }

    /// The in-place aperture sweep selects the same rows as the semantic-plane
    /// sweep and as the aperture itself, for apertures with and without holes.
    #[test]
    fn the_in_place_aperture_sweep_equals_the_plane_sweep() {
        for stride in [40usize, 512] {
            let fx = Fx::new(1500, 43, stride);
            let mut r = Rng(44);
            let (mut holes, mut nontrivial) = (0, 0);
            for _ in 0..80 {
                let a = random_aperture(&fx, &mut r);
                let (strided, how_s) =
                    Filter::aperture_facet_strided(None, RANGE_COL, CLASSID, TIERS, &a)
                        .expect("classid care is empty or full");
                let (planes, how_p) = Filter::aperture_facet(None, RANGE_COL, HI, LO, &a);
                assert_eq!(how_s, how_p);
                assert!(!matches!(strided, Filter::Cmp(_, Cmp::Range { .. })));
                let truth = fx.oracle(|k| a.matches(k));
                assert_eq!(fx.rows_of(&strided), truth, "strided, stride {stride}");
                assert_eq!(fx.rows_of(&planes), truth, "planes, stride {stride}");
                holes += usize::from(how_s == ApertureLowering::SweepNotAPrefix);
                nontrivial += usize::from(!truth.is_empty() && truth.len() < fx.n());
            }
            assert!(holes > 40 && nontrivial > 20, "{holes} {nontrivial}");
        }
    }

    /// Under a witness, a prefix aperture still becomes the same `Range`
    /// whichever sweep the caller would otherwise have taken.
    #[test]
    fn a_witnessed_prefix_is_a_range_on_either_sweep() {
        let fx = Fx::new(1500, 45, 512);
        let w = fx.lane.witness();
        let key = fx.lane.keys()[700];
        for bits in [32u32, 36, 40, 48, 64, 100] {
            let care: u128 = u128::MAX << (128 - bits);
            let (h, l) = ((care >> 64) as u64, care as u64);
            let care = FacetCascade::from_semantic_tiles([
                (h >> 48) as u16,
                (h >> 32) as u16,
                (h >> 16) as u16,
                h as u16,
                (l >> 48) as u16,
                (l >> 32) as u16,
                (l >> 16) as u16,
                l as u16,
            ]);
            let a = SemanticAperture::new(key, care);
            let strided =
                Filter::aperture_facet_strided(Some((&fx.lane, &w)), RANGE_COL, CLASSID, TIERS, &a)
                    .expect("classid care is full");
            let planes = Filter::aperture_facet(Some((&fx.lane, &w)), RANGE_COL, HI, LO, &a);
            assert_eq!(strided, planes, "bits {bits}");
            assert!(matches!(strided.0, Filter::Cmp(_, Cmp::Range { .. })));
            assert_eq!(fx.rows_of(&strided.0), fx.oracle(|k| a.matches(k)));
        }
    }

    /// Caring about part of the classid has no strided spelling: refused, and
    /// the plane lowering still answers it.
    #[test]
    fn a_partial_classid_care_is_refused_in_place() {
        let fx = Fx::new(800, 46, 40);
        let key = fx.lane.keys()[100];
        // canon half cared, app half free: 16 of the classid's 32 bits.
        let care = FacetCascade::from_semantic_tiles([0xFFFF, 0, 0, 0, 0, 0, 0, 0]);
        let a = SemanticAperture::new(key, care);
        assert_eq!(
            Filter::aperture_facet_strided(None, RANGE_COL, CLASSID, TIERS, &a),
            None
        );
        let (f, _) = Filter::aperture_facet(None, RANGE_COL, HI, LO, &a);
        assert_eq!(fx.rows_of(&f), fx.oracle(|k| a.matches(k)));
    }
}

/// `Cmp::MatchFacet16Strided` lowers to `Pred::MatchFacet16Strided` and runs
/// over a 16-byte strided view, bytes `12..16` included.
#[cfg(test)]
mod facet16_tests {
    use super::*;
    use lance_graph_mask_risc::{
        execute_into, materialize_rows, words_for, Foreign, LaneRef, Out, Planes, Scratch,
        StridedRef,
    };

    #[test]
    fn match_facet16_lowers_and_reads_all_sixteen_bytes() {
        let n = 300usize;
        // Record i, byte k: a multiplicative hash mod 5, so bytes vary
        // independently of one another.
        let mut bytes = vec![0u8; n * 16];
        for i in 0..n {
            for k in 0..16 {
                // splitmix64 finalizer: no linear relation between bytes.
                let mut z = ((i * 16 + k) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                bytes[i * 16 + k] = ((z ^ (z >> 31)) % 5) as u8;
            }
        }
        let mut pattern = [0u8; 16];
        let mut care = [0u8; 16];
        // Constrain one leading byte and one byte past 12, the part a
        // 12-byte match would never read.
        pattern[0] = 3;
        care[0] = 0xFF;
        pattern[14] = 2;
        care[14] = 0xFF;
        let p = lower(&Query {
            filter: Filter::cmp(Col(0), Cmp::MatchFacet16Strided { pattern, care }),
            agg: Agg::Rows,
        })
        .unwrap();
        assert!(p.ops.iter().any(|op| matches!(
            op,
            MaskOp::Pred {
                pred: Pred::MatchFacet16Strided { .. },
                ..
            }
        )));
        let lanes = [LaneRef::Strided(StridedRef {
            bytes: &bytes,
            first_offset: 0,
            stride: 16,
            records: n,
        })];
        let planes = Planes {
            n_rows: n,
            masks: &[],
            lanes: &lanes,
        };
        let mut scratch = Scratch::for_program(&p, n).unwrap();
        let mut out = vec![0u64; words_for(n)];
        execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::Mask(&mut out),
        )
        .unwrap();
        let got = materialize_rows(&out, n);
        let want: Vec<usize> = (0..n)
            .filter(|&i| bytes[i * 16] == 3 && bytes[i * 16 + 14] == 2)
            .collect();
        let only_first: usize = (0..n).filter(|&i| bytes[i * 16] == 3).count();
        assert!(!want.is_empty() && want.len() < only_first, "anti-vacuity");
        assert_eq!(got, want);
    }
}

#[cfg(test)]
mod range_fold_tests {
    //! `fold_ranges`: two ranges on one column become one, and nothing else
    //! moves.

    use super::*;
    use lance_graph_mask_risc::{
        execute_into, words_for, Foreign, LaneRef, Lowering, Out, Planes, Scratch, Value,
    };

    const N: usize = 1_000;
    const V: Col = Col(0);
    const W: Col = Col(1);

    fn range(col: Col, lo: u32, hi: u32) -> Filter {
        Filter::Cmp(col, Cmp::Range { lo, hi })
    }

    fn lowered(f: &Filter, fused: bool) -> Program {
        let q = Query {
            filter: f.clone(),
            agg: Agg::Count,
        };
        if fused { lower_fused(&q) } else { lower(&q) }.expect("lowers")
    }

    fn ranges_in(p: &Program) -> Vec<(u32, u32)> {
        p.ops
            .iter()
            .filter_map(|op| match op {
                MaskOp::Pred {
                    pred: Pred::Range { lo, hi },
                    ..
                } => Some((*lo, *hi)),
                _ => None,
            })
            .collect()
    }

    /// Two lanes, `vals = i % 97 - 48` and `alt = i % 31`, one plane
    /// `r % 3 != 0`. Ranges read no lane; the lanes serve the mixed leaves.
    struct Fx {
        vals: Vec<i32>,
        alt: Vec<i32>,
        plane: Vec<u64>,
    }

    impl Fx {
        fn new() -> Self {
            let mut plane = vec![0u64; words_for(N)];
            for r in (0..N).filter(|r| r % 3 != 0) {
                plane[r / 64] |= 1 << (r % 64);
            }
            Fx {
                vals: (0..N).map(|i| (i % 97) as i32 - 48).collect(),
                alt: (0..N).map(|i| (i % 31) as i32).collect(),
                plane,
            }
        }

        fn oracle(&self, f: &Filter, r: usize) -> bool {
            match f {
                Filter::Cmp(_, Cmp::Range { lo, hi }) => (*lo as usize) <= r && r < *hi as usize,
                Filter::Cmp(c, Cmp::LtI32(t)) => {
                    let lane = if *c == V { &self.vals } else { &self.alt };
                    lane[r] < *t
                }
                Filter::Plane(_) => self.plane[r / 64] >> (r % 64) & 1 == 1,
                Filter::And(ps) => ps.iter().all(|p| self.oracle(p, r)),
                Filter::Or(ps) => ps.iter().any(|p| self.oracle(p, r)),
                Filter::Not(p) => !self.oracle(p, r),
                other => panic!("not in this fixture: {other:?}"),
            }
        }

        fn want(&self, f: &Filter) -> usize {
            (0..N).filter(|&r| self.oracle(f, r)).count()
        }

        fn count(&self, p: &Program) -> usize {
            let lanes = [LaneRef::I32(&self.vals), LaneRef::I32(&self.alt)];
            let masks = [self.plane.as_slice()];
            let planes = Planes {
                n_rows: N,
                masks: &masks,
                lanes: &lanes,
            };
            let mut scratch = Scratch::for_program(p, N).expect("carves");
            match execute_into(p, &planes, &Foreign::NONE, &mut scratch, Out::None) {
                Ok(Value::Count(c)) => c,
                other => panic!("not a count: {other:?}"),
            }
        }
    }

    /// FAILS IF: two overlapping ranges on one column stop lowering to the
    /// one intersected range, or that range stops taking mask-risc's
    /// closed-form path for COUNT.
    #[test]
    fn two_ranges_on_one_column_lower_to_their_intersection() {
        let fx = Fx::new();
        let f = Filter::and([range(V, 10, 500), range(V, 300, 900)]);
        assert_eq!(fx.want(&f), 200);
        for fused in [false, true] {
            let p = lowered(&f, fused);
            assert_eq!(
                ranges_in(&p),
                vec![(300, 500)],
                "fused = {fused}: {:?}",
                p.ops
            );
            assert_eq!(p.ops.len(), 1, "fused = {fused}: {:?}", p.ops);
            assert!(
                matches!(p.compile().lowering(), Lowering::Range(_)),
                "fused = {fused}: COUNT of one range is the closed form"
            );
            assert_eq!(fx.count(&p), 200);
        }
    }

    /// FAILS IF: a disjoint pair stops lowering to an EMPTY valid range
    /// (`lo == hi`), e.g. produces `lo > hi`, which mask-risc refuses.
    #[test]
    fn disjoint_ranges_lower_to_an_empty_range() {
        let fx = Fx::new();
        let f = Filter::and([range(V, 10, 20), range(V, 30, 40)]);
        let p = lowered(&f, false);
        assert_eq!(ranges_in(&p), vec![(30, 30)]);
        assert_eq!(fx.count(&p), 0);
    }

    /// FAILS IF: the validity gate `sql_where` puts around each range keeps
    /// two ranges on one NULLABLE column apart, or the shared plane is read
    /// more than once.
    #[test]
    fn two_ranges_on_a_nullable_column_lower_to_one_gated_range() {
        let fx = Fx::new();
        let valid = Mask(0);
        let f = Filter::and([range(V, 10, 500), range(V, 300, 900)]).sql_where(&[(V, valid)]);
        // The plane drops every third row of the 200 in `[300, 500)`.
        let want = (300..500).filter(|r| r % 3 != 0).count();
        assert_eq!(fx.want(&f), want);
        assert!(want < 200);
        for fused in [false, true] {
            let p = lowered(&f, fused);
            assert_eq!(
                p.ops,
                vec![MaskOp::Pred {
                    pred: Pred::Range { lo: 300, hi: 500 },
                    under: Some(Operand::Plane(valid.0)),
                    dst: 0,
                }],
                "fused = {fused}"
            );
            assert_eq!(fx.count(&p), want, "fused = {fused}");
        }
    }

    /// FAILS IF: a nested `AND` is flattened through a `NOT` or an `OR`, or
    /// without a range to merge (any other filter must lower as before), or
    /// an empty nested `AND` stops being refused.
    #[test]
    fn a_nested_and_is_spliced_only_for_its_ranges() {
        let fx = Fx::new();
        let gated = |lo, hi| Filter::and([Filter::plane(Mask(0)), range(V, lo, hi)]);
        for f in [
            Filter::and([gated(10, 500), Filter::negate(gated(300, 900))]),
            Filter::and([gated(10, 500), Filter::or([gated(300, 900)])]),
        ] {
            let p = lowered(&f, false);
            assert_eq!(ranges_in(&p).len(), 2, "{f:?} -> {:?}", p.ops);
            assert_eq!(fx.count(&p), fx.want(&f), "{f:?}");
        }
        let lt = |t| Filter::cmp(V, Cmp::LtI32(t));
        let no_range = Filter::and([lt(5), Filter::and([Filter::plane(Mask(0)), lt(9)])]);
        assert_eq!(fold_ranges(&no_range), no_range);
        let empty = Query {
            filter: Filter::and([gated(10, 500), Filter::And(vec![])]),
            agg: Agg::Count,
        };
        assert_eq!(lower(&empty), Err(LowerError::EmptyJunction));
    }

    /// FAILS IF: ranges on DIFFERENT columns, ranges split by an `OR`, or a
    /// lone range start being rewritten. Each lowers to the ops it lowered
    /// to before the rewrite.
    #[test]
    fn ranges_without_a_shared_and_and_column_are_left_alone() {
        let fx = Fx::new();
        let cases = [
            Filter::and([range(V, 10, 500), range(W, 300, 900)]),
            Filter::or([range(V, 10, 500), range(V, 300, 900)]),
            Filter::and([range(V, 10, 500), Filter::Not(Box::new(range(V, 300, 900)))]),
        ];
        for f in &cases {
            let p = lowered(f, false);
            assert_eq!(ranges_in(&p).len(), 2, "{f:?} -> {:?}", p.ops);
            assert_eq!(fx.count(&p), fx.want(f), "{f:?}");
        }
        assert_eq!(fold_ranges(&range(V, 1, 2)), range(V, 1, 2));
    }

    /// FAILS IF: a range with `lo > hi` is merged (which would turn a
    /// refused range into a valid empty one).
    #[test]
    fn an_inverted_range_is_not_merged() {
        let f = Filter::and([range(V, 50, 10), range(V, 0, 100)]);
        assert_eq!(fold_ranges(&f), f);
    }

    /// FAILS IF: any conjunction of ranges, mixed with a plane and lane
    /// compares, stops counting the rows the oracle counts under either
    /// lowering. 400 seeded cases.
    #[test]
    fn random_range_conjunctions_match_the_oracle() {
        let fx = Fx::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let mut merged = 0;
        for _ in 0..400 {
            let mut parts = Vec::new();
            for _ in 0..(2 + next(4)) {
                let a = next(N as u64 + 1) as u32;
                let b = next(N as u64 + 1) as u32;
                let col = if next(4) == 0 { W } else { V };
                let r = range(col, a.min(b), a.max(b));
                // Every third one arrives as `sql_where` hands it over.
                parts.push(if next(3) == 0 {
                    Filter::and([Filter::plane(Mask(0)), r])
                } else {
                    r
                });
            }
            match next(3) {
                0 => parts.push(Filter::Plane(Mask(0))),
                1 => parts.push(Filter::Cmp(V, Cmp::LtI32(next(97) as i32 - 48))),
                _ => {}
            }
            let f = Filter::And(parts);
            let want = fx.want(&f);
            for fused in [false, true] {
                let p = lowered(&f, fused);
                assert_eq!(fx.count(&p), want, "fused = {fused}: {f:?}");
            }
            if fold_ranges(&f) != f {
                merged += 1;
            }
        }
        assert!(merged > 300, "the cases must exercise the merge: {merged}");
    }
}
