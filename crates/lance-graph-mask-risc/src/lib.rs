//! # `lance-graph-mask-risc` — the mask RISC above `ndarray::simd`
//!
//! **STATUS: EXECUTOR LANDED (PR3).** [`ir`] is the vocabulary, [`exec`] the
//! borrowing evaluator (one facade delegation per op over caller-owned
//! [`exec::Scratch`]), [`reference`] the row-at-a-time oracle that never
//! touches `ndarray`, [`fuse`] the Boolean-tree → ternlog fuser, and
//! [`ternlog_dispatch`] the GENERATED 256-arm bridge from a runtime
//! immediate to the const-generic facade word. The differential suite
//! (`tests/differential.rs`) diffs executor against oracle, a claim that is
//! **backend-independent by construction** — this crate names no ISA (A3,
//! enforced by `the_crate_names_no_isa`), so there is no per-realization
//! behaviour here to cover. `ndarray` IS the SIMD polyfill: which backend a
//! word lowers to is its question, answered by its own parity tests, and
//! running this suite under another realization would test ndarray through a
//! proxy rather than test this crate. `tests/no_alloc.rs` pins the
//! zero-allocation law. **Execution is TILED** (2026-09-21, operator ruling:
//! an intermediate population is forbidden when the next fold can consume the
//! projection directly — allocation is irrelevant, a caller-owned bitmap is
//! still materialisation): [`exec::execute_into`] runs a program one
//! [`exec::TILE_WORDS`]-word tile at a time, so execution state is
//! `slots × TILE_WORDS` words whatever `n_rows` is, and the only population-sized
//! writes are the DEMANDED sinks ([`Out`]). A [`Terminal::Keep`] therefore
//! takes its mask through [`Out::Mask`]; `tests/differential.rs` proves every
//! program shape answers identically tiled and single-tile. `hop` (PR5)
//! LANDED as [`MaskOp::Gather`] (the fk
//! semijoin, over [`ir::Foreign`]) and [`Terminal::ScatterOrU32`] (the
//! one-to-many hop back); [`Terminal::GroupSumI32`] is the one-terminal
//! `GROUP BY … SUM`, and [`Terminal::GroupSumViaI32`] is its fk-keyed
//! sibling ([`ndarray::simd::masked_group_sum_i32_via`],
//! `SUM(...) GROUP BY partner.country`) — [`ir::Foreign::lanes`] is the
//! foreign VALUE-lane twin of `Foreign::planes`. A strided source is
//! [`ir::LaneRef::Strided`]: a `(bytes, first_offset, stride, records)` field
//! view over unchanged record bytes, read in place by
//! [`Pred::EqU32Strided`] / [`Pred::NeU32Strided`] /
//! [`Pred::MatchFacetStrided`] and [`Terminal::MaskedStridedGroupSum`] over
//! `ndarray::simd`'s `eq_u32_strided_to_mask`,
//! `ternary_match_strided_to_mask` and `masked_strided_group_sum`. Still
//! absent, named: the Cypher `mask_lower` seam (the Cypher plan's Wave 1
//! consumes this crate).
//!
//! One duplication is filed rather than resolved here: `lgj-abi` already
//! carries its own runtime-immediate → const-generic ternlog bridge
//! (`simd_mask_ternlog_assign_dyn`, ABI minor ≥ 11). The two agree on the
//! index convention, but PR4 must pick ONE owner — either lgj-abi delegates
//! to [`ternlog_dispatch`] or this module is scoped to the evaluator.
//!
//! A tiny mechanical evaluator and fuser for Boolean programs over
//! **borrowed resident bit-planes** (one `u64` per 64 rows, LSB-first, tail
//! bits zero — `ndarray::simd`'s normative mask order and the contract's
//! `AlphaMask` order alike).
//!
//! ```text
//! DuckDB execution semantics            (source material only — never a dependency)
//!         ↓ reverse-engineered
//! this crate's op vocabulary            (ir.rs: predicates, mask algebra, terminals)
//!         ↓ borrows
//! V3 resident SoA / caller-owned scratch (exec.rs: nothing allocated per row, ever)
//!         ↓ lowers to
//! ndarray::simd primitives              (the ISA membrane; five compile-time realizations)
//! ```
//!
//! ## The four ARCHITECTURAL laws (A1-A4)
//!
//! These four are the crate's doctrine. They are NOT the same list as
//! [`exec`]'s **L1-L5**, which are the narrower *structural* laws — the ones
//! a test enforces. The two lists overlap but do not share numbering, and
//! naming them apart is the point: A3 and L2 are both "no ISA", so a bare
//! "law 3" or "law 2" is ambiguous unless the prefix is written. Cite `A3`
//! for the doctrine and `L2` for the test that holds it up
//! (`the_crate_names_no_isa`). Mapping: A1 → L1 + L5, A3 → L2, A4 → L4;
//! A2 has no structural counterpart, and L3 (one delegation per op) has no
//! architectural one — it is `[claimed, unverified]` with no instrument.
//!
//! A1. **The plan describes, the executor borrows, ndarray computes, the
//!    caller owns memory.** Inputs are `&[u64]` / `&[i32]` / … borrowed from
//!    whoever owns the address space (a mailbox, an `AlphaMask`, an lgj
//!    `RowStore`); temporaries live in a caller-supplied `Scratch`; the
//!    executor never allocates. There is no per-row object, no hidden
//!    rowset, no second row-index universe — a `SelectionVector` cannot be
//!    expressed in the [`Program`] vocabulary at all. (Since D-DR-SELECT-K-SV,
//!    2026-11-12, one position operand is admitted OUTSIDE that vocabulary:
//!    [`execute_sel`] folds a borrowed bag of rows of the same frame. It keeps
//!    this law — it borrows, never allocates, and a position that is not a
//!    row of the frame is refused, so there is still one row universe. See
//!    [`sel`].)
//! A2. **Masks choose admissibility; magnitude is a separate reduction over
//!    survivors** (`E-TOPOLOGY-MASKS-MAGNITUDE-COMPOSE-NEVER-COLLAPSE-1`).
//!    [`Terminal::MaskedSumI32`] and friends reduce a *value plane* under
//!    the final mask; a mask bit is never a weight.
//! A3. **`TERNLOG` is semantics, never a hardware assumption.** The fuser
//!    (`fuse`) turns any Boolean subtree over three leaves into one
//!    [`MaskOp::Ternlog`] by evaluating its truth table; how a given
//!    immediate is realized on AVX-512 / AVX2 / NEON / WASM / scalar is
//!    entirely `ndarray`'s business (the polyfill law). **This crate contains
//!    no `cfg(target_feature)`, no ISA cost model, no fallback chain.**
//! A4. **Reference semantics are independent.** `reference` evaluates the
//!    same program one row at a time in plain Rust with no `ndarray` — the
//!    oracle every executor is diffed against, on whichever backend the test
//!    binary is built for (see the status note above; not all five).
//!
//! ## Which DuckDB semantics this vocabulary emulates (exactly, and only these)
//!
//! Comparison of `i32`/`u32` lanes against a constant (`=`, `<>`, `<`, `<=`,
//! `>`, `>=`, signed for `i32`, exact bitwise for `u32`), comparison of two
//! `i32` lanes row by row ([`Pred::GtI32Lanes`] and its siblings), two-valued
//! conjunction/disjunction/negation of predicate results (there is no NULL:
//! absence in the V3 substrate is a zero-fallback, never a validity bit, so
//! DuckDB's three-valued AND/OR collapses to Boolean algebra), `CASE`-shaped
//! conditional selection ([`Terminal::BlendI32`]), and the aggregates
//! `COUNT`, `EXISTS`, `MIN`, `MAX`, `SUM` (the latter widened to `i64` —
//! carry-safe for every `i32` input up to [`ir::MASKED_SUM_I32_MAX_ROWS`] rows,
//! beyond which an executor rejects rather than wraps — DuckDB's never-wrap
//! contract, with the bound stated instead of assumed).
//! Nothing else — no strings, no dictionaries, no ORDER BY, no bag-semantics
//! joins.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(feature = "quarantined-gather-hop"),
    doc = r#"
## Quarantine regression (ISS-GATHER-HOP-1616)

Without the `quarantined-gather-hop` feature the merged #1616 gather hop is
not reachable. This block must fail to compile:

```compile_fail
use lance_graph_mask_risc::OutgoingHop;
```
"#
)]

// `hop` (src_mask → edge lane → dst_mask) is PR5's and is declared when it
// lands — a `mod` line for a file that is not on disk made this crate fail to
// build once, which both the DuckDB matrix and the Cypher lowering plan
// recorded.
pub mod exec;
pub mod fuse;
// QUARANTINED (see `graph_hop`'s module doc and ISSUES.md
// ISS-GATHER-HOP-1616): the merged #1616 hop reads positions taken from another
// lane's values, the shape the 2026-10-16 no-gather ruling bans. It compiles
// only under the explicit, off-by-default `quarantined-gather-hop` feature.
#[cfg(feature = "quarantined-gather-hop")]
pub mod graph_hop;
pub mod ir;
pub mod reference;
pub mod sel;
pub mod ternlog_dispatch;
pub mod value;

pub use exec::{
    execute, execute_compiled, execute_extent, execute_into, materialize_rows, scratch_words_for,
    tile_words_for, Scratch, TILE_WORDS,
};
pub use fuse::{fuse, fuse_program, ternlog_imm, BoolExpr, FuseError, Fused};
#[cfg(feature = "quarantined-gather-hop")]
pub use graph_hop::{EdgeColumns, GraphSnapshot, HopError, OutgoingHop};
pub use ir::{
    touched_words, Compiled, CompiledProgram, Foreign, ForeignPlane, FusedFold, FusedKeep,
    FusedTerminal, FusedTern2, FusedTern3, FusedTernlog, GroupFold, GroupKey, LaneRef, Lowering,
    MaskOp, Operand, Planes, Pred, Program, StridedRef, Terminal, Tern2Fold, Tern3In, Tern3Step,
    FUSED_SLOT_CAP, GROUP_SUM_SYM_MAX_ROWS, MASKED_SUM_I32_MAX_ROWS, MAX_SCRATCH_SLOTS,
};
/// The PRESENCE STRIDE forms (`ndarray::simd_presence`), re-imported so a
/// lowering that spells a presence flag inside a record, or a reader that
/// visits only live tiles, names the one canonical definition: a lane is read
/// with the presence plane that qualifies it, one AND in the same pass, no
/// position list. The gated strided readers of the same module back
/// [`Pred::EqU32Strided`], [`Pred::MatchFacetStrided`] and
/// [`Pred::MatchFacet16Strided`] whenever they run `under` a plane.
///
/// A plane that is polarity rather than presence is never a gate on its own:
/// for a Codec9 lane (`u8` magnitude `M` plus a `u64` polarity plane `P`),
/// `P = 0` with `M != 0` is a present negative value, so present is
/// `P ∨ M ≠ 0` and `under: Some(P)` alone would drop it.
pub use ndarray::simd::{live_tiles, presence_in_record};
pub use reference::{
    reference_execute, reference_execute_into, reference_execute_sel, reference_scratch,
    reference_scratch_with_foreign,
};
pub use sel::{execute_sel, SelFold, SEL_SUM_I32_MAX_POSITIONS};
pub use ternlog_dispatch::{
    ternlog_any_dispatch, ternlog_dispatch, ternlog_dispatch_assign, ternlog_popcount_dispatch,
};
pub use value::{CrossPowerSums, ExecError, LaneKind, Out, PowerSums, Value};

/// Number of `u64` words a mask over `n_rows` occupies.
#[inline]
pub fn words_for(n_rows: usize) -> usize {
    n_rows.div_ceil(64)
}

#[cfg(test)]
mod tests {
    use super::words_for;

    /// FAILS IF: `words_for` floors instead of ceils, or counts a word for
    /// zero rows — the boundaries a `/ 64` or a `+ 1` would each get wrong.
    #[test]
    fn words_for_rounds_up_to_whole_words_and_zero_rows_need_none() {
        assert_eq!(words_for(0), 0);
        assert_eq!(words_for(1), 1);
        assert_eq!(words_for(63), 1);
        assert_eq!(words_for(64), 1);
        assert_eq!(words_for(65), 2);
        assert_eq!(words_for(128), 2);
        assert_eq!(words_for(129), 3);
    }
}
