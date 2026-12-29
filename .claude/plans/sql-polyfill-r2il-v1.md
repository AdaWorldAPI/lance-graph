# sql-polyfill-r2il-v1 — SQL() as a polyfill of R2IL procedures over mask-risc

**Status:** PROPOSAL (D-SQLP-0..8). W1–W3 are authorized: they build what the
D-SQLP-3 benchmark measures. Nothing from W4 on is authorized until that
benchmark clears its pre-registered threshold.
**Date:** 2026-10-11. **Repos:** lance-graph (crate, procedures, codegen,
quack/SAP front ends), lance-graph-java (`sql()` membrane, `plan_eval`),
OGAR (fold-band bytes, concept mint), ndarray (missing lane primitives).

## 1. Overview

One query vocabulary for every front end, with no new layer and no new
engine:

```text
Java sql()  ─Panama call─┐
quack       ─────────────┤
SAP binder  ─────────────┼─▶ SQL procedures (loco PROC_DEF bodies)
Rust caller ─────────────┘        │  bodies are R2IL fold-reading calls
                                  ▼
                         FoldDialect ──▶ mask_risc::Program ──▶ ndarray::simd
```

This is ndarray's SIMD shape one tier up. ndarray names SIMD words and its
backends implement them; here SQL procedure names are the API, R2IL calls
implement them, and mask-risc is the only engine. Java sees one Panama call,
and Valhalla value records carry the parameters and result handles; no
opcode, mask or lane crosses (lance-graph-java `CLAUDE.md`, "THE JAVA SURFACE
IS `sql()`").

It follows the 2026-09-05 lance-graph ruling that planning moves to
`ogar-loco` / `ogar-r2il` and DataFusion is in a grace period
(E-PLANNING-MIGRATES-TO-LOCO-R2IL-DATAFUSION-IS-GRACE-PERIOD-1).

## 2. What exists (VERIFIED-IN-CODE, 2026-10-11)

- **OGAR `ogar-loco`** nests behaviour already: shared-core `PROC_DEF`
  (`0x83`), `PROC_CALL` (`0x84`), `PROC_ARG` (`0x85`), per-opcode `body_refs`,
  an interpreter that follows body references with a recursion-depth limit,
  and `Vocabulary::branches` (`vocabulary.rs:261`), the predicate a cast to
  code would ask.
- **OGAR `ogar-r2il`** is one opcode table with two readings: the machine
  reading (`CONCEPT_R2IL_MACHINE = 0xC400`, 82 R2IL opcodes at `0x90..0xE1`)
  and the fold reading (`CONCEPT_R2IL_FOLD = 0xC401`) with a 12-opcode
  extension band at `0xE2..0xED` (`VIA`, `RANGE`, `SUM`, `MIN`, `MAX`,
  `GROUP_SUM`, `KEY_RUNS`, `ANY`, `ALL`, `KEEP`, `SCATTER_OR`, `BLEND`). A
  fold byte is minted only for a mask-risc `Pred`/`Terminal` that already has
  its own parity case. Both concept ids are PROVISIONAL (not minted in
  `ogar-vocab`).
- **lance-graph `FoldDialect`** executes the fold reading over mask-risc. It
  lives only in `crates/r2il-mask-abi-probe/tests/row_bridge.rs`, a test file
  in a workspace-excluded probe crate. Measured there: a join predicate plus a
  local compare runs in 2 facade passes against quack's 3; nothing
  proportional to row count reaches the interpreter stack; a scalar fold
  (`SUM`) finalizes and runs a `Program` at the point it is reached, which is
  how `SUM(revenue|m) - SUM(cost|m)` is expressed when a single-terminal
  `Program` cannot express it. Wired: `VIA`, `SUM`, `GROUP_SUM`, `RANGE`,
  `KEEP` and R2IL `Load`, `IntSub`, `IntAnd`, `IntNot`, `IntEqual`,
  `IntSLess`, `PopCount`. Refused by name: `MIN`, `MAX`, `KEY_RUNS`, `ANY`,
  `ALL`, `SCATTER_OR`, `BLEND`, `IntAdd`, and the unsigned compares
  (mask-risc has none).
- **Front ends that lower to `mask_risc::Program` today:** quack
  (`lance-graph-quack/src/lib.rs`: `lower`, `lower_fused`, `lower_group_by`,
  `lower_avg`); lance-graph-java `plan_eval` (`lgj-abi/src/exports.rs`,
  whose `lowering_convergence` test compares the ROW COUNTS the two
  lowerings select, not the `Program`s they build, over 28 combine vectors;
  `lowering_convergence.rs` `eval_plan_lower` vs `run(quack::lower(..))`);
  `lance-graph-sap` (CATS boundary adapters, "no SAP evaluator").
- **NULL in quack** (`lance-graph-quack/src/lib.rs`, `Filter::sql_where`):
  a nullable column is its value lane plus a resident validity plane; there
  is no NULL value, tag or second bitmap. `sql_where` rewrites a `Filter` into
  an ordinary two-valued `Filter` over the same `Cmp`/`Plane`/`And`/`Or`/`Not`
  leaves, using the SQL true/false polarity laws (`T(NOT ψ) = F(ψ)`,
  `F(AND) = ⋁ F`, `F(OR) = ⋀ F`, leaf on nullable `x` gated by `valid(x)`;
  `Semijoin` gated but never UNKNOWN). A filter that reads no nullable column
  comes back unchanged. NULL literals, `COALESCE`/`NULLIF` and nullable
  arithmetic are out of scope there. Baseline tests:
  `tests/sql_null_3vl.rs`, against an independent row-at-a-time Kleene
  oracle that never calls `sql_where`, over `lower` and `lower_fused`
  (required cases, gating-before-negation, NULL ≠ 0, random trees, deep mixed
  chains, aggregates' NULL conventions).
- **Ternlog fusion** lives in mask-risc (`fuse.rs`: `fuse` / `fuse_program`
  turn a `BoolExpr` into ternlogs); quack's `lower_fused` assigns leaf slots
  and calls it. `FoldDialect` today emits one `MaskOp` per Boolean call and
  wires `IntAnd` and `IntNot` but not `IntOr`, although R2IL has `IntOr` and
  mask-risc has `MaskOp::Or`.
- **Column types mask-risc reads:** `LaneRef::{I32, U32, U64}` plus strided
  reads; quack's binder knows `FieldKind::{I32, Code}` only.

## 3. What does not exist

- No crate holds `FoldDialect`; nothing in production calls it.
- No SQL procedure bodies.
- No loco-body → Rust code generator. `ogar-emitter` emits OGAR classes as
  triples/DDL, and `ogar-render-askama` renders class artifacts; neither
  turns a `FunctionBody` into Rust.
- No `sql()` export in lance-graph-java.
- No structural (`Program`-level) comparison between lance-graph-java's
  `plan_lower` and any other lowering; the existing differential checks
  answers only.
- No float, decimal, date or i64-compare lanes in mask-risc; no ndarray i64
  or float compare-to-mask.

## 4. Decisions

- **DECISION: SQL operations are procedures, not opcodes.** Each SQL operation
  is a `PROC_DEF` body made of R2IL fold-reading calls. BASIS: the fold band's
  own admission rule (a byte needs an execution-level reason), and the
  anti-lasagne rule (a layer must hold information no other layer holds). A
  procedure that can be written from existing calls earns neither. REVISIT
  WHEN: a SQL operation cannot be written from R2IL calls; then the missing
  piece is a mask-risc capability first, an R2IL byte second.
- **DECISION: no V4 meta layer between `ogar-r2il` and `ogar-loco`.** The
  nesting it would provide is `PROC_DEF`/`PROC_CALL`, which loco already has.
- **DECISION: one spelling per operation.** Once the crate exists, every
  front end lowers through the procedures. A front end that still builds
  `mask_risc::Program` directly is a second spelling of the same query.
- **SCOPE: two execution modes, never mixed up in claims.**
  - *Declared queries* (in the schema, like SAP CDS views, or prepared): a
    build step generates Rust from the procedure bodies; LLVM sees plain
    generic code and the layer costs nothing at runtime. This is the only
    mode where "compile time" is true.
  - *Ad-hoc SQL text at runtime* (Java `sql("…")` with a new string): the
    body is built when the query arrives and runs through the interpreter and
    mask-risc. Cost is one opcode dispatch per 16,384-row tile, the same as
    mask-risc today. Still no work on the Java side.
- **DECISION: Java holds no operations.** `sql()` is one Panama downcall;
  parameters and results cross as Valhalla value records and handles; every
  public call stays O(1) in rows (lance-graph-java `CLAUDE.md`).
- **DECISION: NULL keeps quack's semantics and representation.** The R2IL
  path lowers the output of `Filter::sql_where`, never the raw filter, so
  three-valued `WHERE` arrives as an ordinary two-valued mask expression
  over validity planes. No NULL representation, opcode family, execution
  layer or second evaluator is added; validity gates stay resident-plane
  gates, so survivor skipping applies to them as before.
- **DECISION: two Boolean lowering modes, matching quack's two.** quack pins
  both shapes (`the_fused_lowering_trades_slots_for_passes`: `lower` = 2 mask
  passes / 2 slots, `lower_fused` = 1 ternlog / 4 slots), so `FoldDialect`
  keeps both. *In-place* emits one `MaskOp` per Boolean call, as today.
  *Fused* collects a body's Boolean calls into one `BoolExpr` and hands it to
  mask-risc's `fuse`, so ternlog fusion and deforestation are preserved. The
  caller picks the mode; `lower` maps to in-place and `lower_fused` to fused.
- **SCOPE: NULL extensions are predicate rewrites only.** Inside a `WHERE`,
  NULL literals (`x = NULL`, `NOT IN (…, NULL)`), `COALESCE` and `NULLIF`
  expand to Boolean combinations of validity planes and leaf compares (e.g.
  `COALESCE(x, y) = 5` → `(valid(x) ∧ x = 5) ∨ (¬valid(x) ∧ valid(y) ∧ y = 5)`),
  so they fit the mask algebra; each is a W7 item. Value-producing
  expressions (nullable arithmetic such as `x + y > 5`, and `COALESCE` /
  `NULLIF` / arithmetic as projected values) need a derived value lane and a
  result path that mask algebra cannot provide: OPEN, not in this plan, and
  `IntAdd` stays scalar-only. NULLs in a foreign value lane stay unmodelled,
  as in quack. BASIS for this decision and the previous ones: quack's
  `sql_where` doc and `tests/sql_null_3vl.rs`.
- **DECISION (2026-10-11): procedures are inlined until `PROC_*` executes.**
  W2 writes each procedure as a Rust function that emits R2IL calls through
  `Dialect::call` (`lance-graph-r2il::procs`). It adds no opcode; what reaches
  mask-risc is what the calls written out by hand produce. BASIS: `ogar-loco`
  routes `PROC_DEF`/`PROC_CALL`/`PROC_ARG` to `Dialect::call`, not the engine;
  `PROC_CALL` has no fixed stack arity and no `body_refs`, so a call site
  cannot name its target body. REVISIT WHEN: the OPEN item below is settled.
- **OPEN (OGAR): an executable `PROC_DEF`/`PROC_CALL` contract.** It needs
  per-call arity, a `body_refs` entry naming the target, call frames with
  `PROC_ARG` and returns, a rule for who owns `VAR_GET`/`VAR_SET` across a
  call, and a corrected `interpret.rs` doc (it says the engine refuses
  `PROC_DEF`; the dialect receives it). Until then a "procedure body" is the
  inlined call sequence.
- **DECISION (2026-12-29): `sqlparser` on its own parses SQL text**, in
  `lance-graph-sql-quack`, which lowers to quack's `Draft`. SCOPE: ad-hoc text over
  one intake table. BASIS: it needs no DataFusion, and quack stays the one spelling:
  when W5 routes quack through the procedures, text follows unchanged. OPEN: the
  Java membrane (W6) and declared queries.
- **OPEN: the SAP cost comparison.** "Orders of magnitude cheaper than SAP" is
  a hypothesis until W3/W4 are measured against a stated reference workload.

## 5. Waves

| Wave | D-id | Repo | Work | Gate (all must pass) |
|---|---|---|---|---|
| W0 | D-SQLP-0 | lance-graph | This plan + board rows | — |
| W1 | D-SQLP-1 | lance-graph | Move `FoldDialect` and its `Val`/`FoldError` types from `r2il-mask-abi-probe/tests/row_bridge.rs` into a workspace crate `lance-graph-r2il`; the probe's tests depend on it | every existing `row_bridge.rs` test passes unchanged against the crate; still one arity table in the tree (`ogar_r2il`'s); no new opcode; the named refusals still refuse |
| W2 | D-SQLP-2 | lance-graph | First procedures as inlined R2IL call sequences (`procs`, see §4; `PROC_DEF` bodies once the OGAR contract exists): `filter_lt` (`Load` + `IntSLess` + `KEEP`), `sum`, `group_sum`, and `margin` (two `SUM` + `IntSub`). Prerequisites in `FoldDialect`: wire `IntOr` onto `MaskOp::Or` like `IntAnd`; add the fused mode (a body's Boolean calls collected into one `BoolExpr` and lowered through mask-risc `fuse`) beside today's in-place mode | each answer equals a scalar reference on fixtures with ≥ 3 groups and both empty and full selections; no new opcode; disable runs: drop `KEEP` from `filter_lt` → red; swap `IntSub` operands in `margin` → red; an `IntOr` test that is red if it is lowered as `And`; a two-mode test where both keep the same rows, in-place emits per-call ops and fused holds ternlogs |
| W3 | D-SQLP-3 | lance-graph | Benchmark `margin` three ways: direct `ndarray::simd` calls, hand-built mask-risc `Program`s, the interpreted procedure. N = 65,536 and 1,048,576; selectivity ~1 % and ~50 % | answers identical before timing; release, quiet machine, median of 101 runs, avx512 and avx2 reported separately. Pre-registered: interpreted ≤ 1.05× hand-built `Program` at both N |
| W4 | D-SQLP-4 | lance-graph | Build-time generator: a declared procedure body → Rust that calls mask-risc / `ndarray::simd` directly, with opcodes as const generics (the `ternlog::<IMM>` pattern) | generated code's answers identical to the interpreted body; generated ≤ 1.05× direct ndarray at both N; disassembly of the hot loop contains no interpreter dispatch |
| W5 | D-SQLP-5 | lance-graph, lance-graph-java | quack, `plan_eval` and the SAP binder lower through the procedures | quack and SAP: for every case their tests pin, the `mask_risc::Program` produced through the procedures is byte-identical to today's, per mode (`lower` against in-place, `lower_fused` against fused; `the_fused_lowering_trades_slots_for_passes` stays green). lance-graph-java: first add a `Program`-level test comparing the procedure lowering against the legacy `plan_lower` output (none exists today; `lowering_convergence` compares row counts only), then require byte-identical `Program`s for its 28 combine vectors. Nullable predicates: run the `sql_null_3vl.rs` cases through the procedure path in both modes, against the same Kleene oracle, byte-identical to `lower(sql_where(f))` / `lower_fused(sql_where(f))` respectively: required cases, nested `NOT`/`AND`/`OR`, gating-before-negation, NULL ≠ 0, random trees, deep chains, and the `Rows` / `Count` / `SumI32` aggregate cases. Its `MinI32` / `MaxI32` cases join once W7's `MIN` / `MAX` items land (explicit prerequisite for those cases only); add falsifiers only for shapes that suite does not cover. No other behaviour change |
| W6 | D-SQLP-6 | lance-graph-java, lance-graph | `sql()` membrane: one Panama downcall (new ABI minor), parameters and result handles as value records; parser decision (§4 OPEN) | `ApiSurfaceTest` green (no opcode, mask or FFM type in a public signature); allocation gate shows no row-proportional Java allocation; full `AllTests` + consumer mains on JDK 28 |
| W7 | D-SQLP-7 | ndarray, lance-graph, OGAR | Backlog, one item at a time. Population items, mask-risc first: `MIN`, `MAX`, `KEY_RUNS`, `ANY`, `ALL`, `SCATTER_OR`, `BLEND`; lanes for i64 compares, f64, decimal (scaled i64), date (i32 days). Scalar items: `IntAdd`. NULL predicate extensions, each separately scoped: NULL literals, `COALESCE` and `NULLIF` inside predicates — expanded over validity planes and the existing mask algebra, extending quack's `sql_where` rules first and the procedures second (value-producing forms and nullable arithmetic are OPEN, see §4) | population items: ndarray primitive with parity on every realization row → mask-risc `Pred`/`Terminal` with parity → `FoldDialect` wiring → procedure. Scalar items: `FoldDialect` wiring over `Val::Scalar` only, the way `IntSub` already is (`row_bridge.rs`, `INT_SUB` arm), with a scalar test and the `Addr`/`Addr` refusal kept; no ndarray or mask-risc change. NULL extensions: written into quack's `sql_null_3vl.rs` oracle first (red before, green after), no new NULL representation. Each item its own PR |
| W8 | D-SQLP-8 | OGAR | Mint `0xC400` / `0xC401` in `ogar-vocab` (request to OGAR; this plan does not mint) | the provisional notes in `ogar-r2il` are replaced by minted ids; no persisted GUID uses them before |

**Kill conditions.** W3 interpreted > 1.5× hand-built at either N → stop
before W4/W5; keep W1 and W2, and re-plan around where the time went. W4
generated code slower than direct ndarray beyond the threshold → ship no
generator; declared queries use the interpreted path. A W5 `Program` that is
not byte-identical is a lowering bug: fix it, never re-pin the expectation.

## 6. Order and ownership

W1 → W2 → W3 → (W4, W5) → W6. W7 runs alongside from W2 on, driven by what
the procedures need. W8 is a request that can go out now.

- lance-graph: W1–W5 (W5's quack and SAP parts).
- lance-graph-java: W5 (`plan_eval`), W6.
- ndarray: W7 primitives; needs a session with push access to
  `AdaWorldAPI/ndarray`.
- OGAR: W7 fold bytes, W8.

## 7. Non-goals

- No new opcode for a SQL operation that procedures can express.
- No meta layer or second IR between `ogar-r2il` and `ogar-loco`.
- No new DataFusion code.
- No computation, materialization or opcode on the Java side.
- No second NULL representation or 3VL evaluator; NULL stays validity planes
  plus `sql_where`.
- No GPU or JIT backend until W3/W4 numbers show per-tile dispatch costs
  something measurable.
