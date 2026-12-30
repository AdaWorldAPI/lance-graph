# E-BATCH-WRITER-BY-POSITION: a cast is recorded in 11 ns instead of 94 ns once its id is its position on the board

**Date:** 2026-12-30 · **Status:** MEASURED, reproducible by `cargo run --release -p lance-graph-planner --example cast_cost`. Plan: EXO-678, step 4, first part.

**Question.** `BatchWriter` kept its cast records in a tree keyed by `CastId`, counted the ids beside it, and stored each id a second time with its payload. What is left when the id is taken as the position?

**What was built.** Ids are handed out from 0 without a gap and no record is ever removed, so the id already was the position. The board is a plain append-only list; the counter and the ids beside the payloads are gone, and a drain derives them from the two lengths. No public type or function changed, and nothing new keeps state.

| casts | | one cast | reading one drained cast | held per cast |
|---|---|---|---|---|
| 1,024 | before | 61–63 ns | 76–80 ns | 94 B |
| 1,024 | now | 4.3–4.4 ns | 1.9–2.0 ns | 36 B |
| 65,536 | before | 94–95 ns | 114–115 ns | 94 B |
| 65,536 | now | 10.4–10.7 ns | 2.5–2.9 ns | 36 B |

Each figure is the median of 21 rounds; the ranges span three runs on one core of a shared host. Casts carry no moves and a 4-byte payload, so this is the writer's own cost and not that of a cycle.

**Unchanged semantics.** The mailbox stays the owner and the writer records on its behalf. Records stay readable after a drain, as `cycle_driver` and `lance-graph-flow` rely on. The sealed read horizon of `persist_sink` is untouched: a cycle reads `Vn` and publishes `Vn+1`.

**Left as it is here.** `resolve_owner` kept a hash map from mailbox to owner that no production code called. It is public, so it goes in a change of its own (EXO-678). `DetachedCycleBatch::image` holds a second copy of every payload in a tree; it is a public field that the sinks read.

---

## Addendum 2026-12-30 (KIMI-HELIX-WRITER-01-B, independent candidate PR #2582)

Independent internal-architecture candidate on branch `kimi/helix-writer-independent-2` (baseline `fc82700d`, public compatibility reference `08b8fe10`). Findings, consumer matrix and handoff contract are on Linear EXO-681. Adds no writer architecture: one canonical seal path (`seal_cycle` -> `persist_cycle` -> `freeze` -> `WalSink::commit_cycle`) shared by inline, background `CycleWriter`, and Flow `Board`.

- Transport vs semantic ownership: `DropOnErrorSink` is retained as a transport-level negative control only. For semantic-source-backed boards (`ThoughtTables` deltas), pre-commit payloads re-project byte-identically after transport loss without `SealFailure.casts`; `Board` itself discards `SealFailure.casts` for `Regenerate` failures and regenerates from live thoughts on the next `step()`.
- Ambiguous outcomes (`ResubmitFrozen`): `Board.unsettled` and `SealFailure.casts` hold two live payload copies simultaneously until reconciliation; the reconciled step mints no new positions, appends nothing physically, emits no duplicate `Landing`, and `ResidentW0` reloads the missed version from the store `W0Log`.
- Exact obstruction for delegating `Board` seal into `seal_cycle` return value: `SealedCycle` has only `outcome`, `publication_version`, `observed_head`, `transitions`, `next_position_base` (no row image), and `lance-graph-flow` is a standalone crate. Retention for `Landing.rows` stays pre-seal or moves to store-log reload (`W0Log`).
- Interface handoff for compatibility restoration: `BatchWriter::drain_casts` destructures with `..` (tolerates restored `delegation_cache`), `resolve_owner` restores `(owner, false)` on miss and `(owner, true)` on cache hit without touching `CastId` minting (which already counts 0..N positionally on the Vec board), and field-plus-method coexistence for `image` requires an owned `BTreeMap` field (costs the per-distinct-row payload copy at `freeze`) and exhaustive literals omitting `image` fail once the field is restored; since `DetachedCycleBatch` has all-public fields, callers can use struct-update syntax `..base` or spell `image` explicitly (no production or workspace caller builds `DetachedCycleBatch` by literal at either `08b8fe10` or `fc82700d` — all use `freeze`). See PR #2582 and EXO-681 for the full matrix.
