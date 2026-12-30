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

**Left as it is.** `resolve_owner` keeps a hash map from mailbox to owner. No production code calls it, but it is public and a probe pins it, so removing it is not an internal change. `DetachedCycleBatch::image` holds a second copy of every payload in a tree; it is a public field that the sinks read.
