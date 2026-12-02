# D-LNC-5d/5e — Coresearch + 5+3 council: the stable middle ground for EXO-511

**Date:** 2026-12-02 · **Status:** RATIFIED SPEC, docs only (plan `.claude/plans/exo511-compaction-middle-ground-v1.md`); nothing built · **Linear:** EXO-511 (decision, Done), EXO-148

**Question.** What is the smallest implementation of EXO-511 that keeps `persist_sink`, `LanceCycleWriter`, `temporal.rs`, `chain_replay`, recovery, time travel and the receipt working, and adds no tech debt? EXO-511's shape:
- a cycle id plus a receipt;
- read order = write order;
- compaction only above a ceiling, age cutoff 7 days;
- no stable row ids, no cleanup.

## Exploration map (coresearch: 5 scouts, crosswalk of 15 ideas, 3 co-architects)

| idea | verdict |
|---|---|
| The cycle id is already on every row (`cycle_sink.rs:123-150`), and so are `owner` and `stream_position` | ADOPT-NOW: add no column |
| Receipt derived, not stored. Corrected to `pub(N) = base(N)+1` (prior art T0.3 said `base(N+1)`, which a maintenance commit shifts) | ADOPT as a method + `receipt_holds` check |
| `pub = base(N+1)` | SKIP |
| Compaction inside the sole writer, head adopted after it | ADOPT as an optional `WalMaintain` trait |
| Order under compaction is a 14.0.2 implementation property. Upstream disclaims it (lance #3465). A contiguous prefix is spliced in place | ADOPT the prefix precondition + PROBE at every lance bump |
| Recovery sorts, the read path does not | keep |
| Ceiling from manifest metadata, no timing | ADOPT as a pure `compaction_due` |
| Lance skips fragments already at target size | rely on it (documented assumption) |
| Versions per compaction (1 predicted, 2 measured) | PROBE; classify by op, never count |
| V_cut from manifest timestamps | ADOPT as a binary search that refuses when in doubt |
| Prior "never compact" rulings | supersession notes naming what they strike and what survives |
| Rejected shapes (background optimizer, cleanup, head ledger, daily cron) | constraints |
| `Option` version in `temporal.rs` | SKIP (no caller) |
| Cycle counter reuse after restart | PROBE |
| `cycle_sink` header still cites lance 9 | doc fix in the implementation PR |

Outside sources (graded in the plan's crosswalk):
- Iceberg sequence-number inheritance and Delta's version-as-log-position: the commit number is never stored in its own commit, which backs "derive, don't store".
- Delta `dataChange=false` / Iceberg `replace`: maintenance commits classified as "no new data".
- Sarkar et al. (arXiv 2202.04522) and the RocksDB / Hudi docs: metadata-only compaction triggers.
- Lance 14.0.2 source, read in full: the Append/Rewrite conflict rule, the planner, the splice, ReserveFragments.

**Not searched:** lance PR #8400 / #10440 contents (reported, not read first-hand); lance 15; index interaction at scale; object-store costs.

## Council (5+3)

- **Savants:** prior art, iron rules, code truth, cascade impact, different views. 50 findings.
- **v1 → v2:**
  - The topology check no longer adds a `CommitError` variant or returns Err after a durable write: an exhaustive `Display`, a wildcard to `Regenerate`, and F9 all forbade it. It became `WriterStop::Topology` with an `Ok` reply.
  - The writer loop had no idle point; the maintenance path now calls `try_recv` first.
  - Refusals added: non-monotone timestamps, missing versions, indexed datasets.
  - G1 records the version count instead of predicting it.
- **Reviewers:** overclaim, dilution/collapse, firewall. 2 P0, both from the overclaim reviewer, both fixed.
  - An append can publish at `base + k`, so the derived anchor can be wrong. It is now checkable from Lance data (`receipt_holds`), and the real version is recorded in `WriterStop`. "Orphan impossible" was removed.
  - The default policy fires at EXO-511's 15× instead of being disabled, which would have quietly collapsed EXO-511.
  - Every version stays a valid `QueryReference::at` horizon.
  - Lance facts are tagged as 14.0.2 observations.

**OPEN (operator):** the stall unit. A compaction inside the writer loop likely exceeds the 1000 µs `report_io` STOP. Either pre-register a µs ceiling, or extend the CLAUDE.md "cold, out-of-fold, reported not gated" exception to maintenance.

**Next:** D-LNC-5d probes P1–P6, P4 first. Then D-LNC-5e implements R2–R8.
