# D-TGB-7: land through the canonical writer

**Date:** 2026-11-28 · **D-ids:** D-TGB-7 · **Status:** done

**DECISION (2026-11-28).** W0 is main and is persisted. W1..63 are resident
branches. The givens are the borrowed W0, not a hydrated population, so there
is no givens layer to build. EXO-148 does not block landing.

**`ThoughtTables::land(thought, cycle, owner, first_position)`** (feature
`land`) builds `SweepSlot` casts for `seal_cycle` / `persist_cycle`, which
lead to `LanceCycleWriter`:

- one cast per W0 row the thought changed;
- `row` is the row's ordinal in W0;
- the payload is the full 512-byte row from the merge on read, which is the
  artifact `LanceCycleWriter` validates;
- stream positions run in row order from `first_position`;
- there is no paired move.

The thought stays placed until the writer settles (corrected the same day: discarding it before `persist_cycle` lost it on `Fenced`). On `Committed` / `Reconciled` the caller discards it; on `Fenced` it rebases it onto the current head and lands again. The canonical path freezes, coalesces, hashes and
commits the cycle once. Survivors then move onto the new W0 with
`ThoughtTables::rebase`. No new type, writer, receipt or commit id is added.

**Tests.** 2 integration tests, both through `persist_cycle` into an
in-memory `WalSink`:

- one land commits once, and the survivor rebased onto the sealed image keeps
  its own slot;
- a thought equal to W0 casts nothing and the result is `NoChange`.

A disable that casts W0's row instead of the thought's row fails the first
test. A second disable showed that the "skip rows equal to W0" check could
never fire, so it was removed.

**OPEN.** The participant's call site (report-rs, MedCare) that drives land
and then rebase per cycle.
