# E-BORROWED-PUBLICATION: the store borrows a frozen cycle, and a seal of 64K casts needs 16 heap calls instead of 131,075

> **REVERTED 2026-12-30 (operator): correct interfaces stay as they are.** `WalSink::commit_cycle(batch)` was correct and has four implementations outside this repository; this change broke all of them. The code is back to its state before #2580, so the functions, the tests and the example named below are gone from the tree. The numbers stand as measured. They describe the cost of copying full rows. The full row itself is built one step earlier, in `ThoughtTables::land`, where `split-tunnel-sparse-append-resident-fold.md` rule 1 asks for what changed (D-HL-7, queued).

**Date:** 2026-12-30 · **Status:** MEASURED, REVERTED. The probe `seal_cost` is in the history at `f7d633e`. Tracked on EXO-679 (phase 3). Follows `2026-12-30-one-payload-per-seal.md`, which left two payload copies outside the freeze.

**Question.** A seal still copied every payload twice around the store: `seal_cycle` cloned the casts in case the commit failed, and the flow board cloned them to read them after the commit. Both were needed only because `WalSink::commit_cycle` took the batch away. Can the caller keep the one frozen copy?

**What was built.** `WalSink::commit_cycle` takes `&DetachedCycleBatch`. `persist_cycle_in_place` and `seal_cycle_with_casts` hand the same casts back in stream order, after a commit and after a failure, with the intent-only casts among them. `persist_cycle` and `seal_cycle` keep their signatures. The flow board moves the returned payloads into `Landing::rows`. No state was added.

| 65,536 casts, payload | time, before | time, now | heap calls, before | now | extra memory at the peak, before | now |
|---|---|---|---|---|---|---|
| 32 bytes | 15.8–18.8 ms | 8.6 ms | 131,075 | 16 | 14 MiB | 6 MiB |
| 512 bytes | 87–101 ms | 55–56 ms | 131,075 | 16 | 74 MiB | 6 MiB |

Medians of 15 rounds, span of three alternating runs, on a shared machine with other work running. The sink reads one byte per payload and stores nothing, so the store's own time is not in the table. "Before" is main at `0e403df` with the flow board's copy in front of the seal. Most of what is left at 512 bytes is the content hash, which is the batch identity and is unchanged.

**Still over budget.** The workspace rule allows no millisecond results (`2026-10-21-coresearch-ms-vs-ns-folding.md`). A full 64K seal misses it, before and after: 8.6 ms is about 0.13 µs per cast, 55–56 ms about 0.85 µs. This change removes the copies. It does not touch the hash, which is where the rest would have to come from.

**What the tests hold.** The payload addresses are the same before and after, for a commit and for a failed commit; a batch refused before the freeze is not even reordered; the returned casts freeze to the same batch hash. Four faults were put in and each was caught: payloads copied, intent-only casts dropped, casts lost on a failed commit, stream order not restored. A cycle with nothing to write also comes back in stream order; without that sort the test fails.

**What did not change.** The commit transaction, the fence, the reconciliation after a lost acknowledgement, and the order of publication and visibility. If the future is dropped during the commit, the casts are gone, as before.

**API.** Every implementation of `WalSink` changes one parameter type; one that keeps the batch clones it itself. Outside this repository there are four: three in medcare-rs and one in durable-rs (`probes/d2r-restart/tests/restart.rs`).
