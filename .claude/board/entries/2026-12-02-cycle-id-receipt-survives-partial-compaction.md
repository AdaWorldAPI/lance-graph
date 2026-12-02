# D-LNC-5c — Proposal C: the cycle id + receipt survive a partial compaction

**Date:** 2026-12-02 · **Status:** MEASURED (lance 14.0.2, debug profile) · **Probe:** `crates/lance-graph/tests/cycle_id_compaction_probe.rs` · **Linear:** EXO-148

Stable row ids OFF throughout. 24 cycles, one append each (v1..v24), receipt `cycle_id → version`; partial compaction of cycles 0..15 via `CompactionOptions::excluded_fragment_ids` (lance 14 supports it; no full-compaction fallback needed).

- **G1 PASS.** Fragments 24 → 9 (16 removed, 1 added, the 8 young untouched). 192 rows before and after. For every cycle, the rows tagged with its `cycle_id` are exactly the rows `checkout(receipt[c])` adds over `checkout(receipt[c] - 1)`.
- **G2 PASS.** `checkout(v)` at v1, v6, v12, v16 after compaction equals the pre-compaction contents, rows and order. `QueryReference::at(v, 0)` over the compacted latest scan selects exactly that row set.
- **G3 PASS.** G3.1: one compaction commits **two** cycle-less versions, `ReserveFragments` (v25) and `Rewrite` (v26); at either as reference, cycles 0..23 are Contemporary, cycles 24–25 Anachronistic (rung 0) / Spoiler (rung 9). G3.3 / G3.4: deinterlace and local-trajectory output identical across compaction; lance 14 kept scan order. A simulated within-cycle reorder breaks the scan-order tie-break and the cycle-id `cast_seq`; the probe-local `(version, stream_position)` key and the `stream_position` `cast_seq` do not move. G3.5: degenerate inputs pinned in `temporal.rs` unit tests (23/23).
- **G3.2 FINDING.** `temporal.rs` has no input for "version unknown": version 0 leaks to every Strict horizon, `u64::MAX` and `knowable_from = u64::MAX` both leak to the `at_latest` default. The rule tested lives in the receipt join: no receipt entry, no join. 8 orphan rows (cycle 26, committed v29) excluded at every horizon.
- **G4.** Fragments 24 → 9. `deinterlace_indices` 68.8 ns/row over 208 rows (debug). Lance I/O (partial compaction; checkout+scan per version) is a **STOP**: it left the µs range on a local tempdir, no number reported.
- **Control (stable row ids ON):** `_row_created_at_version == receipt[cycle_id]` for 192/192 rows before and after the same partial compaction.
- **Disable runs:** 10 guards, each sabotaged via `PROBE_DISABLE`, each red at its own guard with the sabotage confirmed applied.

OPEN: receipt recovery for an orphan cycle (its version is recoverable from Lance history, not built); whether scan-order preservation under compaction is a lance contract or an observation (the tie-break question stays open until `stream_position` joins the sort key or the contract is cited); release-profile deinterlace cost.
