# D-LNC-5d post-merge board texts (PR #2261, merged `18cdd8c`)

The checked-in `.claude/settings.json` denies Edit/Write on these ledgers, so this file holds the exact texts for whoever applies them.

**Status: APPLIED in #2265** (user-approved script; `append_only_gate.py` OK). Kept as the record of what was applied; nothing below is pending.

## PR_ARC_INVENTORY.md — prepend at the top

```
## 2026-12-02 — lance-graph PR #2261 (merged `18cdd8c`) — D-LNC-5d: EXO-511 probes P1–P6

- **Added:** `crates/lance-graph/tests/cycle_id_compaction_probe.rs` `mod exo511` (P4/G1, G8, P3/G5, P5/G6, G7 on raw Lance); `crates/lance-graph/src/graph/cycle_sink/exo511_probe.rs` (P1/G2+G3, P2/G4, P6/G9, G10 against `LanceCycleWriter`, a `#[cfg(test)]` child of `cycle_sink`). Probes only; R2–R8 modelled test-side.
- **Locked (measured, lance 14.0.2):** a compaction adds 2 versions (ReserveFragments + Rewrite) in all 6 option × index arms; `base+1` equals the returned version for every cycle, including one sealed right after a compaction; a foreign append publishes at base+2 and is caught; skipping head adoption fences. Lance sorts fragments by id after every commit (`manifest_build.rs:1675`), so a compacted age prefix lands after the young fragments: G5 FAIL against the spec. 21/21 disable runs red.
- **Not done:** R7 redesign (global stored-order decision, EXO-512); genesis case for `receipt_holds` (the creating `Overwrite`); V_cut eligibility progress after the first rewrite; lance 15 runtime check (source keeps the sort).
- **Confidence:** merged; investigation complete; D-LNC-5e blocked on the R7 decision.
```

## LATEST_STATE.md — prepend at the top

```
## 2026-12-02 — EXO-511 probes: receipt rule holds, R7 order premise falsified on lance 14.0.2 (D-LNC-5d, merged #2261)

### Current Contract Inventory — net delta

- None. Test-only: `cycle_id_compaction_probe.rs` `mod exo511` and `graph::cycle_sink::exo511_probe` (`#[cfg(test)]`). Entry `entries/2026-12-02-d-lnc-5d-exo511-probes.md`.
```

## STATUS_BOARD.md — three status cells

- **D-LNC-5d**, replace `Queued` with:
  `**Shipped** #2261 (investigation complete, lance 14.0.2). G1 PASS (2 versions, ReserveFragments + Rewrite, all 6 arms); G2 PARTIAL (`base+1` holds; `receipt_holds` lacks the genesis `Overwrite` case); G3, G4, G6–G10 PASS; **G5 FAIL against the spec** (fragment-id sort puts a compacted age prefix after the young fragments). 21/21 disable runs red. Entry `entries/2026-12-02-d-lnc-5d-exo511-probes.md`.`
- **D-LNC-5e**, replace `blocked on D-LNC-5d` with `blocked on the R7 / global stored-order decision (EXO-512) after D-LNC-5d G5`; keep the stall-unit note.
- **D-LNC-5c**, append to its status: `⊘ 2026-12-02: "scan order unchanged" held only because its checks sorted by version and cast_seq; D-LNC-5d G5 measured that stored order does change under a prefix compaction.`
