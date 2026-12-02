# D-LNC-5d — EXO-511 probes P1–P6: receipt rule holds; R7's order premise is falsified on lance 14.0.2

**Date:** 2026-12-02 · **Status:** MEASURED (lance 14.0.2, debug profile, local tempdir) · **Spec:** `.claude/plans/exo511-compaction-middle-ground-v1.md` §5 · **Linear:** EXO-511, EXO-512, EXO-513
**Probes:** `crates/lance-graph/tests/cycle_id_compaction_probe.rs` (`mod exo511`: P4/G1, G8, P3/G5, P5/G6, G7) and `crates/lance-graph/src/graph/cycle_sink/exo511_probe.rs` (P1/G2+G3, P2/G4, P6/G9, G10; a `#[cfg(test)]` child of `cycle_sink` so it reaches the writer's held handle and counter). Probes only; R2–R8 are modelled as probe-local helpers, nothing in production changed.

Every Lance behaviour below is a 14.0.2 observation, not a Lance contract (lance #3465).

## Per gate

| gate | verdict | numbers |
|---|---|---|
| **G1 (P4, first)** | PASS (measured, no count asserted) | 2 versions per compaction, `ReserveFragments` then `Rewrite`, in all 6 arms {default, `defer_index_remap=false`, `=true`} × {no index, BTree on `cycle_id`}. Silence twin: 0 versions. **Spec note:** `CompactionOptions::default().defer_index_remap` is already `false` in 14.0.2, so the spec's two option arms are one configuration; `=true` was added as the contrast. R8's explicit `defer_index_remap: false` is redundant (harmless). |
| G8 (R8) | PASS | Foreign Append between rewrite and commit → window `(24,27]` = Append, ReserveFragments, Rewrite → guard flags v25 Append. Silence: `(24,26]` = ReserveFragments, Rewrite → Ok. |
| **G2 (P1)** | **PARTIAL** against the written requirement | `base+1 == returned version` for all 18 cycles, including cycle 16 sealed after the compaction. `receipt_holds` as written ("op at base+1 is an Append") **fails for cycle 0**: the creating commit is an `Overwrite`. T0.3 `base(N+1)` reading is wrong at exactly cycle 15 (predicted v18 = maintenance head, returned v16). |
| G3 can-fire | PASS | Foreign append before the seal: base v4, published v6 (k = 2); anchor v5 is an Append without the frame → `receipt_holds` false; commit-time check false; manifest walk recovers v6. `WriterStop::Topology` / `Poisoned` replies are D-LNC-5e and not modelled. |
| G3 silence | PASS (evidence, not proof) | 1001 commits including a compaction (v1000 → v1002) then a seal: commit-time check never fired; `receipt_holds` true on every 100th frame and on cycle 1000. |
| G4 (P2) | PASS | Adopt: maintenance v5 → v7, next seal `Committed` v8. Skip adoption: `Fenced { current_head: v7 }`, nothing written. Foreign-handle compaction: the writer framed on stale v5, the append rebased and published v8 (`Committed`, k = 3); commit-time check false, so it is not silent. Cold, reported, not gates: maintain 23 387 µs; maintain + next seal 29 162 µs. |
| **G5 (P3)** | **FAIL against the spec** | R7's claim (merged prefix at manifest index 0, read order = write order) is false. Prefix compaction of cycles 0..15 → manifest `[16..23, 24]`: the merged group lands **after** the young suffix and scan order changes. Cause, read in source: `lance-table-14.0.2/src/transaction/manifest_build.rs:1675` sorts `final_fragments` by id after every operation, undoing the in-place splice of `index_maintenance.rs:795-850`. Same with target = 2 × rows/cycle (8 merged fragments, ids 24..31, at the end). The test now **pins** the observation (id order, young first, merged last, order fold changed) so a lance bump that changes it goes red; that pin passing does **not** make G5 pass. Diagnostic only: compacting a manifest **suffix** keeps write order. Non-contiguous arm (exclude {3,7}) shows a move. R7 precondition check refuses gap / non-zero start / index, admits a no-index prefix. |
| G6 (P5) | PASS | Fixtures at target 128 rows: 200×4 → fragment ratio 28×, bytes ratio 11× → due. 200 at target → 1×/1× silent. Freshly compacted → silent. Both ratios inert both ways; `disabled()` never fires. Bytes axis needs an offline `compacted_bytes_per_row` calibration (30 B/row here); 14.0.2 manifests carry data-file sizes. |
| G7 (R6) | PASS | Monotone → `Found(12)` (6 manifest reads, 1 402–7 784 µs cold). Non-monotone probe → refused; missing version → refused; `min_age` inert both ways. Caveat measured: with the cutoff at the head the search reads only the 2 endpoints, and the skew is invisible. |
| G9 (P6) | PASS | Reopened writer seeds `committed_through = 5`. Old cycle framed on the current head → `HashConflict` ×5; true replay with the original frame → `Reconciled` ×6; one frame per cycle; head unchanged. A replay re-framed on a new head is `HashConflict` by design (`base_version` is in the hash, `persist_sink.rs:394-400`). |
| G10 | PASS on the gated checks; stored order changes | Second identical compaction: 0 removed, 0 versions. `recover_and_apply` identical (10 moves). Folded counts and sums at 10 cycle anchors and both maintenance versions identical before and after, and `at(v)` over the latest scan equals `checkout(v)`. **Not preserved:** `scan_sealed` / `timeline()` stored order becomes `[6..9, 0..5]` (pinned). Folds are permutation-insensitive and say nothing about order. A second `maintain` with the same V_cut is refused by R7 (`NotAPrefix`), not a no-op. |

**Status:** D-LNC-5d is complete as an investigation. D-LNC-5e stays blocked on the R7 decision (EXO-512): whether global stored order may change. Owner-local paging makes an alternative testable; it does not decide that policy.

**Disable runs:** 21 guards, each run via `PROBE_DISABLE`. Every run had exit 101, `test result: FAILED`, and the `DISABLE … APPLIED` marker present, and each failed at its own assertion (`g5_pin` first hit an underflow; fixed and re-run red at the pin). Guards: `g1_silence g8_guard g5_pin g5_order g5_precondition g6_fire g6_silent g6_frag_inert g6_bytes_inert g6_disabled g7_monotone g7_missing g7_min_age g2_rule g3_fire g4_adopt g9_counter g10_idempotent g10_projection g10_recover`.

**G11 subset:** `cargo clippy -p lance-graph --tests -D warnings` 0; `cargo fmt --check` 0; harness 8/8; `cycle_sink` lib tests 35/35.

## Lance 15 / lancedb 0.42.1 (source read, NOT measured)

`lance-table-15.0.0/src/transaction/manifest_build.rs:1862` calls `normalize_fragments`, which sorts by id at `:2205`. That predicts the G5 finding survives the bump. The bump also moves arrow 58 → 59.2, datafusion 54 → 55 and `lancedb` → `lance =15.0.0`; minimum Rust 1.95. These probes are the regression baseline for that separate PR: P4 first, then G5.

## Spec consequences (proposed on EXO-512, not decided)

1. R7 cannot keep read order = write order for an age prefix on 14.0.2. Options for the operator: accept a changed stored order (conflicts with F1/F8); compact only manifest suffixes (changes EXO-511's "older than 7 days" policy); or a separately probed design.
2. R2's `receipt_holds` needs a narrowly defined genesis case: the dataset-creating `Overwrite` at v1 with base 0 only — not a blanket acceptance of `Overwrite`.
3. G1 option axis: default already equals `defer_index_remap=false`.
4. **Eligibility progress (R6/R7):** after one rewrite, every `maintain` whose V_cut predates it is refused (`NotAPrefix`), because the fragments of `checkout(V_cut)` are gone from the current manifest. This is a progress defect, not diagnostic noise: the next design must show that successive maintenance runs can still select eligible old data after the first rewrite.

## Environment notes

`protoc` had to be installed and `AdaWorldAPI/ndarray` cloned beside the repo for the workspace to build. The toolchain resolved to 1.100.1. Maintenance costs are labelled "reported, not gates" under CLAUDE.md's cold-cost exception as extended to storage maintenance (`f31ed7f`, DECISION 2026-12-02, EXO-511/EXO-512).

OPEN: the R7 redesign (operator); whether Lance 15 behaves as the source predicts (run these probes on the bump); release-profile costs; an idea not yet probed: our lanes as a Lance 15 `ScalarIndexPlugin` with an ordered-search path (it would not touch the fragment-id sort, and R7 refuses indexed datasets today). Next probe: a minimal plugin over `cycle`, run through these fixtures. Kill: the scan never consumes the advertised order. (The `IDEAS.md` row was refused by the session's permission settings.)
