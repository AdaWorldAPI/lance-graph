# EXO-512 evidence: owner-local pages with a sealed DR binding survive compaction (probe, lance 14.0.2)

**Date:** 2026-12-02 · **Status:** MEASURED (lance 14.0.2, debug profile, local tempdir) · **Linear:** EXO-512 (operator decision, not made here), EXO-511 · **Follows:** D-LNC-5d (#2261, `entries/2026-12-02-d-lnc-5d-exo511-probes.md`)
**Probe:** `crates/lance-graph-thought-git/tests/page_binding_compaction.rs`, 6 arms. Test-side writer model only; no production code changed. Oracle: `lance_graph_planner::temporal` (`deinterlace_indices`, `classify_ready`, `local_trajectory_indices_of`); arm 6's landing uses thought-git's own `ThoughtTables::rebase`.

Every Lance behaviour below is a 14.0.2 observation, not a Lance contract (lance #3465).

## Model under test

One cycle is one append and one dataset version. The writer groups the cycle's casts by owner into pages of 4 lanes and seals each page's binding (lane → `(cycle, owner, stream_position)`, plus `kf_min`/`kf_max`) as rows in the **same** append. Lane rows carry only their logical coordinate and values, never their page or lane, so every page-local read must go through a binding. The binding id is a content hash of the page's own coordinates and lane keys (it identifies the population). The binding stores no publication version; the receipt rule (`base_version + 1`) held for every sealed cycle (asserted against the version each append returned). `max_rows_per_file = 7`, so one cycle spans several fragments.

**Owner-local order is not global write order.** Cycle 0's casts arrive `11,22,33,11,22,33,…` (ticks 0..8) and are stored `11@0(t0) 11@1(t3) 11@2(t6) 22@0(t1) … 33@2(t8)`: 20 arrival-tick inversions within cycles over 10 cycles. What arm 4 shows is per-owner order, not a global stored order.

## Per arm

| arm | verdict | numbers |
|---|---|---|
| 1 lanes resolve after compaction, reopen, checkout | PASS | 12 cycles, 24 pages. Prefix compaction of cycles 0..7: ops `ReserveFragments`, `Rewrite`; fragments 42 → 15; 84/126 lane-row addresses moved; one fragment holds 24 pages. Bindings read back identical and every page's fold over its resolved lanes equals the writer's fold, on the held handle, a reopen, `checkout(v_cut)` and `checkout(cycle 3)`: 108 binding resolutions. |
| 2 foreign mask refused | PASS | Two full pages of cycle 3 (width 4, same publication v4). Can-fire: mask of page q on page p → `OtherBinding`, before and after compaction. Silence twin: p's own mask (lanes 0,1,3) admitted, same fold before and after. A generation-only check (publication version) admits the foreign mask and folds p's rows under q's mask. A version number does not identify the population; the content-hashed binding id does. |
| 3 fragment ≠ page | PASS | Before compaction 7/24 pages straddle a fragment boundary; after it the merged fragment holds 18 pages. Resolution through the binding gives the writer's fold for every page, both states. |
| 4 owner order = `stream_position` order | PASS | After compaction and a reopen, each owner's page walk (cycle, page_seq, lane) equals `local_trajectory_indices_of` over the same scan, as pointer tables, for all 3 owners. |
| 5 page pruning exact only where bounds settle | PASS | 63 cases (horizon v0..v18 × rungs 0/5/9), each equal to `deinterlace_indices` with a non-trivial `DependsClosure`. Page decisions: 495 skipped, 1512 settled, 261 mixed; the dependency check refused 438 lanes inside settled pages, so settling covers the time axis only, never the data axis. |
| 6 three events, three effects | PASS | **Compaction** (v8 → v10, ops classified from Lance's transaction record): address remap only, admitted fold unchanged, 0 behaviour replays. **Landing** (v11 `Append`, thought-git `land` → page writer): bind the new pages and run `ThoughtTables::rebase` once (kept `0b10`), and the live thought then reads the landed slot; 0 existing lane-row addresses moved. **Horizon** v4 → v11: readmission only, 0 store scans, admitted 18 → 74 lanes, equal to the oracle at the new horizon. |

**Disable runs:** 9 guards via `PROBE_DISABLE`, re-run on the final file. Each: exit 101, `test result: FAILED. 5 passed; 1 failed`, the `DISABLE … APPLIED` marker present, and the failure came from the guard's own assertion. `a1_rebind` (old addresses, no rebind), `a2_binding_check`, `a3_through_binding` (fragment = page), `a4_owner_order` (one owner laid descending), `a5_mixed_as_settled` (settle on `kf_min`), `a5_skip_deps_on_settled`, `a6_compaction_as_landing`, `a6_landing_as_compaction`, `a6_horizon_remaps`. `a6_landing_as_compaction` goes red at the effect check, before the stale-thought read is reached.

**Checks:** `cargo clippy -p lance-graph-thought-git --tests --features land,oracle -D warnings` 0; `cargo fmt --check` 0; crate tests all green.

## What this does and does not say for EXO-512

- It shows that a reader can keep logical identity, page-local lanes and masks valid across a compaction that changes global stored order, if resolution goes through a sealed binding and every address is rebound. Within-page and per-owner order survive; global stored order is not claimed, and here it is owner-grouped from the start.
- It does not decide whether global stored order may change; that stays with the operator on EXO-512. Scope: no index (the index-over-W0 arm is not duplicated here), a test-side writer rather than `LanceCycleWriter`, and arm 6's dispatch table is probe-local; arm 6 tests the classification from Lance ops and each effect's result, not a production reader.

OPEN: whether `LanceCycleWriter` should seal page bindings at all (a schema change, D-LNC-5e territory); binding-row cost per page (not measured; here one row per lane); an indexed store; equal-key tie order (separate question).
