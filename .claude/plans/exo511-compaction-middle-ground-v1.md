# EXO-511 middle ground: cycle receipt, read order, compaction above a ceiling

**Date:** 2026-12-02. **Status:** RATIFIED SPEC (v3) / DOCS ONLY. No code changed. Implementation is D-LNC-5e, gated on the probes D-LNC-5d. Linear: decision [EXO-511](https://linear.app/exo-red/issue/EXO-511) (Done), origin [EXO-148](https://linear.app/exo-red/issue/EXO-148). Spec decision [EXO-512](https://linear.app/exo-red/issue/EXO-512); council run [EXO-513](https://linear.app/exo-red/issue/EXO-513). Council: `/coresearch` (5 scouts, 3 co-architects) then `/5plus3` (5 savants, 3 reviewers); exploration map in `.claude/board/entries/2026-12-02-coresearch-exo511-compaction-middle-ground.md`.

## 1. Frozen decisions

- **F1 EXO-511.**
  - ThoughtCommitId ≡ (receipt[cycle], owner, stream_position); DurableRef ≡ `QueryReference::at(version)`.
  - Stable row ids stay off.
  - Read order = write order: no read-time sort and no extra sort key.
  - Merge-on-read overhead is accepted. Compaction runs only above an extreme-overhead ceiling (practical guide: 30–70 % read timing, or about 15× size against the compacted baseline).
  - When it runs: a partial compaction of fragments older than 7 days, through V_cut and `excluded_fragment_ids`, done by the sole writer between cycles.
- **F2 #878** (`b6f904c82`): one cycle = one `commit_cycle` = one WAL append = one DatasetVersion. `scan_sealed` returns stored order and never sorts.
- **F3** No `cleanup_old_versions`. Every version is kept (`.claude/temporal/09-plan.md:191-194`).
- **F4** No second head or version ledger (`crates/lance-graph/src/graph/cycle_sink.rs:372-380`).
- **F5** CLAUDE.md P0: no millisecond results. Report in ns/µs only; a ms result is a STOP.
- **F6** Lance is upstream-authoritative: floats `14.*`, no fork.
- **F7** Falsifiability: every guard needs a can-fire and a can-stay-silent test; every threshold needs an inertness test.
- **F8** Operator, 2026-12-02: "temporal gets the data exactly like it needs for write sparse merge on read".
- **F9** #911/#912: a published manifest is history. No compensating delete and no rollback (`EPIPHANIES-ARCHIVE-2026-09-20.md:5666-5673`).

## 2. Input inventory

Read first-hand at origin/main; line numbers are ±a few.

**`crates/lance-graph-planner/src/persist_sink.rs`**
- `FrameMeta` :214.
- `CommitOutcome` :222-253. `Reconciled{current_head}` is not the cycle's version.
- `CommitError` :258-292: five variants, not `#[non_exhaustive]`. Exhaustive `Display` at :296-322.
- `WalSink` :534 has no maintenance method.
- `recover_and_apply` :677 sorts `(cycle, stream_position)` on the restart path only.
- T0.3 audit comment at :1195-1199.

**`crates/lance-graph/src/graph/cycle_sink.rs`** (`LanceCycleWriter`, the only real implementor, :1047)
- Schema :123-150: `cycle`, `stream_position`, `owner`, `base_version` and `batch_hash` on every row kind.
- Header :42-56: cites lance 9 and lists the `CommitError` variants.
- Zero reopens on the normal path: :61-63, :184, test :1380.
- `head()` = version of the held handle, :467.
- `committed_through` seeded from the durable maximum cycle, :379.
- `find_frame` :591; `sync_clock` :739.
- Append `ds.append(reader, None)` :806. Lance retries and rebases internally (`lance/src/io/commit.rs:93`), so a foreign commit can make it publish at `base + k`.
- NoChange returns head = base, :821-825.
- Fence `fresh && base_version == head`, :862-866.
- `Reconciled{current_head}` :878, :995.
- `Committed{version: self.head()}` "accepted as-is, never corrected", :958-965.
- `timeline()` :1154.

**`crates/lance-graph-supervisor/src/cycle_writer.rs`**
- Loop `while let Some(job) = self.rx.recv().await` at :304. It has no idle point.
- Head advance :325-329; error arm :338-346.
- `WriterStop` is used only inside this file.

**`crates/lance-graph-supervisor/src/cycle_driver.rs`**
- `SealFailure::recovery()` :238-248 has a wildcard fallback to `Regenerate`.

**Other `WalSink` implementations.** 19 `impl WalSink` sites, none touched.

**Lance 14.0.2, as observed in that version.** These are observations, not contract; upstream disclaims row order under compaction (lance issue #3465).
- Append and Rewrite are compatible in the conflict resolver.
- The planner bins only adjacent fragments, and an excluded fragment ends a bin (`optimize.rs:820-825, 950-957`).
- A contiguous group is spliced in place; a non-contiguous group is appended at the end (`lance-table transaction/index_maintenance.rs:795-850`).
- Fragments already at target size are skipped (`optimize.rs:984-990`).
- ReserveFragments is committed only for address-style tasks.
- `Version.timestamp` exists; `checkout_version` costs one manifest read.
- D-LNC-5c measured two cycle-less versions at default options: ReserveFragments and Rewrite.

## 3. Resolution

**R1 — No new column.** EXO-511's cycle id is the existing `cycle` column. `owner` and `stream_position` are already stored on every row (`cycle_sink.rs:130-134`), so all three parts of ThoughtCommitId exist. There is no receipt table, no stored publication version and no cache.

**R2 — Receipt rule: `pub(N) = base_version(N) + 1`, as a derived anchor.**
- `FrameMeta::publication_version(&self) -> DatasetVersion` is a method, never a field. It is the claimed anchor of a cycle that committed under the fence. A maintenance commit between cycles cannot shift it, because it depends only on the cycle's own `base_version`. This corrects the T0.3 prior art, which read `base(N+1)`.
- `receipt_holds(frame, ds) -> bool` checks the anchor from Lance's own data. The transaction of version `base+1` must be an Append, and `checkout(base+1)` must contain cycle N's frame row: one manifest read plus one filtered frame lookup, with no ledger. Only anchors that pass this check are cycle anchors.
- When the check fails (a Topology cycle, see R3), the anchor is wrong. The cycle's real version is the first version whose manifest contains its frame. It is recorded in `WriterStop::Topology { published }` at stop time, and it can be re-derived by a manifest walk.
- **Every version stays a valid `QueryReference::at` horizon** and is never deleted (F3). Only the receipt role is restricted. A maintenance version (R8-classified: Rewrite or ReserveFragments) adds no rows; its projection equals that of the preceding cycle.

**R3 — Detect topology breaks in the sole writer, with no new `CommitError` variant.**
- In `CycleWriter::run`'s `Ok(sealed)` arm, when the outcome is `Committed{version}` and `version != frame.base_version + 1`:
  - reply `Ok(sealed)`, because the seal is durable and `version` is truthful (F9);
  - set `self.head = version`;
  - then stop the writer with a new local `WriterStop::Topology { cycle, expected, published }`.
- Queued jobs behind it get their casts back as `Poisoned`, as in the existing stop path. Unlike the error arm, the triggering job's reply is `Ok`.
- `NoChange` and `Reconciled` are not checked. A Reconciled cycle's anchor is verified with `receipt_holds` when it is read.
- `CommitError`, `SealFailure::recovery()` and every `WalSink` implementation stay unchanged. The pure check `receipt_holds_on_commit(frame, &outcome)` lives in `persist_sink.rs`; reusing it in `cycle_driver` is a follow-up.
- The plain writer path gains only this check.

**R4 — Maintenance is a separate, optional trait.**
- `trait WalMaintain: WalSink { async fn maintain(&mut self, policy: &CompactionPolicy) -> Result<Option<DatasetVersion>, WriteFailed>; }`. Only `LanceCycleWriter` implements it.
- `cycle_writer_with_maintenance<S: WalMaintain>(…, policy)`. Its loop calls `try_recv` first. On `Empty` it calls `maintain` once and adopts `Some(v)` into `self.head` itself (the writer adopts; callers have no duty), then awaits `recv`. The plain `cycle_writer` loop keeps its shape.
- The production wiring uses the maintenance constructor.
- Queued cycles wait while a compaction runs; the bounded channel provides backpressure. How often that happens is a policy expectation (only above the ceiling), not a measurement.
- No timer, no background task, no second handle, no lease, no cron. The rejected alternative is the daily `optimize()` in `.claude/specs/pr-d3a-lance-audit-sink.md:397`.

**R5 — Trigger: `compaction_due(manifest, &CompactionPolicy) -> bool`.**
- A pure function beside `sync_clock`, using integer comparisons over the held manifest only:
  - fragment count against the compacted baseline `ceil(total physical_rows / target_rows_per_fragment)`;
  - bytes against the compacted baseline, when file sizes are available.
- `CompactionPolicy::default()` = EXO-511's guide: fire at ≥ 15× the compacted baseline, `min_age` 7 days. `CompactionPolicy::disabled()` exists for tests and for writers that must never compact.
- No clock and no timing in the trigger. The 30–70 % read-timing guide is a one-off offline calibration of the 15× figure, never a runtime input.

**R6 — V_cut by binary search over manifest timestamps, refusing when in doubt.**
- Runs only inside `maintain` when compaction is due. V_cut = the last version whose timestamp ≤ now − `min_age`.
- Refuses (returns `Ok(None)` and increments a diagnostic refusal counter; the counter is not a version ledger) when:
  - no version is old enough;
  - a probed `checkout_version` fails;
  - the probed timestamps are not monotone. The search only sees the versions it probes, and the timestamps are the writer's wall clock, not a Lance ordering contract.
- `maintain` is a documented exception to the zero-reopen rule for the normal path; the reopen counter counts it.

**R7 — Compact only a contiguous prefix of an unindexed dataset.**
- The old fragments are the fragment ids of `checkout(V_cut)`. They must equal the first k entries of the current manifest's fragment list, in order, and the dataset must have no index. Otherwise `maintain` refuses.
- This keeps read order equal to write order by never giving Lance a set it would reorder. That rests on the 14.0.2 splice observation, so G5 reruns on every lance bump.

**R8 — Compact explicitly; classify the resulting versions, never count them.**
- Call `compact_files(ds, CompactionOptions { excluded_fragment_ids: <every fragment outside the prefix>, defer_index_remap: false, ..default })`.
- Every version in `(pre_head, new_head]` must be Rewrite or ReserveFragments. Any other op → `Err(WriteFailed)` and the writer stops; the compaction itself stays as history (F9).
- Then `sync_clock()`, and return `Some(new_head)`.
- Zero-copy note: the rewritten bytes live beside the kept old versions inside one owner, the dataset's own versioned history. That is not a second owner in the sense of `zero-copy-lens-law.md`.

**R9 — Documentation, all in one commit with this spec.**
- (a) Supersession notes. Each states what it strikes and what survives. See §7.
- (b) The receipt rule, stated once in `.claude/knowledge/seal-vs-temporal-ordering-information.md`.
- (c) Board:
  - the coresearch + council entry, then `entries_index.py --write`;
  - STATUS_BOARD rows D-LNC-5c (Shipped), D-LNC-5d (probes, Queued) and D-LNC-5e (implementation, Queued);
  - INTEGRATION_PLANS prepend;
  - `supersession_index.py` regenerated last.
  - `EPIPHANIES.md` and `AGENT_LOG.md` are frozen and not touched.
- (d) Linear:
  - one `DECISION:` issue in `P-EXO-11` for the receipt-rule correction and the maintenance shape;
  - one `A2A:` issue in `P-EXO-10` for the council run.

The implementation PR (D-LNC-5e) carries R2–R8, plus:
- the re-cited lance 14 header (`cycle_sink.rs:42-56`);
- fixes to the stale enumerations (`persist_sink.rs:438-444`, `cycle_driver.rs:188-195,430-432`);
- the LATEST_STATE contract inventory.

**R10 — Probes P1–P6 gate the implementation PR, and P4 runs first.**

## 4. Non-goals

- Stable row ids (F1).
- Cleanup or retention (F3).
- A read-time sort or sort key (F1, F8).
- `Option` in `temporal.rs`. There is no caller: a cycle whose anchor fails `receipt_holds` is detected and recorded, not hidden.
- A background optimizer, timer, cron, second handle, lease or lock.
- An index policy; R7 refuses indexed datasets.
- Lance 15.
- Changes to `temporal.rs`, `chain_replay.rs`, `CommitError` or `cycle_driver` (follow-up only).

## 5. Pre-registered gates (implementation PR)

- **G1 (P4, first).** Count the versions per compaction and record their ops across {default, `defer_index_remap=false`} × {no index, scalar index}. The scalar-index arm is measurement only, since R7 refuses it in production. The earlier measurement at default options was 2. No count is asserted. Silence twin: with nothing to compact, 0 versions.
- **G2 (P1).** `publication_version()` equals the version the append returned, and `receipt_holds` is true, for every cycle. That includes the cycle sealed right after a compaction. Disabling it (switching to the `base(N+1)` rule) goes red at exactly that cycle.
- **G3 (R3).**
  - Can-fire: a foreign append between the fence and the append → `WriterStop::Topology` with `published = base + k`; the sealed reply is `Ok`; queued casts come back `Poisoned`; for that cycle, `publication_version()` ≠ `published` and `receipt_holds` is false (red against today's code: pins the R2 defect).
  - Can-stay-silent: over ≥ 1000 normal cycles and over a compaction-then-seal sequence it did not trip. That is evidence, not proof.
- **G4 (P2).**
  - Run maintain, adopt the new head, and the next seal is `Committed`.
  - Disable (skip the adoption) → `Fenced`.
  - Compaction through a foreign handle → Topology fires; never a silent `Committed` with the wrong base.
  - The stall of the next seal is reported only through `report_io`. A STOP there is an open operator point (§6), not a number.
- **G5 (P3, rerun on every lance `14.*` bump).**
  - The prefix arm keeps scan order AND manifest positions: the merged group sits at index 0, and the young suffix keeps its relative order.
  - The non-contiguous arm shows a move (can-fire).
  - R7 refuses non-contiguous input and an indexed dataset (can-fire), and admits a no-index prefix (silence twin).
- **G6 (P5).** `compaction_due`:
  - fires on 200 × 4-row fragments;
  - stays silent on 200 fragments at or above target and on a freshly compacted dataset;
  - fragment-ratio inertness in both directions;
  - bytes-ratio inertness in both directions;
  - `CompactionPolicy::disabled()` never fires;
  - `min_age` inertness: raised past the oldest version it refuses, lowered it admits.
- **G7 (R6).** Non-monotone probed timestamps → refusal (can-fire). Monotone → V_cut found (silent). A missing version → refusal.
- **G8 (R8).** An injected non-Rewrite op in `(pre_head, new_head]` → Err (can-fire). A normal compaction → Ok (silent).
- **G9 (P6).**
  - A reopened writer never reuses a cycle ≤ the durable maximum.
  - A different batch for an old cycle → `HashConflict`.
  - A true replay → `Reconciled`.
- **G10.**
  - Compacting twice: the second run removes 0 fragments and adds 0 versions.
  - `recover_and_apply` gives the same result before and after compaction.
  - `QueryReference::at(pub(N))` and `at(maintenance_version)` give the same projection before and after compaction as the preceding cycle's projection. Compared by folded counts and sums over the lanes, never by decoding rows.
- **G11.** clippy `-D warnings` and fmt on the touched crates; all existing tests green; timings only through `report_io` (STOP ≥ 1000 µs).

## 6. Open for the operator

**CLOSED 2026-12-02 (operator): option (b).** The CLAUDE.md cold-cost exception now covers maintenance. Compaction, the V_cut reads and the next seal's stall are reported in µs and labelled "reported, not gates". The seal path outside a maintenance run stays under the no-ms rule. In G4, the stall is therefore reported, not gated. The text below is kept as the record of the choice.


**Stall unit (from the firewall review).** A compaction inside the writer loop very likely takes more than 1000 µs, which `report_io` would STOP on. Two options:
- (a) pre-register a µs ceiling for `maintain` together with the next seal's stall; or
- (b) extend CLAUDE.md's "cold, out-of-fold … reported, not gates" exception to maintenance through a `DECISION:` in `P-EXO-11`.

Today that exception covers only egglog and the MORK oracle, so (b) needs the operator. Until then the probes report counts, and any STOP is recorded as a STOP.

## 7. Supersession notes (what each strikes, what survives)

| target | strikes | survives |
|---|---|---|
| `entries/2026-08-19-e-replay-is-canonical-compaction-is-economics-1.md` | the 2026-11-28 note "there is no compaction … never done", and the F-NOCOMPACT default-operating framing | "compaction is only storage economics, never semantic repair or a prerequisite for cognition"; tombstoned state stays historically addressable; historical visibility is a QueryReference projection; sealed versions stay as written; replay works from any version. "Physical iteration order must not define semantic replay order" is narrowed: the stored write order is the canonical coordinate, `recover_and_apply`'s `(cycle, stream_position)` sort stays the restart oracle, and compaction is admitted only when it preserves order (R7) |
| `knowledge/split-tunnel-sparse-append-resident-fold.md` rule 3 | "never compact" | "never update in place" (a Rewrite is a new version); write = sparse append, read = resident fold |
| `plans/lance-convergence-staged-migration-v1.md` (:98, :105, :184), `plans/wal-shootout-v1.md` (:79, :104), `plans/d-holo-h14c-thought-first-v1.md` (:274) | nothing. Re-read at the cited lines: each describes the state at the time it was written ("no compaction calls"), a probe fixture, or a compaction falsifier. None is a ruling against compaction, so no note was added | all |

## 8. Change ledger

**v1 → v2 (5 savants)**
- R3 no longer adds a `CommitError` variant and no longer returns Err after a durable write. Reasons: exhaustive `Display`, the `recovery()` wildcard would have classified it as Regenerate, and it contradicts `cycle_sink.rs:959-961` and F9. It is now `WriterStop::Topology` with an `Ok` reply.
- R4: the writer loop had no idle point, so the maintenance path calls `try_recv` first.
- R2 is restricted to Committed cycles.
- R6 refuses on non-monotone timestamps or a missing version.
- R7 refuses indexed datasets.
- G1 no longer predicts the version count; D-LNC-5c measured 2.
- `min_age` gets an inertness test.

**v2 → v3 (3 reviewers)**
- Overclaim BLOCK on R2 and §4: an append can publish at `base + k`. The anchor is now derived *and* checkable (`receipt_holds`), the Topology version is recorded in `WriterStop`, "orphan impossible" is removed, and G3 pins the defect.
- Lance facts are tagged as 14.0.2 observations; G5 reruns on every bump.
- R6 is scoped to probed versions.
- R4 wording: the plain path gains only the R3 check.
- The `CompactionPolicy` default fires at EXO-511's 15× (dilution review: a disabled default would quietly collapse EXO-511).
- Every version stays a valid horizon (G10).
- Supersession notes name what they strike and what survives (§7).
- Firewall review: the stall unit is open (§6); same-commit hygiene; Linear DECISION and A2A issues; EPIPHANIES and AGENT_LOG untouched; zero-copy note; G5, G6 and G1 twins.
