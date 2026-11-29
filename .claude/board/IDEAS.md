# Ideas Log — Open + Implemented + Integration (triple-entry, append-only)

> **Append-only ledger** for every architectural idea, speculative
> design, "what if we tried X" moment. Ideas accumulate here
> whether or not they're ready to ship. When one gets implemented,
> it moves from Open → Implemented → Integration (a row linking
> the idea to the plan entry that scheduled it + the PR that
> shipped it).
>
> **Purpose:** a speculation has nowhere else to live until it's
> scoped into a plan. This file is the speculation surface. Ideas
> die or graduate here; nothing is lost.

---

## Triple-entry discipline

Every idea moves through three ledger sections in this file:

1. **Open Ideas** — speculative; captured when proposed.
2. **Implemented Ideas** — idea became real; row appended with PR
   anchor + integration-plan D-id reference.
3. **Integration Plan Update Log** — the paired "what the plan
   changed when this idea landed" row, citing the specific
   `INTEGRATION_PLANS.md` version bump or `STATUS_BOARD.md` row
   flip triggered by the idea.

The row in Open is NEVER moved; its Status flips. The Implemented
row is a NEW append that cites the Open anchor. The Integration
row is a THIRD append that cites both.

This is **triple-entry bookkeeping** — three sections, same idea,
cross-linked. The cost is a bit more writing; the benefit is that
every shipped idea has an audit trail from speculation → code →
plan consequence.

---

## Rejected / Deferred

Ideas that don't graduate go into a fourth section:

4. **Rejected / Deferred Ideas** — with `**Rationale:**` and cross-
   ref to the original Open entry. The Open row's Status flips to
   `Rejected YYYY-MM-DD` or `Deferred to <when>`.

Deferred ideas can later reactivate — append a new Open entry
citing the Deferred one; Deferred row's Status flips to `Reactivated
YYYY-MM-DD <new-entry>`.

---

## Governance

- **Append-only.** Never delete a row.
- **Mutable fields:** `**Status:**` line, `**Rationale:**` line (if
  added later with more context).
- **`permissions.ask` on Edit** (same rule as other bookkeeping
  files). Write for appends stays unprompted.

## Cross-references

- `EPIPHANIES.md` — if an idea came from an epiphany, both entries
  cross-reference each other.
- `INTEGRATION_PLANS.md` — the plan version that incorporated the
  idea.
- `STATUS_BOARD.md` — the D-id status row that reflects the idea's
  shipping status.
- `PR_ARC_INVENTORY.md` — the PR that landed the code.
- `ISSUES.md` — if implementing an idea surfaced a bug, both rows
  link.

---

## Kanban Format (priority + scope on every entry)

Every idea carries:
- **Priority** — `P0` must-ship-this-phase / `P1` next-phase / `P2`
  eventual / `P3` speculative.
- **Scope** — which agent / deliverable / domain: `@<agent-name>`,
  `D<N>` (plan D-id), `domain:<grammar|codec|arigraph|infra|...>`.

Ticket tag on each entry: `[P2 @family-codec-smith D7 domain:grammar]`.
Agents filter by `@`-mention or domain to see what's theirs.

## Open Ideas

## 2026-11-28 — Deliberate rebase: replay thought A over thought B before a squash

`[P2 domain:thought-git D-TGB-7]`

The autonomous rebase (`ThoughtTables::rebase`, #2232) replays surviving thoughts onto the advanced W0. The same contract allows a deliberate one: replay A against B's view, in memory, to see what A becomes when B is provisionally accepted, then squash, keep or discard. A over B need not equal B over A; the difference exposes a dependency between the two hypotheses before a synthesis is committed (MedCare: test what one hypothesis becomes under another). Keep it resident, Git semantics and DR64/CE64 addressing unchanged. **Next probe:** two thoughts whose behaviours read each other's slots; show A-over-B and B-over-A differ on one row and agree on a row neither reads. **Kill:** a base other than W0 cannot be lent without a copy (then it waits on a view type). Not in the D-TGB-7 migration scope.

**Fruit:** High-signal
**Status:** Implemented 2026-11-29 (lab, #2237): `ThoughtTables::rebase_onto` (`spaces/branch.rs`). Probe green: `a_over_b_and_b_over_a_differ` differs on row 1 only. Kill did not fire: B (thought or main) is read through `checkout`, no copy; A′ is written through the existing `write`.

## 2026-11-22 — Train D-EPI-COT C3c on "the ablation discriminated", read from the ledger's sensitivity

`[P1 domain:epistemic D-EPI-COT C3c]`

C3c's learned ordering trains on a label that the entry itself says should change to "the ablation discriminated" (`entries/2026-10-28-d-epi-cot-c3c-learn.md`; `d-nsl-w0-w1` repeats it). The signal already exists: `DerivationLedger::sensitivity` (`crates/lance-graph-planner/src/nars/support.rs:571`) returns how much a statement's truth moves under an ablation. **Next probe:** relabel from `sensitivity`, retrain, and show the ordering changes on at least one fixture where the old label and the new one disagree. **Kill:** the two labels never disagree on any fixture (then the change is cosmetic). Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (N21).

**Fruit:** Low-hanging
**Status:** Open.

## 2026-11-03 — k-of-n on the shipped carry words: does the Abakus register model hold on a WHERE threshold?

`[P1 @falsifier-designer domain:mask-algebra D-DRAM-3 D-DRAM-P3-5]`

Working model: repeated bit-plane folding with `half_add_mask` and `full_add_mask` is a register-contract ALU fold at CPU speed. Each `u64` word is one significance column across 64 lanes, and the carry moves one column up in the same lane. ndarray's cost gate shows this beats per-lane adds on dense masks and ties on random masks, but nothing measures a k-of-n WHERE threshold. **Next probe (P3-5):** a k-of-n threshold over n masks (n = 3, 8, 32; k = 1, n/2, n) built from the two shipped words only, against native AND/OR/popcount, on dense, sparse-one-lane and random masks, with an exact scalar oracle; report ns per 64-lane word. **Kill:** the carry-word threshold is slower than native on dense masks, or disagrees with the oracle anywhere. Twin (silence): k = 1 and k = n must equal OR and AND exactly. No public type, no new opcode (#1949 §7). See `entries/2026-11-03-d-dram-p3-consolidated.md` and ndarray #402.

**Fruit:** High-signal
**Status:** KILLED 2026-11-03 (#1954; regraded 2026-11-22: the row stayed listed as open because "Measured" is not terminal). Measured 2026-11-03: kill fired. The carry words are 1.7–4.0× slower than facade `U8x64` byte counters in every cell; the oracle and twins hold. See `entries/2026-11-03-d-dram-p3-5-kofn.md`.

## 2026-10-31 — Independent support is a mask question: does one source root's edges still cover the answer?

`[P1 @falsifier-designer domain:provenance D-STAUNEN X6a D-DT64-7]`

`xlog-relcomp-probe` `tests/provenance.rs` computes independent support as the
minimal-environment label over source roots (ATMS / PosBool; #1896). Its oracle
enumerates simple paths, which is traversal; graph work is mask selection
(D-DT64-7 D9'). **Next probe (P-X6A-MASK):** for each source root, AND the
edge register with that root's edge mask, run the closure on the result, and
test the answer bit. A root (or a set of roots) is a support exactly when its
masked closure still holds the answer, so the minimal supports come from
masks, never from walks. Fixture: the diamond with A and B as in the current
test, plus a cycle 2→3→2 reported by B; the cycle must not change the result.
Twin: a bypass 1→5→4 reported by C gives two disjoint supports. **Kill:** the
mask computation and the path oracle disagree on any of these, or the cycle
changes the minimal supports. Disable: drop the minimality filter.
(`entries/2026-10-31-coresearch-d-staunen-arc.md` rows 1/1b.)

**Fruit:** Low-hanging
**Status:** Open.

## 2026-10-31 — The probe's support masks against `DerivationLedger::pooled`

`[P1 @bridge-architect domain:provenance D-STAUNEN X6a D-EPI-COT]`

Root-disjoint support already exists in production as `DerivationLedger`
(`lance-graph-planner/src/nars/support.rs:308-323`, D-EPI-COT C1/C2). **Next
probe (P-X6A-LEDGER):** `xlog-relcomp-probe` exports a plain-text fixture (the
source roots and the edge mask each reported); a planner dev test replays it
into the ledger. `pooled` must agree with the probe's mask-computed supports
on {A}/{A,B} and on disjoint {A},{B}. On {A,B},{B,C},{A,C} they differ by
design: three minimal supports, `pooled` selects 1. The test pins that. The
probe crate does not depend on the planner (arrow 60 vs 58; path vs git
ndarray). **Kill:** `pooled` and the probe disagree on a case they are meant to
share. This decides whether X6a is already met by existing code.

**Fruit:** High-signal
**Status:** SUPERSEDED 2026-11-22 (merged into "Independent support is a mask question", same fixture): run P-X6A-LEDGER in the same test as P-X6A-MASK so the mask supports, `DerivationLedger::pooled` and the path oracle are compared on one fixture. Was: Open.

## 2026-10-31 — Recursion never emits a count

`[P2 @falsifier-designer domain:xlog D-STAUNEN X2]`

**P-REC-NO-COUNT:** no function returns a derivation multiplicity for a
recursive fact (all-tree N[X] is infinite under recursion, arXiv 2202.10766
§3.2); twin: the acyclic count is admitted. **Kill:** an API yields a count for
a recursive fact. (A trace-versus-label probe proposed alongside it was dropped:
`recursive::trace` rebuilds a node path and is not the traceroute, DR256
capstone §C.5; D-DT64-7 F8.)

**Fruit:** Low-hanging
**Status:** Open.

## 2026-10-31 — `ref/call` edges for the Kythe bridge, from a source of call facts

`[P3 @systems-scout domain:codegraph D-REASONING-CODEGRAPH-0]`

`sag-ra-probe` (#1894) emits `ref` only. A reference is not a call, and calls
are not inferred from references. **Next probe (P-KYTHE-CALL):** one function
that both calls `f()` and takes `&f` must give exactly 1 `ref/call` and 1
`ref`; a pure address-of gives 0 `ref/call`. It starts red. Needs a call-fact
source; Charon is not installed here.
**Amended 2026-11-22:** a call-fact source now exists. ruff_charon reads Charon LLBC
into a Codegraph store with a `FunDeclId` per row (ruff #129–#135), and
D-CODEGRAPH-RECON-1 ran over real Charon stores (#2000). What remains is mapping
Charon call rows to Kythe `ref/call` edges under the /xrefs parity check.

**Fruit:** Heavy
**Status:** Open.
## 2026-10-26 — The D-NAM-2 TFLite int8 leaf now has its arithmetic below it: ndarray #375 + codec8 phase (f)

`[P1 @truth-architect domain:onnx-tflite D-NAM-2 D-NAM-4 D-NAM-PZL]`

**Status:** OPEN — connection only; nothing built in lance-graph.
**Fruit:** High-signal

**What D-NAM-2 requires** (`d-nam-2-onnx-tflite-leaf-dto-v1.md:12`): treat TFLite affine `real = scale·(q − zero_point)` as its own contract, not Palette256. Preserve zero points, per-channel scales, accumulator width, rounding, bias, saturation and activation range, and keep "exact quantized interpretation" separate from "calibrated approximation". STATUS_BOARD:9 calls it SPEC / PROPOSED, with an independent oracle as a prerequisite.

**What landed in ndarray on 2026-10-24:**
- #375 (`84addbd8`): TFLite/gemmlowp fixed-point requantization, bit-exact. It includes `quantize_multiplier`, `multiply_by_quantized_multiplier_*`, `rounding_divide_by_pot_i32`, `srdhm_*` and `requantize_i32_to_i8`, with per-lane AVX methods. That covers the "exact quantized interpretation" arm.
- #370 codec8 (plan `quantized-codec8-v2.md`, ratified by a 5+3 council): 8-bit code spaces and certified tanh tables. Its line 39 rules that `lance-graph-tflite` and `lance-graph-onnx` are `pub use` facades, and phase (f), line 171, is "facade PRs in lance-graph".

**The connection:** the leaf D-NAM-2 specifies and the facade codec8 schedules are the same lance-graph PR. It would be a `lance-graph-tflite` crate (none exists yet) that re-exports #375 and codec8, as `lance-graph-onnx` already re-exports `vstanh` / `vsexp`. That satisfies D-NAM-2 point 4 without a second implementation.

**Tension to settle first.** D-NAM PZL-1 (`d-nam-palette-native-lut-capstone-v1.md:69`) says "no new codec" for its single-LUT example. codec8's certified tanh tables are a code space. Before any facade PR, one owner decides whether PZL-1's LUT is a codec8 table (adopt) or a separate offline example (keep both, documented as different contracts). Otherwise there will be two 256-entry tanh tables with two owners. Also, D-NAM-2 says TFLite int8 TANH "is not a free f32 alias". The codec8 tanh table is exactly that non-free arm and must not be wired as an alias.

**First gate if authorized:** a golden test that feeds ndarray's #375 golden vectors through the facade path unchanged (re-export, not re-implementation). Add a disable-run: replacing one `pub use` with a hand copy must fail a symbol-identity check.

## 2026-10-25 — Virtual associative folds + comma syndromes + emergency Thought-Git Pickaxe (brainstorm cluster)

`[P3 @truth-architect @thought-struct-scribe domain:thought-git domain:memory]`

**Status:** OPEN / SPECULATIVE / no D-id or implementation authorization. **Scratchpad:** [six independent hypotheses and falsifiers](../ideas/2026-10-25-virtual-associative-fold-syndrome-scratchpad.md).

**Operator idea:** virtual 64K x 64K outer BIND, optional factorized read-only BUNDLE, Morton 16K/64K/256K refinement with coprime phase, per-cycle immutable impression with grandfather/father/son fade on *read influence*, ECC-like diagnostic syndrome, and only-on-surprise Thought-Git Pickaxe/proof-replay. A possible autocomplete-like semantic priming effect is a separate, unproven downstream experiment. The "billions of thoughts / millions of outcomes / seconds" phrasing was figurative, not a benchmark.

**Existing authority / non-overlap:** this extends the *questions* around the October 23 idea "A certificate replaces the deltas" below, not its persistence design. #1605 Pickaxe, #1674/#1684 receipt integrity, #1739 protected squash readers, #1693 proof capsule; OGAR D-CASCADE and #674 D-MTS-5 comma probe. The #790 **no persisted Markov/VSA bundle** single-owner ruling stays binding. No new DR identity, backprop engine, production certificate, materialized Cartesian grid, P64 or cognitive-shader-driver rewire.

**First gate if authorized:** small dense scalar oracle for virtual BIND and signed cancellation; phase/no-phase/other-coprime/random ablations; error localization with independently designed parity checks; replay after version change and protected-reader refusal; held-out priming only last. Kill as soon as factorization, source scope, protected history or exactness fails.

(Prepend new ideas here with today's date. Format:)

## 2026-10-23 — A certificate replaces the deltas: lane 0 keeps the delta, a receipt or seal, and in time a proof reference — never the operations

`[P1 @thought-struct-scribe @truth-architect domain:thought-git D-TGA-5 D-TGB-4 D-TGB-7 D-DRMC D-CGW-4]`

Operator direction (provenance): lane 0 is main, 1..63 are thoughts, and each
lane may run on the order of 10^6 operations. Written with session 01G22yT6's
mapping (EXO-50, 2026-10-23).

**Storage arithmetic, not a measurement.** 64 lanes × 10^6 operations is
6.4·10^7 deltas per cycle: 1–2 GB at 16–32 bytes each, or 33 GB at 512-byte
rows. A few cycles a minute reaches terabytes within hours. A receipt per
landed thought is about 64 × ~100 bytes per cycle. So deltas stay in RAM and
die at squash; only the squashed delta, receipts and seals reach disk.

**What exists.**
- **D-TGB-4** (#1674, EXO-58 done) replaces history with a receipt. It
  proves only the replay half, not admissibility.
- **egglog** checks a proof for every admissible solution.
- **DR64** refuses every recipe with `NoCertifiedCompiler`. That is the
  certified-compiler-boundary row below, and its scope is the operator's call.
- **The joint replay** (proof + receipt + lane read) is the 2026-10-23 IDEAS
  row below.
- **The causal verdict** is computed (`pearl.rs:259`) but promotes nothing
  (ISS-D-CGW-4-PROMOTION-GATE).

**The rungs.**
1. **The gate:** squash every chain of origin into the most-updated lane,
   refusing on contradiction or divergence, with blame kept over lanes.
   MEASURED in `entries/2026-10-23-d-tga-5-squash-gate-preregistration.md`:
   landing the squash equals landing the finals, and the delta stays N
   cells while the history grows k·N. Update count is activity, not
   insight, so the target choice is only a tie-free rule. Correctness comes
   from the gate.
2. **The determinism falsifier** (01G22yT6). The receipt replaces the
   history only if every lane is deterministic given its seeds. Inject one
   nondeterministic read (an outside read, thread timing) into the D-TGB-4
   replay test. The replay must refuse, not reproduce different writes
   silently.
3. **Promotion at squash time.** CE64 bits 59..63 advance (correlation →
   causality, MUL-calibrated rather than overconfident) only when the
   squash is contradiction-free and blame shows independent lanes
   (EXO-138's stamp condition).
4. **Compiled thought.** An egglog / eggcc certificate replaces the order
   list. Lane 0 then stores the delta plus a seal that points at the
   certificate, and a certified thought is reusable by reference.

**Outside grounding: the accumulation as a large Markov chain** (operator,
2026-10-23). Source: Bittracher & Schütte, "A probabilistic algorithm for
aggregating vastly undersampled large Markov chains", *Physica D* 416
(2021) 132799,
https://publications.imp.fu-berlin.de/2614/1/1-s2.0-S016727891930764X-main.pdf.
The grades are per claim.

- **[G] within the paper's assumptions (Def. 2.1, Lemma 2.3).**
  - *Lumpable*: the probability of moving into an aggregate depends only on
    the starting state's aggregate.
  - *Deflatable*: within an aggregate, the end state is drawn independently
    of where the chain came from.
  - A chain that is both is *aggregatable*. Its N×N matrix then has exactly
    R distinct columns, so it has rank R, and it equals
    `P = Π · P̂ · Λ`.
- **[G] (Alg. 3.1, Eq. 18).**
  - Sample J columns, take an SVD and read the aggregates off the sign
    pattern of the leading R left singular vectors (spectral clustering,
    PCCA+ or SEBA).
  - J depends only on R and the confidence p, never on N. With equal-sized
    aggregates, recomputed here: R = 8 needs J = 51 for p = 0.99, R = 10
    needs J = 66, and R = 16 needs J = 115.
- **[G] (Prop. 3.9, Thm. 2.10).**
  - The reduced matrix is recovered from the sampled columns alone:
    `P̂ = Λ · P_K · Λᵀ_K · K⁻¹`.
  - For an ε-almost aggregatable P, the L1 error is ≤ 4ε, also independent
    of N.
- **[H] mapping to thought-git.**
  - The 64 × 10^6 operations are the trajectory of one large chain over
    cell states. Each lane's run is an expensive sample from its starting
    state.
  - A knowledge-preserving squash is an aggregation. Lane 0 would store the
    partition Ω, the R×R matrix P̂ and the in-aggregate distributions π: the
    certificate is P̂, not the operations.
  - With the 63 thought lanes as J = 63 column samples, recomputed with
    Eq. 18: R ≤ 10 aggregates are recovered with p ≥ 0.987, R = 12 with
    0.951, and R = 16 with only 0.758.
  - The 4ε bound gives the squash gate a quantitative tolerance where it now
    has a yes/no refusal.
- **[H] where the mapping can break.** Each item is a falsifier, not an
  assumption.
  1. The paper's chain is time-homogeneous. Thought lanes are not, and the
     aggregated process is in general non-homogeneous (paper §2).
  2. Lanes are chosen thoughts, not uniform independent column draws, so
     Eq. 18's p does not hold for them as written.
  3. Deflatability is a strong extra condition, and nothing yet says
     thought transitions satisfy it.
  4. SVD / PCCA+ is a floating-point clustering step. It belongs only on the
     cold, out-of-fold path (CLAUDE.md, the no-ms scoped exception), never
     per query.
- **Ties.** This is the stochastic form of EXO-132's lumpability, the
  distinction GPT /08 asked for: almost-lumpability in L1, not deterministic
  congruence.
- ⊘ **Superseded 2026-10-23 (same day).** DECISION (operator): the substrate
  is not probabilistic; a probabilistic model is a counterfactual that the
  egglog/eggcc compiler must certify. The certificate is a checked proof, not
  P̂, and the 64 × 10^6 folds are compilation material, not samples. The block
  above is kept as the record of a withdrawn framing; see
  `entries/2026-10-23-coresearch-thought-git-markov.md` § Correction.

**Next probe:** rung 2, which is cheapest and guards the whole storage
argument. **Kill:** a lane that is deterministic given its seeds cannot be
defined for the planned writers (outside reads are essential). In that case
receipts cannot replace deltas, and the arithmetic above stands against the
design.

**Fruit:** High-signal
**Overlap (2026-11-22):** the replay half of this row and "One replay that checks proof, receipt and commit witness together" are one witness; build the replay test once and let it serve both.
**Status:** Open.
## 2026-10-23 — Lumpability as the closure check: a palette composes under an operation only if its cells are lumpable for it, and purity measures that

`[P2 @palette-engineer @truth-architect domain:codec/palette]`

**Status:** Open
**Priority:** P2
**Scope:** @palette-engineer domain:codec
**Fruit:** High-signal

Named from crumb trail T-CLOSURE (`BREADCRUMBS.md`, Linear EXO-132; crumbs BC-1..4 and BC-2026-10-23-14 here, BC-5/-6 from #1730) after EXO-129 (#1731). A one-byte palette state can be composed by a 256×256 table, learned or derived, only if the cell determines the next cell under the operation. That is lumpability of the partition in the Markov-chain sense. **Purity**, the share of observed transitions that equal their cell's modal result, is a data-only observable for it. Measured so far: purity 1.0 → the exact law composes at every k (XOR-group world); purity ≈ 0.47 → no table reaches 0.03 at k = 2 (P-S2 worlds). The rank evidence is thin (three distinct points). Scope (from #1730's NULL/K3 crumb): closure decides correctness, not cost. The candidate use is a plan-time `closed(carrier, op)` check that decides lookup vs snap vs refit before a composition is compiled into a LUT.

**Next probe (not run):** on real Moore/DR pair data with labels, measure purity per operation and test whether a bar (for example P ≥ 0.99) separates compositions that hold at k = 2..64 from those that do not. Distribution-dependent, so it needs real data (GOLDSTAUB G-2026-10-23-1).
**Kill:** a cell partition with purity ≥ 0.99 whose k = 2 composition still falls below 0.90, or one with purity < 0.9 that composes at ≥ 0.90.

Cross-ref: TORQUE T-2026-10-23-1 (KILLED), #1726, #1731, EXO-129, EXO-132.

**Scope sharpened 2026-10-23 (EXO-50, from three sessions; all HYPOTHESIS):**
- Purity tests *deterministic* lumpability (the next cell is independent of the representative). Purity below 1 refutes a single-valued table, not *strong* lumpability of a stochastic map (equal block mass from every representative); a sample cannot certify either (GPT:gpt-ada-01). A real-data gate has to say which of the two it tests.
- The condition is that the map into the carrier commutes with the operation and with the final measure, not only that the carrier is closed. BC-4 (Distinct closed under join, Bag wrong) and BC-5 ({T,F} closed, NULL has no image) are closed carriers that fail (session_019fbZ92, #1732).
- Crumb 2 is an instance through the support map N → B, lumpable for ∨/∧ and not for counting, so it should fail exactly where BC-4 fails. Crumb 3 is the identity quotient and cannot discriminate (session_01VncKoy).

## 2026-10-23 — One replay that checks proof, receipt and commit witness together

`[P1 @thought-struct-scribe @truth-architect domain:thought-git D-TGB-7 D-RFT-5 D-DRMC]`

Three artifacts now exist separately (GPT /05 on EXO-50): the Math Foundry
`ReplayCapsule` / DRMC `RecipeCertificate` (a checkable derivation, #1696,
#1708), the D-TGB-4 receipt (#1674) and the `CommitWitness` (#1684). If
`Receipt.program` carried the capsule's program fingerprint, one replay could
check all three: the derivation is certified, the replay equals the original
run, and the landed version contains the thought. **Next probe:** a lab test
in `thought-git-probe` that lands a certified recipe and replays it, with
three disables (wrong fingerprint, stale receipt, missing witness), each
refusing with its own error. **Kill:** the capsule fingerprint cannot be made
stable across a replay without depending on the commit itself. D-RFT-5 is on
hold until the D-RFT ID table is adopted, so this stays lab-only.

**Correction (2026-10-23, operator):** the "commit witness" here is the CE64
lane dimension, not the probe's `CommitWitness` struct: NodeGuids are
identical across lanes, so a vertical read of the thought's NodeGuids shows
which lanes wrote them. The probe's third disable becomes "the vertical read
shows a lane other than the thought's own and lane 0".

**Fruit:** High-signal
**Overlap (2026-11-22):** the replay half of this row and "A certificate replaces the deltas" are one witness; build the replay test once and let it serve both.
**Status:** Open.

## 2026-10-23 — OGAR #357's first kill test (TLAC-P01) is now buildable from real guards

`[P1 @layer-boundary-warden @falsifier-auditor domain:iam D-CMR-3 D-TLAC]`

The test: one `A & !B & C` shape, compiled from IAM, HubSPO and Rubicon
guards, must not conflate class, universe, tenant, generation or authority.
In October all three sources gained real code: OGAR `GroupRolePolicy` (#355),
`SubjectRoles` (#356), D-IAM-3 (#358), and lance-graph's DR256 IAM register
(#1666) plus the shared Kleene model (#1668, #1682, #1687). 0 hits for
`TLAC` in lance-graph crates on main `8f610a85`. **Next probe:** route the
three guards through the contract set algebra (needs D-CMR-3 for the Quack
side, or start with the two that already decide through `set_rules`) and
assert that equal normalized shapes keep distinct bindings. **Kill:** two of
the three guards cannot be expressed in one normalized shape at all.

**Fruit:** High-signal
**Status:** Open.

## 2026-10-23 — The MeTTa four-binding case can run against the D-MPS-9 oracle

`[P2 @falsifier-auditor domain:mork D-MTP-1 D-MPS-9]`

#1498 asked for a probe of the four-result nondeterministic binding; none
exists (no hit for it in `crates/`). #1690 added a general MORK `query_multi`
oracle (D-MPS-9, MEASURED). **Next probe:** one test comparing the four
bindings, by fold, against that oracle. **Kill:** the oracle returns a
deduplicated set where MeTTa returns a bag.

**Fruit:** Low-hanging
**Status:** Open.

## 2026-10-23 — A certified-compiler boundary for DR64: typed relational statements, egglog laws with checked proofs, a lowering check

`[P2 domain:dr-math D-DRMC]`

After X15, `dr-math-binding-probe` admits a recipe only through an opaque `RecipeCertificate` that a certified compiler issues; none exists, so every admission ends in `NoCertifiedCompiler` (`entries/2026-10-22-coresearch-drmc-stack.md` § Applied, #1703). The boundary needs three parts: a typed relational statement language over ClassView domains, egglog laws over it whose proofs a checker independent of the producer re-checks, and a check that the lowering preserves the statement. First law: associativity of Boolean relation composition, already measured as a probe (D-DRMC-5, #1707: 14 orders, one relation). Kill: the statement language cannot type the composition D-DRMC-5 already runs. Scope question for the operator: how far the boundary goes (LEDGER-REVISION-2026-10-23e Q2).
**Amended 2026-10-23 (D-ONNX-RELALG-CAP S0):** "none exists" is scoped too broadly. The single-operand `admit_recipe` path still ends in `NoCertifiedCompiler` (`recipe.rs`). `relcomp::certify_reassociation` (#1707) IS an issuer: it covers associativity of Boolean-Distinct relation composition, egglog-proved, digest-bound (correction #1738), and its certificates re-execute on fresh frames (#1740). Still missing: an independent proof checker; any second law; the multi-binding catalogue; any production path. The egglog dependency floats on `branch = "main"`, and no certificate field names the prover revision.
**Fruit:** Heavy
**Status:** Open — amended 2026-10-23 (D-ONNX-RELALG-CAP S0): "none exists" is stale for one law. `relcomp::certify_reassociation` issues a `RecipeCertificate` for associativity of Boolean-Distinct composition over a DR64 chain (#1707), and L1 executed such certificates on fresh frames (#1740, `entries/2026-10-23-drmc-l1-x8-fresh-frame-result.md`). The single-operand recipe path still ends in `NoCertifiedCompiler`. Still open: a checker independent of egglog (none exists; egglog checks its own proof internally), a law token that selects rewrites, laws beyond associativity, rebinding beyond the same shape, and the typed statement language.

## 2026-10-23 — The five unrun D-DRMC probes: X6, X7, X8, X16, X18

`[P1 domain:dr-math D-DRMC]`

Pre-registered in `entries/2026-10-22-coresearch-drmc-stack.md`, none run. X6: `validity: None` must refuse or report `Unattested`, never silently mean all-known. X7: a compile-fail test that no `PopulationReport` → premise conversion exists. X8: two certified bindings for one key (today the first falls back). X16: a law found on class 1 must not reach class 22 (2 counterexamples) unchecked. X18: a census may veto ACT-R eligibility, never qualify it. Each is one falsifier on an existing crate; X6, X7 and X18 are the cheapest.
**Amended 2026-10-23 (D-ONNX-RELALG-CAP S0):** one half of X8 has run. #1740 (`c42140b7`, `dr-math-binding-probe/tests/x8_fresh_frame.rs`, 7/7) re-executes a D-DRMC-5 certificate on independently issued fresh frames with 0 egglog calls. The half named above, two certified bindings for one key in the `egglog-r2il-probe` catalogue (whose `insert` overwrites), is untouched: #1740 changes no catalogue file. X6, X7, X16 and X18 are still unrun.
**Fruit:** High-signal
**Status:** Open — amended 2026-10-23: X8 is partially measured. L1 (#1740) keyed a certified recipe on its semantics and guarded the binding on each run, reusing it on fresh frames with refusals for a wrong ABI, another order and another chain. X8's own falsifier (two certified bindings for one key in `egglog-r2il-probe`, where the first falls back today) was not run. X6, X7, X16 and X18 remain unrun.

## 2026-09-07 — SPOG-aware bakes: one artifact per G, and the crosswalk as a chain of masked equality sweeps (PROBE-CROSSWALK-MASK-1)

`[P1 @simd-savant @kernel-membrane-warden @layer-boundary-warden domain:medcare/mask D-NXG-2 D-NXG-12]`

Operator (2026-09-07): *"every domain is just another table keyed by CUI STDID (snomed) loinc etc — its a chain effect with masking, no datafusion joins ever."* Mechanically: bake one artifact per G (`graph_of(addr)`, `spog_tenants.rs:38`) instead of stamping the category into `value[96]` and re-reading it per row (medcare `obo_store.rs:16-18,77,681`); read the quad's 4×24 slots as four pre-resolved foreign keys (slot 0 = own key; CUI present in 8/8 domains = the hub; FMA = the anatomy↔imaging bridge; ICD↔MONDO inside disease). A crosswalk is then `eq_u32_to_mask` (`ndarray/src/simd_int_ops.rs:562`) on the FK column of table n, `mask_ternlog` (`:983`) with the incoming survivor mask, and the survivors' key set becomes the needle set for table n+1 — never a mask-AND across two tables (nexgen room 18). **Probe, pre-registered:** on medcare's baked OBO tables, run CUI→SNOMED→LOINC as a mask chain and as the existing DataFusion path; assert (a) survivor SETS identical, (b) 0 bytes/step under the counting allocator (D-GTM-0k's instrument), (c) per-hop ns flat in chain length while every mask fits L2 (the D-GTM-0n bound rides with the claim), (d) a deliberately cross-family AND is REJECTED at the seal (can-it-fire), (e) a hop with < 0.1 % survivors is routed to the sparse arm (0n's other bound). Falsifier: (a) fails ⇒ the FK reading of the slots is wrong, not the mask algebra.

**Status:** ~~Open~~ **In progress 2026-09-07** — pre-registered as D-SPG-4 in `.claude/plans/spog-alpha-channel-v1.md` §6 (gates a–e kept, f–h added). Correction: the "existing DataFusion path" named above as the reference does not exist for this chain in MedCare-rs; the reference is the scalar quad/sidecar path (spec §8.2). The bake shape is decided: domain = mask over the combined image (spec F2), not a per-G file. **⊘ Two decisions in the title and body above are SUPERSEDED by the spec (CodeRabbit on #1221 asked for this to be explicit):** (1) *"one artifact per G"* → NO per-G artifact; the tenant is a MASK over the combined image (`eq_u32_strided_to_mask` per distinct classid, OR-folded per `graph_of`) — the shared ordinal image is never split; (2) *"as the existing DataFusion path"* → there is no DataFusion crosswalk in MedCare-rs; gate (a)'s reference is the scalar quad/sidecar path. The body stays as the pre-registration record (this ledger is append-only); the decisions live in `spog-alpha-channel-v1.md` F2 and §8.2.

## 2026-09-07 — DataFusion containment: pin `with_row_id`/`with_row_addr` OFF with a test that fails when either flips; no new surface

`[P1 @layer-boundary-warden domain:infra]`

`E-PLANNING-MIGRATES-TO-LOCO-R2IL-DATAFUSION-IS-GRACE-PERIOD-1` freezes DataFusion; it does not yet fence the one seam that re-derives row identity at read time: medcare `state.rs:900,936` passes `with_row_id = true` / `with_row_addr = true`, i.e. the scanner re-materialises what the 16-byte key already is. Containment = both flags off, one test that asserts the scan's schema carries neither `_rowid` nor `_rowaddr` (goes red if a future edit re-enables them), and a grep fence in `/v3-audit` for new `SessionContext`/`datafusion::` imports outside the grace-period files. Order matters: this is step 4, AFTER the per-G bakes exist, or the flags are the only identity the consumer has.

**Status:** Open.

## 2026-09-07 — `ogar-r2il` gets its first consumer through `lance-graph-ogar`: `RANK` + `TERNLOG 0x86` are the two calls a crosswalk program needs

`[P2 @codegen-flow-cartographer @layer-boundary-warden domain:r2il D-R2IL-5 D-RLR-4]`

`ogar-r2il` has zero consumers in lance-graph (only `OGAR/Cargo.toml` and its own manifest name it, 2026-09-07); `ogar_loco::TERNLOG = FnIndex(0x86)` is minted and unconsumed; the nexgen plan's room 20 wants a `RANK` macro (`where rank(col) <= n` → one AND against a cached band mask). A crosswalk program is exactly those two calls in sequence: `RANK` to admit, `TERNLOG` (immediate = the hop conjunction) per hop. Wire it via `lance-graph-ogar` (the armed tier, workspace-excluded, so the OGAR path dep cannot break workspace load). Falsifier: a lifted R2IL crosswalk program yields the same survivor mask bit-for-bit as the hand-written chain in PROBE-CROSSWALK-MASK-1. Attaches to D-R2IL-5 (the lgj membrane) — not a new owner, per the D-RLR-4 HELD ruling.

**Status:** Open (blocked on PROBE-CROSSWALK-MASK-1's chain existing).

## 2026-09-07 — Hop order by popcount: the greedy INFO_GAIN bound turns the crosswalk planner into a sort

`[P2 @truth-architect domain:mask D-NXG-12]`

The literature harvest banks a greedy INFO_GAIN Ω(n/log n) bound; the nexgen plan's room 23 stores a B×B overlap matrix beside each histogram. Together: the order in which a crosswalk's FK sweeps run is the descending-selectivity order of their popcounts, corrected by the overlap matrix for correlated predicates — a sort over ≤ a dozen numbers, not a join planner. Measure against the DataFusion optimizer's join order on the same fixture (it should tie or beat it on hop count; if it loses, the overlap correction is the missing term, not a planner).

**Status:** Open (after PROBE-CROSSWALK-MASK-1).

## 2026-09-07 — A known unknown is a survivor mask with popcount > 1: `SettlementCell` from (popcount, discriminator column, grounded FK) — no new type

`[P2 @truth-architect @dto-soa-savant domain:epistemics D-ECG-2 D-KUH-1]`

`entropy-closure-causal-ground-v1`'s four `SettlementCell`s and its ADMIT/BUDGET/PERMIT/TEST walker have a mask-native reading on a crosswalk hop: popcount == 1 with the FK grounded = Crystal; popcount == 1 by inference = Glass; popcount > 1 with a discriminator column present but unmeasured = GroundedUnresolved (the *typed absence* of `mul-ewa-trust-propagation-v1` §0a); popcount > 1 with no discriminator = Fog. ADMIT = the FK column exists in the quad; BUDGET = the popcount budget (E-NXG-19: it leads entropy); PERMIT = `ReasoningBand` (bits 61..63); TEST = the equality sweep. Nothing new is minted — the classification is a read of `(popcount, has_discriminator, grounded_fk)`. Falsifier: on a fixture with one hop of each kind, the classifier must land each in its cell and stay silent on Crystal (the can-it-stay-silent twin).

**Status:** Open.

## 2026-09-05 — Σ-propagation: the batched `F64x8` kernel is the real lever; AMX/MKL was the wrong shape for a 2×2

`[P2 @savant-architect @sentinel-qa domain:codec D-OIF-4 D-OIF-5]`

Re-derived from the tree while fetching `IDEA-B1-HARDWARE-BACKENDS`. The kernel is 2×2 f64 (`sigma_propagation.rs:210-227`, 12 mul + 6 add); an AMX tile is 16×16 bf16/int8 and an MKL `dgemm` call costs more than the 18 flops. `F64x8` carries non-FMA `Mul`/`Add` on all four backends (`simd_avx512.rs:446-448`), so eight edges per instruction with **bit identity** to the scalar kernel is reachable as plain consumer code in `jc` — no ndarray change. The catch that decides sequencing: `ewa_sandwich(` has **zero production call expressions** outside `jc` + the contract; every "caller" is a doc comment. So the kernel ships only paired with the hop re-quantization probe that decides whether `MailboxSoA::apply_edges` may advance `sigma[row]`. Plan: `open-ideas-fetch-v1.md` §3.

**Status:** Open — In plan (`D-OIF-4`, `D-OIF-5`); `D-OIF-5-DEC` (where an edge's `M` comes from — the `CausalEdge64` v2 spare is 3 bits) is the operator's.

## 2026-09-05 — The σ column indexes a codebook that exists in three doc comments and zero crates

`[P1 @truth-architect @integration-lead domain:codec D-OIF-0 D-OIF-2 D-OIF-3]`

`BindSpace.fingerprints.sigma` (`bindspace.rs:54-58`) and `MailboxSoA.sigma` (`mailbox_soa.rs:125-133`) shipped the 1-byte index the `IDEA-CAUSAL-EDGE-TENSOR-SIDECAR` card was still designing. The `SigmaCodebook` it references is claimed to live in the contract (`sigma_propagation.rs:73`), in `lance-graph-cognitive` (`contract/src/splat.rs:308`), and to be built offline by `jc` (`arm-discovery/aerial/codebook.rs:16`) — `grep -rn SigmaCodebook crates/` finds only the two doc lines. Every production row carries `sigma = 0`, "first centroid" of a codebook with no centroids. Two provenance stories coexist — fitted (k-means, `sigma_codebook_probe.rs`) vs declared (typed-value tuple, `sigma_propagation.rs:74-77`) — and two viability numbers are cited for one claim (`R²=0.9949` vs `ρ=0.9973`). Plan: `open-ideas-fetch-v1.md` §4.

**Status:** Open — In plan (`D-OIF-0` re-runs the probe; `D-OIF-2` the type + builder; `D-OIF-3` the first real writer). `D-OIF-2-DEC` (fitted vs declared) is the operator's.

## 2026-09-05 — `ndarray::simd::ternlog` ⋂ the §14 voxel cube: the "other 18 cells" are one named immediate each

`[P2 @simd-savant @kernel-membrane-warden domain:mask]`

lance-graph-java's `mask-risc-lowering-v1.md` §14 prices a 3-state × 3-tier voxel cube as 9 built primitives with "the other 18 cells ANDs of three". `ndarray::simd::ternlog::{AND3, AND2_ANDNOT, AND_ANDNOT2, …}` (ndarray #299 arc, parity-tested over all 256 immediates on six backends) makes each of those cells ONE instruction with a NAME. Partly realized already: `lance-graph-planner/examples/probe_nxg_hist_1.rs:51-136` calls `mask_ternlog::<AND_ANDNOT2>` / `<AND3>` by name (E-NXG-2/3). What is still open: (a) §14's arithmetic assumes cell = 3 ANDs — restate it as 1 ternlog and re-price; (b) `ogar_loco::TERNLOG = FnIndex(0x86)` still has no consumer, and the immediate byte IS the call value — the lowering from a §14 cell to a loco call is a table, not code. Interacts with `D-MRL-G2` (mask spans the class's rows or all rows), which is the operator's.

**Status:** Open (research; blocked on `D-MRL-G2`).

## 2026-09-05 — Citations should carry the path the decay gate can resolve, or the gate sees 7 % of them

`[P2 @doctrine-keeper domain:board]`

The `citation-decay` gate (#1168/#1170) measured **2314 citations / 37 OK / 124 DECAYED / 2153 UNVERIFIABLE** — 93 % unverifiable because the house style cites bare basenames (`policy.rs:137`) that no scanner can resolve to a file. The gate is honest about it (unverifiable never fails). Two possible remedies, neither taken yet: (1) a convention — cite `crate/path.rs:LINE` for anything under `crates/`, basename-only allowed inside a plan that names its crate once in a header; (2) a resolver in the gate that tries `**/<basename>` and treats a UNIQUE hit as resolvable, a non-unique one as unverifiable. (2) needs no behaviour change from writers and is measurable (how many of the 2153 become OK vs DECAYED). Recommend (2) first, then decide (1) on the numbers.

**Status:** Open.

## 2026-06-15 — Research synergy: CLAM residue ladder ⋂ knee/hip attractor basins (HHTL cascade in REVERSE, fine→coarse ascent)

`[P3 @cascade-architect @savant-research domain:codec]`

**Genesis:** investigating "sync HHT across NodeGuid / bgz-hhtl-d / OGAR" (2026-06-15). The bgz-hhtl-d ↔ NodeGuid **address** sync is **POSTPONED — different domain**: bgz HHT addresses *weight rows* (256-centroid palette), NodeGuid HHT addresses *graph nodes*. Forcing an address-space unification is a frankenstein blur. The live thread is the SHARED substrate underneath both.

**Grounded observation:** bgz-hhtl-d builds its palette via **CLAM furthest-point sampling** and its HIP families via **farthest-pair recursion (4 levels → 16 groups)** (`bgz-tensor/BGZ_HHTL_D.md:112-116`; `hhtl_d.rs:8-11` Slot D = HEEL 2b / HIP 4b / TWIG 8b). The graph HHTL cascade (HEEL→HIP→TWIG→LEAF, `canonical_node.rs`) is the same clustering shape. So both domains sit on a **CLAM clustering ladder with a residue at each level** — the ndarray CLAM tree (46 tests, build+search+rho_nn) is the common substrate.

**The idea (operator's, reframed):** forward HHTL is *descent* (coarse→fine routing: heel→hip→twig→leaf). Research whether the CLAM **residue ladder** defines **attractor basins** at the mid-tiers (knee/hip) that support **reverse** traversal — LEAF→TWIG→HIP→HEEL *ascent*, where a fine residue is "attracted" up into a coarser basin (a *settling* dynamic, not a routing one). If real, this is a **domain-AGNOSTIC** cascade synergy (weight rows AND graph nodes, at the CLAM level) WITHOUT the postponed address-space unification — the synergy lives at the substrate, not the key.

**Synergy candidates to map (research scope):**
- ndarray CLAM tree residue (canonical substrate) ↔ bgz-hhtl-d HIP farthest-pair ladder (same algo, different payload).
- `.claude/knowledge/two-basin-routing.md` (existing attractor-basin doctrine) — does it already describe the reverse-ascent?
- helix-48 golden-spiral residue (the `HelixResidue` value tenant) — is the spiral the residue ladder's geometry?
- Staunen↔Wisdom entropy ladder (`ndarray/src/hpc/entropy_ladder.rs`) — is entropy *descent* the same coordinate as residue *ascent* (high-entropy leaf → low-entropy heel)?

**Status:** RESEARCH / speculation, **PROBE-GATED** (measure-first). Falsifier before any build, e.g.: *"does a leaf residue's nearest coarser-tier centroid form a stable basin under repeated ascent (fixed point), or does it wander?"* NOT scheduled. The bgz-hhtl-d address lift/lower stays **Deferred (different domain)** — reactivate only if this CLAM-substrate synergy proves out.

## 2026-05-13 — CORRECTION-OF previous same-day splat row: split into two distinct ideas (arch + render)

Earlier this session conflated EWA-Sandwich with a Gaussian-splat anatomical renderer. Per user 2026-05-13 follow-up + source confirmation: EWA-Sandwich is **Pillar 6** of the JC pillars framework — Σ push-forward `M·Σ·Mᵀ` for multi-hop edge propagation in the SPD cone. Already implemented at `crates/jc/src/ewa_sandwich.rs` (450 LOC) + `crates/lance-graph-contract/src/sigma_propagation.rs` (488 LOC) + `crates/jc/examples/osint_edge_traversal.rs` + `crates/jc/examples/splat_perturbationslernen.rs`. Not a new idea — an existing certified pillar. See EPIPHANIES 2026-05-13 CORRECTION-OF entry.

## 2026-05-13 — EXECUTION PATH: prerendered cinematic stored as palette-indexed frames in LanceDB (16-color demoscene point is the sweet spot)

Concrete delivery path for the sales-asset cinematic (sized 2026-05-13 per user):

**Frame budget at 1280×720:**

| Palette | bits/px | bytes/frame | 900 frames (30 s @ 30 fps) | 18,000 frames (300 s @ 60 fps) |
|---|---|---|---|---|
| 4-color | 2 | 230 KB | 207 MB | 4.1 GB |
| 16-color | 4 | 460 KB | 415 MB | 8.3 GB |
| 256-color | 8 | 921 KB | 829 MB | 16.5 GB |

All four points fit Lance trivially. Columnar compression on palette indices (RLE-like) typically adds 3-5× shrink → 16-color 30s cinematic = **~80-150 MB after compression**.

**Lance schema (sketch):**

```rust
// One row per frame; shared palette stored once in a separate small table
struct FrameRow {
    frame_id: u32,                  // monotone
    timestamp_us: u64,              // playback time
    indices: LargeBinary,           // 4-bit-packed nibble buffer, 1280×720×4/8 = 460KB
    keyframe: bool,                 // true for cinematic chapter boundaries
}

struct PaletteRow {
    palette_id: u8,                 // usually just 0 for "the cyan demo palette"
    rgba: FixedSizeBinary,          // 16 × u32 = 64 bytes
    name: Utf8,                     // "cyan-demoscene-v1"
}
```

**Why Lance beats the alternatives for THIS use case:**

| Alternative | Verdict | Reason |
|---|---|---|
| **LanceDB frame rows** | ✅ chosen | Already in stack; columnar streaming; versioning ("v2 of intro reel"); random-access seek for chapter buttons; time-travel queries; palette discipline IS the demoscene aesthetic; nibble-packed indices are AVX2-friendly (60 fps playback trivially decoded) |
| **Rust game engine** (bevy/fyrox/ggez) | ❌ wrong tool | Live engines; re-derive what `ndarray::hpc::renderer` already does. Use for live interaction phase, NOT prerender storage. |
| **Quarto** | ⚠️ wrong layer | Quarto is for the pitch deck AROUND the cinematic. Embed the rendered output; don't make Quarto the renderer. |
| **Unity WebGL** | ⚠️ wrong dep | Adds non-Rust runtime + 20-100 MB WebGL bundle for the user. Justifiable only if interactive 3D, but live renderer + WebGPU already covers that. |

**Why 16-color is the sweet spot:**
1. 415 MB raw / ~80-150 MB compressed for 30 s @ 30 fps — small enough for a single release artifact (similar to bgz7 Qwen3.5 release pattern)
2. 4-bit nibble-packed indices = `_mm256_unpack` decodes 64 pixels per AVX2 instruction → playback hot loop fits in `ndarray::simd` dispatch table for free
3. Forced palette discipline → coherent cyan/teal/white glow → demoscene look comes from the constraint, not a separate art pass
4. Shared palette across all frames: store ONE PaletteRow + N FrameRows → another 10× metadata compression
5. Aesthetically authentic: Amiga AGA used 256 colors but the best demoscene WOW productions (Andromeda, Sanity, Spaceballs) milked 16/32-color palettes for maximum impact

**4-color point** is too restrictive for body anatomy (skin gradients lose definition). **256-color point** is overkill — kills the demoscene constraint and bloats the artifact for no visual win.

**Build pipeline:**
1. Offline tool reads scripted camera trajectory + procedural T-pose entity positions (FMA SPO not required for cinematic; see prior REFRAME entry)
2. Renders frames at higher quality (path tracing / accumulation / anti-aliasing) — slow but offline
3. Color-quantize each frame to the curated 16-color cyan/teal palette via Floyd-Steinberg dithering
4. Write to Lance with the schema above; one PaletteRow + N FrameRows
5. Q2 cockpit playback hook: `cinematic_player.play("intro-v1")` → streams frame rows → decode nibbles → AVX2 unpack to RGBA → blit to canvas at 30/60 fps

**Replaces / complements:**
- Replaces the storage-format open question in the REFRAME entry (was: Arrow batches / MP4 / .splat / custom temporal-delta — now answered: Lance with palette-indexed schema)
- Complements: still uses the live `ndarray::hpc::renderer` for the post-cinematic interaction phase; handoff contract unchanged
- New open: temporal-delta codec on top of palette indices? Probably not worth complexity; raw frames compress fine via Lance's existing zstd/lz4

## 2026-05-13 — REFRAME: holographic cinematic is a SALES asset (customer-conversation hook), not a product feature — owner = demo budget, NOT sprint-5

User clarification 2026-05-13: the holographic projection + prerender cinematic exists to "get customers hooked" — it's conversion-funnel eye candy, not a maintained product capability. This re-prioritizes everything in the two entries below this one.

| Dimension | Reframed value |
|---|---|
| Purpose | Open every customer demo with a 60-90 s cyan-glow anatomical fly-through that lands on the heart-click moment as the transition to live substrate |
| Success metric | Minutes-shaved off "explain what we do" before the prospect leans forward; demo-to-second-meeting conversion rate |
| Cost | ~500 LOC one-shot prerender tool + 1 week trajectory hand-curation + render-farm time |
| Owner | Demo / marketing budget — NOT sprint-5 engineering scope |
| Substrate dependency | **Zero in either direction.** The prerender is opaque pixels; it doesn't gate the D-SDR / Pillar-6 / FMA / UnifiedBridge work, and they don't gate it. |
| Risk if wrong | Zero technical, low brand — one-shot, can be re-rendered with new trajectory |
| Priority vs sprint-5 specs | **Lower.** Sprint-5 substrate work (W4 super-domain subcrates, W6 thinking-engine wire, W10 slot widen, W11 FMA spec, W8 audit sink) is the actual product. The cinematic is the wrapper. |

**Build path when funded:** parallel track to sprint-5, owned by whoever runs customer demos. Shipping order:
1. Hand-script the camera trajectory + layer-reveal beats (storyboard, ~half-day)
2. Stand up the prerender tool against current `ndarray::hpc::renderer` even before FMA SPO is loaded — fake the entity positions with a procedural T-pose seeder; the cinematic doesn't need real anatomy data, just convincing visuals
3. Render farm pass: 30-60 fps, 60-90 s, anti-aliased + bloom (~hours, depending on cluster)
4. Bundle the resulting .mp4 / .splat-stream as a release artifact + embed in demo cockpit at session-start

**What this kills from earlier in this file:** the elaborate handoff-contract, transition-clip library, and outro-share features below ARE STILL VALID for a v2 customer-facing product feature, but are NOT sprint-5 / sprint-6 work. They're a v1.x demo enhancement when sales asks for them.

**The substrate work that matters in sprint-5 stands unchanged:** sprint-4 specs already cover the actual product surface. The cinematic just decorates it. Don't let the WOW seduce engineering hours away from the audit chain.

## 2026-05-13 — RECONCILIATION: Amiga-demoscene prerender + live 60fps renderer compose as cutscene-plus-gameplay, NOT competing alternatives

Today's prior thrashing wrongly framed prerender vs live as either/or. **Both are right, for different phases.** Classic AAA game pattern: prerendered cinematics for WOW + live engine for interaction. The FMA holographic demo gets the same split:

| Phase | Substrate | Frames | Role |
|---|---|---|---|
| **Intro cinematic** | Prerendered frame stream (demoscene-grade) | 900-18000 (30-300s @ 30-60fps) | Camera fly-through full-body → cardiovascular → heart; layer reveals; system showcases. Hand-crafted, every frame perfect. Zero runtime compute. THIS IS THE WOW. |
| **Hand-off** | Last prerender frame == first live frame | 1 | Alignment contract: prerender exit camera + entity positions match live `RenderFrame` initial state. |
| **Live interaction** | `ndarray::hpc::renderer` 60fps double-buffer + Pillar 6 propagation | indefinite | User rotates, hovers, clicks. EWA-splat live render. Heart-click triggers Pillar 6 wave. |
| **Transition cinematics** | Short prerendered clips | 60-300 (1-5s) | "Switch to nervous system" → peel-transition clip → hand back to live in new layer state. Library of ~20 precomputed clips. |
| **Outro / share** | Capture live session to splat stream | variable | User clicks "share this view" → record N seconds of live render → publish. |

**Build implications:**
- Prerender pipeline: offline tool that runs the live renderer through scripted camera trajectories at higher per-frame compute (path tracing, accumulation, anti-aliasing) and dumps frames to a streamable format. ~500 LOC tool. Probably new crate `crates/fma-cinematic` or extension to a render binary.
- Handoff contract: `RenderFrame::from_prerender_final_state(stream)` constructor that seeds positions/velocities/camera from the prerender's last frame metadata. ~100 LOC.
- Transition clip library: 10-20 hand-curated clips for system switches, organ-zoom, ghost-mode toggle. Stored as `.splat-stream` files in a release artifact (similar to the bgz7 Qwen3.5 release pattern).
- Storage format candidates: (a) raw Arrow batches of `RenderFrame` snapshots, (b) MP4 with custom video codec, (c) `.splat`/`.ply` 3DGS native, (d) custom temporal-delta codec exploiting the front/back buffer's small per-frame deltas.

**Lesson learned:** when conjecturing an alternative substrate, ask "is this a different phase of the same UX, or actually a competing implementation?" The prerender vs live thrash today was a false dichotomy that wasted three correction cycles in EPIPHANIES. Cross-ref EPIPHANIES 2026-05-13 unification entry (one kernel, three Jacobians) — same lesson at the math layer.

## 2026-05-13 — Sci-fi presentation vision: transparent holographic human-body projection for q2 (Tony Stark / Star Trek sickbay aesthetic) — emerges naturally from the unified Σ-push-forward kernel

The sci-fi UX target for the FMA heart-click demo: a transparent, glowing, layered holographic projection of the human body the user can rotate, peel, and probe. **The technical substrate already produces this look** without a separate volumetric renderer — the unified Gaussian-splat + EWA-Sandwich kernel (see EPIPHANIES 2026-05-13 unification entry) gives every component for free:

| Sci-fi property | Substrate that delivers it |
|---|---|
| Soft glow, semi-transparency | Per-node 3D Gaussian splat → EWA projection has built-in alpha falloff (no separate transparency shader) |
| Volumetric / cloud-like body | Additive blending of 75K splats in frag shader (`ndarray::hpc::renderer` front-buffer → q2 WebGPU) |
| Pulsing scan wave on heart-click | Pillar 6 Σ push-forward along anatomy edges; readout = per-node Σ-displacement; render as bloom intensity |
| Peelable layers (skeletal / cardiovascular / nervous) | `SuperDomain::Healthcare` family slice filter on the SPO subset feeding the render frame |
| Real-time rotation, 60fps | Already canonical (`cached_splat(DT_60)`, double-buffer atomic swap) |
| Click-to-probe with audible feedback | UnifiedBridge<MedcareBridge> auth + audit chain (W11 spec) + thinking-engine intent classification (W6 spec) → q2 surfaces SPO neighbors + drug-knowledge crosswalk |
| Cyan/teal Stark palette | q2 frontend concern (CSS / shader uniform); no backend impact |

**What's actually new versus what's wiring:**
- **NEW (small):** q2 frontend shader — additive Gaussian-splat fragment shader with bloom + cyan palette; ~200 LOC of WGSL/GLSL
- **NEW (small):** FMA → RenderFrame seeder that picks initial 3D positions from anatomical "canonical pose" (one-shot offline job; head up, arms out, T-pose; ~300 LOC)
- **NEW (tiny):** edge highlight protocol — when Pillar 6 propagates Σ outward from heart, the per-node Σ-displacement is written to a `highlight: Vec<f32>` SoA column in RenderFrame; shader reads it as bloom intensity
- **WIRING ONLY:** ndarray::hpc::renderer (exists), Pillar 6 EWA-Sandwich (exists), UnifiedBridge auth (exists post D-SDR-5), MedcareBridge specialisation (W4 sprint-4 spec), thinking-engine intent (W6 sprint-4 spec), drug-knowledge crosswalk (MedCare-rs 2026-05-05 release)

**Sprint-5 candidate PRs (in order):**
1. FMA canonical-pose seeder → `RenderFrame` (lance-graph or new fma-render crate)
2. `highlight: Vec<f32>` column addition to RenderFrame + Σ-displacement write-back from Pillar 6 (ndarray)
3. q2 frontend Gaussian-splat shader (additive blending, bloom, cyan palette)
4. Heart-click integration test: click → Cypher → SPO neighbors → Pillar 6 Σ propagation → highlight column update → next render frame shows pulse wave

Open: (a) per-system layer toggle (skeletal/cardiovascular/etc) ergonomics in q2 cockpit; (b) audio cue layer — Web Audio API triggered on highlight peak? (c) hover-vs-click semantics — hover preview should be free since renderer streams 60fps anyway.

## 2026-05-13 — CORRECTION-OF the just-above 3DGS-prerender row: ndarray ALREADY ships the 60fps SIMD double-buffer renderer (`ndarray::hpc::renderer`) — no prerender needed for FMA heart-click

Per user-supplied source pointer to `ndarray/src/hpc/renderer.rs:1` ("SIMD-accelerated double-buffer renderer for SPO graph visualization … hardware-acceleration mothership for q2 cockpit / Palantir Gotham / Neo4j-style visual rendering"). Front/back LazyLock<RwLock<RenderFrame>> swap via AtomicUsize, F32x16::mul_add force integration, `cached_splat(DT_60)` canonical-tick optimization, SoA layout (positions+velocities+charges+fingerprints). Sprint-5 FMA pickup: seed `RenderFrame` from FMA SPO triples (positions from layout algorithm; fingerprints from VSA encoding); run force-directed integration at 60fps; q2 reads `front` buffer via REST/SSE; heart-click = Cypher → SPO neighbor query → frame update. The Tier-3 prerender escape hatch is DEFERRED — only worth doing if 75K-entity live integration is measured to fail. See EPIPHANIES 2026-05-13 ndarray-renderer FINDING entry.

## 2026-05-13 — Separate-and-orthogonal: 3D Gaussian-Splat prerender buffer as Tier-3 FMA render path for q2 (Amiga-demoscene escape hatch)

Distinct from EWA-Sandwich (which is graph covariance math, see correction above). Prerender 900–18,000 camera-fly-through frames of the 75K-entity FMA anatomy as a 3DGS scene; stream from buffer to q2; heart-click = seek-in-buffer, not live 75K-entity render. SPO graph still drives click semantics + audit + drug-knowledge crosswalk; splat buffer is the visual layer only. Open: 3DGS vs surfels vs point-cloud; prerender job ownership (CI nightly vs one-shot); buffer format (.splat/.ply/Arrow temporal codec); crate home — probably new `crates/lance-graph-render-buffer/` rather than reusing `jc` since the math overlap is only the kernel name.

## 2026-05-13 — Super-domain subcrate scaffolding cascade: finalize MedCare migration → smb-bridge retrofit → woa-rs extraction → hiro-rs / hubspot-rs new

**Status:** Open
**Priority:** P1 (sequenced after Pattern E+F+cognition cascade lands, which provides the manifest schema each subcrate registers under)
**Scope:** crate:medcare-analytics crate:medcare-bridge crate:medcare-realtime crate:smb-bridge crate:woa-rs crate:hiro-rs crate:hubspot-rs D-SDR-8 D-SDR-9 D-SDR-21 D-SDR-22 domain:super-domain domain:consumer-scaffolding

Captures the 2026-05-13 super-domain-as-subcrate finding. Per-`SuperDomain` enum variant gets its own specialised subcrate; Tier C (D-SDR-8/9) is not "consumer crate scaffolding" generically — it's specifically **super-domain subcrate scaffolding**.

**Sequenced PRs:**

**PR 1 — MedCare migration finalization (Healthcare super-domain proof case)** — touches `MedCare-rs/crates/medcare-analytics + medcare-bridge + medcare-realtime`.

1. Push `medcare-analytics/src/unified_bridge_wiring.rs` (commit `31e999b`, currently local-only).
2. Deprecate `medcare-analytics/src/column_mask_bridge.rs` in favour of `unified_bridge_wiring.rs` + `UnifiedBridge::with_audit_chain(SuperDomain::Healthcare, salt, JsonLinesAuditSink::healthcare())`.
3. Decide: keep `medcare-bridge` as a separate crate (current) or fold its `MedcareBridge` mapper into a `medcare-analytics::bridge` submodule? **Recommended:** fold + re-export from `medcare-analytics::bridge`, keeping `medcare-bridge` as a `pub use medcare_analytics::bridge::*` re-export shim for downstream consumers during the migration window.
4. Publish a single `medcare-rs::healthcare` re-export (`pub use medcare_analytics::bridge::*; pub use medcare_realtime::*` etc.) that downstream consumers import as one symbol.
5. Add the `/modules/healthcare/manifest.yaml` entry (per Pattern E) declaring `(G=Healthcare, version=V1, entity_types=..., rbac_policy=medcare_policy, action_capabilities=..., stack_profile=hipaa, actor_type=HealthcareActor, thinking_styles=[Clinical, Diagnostic, Procedural])`. Build-script ingests it into the compile-time `MODULES` table.
6. ~250 LOC + 2 deprecation comments + 1 manifest YAML + 4 integration tests.

**PR 2 — smb-bridge retrofit (WorkOrderBilling super-domain)** — touches `smb-office-rs/crates/smb-bridge`.

1. Push commit `342f601` (currently local-only).
2. Same migration shape as PR 1 but smaller (smb-bridge is already a single-crate consumer). Replace `auth-rls` standalone path with `UnifiedBridge::with_audit_chain(SuperDomain::WorkOrderBilling, ...)`.
3. Add `/modules/work-order-billing/manifest.yaml` entry.
4. ~150 LOC + 1 manifest + 3 integration tests.

**PR 3 — woa-rs extraction (existing WoaBridge → super-domain subcrate)** — moves `lance-graph-ontology::bridges::woa_bridge.rs` out into a new `/home/user/woa-rs` subcrate behind `MetaBridge` (post-D-SDR-19). Add `/modules/work-order-app/manifest.yaml`. ~200 LOC migration + 3 tests.

**PR 4 — hiro-rs new subcrate (TicketTool/Hiro super-domain slot, D-SDR-8 refined)** — `HiroBridge::from_registry()` + absorbs OSLC-* with provenance lineage per §5. Manifest declares `super_domain=TicketTool`. Composes against Pattern E+F+cognition cascade. ~150 LOC + 1 manifest + 3 tests.

**PR 5 — hubspot-rs new subcrate (TicketTool/HubSpot super-domain slot, D-SDR-9 refined)** — `HubspotBridge::from_registry()` + CRM vocabulary. Manifest declares `super_domain=TicketTool` (note: TicketTool basin holds multiple slot variants; D-SDR-7 OGIT TTL fork PR distinguishes Hiro vs HubSpot entity types). ~150 LOC + 1 manifest + 3 tests.

**Sequencing rationale:** PR 1 (medcare) must finalize before PR 4/5 (new subcrates), otherwise hiro-rs / hubspot-rs scaffold against a half-migrated pattern and accumulate a second-order dedup row in the entropy ledger. PR 2/3 (smb-bridge + woa-rs) can interleave with PR 1 since they touch independent repos.

**Dependency on Pattern E+F+cognition cascade:** each PR's manifest entry consumes the schema defined in D-MANIFEST-MODULES-4. The cascade ideally lands first; if scheduling forces overlap, the manifest files in this idea can be authored as drafts and the build-script rejects them with a clear error until D-MANIFEST-MODULES-4 lands.

**Open sub-questions:**

- For the Hiro / HubSpot slot distinction within `SuperDomain::TicketTool` — does the enum need to split (e.g. `TicketToolHiro` + `TicketToolHubspot` as separate variants) or is one variant sufficient with the slot disambiguating? Recommended: keep one variant; D-SDR-7 TTL fork-PR holds the entity-type-level distinction.
- For the WorkOrderBilling / WoA / smb-bridge overlap — both smb-bridge and woa-rs declare `super_domain=WorkOrderBilling`. Is that the right factoring, or should WoA get its own `SuperDomain::WorkOrderApp` variant? Recommended: one super-domain (WorkOrderBilling), two consumer subcrates (smb + woa) that the manifest disambiguates via `actor_type`.
- For MedCareV2 (C# overlay, per §18): does it consume `medcare-rs::healthcare` via Arrow Flight SQL (Phase 5+) or via HTTP+JSON (Tier H M2-M6)? Recommended: HTTP+JSON first (D-SDR-35..39), Flight SQL when Phase 5 starts.

Cross-ref: `EPIPHANIES.md` 2026-05-13 super-domain subcrate finding; `EPIPHANIES.md` 2026-05-13 Pattern E+F+cognition cascade (this idea's prerequisite); `TECH_DEBT.md` TD-SUPER-DOMAIN-SUBCRATES-1 (today) + TD-SDR-CONSUMER-PUSH-1 (PR 1/2 are this row's payoff); spec `super-domain-rbac-tenancy-v1` §3.4 + §3.6 + §3.7 + §4 + §8 Tier C; `MedCare-rs/crates/medcare-analytics/src/unified_bridge_wiring.rs`; `smb-office-rs/crates/smb-bridge/src/unified_bridge_wiring.rs`.

---

## 2026-05-13 — Pattern E+F+cognition cascade: ship manifest + ractor supervisor + thinking-engine bridge together (3-PR sequence)

**Status:** Open
**Priority:** P0 (architectural — every later D-SDR ships against the wrong substrate until this lands)
**Scope:** @callcenter-membrane @truth-architect crate:lance-graph-callcenter crate:thinking-engine D-MANIFEST-MODULES-4 D-RACTOR-SUPERVISOR-5 D-SDR-13 D-SDR-15 D-SDR-17 D-SDR-19 domain:cognition domain:topology domain:auth

Captures the 2026-05-13 two-paths-converging finding (`EPIPHANIES.md`). The wire-thinking-engine idea below carried Path A only; Path B (ractor supervisor) is the other half. Ship them as a single cascade, in order:

**PR 1 — D-MANIFEST-MODULES-4** (PostNuke `/modules/<name>/manifest.yaml` + build-script). Generates compile-time `MODULES: [ConsumerEntry; N]` static carrying `(G, version, entity_types, rbac_policy, action_capabilities, stack_profile, actor_type, thinking_styles)` per consumer. Zero edits to `lance-graph-contract` after this. ~250 LOC + build-script + 3 manifest entries (medcare, smb, woa) + 4 tests.

**PR 2 — D-RACTOR-SUPERVISOR-5** (`crates/lance-graph-callcenter/src/supervisor.rs`, ~400 LOC). `CallcenterSupervisor` ractor consuming the compile-time `MODULES` table, spawning each active consumer on boot, routing typed messages to the right addr — all in ractor sync mode (I-2: tokio outbound only / sync ractor inbound). 8-arm handler mapped 1:1 from `cognitive-shader-driver/src/grpc.rs` (dispatch / ingest / qualia / styles / health / tensors / calibrate / probe). Per-consumer crash isolation + restart strategy. ~5 integration tests covering boot, dispatch, crash-restart, and the I-2 BBB seam.

**PR 3 — `cognition_bridge`** (`crates/lance-graph-callcenter/src/cognition_bridge.rs`, ~300 LOC). Composes Path A (thinking-engine substrate) against Path B (the per-consumer actor address from PR 2). Exposes `RoleProjection::for_role`, `ActorPersona::from_jwt`, `AwarenessFrame::project` on the actor's handler boundary. `UnifiedBridge::authorize_*` extension `with_cognition(...)` builder makes the cognitive surface optional; audit events carry `awareness_root: u64` in addition to `merkle_root`. ~5 integration tests covering each authorize op × Allow/Deny/Escalate.

**Net deliverable collapse:** D-MANIFEST-MODULES-4 + D-RACTOR-SUPERVISOR-5 + D-SDR-13 + D-SDR-15 + D-SDR-17 (originally 5× scaffolded clean-room ≈ ~830 LOC + 23 tests) → 3-PR cascade ≈ ~950 LOC + 14 tests **composed against thinking-engine** instead of duplicating it. Architectural payoff: `lance-graph-callcenter` becomes the telephony-switching supervisor its name has promised since day one, cognitive substrate has a runtime home, and adding a new consumer = drop a manifest + add a Cargo dep + ~30 LOC glue.

**Sub-questions to resolve in PR 1's review:**

- Does the manifest build-script live in `lance-graph-callcenter/build.rs` or a new `lance-graph-modules` crate? (Probably the latter to keep callcenter's compile graph clean.)
- Does the `thinking_styles: Vec<ThinkingStyleId>` manifest field reference contract-canonical (36) styles or the planner's 12-ord projection? (Probably contract-canonical; `ord_to_thinking_style` driver.rs:677 handles the down-projection.)
- For BBB enforcement: does the `actor_type` enum gate which ractor handler shape the consumer gets (compile-time-typed dispatch), or does the supervisor dispatch dynamically with a trait object? (Sketch suggests compile-time-typed; let's confirm.)
- For Pattern F sync-mode invariant: how do we test the I-2 seam? Probably a compile-fail test asserting `tokio::spawn` cannot be called inside a handler body. `crates/lance-graph-callcenter/tests/zone_serialize_check.rs` is the prior-art template for compile-fail invariant tests.

**Open follow-ups (out of cascade scope, queued for after merge):**

- D-SDR-25 (DriftDetectionBridge) composes against `thinking-engine::ground_truth` + `cronbach` once PR 3 lands.
- D-SDR-26 (determinism rules) composes against `thinking-engine::reencode_safety` (x256-proven byte-determinism).
- D-PARITY-V2-3..12 (DTO ladder rest) composes against `thinking-engine::tensor_bridge` + `meaning_axes` + `superposition`.

Cross-ref: `EPIPHANIES.md` 2026-05-13 two-paths-converging finding; `TECH_DEBT.md` TD-RACTOR-SUPERVISOR-5 + TD-MANIFEST-MODULES-4 + TD-THINKING-ENGINE-UNWIRED-1; `.claude/plans/compile-time-consumer-binding-v1.md` Pattern E+F design; `.claude/plans/anatomy-realtime-v1.md` W11 gate; `.claude/handovers/2026-05-13-0855-brainstorm-arc-synthesis.md` §6 priority-ordered next steps (this cascade promotes to Phase 0.5 — before D-SDR-13/15/17).

---

## 2026-05-13 — Wire `thinking-engine` into UnifiedBridge — collapse D-SDR-13/15/17 into one bridge module

**Status:** Open
**Priority:** P1 (highest leverage in the workspace per `EPIPHANIES.md` 2026-05-13 thinking-engine finding)
**Scope:** @callcenter-membrane @truth-architect crate:thinking-engine crate:lance-graph-callcenter D-SDR-13 D-SDR-15 D-SDR-17 D-SDR-19 domain:auth domain:cognition

The thinking-engine crate (48 modules, 16,211 LOC, 582 KB) is shipped and indexed in `CLAUDE.md § Thinking Engine` but consumed by zero callcenter-side code. The §16-§19 spec's outstanding D-SDR deliverables map cleanly onto its existing modules (see the table in the 2026-05-13 epiphany).

**Proposed wiring (single PR ~300 LOC, ~3-5 integration tests):**

1. **New module `lance-graph-callcenter::cognition_bridge`** — thin adapter exposing:
   - `RoleProjection::for_role(actor_role: &str) -> Vsa16kF32` — wraps `thinking_engine::role_tables::*`
   - `ActorPersona::from_jwt(claims: &JwtClaims) -> PersonaCard` — wraps `thinking_engine::persona::*`
   - `AwarenessFrame::project(decision: &AccessDecision, persona: &PersonaCard) -> AwarenessDto` — wraps `thinking_engine::awareness_dto`
2. **`UnifiedBridge::authorize_*` extension** — optional `with_cognition(cognition_bridge: Arc<CognitionBridge>)` builder. When set, the audit event carries an `awareness_root: u64` (FNV-1a of `AwarenessDto::canonical_bytes`) in addition to `merkle_root`. Backward-compatible: noop bridge stays default.
3. **`Policy::evaluate` extension** — receives the `RoleProjection` fingerprint alongside `actor_role: &str`. Allows role permissions to be authored against canonical role fingerprints (cross-tenant role aliasing) without disturbing the existing canonical-name pathway. Policy evaluator uses cosine resonance against the codebook when string match misses.
4. **Hard-lock matrix (D-SDR-17) implementation** — leverages `osint_bridge.rs` from thinking-engine for the OSINT-side projection that the Healthcare ↔ OSINT crypto barrier needs to recognise. Static partner table lives in `lance-graph-callcenter::super_domain::HARD_LOCK_PARTNERS`.
5. **DP role (D-SDR-15)** — leverages `contrastive_learner.rs` + `cronbach.rs` from thinking-engine for the ε-bounded noise + k-anonymity floor primitives.

**Net deliverable collapse:** D-SDR-13 + D-SDR-15 + D-SDR-17 (originally 3× ~80-150 LOC = ~310 LOC + 13 tests) → 1× cognition-bridge PR (~300 LOC + 5 tests) that composes the thinking-engine substrate. Net LOC savings ~10-15%, but the **architectural** gain is much larger: every downstream D-SDR (Tier F MetaBridge, Tier H LanceProbe endpoints) gets the cognitive surface for free instead of re-scaffolding it.

**Open sub-questions:**
- Does `thinking-engine::contract_bridge` already expose the right shape, or does it need a new trait fan-out?
- Which of the 48 modules belong in the "Layer 2 role catalogue" per `I-VSA-IDENTITIES`, and which are "Layer 3 content stores" that should stay behind a YAML registry?
- Does the `cognitive-shader-driver` runtime expect `thinking-engine` to live on the **internal SoA side** of the BBB? If yes, the CognitionBridge needs to mediate through the BBB seam, not call `thinking-engine` directly.

Cross-ref: `EPIPHANIES.md` 2026-05-13 thinking-engine finding; `TECH_DEBT.md` TD-THINKING-ENGINE-UNWIRED-1; `.claude/handovers/2026-05-13-0855-brainstorm-arc-synthesis.md`; `CLAUDE.md § Thinking Engine`; `.claude/knowledge/lab-vs-canonical-surface.md`.

---

(Prepend new ideas here with today's date. Format:)

```
## YYYY-MM-DD — <short title>
**Status:** Open
**Priority:** P0 | P1 | P2 | P3
**Scope:** @<agent> D<N> domain:<tag>

<one paragraph: what the idea is, rough scope, why it matters>

Cross-ref: <epiphany entry / plan D-id / related knowledge doc>
```

---

## Implemented Ideas

(When an Open idea ships, APPEND here with same title + PR anchor.)

## 2026-04-29 — Probe P1: γ-phase-offset ranking discrimination (from 2026-04-29)
**Status:** Implemented 2026-04-29 via PR (this PR)
**Result:** PASS — min Spearman ρ = -0.963 across pairs of γ-offsets

Drained Probe P1 from `bf16-hhtl-terrain.md` Probe Queue (NOT RUN → PASS).
Tests Constraint C3's "VALID — pre-rank discrete selector" regime: 4
γ-phase offsets at stride 1/(4φ) on a 256-entry codebook produce
meaningfully different rankings. Pairwise Spearman ρ shows expected
gradient: adjacent offsets co-monotonic (+0.51), maximum-spaced offsets
near-anti-monotonic (-0.96). Dupain-Sós discrepancy property empirically
confirmed in synthetic regime; γ+φ encoding strategy in `bgz-tensor` is
grounded.

Cross-ref: `crates/jc/src/probe_p1_gamma_phase.rs`,
`.claude/knowledge/bf16-hhtl-terrain.md` Probe Queue P1 (now PASS),
`.claude/board/EPIPHANIES.md` 2026-04-29 FINDING entry.

```
## YYYY-MM-DD — <same title as Open entry> (from YYYY-MM-DD)
**Status:** Implemented YYYY-MM-DD via PR #NNN
**Shipped as:** D<N> in integration plan v<K>
**PR:** #NNN (commit SHA)

<verbatim original Open paragraph>

Cross-ref: <same + PR link + plan D-id>
```

The original Open entry's Status flips to `Implemented YYYY-MM-DD`.

## 2026-11-29 — Deliberate rebase: replay thought A over thought B before a squash (from 2026-11-28)
**Status:** Implemented 2026-11-29 via PR #2237 (lab)
**Plan reference:** D-TGB-7 (the idea row's tag; outside the D-TGB-7 migration scope)

`ThoughtTables::rebase_onto(a, b, into, placement, behaviour)` replays A's behaviour over B's view (a thought or main) into a new thought. B's rows are carried, A's conclusions replace them by address, and the result is written through the existing `write`, so its delta is against W0. A and B stay placed; `into` is discarded when A refuses or when it adds nothing over B. Six tests, including order dependence (A-over-B and B-over-A differ on row 1 only) and a slot placement judged on the final row. Board: `entries/2026-11-29-d-tgb-deliberate-rebase.md`.

---

## Integration Plan Update Log

(When an idea triggers a plan change — version bump, D-id status
move, new deliverable — APPEND here. This is the third-entry row.)

```
## YYYY-MM-DD — Plan consequence of <idea title> (from YYYY-MM-DD)
**Trigger idea:** <idea title> (YYYY-MM-DD)
**Plan change:** <version bump / D-id flip / deliverable added>
**Plan entry:** `INTEGRATION_PLANS.md` v<K> entry or new v<K+1> entry
**Status board update:** <D-id> → <new Status>

<one paragraph: what the plan documented differently after this idea>
```

## 2026-11-29 — Plan consequence of Deliberate rebase (from 2026-11-28)
**Trigger idea:** Deliberate rebase: replay thought A over thought B before a squash (2026-11-28)
**Plan change:** none. No plan version bump and no new D-id; the operation is a lab capability beside D-TGB-7, which stays the landing migration.
**Plan entry:** none (`INTEGRATION_PLANS.md` unchanged)
**Status board update:** none; recorded in `entries/2026-11-29-d-tgb-deliberate-rebase.md`

---

## Rejected / Deferred Ideas

(Ideas that don't graduate go here.)

```
## YYYY-MM-DD — <same title as Open entry> (from YYYY-MM-DD)
**Status:** Rejected YYYY-MM-DD  |  Deferred to <when / trigger>
**Rationale:** <short explanation>

<original Open paragraph>

Cross-ref: <original + any related>
```

---

## How to use this file

**When a new architectural idea surfaces** — prepend to **Open
Ideas** with today's date. One paragraph. If it needs more, create
a knowledge doc and link.

**When an Open idea ships** — APPEND to **Implemented Ideas**; flip
Open Status to `Implemented YYYY-MM-DD`. Then APPEND to
**Integration Plan Update Log** with the plan consequence.

**When an Open idea is rejected** — APPEND to **Rejected /
Deferred Ideas** with Rationale; flip Open Status.

**When a deferred idea reactivates** — prepend a NEW Open entry
citing the deferred one; flip the deferred entry's Status to
`Reactivated YYYY-MM-DD <new-entry>`.

Nothing is lost. Every idea has a trail from speculation to
disposition.

## 2026-04-29 — Inverted-pyramid awareness streaming via CausalEdge64 through SPO+COCA→CAM_PQ
**Status:** Open
**Priority:** P2
**Scope:** @savant-research cognitive-shader-driver thinking-engine domain:streaming domain:awareness

When weight rows stream through the inverted pyramid (L4 16384² → L1 64²),
can the BF16 mantissa awareness (Column F `AwarenessColumn`, per
`bindspace-columns-v1.md`) flow through CausalEdge64 (Column D) at each
fold step — so awareness-annotated edges emit without a separate pass?

SPO 2³ + COCA → CAM_PQ is one pipeline (CAM_PQ Semantic CLAM trains
from COCA vectors). The question is not "which encoding wins" but whether
the awareness sidecar (BF16 mantissa quality → u8 per word) survives
the pyramid compression and produces meaningful CausalEdge64 updates
(frequency/confidence/Pearl 2³ mask) at each resolution level.

Routes through `shader-lab` Lab infra. Test infrastructure exists:
`polarquant_hip_probe.rs`, `turboquant_correction_probe.rs`, Phase 0
DTOs (`WireSweep`, `WireCalibrate`, `WireTokenAgreement`).

Cross-ref: `bindspace-columns-v1.md` (Column D/F), `causal-edge/src/edge.rs`,
`BGZ_HHTL_D.md`, `codec-sweep-via-lab-infra-v1.md`.

## 2026-04-29 — Probe P1: γ-phase-offset ranking discrimination
**Status:** Implemented 2026-04-29 (this PR)
**Priority:** P1
**Scope:** @savant-research jc bgz-tensor domain:probe-queue domain:codec

Execute Probe P1 from `bf16-hhtl-terrain.md` queue (status: NOT RUN). Tests
Constraint C3 directly: γ+φ as pre-rank discrete selector should produce
*different* rankings for different offsets on the same base codebook. If
yes (ρ between rankings differs by >0.01 across offsets) — γ+φ pre-rank
selector is VALID, Dupain-Sós discrepancy property holds. If no (ρ identical)
— γ+φ joins the dead post-rank regime as a DEAD axis.

Implementation form: jc-style probe (pure Rust, zero deps, ~250 lines).
Synthesize plausible 256-entry codebook, apply 4 γ-phase-offset shifts,
rank-by-distance under each, compute pairwise Spearman ρ. PASS if any
two offsets produce ρ < 0.99 (rankings meaningfully differ). FAIL if all
pairwise ρ > 0.999 (offsets are no-ops).

Result feeds back into `bf16-hhtl-terrain.md` Probe Queue as P1 status
update (NOT RUN → PASS or FAIL). On FAIL, downstream consequence: γ+φ
encoding strategy needs revision; CONJECTURE label on existing γ-related
architecture stays.

Cross-ref: `.claude/knowledge/bf16-hhtl-terrain.md` Probe Queue P1,
Constraint C3, `crates/bgz-tensor/src/gamma_phi.rs`,
`crates/bgz-tensor/src/gamma_calibration.rs`.
## 2026-04-29 — Safetensor-Streaming als ndimensionale Bedeutungsakkumulation
**Status:** Open
**Priority:** P2
**Scope:** @savant-research @palette-engineer bgz-tensor learning domain:hydration domain:cascade

Stream a safetensor (1B–70B params) tile-by-tile through the existing
HHTL cascade instead of loading into memory. Per tile: Hadamard-rotate
(`fractal_descriptor`), extract Σ, propagate via EWA-sandwich (PR #289),
accumulate in `holograph::width_16k::SchemaSidecar` Block 14/15. Estimated
3.8 min for 7B model based on Pillar 6 measured 2 ms/sandwich latency.
**CONJECTURE** — depends on Probe M2 / P3 (4096 terminal buckets correlate
with COCA vocabulary?) being PASS before tile-streaming approach is
guaranteed information-preserving.

Cross-ref: `IDEA_JOURNAL_2026_04_29_STREAMING_HYDRATION.md` (full context),
`bf16-hhtl-terrain.md` probe queue P3, `cognitive-shader-architecture.md`
(weights-as-seeds doctrine).

## 2026-04-29 — Family-Bounds als globale fraktale Codierung (Hypothesis Test)
**Status:** Open
**Priority:** P3
**Scope:** @savant-research bgz-tensor domain:fractal domain:hypothesis-test

Hypothesis: gesamtheit aller HighHeelBGZ family bounds bildet selbst-
ähnliche Hierarchie kodierbar als Fraktal mit on-demand decoding statt
vollständiger Materialisierung. **CONJECTURE** — `fractal_descriptor`
misst Selbst-Ähnlichkeit *pro Row*, nicht *global*. Vorbedingung:
Diagnostik-Probe ob globale Fraktalität existiert. PASS-Kriterium:
Hurst ≠ 0.5, fraktale Dim > 1, Spektrum-Breite > 0 auf der Verteilung
der family bounds. FAIL: Idee verworfen, lokale per-Row-Fraktalität ist
nicht globale Eigenschaft.

Cross-ref: `IDEA_JOURNAL_2026_04_29_STREAMING_HYDRATION.md`,
`fractal-codec-argmax-regime.md`, `endgame-holographic-agi.md`.

## 2026-04-29 — Pillar 7 Front-to-Back α-Akkumulation (LIKELY-REDISCOVERY)
**Status:** Open
**Priority:** P3
**Scope:** @savant-research jc bgz-tensor domain:cascade domain:probe

Apply 3DGS front-to-back α-blending with early-termination (`if α_acc > 0.95: break`)
to HHTL cascade. KS Pillar 5+ would certify that omitted sources fall
within concentration bound. **CONJECTURE / LIKELY-REDISCOVERY** —
`bgz-tensor::cascade` already implements HHTL (HEEL/HIP/TWIG/LEAF) with
metric-induced sparsity, which is a form of early-termination already.
Re-filing this pillar specifically should investigate whether it adds
α-blending novelty over existing cascade or duplicates known terrain.
Read `cascade.rs` + `attention.rs` headers BEFORE building.

Cross-ref: `IDEA_JOURNAL_2026_04_29_FUTURE_PILLARS.md`,
`crates/bgz-tensor/src/cascade.rs`, `crates/bgz-tensor/BGZ_HHTL_D.md`.

## 2026-04-29 — Pillar 8 Adaptive Densification für Σ-Codebook
**Status:** Open
**Priority:** P2
**Scope:** @palette-engineer @family-codec-smith jc bgz-tensor domain:codebook domain:adaptive

3DGS-style split (high error + many edges) and prune (low assignment count)
operations on the Σ-codebook from PR #288 (R² = 0.9949). Total k=256 stays
constant; codebook adapts to actual edge distribution online. **CONJECTURE** —
heuristic could oscillate vs converge. Pre-condition: probe must demonstrate
monotonic R² improvement over 50 densification passes. Builds on the
already-merged sigma_codebook_probe.

Cross-ref: `IDEA_JOURNAL_2026_04_29_FUTURE_PILLARS.md`, PR #288
(sigma_codebook_probe), KS Pillar 5+ for convergence guarantee.

## 2026-04-29 — Pillar 9 SH-Koeffizienten als Thinking-Style-Manifold
**Status:** Open
**Priority:** P3
**Scope:** @cognitive-shader-driver learning bgz-tensor domain:cognitive-style domain:architecture

Replace categorical thinking_style (analytical/creative/focused) with
continuous SH-coefficient manifold evaluated against query view-direction.
DZ Pillar 5++ already certifies the underlying Hilbert-space CLT.
**CONJECTURE — TOUCHES PRODUCTION CODE.** Would modify
`learning::cognitive_styles` and `awareness_dto::ResonanceDto::ThinkingStyle`.
Pre-condition: explicit architecture decision required before any
implementation — not a pure-math pillar like 5+/5++/6, but an actual
substrate behavior change. Hold until that decision is made.

Cross-ref: `IDEA_JOURNAL_2026_04_29_FUTURE_PILLARS.md`,
`cognitive-shader-architecture.md`, DZ Pillar 5++ (PR #287).

## 2026-04-19 — FP_WORDS = 256 (supersede the 160 plan)
**Status:** Open
**Priority:** P1
**Scope:** @container-architect @truth-architect ndarray domain:vsa domain:codec

Current: `FP_WORDS = 157`  (10,048 bits, 5-word remainder on AVX-512)
Planned (H6 harvest): `FP_WORDS = 160`  (10,240 bits, SIMD-clean)
**Proposed: `FP_WORDS = 256`**  (16,384 bits, cache-line-perfect, matches `Container<[u64; 256]>`)

**Why 256 over 160:**

- LanceDB `FixedSizeList<UInt8, 2048>` = 2 KB per row = 16,384 bits already.
  Padding 157 → 256 in Container currently wastes 99 u64 per fingerprint (62%).
- Container primitive is already `[u64; 256]`; unifying `FP_WORDS` with it
  means zero padding, zero remainder loops at any SIMD level, cache-line
  alignment guaranteed (2 KB / 64 B = 32 cache lines, every level clean).
- VSA capacity: Plate's bound rises ~1.6× (bundled-items-per-fingerprint
  capacity ~1,500 → ~2,400 at error < 1%).
- No rebake of stored fingerprints needed — Container was already 256 wide.

**Cost:** ~30 LOC in `ndarray::hpc::vsa` constants + test updates;
docs shift "10k VSA" language → "16k VSA". Plate's capacity math re-tune.

**Supersedes:** TECH_DEBT entry "FP_WORDS = 157 (not 160); SIMD remainder
loops remain" — the 160 plan was the right direction, 256 is the correct
destination.

**Cross-ref:** `.claude/knowledge/cross-repo-harvest-2026-04-19.md` H6,
`.claude/board/TECH_DEBT.md` FP_WORDS entry. Container layout in
`lance-graph-contract::cam::Container`.

## 2026-04-19 — CORRECTION-OF 2026-04-19 FP_WORDS = 256 (supersede the 160 plan)
**Status:** Open
**Priority:** P1
**Scope:** @container-architect @truth-architect ndarray domain:vsa domain:codec

The prior entry conflated **two distinct substrates** and used
"10,000-D binary VSA" framing that must be eliminated from the workspace.

### Two substrates (never collapse them again)

1. **Hamming binary fingerprint** — `Container<[u64; 256]>` = 16,384
   BITS = **2 KB**. For popcount-Hamming queries. **Not VSA.** FP_WORDS
   going from 157 → 256 applies here.

2. **VSA superposition substrate** — 16,384 DIMENSIONS × float.
   For bind / bundle / permute / unbind. **Never binary.**

   | Encoding | Bytes / fingerprint | LanceDB column |
   |---|---|---|
   | `Vsa16kF32` (lossless baseline) | **64 KB** | `FixedSizeList<Float32, 16384>` |
   | `Vsa16kBF16` | **32 KB** | `FixedSizeList<BFloat16, 16384>` |
   | `Vsa16k` u8 × 5-lane | **80 KB** | struct of 5 × `FixedSizeList<UInt8, 16384>` |
   | `Vsa16k` BF16 × 5-lane | **160 KB** | struct of 5 × `FixedSizeList<BFloat16, 16384>` |

   Current `Vsa10kF32` = 10,000 × f32 = 40 KB is the legacy narrower
   size. Move to 16,384-D.

### Governance: ban "10,000 binary" framing

**There shall be zero occurrences of "10,000-D binary VSA" / "10,000-bit
VSA" in any `.claude/*`, knowledge doc, skill doc, or board file.**
Those phrases collapse two distinct objects. When writing about:

- Binary fingerprint: say "16,384-bit Hamming fingerprint" / "2 KB
  Container" — never "VSA".
- VSA substrate: say "16,384-D float VSA (64 KB lossless / 80 KB u8-5-lane
  / 160 KB BF16-5-lane)" — never "binary", never "10k".

### Tasks (follow-up PR, not this one)

1. Rename `CrystalFingerprint::Vsa10kF32` → `Vsa16kF32` and
   `Vsa10kI8` → `Vsa16kI8` in `lance-graph-contract::crystal`.
2. Re-address role-key slices from [0..10000) → [0..16384) in
   `lance-graph-contract::grammar::role_keys`. Maintain disjoint
   slices; scale each segment proportionally (e.g., SUBJECT 2000 → 3200).
3. Update storage contracts to `FixedSizeList<Float32, 16384>` and
   the 5-lane struct variant. LanceDB needs no patching — both are
   native.
4. Sweep 21 lance-graph + 7 ndarray files for "10,000" / "Vsa10k*"
   / "10 000-D" / "10K VSA" → rename or reclassify. Exclude
   legitimate uses (query limits, sample counts, dollar amounts,
   speedup ratios, scale factors).

**Supersedes:** 2026-04-19 IDEAS entry "FP_WORDS = 256 (supersede the
160 plan)" — that entry was correct for the binary Hamming substrate
but mislabeled the VSA as "16,384 bits". The VSA dimension is 16,384
FLOAT, not bits.

## 2026-04-19 — REFINEMENT-OF 2026-04-19 CORRECTION-OF FP_WORDS scope
**Status:** Open
**Priority:** P2
**Scope:** @integration-lead domain:vsa

Scope the "no 10000-D VSA" ban to the three contexts where it is
LEGITIMATELY in use and must be preserved:

1. **Grammar prototype** — `lance-graph-contract::grammar::{role_keys,
   context_chain}`. Role-key slices `[0..10000)` are shipped in PR #210.
   Rename to 16384-D is a follow-up that must re-scale all slice
   boundaries proportionally; until that PR lands, 10,000-D addressing
   stays in grammar docs.
2. **Quantum prototype** — `CrystalFingerprint::Vsa10kF32` holographic
   residual mode (`crystal-quantum-blueprints.md`). Quantum-mode docs
   keep 10,000-D naming until the rename PR.
3. **Ladybug-rs / bighorn fresh imports** — PRs #200-203 brought the
   cognitive stack + CognitiveShader + BindSpace at 10,000-D. Known
   memory cost (see TECH_DEBT "Ladybug 10000-D memory blowup"). Do not
   rewrite these imports; migrate as part of the ladybug → contract
   consolidation PR.

**Elsewhere** (epiphanies, session handovers, OSINT plans, calibration
docs, prompts not in the above scopes): strip 10,000-D / Vsa10k*
references — they propagate the legacy substrate into contexts where
only 16,384-D is relevant.

**Files in-scope (keep as-is):**
- `.claude/plans/elegant-herding-rocket-v1.md` (grammar + quantum)
- `.claude/knowledge/crystal-quantum-blueprints.md` (quantum)
- `.claude/knowledge/integration-plan-grammar-crystal-arigraph.md` (grammar)
- `.claude/knowledge/linguistic-epiphanies-2026-04-19.md` (grammar)
- `.claude/knowledge/endgame-holographic-agi.md` (quantum / holographic)
- `.claude/prompts/session_ndarray_migration_inventory.md` (i8 10000D
  transient accumulation layer is the ladybug-import artifact)
- `.claude/board/PR_ARC_INVENTORY.md` (historical record of #208-#210)

**Files out-of-scope (sweep-candidate for rename / restatement):**
- `.claude/board/LATEST_STATE.md` — snapshot says `Vsa10kI8/F32` in
  CrystalFingerprint; append correction row naming the target
  (`Vsa16kI8/F32`) when rename PR lands.
- `.claude/prompts/session_deepnsm_cam.md` — "10,000 bits each
  (= Base17 compatible)" is a binary-VSA confusion; correct.
- `.claude/board/EPIPHANIES.md` — "10,000-D f32 VSA is lossless under
  linear sum" entry from another session — keep as historical record;
  append correction that the target is 16,384-D.

**Acknowledges:** the prior CORRECTION-OF entry framed the ban as
workspace-wide; it is not. Three scopes preserve 10,000-D legitimately
until the coordinated rename PR lands.

## 2026-04-19 — REFINEMENT-2 HDC substrate is FP16 / BF16, not FP32
**Status:** Open
**Priority:** P1
**Scope:** @container-architect @truth-architect domain:vsa domain:codec domain:memory

The prior CORRECTION-OF + REFINEMENT-OF entries assumed f32 as the
HDC baseline. Correction: **HDC superposition substrate is FP16 (or
BF16), not FP32.** Bundle-accumulation magnitudes stay in half-precision
range; f32 only buys ceremony.

**Size table (corrected):**

| Substrate | Per-row bytes |
|---|---|
| 1,024-D Jina v3 (FP16) | 2 KB |
| 1,536-D OpenAI text-embedding-3-small (FP16) | 3 KB |
| 3,072-D Upstash Vector cap (FP16) | 6 KB |
| **10,000-D HDC (current, FP16)** | **20 KB** |
| 10,000-D HDC (legacy f32 naming) | 40 KB ← `Vsa10kF32` today |
| **16,384-D HDC target (FP16)** | **32 KB** |
| 16,384-D HDC × u8 5-lane | 80 KB |
| 16,384-D HDC × BF16 5-lane | 160 KB |

**Revised memory math for the ladybug 700-1100 MB blowup:**

- At f32 (40 KB/row): observed 700-1,100 MB = ~17-27 K live rows.
- **Had it been FP16 (20 KB/row): same population = 350-550 MB.**
- 16k × FP16 (32 KB/row): same population = 560-880 MB — **cheaper
  than the current f32 state**, not worse.

The 16k rename is memory-positive IF paired with f32 → FP16 migration.
Without the precision drop, 16k × f32 (64 KB/row) does inflate the
problem. The coupled change is the right design.

**Architectural constraint (why LanceDB, not a vector-db SaaS):**

Commercial managed vector DBs cap at ≤ 3072 dimensions (Upstash).
Pinecone, Weaviate, Qdrant — all optimize for 768-3072 dense
embeddings. HDC substrate at 16,384-D is an order-of-magnitude wider
and cannot live in those systems. LanceDB's `FixedSizeList<BFloat16,
16384>` is the only viable column type across OSS + managed
offerings. **This is why lance-graph is The Spine, not a plug-in.**

**Updated rename scope for the follow-up PR:**

1. Type rename: `CrystalFingerprint::Vsa10kF32` → `Vsa16kBF16`
   (not `Vsa16kF32`). f32 variant retires.
2. Role-key slices re-address `[0..10000)` → `[0..16384)`.
3. Storage contract: `FixedSizeList<BFloat16, 16384>` as the canonical
   HDC column; 5-lane struct for multi-representation workloads.
4. Compute: preserve f32 accumulation internally where numerical
   stability matters (unbundle / unbind hot path), round-trip via BF16
   for storage.

**Supersedes:** prior CORRECTION-OF entry's "Vsa16kF32 (lossless
baseline): 64 KB" line. The lossless baseline is BF16 at 32 KB.

## 2026-04-19 — lance-graph-cognitive refactor: dedup + merge + excise
**Status:** Open
**Priority:** P2
**Scope:** @integration-lead @container-architect domain:cognitive domain:refactor

26,240 LOC across 11 modules, yesterday's ladybug-rs harvest staged
here. Not wholesale duplicate of other crates — it's the complementary
cognitive layer sitting above `lance-graph::graph::spo` (store) and
`lance-graph-contract::{grammar,crystal}` (primitives). Needs targeted
cleanup, not deletion.

**Keep in place (canonical cognitive-layer impl):**

- `grammar/` — `GrammarTriangle` (NSM × Causality × Qualia); plan D3
  explicitly calls it (`.claude/plans/elegant-herding-rocket-v1.md`).
- `spo/` — Crystal layer: `sentence_crystal`, `context_crystal`,
  `gestalt`, `meta_resonance`, `cognitive_codebook`. Sits on top of
  the SPO store + contract's `CrystalFingerprint` enum.
- `spectroscopy/` — detector 511 + features 408 LOC, standalone
  unique cognitive-spectroscopy work.

**Merge into active crates (if feasible):**

- `search/temporal.rs` (187 LOC) → `lance-graph-planner::strategy`
  (temporal search as a strategy, not a separate module).
- `cypher_bridge.rs` → check overlap with `lance-graph::parser`;
  merge or retire.

**Inspect and decide DTO vs excise:**

- `fabric/` — protocol surface? If yes → move to contract. If no →
  keep or excise.
- `world/` — world model, likely DTO. If yes → move to contract
  (parallel to `state_classification_pillars` already there).
- `container_bs/` — BindSpace container. If DTO → move to contract
  OR let ada-rs consume through contract. If stub → excise.

**Excise:**

- `learning/` — empty stub inside lance-graph-cognitive (distinct
  from the standalone `crates/learning/` DTO crate which is a
  different thing). Delete.
- `wip` feature-flagged modules — finish or excise, not both.
- `core_full/` — catch-all; decompose into themed modules or
  migrate contents into the modules above.

**Cost:** ~1 week refactor PR. Zero functional change; contract
compliance improves, dependency graph tightens. Contract-adoption
rule from CLAUDE.md (§Current Status In-Progress) is the governing
principle: public surface through contract, implementations behind
traits.

**Cross-ref:** TECH_DEBT "ladybug-rs retired — ada-rs + lance-graph
exclusively" (2026-04-19). Active plan:
`.claude/plans/elegant-herding-rocket-v1.md` D3 depends on
lance-graph-cognitive's grammar module staying put.

## 2026-04-19 — CORRECTION-OF 2026-04-19 lance-graph-cognitive refactor
**Status:** Open

Remove all ada-rs mentions from the prior entry — ada-rs is documented
only in ada-rs, not here.

Correction: the contract surface for cognitive DTOs **already exists** —
it shipped in PR #206 (Pumpkin NPC framed: state classification pillars
+ shader-driver endpoints). The lance-graph-cognitive refactor is about
cleaning up yesterday's messy imports against that EXISTING contract, not
creating new traits.

Replace "let ada-rs consume through contract" → "exposed through
existing contract from PR #206". Replace "move to contract" in
fabric/world/container_bs bullets → "check if PR #206 contract already
covers it; if yes, delete the import; if no, extend contract via Pumpkin
framing".

## 2026-04-19 — Fractal round-trip codec: phase+magnitude preservation
**Status:** Open (research)
**Priority:** P3
**Scope:** @cascade-architect domain:codec domain:fractal

Follow-on to the fractal-leaf CORRECTION (EPIPHANIES 2026-04-19).
The unsolved codec problem:

**Encode both phase and magnitude in fractal form so that decode is
a usable round-trip (not just a statistical twin).**

Pure fractal parameters (D, w, H, σ) reconstruct a *statistical twin* —
same shape, different bits. That's argmax-usable for random queries
(Meyer cardiac-FD analogy), but loses exact inner products. Two rows
with same (D, w, H) produce indistinguishable argmax rankings, which
is a feature for compression but means per-row identity is gone.

Round-trip requires pinning enough reference points that fractal
interpolation fills between them faithfully. Candidate recipe:

1. Hadamard-rotate row → coefficients c[0..n).
2. Sample at 17 golden-step positions → Base17 anchors (34 bytes).
3. Compute fractal params of the full sequence → Descriptor (7 bytes).
4. Decode: generate fractal interpolation that matches (D, w, H) AND
   passes through the Base17 anchor points with correct signs +
   magnitudes. Fractal-interpolation-between-samples.
5. Inverse Hadamard → reconstructed row.

This binds the existing workspace primitives (Base17 golden-step,
Stacked samples, fractal descriptor) into a single round-trip codec
where:
- Base17 carries the PHASE ANCHORS (sign + coarse magnitude at 17
  golden positions).
- FractalDescriptor carries the SHAPE (D, w, σ, H) for interpolation.
- Combined: 34 + 7 = 41 bytes/row, self-similar reconstruction between
  anchors, exact at anchors.

Open research questions:
- Does fractal interpolation actually converge to something close to
  the original between anchor points? Iterated Function System theory
  says yes for self-similar sequences; empirical for Qwen3 unknown.
- Phase half (sign-sequence fractal) still needs its own probe.
- How to parameterize the sign flips between anchors without storing
  them bit-by-bit? Barnsley fern-style IFS over sign space?

All gated behind `lab` feature until the round-trip math works.
Not a production codec priority until the two unmeasured probes
(sign-sequence fractal CoV, fractal-interp-between-samples fidelity)
return positive.

Cross-ref: fractal-codec-argmax-regime.md, EPIPHANIES 2026-04-19
CORRECTION, PR #216 magnitude-only half.

## 2026-04-19 — Fractal codec validation path: use codec_rnd_bench + ICC_3_1
**Status:** Open (operational)
**Priority:** P2
**Scope:** @cascade-architect domain:codec domain:psychometry

Existing infrastructure (no new tooling needed):

**`crates/bgz-tensor/src/quality.rs`** (shipped):
- `spearman` · `pearson` · `kendall_tau` · `icc_3_1` · `cronbach_alpha`
- `mae` · `rmse` · `top_k_recall` · `bias_variance`

**`crates/thinking-engine/examples/codec_rnd_bench.rs`** (shipped):
- Loads 128 rows from safetensors
- Computes ground-truth pairwise cosines
- Runs each registered codec through the 10-metric suite
- Outputs markdown table (see `bench_qwen3_tts_62codecs.md` / `bench_gemma4_e2b_62codecs.md`)

**Correct fractal validation** (replaces the hand-rolled CoV probe):

1. Implement `FractalCodec::decode(anchors: Base17, desc: FractalDescriptor) -> Vec<f32>`
   - Fractal interpolation between 17 golden-step anchor points
   - Shape constrained by (D_mag, w, H_mag, D_phase, σ)
   - IFS / wavelet-interp / similar — this is the "genius" piece
2. Register as `FractalCodec(41 B)` candidate in codec_rnd_bench.rs
3. Run:
   ```
   cargo run --release --features lab \
     --manifest-path crates/thinking-engine/Cargo.toml \
     --example codec_rnd_bench -- /path/to/Qwen3-8B/shard.safetensors
   ```

Output: markdown row with ICC_3_1 + Cronbach's α + Spearman ρ + Pearson r
+ top-5 recall vs ground truth. Direct comparison against the existing
67-codec sweep (I8-Hadamard leader at 9 B, adaptive codec, etc.).

**Gates:**
- ICC_3_1 ≥ 0.95 on k_proj @ 41 B/row → fractal codec beats I8-Hadamard on
  argmax-rank reliability (real argmax-wall crack, measurable).
- ICC ∈ [0.85, 0.95] → useful hybrid layer, not standalone winner.
- ICC < 0.85 → fractal codec inferior; the unpublished negative.

All gated behind `lab` feature. Bench-only, never main. Endpoint already
has ICC / Cronbach / Spearman — no new dependencies. The only missing
code is the decode function.

Cross-ref: EPIPHANIES 2026-04-19 fractal-leaf CORRECTION.
`crates/bgz-tensor/src/quality.rs` lines 47/279/362. `codec_rnd_bench.rs`
for the bench structure + existing codec registration pattern.

## 2026-04-19 — Zipper codec: phase + magnitude multiplexed in single bgz17 container
**Status:** Open (architecture correction)
**Priority:** P2
**Scope:** @container-architect @cascade-architect domain:codec domain:phi

Supersedes prior "triple-channel matryoshka" proposal. Per user +
existing `.claude/knowledge/phi-spiral-reconstruction.md` § "family
zipper" concept: the bgz17 container was always designed to carry
phase-only in ~48-64 active bits of 16384. The "halo" (~16,320 bits)
is not waste — it's available storage for a MAGNITUDE stream
interleaved at a different φ-stride.

**Corrected architecture — single-container zipper:**

| Stream | Stride | Positions carried | Role |
|---|---|---|---|
| Phase | round(N / φ) ≈ N·0.618 | ~48-64 | bgz17 container active bits |
| Magnitude | round(N / φ²) ≈ N·0.382 | ~48-64 | magnitude samples in the halo |
| Halo-remainder | unused positions | ~16,200 | structural / ECC / future |

Both strides are maximally-irrational → neither locks into Hadamard
butterfly frequencies → both get the anti-moiré ("X-Trans sensor")
property. Their coincidences are themselves at φ-ratios so mutual
aliasing is "hidden moiré" — dispersed below visibility.

**Zeckendorf property:** every integer has a unique non-adjacent
Fibonacci decomposition. Two non-adjacent Fibonacci indices give
naturally-non-colliding strides — the zipper is not hand-tuned, it's
mathematical.

**Truncation hierarchy (matryoshka property preserved):**

- Read phase stride only → Base17-level coarse codec (34 B signal)
- Read phase + magnitude strides → dual-stream decoder (~70 B signal)
- Read halo remainder for ECC → error-corrected reconstruction

Each level is a valid decode — no separate encoder/decoder pair, just
different depths of the stride-aware reader on the same container.

**Consequences (advantages over 3-channel):**

- Storage: 1 container (16384 bits / 2 KB), not 3 separate fields.
- Halo density: ~0.3% → ~0.6% signal (2× utilization).
- Decoder: one stride-aware reader, not 3 parallel readers.
- Matches existing bgz17 workspace design (family-zipper was the
  intended completion).

**Implementation path:**

1. `bgz17::zipper_encode(row)` — extract phase stream (existing)
   + magnitude stream (new, at φ² stride) → pack into 16384-bit
   container.
2. `bgz17::zipper_decode(container, level)` — stride-aware reader;
   `level` = {Phase, PhaseAndMag, Full}.
3. Wire `ZipperCodec` as `CodecCandidate` in `codec_rnd_bench.rs`.
   Measure ICC_3_1 at each truncation level against Qwen3 q_proj.
4. Gate behind `lab` feature until ICC gates pass.

**Predicted gate:**

- Zipper phase-only (Base17 equivalent): ~same as current Base17
  ICC 0.024 on q_proj (it's the same encoding, just re-addressed).
- Zipper phase+mag: hopefully > 0.3 — if magnitude stream carries
  independent discriminative info vs phase alone, the blend doesn't
  destroy signal (unlike the fractal-magnitude blend that produced
  ICC −0.49). Key test: magnitude stream bits must correlate with
  ground truth differences, not halo noise.

If zipper phase+mag achieves ICC ≥ 0.8 on q_proj at 2 KB/row → near-
lossless codec. If ~0.3-0.5 → useful hybrid. If ≤ 0.1 → the halo
positions also lack per-row discrimination and the "magnitude in halo"
hypothesis fails empirically (which would be a third negative,
narrowing the codec design space further).

Cross-ref: `.claude/knowledge/phi-spiral-reconstruction.md`
§ "family zipper". EPIPHANIES 2026-04-19 fractal-leaf NEGATIVE
entries. IDEAS 2026-04-19 "Fractal round-trip codec" (superseded by
this — single-container zipper is cheaper than triple-channel).
bgz17 crate as the substrate.

---

## 2026-05-05 — Future-work items extracted from PRs #244–#335

> Items below are ONLY those the PR author EXPLICITLY named as future work, "could do", "follow-up", "next PR", or "out of scope". No inference. Each item cites the PR.

---

### IDEA-B1-HARDWARE-BACKENDS — AMX/MKL hardware backends for sigma_propagation (PR #322)

**Status:** Reshaped 2026-09-05 — AMX/MKL rejected for the 2×2 kernel (shape mismatch); superseded by the `F64x8` batched kernel, plan `open-ideas-fetch-v1.md` §3 (`D-OIF-4`/`D-OIF-5`)
**Priority:** P3
**Source:** PR #322 explicit "What this PR does NOT do"
**Author's words:** "No hardware backends (AMX/MKL via ndarray #119/#121). That's B1.5 follow-up."

---

### IDEA-PILLAR7-ALPHA-ACCUMULATION — Pillar 7: Front-to-Back α-accumulation with Early-Termination (PRs #289, #291)

**Status:** Open 2026-05-05 (partially implemented as B5 in PR #324)
**Priority:** P2
**Source:** PR #289 (Pillar 6 out-of-scope section), PR #291 (idea journal)
**Author's words (PR #289):** "Pillar 7: Front-to-Back α-Akkumulation mit Early-Termination — direkte Anwendung von Pillar 6 + Pillar 5+ auf HHTL-Cascade-Beschleunigung. 60-90% Compute-Ersparnis."
**Note:** PR #324 shipped AlphaFrontToBack MergeMode (B5); Pillar 7 proof-in-code still deferred.

---

### IDEA-PILLAR8-ADAPTIVE-DENSIFICATION — Pillar 8: Adaptive Densification for online Σ-codebook learning (PRs #288, #291)

**Status:** Open 2026-05-05
**Priority:** P2
**Source:** PR #291 (idea journal), PR #288 (sigma codebook probe)
**Author's words (PR #291):** "Pillar 8 — Adaptive Densification für Online-Codebook-Lernen. Wendet an: KS Theorem 1 + sigma_codebook_probe (#288, R²=0.9949). Codebook wird selbst-verbessernd ohne Container-Wachstum. Split/Prune-Mechanik, ~250-300 Zeilen. Risiko: Split/Prune-Heuristik könnte oszillieren."

---

### IDEA-PILLAR9-SH-THINKING-MANIFOLD — Pillar 9: SH-coefficients as continuous Thinking-Style manifold (PR #291)

**Status:** Open 2026-05-05 — HOLD until explicit architecture decision (touches production code)
**Priority:** P3
**Source:** PR #291 (idea journal), PR #292 (TOUCHES PRODUCTION CODE tag added)
**Author's words (PR #291):** "Pillar 9 — SH-Koeffizienten als kontinuierliche Thinking-Style-Achse. Wendet an: Düker-Zoubouloglou Hilbert-Raum CLT. Substrat-Impact: kontinuierliche Thinking-Style-Mannigfaltigkeit statt kategorial. Berührt produktiven Code (`learning::cognitive_styles`) — braucht explizites Go-Ahead VOR Implementierung."

---

### IDEA-SAFETENSOR-STREAMING — Safetensor streaming as n-dimensional meaning accumulation (PR #290)

**Status:** Open 2026-05-05
**Priority:** P2
**Source:** PR #290 (idea journal)
**Author's words:** "Modelle (1B–70B params) Tile-für-Tile durch die Pipeline streamen statt vollständig laden. Pro Tile: Hadamard-rotieren, Σ extrahieren, EWA-Sandwich propagieren, in SchemaSidecar Block 14/15 akkumulieren. 7B-Modell ≈ 3.8 min Streaming-Zeit."

---

### IDEA-FRACTAL-CODEC — Family-Bounds as global fractal coding/decoding (PR #290)

**Status:** Open 2026-05-05 — CONJECTURE, requires diagnostic probe first
**Priority:** P3
**Source:** PR #290 (idea journal), PR #292 (CONJECTURE tag)
**Author's words:** "Das gesamte Substrat wird on-demand fraktal dekodiert statt vollständig materialisiert. Voraussetzung: globale Selbst-Ähnlichkeit der family bounds. Status: spekulativ. Globale Fraktalität ist eine Hypothese, kein gemessener Fakt."

---

### IDEA-INVERTED-PYRAMID-AWARENESS — Inverted-pyramid awareness streaming via CausalEdge64 (PR #299)

**Status:** Open 2026-05-05
**Priority:** P2
**Source:** PR #299 (replacement IDEAS.md entry after revert)
**Author's words:** "Open: inverted-pyramid awareness streaming via CausalEdge64 durch SPO+COCA→CAM_PQ pipeline."

---

### IDEA-CAUSAL-EDGE-TENSOR-SIDECAR — CausalEdgeTensor as 9-byte sidecar (CausalEdge64 + 1 byte Σ index) (PR #288)

**Status:** Implemented-in-part 2026-09-05 — the 1-byte index shipped as a SoA column (`mailbox_soa.rs:133`, `bindspace.rs:58`), NOT as a sidecar; the codebook it indexes is OPEN, plan `open-ideas-fetch-v1.md` §4 (`D-OIF-2`/`D-OIF-3`)
**Priority:** P2
**Source:** PR #288 (sigma codebook probe conclusion)
**Author's words:** "Mit diesem Probe-Resultat kann jetzt `CausalEdgeTensor`-Variante als 9-Byte-Sidecar (`CausalEdge64` + 1 Byte Σ-Codebook-Index) entworfen werden, ODER äquivalent über Schemasidecar Block 14/15. Caller-Wahl, beide architektonisch tragbar."

---

### IDEA-PILLAR5PP-OPERATOR-G — Pillar 5++ with Hermite rank ≥ 2 (operator G ≠ identity) (PR #287)

**Status:** Open 2026-05-05
**Priority:** P3
**Source:** PR #287 (out-of-scope section)
**Author's words:** "Operator G ≠ identity (Hermite rank ≥ 2) — kann als Erweiterungs-Test in einem späteren PR."

---

### IDEA-PROPAGATE-HOLOGRAPH-RESONANCE — propagate() in holograph::resonance (Gauss-convolution operator) (PRs #286, #287, #289)

**Status:** Open 2026-05-05
**Priority:** P2
**Source:** PRs #286, #287, #289 (each names this as out-of-scope)
**Author's words (PR #289):** "`propagate()` in `holograph::resonance` — orthogonal zur Encoding-Frage; wartet auf Architektur-Entscheidung."

---

### IDEA-ASYNC-PIPELINE-DAG — Async fan-out executor for PipelineDag (PR #300)

**Status:** Open 2026-05-05
**Priority:** P2
**Source:** PR #300
**Author's words:** "Synchronous-only executor; async fan-out is an explicit follow-up (documented in module doc)."

---

### IDEA-POLICY-HASH-UDF — policy_hash_v1 UDF registration (PR #301)

**Status:** Superseded 2026-09-05 (ruling A) — the DataFusion masking path has no deployed consumer and the operator ruled DataFusion out of planning; retirement plan in `open-ideas-fetch-v1.md` §2 (`D-OIF-1`); `D-OIF-1-DEC` withdrawn
**Priority:** P2
**Source:** PR #301
**Author's words:** "`NotYetWiredHashUdf` binds at plan time, returns `NotImplemented('policy_hash_v1 UDF not yet registered')` at execute. Plans build; execution fails loud."

---

### IDEA-TRANSCODE-GEO-FILE-IMAGE — Geo/File/Image typed reconstruction in triples_to_batch (PR #316)

**Status:** Open 2026-05-05
**Priority:** P3
**Source:** PR #316
**Author's words:** "`Geo` / `File` / `Image` typed reconstruction — round-4 candidates (collapse to `Utf8` today)."

---

### IDEA-TRANSCODE-ASYNC-RESOLVER — Async resolver for triples_to_batch_with_resolver (PR #316)

**Status:** Open 2026-05-05
**Priority:** P3
**Source:** PR #316
**Author's words:** "Async resolver — round-5 (for resolvers that hit a remote store)."

---

### IDEA-PILLAR5PLUS-HIGHER-DIM-SPD — Higher-dim SPD (3×3, n×n) for Pillar 6 logic (PR #289)

**Status:** Open 2026-05-05
**Priority:** P3
**Source:** PR #289
**Author's words:** "Higher-dim SPD (3×3, n×n) — Pillar 6 Logik erweitert sich monoton."

---

### IDEA-FMT-TIER-B-STANDALONE — Per-crate rustfmt.toml overrides + mass-reformat (PR #329)

**Status:** Open 2026-05-05
**Priority:** P3
**Source:** PR #329 (workspace-wide audit)
**Author's words:** "Path A (low): Add per-crate `rustfmt.toml` overrides where authors want one-line accessors / table-aligned literals [...] and then run `cargo fmt --write` per crate. Lets the author preferences coexist with `cargo fmt`. Path B (high): Decide on one canonical style for the whole repo, mass-rewrite, and add `cargo fmt --check` to CI for every crate. [...] Both should be a maintainer / `truth-architect` decision, not an autonomous agent's."

