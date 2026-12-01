# Cognitive polyfill reconciliation: #2245 against source, and the deterministic Rubicon foundation

(Section 1 is this header.)

**Date:** 2026-11-30. **Status:** PROPOSED / DOCS ONLY. Amends [#2245](https://github.com/AdaWorldAPI/lance-graph/pull/2245) (`2026-11-30-cognitive-polyfill-register-cheapness-integration.md` and its mindmap) without deleting it. No code changed, no benchmark run. No issue claim, status, assignment or owner decision changed. Linear: [EXO-510](https://linear.app/exo-red/issue/EXO-510).

## 0. Amended immediate objective (operator, 2026-11-30)

DECISION: the immediate objective is **not** a learning loop. It is a clean Heckhausen/Gollwitzer Rubicon model over the existing kanban carriers. ACT-R is the simple deterministic selection polyfill for CodeGraph-grounded reasoning and ThoughtGit speculative execution.
SCOPE: the next six slices (§9). Learning (M4, STAUNEN learning-fixture corrections, NSL training, arms A–F of §6) is deferred until the deterministic foundation exists.
BASIS: operator ruling on the first version of this reconciliation.
REVISIT WHEN: §9 PR 6 shows a verified cheaper equivalent derivation selected deterministically.

**The first question.** Can the machine systematically discover, evaluate and select a shorter lawful reasoning trajectory over the existing virtual tuple bag? Learning later improves which trajectories and transformations it considers first.

**Architectural direction** (the former receipt and proof-reduction scenario; a direction, not a requirement to implement any particular mathematics):

| Role | Owner today | Evidence of reuse (all merged) |
|---|---|---|
| Expose an explicit derivation and its dependencies | CodeGraph | [#2007](https://github.com/AdaWorldAPI/lance-graph/pull/2007) def-use rows closed by egglog (cg-defuse-probe); #1999–#2006 (§2 part 2) |
| Derive applicable transformations, propagate constraints | Datalog via Crepe; XLOG | [#1631](https://github.com/AdaWorldAPI/lance-graph/pull/1631) `crepe_plan!` as a cold rule optimizer (crepe-plan-probe); [#1857](https://github.com/AdaWorldAPI/lance-graph/pull/1857) XLOG RIR on the DR64 register; [#1896](https://github.com/AdaWorldAPI/lance-graph/pull/1896) XLOG recursion on DR64, `support` / `affected` masks, XLOG × egglog over one relation |
| Alternative derivations and provenance (research or reference arm) | Scallop (donor research) | [#2093](https://github.com/AdaWorldAPI/lance-graph/pull/2093) XLOG knowledge spine: Soufflé, Crepe and Scallop as donor sources, Datafrog as independent oracle |
| Propose possibly equivalent, cheaper compositions | egglog, DialEgg | [#1705](https://github.com/AdaWorldAPI/lance-graph/pull/1705) egglog cold phase reported in µs (outside the fold); [#1818](https://github.com/AdaWorldAPI/lance-graph/pull/1818) D-CFA-5: DialEgg/egglog as a cold candidate generator, verification boundary still open; [#1931](https://github.com/AdaWorldAPI/lance-graph/pull/1931) semantic grammar recovery (Kythe, Ruff/Charon, MLIR/DialEgg, XLOG/Soufflé) |
| Explore admitted alternatives | ThoughtGit (W0 plus W1..63 resident) | #2232–#2236, d-tgb-5 (§2 part 1) |
| Select deterministically | ACT-R `arbitrate` | §2 part 1 |
| Govern the phases | kanban carriers | [#1676](https://github.com/AdaWorldAPI/lance-graph/pull/1676) GKAT probe of structured Rubicon flows; `kanban.rs` (§2 part 1) |
| Establish correctness | independent verification | r2il binding tests, mailbox-lanes e1 `Model` oracle (§2 part 2) |

**Closest existing run of this pipeline: KAF-1** (`.claude/board/entries/2026-11-29-kaf1-discovery-probe.md`, report `.claude/probes/2026-11-29-kaf1-discovery/REPORT.md`, lab only). Charon exposed the behaviour; crepe rules and a plain fixpoint found the sites and agreed; `lift.py` over LLBC derived the candidate `read_ordinal = row_bytes ⊕ Δ(head)` with no hand-written term; egglog proved it from the group axioms (OR control unproved); a Verus model and an execution oracle verified it, with disables red. Its OPEN list names what this foundation adds: evaluating candidates as W1..63 thoughts (it needs a participant hook and `ProposedMethod`), def-use rows for the shared-base premise, and the determinism premise, which it assumed. Slices 5 and 6 (§9) start from it rather than from a new derivation.

**Receipt semantics, not receipt storage.** What the former receipt meant (which sealed base, which admitted method, which inputs, which seed) is kept. Its storage representation stays retired: per [#2224](https://github.com/AdaWorldAPI/lance-graph/pull/2224) each field already has a native home (sealed Lance version, `MethodRef`, `MethodBinding`, `Arg::Const`), and per [#2225](https://github.com/AdaWorldAPI/lance-graph/pull/2225) replay is implicit deterministic computation from any version, with no replay fixture. Wherever this document says "replay" or "deterministic replay", it means re-running the admitted method on the same sealed version, never a stored record or a replay fixture.

**Governing constraints.**
- The register contract (#2160) is authoritative.
- No new store, bag, cognitive object model, receipt representation, interpreter or execution engine.
- No durable write per speculative thought.
- No unnecessary row materialization.
- No equivalence inferred from CodeGraph dependencies, statistical confidence or shared provenance. Equivalence is established only by independent verification.
- The existing evaluate path reports 45 allocations per `act` (#2070, reported, not reproduced). Every slice reports them explicitly and never hides them behind an otherwise allocation-free orchestration layer.
- Expensive optimization preparation (egglog saturation, Datalog compilation) stays outside the hot path, reported in µs as "reported, not gates".

**Corrections to the first version of this reconciliation (operator).**
- **M1 is not a missing kernel.** The native masked argmax exists at the pins: ndarray `masked_argmax_i32` / `masked_argmin_i32` / `masked_argminmax_i32` (ND:src/simd_masking_ops.rs:6235, 6259, 6283; lowest position among equal extremes; [ndarray #425](https://github.com/AdaWorldAPI/ndarray/pull/425)–[#427](https://github.com/AdaWorldAPI/ndarray/pull/427), on the reductions of [#122](https://github.com/AdaWorldAPI/ndarray/pull/122)), lowered by mask-risc `Terminal::MaskedArgMaxI32` (LG:lance-graph-mask-risc/src/ir.rs:324, [#2079](https://github.com/AdaWorldAPI/lance-graph/pull/2079)). M1 is the remaining **semantic composition**: ACT-R utility, activation, rule identity, eligibility and snapshot validity over that kernel. The fixed-capacity `arbitrate` stays the baseline. No new argmax kernel is built.
- **M4 is a future learning-owner change**, not a prerequisite of the deterministic foundation. The finding is kept (§2 part 3, §8 control 13); no learner-specific representation is introduced.
- **Fixture size.** Three methods and five DO rows are enough for the first deterministic integration. No cognitive tasks are manufactured to fill 63 slots. Semantic correctness and the 1/8/32/63 capacity benchmark are separate measurements.
- **Arms A–F** stay as written in §6, for the later learning experiment only.

**Amendment (operator, 2026-11-30, after slice 1): the candidate identity is the W coordinate.** ThoughtGit is one more 64-bit lane over the DR64 row, and CausalEdge64's 6-bit W field (bits 53-58) is the implicit column address. The (row, W) address is read, never built. `arbitrate` therefore takes `Lanes`: three `u64` masks over W (`present`, `eligible`, `evaluated`) and two borrowed 64-wide score lanes. Selection visits only the eligible bits, and a refusal names the lowest offending lane. A production with no W coordinate refers to W0, or later to a `LazyLock` binding that amortizes its W coordinate once rather than per arbitration. The id list, the `rule_id` uniqueness check and the stack sort from slice 1 (#2247) are removed: duplicates cannot be expressed when identity is a bit. M2 follows the same shape, a per-row `u64` over W plus a read addressed by (w, ordinal), never a per-thought list.

**Amendment (operator, 2026-12-01): thinking is algebra over DR³ + implicit W + CE64; certification replaces argmax.** WORKING-MODEL, reached in session and recorded here before any code. Where it conflicts with earlier text in this plan, this amendment wins.

- **The space.** Thoughts operate on DR³: Identity × Property × Predicate (`Extent`, dt64 `dr.rs:94-134`), read in place as 64-row bitplanes. The 64 thoughts are one more 64-wide dimension of it, like a dimension table in a star schema. The address (cell, W) is read, never built.
- **W is implicit: it is the register in scope, not a stored lane.** CausalEdge64 is the ISA register contract. While a thought is in scope, the 6 W bits of its CE64 (bits 53-58) say which of W0..63 it is, the way an address-space id in a CPU register says which address space a memory access resolves in. Every read and write issued in that scope resolves against that W slice. Where a W slice holds nothing, the read falls back to W0. A production with no W refers to W0, or to a `LazyLock` binding that amortizes its W once. Nothing about W is stored per row, and a thought's identity is its register value, never a spelled id.
- **CE64 is the instruction word** (causal-edge `layout.rs`).

  | bits | field |
  |---|---|
  | 0-23 | S, P, O |
  | 24-31 | frequency |
  | 32-39 | confidence |
  | 40-42 | causal |
  | 43-45 | orientation |
  | 46-49 | inference mantissa: direction × NARS rule (deduction/abduction, induction, revision, synthesis, intervention/counterfactual) |
  | 50-52 | plasticity |
  | 53-58 | W |
  | 59-63 | epistemic state: topology at 59-60, certification at 61-63 |

  Any query over it is an ABI filter, `(word & care) == pattern`, which is mask-risc `MatchU64` (`ir.rs:157`) over the edge lane as stored. No field is decoded into an object.
- **A thought step is a fold.**
  - The premises `A→B` and `B→C` are DR planes. Deduction is `P₁ ∘ P₂` (`relcomp::compose`: one OR per set bit). Induction and abduction compose against a transpose, and revision merges two truths for one cell.
  - The inference mantissa selects the rule, the result's truth bits come from the NARS truth function of the inputs, and the result is written in scope at the register's W.
  - An intervention `do(x)` is a new register W' plus one set row, then a closure over W'.
  - Predictive branching is the same step under up to 63 W values, each a slice of the same planes.
- **The coordinate algebra is implicit law (#2160).** `bind_law` declares a law lane; stacked laws fold into one `LawProgram` at bind time, and `borrow_law_bound` reads `law.apply(key[i])` for one multiply-add per position, or nothing for the identity, with no value stored (dt64 `lane.rs:765-812`). Coordinate maps between slices and the move between W0 and a branch's view are therefore free at read. A law is affine mod m over one key lane today, so relational compose and truth combination stay explicit folds, at nanoseconds to microseconds.
- **Certification replaces argmax.**
  - Two candidates never compete in one cell: each conclusion is its own edge (S, P, O) at its own W, with its own truth and epistemic state.
  - Deciding means that verification or evaluation promotes the certification bits (61-63) of the edge it confirmed. Crossing the Rubicon is that epistemic transition in the word.
  - Downstream selection is an ABI filter, `certification == certified` (with S/P/O and W as needed), never a maximum. Unconfirmed edges stay hypotheses at their W.
  - Frequency and confidence order things only where NARS revision needs them, and that is a field operation.
  - ACT-R `arbitrate` (#2249/#2250) remains only where no certification exists yet and something must be tried first. M1, an ACT-R argmax over masks, is superseded and not pursued.
- **Lance-context is repurposed.** Its chunks are rows of the register (#2160): aligned lanes at one ordinal, never objects. A context (a session, a question, a thought's view) is a virtual tuple bag over that register (register-contract C6). The git verbs are the familiar surface:
  - `branch` puts a new W register in scope;
  - `add` writes in scope;
  - `checkout` reads the W slice with W0 fallback;
  - `diff` folds two W values;
  - `merge`/`rebase` is `refold`/`rebase`;
  - `log`/`blame` reads versions;
  - `commit` is the only durable write.

  The witness for each row is the in-scope CE64 W, so the spelled `ThoughtEventId` (`"thought:{w}:{t}"`, LC #8) goes away.
- **The cost asymmetry is the purpose.** A durable write costs about 150 ms, a resident row 1.5-150 ns, and a bag about 15 µs (all relayed, unreproduced). One write therefore buys roughly 10⁴ bag-level or 10⁶-10⁸ row-level steps. The deterministic substrate spends that budget on multi-dimensional chains of thought, interventions, syllogism synthesis and predictive branching in memory, and only the certified conclusion pays the write.
- **Withdrawn in reaching this model** (kept here so they are not re-proposed):
  - the slice-3 lab-class design (hand-written variants, a hand-written scalar oracle, string facts);
  - a `SlotPool`↔`ThoughtTables` join;
  - a per-table presence map: presence is a `MatchU64` fold;
  - a `w` lane on xlog `DeltaLog`, or a per-row witness lane: W is the register in scope;
  - ThoughtGit as a new `LaneSource`.
- **OPEN**
  - Generation: the 6 W bits carry no generation, so a recycled W must not inherit the old thought's edges. Discard clears them today, and D-TGB-2 is queued.
  - Which component performs the certification transition, and under which verification.
  - The lance-context refactor itself, which needs an EXO-351 boundary update: lance-context becomes the git-verb surface, while execution stays in lance-graph's substrate.

**Future horizon (preserved, none a prerequisite).** Application and falsification environments: Helix/Flipper, Go, Crossword, Checkers and Chess through OGAR-Loco and Blockly/Scratch. Synergies: COCA, CAM-PQ96, ARM discovery, ScentLearner, NSL, ONNX/TFLite, CE64 plasticity.

Sections 1–8 below are the full reconciliation as first drafted, kept intact. Where they conflict with §0, §0 wins. §9 is replaced.

**Pins.** lance-graph `4af2ac8bb` (merge of #2245), ndarray `2d730df`, lance-context `177968b`. Citations are written `repo@pin:path:line`; in tables `LG` = lance-graph@4af2ac8bb with paths under `crates/`, `ND` = ndarray@2d730df, `LC` = lance-context@177968b.

**Authority and evidence rules.**
- `V-verified.md` is the authority. Where a draft (A to E) disagrees with it, `V-verified.md` wins. A cite that only a draft supports is marked "(draft, not re-verified)".
- A negative claim ("no caller", "no consumer") means the cited lines say what is stated. Absence itself is not proven by a line.
- Historical PR-body numbers (425 ns, 706 ns, 3698.6 ns, 45 allocations, 24 tests, 16 of 16 disable runs) are "reported, not reproduced".
- Status vocabulary: SHIPPED (workspace-member code exercised by a test), LAB-MEASURED, PROPOSED (docs only), REFUSED, BLOCKED, UNKNOWN. Where code sits in a workspace-excluded standalone crate with in-file tests (act-r, codegraph, cg-beh-probe, nsl), I write "SHIPPED (excluded crate)" and treat it as lab-grade for admission. Nothing in this document claims production admission from a lab fixture.
- Seam labels used here (the only new labels): **M1** the semantic composition of ACT-R selection (utility, activation, rule identity, eligibility, snapshot validity) over the existing native masked argmax (§0); **M2** allocation-free, slot-restricted resident read (or a ThoughtGit `LaneSource`); **M3** per-W-lane phase/focus carrier; **M4** a planner-side split of the ScentLearner update so it takes a feature row and an outcome, with bounded root dedup (future learning-owner change, deferred, §0). These replace the M1 to M12 numbering used inside draft D.

**Workspace membership at the pin (V-verified).** Members: onnx, planner, r2il, mailbox-lanes, thought-git. Excluded: act-r, codegraph, cg-beh-probe, nsl.

## Governing question (decision D1)

> ⊘ Reframed by §0: the immediate question is deterministic discovery and selection of a shorter lawful trajectory; learning comes after. The finding below stands.

At this pin the machine cannot yet learn how to choose its next thought on the ordinal register. Every ingredient exists except two native seams (M1 for exact selection over lanes, M2 for a cheap resident read), plus two owner changes (M3 focus carrier, M4 learner split). The smallest lawful learning loop can be built from existing owners, in memory, without a new store, bag, runtime or interpreter. The first experiment (section 6) needs neither M1 nor M3.

## Decisions taken before this draft (restated, not re-decided)

| # | Decision |
|---|---|
| D2 | EXO-351 holds. lance-context is a receipt store beside execution. Resident intervention and learning kernels live in lance-graph. LC #6/#7/#8 are consumer probes, classified against the contract (section 2, last row). No further learning work in lance-context. The earlier proposal to move thought_events/judgements classes into lance-context is withdrawn. |
| D3 | Keep act-r `arbitrate` as the exact ACT-R selection semantics. At most 64 W lanes, so a fixed-capacity scratch of 64 candidates gives zero steady-state allocation with no new bag. mask-risc `MaskedArgMaxI32` alone is not equivalent; M1 is the semantic composition over it, not a kernel (§0). |
| D4 | #2228/#2229 were reverted by #2231. There is no resident squash. M2 is owned by thought-git (D-TGB-7). |
| D5 | Reuse ScentLearner's numeric law only. M4 is the smallest owner change. |
| D6 | NSL is an oracle only. Structural regularization is a later arm F. |
| D7 | The P4 fixture is the cg-beh-probe lab class, executed through r2il and mailbox-lanes. It is lab. The production binding is a named blocker. |
| D8 | Rubicon maps onto existing kanban columns only. No new column. |
| D9 | The first experiment needs none of the spelling terminals. |
| D10 | One workspace-excluded lab crate in lance-graph. |
| D11 | Cost anchors: EXO-510 says about 150 ms per write; EXO-489 (2026-11-28 12:27) says "up to 250 Ms". Both are operator-relayed and unreproduced. |

## 2. Reconciliation matrix

Part 1 of 3: ThoughtGit, W lane label, ACT-R, Rubicon.

| Capability | Existing owner | Source at pin (path:line) | Status | Lab evidence | Missing seam | Refusal / blocker | Reuse decision |
|---|---|---|---|---|---|---|---|
| ThoughtGit branch / rebase / land / diff | thought-git (`ThoughtTables`, `SlotPool`) | `land` at LG:lance-graph-thought-git/src/spaces.rs:589; later PRs #2232 resident rebase, #2233 rebase-onto-a-base contract, #2234 land through canonical writer (feature `land`), #2236 land keeps the thought until the writer settles, d-tgb-5 diff/blame/checkout and `rebase_onto` (V-verified git census). `place` range-checks only the slot number at spaces.rs:324. `rebase` :651-695, `rebase_onto` branch.rs:42-94, `diff` reads.rs:117-132 (draft, not re-verified) | SHIPPED (member; `land` is feature-gated, default off per draft) | KAF-1 probe "5 tests; 4 disables red" is board-reported (EXO-489), not reproduced | No caller drives land then rebase per cycle: STATUS_BOARD:1078 "Open: a supervisor call site" | `Unplaced`; `Fenced` means caller rebases and retries (draft) | Reuse as is. The experiment never calls `land`. |
| ThoughtGit squash | none resident; oracle only | `squash` exists only at LG:lance-graph-thought-git/src/oracle.rs:114 and squash.rs:103 (squash gate), both reference code. `Pressure::Squashed` at slots.rs:47-62 says "the caller merges"; no consumer is named in that file | REFUSED (resident squash was added by #2228/#2229, reverted by #2231, 8645015fe, an ancestor of the pin) | none | A resident squash does not exist and is not planned | Reverted as a duplicate of the oracle squash and the land lab | Refuse. Do not cite #2228/#2229 as current evidence. |
| Resident read | thought-git | `ThoughtTables::read` returns `[u8;512]` at spaces.rs:476-491; line :485 calls `restrict`; `restrict` starts with `Vec::new()` at :157 and pushes at :164 | SHIPPED (member) | none | **M2**: no allocation-free, slot-restricted read and no `LaneSource` in thought-git (no impl found, draft D) | Copies 512 bytes per call; allocates when a delta exists | Reuse `read` as the correctness oracle for M2; do not call it steady-state zero-copy |
| Slot pool and generation | thought-git `slots.rs` | `free` calls `reparent` at slots.rs:163-169; `reparent` rewrites children's parent at :246-252. `MAX_TABLES = 64` at spaces.rs:49. Generation is `u32` with `wrapping_add`, `ThoughtTables` never asks `SlotPool` (draft, not re-verified) | SHIPPED (member) | none | History of the original parent is not kept (reparent overwrites it) | Two independent staleness checks | Reuse as is; the generation check is a negative control (section 8) |
| W lane label (CE64) | causal-edge | `W` bits 53-58 "names a lane and points nowhere" at LG:causal-edge/src/layout.rs:53-56; plasticity bits 50-52 at :36-38. D-TGB-2 (qualify W by base version or slot generation) is Queued per STATUS_BOARD (draft, not re-verified) | SHIPPED (field and accessors); qualification PROPOSED | none | W carries 6 bits and no generation; two readers of the opposite kind still compile (`WitnessTable`, `MailboxSoA::apply_edges`, draft) | W is not a pointer | Reuse the label only. No plasticity law. |
| ACT-R `arbitrate` | act-r | Non-finite scores are refused only for eligible candidates, at LG:lance-graph-act-r/src/lib.rs:74-77; tie-break utility, then activation, then smaller `rule_id` at :81-85; no other `rule_id` comparison in the function; header :9 "Not a complete ACT-R implementation (no buffer timing or learning yet)" | SHIPPED (excluded crate; in-file tests per draft) | Only dependent is the lab `dr-math-binding-probe` (draft) | Duplicate `rule_id` not refused; whole-batch stale check covers all candidates (draft :67-72) | `StaleCandidate` whole batch; `InvalidScore`; `NoEligibleProduction` (draft) | Reuse as the exact selection semantics (D3). Fix its gaps in its own crate (PR 1). |
| ACT-R learning / utility update | none | act-r lib.rs:9 states there is no learning. `utility` and `activation` are caller-supplied `f32` (draft, lib.rs:24-30) | PROPOSED (plan section 4a only) | none | The update law has no oracle yet | n/a | Take the numeric law from ScentLearner (law only, M4); keep ACT-R for selection |
| Rubicon / kanban phases | contract `kanban.rs` | `KanbanColumn` Planning, CognitiveWork, Evaluation, Commit, Plan, Prune at LG:lance-graph-contract/src/kanban.rs:36-61; `Commit` is "STATUS: DECLARED, nothing implements the calcify step" at :49; `advance_on_revision` at :262-273, whose cited callers are test assertions at thought-git tests/signals.rs:199,217,245 | SHIPPED (types and routing, member); Commit step DECLARED only | Fixture routing through named kanban primitives is test-local (draft) | Deliberation and Planning are one column | A Commit is never reached by the first experiment | Reuse as is. No new column, no `cognitive_compiler::RubiconPhase` (draft). |
| Per-W-lane phase or focus | none | Phase is stored per mailbox, not per thought (draft, soa_view.rs:77). The focus type that exists is `RowFocusMask` over cascade addresses, not W (draft, attention_facet.rs:370-372) | PROPOSED (plan P5, mindmap "Phase dependent focus") | none | **M3**: no carrier for per-W-lane phase or focus. Owner: flow/kanban (EXO-96, EXO-126) | From `CognitiveWork` there is only "stay", no veto edge (draft, kanban.rs:151-155) | Not needed for the first experiment: phase is per mailbox and the W lanes share it |

Part 2 of 3: CodeGraph, ON/WHEN/DO, receipts.

| Capability | Existing owner | Source at pin (path:line) | Status | Lab evidence | Missing seam | Refusal / blocker | Reuse decision |
|---|---|---|---|---|---|---|---|
| CodeGraph graded queries | codegraph (callers, callees, impact, effects) | In `graph.rs`, `#[cfg(test)] mod publication` at LG:lance-graph-codegraph/src/graph.rs:1500-1501; `publication.rs:38-56` registers three classes with `vec![]` methods. Query entry points `query.rs:134,171,261` (draft, not re-verified) | SHIPPED (excluded crate; test counts in draft B are unrun) | Gate A on real crates is a Linear comment, not reproduced | Symbols are Rust paths; none maps to `(class, MethodId)` | Missing artifacts are ARTIFACT_MISSING, never an empty graph (EXO-229) | Reuse for graded callers/impact. Not a binding. |
| CodeGraph to DT64 binding | none | Codegraph's `dt64` dependency is a normal dep used for DR maps (graph.rs:8, 597, 608), `planner` is dev-only (Cargo.toml:14, :20-24). `dispatch.rs:1-5` in cg-beh-probe says "This reads text"; :100-107 reads `FoldDialect::call` from source text | BLOCKED (no code binds a CodeGraph symbol to an executable DT64 method) | none | The join is textual only | Production methods with ON, WHEN and DO do not exist: Foundry CanCook has 16 `DO_NONE`, 0 `DO` (`foundry.facts.tsv`, method.rs:77-94) | Do not paper over. Name it as the blocker for any production claim. |
| ON / WHEN / DO facts (cg-beh) | cg-beh-probe (lab) | Lab class `CLASS = 0x7F0C_0001` at LG:cg-beh-probe/src/fixture.rs:30; methods GUARDED, INDEPENDENT, UNRELATED at :35-42; variants OnMoved, GuardMoved, GuardRespelled, DoReversed, BasisSwapped at :52-64; `lab.facts.tsv` names lab1 to lab3 and has 5 DO rows. `MethodRef{class, method, sig_rev, guard, stamp}` at dt64 lib.rs:370-376 | LAB-MEASURED | "24 tests, 16 of 16 disable runs red" is PR #2005 reported, not reproduced; grades are SOURCE_STRUCTURE and DT64_REGISTRATION, no EXECUTED_PARITY (draft) | Not tied to a CodeGraph symbol | `on` is a trigger set; no evaluator found in the three crates (draft) | Use as the fixture (decision D7); executed through r2il and mailbox-lanes below |
| WHEN / DO execution | r2il `binding`, mailbox-lanes `act`, `when` | Executed oracles: LG:lance-graph-mailbox-lanes/tests/e1.rs (6 tests, scalar `Model` oracle at :258); LG:lance-graph-r2il/tests/integration/binding.rs `the_binding_determines_what_executes` :470, `reordering_effects_changes_the_answer_as_the_oracle_predicts` :516, `a_wrong_signature_or_dropped_guard_refuses` :638. mailbox-lanes `when.rs:54` `ValidityUnstated`, :172 refusal of non-two-valued guards, doc :25-28 | SHIPPED (members) | PR #2070/#2071 stage costs: reported, not reproduced | Three-valued WHEN refused (EXO-495, D-VAS-C6) | `GuardNotExecutable`, `BagFold` (draft) | Reuse as the executor and oracle. Two-valued guards only in the first experiment. |
| Method-sequence receipt / replay | none | `lib.rs:34-40` in thought-git: "There is no receipt. Replay is class-governed ...". `MethodRef.stamp` holds `issuer: Weak<()>` at dt64 lib.rs:388-391, so a `MethodRef` is process-local. r2il `Receipt` is single-method (draft, binding.rs:247) | PROPOSED (sequence); STATUS_BOARD:1076 D-TGB-4 is SUPERSEDED (no receipt, replay is class-governed) | none | No owner for an ordered, persistable method-sequence record | `ParamRef` and `BagRef` are unminted (draft); #2077/#2078 are open per draft B | For the experiment, replay = re-running the admitted `MethodRef` over the same sealed state with the same seed. Record the sequence in the lab crate only. |
| Register primitives (DT64 `borrow_all_at`, law lanes) | dt64, contract `lane_law` | `borrow_all_at` at LG:lance-graph-dt64/src/lane.rs:857; `LawProgram` and `borrow_law_bound` at lane.rs:773, :803; law ops affine mod m on one key lane (draft, not re-verified). Merged via #2160 | SHIPPED | PR #2160 body claims match the code in a draft spot check | DT64 does not check each position against each lane; the reader does (draft, lane.rs:849-851) | Frame check can be compiled out by feature `disable-borrow-all-at-frame` (draft) | Reuse for the per-call bag. Law lanes cannot express a utility score. |
| Bag folds | mask-risc, quack | `SelFold {CountGtI32, SumI32, CountSet}` at LG:lance-graph-mask-risc/src/sel.rs:53-61; quack `lower_sel` at lance-graph-quack/src/lib.rs:1435-1443 admits two shapes; doc :1426-1429 warns bag and mask differ in multiplicity | SHIPPED (members) | none | No bag Min, Max or ArgMax (M1 is the argmax part) | `ExecRefusal::BagFold` for anything but PopCount (draft) | Reuse Count and Sum only |
| Masked argmax | mask-risc | `MaskedArgMaxI32` at LG:lance-graph-mask-risc/src/ir.rs:322-324, executed at exec.rs:1873-1883, lowest row among equal maxima | SHIPPED (hand-assembled programs; not reachable from Quack, draft) | none | **M1** (semantic only): the kernel takes a single i32 key, breaks ties by lowest row, refuses nothing for stale or NaN, and reads a mask, not a bag. Composing ACT-R's order and refusals over it is the open part. | n/a | Do not substitute today; do not build another argmax kernel. |
| pg-row / C6 | pg-row | `PgRows` at LG:lance-graph-pg-row/src/lib.rs:125-128 (strings); `Reader` lanes private :172; `rows_at` returns `PgRows` :374; `BagSide` :672-679; `read_bag` returns `PgRows` :685 | SHIPPED (spelling only) | none | No native bag terminal in pg-row | n/a | Refuse for internal evaluation. Egress only. |
| Intake witness and select | intake | `TableWitness` at LG:lance-graph-intake/src/lib.rs:536-542; `Table::witness` :838 | SHIPPED | none | Native accessor exists; fold terminals over VRL ignore the live plane (draft D) | EXO-378 is partly shipped | Not used: the resident source is thought-git or mailbox-lanes, not an intake table |
| VRL rows | vrl | `materialize_rows` and `rows_at` allocate (`positions.to_vec()`, cloned names) (draft, not re-verified) | SHIPPED | none | Zero-allocation accepting path is `prepare_*` plus `run_into` (Count, Sum, Keep only) (draft) | n/a | Cold or edge only |
| xlog cube / `CubeLanes` | xlog | `CubeLanes` at LG:lance-graph-xlog/src/cube/lend.rs:22-30; `impl LaneSource` :82; `impl PresenceSource` :125 | SHIPPED (member) | none | No `SelectionSource` (EXO-496 text predates the adapter) | n/a | Not used in the first experiment |

Part 3 of 3: learning, numerics, identity, lance-context.

| Capability | Existing owner | Source at pin (path:line) | Status | Lab evidence | Missing seam | Refusal / blocker | Reuse decision |
|---|---|---|---|---|---|---|---|
| ScentLearner (#1844) | planner `nars/scent_learn.rs` | `features(&Lead)` at LG:lance-graph-planner/src/nars/scent_learn.rs:229; `FEATURES = 5` :56; `seen: BTreeSet<u32>` :252; dedup :330-331; `rank(&[Lead]) -> Vec<Lead>` :297-311; `learn` :317+. Bench loop clones the learner at :1071-1076, label "learn (incl. clone)" at :1083. Planner `Cargo.toml` :25 `ndarray` path `../../../ndarray`, :31 `p64` path `../../../ndarray/crates/p64` | SHIPPED (member) | 425 ns learn and 706 ns rank are PR-body numbers, not in source: reported, not reproduced | **M4**: the update is lead-specific and the dedup set is unbounded | `NotOdd`, `BadRate`, `StaleTable` (draft) | Reuse the numeric law only. The planner is not git-consumable (path deps leave the checkout), which is fine because the learner stays in lance-graph. |
| NSL (#1846) | nsl (excluded) | `grad_cosine` at LG:lance-graph-nsl/src/eval.rs:558 sits inside `#[cfg(test)] mod eval` (lib.rs:403-404); lib.rs and loss.rs define no optimizer, gradient or update item | LAB-MEASURED (excluded crate; 25 tests plus 11 ignored probes are reported) | ULP and golden-oracle figures are reported, not reproduced | Owns `String` and `HashMap` codebooks; one `f32` per example (draft) | Rejected: fixed 1/255 SM9 sort keys, centroid-needle loss, int8 softmax output. Still probes: Fisher-z i8, 9-bit z-linear, residual coding (draft, production-path-evaluation.md:24-48) | Oracle only (frozen ordering and loss reference); later arm F |
| ONNX native aliases (#1754, #1758) | onnx | Aliases to `vml` and `simd` natives (draft, onnx lib.rs:64-107); float add, sub, mul, div, neg return owned arrays (draft) | SHIPPED (member; 13 conformance tests per draft) | 14.6 ns / 39.3 ns figures are reported | No MatMul, no training | `Refusal` carries `Vec` on the error path (draft) | Reuse as vocabulary only. None of it enters the resident loop. |
| D-TFLP | none (no crate) | `ND:tests/data/tflm/tanh_int8_8f6596d.json` is committed on ndarray master (V-verified) and is not consumed by any test (draft C search). Sanctioned lookup: `lut_u8` at ND:src/simd_stride.rs:45-56 and `lut9` :87-127. Lab `lutperf` composes a 256-entry lookup from four permutes, a compare and a blend (draft, main.rs:3-5) | LAB-MEASURED (569,344 TANH cells source-exact is lab data in lance-graph `.claude/probes`, reported) | Not reproduced | No Rust table builder (draft); learning-time recalibration gates are PROPOSED | The four-permute form conflicts with ndarray FACET STRIDE rule R1 (shuffle used to compute a lookup) | Oracle only. Use `lut9` / `lut_u8` where a table is needed. Not in the resident loop. |
| D-STAUNEN (#1885 to #1889, #1914, #1916) | xlog `Cube::closure`, `tests/staunen5.rs` | P0 generator puts withheld edges first: `tests/staunen5.rs:248-253`; test asserts `candidates[..5]` in `G*` at :351-352. Source-root DECISION (operator, 2026-11-01) at d-staunen-5 plan :157-162; ordering-leak gate at plan :318-322 | P1 closure SHIPPED (member, test-only generator; draft says 9 tests); P2 to P7 PROPOSED, plan checklist unchecked (draft) | 400 random graphs against a BFS oracle: reported | The P0 ordering leak is still present at this pin | Plan makes its fix a gate before P5/P6 | Reuse the control design (round-robin arm, root-disjoint pooling). Fix the leak first (PR 4). |
| Durable thought identity | none required | `ThoughtId` is the resident `Slot` (draft, spaces.rs:57-61). STATUS_BOARD:1075 D-TGB-3 still says `DurableRef`; :1078 D-TGB-7 says land adds no new id. LC defines `ThoughtEventId{w0_version, thought}` with a spelled `rollout_id` (draft D, LC exploration.rs:41-45, :63-67) | PROPOSED (LC probe type only); REFUSED as a requirement for resident addressing | none | none needed | EXO-489 (2026-11-28 19:04): durable identity is the landed cycle, `(cycle, batch_hash)` | Do not add one. The lab crate uses `(slot, generation)`. |
| lance-context probes (LC #5 to #8) | lance-context (consumer) | `rollout_lanes.rs` and `exploration.rs` at LC:crates/lance-context-core/src/ (draft D, line cites there) | LAB-MEASURED (consumer probes; tests exist per draft, no cost measurement read) | LC #8 merged 2026-11-30T21:32:09Z per draft D REST read (draft, not re-verified) | Deviations from the #2160 contract are listed below this table | EXO-351: beside execution only; EXO-300 and EXO-287 gate receipt admission | Classify, do not extend (D2). No learning work in lance-context. |

**Contract deviations of LC #6/#7/#8 (decision D2; all from draft D at LC `177968b`, not re-verified).** Classed C = consumer probe, allowed to spell at cold edges; D = deviation if it lands on a per-selection path; ND = nondeterminism or absent-versus-zero hazard.

| Area | Finding (LC path:line, draft) | Class |
|---|---|---|
| Identity | lab classid `0x2B07_0C01` minted in the consumer (rollout_lanes.rs:26-28); row key `i + 1` chosen by the consumer (:100-101) | C (lab); D on any production path |
| Landing | `land` builds text cells and calls `Table::from_rows` (:102-124); typed `append_values` unused | C (cold) |
| Reward | f32 to signed thousandths via `milli`, refuses non-finite and overflow (:30-34, :91-97) | D (explicit scale, not ACT-R's f32) |
| Read | `group` formats a VRL source per call (:149-179); `verdict_codes() -> Vec<(u32,u32,i32)>` (:219-230); `disagreements` builds `Vec<u64>`, a private map and a single-tile `Cube` per call, refuses more than 256 ids (:268-304) | D (heap tuples, per-call allocation, consumer-assigned coordinates) |
| Absent versus zero | `grades()` turns absent rollout into `""` and absent seq into `0` (:241-258) | ND (against EXO-294) |
| H1/H2 | `Judgement` derives `PartialEq` over a wall-clock `Instant` delta (exploration.rs:104-109); `candidates` builds `Vec<Candidate>`, `Refused` becomes `(false, 0.0, 0.0)` (:291-321); `rule_id = u64::from(event.thought)` with no uniqueness check (:313); `nars_evidence` copies two 512-byte rows per address (:222-241) | D and ND |
| Guard test | `the_lanes_path_names_no_scanner_or_json` greps for six banned words (:306-329); it cannot see allocation, `String` or tuple building | name-only check, supports no allocation claim |

Overall: both files are consistent with EXO-351 as probes. Against #2160 they are not a steady-state path.

## 3. Updated architectural mindmap

Replaces the mindmap and the flowchart in the #2245 companion file. Solid arrows are existing owner code or the proposed composition of it; dashed arrows are things that do not exist. Colour legend is in the classDef lines: green SHIPPED, blue LAB-MEASURED, grey PROPOSED, red REFUSED or BLOCKED, amber missing seam.

```mermaid
flowchart TD
    subgraph LAB["Fixture (PR 3) and later learning lab: arms A to F deferred"]
        FIX["Fixture: cg-beh-probe lab class 0x7F0C_0001<br/>variants OnMoved GuardMoved GuardRespelled DoReversed BasisSwapped<br/>LAB-MEASURED"]
        ORA["Independent oracles<br/>mailbox-lanes e1 Model, r2il binding tests<br/>SHIPPED members"]
        POL["Policy state: feature row to utility<br/>law from ScentLearner<br/>PROPOSED, needs M4"]
    end

    CG["CodeGraph graded queries<br/>SHIPPED excluded crate"]
    BIND["Symbol to executable DT64 method<br/>BLOCKED: no code, textual join only"]
    TG["ThoughtGit W0 base plus W1..63<br/>branch write diff rebase land<br/>SHIPPED member"]
    M2["M2: allocation-free slot-restricted read<br/>or ThoughtGit LaneSource<br/>missing seam, owner thought-git"]
    SQ["Resident squash<br/>REFUSED: reverted by 2231"]
    WD["WHEN then DO executor<br/>r2il run_gated, mailbox-lanes act<br/>two-valued only<br/>SHIPPED members"]
    ACT["ACT-R arbitrate<br/>utility, activation, smaller rule_id<br/>whole-batch stale refusal<br/>SHIPPED excluded crate"]
    M1["M1: ACT-R semantics over the existing masked argmax<br/>(ndarray 425-427, mask-risc 2079)<br/>fixed 64-candidate arbitrate is the baseline"]
    KAN["Kanban phases<br/>Planning to CognitiveWork to Evaluation<br/>then Commit, Plan, Prune<br/>SHIPPED member, Commit DECLARED only"]
    M3["M3: per-W-lane phase or focus<br/>missing carrier, owner flow and kanban"]
    SCENT["ScentLearner numeric law<br/>planner, SHIPPED member<br/>lead-specific, BTreeSet dedup"]
    M4["M4: update takes feature row and outcome<br/>bounded dedup by evidential root"]
    NSL["NSL frozen oracle<br/>LAB-MEASURED, no gradient<br/>arm F only"]
    LC["lance-context probes LC 6 7 8<br/>consumer, beside execution<br/>no learning work"]
    CAN["Canonical writer LanceCycleWriter<br/>sole writer of W0<br/>not reached by the first experiment"]

    CG --> BIND
    BIND -.-> FIX
    FIX --> TG
    TG --> M2
    M2 --> WD
    WD --> ORA
    WD --> ACT
    ACT -.-> M1
    ACT --> KAN
    KAN -.-> M3
    ACT --> POL
    POL --> SCENT
    SCENT -.-> M4
    M4 --> POL
    POL -->|"reorders candidates, never a gate"| ACT
    NSL -.->|"oracle for arm F"| POL
    KAN -->|"Evaluation to Commit, declared only"| CAN
    TG -.-> SQ
    TG -.->|"later cold export, EXO-351 gated"| LC

    classDef shipped fill:#d8f0d8,stroke:#2e7d32,color:#111
    classDef lab fill:#dbe9fb,stroke:#1565c0,color:#111
    classDef proposed fill:#ececec,stroke:#757575,color:#111
    classDef refused fill:#f8d7d7,stroke:#c62828,color:#111
    classDef seam fill:#fff1c7,stroke:#b26a00,color:#111
    class TG,WD,ORA,KAN,ACT,SCENT,CG shipped
    class FIX,NSL,LC lab
    class POL,CAN proposed
    class BIND,SQ refused
    class M1,M2,M3,M4 seam
```

How the first experiment uses it: the fixture is executed through WHEN and DO with the independent oracles judging each answer; ThoughtGit supplies the 63 resident lanes over a borrowed W0 (read through the existing `read` until M2); ACT-R `arbitrate` chooses; the learner changes the utility fed to the next `arbitrate`. Commit, M1 and M3 are not on the path.

## 4. Corrections and amendments to #2245

Plan = `lance-graph@4af2ac8bb:.claude/plans/2026-11-30-cognitive-polyfill-register-cheapness-integration.md`; map = the `-mindmap.md` file beside it. Line numbers are lines of the stored files. Cites without a note are from `V-verified.md`.

| # | Plan line | Plan says | Source fact | Correction |
|---|---|---|---|---|
| 1 | plan:27 | "#2228/#2229 are cited by EXO-509"; "autonomous branch/squash/discard/land lifetime" | #2231 (8645015fe) reverted #2228 (resident squash) and #2229 (land as ordinary write) and is an ancestor of the pin. Current evidence is #2232, #2233, #2234, #2236 and d-tgb-5. `squash` exists only at oracle.rs:114 and squash.rs:103. `land` is at spaces.rs:589. EXO-509's own text (Linear) still names `ThoughtTables::squash` and `RowDelta::apply_to` (E-board.md) | Cite #2231 and the later PRs. State that there is no resident squash. Only slot allocation and eviction are autonomous; land and rebase are caller-driven (STATUS_BOARD:1078 "Open: a supervisor call site that drives land then rebase per cycle"). |
| 2 | map:43 | "Branch diff squash discard replay" | Same as row 1; replay is class-governed (thought-git lib.rs:34-40) | Drop "squash" and "replay" as ThoughtGit verbs; say "branch, write, read, diff, rebase, land, discard". |
| 3 | plan:65, :94 (detail: :44, :59) | "existing ACT-R scoring semantics" and "ACT-R-inspired incremental utility reduction" | act-r lib.rs:9 "no buffer timing or learning yet". `arbitrate` refuses non-finite only for eligible candidates (:74-77) and orders utility, activation, smaller rule_id (:81-85); there is no other `rule_id` comparison in the function, so a duplicate `rule_id` is not refused. The crate is workspace-excluded | Say "existing ACT-R selection (`arbitrate`) semantics". There is no scoring or update law in the crate. Plan P1's "duplicate ambiguous rule identity" refusal is not in act-r (PR 1). |
| 4 | plan:19, :28, :62, :63, :123 | "Replay refers to explicit program/method receipts"; "Receipt instead of history; deterministic replay"; "replay explicit admitted method sequence cell for cell" | thought-git lib.rs:34-40 "There is no receipt. Replay is class-governed ...". STATUS_BOARD:1076 D-TGB-4 SUPERSEDED. `MethodRef.stamp.issuer` is `Weak<()>` (dt64 lib.rs:388-391) so a `MethodRef` is not persistable. EXO-58 (Linear, Done) still describes a receipt, and EXO-489 (2026-11-28 19:01) records the retirement | Replace "receipt" by "an explicit, admitted method-sequence record (PROPOSED, no owner)". For the experiment, replay means re-running the admitted `MethodRef` over the same sealed state and seed. Record the EXO-58 versus EXO-489 contradiction rather than choosing. |
| 5 | plan:114, :113 | "#1846 rejected low-bit sort keys and centroid loss for close pairs" | Rejected: fixed 1/255 SM9 sort keys, centroid-needle loss, int8 softmax output. Fisher-z i8, 9-bit z-linear weights and residual coding are still probes (draft C, production-path-evaluation.md:24-48, not re-verified). `grad_cosine` is test-only (eval.rs:558; lib.rs:403-404). nsl is workspace-excluded | Narrow the wording to the rejected items. Add: plan:114 already says the crate proves selection and loss, not gradient or update; there is also no gradient or update oracle to reuse, only the test-only direction probe, so that proof is new work. |
| 6 | plan:106 | "#2180 reports runtime U8x64 permute parity"; "remaining Rust table builder and checked-in fixture" | The four-permute lookup conflicts with ndarray FACET STRIDE rule R1 (draft C, lutperf main.rs:3-5). The sanctioned form is `lut_u8` (ND:src/simd_stride.rs:45-56) and `lut9` (:87-127). `ND:tests/data/tflm/tanh_int8_8f6596d.json` is committed on master and unconsumed | Say the fixture is committed and unconsumed; the table builder is still absent. Do not present the permute form as a reuse candidate. |
| 7 | plan:36-48 (section 2 table) | no row for `lance-graph-mailbox-lanes` | mailbox-lanes is a workspace member with `when.rs` and `act.rs`; it refuses non-two-valued guards (when.rs:54, :172, doc :25-28) and carries the e1 `Model` oracle (tests/e1.rs:258) | Add a source row. P4's executed ON/WHEN/DO path and independent oracle live there and in r2il, not in CodeGraph. |
| 8 | plan:70, :73 | EXO-496 "Cube is RelationSource, not LaneSource"; EXO-378 "native intake read seam already tracked" | `CubeLanes` implements `LaneSource` (lend.rs:82) and `PresenceSource` (:125). `Table::witness` is the native accessor (intake lib.rs:838, `TableWitness` :536-542) | Mark both partly stale. Missing: a `SelectionSource` for `CubeLanes`; VRL fold terminals over a witness ignoring the live plane (draft D). |
| 9 | plan:46; map:111 | LC #8 "Open at capture"; P1 "In LC #8 or small follow-up" | LC #8 merged 2026-11-30T21:32:09Z; LC main 177968b is the merge (draft D, REST, not re-verified) | P1 is a small follow-up only. It is a consumer-correctness fix, not learning work (D2). |
| 10 | plan:27, :60, map:14 | "63 resident hypotheses"; "Use W0+63 capacity" | `MAX_TABLES = 64` (spaces.rs:49); `place` range-checks only the slot number (:324). W0 is the borrowed base, not a table; slot-placed thoughts share tables (draft A, spaces.rs:263-269, :344-346) | State the budgets separately: 63 pool handles, 64 delta tables, W0 borrowed. The `rebase` masks are bare `u64` over slot index, no generation (draft, spaces.rs:656, 667). |
| 11 | plan:103 | "Reported 425 ns learn / 706 ns rank" | The bench loop clones the learner each iteration (scent_learn.rs:1071-1076); label "learn (incl. clone)" at :1083. The figures are PR-body numbers, not in source | Treat 425 ns as an upper bound that includes a `BTreeSet` clone. Not an isolated update cost. |
| 12 | plan:112 | "preserving identity/root dedup" | Dedup is `BTreeSet<u32>` keyed by a caller-supplied source id (:252, :330-331), unbounded. `features(&Lead)` (:229) and `FEATURES = 5` (:56) make the row lead-specific. Planner path deps leave the checkout (Cargo.toml:25, :31) | Root dedup is not in the learner. It must be added (M4) following the d-staunen-5 source-root DECISION (plan :157-162). |
| 13 | plan:28, :42, :46, :66 | "Reconcile older DurableRef language"; "durable thought id must not become required" | STATUS_BOARD:1075 D-TGB-3 "DurableRef" versus :1078 D-TGB-7 (no new id). No durable id type exists in lance-graph; LC spells `ThoughtEventId` as a string (draft D). EXO-54 ("ThoughtCommitId is never reused") versus EXO-509 ("does not apply to thought git") | Say: no durable thought id exists or is required. Durable identity is the landed cycle (EXO-489, 2026-11-28 19:04, `(cycle, batch_hash)`, owner statement relayed). Record the EXO-54 versus EXO-509 contradiction. |
| 14 | map:17, :28-32; plan:62, :125 | ON = applicability, WHEN = guard, DO = F### effect, treated as the working model | EXO-489 (owner, 2026-11-28 07:34): a "research hypothesis / candidate conceptual synthesis", not a claim about today's architecture. In code `on` is a trigger field mask; no `on` evaluator was found (draft B, PR #2005 finding 4, partly superseded for the mailbox path). No production method has ON, WHEN and DO together (Foundry CanCook: 16 `DO_NONE`) | P4 tests the hypothesis; it does not rely on it. The fixture is lab, and the production binding is the named blocker. |
| 15 | plan:63; map:13 | "Goal commitment not W0 land"; four phases mapped to "existing transitions" | `Commit` is "STATUS: DECLARED" (kanban.rs:49). `advance_on_revision` (:262-273) has only test callers (tests/signals.rs:199,217,245) | The first experiment never reaches a canonical write. State that Commit is declared only. |
| 16 | plan:19, :63; map:13 | Deliberation and planning as separable phases | Both fall inside the `Planning` column (kanban.rs:36-61); there is no separate column for Gollwitzer's implementation intention. From `CognitiveWork` there is no veto edge, so "failed permission or unknown guard never commits" holds only by staying put (draft A, kanban.rs:151-155) | Map Deliberation to Planning, Action to CognitiveWork, Evaluation to Evaluation. Implementation-intention planning is REFUSED as unmapped; do not add a column. |
| 17 | plan:71 | "selection terminals support more" than PopCount (EXO-507) | `SelFold` has three variants (sel.rs:53-61); `lower_sel` admits two shapes (quack lib.rs:1435-1443) | Bag Min, Max and ArgMax do not exist as selection folds; the only legal bag folds are Count and Sum. The masked argmax kernel exists (§0, #2079); M1 is its semantic composition with ACT-R, not a kernel. |
| 18 | plan:39 | "Reuse the representation and native terminals" of pg-row | `read_bag` returns `PgRows` (lib.rs:685); `Reader` lanes are private (:172); no native bag terminal is cited | Reuse the `BagSide` shape only. There is no native pg-row terminal. |
| 19 | plan:60 | P2 "Existing ThoughtGit owner exposes/borrows admitted resident positions" | `read` returns a 512-byte copy and allocates through `restrict` when a delta exists (spaces.rs:476-491; :157, :164); no `LaneSource` impl in thought-git (draft D) | Name M2 explicitly as the owner change; do not describe the read as zero-copy. |
| 20 | plan:107; plan:90 | "guard against ... fixture ordering leak" | The leak is present at the pin: `tests/staunen5.rs:248-253`, asserted at :351-352. d-staunen-5 plan :318-322 makes its fix a gate before P5/P6 | Make the fix (PR 4) a prerequisite of the lab crate, with an index-only policy test at chance. |
| 21 | plan:50 | "Existing CodeGraph #2000+ series was not exhaustively audited" | Audited in draft B: #1999 to #2006, #2144, #2215 merged; #2077/#2078 appear open and unmerged (draft B, REST, not re-verified). No binding to DT64 exists | Replace by the status in row "CodeGraph" of section 2. Mark #2077/#2078 as open if the REST read holds. |
| 22 | plan:27, :44 | "ThoughtGit does not choose" | `SlotPool::candidate` picks FIFO or least-used eviction (draft A, slots.rs:221-234) | Add "except slot-eviction policy, which is allocation, not cognition". |
| 23 | plan:15; map:11 | "~150 ms" per write | EXO-489 (2026-11-28 12:27, relayed): "up to 250 Ms" | Report both, label unreproduced. The experiment never writes durably in its loop. |
| 24 | plan:84 | control list | Misses duplicate `rule_id`, non-finite score on an ineligible candidate, index-order leak, root duplication | Extended in section 8. |
| 25 | plan:42 | `slots.rs:102-166` | `branch` is at 108-135 and `free` at 163-169 (draft A) | Anchors drifted; the content is right. |

## 5. Reuse map

Decision key: **as-is** = call it unchanged; **law only** = take the numeric rule, not the code path or types; **oracle only** = use to judge, never in the loop; **refuse** = do not use or build.

| Mechanism | Owner | Decision | Taken / not taken |
|---|---|---|---|
| ThoughtGit branch, write, read, diff, rebase, discard | thought-git | as-is | Used through the public API. `read` is also the oracle for M2. |
| ThoughtGit `land` | thought-git (feature `land`) | refuse for the first experiment | The first experiment never writes canonically. |
| Resident squash (#2228/#2229) | none (reverted) | refuse | Do not rebuild; the oracle squash stays reference code. |
| Slot pool and generation | thought-git | as-is | Generation check is a negative control. |
| CE64 W label | causal-edge | as-is (label only) | No plasticity, no pointer reading. |
| ACT-R `arbitrate` | act-r | as-is | Exact selection semantics. Gaps fixed in act-r itself (duplicate `rule_id`, ineligible non-finite decision). |
| mask-risc `MaskedArgMaxI32` | mask-risc | refuse as substitute | Not equivalent (single i32 key, lowest row on ties, no stale or NaN refusal). M1 is the semantic composition over it (§0); no new kernel. |
| Fixed 64-candidate scratch | lab crate | as-is | A plain array the lab crate owns; not a new bag type. |
| Kanban columns and routing | contract | as-is | Evaluation outcomes route through `advance_on_gate`/`advance_on_revision`; no new column. |
| Second phase vocabulary (`RubiconPhase`) and rubicon-volition states | cognitive-compiler scaffold, plan | refuse | A second phase engine. |
| cg-beh-probe lab class | cg-beh-probe | as-is (fixture) | Lab only. The production binding stays a named blocker. |
| r2il `run_gated`, mailbox-lanes `act`, e1 `Model` | r2il, mailbox-lanes | as-is | Executor and independent oracle. |
| CodeGraph graded queries | codegraph | as-is for grading source facts | Not a binding. |
| DT64 `borrow_all_at`, law lanes | dt64, contract | as-is for a per-call bag; law lanes refused as a score | Law lanes are affine mod m on one key lane. |
| Bag folds, pg-row `read_bag`, intake select, VRL rows | mask-risc, pg-row, intake, vrl | refuse in the resident loop | Spelling terminals and allocating reads (D9). Count and Sum only where a bag fold is needed. |
| ScentLearner numeric law | planner | law only | Delta rule, odd-table rate, saturating weights, presence mask. Row and dedup change is M4. |
| ScentLearner `rank`, `Lead` features, `BTreeSet` dedup | planner | refuse in the loop | Lead-specific, allocating, unbounded. |
| `lut9` / `lut_u8`, `Codec9` | ndarray | as-is | Sanctioned lookup form; absent is not zero. |
| NSL FeatureTable, loss, Adjacency | nsl | oracle only | Frozen ordering and loss reference for arm F. No gradient exists. |
| #1817 N01 to N10 falsifiers | docs | law only | Adopt as P6-L controls; no model exists. |
| #1847 E2, E5, E6 | docs | law only | Controls: the same proof replayed across lanes must not raise evidence or reward. |
| ONNX native aliases | onnx | refuse in the loop | Cold vocabulary only. |
| D-TFLP tables, four-permute lookup | lab probes | oracle only; the permute form refused | R1 conflict. |
| D-STAUNEN controls and source-root rule | xlog, d-staunen-5 plan | law only | Round-robin arm, root-disjoint pooling. Blocked until the ordering leak is fixed. |
| NARS evidence | planner `nars::support` | as-is, separate from reward | Evidence is not utility and not permission. |
| lance-context probes and RolloutDB | lance-context | refuse as an owner of learning | Consumer probes, receipt store beside execution only (EXO-351). |
| Durable thought id, receipt store, CE64 plasticity | none | refuse for P0 to P6 | P7, separately gated. |

## 6. Minimal resident learning experiment (specification, PROPOSED, DEFERRED by §0)

Nothing in this section has been built or run. The arm lettering A to F is my reconstruction from plan section 4a, P6-L and EXO-510's P6-L paragraph, because the handoff text was not among my sources; the orchestrator should relabel if the handoff differs.

### 6.1 Question

Can a policy over the ordinal register change which candidate `arbitrate` selects next, from evaluated outcomes alone, so that it picks the correct admissible candidate more often on held-out task families than a frozen policy, under matched budgets, without bypassing any gate, and for less cost than the oracle work it saves?

### 6.2 Where it lives (D10)

One lab crate in lance-graph, workspace-excluded like the other probes, so no production edge. It depends on thought-git, act-r, the planner (for the ScentLearner law, through M4), r2il and mailbox-lanes. The planner's path dependencies leave the checkout, which is acceptable because the lab crate sits inside lance-graph. Owner changes it needs (M2, M4, act-r fixes, the xlog ordering-leak fix) land first as separate PRs (section 9). Name left to the owner.

### 6.3 Fixture

- **World:** the cg-beh-probe lab class `0x7F0C_0001` (fixture.rs:30): GUARDED (ON, WHEN `a<5 AND b>=0`, dependent DO steps `m = IntSLess(a,5)` then `s = SUM(m,b)`), INDEPENDENT (two commuting steps), UNRELATED (control), with variants OnMoved, GuardMoved, GuardRespelled, DoReversed, BasisSwapped (fixture.rs:52-64). Lab only. The production binding is the named blocker (decision D7).
- **Execution and oracle:** each candidate is executed through r2il `run_gated` and mailbox-lanes `act` on a real `MailboxSoA<64>`, and judged by the independent scalar `Model` in mailbox-lanes tests/e1.rs:258 and the r2il binding tests. Dependent-step reorder is refused at register (draft B, `UndeclaredRead`, gate_c.rs:87), so those candidates carry an oracle-known "refused" outcome.
- **Decision unit:** an episode is one variant plus up to 63 candidate proposals (method choice and DO step order) placed as W1 to W63 over a borrowed W0 through the existing ThoughtGit API. Each candidate's oracle verdict is one of: admitted and correct, admitted and wrong, refused (with the named refusal).
- **Honest size limit:** the committed lab facts have 3 methods and 5 DO rows (`lab.facts.tsv`). The lab crate must enumerate method by step-order by variant combinations through existing builders and report the number of distinct candidates per episode. If that number cannot support the 1/8/32/63 ladder, report that as a blocker. Do not invent a synthetic task to fill the ladder.
- **Features:** a frozen `[u8; N]` row per candidate, N at most 64 (one presence word, as in ScentLearner), computed only from registered facts (for example: refused at register or not, dependent-order status, declared-reads coverage, step count, population kind) and from the `diff` of which component moved. Never from names, candidate index, or any oracle output. Features must be defined for all families, so a held-out family has no feature the training split never saw.
- **Ceiling check (not an arm):** before any adaptive run, compute offline that the frozen features can in principle separate correct from wrong candidates on the held-out split. If not, transfer cannot be shown and the result is "unproven by design". This uses held-out labels only to size a ceiling, never to tune.

### 6.4 Arms

| Arm | What it is | Role |
|---|---|---|
| A | Static: frozen initial policy, `arbitrate` only (the current deterministic selection) | Baseline |
| B | Round-robin over candidates in a seeded order, no policy | Uninformed baseline at matched oracle budget |
| C | Shuffled feedback: arm E's learner with outcomes permuted across candidates (seeded) | Control: learning must not survive a destroyed signal |
| D | Disabled update: learner present, update step skipped | Plumbing control; must equal A bit for bit |
| E | Adaptive resident: feature-row learner (ScentLearner law via M4), bounded root dedup, updates between selections, fed to `arbitrate` as utility | The hypothesis |
| F | E plus an NSL-derived structural regularizer, loss plus lambda times admitted weighted neighbour loss. Later; only if E passes. Sub-controls: lambda = 0, shuffled graph, root leakage, held-out, economic rejection | Extension; NSL is the frozen oracle, never a trainer |

ScentLearner's "scent" baseline ranks leads; it has no meaning on this task and is not an arm. ScentLearner's own tests remain the control for the law on its original task.

### 6.5 Matched budgets and seeds

All arms get the same candidate populations, the same available lawful operations, the same number of selection steps per episode and the same oracle-evaluation budget, and the same seed list. The seed list and its length are fixed at preregistration. `rule_id` is assigned by a seeded shuffle independent of labels, so that tie-breaking by smaller `rule_id` cannot encode the answer. Initial utilities for A, C, D and E are identical.

### 6.6 Train versus held-out, and leakage controls

- **Split by family, not by duplicate:** train on GuardMoved and OnMoved; hold out DoReversed and BasisSwapped. GuardRespelled keeps the guard witness (draft B, gate_b), so it is an invariance control: a policy must treat it as the original, and it is used in neither split's training signal.
- **Root-disjoint outcomes:** the evidential root of an outcome is its (variant, source revision) origin, one stimulus one root, following the d-staunen-5 source-root DECISION (plan :157-162). Repeating the same proof across lanes counts once.
- **Ordering leak precedent:** the xlog P0 generator puts withheld true edges first (`tests/staunen5.rs:248-253`) and asserts `candidates[..5]` in `G*` (:351-352). The lab crate must (1) randomise candidate order per episode with a seeded permutation independent of labels, and (2) carry a test that a policy reading only candidate indices scores at chance. That test must be able to fail: first run it on a deliberately label-ordered fixture and see it go red.
- **No hidden answers:** the learner never sees an oracle verdict except as the outcome after selection.

### 6.7 Changed-evidence phase

After training, switch the world to a variant in which the previously best candidate becomes refused or wrong (a new registration; behaviour is immutable per class, so this is a new class build, not an edit). Measure trials to recover to the preregistered criterion. Require that the first world's binding digests and refusal answers are unchanged after adaptation (no corruption of prior facts) and that no gate was bypassed.

### 6.8 Metrics

Held-out correct and admissible selection rate; regret against the oracle-best candidate; trials to criterion; recovery trials after the evidence change; refusals counted by kind, with any admitted ineligible choice recorded as a critical refusal; ordering agreement as the only calibration claim (the learner's `predict` is in plus or minus 127, not a probability); learning gain per CPU nanosecond and per byte (teacher tokens are zero and stated as zero); deterministic replay of policy state (re-feeding the same ordered stream gives byte-equal weights); allocations and bytes per steady-state step, peak resident memory, lane ladder 1/8/32/63, sparse delta density, bag cardinality. Units: nanoseconds for one operation, at most microseconds for a batch. Any result in milliseconds is a failed gate under lance-graph CLAUDE.md, not a figure to report. Cold-bind costs are reported separately, in microseconds, labelled "reported, not gates".

### 6.9 Preregistration rule

1. Run arms A, B and D over the seed list and record variance.
2. Commit a thresholds file before any run of E, C or F: minimum held-out gain over A and over B (as a fixed number of standard errors), the margin over C, the criterion and recovery definitions, the allocation and time budgets, and the "learner pays for itself" rule of 6.10.
3. The adaptive runner refuses to start unless that file is in an earlier commit. A test must show the refusal can fire (run without the file) and can stay silent (run with it).
4. Thresholds are never chosen after seeing an adaptive outcome.

### 6.10 Pass and fail rules

| Outcome | Verdict |
|---|---|
| C (shuffled feedback) is equal to E within the preregistered margin | Learning unproven |
| E shows no held-out gain over A and B under matched budget, even if train improves | Learning unproven (memorisation) |
| D differs from A in any selection | Defect in the harness; no arm result is read |
| Index-only policy scores above chance | Fixture invalid; no result is read |
| Learner cost per update times updates exceeds the oracle evaluations saved, at measured cost per evaluation | Reject economics |
| An owner PR (act-r, thought-git, planner) regresses an existing #2160-path measurement it touches, or the loop's steady-state allocations exceed the preregistered budget | Reject the implementation; the hypothesis stays open |
| Any admitted ineligible choice, bypassed gate, or authorization regression | Fail |
| E beats A, B and C on held-out, recovers after the change, replays byte-equal, and pays for itself | Learning shown for this fixture only; durable policy, persistence across restart and plasticity remain later scope |

### 6.11 Out of scope

Canonical write, `land`, durable thought id, receipts, teacher calls (the #2077 four-arm pilot is unchanged, mock first, $5 cap), CE64 plasticity, ONNX or TFLite runtimes, changing executable code from reward.

## 7. Native execution and allocation budget

Target from plan:82: steady-state loop with zero heap allocations after declared bind and scratch setup, no tuples, no full-world copies, no new dispatcher. Where an existing owner cannot meet it, the experiment reports the delta and the blocker (plan:82), it does not hide the allocation. Counting harness: reuse the allocation-count technique already pinned at mailbox-lanes `tests/population.rs::a_read_only_act_allocates_what_was_measured` (draft B, not re-verified). All figures below are source reads; nothing was measured.

| Step | Current owner function | Known allocations (path:line) | Target | Closes it |
|---|---|---|---|---|
| Branch (take a slot, place a thought) | `SlotPool::branch` (draft: slots.rs:108-135, fixed arrays, no heap); `ThoughtTables::place` spaces.rs:310-338 (two `HashMap` inserts and an overlay, draft) | `place` allocates | Per-episode setup, counted and reported, not hidden in the loop | None of M1 to M4. Reuse placements across steps; reduce later by owner decision. |
| Write (sparse candidate delta) | `ThoughtTables::write` spaces.rs:374-428 | Several `Vec` and `HashMap` operations per write, including a `cloned` previous `RowDelta` (draft) | Per-episode setup, reported per candidate | None of M1 to M4. Not in the steady-state loop if candidates are placed once. |
| Read (a candidate's row) | `ThoughtTables::read` spaces.rs:476-491; `restrict` spaces.rs:157 `Vec::new()`, :164 push | 512-byte copy every call; heap allocation when a delta exists | Zero allocation, slot-restricted, byte-equal to `read` | **M2** |
| Evaluate (WHEN then DO on the candidate) | mailbox-lanes `act` and r2il `prepare_gated`, `run_gated` | PR #2070/#2071: 45 allocations per `act`, 43 after #2071, 37 of 45 in admission, lane binding, guard lowering and R2IL prepare and run (reported, not reproduced). `run_native` "allocates nothing" but refuses guarded plans (draft D, binding_native.rs:41-42, :244) | Cold part moved into setup; a prepared plan reused per frame | No seam in M1 to M4. Prepared-plan reuse is "a contract decision" (#2070 finding 2, reported). If unresolved, report the allocation delta and the blocker. |
| Select | act-r `arbitrate` lib.rs:66-99; no heap in the function (draft A) | None in the function; the caller's batch is the allocation (LC builds `Vec<Candidate>`) | Fixed 64-candidate scratch owned by the lab crate: zero | M1 only if a mask or lane-native selection is later wanted (deferred) |
| Learn | ScentLearner `learn` scent_learn.rs:317+ | `BTreeSet::insert` growth at :331; `features(&Lead)` :229 recomputes an `f32` `unit()` (draft) | Zero allocation: feature row supplied by the caller, fixed-capacity root set, named refusal on overflow | **M4** |
| Phase move | kanban `advance_on_gate`, `advance_on_revision`; `next_phases` returns `&'static` slice (draft A) | None | Zero | M3 only for per-W phase; per-mailbox phase needs nothing |
| Discard and rebase | `discard` spaces.rs:548-566 (`retain` with `restrict`); `rebase` :651-695 and `rebase_onto` branch.rs:42-94 (collect, `HashMap`, `Vec`) (draft) | Per call | Per-episode teardown, reported | None of M1 to M4 |
| Cold bind (admit, resolve, bind WHEN, prepare) | dt64 `method_ref`/`admit`, mailbox-lanes `when`, r2il `prepare_gated` | Reported per stage in ns: admit 188, resolve 185, WHEN 1043, bind 549, `prepare_gated` 616, `run_gated` 533, whole `act` 3698.6, one machine, 40 rows (PR #2070, reported, not reproduced) | Reported separately from the hot loop, in nanoseconds and microseconds, labelled "reported, not gates" | none |

Net: with M2 and M4 in place, the loop's own steps (read, select, learn, phase) can be zero-allocation. The evaluate step is the open item, and the lab crate reports it as a measured delta against the target rather than relaxing the target (plan:82 "No threshold relaxed without owner review").

## 8. Independent oracle and negative-control matrix

Rule for every row: break the code, watch the named test go red, restore, watch it go green; read the exit status and the `test result:` line, not a grep of assertions. None of these disable runs was performed for this document. "No oracle yet" means no existing test or reference judges it, so the control must be written together with the change it protects.

| # | Control (what is disabled or fed) | What it breaks | Existing judge | State today |
|---|---|---|---|---|
| 1 | Remove the generation check | A freed or reused slot handle reads as the new thought | thought-git in-crate stale-handle test at spaces.rs:1406-1431 and the `Stale` path at slots.rs:259-265 (draft A, not re-verified); feature `oracle` reference code | Judge exists in thought-git. The lab crate also needs a test at its own boundary, because `ThoughtTables` never asks `SlotPool` (draft). |
| 2 | Swap slot and event of two valid thoughts | A verdict attaches to the wrong thought | None in lance-graph. LC `candidates` takes the pairing from the caller without validation (LC exploration.rs:313, draft D) | No oracle yet in lance-graph; LC follow-up for H2 pair validation (consumer correctness, not learning) |
| 3 | Stale W0 | A choice made against a moved base is admitted | `land` returns `Fenced`, the caller rebases (draft, spaces.rs:577-582); no "W0 moved" check on read (draft) | Partial: fencing exists for land; no oracle for a resident read after the base moves |
| 4 | Duplicate `rule_id` | First-seen wins silently on a full tie | act-r function has no other `rule_id` comparison (V-verified :81-85) | No oracle yet; control cannot go red until PR 1 adds the refusal |
| 5 | Non-finite score on an ineligible candidate | Accepted today (refusal covers eligible only, :74-77) | act-r in-file tests (lib.rs:107-255, draft); whether one covers ineligible NaN is UNKNOWN | Owner decision needed (keep, document and pin, or refuse); pin whichever is chosen |
| 6 | Unknown guard admitted | UNKNOWN treated as "applies" | mailbox-lanes refusal `ValidityUnstated` (when.rs:54, :172); r2il `a_wrong_signature_or_dropped_guard_refuses` (binding.rs:638); e1 `Model` (e1.rs:258) | Judge exists for the two-valued path. Three-valued WHEN is out of scope (EXO-495, D-VAS-C6). |
| 7 | Absent treated as zero | Missing evidence read as a value | EXO-294 rule (presence 0 and value 0); ScentLearner never-touched versus `+0` zero rule test PZ2 (draft, scent_learn.rs:468,:488) | Judge exists for the learner's weights. None for W-lane reads yet. |
| 8 | Bag collapsed to a mask | Multiplicity and order lost | PR #2069 selection [1,1,3] gives whole 4, distinct 2, bag 3 (reported); `act_over` PopCount (draft); plan test [2,0,2,1] (plan:71) | Judge exists for Count. No oracle for Sum, Min, Max, ArgMax over a bag (those are not admitted: M1 area). |
| 9 | Reorder dependent DO steps | A step reads an output not yet produced | r2il `reordering_effects_changes_the_answer_as_the_oracle_predicts` (binding.rs:516); register-time `UndeclaredRead` refusal (draft B, gate_c.rs:87) | Judge exists |
| 10 | Shuffled feedback (arm C) | Learning claim survives a destroyed signal | None: no shuffled-feedback control in scent_learn tests (draft C) | New in the lab crate; judged by arm C against E |
| 11 | Disabled updates (arm D) | Plumbing differs from the static policy | None | New; D must equal A bit for bit |
| 12 | Index-order leak | A policy that reads only candidate position scores above chance | None. The xlog P0 generator leaks by design (staunen5.rs:248-253, :351-352) | No oracle yet. Write it first and show it red on a label-ordered fixture. |
| 13 | Root duplication | The same evidential root trains twice under different source ids | ScentLearner dedups only by caller source id (scent_learn.rs:252, :330-331); PZ6 replay x63 (draft, :635) | The control would go red on the unmodified learner. That is the demonstration that M4 is needed. |
| 14 | Reward bypassing the gate | A high reward makes an ineligible or refused candidate chosen | act-r selects only among eligible candidates (draft A, lib.rs:66-99, not re-verified); r2il `GuardNotExecutable`; EXO-289 (writes only through the gate); PZ4 "writes no evidence" (draft) | Judge exists in pieces. The lab crate adds one test: maximal utility on a refused candidate is still never selected. |

## 9. Owner-qualified slice sequence (revised by §0)

Proposed slices, one owner each, not instructions to implement independently of the owners. PR 0 is docs only. No slice claims production admission, merges automatically, or posts to Linear on its own. Each code slice shows a red-then-green control and reports allocations (including the 45 per `act` in the evaluate path) and costs in ns or µs.

| PR | Owner | Scope | Gate |
|---|---|---|---|
| 0 | lance-graph docs | This document: the reconciliation, negative findings, corrected mindmap, board contradictions, and the amended objective (§0) | Every changed claim cites `repo@pin:path:line`; no issue claim or status changed |
| 1 | `lance-graph-act-r` | Minimal deterministic arbitration. Duplicate `rule_id` and non-finite scores (eligible and ineligible) become explicit semantic decisions, each recorded and pinned by a test, not incidental fixes | Controls 4 and 5 (§8) red then green; existing tie, stale and invalid-score behaviour unchanged unless the decision says otherwise |
| 2 | `lance-graph-thought-git` | **M2**: allocation-free, slot-restricted resident access grounded in the #2160 register contract (a borrowed view or a `LaneSource` over a placed thought). `read` stays the oracle | Byte-equal to `read` on every placed slot; zero allocations counted; stale handle refused (control 1) |
| 3 | cg-beh-probe, r2il, mailbox-lanes (admitted paths only) | Minimal CodeGraph-grounded speculative derivation fixture: the lab class `0x7F0C_0001` (3 methods, 5 DO rows) and its variants, placed as alternatives in ThoughtGit, executed through `run_gated` / `act`, judged by the e1 `Model` and the r2il binding oracles | Semantic correctness on the fixture, separate from any capacity measurement; 45-allocation evaluate path reported |
| 4 | contract `kanban.rs` and its existing transitions | Reconcile the Rubicon phases onto the existing carriers: Deliberation → Planning, Action → CognitiveWork, Evaluation → Evaluation via `advance_on_gate` / `advance_on_revision`. The smallest lawful deterministic transition loop. Unsupported phases (implementation-intention planning, Commit's calcify step, per-W phase) are refused, not added as parallel state | No new column or phase type; a refused transition is a named refusal; GKAT probe (#1676) consulted for the flow shape |
| 5 | crepe-plan-probe, xlog-relcomp-probe, egglog-r2il-probe, cg-defuse-probe, the KAF-1 probe (investigation) | Over the PR 3 derivation, reusing the KAF-1 arms: which applicable transformations Crepe/Datalog and XLOG derive, and which cheaper compositions egglog/DialEgg propose. Scallop as an optional research or reference arm. Preparation stays cold, reported in µs | Candidates only; no equivalence accepted from dependency, confidence or provenance |
| 6 | the PR 3 fixture | Show that an independently verified equivalent derivation is selected by `arbitrate` at lower declared cost | Verified equivalence by the independent oracle; allocations, execution cost (ns) and determinism (re-run of the admitted method on the same sealed version, per #2225) measured |

Then the 1/8/32/63 capacity benchmark, separately from semantic correctness.

**Deferred until the foundation is established:** M4 (ScentLearner feature-row split), the STAUNEN ordering-leak fix as a learning-fixture prerequisite (§2 part 3, §8 control 12), NSL training, the A–F experiment of §6, M3 (per-W phase and focus, owner flow/kanban, EXO-96 and EXO-126), the LC H2 pair-validation follow-up (control 2), and the prepared-plan reuse contract for the evaluate step (#2070 finding 2).
