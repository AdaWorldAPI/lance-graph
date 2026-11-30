# Resident cognitive polyfill integration — preserve the #2160 execution contract

**2026-11-30 | PROPOSED / docs only | No implementation or performance claim.**

Companion [scratchpad mindmap](2026-11-30-cognitive-polyfill-register-cheapness-mindmap.md). This is an integration sequence across existing owners, not a new cognitive framework, new method ABI, new class vocabulary or independently numbered Linear program. Existing decisions take precedence. Board references were read via Linear on 2026-11-30; board status is not proof of implementation.

## 0. Intent and scope

Show that Heckhausen/Gollwitzer phase semantics, ACT-R selection, CodeGraph explicit executable reasoning trajectories, ON/WHEN/DO and ThoughtGit attention can compose over one ordinal register. W0 is persisted main; W1..63 remain resident-only. Speculation must cost sparse changes and the actual evidence/operation work, not the size of the full world times 63. Keep the existing canonical write owner. No persistence or teacher API in the first experiment. Later evidence export can support LG-COG-001, not alter its preregistered arms.

Psychological Rubicon goal commitment is not a storage commit. The phase controls attention and admissible operations, not the autonomous lifetime of slots. Reuse existing Kanban/Rubicon transitions, do not invent a parallel state machine. Map the four psychological phases to existing transitions explicitly and refuse unmapped cases. ACT-R can propose; only the lawful existing gate admits a write. Replay refers to explicit program/method receipts, not hidden LLM reasoning.

## 1. Binding constraints (normative board decisions)

| Owner | Contract / consequence |
| --- | --- |
| [EXO-332](https://linear.app/exo-red/issue/EXO-332), [#2160](https://github.com/AdaWorldAPI/lance-graph/pull/2160) | Three primitive reads: identity[index].key, identity[index].value, identity[key].value. One ordinal ruler across borrowed lanes. Fold first, join last, materialize returned cells only. No relation-as-dimension interpretation. |
| [EXO-329](https://linear.app/exo-red/issue/EXO-329), [EXO-471](https://linear.app/exo-red/issue/EXO-471), [EXO-334](https://linear.app/exo-red/issue/EXO-334) | DR owns position maps, DT owns code/label mapping; NodeGuid/registered classid/ClassView/field position; class :: F### is behaviour; strings end at polyfill. No consumer-minted identity or label table. |
| [EXO-509](https://linear.app/exo-red/issue/EXO-509), [EXO-53](https://linear.app/exo-red/issue/EXO-53), [EXO-98](https://linear.app/exo-red/issue/EXO-98) | W0 main; 63 resident hypotheses, autonomous branch/squash/discard/land lifetime; ThoughtGit does not choose. W labels lanes and points nowhere. #2228/#2229 are cited by EXO-509; #2244 exposes the workspace crate. Ordinary W0 land is the sparse canonical write, not a new ThoughtCommitId. Do not equate admission checks on reads with a newly required witness for ordinary land. |
| [EXO-58](https://linear.app/exo-red/issue/EXO-58), [EXO-99](https://linear.app/exo-red/issue/EXO-99) | Receipt instead of history; deterministic replay; declarative questions and ACT-R choice. Reconcile older DurableRef language against EXO-509 before adopting it. A W address is reusable; generation/owner/frame qualify resident access. |
| [EXO-96](https://linear.app/exo-red/issue/EXO-96), [EXO-126](https://linear.app/exo-red/issue/EXO-126) | Existing volition, flow, oracle, and gate ownership; no second phase engine or commit owner. |
| [EXO-294](https://linear.app/exo-red/issue/EXO-294) | WHEN absence uses existing presence/magnitude law; absent is not numeric zero or negative evidence. |

The virtual bag may contain repeats and order; a selection mask does not preserve either. Do not infer native join, arbitrary gather, arbitrary mask reuse, or arbitrary folded score semantics from a bitset. Law lanes in #2160 are affine modular laws only, not general cognitive programs.

## 2. Source evidence and actual seams

| Evidence | Status at capture / implication |
| --- | --- |
| LG [#2160](https://github.com/AdaWorldAPI/lance-graph/pull/2160), [#2177](https://github.com/AdaWorldAPI/lance-graph/pull/2177), [#2178](https://github.com/AdaWorldAPI/lance-graph/pull/2178) | Merged. DT64 borrow_all_at, shared reads, positional VRL Rows; frame check, repeats, projection codes. VRL materialize_rows returns borrowed lanes + positions, despite name. |
| `crates/lance-graph-pg-row/src/lib.rs:672-724` | BagSide = Reader reference + aligned positions + optional side presence. read_bag returns PgRows (decoded string cells). Reuse the representation and native terminals, not the spelling path for internal evaluation. |
| `crates/lance-graph-intake/src/lib.rs:979,1152,1244,1380` | select_where and left_join return PgRows; select_ref keeps positions; append_values accepts typed Int/Bool/Text. Existing witness accessor at :838. Typed key width and schema admission require proof; Int(i64) alone does not prove a 64-bit carrier. |
| `crates/lance-graph-thought-git/src/spaces.rs:476` | ThoughtTables::read merges on read and returns [u8;512]. No blanket claim of field-only zero copy. Inspect existing restricted reads before adding one; compare byte costs. |
| `crates/lance-graph-thought-git/src/slots.rs:102-166` | Branch accepts caller thought number; free reparents live children; original historical parent cannot be reconstructed from rewritten live tree. W/layer and generation are not durable IDs. |
| `crates/causal-edge/src/layout.rs` | W bits 53..58, plasticity bits 50..52. W is a lane label, not a pointer or proof. No reassignment or plasticity law assumed. |
| `crates/lance-graph-act-r/src/lib.rs:17-100` | Snapshot + Candidate + arbitrate; validates snapshot for whole batch; utility, activation, rule-id tie-break. Preserve exact ordering and refusal behavior; no new ACT-R evaluator. |
| LC [#5](https://github.com/AdaWorldAPI/lance-context/pull/5), [#6](https://github.com/AdaWorldAPI/lance-context/pull/6), [#7](https://github.com/AdaWorldAPI/lance-context/pull/7) | Merged. Scanner fallback in IdLookup seam; in-memory loop; RolloutLanes lands text cells, group compiles VRL text, verdict_codes builds Vec; H1 retains Vec<Judgement> and replaces same evaluator/thought verdict. No blanket no-allocation proof. |
| LC [#8](https://github.com/AdaWorldAPI/lance-context/pull/8) | Open at capture, head c23625319d370699d5df1cd42b9b21167d616731. H2 builds Vec<Candidate>; expectation as utility and confidence as activation are placeholders. Slot/event pair is caller supplied; validate correspondence and W0 before using it. Durable thought id must not become required for resident addressing. |
| LG [#2242](https://github.com/AdaWorldAPI/lance-graph/pull/2242), [#2243](https://github.com/AdaWorldAPI/lance-graph/pull/2243), [#2244](https://github.com/AdaWorldAPI/lance-graph/pull/2244) | Merged. Toolchain/CI and SAP build repairs, ThoughtGit dependency lift; no cognitive throughput claim. |
| LG [#2077](https://github.com/AdaWorldAPI/lance-graph/pull/2077), [#2078](https://github.com/AdaWorldAPI/lance-graph/pull/2078), [EXO-390](https://linear.app/exo-red/issue/EXO-390) | Docs-only teacher architecture and cognitive census. The original Method × Param × BagRef hypothesis is complementary to resident exploration. |

Line anchors refer to reviewed main snapshots, not immutable source pins; slice P0 must pin actual repository commits and rerun census. Existing CodeGraph #2000+ series was not exhaustively audited; do not claim coverage before P0.

## 3. PR sequence — small, cross-repository, falsifiable

Each row is a proposed follow-up PR, not authorization to change production code. First executable slice stays in memory. Do not open competing tickets for existing owner gaps; coordinate with the board. PRs may be combined only if independent disable controls remain visible.

| Slice / owner | Implementation boundary | Gate / falsifier | Existing board |
| --- | --- | --- | --- |
| P0 docs + census (LG, this draft) | Pin main revisions, compare #2077/#2078/#2167 and CodeGraph #2000+, find existing F###/ClassView/ON-WHEN-DO/ThoughtGit/replay/native fold surfaces, map actual Rubicon phases; baseline H1/H2 | Cite repo@commit:path:line; record SHIPPED/LAB/PROPOSED/BLOCKED/UNKNOWN; no new API until owner census | EXO-390, EXO-126, EXO-155, EXO-229, EXO-489 |
| P1 LC H2 safety | In LC #8 or small follow-up, reject wrong slot/event pair, wrong W0, stale generation and duplicate ambiguous rule identity; preserve current candidate oracle | Swap IDs of two valid slots; reuse slot; W0 moves; no eligible; tie and invalid-score parity. Existing behavior unchanged for legal inputs | EXO-99, EXO-53 |
| P2 resident ordinal view (LG + LC) | Existing ThoughtGit owner exposes/borrows admitted resident positions and existing metadata/score lanes as needed; use fixed capacity scratch where appropriate; no second owned memory. Admit once per valid frame/owner, not skip checks on changes. Use W0+63 capacity, not fake row identities | Compare with current read/score paths; stale frame and mixed population refusal; count allocations, byte traffic, overlay scale; no full-world copies | EXO-332, EXO-509, EXO-98, EXO-378 |
| P3 native H1/H2 terminal (LG ACT-R + LC consumer) | H1 verdicts over aligned native lanes; H2 chooses via existing arbitration semantics over admitted eligibility/score positions. Avoid Vec<Judgement>/Vec<Candidate> steady state if demonstrably equivalent. Use resident owner rather than intake table per thought. No new bag type; use existing typed reads or identify missing owner seam | Existing H1/H2 oracle, independent scalar oracle; stale batch refused before choice, exact ties and invalid scores, missing versus zero; multiple evaluator judgments do not inflate retrieval counts | EXO-99, EXO-371, EXO-378, EXO-507 |
| P4 CodeGraph explicit trajectory + ON/WHEN/DO (LG, LC integration test) | One pinned actual method fixture; cold bind existing class :: F###, parameter and population witness. Method sequence is explicit receipt, not private reasoning. Hold ON/DO fixed to ablate WHEN; compare legal DO substitutions separately; use existing admitted operations only | Source+independent oracle; wrong opcode with same arity, missing source, wrong population, unknown guard, stale gate, and unsupported cross-bag reads refuse. No new interpreter or ad hoc Gather | EXO-155, EXO-229, EXO-334, EXO-471, EXO-495, EXO-503 |
| P5 Rubicon/attention (LG flow owner + LC probe) | Demonstrate deliberation/planning/action/evaluation mapping to existing phase law. Focus is a bounded W population; slot allocation independent of transitions. ACT-R produces intent, existing gate governs transition, no canonical write in initial fixture | Goal commitment not W0 land, failed permission or unknown guard never commits; replay explicit admitted method sequence cell for cell; one independent counterfactual and disable | EXO-96, EXO-126, EXO-52, EXO-58, EXO-99 |
| P6 performance gate (LG benchmark, LC regression) | Run full 1/8/32/63 resident thought ladder with realistic sparse overlay, varied codegraph bag sizes, cold bind separate from hot loop | Gate below; no performance regression hidden by equivalent semantics | EXO-332, EXO-509, EXO-390 |
| P7 later, separately approved | Typed rollout/evidence boundary, explicit retrieval and outcome events if required; lossless public RolloutRecord DTO compatibility; no persistent W1..63 worlds. LG-COG-001 teacher feedback arms preserved. Plasticity independent evidence/ablation later | Distinguish evidence durability, visibility and canonical main; no reward authorization, no silent quantization, no feedback leakage. No dependency of P0–P6 | EXO-390, EXO-58 reconciled with EXO-509 |

### Existing owner gaps — do not bypass

- [EXO-496](https://linear.app/exo-red/issue/EXO-496): Cube is RelationSource, not LaneSource; frame ownership is open. Do not implement a private cube-as-lane adapter in LC.
- [EXO-507](https://linear.app/exo-red/issue/EXO-507): registered bag path only admits PopCount; selection terminals support more but bag multiplicity/order matters. Use a legal terminal or refuse. Test [2,0,2,1] vs support set to detect collapse; do not assume arbitrary Sum/Max on bags.
- [EXO-495](https://linear.app/exo-red/issue/EXO-495): native three-valued WHEN path gaps; [EXO-503](https://linear.app/exo-red/issue/EXO-503): gate plane lacks own version/issuer witness. No stale or fabricated guard authorization. A Boolean W focus word is not a K3 guard.
- [EXO-378](https://linear.app/exo-red/issue/EXO-378): native intake read seam already tracked. Reconcile newer TableWitness/append_values first; do not duplicate row polyfill. C6 read_bag is presentation terminal; no PgRows internally.
- [EXO-489](https://linear.app/exo-red/issue/EXO-489): Rosetta channel tracks unresolved schema/source/guard/effect/time/measure contradictions. Report dependency findings to owner; do not claim universal parity.

## 4. Resident fixture and acceptance protocol

Fixture: one source-pinned, read-only CodeGraph-grounded method trajectory over an existing registered population. Three explicit operations A/B/C, with independent oracle for legal composition and for dropping B (A→C may be refused). W0 borrowed, W1 original, W2 alternative, then scale to 63 W lanes; use the same underlying source and sparse overlays. A distinct fixture controls ON applicability and WHEN false/unknown, and another refuses an unauthorized effect. No external actions, no W0 write in this benchmark.

Measure baseline #6/#7/#8 (feature-compatible) vs new admitted native path under identical semantics; include cold binding and steady-state separately. Preallocate/warm up only if explicitly reported. Report allocations and bytes allocated, peak resident memory, bytes touched or a documented proxy, cycles/ns per operation, evaluations/s and end-to-end loop latency, 1/8/32/63 lanes, sparse delta density and bag cardinality, median/tail and hardware/toolchain. Count all necessary state/metadata, codebook and position storage; no extrapolation from DR microbenchmarks to cognitive throughput. Test on dev host first, AArch64/Pi3 separately when available. No claimed numerical speedup.

**Pass target:** steady-state resident loop zero heap allocations (after declared bind/scratch setup), no decoded/intermediate tuple construction or serialization, no full-world copies, no new dispatcher/evaluator, same lawful answer and refusals as oracle. If the measured existing owner seam cannot satisfy target, show the delta and name the blocker rather than hide allocations or expand scope. Do not infer zero-copy from a borrowed API if it copies a 512-byte row. Output materialization and evidence export measured separately. No threshold relaxed without owner review.

Negative controls each red then restored: remove generation check; swap event ids; use stale/wrong-basis W selection; unknown guard admitted; missing evidence treated as zero; unordered bag collapsed to mask; bypass gate on high reward; drop mandatory method; reorder noncommutative operations; force per-iteration parse/materialization and fail allocation gate. Replay must match explicit writes/answers/refusals, or explicitly refuse missing source/version/basis. Distinguish ancestry from causal effects; demonstrate actual intervention and independent comparison before causal claim.

Use existing #2077/#2078 four-arm teacher experiment unchanged. New resident experiment asks how many **lawful**, oracle-checked alternatives can be evaluated between two teacher calls; not a claim about model weight learning.

## 5. Open design questions for review

1. Which existing register-native carrier/terminal is the first lawful ACT-R selection reduction, preserving snapshot, tie and nonfinite semantics? What (if any) minimal new owner seam is necessary?
2. Which real CodeGraph #2000+ method fixture is already coverage-proven for cold binding and native execution? What is the smallest explicit replay receipt under updated EXO-509?
3. Which guard/phase mapping can be exercised without depending on open EXO-495/503? If none, stay read-only and refuse.
4. Is ON applicability / WHEN predicate / DO operation mapped losslessly for the chosen external model? For other models report partial correspondence, not equivalence.
5. Where does lawful W focus binding live (ThoughtGit existing owner), how does it compose with row position populations without unadmitted mask reuse, and how is stale reuse rejected?
6. Do not use CausalEdge64 plasticity until a measured, admitted adaptation law and a separate disable/oracle exist. It is an ISA field, not evidence storage or permission.

## 6. PR hygiene

Docs-only draft; no Linear issue creation/status edits/claims, no executable code, no merge requested. Use board references rather than duplicate programs; after owner review, P1/P2 are the smallest code follow-ups. Read [EXO-390](https://linear.app/exo-red/issue/EXO-390) and [EXO-489](https://linear.app/exo-red/issue/EXO-489) before taking an implementation claim. GitHub source/test evidence remains authoritative; Linear is coordination. No CI or benchmarks were executed in this documentation pass.
