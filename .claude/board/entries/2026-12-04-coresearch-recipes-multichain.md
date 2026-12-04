# Coresearch: thought-git, multiple chains of thought, the 34 NARS recipes

**Date:** 2026-12-04 · **Status:** OPEN — exploration map, ratifies nothing, nothing built · **Council:** premise gate; 6 fact maps + 3 harvests; a drafted crosswalk; 3 co-architects; revision lance-graph `62e2481e4` (every claim is read at that revision unless a row says otherwise).

Builds on the consolidated map `2026-12-04-coresearch-predictive-branching.md` (merged #2293). That entry is not repeated here. This entry asks the next question and corrects it in six places (§15). The first draft of this map ignored the virtual tuple bag prior art over the register contract (#2160 / #2245); §2a adds it, and where §3, §7, §11 or §14 conflict with §2a, §2a wins.

Labels: SOURCE = read in code or text; INFERENCE = architectural reading, not implemented; SPECULATION = no source. Vocabulary: "register row / lane value / bit-plane" for the 64 x u64 tile. CausalEdge64 (CE64) is only a type name.

## 1. Question

Can lance-graph use its 34 reasoning recipes and the resident thought spaces (W0 = givens, W1..W63 = live thoughts) to run several interacting, independently verifiable chains of thought over shared reality? Can it learn which paths are productive, while keeping uncertainty, causality, provenance and canonical admission?

Three orders of prediction, kept apart:

1. **Order 1** — what is likely true (NARS beliefs, causal evidence).
2. **Order 2** — which reasoning process will reveal it (recipe selection, composition, branching).
3. **Order 3** — which strategy to learn, revise or abandon (meta-reasoning, feedback).

The historical gap was between cataloguing tactics and executing them as evidence-grounded programs: `Recipe -> FnIndex -> program -> MethodRef -> Cube operand -> derivation -> witness`. Is that chain complete now? (Answer: no, §5.)

### Premise split (SOURCE, @62e2481e4)

Three things carry the name "recipe":

- **(a) Scalar kernels.** 34 `Tactic::apply` over an f32 `ThoughtCtx` (`recipe_dispatch.rs:291-314`, `recipe_kernels.rs:47-63`). One id catalogue 1..34 (`dispatch_order() -> [u8;34]`, `recipe_dispatch.rs:188`).
- **(b) Loco op labels.** `FnIndex` 0x90..0xB1, which "does not execute a recipe" (`recipe_vocab.rs:61-64`).
- **(c) Planner tactics.** A small subset (RCR, TR, CAS …) that proposes NAL steps into `DerivationLedger::admit` (`tactics.rs:44-52`, `support.rs:38-52,119-127`).

Further splits:

- (b') What runs is control over local f32 state (rung climbing, free-energy spend; later kernels see earlier writes). That conflicts anchor A4. Proposition-level inference is the planner tactics plus the ledger only.
- (c') A lane's thought is one CE64 plus row deltas. `run_recipes` works on a `ThoughtCtx`, not on the slot's CE64. There is no type joining them. `ChainId(u32)` is not a lane.
- (d) Recipe utility has no carrier. `scent_learn` is the precedent signature: it learns an order of leads, never truth, one outcome trains once (`scent_learn.rs:11-17`). `max_rung_admitted` is "a first policy" and learns nothing (`recipe_vocab.rs:189-211`).
- (e) `inference_of` stamps a process label into the CE64 inference mantissa (`recipe_vocab.rs:244-250`). That writes order 2 into the order-1 word. Bits 46..49 are unruled.

### Re-asked questions

- **Q1 (order 1).** Can NAL-proposing tactics run as several chains over one givens set, roots deduplicated across slots, landing as a slot's CE64 without changing W?
- **Q2 (order 2).** Which of the 34 have a proposition-level counterpart, and what typed integer interface joins a control kernel's context to a slot's belief word?
- **Q3 (order 3).** Where does recipe/path utility live with scent_learn's signature, what outcome trains it, what guards replay?

Names used here: "NAL tactic chains" for the existing path; "the 34 recipes" for the catalogue.

## 2. The register

**Operator anchor A13, as corrected twice (binding).** CE64 x W0..63 = 64 x u64 = one DR-addressed register under the register contract (#2160, EXO-332: `identity[index].key : identity[index].value`, aligned lanes at one ordinal, a presence bit each, never a stored pair; absent = presence 0 + value 0; UNKNOWN never stored).

- Address: DR64^n, like every other carrier. Value: the 64-bit CE64 word. Index: the thought-git lane W0..63.
- 64 x u64 = 512 B = one tile (one NodeRow in size).
- **Row read:** lane w's CE64 word (what `SlotPool` hands out for rows 1..63).
- **Bit-plane read:** bit k across all 64 lanes = one u64 lane mask (bit w = lane w). F (bits 24..31) is 8 planes, C (32..39) 8 planes, certification (61..63) 3 planes, topology (59..60) 2 planes, W (53..58) 6 planes.
- A cell's competing lanes = `changed_lanes(cell)` (the u64 W word) AND a mask-risc fold over bit-planes. Order = bit-serial max, MSB to LSB. Counts = popcount. No per-offer record, no sort (A11). (Under §2a this order is the pre-certification try-first order only; the decided read is an ABI filter on certification.)
- Chains, derivations and recipes join to lanes only through W. W never encodes them (A1).

### What exists, what does not (SOURCE unless marked)

| item | state |
|---|---|
| rows 1..63 | `SlotPool` `live: [Option<Live>; LIVE_SLOTS]`; lane value is a CE64 word (V7) |
| row 0 (W0) in thought-git | no writer found (closed space: thought-git crate, contract `thought_lane.rs`, causal-edge src) |
| row 0 values in codegraph | exist as certificate words: lane 0 = the unmodified code, mutant arms 1..63 (`certificate.rs:40-42,195-205,335-340`). They are certificates, not register rows |
| the tile as one type | ABSENT |
| W word per cell | `changed_lanes(addr)` (`spaces.rs:609-624`; test `changed_lanes_is_the_w_word_of_the_row`) |
| bit-plane read over CE64 words | ABSENT in code. Nearest: `certified(...)` returns a position mask over certificates (`certificate_store.rs:170-186`) |
| presence per row | contract statement (#2160), not read this round: UNVERIFIED |
| thought identity | `ThoughtRef { slot: u8, generation: u32 }` (`warrant.rs:74-78`) |

So "W0 has no holder" becomes: row 0 is an address; whether it is written, and by whom, is open (D4).

## 2a. Thoughts over the virtual tuple bag (prior art, #2245 reconciliation §0)

Added after the first draft. The map above did not read this. Sources, all read in this revision: the reconciliation plan `.claude/plans/2026-11-30-cognitive-polyfill-reconciliation.md` lines 1-140 ("plan"); `docs/plans/d-bag-holographic-foundation-v1.md` ("bag doc"); the C6 section of `.claude/knowledge/register-contract-reconciliation.md:301-336`; `crates/dr-math-binding-probe/src/relcomp.rs:211-223`. The plan's 2026-12-01 amendment is a WORKING-MODEL (plan `:50`), recorded before code. Lines cited from other files (dt64 `lane.rs`, mask-risc `ir.rs:157`, causal-edge `layout.rs`) come through the plan and were not re-read here.

**The space and the register (SOURCE).**
- The space is DR3: Identity x Property x Predicate, read in place as 64-row bit-planes. The 64 thoughts are one more 64-wide dimension of it. The address (cell, W) is read, never built (plan `:52`).
- W is the register in scope, not a stored lane. The 6 W bits of the CE64 word (bits 53-58) say which of W0..63 a thought is. Where a W slice holds nothing, the read falls back to W0. A thought's identity is its register value, never a spelled id (plan `:53`; the earlier W-coordinate amendment, plan `:48`).
- CE64 is the instruction word (plan `:54-67`). Any query is an ABI filter, `(word & care) == pattern`, which is mask-risc `MatchU64` over the word lane as stored. No field is decoded into an object (plan `:68`).

**A thought step is a fold (SOURCE, plan `:69-73`).**
- Deduction is `relcomp::compose` of two DR planes: `out[i] = OR over j in a[i] of b[j]`, one OR per set bit of the left operand (`relcomp.rs:211-223`).
- Induction and abduction compose against a transpose. Revision merges two truths for one cell.
- The inference mantissa (bits 46-49) selects the NARS rule. The result truth comes from the NARS truth function of the inputs. The result is written in scope at the register's W. D5 stands: the mantissa carries a NARS rule, never a recipe tag.
- Intervention is a new W' plus one set row, then a closure over W'. Predictive branching is the same step under up to 63 W values, each a slice of the same planes.
- The coordinate algebra is implicit law (#2160): `bind_law` declares a law lane, stacked laws fold into one `LawProgram`, and reads cost one multiply-add per position or nothing for the identity (plan `:74`). Relational compose and truth combination stay explicit folds.

**Certification replaces argmax (SOURCE, plan `:75-80`).**
- Two candidates never compete in one cell. Each conclusion is its own CE64 word (S, P, O) at its own W, with its own truth and epistemic state.
- Deciding means verification promotes certification bits 61-63 of the word it confirmed.
- Downstream selection is an ABI filter, `certification == certified`, never a maximum. Unconfirmed words stay hypotheses at their W.
- ACT-R `arbitrate` remains only where no certification exists yet and something must be tried first. The plan marks M1 (an ACT-R argmax over masks) as superseded and not pursued (plan `:80`).

**Lance-context repurposed (SOURCE, plan `:81-90`).**
- Chunks are rows of the register (#2160: aligned lanes at one ordinal, never objects). A context (a session, a question, a thought's view) is a virtual tuple bag over that register (register contract C6).
- Git verbs: `branch` puts a new W register in scope; `add` writes in scope; `checkout` reads the W slice with W0 fallback; `diff` folds two W values; `merge` / `rebase` is `refold` / `rebase`; `log` / `blame` reads versions; `commit` is the only durable write.
- EXO-351 boundary: lance-context becomes the git-verb surface; execution stays in lance-graph's substrate (plan `:101`). This replaces the earlier reading of lance-context as "a receipt store beside execution" (plan `:128`).

**The bag (SOURCE).**
- The Bag is the holographic representation/interpretation of DR tiles, not the definition of DR (bag doc `:32`; coordinates in bag doc `:7-15`).
- A join is an aligned pass over classes on shared coordinates. Its rows are a virtual tuple bag: one selection per side, aligned by index, read through one pointer table, never built. Its count is a fold (register contract C6, `:321-324`).
- xlog Cube is a bag source: `CubeLanes` lends a relation as lanes (§8 of this entry, `lend.rs:22,82,125`; register contract `:344`).
- Thoughts over the bag (INFERENCE): a thought's view is a bag over the register at its W; a fold step reads positions in place and writes a CE64 word at W.

**Cost asymmetry (relayed, unreproduced; plan `:91`, `:112`).** A durable write is about 150 000 µs, a resident row 1.5-150 ns, a bag about 15 µs. These are quoted, not measured by this map. The write figure is a cold storage cost outside the fold: reported, not a gate. The point is the ratio: only a certified conclusion pays the write.

**What exists and what does not.**
- `relcomp::compose` is LAB ONLY (`dr-math-binding-probe`). No production fold step over CE64 words at W exists.
- The lance-context refactor is OPEN (plan `:101`).
- OPEN (plan `:99-100`): the 6 W bits carry no generation, so a recycled W must not inherit the old thought's words; and which component performs the certification transition, under which verification.
- A bit-plane read over CE64 words is ABSENT (§2).

**Consequence (INFERENCE).** Items in this map that assume ledger-driven landing or ranking-to-decide are corrected in §3, §11, §13, §14 and §15.

**The star-schema reading (operator framing 2026-12-04; INFERENCE over SOURCE).** Read the thought space the way DuckDB reads a dimension table:
- **Fact:** the DR³ bag (Identity × Property × Predicate) over register rows (#2160, register-contract C6).
- **Dimensions:** the thought lanes W0..63 are one more 64-wide dimension, "like a dimension table in a star schema" (plan `:52`). Identity is the shared dimension (`.claude/plans/vrl-vector-openobserve-census-v1.md` §12a).
- **Lookup:** XVERWEIS is a DT64 `MethodRef` that resolves a fact's key to a dimension `CoordinateRef`, or to a typed refusal. Identity lookups are many-to-one, and fields are read last (D-METHOD-COORDINATE-1, `docs/plans/d-bagop-xverweis-polyfill-v1.md`). It is lab and plan: no shipped `MethodRef` lookup over the W dimension exists.
- **Object:** a PSCustomObject / SAP object is a logical one-key, ordinal-addressed hashtable over typed SoA lanes, a projected view materialized only at demand (`docs/plans/d-bag-holographic-foundation-v1.md` §1).
- **Roles:** DR routes the point of computation without moving objects; DT64 binds basis and behaviour parity at the route version; Quack lowers to mask-risc.

So a thought's view is a checkout of the W dimension over the fact bag. A conclusion's lookup into a dimension is an XVERWEIS `MethodRef`. No join is materialized before the returned cells.

**Board references (Linear; read 2026-12-04).**

| item | project | what it holds for this map |
|---|---|---|
| EXO-510 | lance-graph · Agent2Agent Board | A2A: resident cognitive learning over #2160 (ThoughtGit × CodeGraph × ACT-R/Rubicon × NSL); the channel for this council |
| EXO-351 | lance-graph · Decisions | lance-context is a receipt store beside execution; amended 2026-12-01: git-verb surface over register rows |
| EXO-332 | lance-graph · Decisions | the three primitive constructors `identity[index].key`, `identity[index].value`, `identity[key].value`; the register is ordinal, the join is the last step |
| EXO-509 | lance-graph · Decisions | W0 is main (persisted); W1..63 are in memory only |
| EXO-329, EXO-471 | lance-graph · Decisions | position maps are DR's, key-to-label mapping is DT's; identity is numeric end to end |
| EXO-54 | CC Blackboard | D-TGB-2: lane labels (W = thought 0..63, not a pointer) and reader migration; generation is open |
| EXO-99 | CC Blackboard | D-TGB-8: abstraction API, "datafrog asks, ACT-R chooses" |
| EXO-126 | CC Blackboard | D-QSP + D-RFT + D-LFA: relalg × thought-git, flow (GKAT) |
| EXO-377, EXO-395 | lance-graph · Agent2Agent Board | XLOG RIR lowering onto DR/DT/Cube/Quack without tuple sets; virtual correlated n-ary relations |
| EXO-496, EXO-507 | Rosetta Stone · Agent2Agent Board | S6: the cube as a `LaneSource`; O5: the registered bag path admits PopCount only (BagFold) |
| EXO-44, EXO-98, EXO-379 | CC Blackboard / A2A | D-TGB-0..6 lifecycle probes; D-TGB-7 API; report-rs consumer request for thought-git |

## 2b. Syllogism synthesis over thought-git (the main idea; operator 2026-12-04)

Capture the chain of thought (deduction, induction, abduction, revision) and run syllogism synthesis over thought-git. Mapped onto what exists:

| part of one captured step | where it lives | exists? |
|---|---|---|
| premises, e.g. `S→M`, `M→P` | DR planes in the virtual tuple bag over the register (#2160), read through the thought's W with W0 fallback (§2a) | yes |
| figure (deduction / induction / abduction / revision / analogy) | the CE64 inference mantissa, bits 46..49, written by the fold that ran, never by a recipe id | field yes; meaning ruling open (D5) |
| structural conclusion `S→P` | Boolean composition over 64 × 64 tiles: deduction A∘B, induction Aᵀ∘B, abduction B∘Aᵀ (`relcomp::compose`, `dr-math-binding-probe/src/relcomp.rs:212`, one OR per set bit) | lab only |
| truth of the conclusion | an integer NAL truth function per figure, conventions as planner `nars/truth.rs:75-98` (deduction f=f1·f2, c=f1·f2·c1·c2; induction f=f2, c=w/(w+1), w=f1·c1·c2; abduction f=f1, w=f2·c1·c2) | **missing**: `lance-graph-nal` lists per-row truth laws (W4) and syllogisms (W5) as "Not here yet" (`lib.rs:64-67`); the planner's are f32 |
| the conclusion | one CE64 word (S, P, O, F, C, mantissa) at the thought's W, certification Open | register yes; write path missing |
| which figure next, on which lanes | the 34 recipes as order-2 selectors (their inference tags name the figure); ACT-R `arbitrate` over W masks picks what runs | `arbitrate` yes; recipe→figure map missing |
| promotion to certified | verification or measurement only (CodeGraph certificate ladder, executed intervention) | yes in CodeGraph; thought-git transition open |

- **A chain** is the sequence of words its lanes wrote. Lineage is thought-git's (`ThoughtRef{slot,generation}`, `SlotPool::lineage`). Replay is re-running the same folds on the same sealed W0 version; nothing about the chain is stored.
- **Predictive branching** is one step under several W values at once, each lane trying a different figure or premise pair.
- **Synthesis** is a conclusion in W1 becoming a premise in W2 (`rebase_onto(W2, W1)`: W2 reads W1's conclusion over W0), so chains compose across lanes and two chains can meet in a new premise pair. Only a certified conclusion pays the durable write.
- **Guards:** corroboration counts new independent roots, never lanes; a premise inherited from W1 earns W2 no new root; a recipe's learned preference never touches truth or certification; a conclusion cell with two or more middle terms is two derivations, revised only over disjoint roots (never silently picked).

**P0 (built with this entry, lab): `crates/syllogism-synthesis-probe`.** One 64 × 64 planted fixture; W0 holds the premises; W1 deduction, W2 induction, W3 abduction; W4 synthesizes W1's conclusion with a second W0 premise. It checks: every conclusion tile equals a decoded reference; every single-middle cell's integer truth is the figure's function, correctly rounded; roots are the premises' union; multi-middle cells are reported, not revised; a cloned lane adds no evidence; the step is deterministic. Disables that must go red: drop the W0 fallback (`w0_fallback`), swap a figure's truth function (`truth_swap`), let an inherited premise add a root (`root_inherit`). Results: §2c.

## 2c. P0 results (MEASURED, lab; `crates/syllogism-synthesis-probe`)

Command: `cargo test` in `crates/syllogism-synthesis-probe` (standalone `[workspace]`, std only, no floats, `unsafe_code = "forbid"`). `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` clean.

- **10 / 10 pass.** Each conclusion tile equals a decoded triple-loop reference for deduction (A∘B), induction (Aᵀ∘B) and abduction (B∘Aᵀ). Each single-middle cell carries the figure's integer truth and the union of its premises' roots. Integer rounding is verified by a half-up window check over a 17-step grid plus {1, 254}, without recomputing the formula. W0 fallback holds. Synthesis (W4 composes W1's deduction with a W0 premise) equals the reference composition. A cloned lane adds no evidence. The step is deterministic. An empty premise concludes nothing.
- **Fixture, non-vacuous:** deduction 1279 single-middle / 424 multi-middle cells; induction 1329 / 381; abduction 1314 / 390. Deduction truth differs from induction truth on 1279 of 1279 single cells.
- **Disable runs (exit status and `test result:` read):**
  - `PROBE_DISABLE=w0_fallback` turns 3 red: `a_lane_reads_w0_where_it_wrote_nothing`, `synthesis_composes_a_lane_conclusion_with_a_w0_premise`, `a_cloned_lane_adds_no_evidence`.
  - `truth_swap` turns 2 red: `single_middle_cells_carry_the_figure_truth_and_union_roots`, `deduction_truth_is_not_induction_truth`.
  - `root_inherit` turns 3 red: `single_middle_cells_carry_the_figure_truth_and_union_roots`, `synthesis_composes_a_lane_conclusion_with_a_w0_premise`, `a_cloned_lane_adds_no_evidence`.
- **What it does not show:** multi-middle cells (two or more derivations of one conclusion) are reported, not revised; revision over disjoint roots is the next step. The figure is recorded beside the conclusion, not packed into CE64 bits 46..49 (D5 open). The lane model is a lab stand-in for "W in scope, W0 fallback", not thought-git. No timing is claimed.

## 3. Answer: where the hypothesis holds, where it fails

**HOLDS for order 1 along the existing f32 tactic path. The #2245 model puts order 1 in a fold over DR planes at W (§2a); that fold is lab-only today.**

- NAL tactic chains (planner `warrant::fire` -> `DerivationLedger::admit`, keyed by `ThoughtRef`) over one givens set already pool replays of one root once (63 replays of one root count once, `support.rs:882`; `replaying_a_step_in_many_thoughts_adds_no_evidence`, `warrant.rs:650`).
- `lance-graph-nal` NalOps (Revision, Choice, Question, TruthAtLeast) are integer programs lowered over mask-risc. This is the only admissible corroboration site (`nal.rs:240-257`).
- The `land_proof` / DerivationLedger direction is REPLACED. Per the #2245 model (plan `:69-73`), the order-1 path is a fold over DR planes in scope at W, relcomp-shaped (`relcomp.rs:211-223`, lab today), with results written as CE64 words at W. The planner `warrant::fire` -> `DerivationLedger` path is an existing f32 tactic path in its own crate. Joining it to register rows would be a second derivation store unless it is lowered to the fold (A6). Certification planes stay untouched by landing (only measurement moves them).

**FAILS as stated for "the 34 recipes as reasoning".**

- They are 31 operational + 3 demonstration f32 control kernels over `ThoughtCtx`. "Operational" means an effect on a local f32 context (`recipe_kernels.rs:268-280`).
- Recipe -> FnIndex is a label. No recipe is an executable program.
- Only 5 (4 RCR, 6 TR, 7 ASC, 8 CAS, 11 CR) have a proposition-level counterpart. None has an integer one.
- Honest reading (INFERENCE): the 34 are **order-2 selectors** — which NAL tactic or NalOp runs next on which lanes. Eligibility is a lane mask (`RecipeRule` over state planes). Utility sits in a scent_learn-shaped carrier: order only; never truth, Epi5, register rows or W; it reorders only inside the `RecipeRule`-eligible set; the outcome is a label for the recipe's candidate, trains once, and is never read back as certification evidence; never trained by the resolver's own verdict (circular). Selection bias is a known risk: recipes are chosen by the utility being learned. The existing selection owner is ACT-R `arbitrate` over `Lanes` (present / eligible / evaluated u64 masks over W plus two 64-wide score lanes; plan `:48`). M4 (the ScentLearner split) is the deferred learning owner and the utility carrier, not a new one (plan `:44`, `:114`).

**ORDER 3** (which strategy to learn or abandon): no carrier. PROBE at best. Abandonment is a reorder, never removal of a lane (A10).

**Resolution is certification promotion plus an ABI filter (INFERENCE from plan `:75-80`; supersedes the first draft's "ranking resolves" reading).** Two candidates never compete in one cell: each conclusion is its own CE64 word (S, P, O) at its own W. Deciding = verification promotes certification bits 61-63 of the word it confirmed. Downstream selection = the ABI filter `certification == certified` (mask-risc `MatchU64`), never a maximum. Ranking by F and C survives only as the pre-certification try-first order, owned by ACT-R `arbitrate` (§11). The planes carry belief, not evidence: evidence roots stay in the ledger, joined by `ThoughtRef`. The register is not yet a type: `SlotPool` holds rows 1..63, thought-git writes no row 0, and no bit-plane read exists.

## 4. The 34-recipe capability matrix

Sources: id, name, tag, writes, test from the harvest of `recipe_kernels.rs` / `recipe_dispatch.rs:130-169`; maturity V1; counterparts from the planner tactic maps and the warrant rule table (`warrant.rs:31-37`). Role is INFERENCE from what the kernel writes (not NAL revision). "f32" = reads or writes f32 state. Branching benefit: none shown for any row (no test or doc ties a recipe to branching).

"prop." = proposition-level counterpart (planner function). Integer counterpart in `lance-graph-nal`: none for any id. Ids 7 and 11 have `Revision` as a conceptual neighbour only (INFERENCE).

| id | name | maturity | tag | f32 | prop. counterpart | role | test |
|---|---|---|---|---|---|---|---|
| 1 | Rte | Operational | Induction | yes | none | control | nan_free_energy_disqualifies_rte; run_recipes_executes_exactly_the_handed_subset |
| 2 | Htd | Operational | Induction | yes | none | generate | none |
| 3 | Smad | Operational | Revision | yes | none | evaluate | none |
| 4 | Rcr | Operational | Abduction | yes | `Tactic::Rcr` / `Law::Abduction` / `rcr_abduce` (`tactics.rs:177`) | search | rcr_abduces_shared_predicate_with_weak_truth; all_34_kernels_dispatch_and_run |
| 5 | Tcp | Operational | Deduction | yes | none | search | tcp_prunes_low_candidates |
| 6 | Tr | Operational | Induction | yes | `Tactic::Tr` / `Law::Analogy` / `tr_diverge` (`tactics.rs:274`) | generate | counterpart: tr_analogy_substitutes_sibling |
| 7 | Asc | Operational | Revision | yes | `asc_challenge` (`tactics.rs:479`), arena write, no ledger record | evaluate | asc_independent_revises_overlap_blocks |
| 8 | Cas | Operational | Deduction | yes | `Tactic::CasUp/CasDown`, `cas_abstract` (`tactics.rs:359`) | search | cas_quantizes_candidates_to_the_rung_hdr_grid; cas_up_induction_down_deduction |
| 9 | Irs | Operational | Induction | yes | none | generate | none |
| 10 | Mcp | Operational | Revision | yes | none | evaluate | run_recipes_executes_exactly_the_handed_subset |
| 11 | Cr | Operational | Revision | yes | `cr_synthesize` (`tactics.rs:503`), arena write, no ledger record | evaluate | cr_detects_same_topic_contradiction_and_drops_confidence; cr_dialectic_is_revision |
| 12 | Tca | Operational | Deduction | yes (data) | none | search | none |
| 13 | Cdt | Operational | Induction | yes | none | generate | none |
| 14 | Mct | Operational | Deduction | yes | none | generate | none |
| 15 | Lsi | Operational | Induction | yes | none | control | none |
| 16 | Pso | Operational | Deduction | yes (compare) | none | search | none |
| 17 | Cdi | Operational | Revision | yes | none | revise (f32 list) | bridge probe example only |
| 18 | Cws | Operational | Revision | yes | none | revise (f32 list) | none |
| 19 | Are | DEMONSTRATION | Abduction | no | none | evaluate (demo) | context_blind_kernels_are_input_invariant |
| 20 | Tcf | Operational | Revision | yes | none | search | none |
| 21 | Ssr | Operational | Revision | yes | none | evaluate | none |
| 22 | Etd | Operational | Induction | yes | none | search | etd_splits_at_the_emergent_boundary_and_declines_on_a_uniform_field |
| 23 | Amp | Operational | Induction | yes | none | control | none by fn name |
| 24 | Zcf | DEMONSTRATION | Deduction | no | none | evaluate (demo) | context_blind_kernels_are_input_invariant |
| 25 | Hpm | Operational | Deduction | yes | none | search | none |
| 26 | Cur | Operational | Deduction | yes | none | search | none |
| 27 | Mpc | Operational | Revision | yes | none | generate | none |
| 28 | Ssam | Operational | Abduction | yes | none | evaluate | none |
| 29 | Idr | Operational | Deduction | yes (compare) | none | search | none |
| 30 | Spp | Operational | Revision | yes | none | evaluate | none |
| 31 | Icr | Operational | Counterfactual | yes | none; its own doc: "Still NOT a Pearl counterfactual", "does not intervene" (`recipe_kernels.rs:1359-1389`) | evaluate | icr_charges_pole_dependence_and_is_silent_at_the_midpoint |
| 32 | Sdd | Operational | Deduction | yes | none | evaluate | sdd_charges_distortion_proportionally_and_stays_silent_at_neutral |
| 33 | Dtmf | Operational | Revision | yes | none | control | none |
| 34 | Hkf | DEMONSTRATION | Deduction | no | none | evaluate (demo) | context_blind_kernels_are_input_invariant |

### Counts (SOURCE, recounted from the table)

1. Maturity: 31 Operational, 3 Demonstration (19, 24, 34).
2. Tags: Deduction 11, Revision 11, Induction 8, Abduction 3, Counterfactual 1 (sum 34).
3. f32: 31 kernels hold float state; 3 ignore the context. 0 kernels hold an integer belief state.
4. Counterparts: 5 proposition-level (4, 6, 7, 8, 11); 0 integer; 29 none. Typed composable output: 3 via a counterpart (4, 6, 8), 0 from any kernel.
5. Roles (INFERENCE): evaluate 12, search 10, generate 6, control 4, revise 2.
6. Tests: 20 kernels have no test fn naming them at kernel level; id 6 is covered through its counterpart; 19 have none at either level.

### Relation to NAL rules (SOURCE + INFERENCE)

- Three enums name overlapping ideas: `RecipeInference` has 5 values; ledger `Law` has 4 (Deduction, Induction, Abduction, Analogy; no Revision, no Counterfactual); planner `NarsInference` has 5 (adds Revision and Synthesis, no Analogy).
- The recipes are control kernels. NAL rules are `TruthValue` laws applied through `Law`. 29 recipes have no proposition-level counterpart: their tag is a classification, not a derivation rule.

## 5. Executable machinery, and the chain

### Machinery map (merged = on main at `62e2481e4`)

| mechanism | status | executes | numeric |
|---|---|---|---|
| `run_recipes`, `dispatch_order` | merged | 34 kernels over an f32 `ThoughtCtx` | f32 |
| recipe vocab (`op_of`, FnIndex 0x90..0xB1, `inference_of`, `max_rung_admitted`) | merged, declared | labels only | int labels |
| `recipe_dispatch_bridge_probe` | lab | minimal interpreter, "NOT the general Turing-complete engine" | int |
| planner tactics (`rcr_abduce`, `tr_diverge`, `cas_abstract`) | merged | propose `Candidate`s (not admitted) | f32 |
| `asc_challenge`, `cr_synthesize` | merged | arena `observe`; no Candidate, no ledger record | f32 |
| `BeliefArena`, `Stamp(u64)` | merged | `Stamp` bit `id % 64` (ids 3 and 67 collide) | f32 truth, u64 set |
| `DerivationLedger` | merged | append-only; `derive` refuses ill-fitting steps; ablation at evaluation time; no retract | f32 truth; exact `SourceId` u32 |
| `warrant.rs` (`fire`, `ThoughtRef`) | merged | runs tactics 4/6/8 over grounded markers; `ledger.admit` at `:326-328`; judgment state constant Unknown x Open | f32 |
| `mediator.rs` `hydrate_from_ledger` | merged | ledger path to `pearl::hydrate`; "certification never moves here" (`:15`) | f32 + CE64 bits |
| `scent.rs` / `scent_learn.rs` | merged | ranks mediator leads; order only; trained once (`seen` set) | integer score |
| `lance-graph-nal` NalOps | merged | lowered to mask-risc programs (`FN = None`); revision = grouped fold by evidence class | integer (u8, i32, i128 commit) |
| contract `GadamerRevision` | merged | `new_independent_roots = encounter - ancestry` on masks; not wired to lanes | integer |
| contract certification / `EpistemicState5` / `RecipeRule` | merged | folds over population masks | integer |
| r2il binding (`prepare`, `run`, `run_native`) | merged | resolves a `MethodRef` once; 17 `EXECUTABLE` opcodes | integer |
| xlog cube (closure, join, delta log, `commit`, `rebase`) | merged | resident u64 planes; its "derivation" means a binding count | integer |
| xlog-relcomp-probe `tests/provenance.rs` | lab | FNV root, ATMS-label helpers test-local | integer |
| `dr-math-binding-probe` `relcomp::compose` (`relcomp.rs:211-223`) | lab | Boolean composition of two 64-row planes, one OR per set bit; counts `Work.row_ors` | integer |
| codegraph certificates | merged | verdict -> CE64 with W = arm lane; all-or-nothing attach | integer |
| codegraph publication lab | lab | branch over one W0, fenced commit, replay | integer |
| thought-git `SlotPool`, `ThoughtTables`, `squash`, `resolve::decide` | merged (resolver #2292 has defects) | lane values are CE64 words | integer |
| tesseract-rs `recover()` -> OGAR `AreaBranches` -> a2ui overlay | merged (cross-repo) | one pool, branches per correction | integer |
| sentinel-rs counterfactual worlds | merged (other repo) | `Factual` / `Counterfactual{branch}`; `SimulationOnly` refusal | integer |
| dismech causal replay | proposed | NarsTables lookup + CE64 forward, about 35 ns in the plan; D-DCR-3 queued | integer |
| Flow, MUL/CARE, Rubicon, DT64 `MethodRef` | UNVERIFIED | not mapped | n/a |

### The chain `Recipe -> FnIndex -> program -> MethodRef -> Cube operand -> derivation -> witness`

| link | verdict |
|---|---|
| Recipe -> FnIndex | EXISTS as a label (`recipe_vocab.rs:106-112`); the op does not execute |
| FnIndex -> program | ABSENT for recipes. R2IL `EXECUTABLE` has 17 opcodes, none a recipe (`binding.rs:102-105`). NalOps lower to programs but are not recipe-bound. UNVERIFIED: how the recipe band 0x90..0xB1 and the R2IL band separate |
| program -> MethodRef | EXISTS for R2IL methods (`binding.rs:152,197,376-385`); ABSENT for recipes and tactics |
| MethodRef -> Cube operand | PARTIAL; the join type is `MethodBinding` / `AlgebraRef` / `BindStore`, not `MethodRef`. DT64 internals UNVERIFIED |
| Cube operand -> derivation | ABSENT; two things share the word. Cube "derivation" = body-binding count. The ledger takes premises from a `BeliefArena`, not a cube |
| derivation -> witness | EXISTS inside the ledger (`Proof.roots`/`uses`, `Pooled`, `Sensitivity`, `support.rs:308-391`); not joined to the other witness forms |

**Net (INFERENCE): not complete.** Two partial paths exist; neither passes through the recipe catalogue.

- Tactic path: `Tactic -> Candidate -> Law -> ledger.admit -> Proof.roots`, driven by `warrant::fire` with a `ThoughtRef`. f32 truth.
- Integer path: `NalOp -> lower -> mask-risc fold -> Revised`, and R2IL `MethodRef -> run_native`. No recipe, no ledger.

## 6. Identity map

| identity | canonical form | state |
|---|---|---|
| resident lane (register row) | W = CE64 bits 53..58; lanes 0..63 | rows 1..63 exist; the tile as one type ABSENT; row 0 has no writer in thought-git |
| historical thought | `ThoughtRef { slot: u8, generation: u32 }` (`warrant.rs:74-78`) | EXISTS (A9); test `a_stale_handle_has_no_edge` |
| recipe | `u8` 1..=34; planner consts RCR 4, TR 6, ASC 7, CAS 8, CR 11 (`tactics.rs:32-40`) | EXISTS |
| derivation | `DerivationId(u32)`, per ledger instance (`support.rs:239`) | EXISTS; no global id |
| chain | `ChainId(u32)` in the ledger only (`support.rs:235`) | `ChainId <-> lane` map ABSENT; `fire` takes both as separate arguments (`warrant.rs:278-284`) |
| proposition | planner `CStmt{u16,cop,u16}`; nal `Statement` + `NodeGuid`; CE64 term indices u8 | THREE forms; no canonical one |
| cell | oracle `Cell`; offers = `changed_lanes(addr)` | EXISTS; no cell -> proposition map |
| evidence | `SourceId` u32 (exact); `Stamp(u64)` (lossy); nal `&[u64]` (exact); `EvidenceMask`; `EvidenceSourceId` + `SupportReceipt`; codegraph FNV-1a revision | FIVE+ representations; no maps between them |
| revision / version | oracle `Version`; `DatasetVersion`; `FrameRevisions`; `RouteVersion`; xlog `Frame`; `revision_index u16` | MANY; unified: no |
| recipe-to-thought stamp | `inference_of` -> CE64 mantissa (`recipe_vocab.rs:244-250`) | no caller found; bits 46..49 unruled; firewall: TRAP (D5) |
| certificate / arm | `Certificate{arm, writer, callee, site, revision, ..., edge}` (`certificate.rs:243-263`) | EXISTS (codegraph) |

Correction to premise (c): a slot+generation join DOES exist at the judgment level (`ThoughtRef` on every `Judgment` and `Marker`). What is absent is a `ChainId <-> lane` map and any write of a judgment into a lane's CE64 (judgment state is the constant Unknown x Open, `warrant.rs:268-270`).

## 7. Interaction patterns

"Register reading" is INFERENCE. Nothing in that column is implemented. Firewall verdicts come from the co-architect pass.

| pattern | supporting mechanism today | gap | register reading | firewall verdict |
|---|---|---|---|---|
| branch | `SlotPool`/`ThoughtTables`; OCR `recover()`; codegraph lab; certificate arms = lanes | no branch type carries a recipe or tactic chain | claim a free row: presence 0 -> 1; one hypothesis per lane | OK; no recipe tag in the row (A1, A2) |
| compose | tactic -> `ledger.admit`; NalOps lower to programs | recipes do not compose over typed propositions | AND of lane masks; predicates as ternlog over bit-planes | OK as masks; never as a decoded tuple |
| converge | `resolve::decide` per thought | per-thought lookup, `raw5>>2`, lane counting | admissible set = W word AND cert-plane predicate; bit-serial max; popcount | OK; ordering key is D1 |
| corroborate | ledger pools independent proofs; `GadamerRevision`; nal classes | roots not joined to lanes | read from the ledger (exact `SourceId` roots), joined to lanes by `ThoughtRef`; count NEW roots, never lanes; not a bit-plane read | ADOPT A2 (R-CC2, A7) |
| challenge | `asc_challenge`; oracle Contradiction/Divergence; certificate arms | not wired to an offer's own evidence | another row whose cell plane differs, ANDed with an independent-source mask | OK; a challenge never moves 59..63 by count |
| invalidate | ledger `Ablation` (evaluation only); `Proof.uses`; `DeltaLog` retire + refresh; test `w0_index_branch_probe` | no retract or dependents in the ledger | dependents from the ledger's `Proof.uses` closure, mapped to lanes by `ThoughtRef`; invalidate is a view | PROBE P5; never removal (A10) |
| reuse | credit for shared premise (`support.rs:844`); `grounded_since`; R2IL plans prepared once | no admission rule for a reused conclusion (F10) | a reused conclusion = a row read by another lane's fold, admitted only if independent | PROBE |
| recombine | `cr_synthesize`; joint ablation; GoT has no code | no k-offers -> new value operation | a new row written under a landed synthesis thought | PARK (GoT only as a landed synthesis) |
| rebase | `rebase` / `rebase_onto`; codegraph "land recomputes against current W0" | replay through a recorded Divergence untested | recompute the row's cell plane against a new W0 row | OK |
| suspend | `RevisionKind::{Suspended, ContradictionPreserved}`; oracle Divergence stays open | recipes have no suspend | presence stays 1, cert planes below Supports, excluded from the AND | OK |
| squash | `squash.rs`; younger belief wins (`slots.rs:280-288`) | recency vs belief order (D2) | squash = row folds of deltas; revision is a separate fold | younger-wins is a TRAP on open competing offers (A10) |
| replay | `scent_learn` `seen` set; ledger replay counts once; codegraph L6; dismech proposed | no replay for recipe chains | refold rows from the ordered op log; any (lane, address) mismatch fails | PROBE |

**Withdrawn items stay withdrawn** (SOURCE: plan `:92-97`). These were withdrawn in reaching the #2245 model: a `SlotPool`<->`ThoughtTables` join; a per-row witness lane (W is the register in scope); thought-git as a `LaneSource`; a `w` lane on xlog `DeltaLog`; a per-table presence map. Any idea in this map that implies one of them is SKIP. Neither §11 P1 nor §13 item 3 implies one (INFERENCE): P1 reads existing register words in place for a test, and a root mask is evidence identity, not a witness lane. Any implementation of either must still add no stored W, no per-row witness lane and no `LaneSource`.

## 8. Responsibility crosswalk

| row | claim under test | verdict | evidence |
|---|---|---|---|
| NARS recipes (34) | "NARS methods runnable as programs over belief state" | CORRECTED | catalogue of f32 control kernels; 5 prop-level counterparts; 0 integer; no FnIndex-bound program |
| NAL tactic chains | "tactics -> Law -> ledger run as chains over one givens set" | CONFIRMED for 4, 6, 8; CORRECTED on form | `fire` admits via `ledger.admit`; f32 truth; `Law` has 4 values; ASC/CR are arena observations; nothing lands a judgment in a lane |
| NARS F/C | "integer key C*(2F-255)" | CORRECTED | planner and shared `expectation` are f32; u8 F/C codes live in `lance-graph-nal`; the integer key exists only as private copies |
| Pearl certification | "asks, measurement certifies; never from F/C" | CONFIRMED | `causes()` needs intervention-backed sources (`certification.rs:278-290`); `mediator.rs:15`; test `a_judgment_is_never_promoted_by_its_premises` |
| CE64 register | "belief state is one 64-row register incl. W0" | CORRECTED as an implementation claim | no type holds the tile; no row-0 writer in thought-git; #2160 contract UNVERIFIED |
| Cube / DR / DT | "Cube lends operands; DR/DT addresses" | CONFIRMED for lending; DT64 `MethodRef` UNVERIFIED | `CubeLanes` (`lend.rs:22,82,125`); XLOG uses `AlgebraRef`/`MethodBinding` |
| OGAR / loco | "FnIndex is how recipes become executable" | CORRECTED | labels only (`recipe_vocab.rs:63-64`); R2IL executable set has no recipe op |
| XLOG / DerivationLedger | "XLOG derivations are ledger records" | CORRECTED | XLOG "derivation" = binding count; no code joins them |
| Flow, MUL/CARE, Rubicon | no claim | UNVERIFIED | not mapped |
| mask-risc | "integer fold engine under NAL/XLOG/R2IL" | CONFIRMED | `Revision::lower` (`nal.rs:253-256`); `FoldDialect`; cube programs |
| thought-git | "lane = thought; resolver ranks beliefs" | CONFIRMED with the premise split | resolver defects as in the prior map |
| Lance | "versions are the episodic substrate" | UNVERIFIED in code | workspace doc says so; mapped code shows lab WAL/fence tests with no Lance |

## 9. Domains

Per-domain verdicts of the prior map stand unless "changed" says otherwise. An existing domain algorithm may be an evaluator inside a thought, not a competitor.

- **OCR documents (LIVE).** Cells: a correction with two lanes and a landed lane or None (tesseract-rs #140 -> OGAR #425 `AreaBranches` -> a2ui-rs #85). Recipes: none wired (SPECULATION: RCR, TR as candidate generators). Independent evidence: `pearl::reason` + `revise` over a sealed archive (prior map). Admission: strict leader or open. Cost of a wrong resolution: silent text corruption. Changed: "no live OCR consumer of thought-git" is out of date.
- **codegraph / Verus.** Cells: (writer, invariant) certificate; lane = arm; lane 0 = unmodified code. Independent evidence: census, execution oracle, intervention; Verus row = at most Direct x Supports (`certificate.rs:151-161`). Admission: `attach_certificates`, same crate revision only. Smallest experiment: read `certified(...)` as a lane-mask fold across arms 0..63 and compare with the per-certificate loop (INFERENCE).
- **SOC / Sentinel.** `WorldId::{Factual, Counterfactual{branch}}`; counterfactual findings refuse causal certification (`SimulationOnly`). Smallest experiment (INFERENCE): hold one counterfactual world as a lane whose findings are refused certification; the refusal fires on it and stays silent on factual findings. Whether `Counterfactual{branch}` maps to a lane: UNVERIFIED. OpenObserve / Vector-VRL: UNVERIFIED.
- **dismech / MedCare.** Plan-level: NarsTables lookup + CE64 forward; D-DCR-3 queued. MedCare-rs is not local. Clinical admission and cost: SPECULATION.
- **report-rs + dir-sim.** Not re-read; prior verdicts stand (report-rs PROBE; dir-sim disputed PROBE-narrow vs SKIP).
- **chess / NNUE.** Prior SKIP as resolver. The search score is an evaluator inside a thought; "domain algorithm alone" is the F15 baseline.
- **Query execution / scheduling.** Prior SKIP. R2IL procs and the xlog cube are the substrate, not a resolver domain.
- **P7 order.** OCR (live) and codegraph first; SOC WorldId counterfactual and dismech D-DCR-3 next.

## 10. Outside work

Grades: READ-IN-FULL / SECTION-READ / ABSTRACT-ONLY / SECONDHAND. Anything not read is not claimed.

| work | grade | it has that we lack | integer-expressible |
|---|---|---|---|
| ONA | README SECTION-READ; paper SECONDHAND | event-driven control, procedure learning (README only) | `lance-graph-nal` constants already cite ONA `Config.h` (`lib.rs:214-220`) |
| Du et al. multi-agent debate 2305.14325 | READ-IN-FULL | rounds of independent answers then reading others | rounds and agents integer; answers are text |
| DRed | SECONDHAND | over-delete then re-derive | set-based; count handling unverified |
| Hyperon / MeTTa / PLN 2310.18318 | SECTION-READ | named inference control as the open problem; history-mined choice | unknown from read text |
| Lieder & Griffiths strategy selection | ABSTRACT-ONLY | per-strategy value-of-computation (not read) | `scent_learn` is the local analogue |
| Pearl twin networks | SECONDHAND | shared exogenous variables across worlds | primary text not read |
| ToT, GoT, self-consistency, speculative decoding, AlphaZero/MuZero, ATMS, AGM, NARS, Dung, Stockfish TT, Dolt/Automerge, SSI/CP-SAT, survivorship | prior map grades | see prior map | see prior map |

New this round: nothing read describes duplicate-evidence detection in ONA, Hyperon or debate text. `lance-graph-nal` INDEPENDENT / DUPLICATE / OVERLAP classes do.

## 11. Exploration map

**ADOPT-NOW** (recommendations, not authorization):

- A1 Never stamp a recipe tag into a register row (`inference_of` unused for rows).
- A2 Corroboration = count of NEW independent roots, read from the ledger, never lanes. Replaces the `duplicate_lanes_corroborate_once` semantics in `resolve.rs`. Falsifier: 63 lanes on one root vs 1 lane on a new root decides by roots.
- A3 `Stamp(u64)` (id%64, lossy) may refuse an overlap, never admit independence. `SourceId` u32 is the exact identity. No sixth root representation.
- A4 Any stored reference to a thought carries the generation (`ThoughtRef`). A bare W in a record is a TRAP.
- A5 XLOG "derivation" (binding counts) is not provenance. `DerivationLedger` is the one derivation store. `lance-graph-nal` is a stateless operator. (True of the f32 tactic path today. The #2245 fold path writes CE64 words at W and is not a ledger record unless lowered to the fold, §3.)

**PROBE:**

- P1 (smallest next experiment, standalone) F17: bit-plane resolution over the 63 live `SlotPool` words equals a decoded reference on a planted 256-cell fixture (ties, certification gaps, F/C disagreement of at least 20 percent each). Disables: drop the W-word AND, scan LSB to MSB, drop the cert AND. Runs both D1 keys and reports disagreeing cells. Under §2a the certification-AND read is the decided path; the D1 key runs test only the try-first order (§14 D1).
- P2 REPLACED: probe the relcomp fold step under W instead (deduction P1 o P2 at W1, W2 with W0 fallback; equality vs a decoded reference; disable: drop the W0 fallback). SOURCE for the step: plan `:69-73`, `relcomp.rs:211-223`. The earlier `land_proof` seam probe (ThoughtRefs landing `Judgment.truth` into rows) is withdrawn with the DerivationLedger direction (§3).
- P3 The 34 as order-2 selectors: F13 eligibility (34 ids x 32 Epi5 states = 1088 pairs through `RecipeRule::admits`, as a lane mask) + F14 utility separation. Recipes as order-2 selectors stands. The existing selection owner is ACT-R `arbitrate` over `Lanes` (present / eligible / evaluated u64 masks over W plus two 64-wide score lanes, plan `:48`), used only where no certification exists yet (try-first). M4 (ScentLearner split) is the deferred learning owner; the utility carrier is M4, not new (plan `:44`, `:114`).
- P4 F15 multi-chain advantage; budget = `fire` calls (or kernel invocations), yield = new independent roots (admits are output, not cost; the domain-algorithm arm has none); six arms A-F; kills K1-K4 (K2: a single adaptive chain at 2B matching multi-chain at B means compute, not structure).
- P5 Invalidation: dependents derived from the ledger's `Proof.uses` closure and mapped to lanes by `ThoughtRef` (F6). Invalidate is a view, not removal.
- P6 Chain admission: F16, four policies (last-step, all-or-nothing, longest verified prefix, dependency-closed).
- P7 Domains: see §9.

**PARK:** order-3 strategy learning (no carrier); unifying the five root representations; ATMS nogoods; GoT aggregation (only as a landed synthesis); Lieder & Griffiths value-directed selection (abstract only); report-rs, chess, query/scheduling (the domain algorithm stays an evaluator inside a thought).

**SKIP:** completing Recipe -> FnIndex -> program for the 31 f32 kernels; any f32 crossing into register rows beyond the one grandfathered hydrate seam; self-consistency / debate / lazy-SMP voting as evidence (A7); bridging XLOG derivation to the ledger by name; recipe 31 (Icr) cited as Pearl counterfactual; AlphaZero pUCT/Q (float).

## 12. Falsifiers F1-F17

Coverage comes from existing test names; none re-run this round. Common fixture FX: committed golden bytes, xorshift64 seed, 64-row register (row 0 = givens), 256 cells, W words with popcount 2..8, exact root masks; a planted subset of at least 20 percent where the naive answer differs; a can-fire and a stay-silent case; integer equality only; disable runs read the exit status and the `test result:` line.

| id | property | existing coverage | kill | disable |
|---|---|---|---|---|
| F1 | clone invariance: replaying one root never raises evidence | PARTIAL (`replayed_material_cannot_raise_evidence`; `the_second_landing_of_the_same_thought_earns_nothing`) | any cell whose count rises on a clone | count lanes instead of roots |
| F2 | independent revision: a new root that survives attack raises evidence | PARTIAL (`a_new_root_that_survived_attack_reaches_commit`) | a new independent root fails to move the count | treat all roots as one |
| F3 | order invariance of offers | NONE | any cell whose winner depends on offer order | resolve in arrival order |
| F4 | squash invariance: squash does not revise knowledge | PARTIAL (protected_readers d2-d4; squash_gate p2/p3; winner unchecked) | winner differs before and after squash | revise inside squash |
| F5 | lane reuse: a reused slot reads nothing of its former thought | PARTIAL (`a_reused_slot_does_not_read_the_former_thought`; `a_stale_handle_has_no_edge`; no generation-qualified masks) | a stale mask reaches a new thought | drop the generation check |
| F6 | dependency invalidation | PARTIAL (`w0_index_branch_probe` `deps_closure`; no ledger retract) | dependents by mask differ from `Proof.uses` closure | skip the root-mask AND |
| F7 | independent survival | NONE | a root removed leaves a dependent live | ignore retire |
| F8 | admission separation: landing crosses only through the gate | PARTIAL (`the_mul_gate_decides_whether_the_write_crosses`) | a write lands without admission | bypass the gate |
| F9 | recipe composition (use `warrant::fire`, never `run_recipes`) | NONE | composed chain differs from stepwise | compose via the f32 context |
| F10 | cross-chain reuse | PARTIAL (`a_chain_is_credited_when_a_premise_is_shared`) | a reused conclusion earns independent credit | drop the independence check |
| F11 | revision fencing | PARTIAL (`a_fenced_land_keeps_the_thought_for_a_retry`) | a fenced land is lost or applied | remove the fence |
| F12 | resource pressure | PARTIAL (recency only: `a_squash_keeps_the_absorbing_lane_and_the_younger_belief`) | pressure evicts an unresolved alternative | evict by rank |
| F13 | recipe eligibility as a lane mask | PARTIAL | 1088 pairs: any pair differing from the reference | drop a required fact |
| F14 | meta-learning separation: utility never moves truth | PARTIAL | utility write changes any 59..63 plane | write utility into the row |
| F15 | multi-chain advantage (arms A-F, equal `fire`-call budget; yield = new independent roots) | NONE | K1-K4 as in P4 | share evidence without reuse admission |
| F16 | joint chain admission (four policies) | NONE | policy outputs disagree on a planted dependency chain | admit last step only |
| F17 | bit-plane resolution equals decoded reference (new) | NONE | any of 256 cells differs, in either D1 key | P1 disables |

## 13. Missing machinery

Corrected by the verdicts. Items 1 and 2 are the ones P1 needs; item 8 is replaced (§3); the replaced P2 needs the W0-fallback read of §2a.

1. A holder for the 64 x u64 register as one value, with presence per row. Who writes row 0, and when (D4).
2. A bit-plane read over CE64 words: plane extraction for F, C, certification, topology, W. ABSENT.
3. A canonical evidence-root form joined to W; a generation-qualified per-lane root mask; maps between the five representations (PARK as a unification, but the join to W is needed).
4. An integer proposition-level inference path: planner `TruthValue` and `Law::apply` are f32; `lance-graph-nal` has no W4 truth laws or W5 syllogisms (`lib.rs:64-67`).
5. A typed integer interface from a control kernel's context to a slot's belief word: none. Firewall ruling: no recipe tag is ever written there (D5).
6. A recipe-bound executable program: SKIP for the 31 f32 kernels. Order-2 selection needs only a lane mask over `RecipeRule`.
7. Retract / invalidate / dependents in the ledger, though `Proof.uses` records dependency; no lane-level nogood (PARK).
8. REPLACED (was the `land_proof` seam). Order 1 per #2245 is a fold over DR planes in scope at W, relcomp-shaped and lab-only today, with results written as CE64 words at W (plan `:69-73`). A seam that lands planner `Judgment.truth` into rows would join the f32 ledger path to the register, a second derivation store unless it is lowered to the fold (A6). Ledger roots and counts stay in the ledger.
8b. Separately, a measurement-side evidence writer for bits 59..63 (ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE); never bundled with landing. Judgment state is the constant Unknown x Open.
9. A `ChainId <-> ThoughtRef` map; the "chain" name split.
10. A carrier for recipe utility with scent_learn's signature, plus a training outcome and replay guard. ABSENT. Order 3, PARK. The carrier is M4 (ScentLearner split, deferred learning owner; plan `:44`, `:114`), not new.
11. A cross-chain reuse admission rule and a chain-landing rule (F10, F16).
12. One authority between pool recency and belief order on squash (D2).
13. The shared integer expectation key and its placement (D1, D3).
14. Resolver fixes: per-offer evidence read as the register join, a declared Epi5 reading instead of `raw5>>2`, no lane counting.
15. A cell -> proposition map (u16 `CStmt` vs u8 CE64 terms).
16. A ruling on the three inference enums (RecipeInference 5, Law 4, NarsInference 5).
17. UNVERIFIED, not searched: Flow, MUL/CARE, Rubicon, DT64 `MethodRef` internals, #2160 text.

## 14. Decisions needed

- **D1 Ordering key on the register: SUPERSEDED-BY-PRIOR-ART.** The 2026-12-01 amendment (plan `:75-80`) makes ranking a try-first order only: conclusions never compete in one cell, certification promotion decides, selection is an ABI filter. The key question survives only for ACT-R `arbitrate`'s order, where no certification exists yet. OPEN TENSION for the operator, not a ruling: the resolver merged in #2292 ranks offers into a landing, which is in tension with the amendment. Earlier text, kept for history: `C*(2F-255)` is a product of two fields, so it is NOT a plain bit-serial max over the F and C planes. Options: (a) compute a transient 64-lane integer key inside the fold (a fold-local lane, not a tuple), then bit-serial max over its planes; this keeps the prior map's key. (b) Declare a lexicographic order (C, then F); plane-separable, but it changes the ordering's meaning from most-expected to most-evidenced (C=255, F=0 would outrank C=254, F=255: a confident-false offer wins). Plane cost alone must not decide it. F17 runs both references and reports disagreeing cells.
- **D2 (carried) Squash.** Belief-neutral (refuse, or keep the loser as a preserved divergence) vs younger-wins. Firewall: younger-wins is a TRAP on open competing offers (A10).
- **D3 (carried) Placement** of the shared integer expectation key.
- **D4 Row 0 (W0) writer.** Only canonical admission may write it; who and when is open.
- **D5 CE64 bits 46..49: unruled.** Firewall ruling to record: NO recipe tag is ever written there (`inference_of` stamping is a TRAP under A2). If anything, only the Law of an admitted ledger derivation.

## 15. Corrections to the prior map (#2293)

1. "No live OCR consumer of thought-git" is out of date: tesseract-rs #140 (46006e9), OGAR #425, a2ui-rs #85.
2. "Per-offer evidence record" is superseded for belief (F, C, certification): those are the register read (A13, 8b, 8c). Per-offer evidence roots stay in the ledger, joined by `ThoughtRef`; no new store.
3. Historical thought identity exists: `ThoughtRef{slot, generation}` (`warrant.rs:71-79`).
4. Codegraph writes lane-0 certificate words (`certificate.rs:196-205`) and reads them via `project_state5` (`:207-222`). They are certificates, not register rows.
5. The prior consolidated map and resolver #2292 rank offers to land one; the #2245 12-01 amendment says certification promotion decides and selection is an ABI filter (plan `:75-80`; §2a, §3, §14 D1). Not a ruling; the tension is OPEN for the operator.
6. The map did not read the virtual tuple bag over the register contract (#2160 / #2245), the Lance-context refactoring, xlog Cube as a bag, or thoughts over the bag. §2a adds them. The `land_proof` / DerivationLedger direction is replaced by the fold over DR planes at W (§3, §11 P2, §13 item 8).

## 16. Not searched

Flow (`lance-graph-flow`), MUL/CARE, Rubicon admission internals, DT64 `MethodRef` internals, OpenObserve / Vector-VRL beyond names, MedCare-rs (not local), Linear. Thought-git sources were not re-read in full this round (V7 verified only). For §2a, the reconciliation plan lines 1-140, the bag doc, the register contract C6 section and `relcomp.rs:190-249` were read; dt64 `lane.rs`, mask-risc `ir.rs:157` and causal-edge `layout.rs` are cited through the plan and not re-read. Literature read in full: Du et al. only. ONA paper, DRed and Pearl twin networks are SECONDHAND; Lieder & Griffiths is ABSTRACT-ONLY. The fact maps are navigation; every cite above that is not a verified fact (V1-V11) is the map's own line number.

STATUS: open | OUTCOME: map of recipes x NAL tactic chains x the 64 x u64 register; order 1 per #2245 is a fold over DR planes at W (relcomp-shaped, lab only), the planner tactic -> ledger path is a separate f32 path, resolution is certification promotion plus an ABI filter (ranking is try-first only), the 34 recipes read as order-2 selectors owned by ACT-R `arbitrate` over `Lanes` with M4 as the deferred utility carrier, order 3 has no new carrier; 5 ADOPT-NOW, 7 PROBE (P2 replaced by the relcomp fold step under W), nothing built or ratified | OPEN: D1 SUPERSEDED-BY-PRIOR-ART with an OPEN tension (resolver #2292 ranks into a landing vs the 12-01 amendment), which component promotes certification and under which verification, the lance-context refactor (EXO-351 boundary), generation on the 6 W bits, D2 squash policy, D3 key placement, D4 row-0 writer, D5 bits 46..49; row-0 presence (the #2160 register contract, `lane_law.rs` and `register-contract-reconciliation.md` §0, was read earlier in the session; who writes row 0 is open); F17 unrun
