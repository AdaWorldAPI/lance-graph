# Coresearch: predictive branching (branch, resolve, commit) beyond OCR — consolidated

**Date:** 2026-12-04 · **Status:** OPEN — exploration map; ratifies nothing, nothing built · **Councils:** three independent `/coresearch` runs on the same question the same day, consolidated here. Each run: premise gate, 5–6 scouts, crosswalk, 3 co-architects; run C also a second premise pass on its map. The three source entries are retired into this one; git keeps them:

| run | former entry | commit |
|---|---|---|
| A | `2026-12-04-coresearch-predictive-branching-beyond-ocr.md` | `60fb2271f` |
| B | `2026-12-04-coresearch-thought-git-predictive-branching.md` | `f256ec43f` (#2291) |
| C | `2026-12-04-coresearch-predictive-branching-additional-harvest.md` | #2293 |

Where the runs agree, a claim is stated once. Where they disagree, the disagreement is recorded with each run's evidence and left for the operator.

## Question

Thought-git's `SlotPool`: W0 = main, W1..=63 = live thoughts, each owning one `CausalEdge64` with W = its lane. In `oracle::next_version`, an offer against a given is a recorded `Contradiction`. Two different offers for one ungiven cell are a recorded `Divergence`, and neither lands.

The proposal: up to 63 conflicting contexts reason in parallel, then resolve before landing on W0, by:
1. higher certification;
2. higher expectation from F/C;
3. corroboration by independent lanes;
4. givens never overwritten;
5. an unresolved tie stays a visible Divergence.

A chain (a branch of a branch) lands only if its last step resolves. Where else does this give a real advantage?

## 1. Premise: split (all three runs)

- **Granularity.** One CE64 per live thought (`slots.rs:27-32, 100-101`), born `ZERO` with no class (`slots.rs:164`). A Divergence is per cell (`oracle.rs:37-41, 89-100`), and the oracle `Thought` carries only bare `u64` writes (`fixtures.rs:44-48`). Nothing maps a cell to an edge. **As proposed, rules 1–3 rank whole thoughts, not the values offered for a cell.**
- **Two resolvers, neither reading a belief (run A).**
  - The lab oracle works per cell.
  - Execution (`ThoughtTables::land` / `rebase` / `rebase_onto`) works per thought, in landing order: it has no value set, no Divergence record, only pairwise `diff` / `differs` / `changed_lanes`.
- **Certification** is earned for the measured edge's own relation, against a sealed `CertificationModel` (planner `pearl.rs:232-235, 283-426`; contract `certification.rs:118-136`, derived from folds `:335-356`). It is comparable only between offers about one relation under one declared Reading.
- **Rule 4** is a precondition, not a rank: givens are filtered before offers are collected (`oracle.rs:74-85`). **Rule 5** is the default outcome. It holds in the lab only; execution has no tie record.
- **"Chain" names two things.** One is the in-lane thought sequence: squash lands the final state of all Commit steps, so earlier steps land even when the last is Plan or Prune (`squash.rs:32-52`). The other is branch-of-branch lineage (`slots.rs:219-228`).
- **The pool already resolves beliefs, by recency.** On squash the younger `belief_born` wins (`slots.rs:280-288`, commit `9148231b1`: "as its writes do"). The `D-TGA-5` gate instead targets the lane with the most ops. Any belief order competes with this.
- **"Lane" has three meanings**: `Cell.lane`, `squash::Lane`, `ThoughtLane` (= W). Here "lane" means W only.

**Where the property belongs.** Rules 1–3 can decide a cell only once each **offer** carries its own evidence: its own CE64 certified against its own sealed model under a declared Reading, plus its own source-root stamp. This is the root of every PROBE below.

## 2. Code facts (verified first-hand in at least one run; current main `95c84dd2c`)

- **A resolver now exists on main.** `resolve::decide` (`crates/lance-graph-thought-git/src/resolve.rs`, merged in #2292, byte-identical to `a87c812ce`) ranks each value by:
  1. the best belief's certification via `Certification3::entails`;
  2. `c·(2f−255)`;
  3. distinct offering lanes.

  It lands only a strict leader with a key above 0; otherwise it stays open. Runs A and B predate the merge.

  Defects, read at source:
  - it looks up the belief per thought (`resolve.rs:166-173`);
  - it reads certification as `epistemic_raw5() >> 2` (`:147`), not through a declared Epi5 reading (`project_state5`, which `pearl::revise` requires);
  - it counts lanes, which R-CC2 forbids as evidence (§3).
- **Rules 1–2 already run in integer form outside thought-git.** tesseract-paperless `rank()` / `better()` order suggestions by certification, then `c·(2f−255)`, then evidence count. Certification comes from `pearl::reason` (SO) + `revise` over a sealed archive population under a declared Reading, per target (`auto_match.rs:832-866, 903-934`). On a full tie the first target wins, which breaks rule 5.
- **W is written as a position in three tesseract-rs sites, against the 2026-12-04 ruling** (master `22d2c59`; also seen at `6864cff`):
  - `auto_match.rs:790-791` (list index);
  - `consistency.rs:797-811` (triple index);
  - `tesseract-ogar/src/reasoning.rs:395-404` (triple index).
- **No live OCR or NNUE consumer of thought-git** (run B, over tesseract-rs `*.rs` + `Cargo.toml`). The real dependents are `cognitive-shader-driver` and `lance-graph-dir-sim`.
- **Integer expectation:** every shared `fn expectation*` on main returns f32 (`causal-edge edge.rs:344`, planner `nars/truth.rs:36`, three in the contract), and CE64 revision runs through f32 (`edge.rs:703`). The integer key exists only as private copies (`resolve.rs`, `auto_match.rs:141-155`).
- **Integer independence exists but is unwired to lanes.**
  - `contract::revision::GadamerRevision`: `new_independent_roots = encounter − ancestry` as bitmasks; only a new root is `IncreaseEligible` (`revision.rs:326-415`).
  - `lance-graph-nal` independence classes: INDEPENDENT / DUPLICATE / OVERLAP refuses / NO_PROVENANCE refuses.
  - `Stamp::disjoint` is lossy (`1 << (id % 64)`: ids 3 and 67 collide).
- **Float decisions in scope:**
  - OCR `decide_endorse` (f32 margin 0.02, `consistency.rs:424-439`);
  - planner strategy affinity and plan cost;
  - `CausalEdge64::revision`;
  - `support::select`.

## 3. Rulings that bind

- **R-CC2** (DECISION 2026-10-23, `2026-10-23-coresearch-thought-git-markov-cc2.md:166-208`): "Agreement among lanes, at any count and with any root diversity, never confers proof authority. It never moves 59..63." No majority vote; the head is preferably a new synthesis that carries a proof.
- **R-F3:** lanes share manuscript, tokenizer and model, so they are not independent evidence (`2026-10-23-coresearch-thought-git-markov.md:18-19`). D-HL-3 (queued): independence is the evidential base; a rule keyed on the layer must fail.
- **Lifecycle contract:** "No automatic merge". Review is authorization, never computation, and competing revisions need an explicit conflict decision. RFC #1604 (PROPOSAL) bans latest-wins for truth.
- **D-TGB-0:** last-writer-wins is a pre-registered disable that must go red. **R-5D:** a resolved Divergence keeps a witness.
- **Gadamer:** re-reading inherited material never raises certification.
- **Open:** the anomaly predicate (`thought-git-basics-v1.md:258`), D-SRAM-6 (candidate resolution), D-TGA-6 (MergeQueue), ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE.

## 4. The five rules, consolidated

| rule | consolidated reading | basis |
|---|---|---|
| 1 certification | **A gate within one relation and one declared Reading, never a cross-lane sort key.** Read through a declared Epi5 reading, never `raw5 >> 2`. An unlanded offer above CausalCandidate is refused (no executed intervention), not counted as a strong vote. When agreeing offers are pooled, the pooled value takes the weakest certification among them, so one certified offer cannot lend its rung to the others. | `Certification3` is a total cumulative order (`epistemic_state5.rs:223-255`); only an executed PO earns Causes. Expressiveness (Pearl's hierarchy) is not a ranking theorem (ABSTRACT-ONLY). |
| 2 expectation | **Different values: higher expectation. Same value: revise if the evidential bases are disjoint, else keep the higher confidence.** The integer key is `c·(2f−255)`. | NAL 2012 Table 4.3, pp. 39–42, read in full (run A); NAL spec §3.4. |
| 3 corroboration | **Never a ranking vote and never moves 59..63** (R-CC2). It can enter only as F/C revision behind a new-root gate (`GadamerRevision`, or the `lance-graph-nal` classes), over per-offer source-root stamps, never over lane counts. A child and its parent count once. | R-CC2, R-F3, D-HL-3; NARS stamp disjointness; self-consistency Table 1: a plain count ≈ a weighted sum (74.4 vs 74.1). |
| 4 givens | **Holds everywhere.** A precondition, not a rank. | `oracle` rule 2; W0 is borrowed and unwritable in `spaces`. |
| 5 visible tie | **The default outcome.** Execution and auto_match have no tie record today. A tie is never broken by thought id, landing order or recency. | Dung grounded labelling leaves mutual attacks "undec". |

**Two stages (run C, second premise pass).**
- **Stage A, declared:** givens refuse, and a declared ClassView tier filters (declared-before-physical, negative-evidence-wins). Either may land; applying a declaration is not a merge.
- **Stage B, beliefs:** runs only among the offers Stage A leaves equal. Rules 1 and 2 decide per (cell, value). A strict leader is **proposed**, never landed silently.

**Resolution shape (run B, satisfying "No automatic merge" and R-5D).** The resolution is itself a landed `Thought` over `Version.divergences`. The consumer reads the Divergences, picks per cell, and lands one Commit thought through the unchanged `next_version`. The Divergence stays recorded in version v as the witness, and the resolving thought is the new synthesis R-CC2 prefers. Evidence enters through a consumer hook `Fn(Cell, u32) -> Option<(CausalEdge64, u32)>`, the rebase caller-hook pattern (`spaces.rs:754-826`); thought-git gets no cell→edge map.

## 5. Domains

| domain | cells | a lane writes | given | decided today | cost of a wrong resolution | verdict |
|---|---|---|---|---|---|---|
| **OCR word correction** (tesseract-paperless `consistency.rs`) | (line, role) word | a candidate lemma + integer edge | high-confidence OCR words | f32 margin 0.02 (`:424-439`); `resolve::decide` with two lanes, all Open, so expectation alone decides | silent text corruption | **PROBE (strongest case)**: per-cell rules 1 → 2 → evidence replaces an f32 decision; ties stay visible (P-OCR-CORR) |
| OCR suggestions (`auto_match.rs`) | document × target | a suggestion edge (a list today, not lanes) | assigned metadata | rules 1 → 2 → evidence, integer; full tie: first wins | wrong tag; a human confirms | **ADOPT-NOW, two fixes**: a full tie records a Divergence and suggests nothing; W stops carrying a position |
| **report-rs reconciliation** | basis field / matrix cell | column → field mapping; one source's value | approved FieldMapping / policy; the raw workbook value only for the workbook source | `AmbiguousIdentity` refuses the whole revision (`reconcile.rs:82-100`). The ledger ranks one key's candidates **across sources** by `(Watermark, IngestBatchId, SourceId)` (`source.rs:253-257, 470-478`), against its own doc that watermarks compare only within one source (`:26-28`) | a wrong figure in a delivered report | **PROBE**: per-cell refusal instead of per-revision, gated on a per-mapping evidence edge; values from different sources are incomparable, so they record a Divergence. Whether two sources ever write one key (`register`, `:313-319`) is untraced |
| dir-sim / IAM | identity × attribute / address row | one source's claim (AD, Entra, Exchange forward and backsync) | the authoritative cloud witness / observed W0 | conflicts listed, nothing lands (`validate.rs:466-497, 669-680`; `iam_policy.rs:216-380`); "negative evidence wins" table exists, no merge path yet (`observe.rs:22-24`, claimed) | wrong mailbox or wrong access: the highest cost | **DISPUTED**: PROBE-narrow (A, C) vs SKIP (B). A: the simulator holds ground truth, so whether corroboration can lawfully resolve a contested row is measurable. B: sync order is not recorded, so there is no ground truth, and ownership is single-writer, so resolving it by belief is a category error. Agreed: abstaining on conflict is already rule 5; branching adds audit, not correctness |
| ruff → OGAR transcode | behaviour reading per classid (Depends / Constrains / Onchange / ActionDef) | an alternative reading, certified by a parity-oracle verdict | harvested SPO facts, minted classids, codebook | fixed precedence Depends > Constrains > Onchange (`ogar-from-ruff lib.rs:614-635`); declared > physical (`:341-360`); unmapped → 0 (`mint.rs:265-270`); codebook copies disagree → panic | wrong behaviour transcoded silently | **DISPUTED**: PROBE (A, C) vs SKIP (B). A: the best fit, since a parity verdict is a measurement; offline lab only, the build reads a reviewed artifact. B: no alternative readings exist today. C: the visible tie + resolution record only, no belief ranking (classids are never minted here). Kill line, shared: 0 classids with two or more readings |
| chess / NNUE (stockfish-rs, nnue-dr64-probe) | root move | a variation with an i32 score (+ a mate/TB proof flag) | position, legal moves, tablebase facts | negamax, strict `>`, first-best (`trace.rs:311-317`); no TT, PVS or threads | weaker move | **SKIP as a resolver** (PARK in A): an i32 score totally orders moves and a move must be played. Borrow only pool policy: TT replacement by work invested (PARK) and the incremental = from-scratch replay test |
| query plans | DP memo group | a plan + cost | query semantics | strictly lower f64/f32 cost, tie first-writer (`planner ir/mod.rs:219-255`) | slower, never wrong | **SKIP**: no belief conflict |
| planning / scheduling | — | — | — | the kanban scheduler was deleted (`kanban_actor.rs:1-26`); strategy affinity is f32 | — | **SKIP** (PARK in A): no consumer |

## 6. Outside work: what it has that thought-git lacks, and the reverse

Best read grade across the three runs:

| work | grade | it has, thought-git lacks | thought-git has, it lacks |
|---|---|---|---|
| Tree of Thoughts 2305.10601 | SECTION-READ §2–4 | an evaluator over partial states (sure/likely/impossible is integer, ladder-shaped); deliberate search with pruning | givens, recorded contradictions, bounded slots with lineage; its scores are model opinion, not measured |
| Graph of Thoughts 2308.09687 | SECTION-READ §3–5 | aggregation as an explicit scored operation (k offers → a new value) | a gated merge where refusal is a result; a protected base |
| Self-consistency 2203.11171 | SECTION-READ §1–3, Table 1 | a defined vote; agreement correlates with accuracy; plain count ≈ weighted sum | the loser stays visible; its independence is only iid sampling from one model |
| Speculative decoding 2211.17192, 2302.01318 | SECTION-READ (algorithms, App. A, Thm 1) | verify-then-accept with output identical to the verifier's; longest verified prefix; never slower than serial | many drafts with typed refusals; a given layer. The p/q sampling mode does not port; greedy acceptance is integer equality |
| AlphaZero 1712.01815 / MuZero 1911.08265 | SECTION-READ (search, MuZero App. B, D) | value-directed allocation of work; final choice by integer visit count | measured certification (self-play N/Q never earns Causes); givens. pUCT, mean-Q and Q normalisation are float |
| ATMS (de Kleer 1986) | SECONDHAND (Forbus 1988, DeCoste 1991, Provan 1988, Keppens 2004; primary unreachable) | minimal-environment labels per datum; nogood generalisation (one contradiction kills every superset); all contexts without copying | ranking; a hard 64 bound with exact u64 environments. A Divergence is a nogood only on a declared single-valued cell |
| AGM (1985) | SECONDHAND (SEP §1–8) | minimal-change postulates; entrenchment | givens. Rule 4 deliberately violates Success: the right names are screened revision (W0 is the immune core) and semi-revision for non-given cells; recovery is not expected |
| NARS revision / choice | SECTION-READ (NAL 2012 ch. 3–4, Table 4.3 in full) | exact evidence-count revision gated on disjoint bases; same- vs different-statement choice | a certification ladder independent of F/C (A3); exact overlap via lane words; rule 5. Revising u8 F/C loses precision; c saturates near 255/256 |
| Dung argumentation | SECTION-READ via SEP "Defeasible Reasoning" §4.4 | grounded labelling leaves mutual attacks "undec" (= rule 5); a value-based AF gives rule 1 | — |
| Stockfish TT + Lazy SMP | SECTION-READ (summaries; `get_best_thread` read at `edb0d9d`) | replacement weighted by work invested (`depth − 8·age`); decisive scores override votes | givens; visible Divergence; independence (its threads share the TT, so votes are correlated). GPL-3, concepts only |
| Git / Dolt / MV-register | SECTION-READ (Dolt, Automerge) / SECONDHAND (Shapiro) | conflict tables kept apart from constraint violations; all concurrent values kept | belief-based resolution |
| PostgreSQL SSI / CP-SAT | SECTION-READ | read-set conflicts (write skew); bound sharing between workers; a reason per deduction | per-cell provenance |
| Master-data survivorship | SECTION-READ (Informatica) / SECONDHAND | a declared per-attribute rule order (source trust → recency) | a tie that stays visible; its recency fallback is last-writer-wins |

**The finding across all of them.** Every work that settles conflicting values keeps evidence on the offer (datum, statement, answer, edge, position). Tree of Thoughts and Graph of Thoughts score whole branches, and only to pick a branch. Only ATMS leaves a tie visible. Only speculative decoding lands with a guarantee.

## 7. Missing machinery

1. **Per-offer evidence**: own CE64, the seal id of its sealed model under a declared Reading, and a source-root stamp. It is held beside the thought's delta or supplied through the consumer hook (§4), never in an edge field or in W. The resolver on main needs this instead of its per-thought lookup.
2. **A source-root stamp per offer** (an `EvidenceMask` from `EvidenceSourceIds`, generation-qualified because lane ids are reused). Without it, corroboration only launders copies.
3. **A shared integer expectation key.** **DISPUTED placement:**
   - A: a contract function, beside causal-edge's f32 `expectation()`;
   - B: a method on `CausalEdge64` (lifting `better()`), which fits the workspace's method-on-the-carrier litmus;
   - C: beside the NARS/CE64 truth types, explicitly not in `certification.rs`, whose `compare` grounds certification in population masks.

   All three agree: integer only, a tiebreak below certification, never feeding it.
4. **One authority between pool recency and any belief order.** Should the younger belief win, both beliefs be kept (MV-register), or the squash refuse while a chain is unresolved? **Needs an operator DECISION** (P-RECENCY); RFC #1604 bears on it. Combining evidence on squash is ruled out: it is the rejected anomaly-aware squash, and it double-counts a parent and child.
5. **A declared Epi5 reading in the resolver** instead of `raw5 >> 2`; and a refusal of unlanded offers above CausalCandidate.
6. **Declared cell functionality** (single- vs multi-valued). `Version.cells` is single-valued by construction.
7. **A chain-landing rule**: longest verified prefix (speculative decoding) vs all Commit steps (today) vs last step resolves (proposed).
8. **An execution-side home for the key.** If P-I1 fires, it belongs in the queued MergeQueue (D-TGA-6), only breaking ties among independent landers. Belief never overrides dependency order.
9. **Nogoods** from Contradictions and refused Divergences, over generation-stamped lane sets (PARK).
10. **W conformance in the three tesseract-rs sites** (§2).

## 8. Falsifiers (pre-registered, none run)

**Rules for every probe:**
- a committed, Rust-generated, integer, seeded input (no `/tmp`);
- an exact integer count;
- a can-fire half and a stay-silent half;
- a disable run whose exit status and `test result:` line are read;
- a probe whose disagreement subset is under 20 % of conflicts is reported **VACUOUS**;
- no timing is a gate;
- auto_match probes name their tesseract-rs commit. The older `157134f` ranks by f32 `expectation().total_cmp`; master ranks by certification and the integer key.

| id | claim | input | kill condition | disable |
|---|---|---|---|---|
| P-W | every edge's W equals its producing lane | the three tesseract-rs sites | any mismatch (fails today; conformance only, not an advantage) | — |
| P-PER-OFFER (C1) | per-offer evidence beats per-thought | thoughts writing 8–16 cells under one high belief, wrong on a planted 25 % | per-offer correct ≤ per-thought, or per-offer wrong > per-thought | copy the thought belief onto every offer: equal counts |
| P-RANK (C2) | certification-first beats expectation-first | integer SCM / synthetic archive with held-out truth: a confounded rung-1 offer at high c vs a certified rung-3 offer at low c; 1024 seeds; repeated on D7 fixtures | cert-first correct ≤ exp-first; inert if the orders never disagree | swap the order: the counts swap exactly |
| P-COUNT | the F/C key adds over an evidence count | same fixture | the F/C key never wins a document the count loses | — |
| P-STAMP (C3, C4) | corroboration only through disjoint roots | same value offered by lanes with the same roots vs disjoint roots; parent/child echo chains (≥200) | C rises on shared roots; bits 59..63 change at all (hard fail); wrong-landing difference vs lane counting = 0 | mint a fresh root per child: equals lane counting |
| P-cert-tie | how often rule 1 decides at all | real and generated conflict sets | — (a measurement: a high share of top-certification ties means rule 2 carries it) | 6 offers over 5 levels always tie |
| P-ORDER (C6) | order-independent iff strict maxima and ties stay open | 12–20 offers per cell, ≥30 % strict, ≥30 % ties, 10 000 seeded orders | more than one W0 seal | a first-wins tiebreak gives more than one seal |
| P-I1 | belief order avoids a wrong W0 that landing order makes | conflicting pairs landed in both orders; generated + dir-sim claims | 0 order-sensitive cells where the first lander had lower certification | — |
| P-RECENCY | recency and belief order disagree | an older lane at rung 3, c=200 vs a younger at rung 0, c=20, squashed | they keep the same edge (if they differ, "one resolution order" is false until a ruling) | — |
| P-PREFIX (C7) | longest verified prefix beats last-step-only / all-or-nothing | 4–12 step chains, first wrong step planted, some invisible to the verifier | LVP lands a wrong cell or changes a given; LVP correct ≤ all-or-nothing | an always-accept verifier: equals per-step, wrong > 0 |
| P-REPLAY (C9) | merge-on-read = full replay | seeded op sequences, each op ≥50 times | any (lane, address) mismatch | drop one row's XOR on a squash fold |
| P-OCR-CORR | integer per-cell rank beats the f32 margin | a known-text fixture | corrupted words not lower, or visible ties unbounded | — |
| P-I16 | auto_match full ties exist | the real archive | count = 0 (no change needed) | — |
| P-EXP | the integer key orders like the f32 key | all 65 536 (f, c) pairs | any order inversion | — |
| domain kills | the domain gains | ruff→OGAR: 0 classids with ≥2 readings; report-rs: 0 cells where the resolver differs from the cross-source watermark winner; dir-sim: survivorship + negative-wins decides every case the resolver decides; chess: 200/200 positions same move (or the 24 Bratko–Kopec at equal depth), \|W−L\|<40 at a fixed node budget; query plans: same plan on ≥99 % | as stated | — |

## 9. Exploration map

| idea | verdict | note |
|---|---|---|
| W = lane in the three tesseract-rs sites | **ADOPT-NOW** | P-W; cross-repo |
| auto_match full tie → Divergence, suggest nothing | **ADOPT-NOW** | P-I16 first |
| Name "thought sequence" vs "lineage"; restate rule 4 as precondition, rule 5 as default | **ADOPT-NOW** | wording only |
| Rule 2 text: expectation across values; revision or higher confidence for equal values | **ADOPT-NOW as text** | NAL Table 4.3 |
| Shared integer expectation key | **ADOPT-NOW (function only)**, placement **DISPUTED** (§7.3) | P-EXP; its rank below certification waits for P-RANK |
| Merge-on-read = full replay property test | **ADOPT-NOW** | P-REPLAY; no new type |
| Refuse unlanded offers above CausalCandidate; declared Epi5 reading in `resolve.rs` | **ADOPT-NOW (resolver fixes)** | can-fire + stay-silent; check first that the type does not already prevent it |
| Per-offer evidence (consumer hook or offer record) | **PROBE** | P-PER-OFFER; the root of everything below |
| Resolution as a landed synthesis `Thought` over `Version.divergences` | **PROBE** | P-RANK, P-COUNT; `next_version` unchanged |
| Two stages: declared rules land, beliefs propose | **PROBE** | with the resolution-thought shape |
| Corroboration as F/C revision behind a new-root gate | **PROBE** | P-STAMP; never ranks, never touches 59..63 |
| Belief order vs landing order in execution | **PROBE** | P-I1 → D-TGA-6 |
| Longest-verified-prefix chain landing | **PROBE** | P-PREFIX; the verifier is a measured operator or the D-TGA-5 gate |
| Rebase replays through a recorded Divergence | **PROBE** | count replays that read a divergent cell; kill at 0 |
| Evidence counts (w+, w) instead of u8 F/C for revision | **PROBE** | counts in a sidecar, never in CE64 |
| OCR word correction as the first real consumer | **PROBE** | P-OCR-CORR |
| report-rs per-cell refusal; cross-source watermark ranking | **PROBE** | gated on a per-mapping evidence edge |
| dir-sim source claims as lanes | **DISPUTED: PROBE-narrow vs SKIP** | ground truth exists? (§5) |
| ruff → OGAR alternatives | **DISPUTED: PROBE vs SKIP** | do alternative readings exist? (§5) |
| Pool recency vs belief order on squash | **DECISION needed** | P-RECENCY; RFC #1604 |
| Squash combining evidence | **SKIP** | the rejected anomaly-aware squash; double counting |
| ATMS nogoods / environments over `written_by` masks | **PARK** | needs generations; may refuse admission, never steer eviction (2026-10-20) |
| TT replacement by work invested | **PARK** | lifecycle only, never decides a cell |
| SSI read-set conflicts as an anomaly-predicate candidate | **PARK** | feeds the open D-TGA predicate |
| GoT aggregation | **PARK** | already the R-CC2 synthesis head |
| Survivorship per attribute as a declared rule | **PARK** | the dir-sim probe decides it |
| Dung grounded labelling; Belnap Both/Neither | **vocabulary only** | the bilattice knowledge-order move would raise a given to Both |
| Corroboration as a ranking vote; Lazy-SMP vote; MCTS counts | **SKIP** | R-CC2 |
| Last-writer-wins / first-committer-wins; rerere memo | **SKIP** | D-TGB-0 disable; a second authority |
| ToT scored pruning, value-directed slot spend (MCTS), CP-SAT bound sharing | **SKIP** | model opinion / float pUCT / eviction stays value-blind (2026-10-20) |
| AGM success / maximal entrenchment for givens | **SKIP** | conflicts with rule 4 |
| Chess, query plans, planning as resolver domains | **SKIP** | native mechanism decides or no consumer |

## 10. Not searched (union of the three runs)

- Linear (P-EXO-12 and decisions after 2026-11-06).
- The primary texts of de Kleer 1986, AGM 1985, Dung 1995, Belnap 1977 (all read secondhand or not at all).
- The Shapiro CRDT report (fetch blocked).
- DuckDB, Spark, CPU speculation and Cascades primaries (secondhand only).
- Stockfish C++ upstream beyond summaries.
- The ruff `*_spo` alternative-reading machinery.
- The planner `dp_enumerator` and `BeliefArena` (claimed, not read).
- `lance-graph-supervisor` and `perturbation-sim` for scheduling.
- tesseract-rs tests and fixtures (not run).
- Whether two report-rs sources ever write one key.
- The dir-sim AD/Entra merge path beyond `observe.rs`.

"Nothing found" here never means "does not exist".

## 11. Open for the operator

1. Which ideas to take forward. Candidates: the ADOPT-NOW items, then P-PER-OFFER + P-RANK + P-OCR-CORR as the first probe set.
2. Pool recency vs belief order on squash (P-RECENCY, RFC #1604).
3. Placement of the integer expectation key (§7.3).
4. The two disputed domains: dir-sim (is there ground truth?) and ruff → OGAR (do alternative readings exist?).
5. CE64 bits 46..49: the architecture doc reads them as the inference mantissa in its table and as activation i4 in its 2026-10-17 box. No resolver may read them until ruled.

`STATUS: open | OUTCOME: three same-day coresearch maps consolidated into one; the proposed order ranks thoughts, not cell values, so per-offer evidence is the root; resolver merged in #2292 needs three fixes; 7 ADOPT-NOW, 10 PROBE, 2 DISPUTED, 1 DECISION, 5 PARK, 1 vocabulary-only, 6 SKIP | OPEN: §11`
