# Coresearch 2026-12-04: predictive branching in thought-git, beyond document OCR

**Status:** exploration map. Nothing is adopted; the operator chooses.
**Question:** where else does branch-resolve-commit over integer beliefs (the
`SlotPool` with W0 = main and 63 live lanes, each owning one CausalEdge64; the
oracle's `Contradiction` and `Divergence` records) give a real advantage?
**Proposed resolution order under test (not adopted):** (1) higher certification,
(2) higher expectation from F/C, (3) corroboration by independent lanes,
(4) givens never overwritten, (5) an unresolved tie stays a visible Divergence.
A chain lands only if its last step resolves.

Sources read in full by the main thread, at #2289's head (merged as `b1d1233dd`):
`slots.rs`, `oracle.rs`, `squash.rs`, `spaces.rs`, `spaces/branch.rs`,
`fixtures.rs`, `lib.rs`, `contract/thought_lane.rs`,
`docs/architecture/ce64-semantic-upper-half.md`, `causal-edge/src/pearl.rs`.
Also read in full: NAL 2012 draft pp. 39–42 (§4.1 end, Table 4.3).
Council: five scouts, a premise gate, three co-architects. Raw outputs were not kept.

## 1. The premise split: there are two resolvers, and neither reads a belief

The premise auditor split the question (PREMISE-SPLIT). The main thread verified
each point in code.

- **Lab oracle** (`oracle::next_version`, feature `oracle`, "not execution").
  - It works per cell, over `u64` values.
  - An offer against a given is a `Contradiction`.
  - When two or more distinct values are offered for a non-given cell, it
    records a `Divergence` and nothing lands.
  - It never reads the CE64 belief.
- **Execution** (`ThoughtTables::land` / `rebase` / `rebase_onto`).
  - It works per thought, in landing order. One thought lands, and the
    survivors replay their behaviour against the new W0 and come out kept,
    redundant or refused.
  - There is no value set and no Divergence record.
  - The only disagreement primitives are pairwise: `diff`, and `differs` over
    slots. `changed_lanes` gives one lane word per row.
  - It never reads the belief.
- **Squash under pressure** (`slots.rs`, `belief_born`): the younger belief wins.
  - This is a recency rule, new on 2026-12-04, with no earlier ruling.
  - The `D-TGA-5` squash gate instead targets the lane with the most ops
    ("activity, not insight"), and correctness is carried by R1/R2.

Re-asked as four questions:

- **Q1 (execution):** when does landing order give a wrong W0 that belief order
  would avoid?
- **Q2 (lab):** which edge fields may break a Divergence?
- **Q3:** corroboration is a property of a lane *set*, not of an edge. Where does
  it live, and when are lanes independent?
- **Q4:** is "younger belief wins" under squash pressure lawful?

Rule 4 holds in both paths. Rule 5 holds in the lab only.

## 2. The five rules against the anchors

| rule | verdict | basis |
|---|---|---|
| 1 certification | **keep, with a cap** | `Certification3` is a total order 0..5 (`epistemic_state5`). Only an executed intervention (PO) earns `Causes`, and an unlanded lane ran none (`pearl.rs` reason/revise). An unlanded offer at `Causes` is a contract violation to **refuse**, not a strong vote. It is readable only through a declared Epi5 reading per class; auto_match and nnue-dr64-probe compare raw `raw5>>2`. |
| 2 expectation | **keep. Settled by NAL Table 4.3.** | "When st1 and st2 are the same statement, the candidate with a higher confidence value is chosen, otherwise the one with a higher expectation value." A Divergence is two DIFFERENT answers to "cell c = ?", so expectation decides. Two lanes offering the SAME value with different beliefs are not a Divergence: merge by revision only if their evidential bases are disjoint, else keep the higher confidence (p. 39). Exact integer key `c·(2f−255)` already exists in tesseract-paperless `auto_match.rs`; causal-edge's `expectation()` is f32. |
| 3 corroboration | **restricted: tie-break only, never certification** | Anchor, cc2 entry 2026-10-23 l.186: "Agreement among lanes, at any count and with any root diversity, never confers proof authority. It never moves 59..63." Lanes are measured not independent (they share the manuscript, the tokenizer and the model; `ISSUES.md`). Independence would need disjoint lineage with generations, and a child plus its parent count once. `Stamp::disjoint` is lossy (`1<<(id%64)`). The only exact integer independence classes are in `lance-graph-nal` (INDEPENDENT / DUPLICATE / OVERLAP refuses / NO_PROVENANCE refuses), keyed on stamps, not lanes. |
| 4 givens | **holds everywhere** | `oracle` rule 2; W0 is borrowed and unwritable in `spaces`. |
| 5 visible tie | **lab only** | Execution has no tie record; auto_match's full tie silently keeps the earlier target. |
| chain rule | **contested** | Speculative decoding lands the verified prefix and substitutes at the first refusal; "last step only" discards verified steps. Squash makes intermediates unretainable (`Reader::Intermediate`), so eviction can bypass the chain rule. |

## 3. Domains

For each domain: what the cells are, what a lane writes, what the given is, which
rule decides, what a wrong resolution costs, and the incumbent the lane system
must beat.

| domain | cells | a lane writes | given | rule that decides | cost of a wrong resolution | incumbent | verdict |
|---|---|---|---|---|---|---|---|
| **ruff → OGAR transcode alternatives** | the behaviour reading per classid (Depends / constrains / onchange / ActionDef) | one alternative reading, its certification from a parity-oracle verdict | harvested SPO facts, minted classids | 1, because a parity verdict is a measurement and may exceed CausalCandidate; then 5 | wrong behaviour transcoded silently, caught late | a fixed precedence (ogar-from-ruff: Depends > constrains > onchange), with no record of the dropped readings | **PROBE.** The best fit, on correctness and visibility. Fences: lanes run in an offline lab, and the build reads a reviewed artifact, never a thought-git landing (compilation-vs-runtime rule). The ruff `*_spo` alternative machinery was not mapped. |
| **OCR / paperless (existing)** | suggestion target per document | one mined rule (CE64, certification ≤ Supports) | facts already assigned | 1 → integer expectation → evidence | a wrong tag suggested, never applied without the user | — | **ADOPT-NOW (two fixes):** record a full tie as a Divergence and suggest nothing; stop writing positions into W. |
| **reconciliation (dir-sim)** | directory attribute per identity | one source's claim (AD, Entra, Exchange forward/backsync) | the authoritative cloud witness | 4 + 5 today (contested rows stay empty); rule 3 only for sources declared independent | mail to the wrong mailbox, identity merge | abstain on conflict, which is already rule 5; `land.rs` lands one thought | **PROBE (narrow).** Branching adds audit (which source disagreed), not correctness. The simulator holds ground truth, so whether corroboration can lawfully resolve a contested row is measurable. report-rs was not searched. |
| **chess / NNUE (stockfish-rs)** | root move, eval per position | one candidate line, its eval, and a proof flag (mate/TB) | position, rules, tablebase facts | 1 as proof override; 2 among estimates | lost games (state only with a game count and RD) | α-β (exact over its own eval). Stockfish lazy-SMP `get_best_thread` (read at edb0d9d): a score-only tally `score−min+14` per root move, an exact decisive score overrides, a proven loss never wins, ties go to the longer PV; no independence check, threads share the TT | **PARK.** No correctness gain over α-β. The only gain is visibility ("lanes disagree and nothing is proven"). stockfish-rs has no TT and no threads. EAW-7 stays DEFER. GPL: concept only. |
| **planning / scheduling** | task → (resource, time) | one candidate plan | hard constraints, committed bookings | 4 dominant, 5 for ties on the objective | a double booking | CP-SAT portfolio; the objective is a scalar total order | **PARK.** No scheduler crate exists, and the kanban vocabulary is deferred (D-TGB-9). Visibility of objective ties is the only edge. |
| **query plans** | plan per subgraph | an alternative plan and its cost estimate | query semantics: every plan gives the same answer | none: cost is a total order, answer equality is a hard check | slow, never wrong | the DP enumerator keeps one best plan (CLAIMED, not read); DataFusion is in its grace period | **SKIP.** There is no belief conflict to resolve. |

## 4. Outside work: what it has that thought-git lacks, and the reverse

| work | grade | it has, thought-git lacks | thought-git has, it lacks | floats? |
|---|---|---|---|---|
| Tree of Thoughts (2305.10601) | SECTION-READ §3–4 | an evaluator over partial states (sure/likely/impossible is integer and shaped like the ladder), and deliberate search over branches | a protected base, recorded contradictions, bounded slots with lineage | generation diversity only |
| Graph of Thoughts (2308.09687) | SECTION-READ §3.1–3.3 | aggregation as an explicit operation | any conflict handling at all | harmonic-mean scoring |
| Self-consistency (2203.11171) | SECTION-READ §2–3, Table 1 | vote over samples. Table 1: unweighted vote 74.4 ≈ probability-weighted 74.1 > unnormalized 59.9 | the independence question (its samples come from one model); a vote is barred as proof by the 2026-10-23 anchor | sampling |
| Speculative decoding (2211.17192, 2302.01318) | SECTION-READ §2.2–2.3, A.1, A.5; §3, §4.2, Thm 1 | verify-then-accept at prefix granularity; greedy acceptance is integer equality against the verifier (here: rebase replay) | per-cell contradiction records; a given layer | the sampling mode (p/q ratios) does not port |
| AlphaZero / MuZero MCTS | ABSTRACT-ONLY (1712.01815); SECTION-READ App. B, D (1911.08265) | value-directed allocation of work across branches; final choice by integer visit count | givens; refusal instead of averaging | pUCT, mean-Q backup and Q normalisation are float |
| ATMS (de Kleer 1986) | SECONDHAND (Forbus 1988, DeCoste 1991, JAIR tutorial) | labels (sets of environments per value) and nogood generalisation: one contradiction kills every superset environment | exact u64 environments (the DR64 word) with a hard 64 bound | none |
| AGM (1985) | SECONDHAND (SEP §1–6, §8) | postulates for minimal change | rule 4 deliberately violates Success. The right names are screened revision (W0 is the immune core) and semi-revision for non-given cells. Recovery is not expected over a base of cells | none |
| NARS revision / choice | SECTION-READ (NAL 2012 ch. 3–4) | exact evidence-count revision gated on disjoint evidential bases; same-statement vs different-statement choice | exact overlap via lane words (NARS bases are truncated); rule 5 (NARS never leaves a tie visible) | none if the state is evidence counts. Revising u8 F/C loses precision, and c saturates near 255/256 |
| Dung argumentation | SECTION-READ via SEP "Defeasible Reasoning" §4.4; SECONDHAND otherwise | a formal account of rule 5: grounded labelling leaves mutually attacking offers "undec"; value-based AF gives rule 1 | — | none |

## 5. Missing machinery, stated exactly

1. **The divergence resolver** (the known gap). `Divergence` carries `(value, thought)` only: no edge, no lineage, no generation. Shape, lab-side behind `oracle` first:
   - **Input per offer:** value, thought, its CE64, its generation-stamped lineage word.
   - **Steps, in order:**
     - (a) refuse an unlanded offer above CausalCandidate;
     - (b) higher certification, through a declared Epi5 reading;
     - (c) integer expectation key across distinct values, after merging equal-value offers (revise if lineages are disjoint, else keep the higher confidence);
     - (d) corroboration over disjoint lineages, only among equal certification, never moving 59..63;
     - (e) otherwise keep the Divergence.
   - **Output:** `Resolved {value, thought, rule}`, `Kept(Divergence)` or `Refused`.
   - It never falls through to thought id, landing order or recency.
2. **A generation-stamped lane set.** It is needed for independence and nogoods, because lane ids are reused after eviction and squash.
3. **An execution-side home for the key.** If Q1's probe fires, the order key belongs in the queued `MergeQueue` (D-TGA-6), and it only breaks ties among independent landers. Belief must never override dependency order (negated reads).
4. **An integer expectation in the contract.** `c·(2f−255)` sits beside causal-edge's f32 `expectation()`, which is a hot-path float.
5. **A squash belief policy ruling.** Should the younger belief win, both beliefs be kept (MV-register), or the squash refuse while its chain is unresolved? It needs an operator DECISION.
6. **Existing defect (I15).** On tesseract-rs master `22d2c59`, W is written as a position, against the 2026-12-04 ruling. Verified first-hand: `auto_match.rs` sets `w_slot` to the list position; `consistency.rs:811` and `tesseract-ogar/src/reasoning.rs:402` set it to the triple position. Fix this before any resolver reads W.

## 6. Exploration map

| id | idea | verdict | probe / reason |
|---|---|---|---|
| I2 | refuse an unlanded offer above CausalCandidate | **ADOPT-NOW** | One guard plus can-fire and stay-silent tests. Probe first that the type does not already make it unrepresentable. |
| I4 | integer expectation key into the contract | **ADOPT-NOW** | Exhaustive check of the integer key against the f32 key over all 65,536 (f, c) pairs; kill on any order inversion. |
| I15 | W written as a position in three tesseract-rs call sites | **ADOPT-NOW (defect fix)** | W = the emitting lane (W0 when unbranched). |
| I16 | auto_match full tie records a Divergence | **ADOPT-NOW** | Count full ties on the real archive. Kill (no change needed) if the count is 0. |
| I3 | rule 2 is expectation across values; confidence or revision for equal values | **ADOPT-NOW as the rule text** | P-I3: count argmax disagreements on real auto_match lists. If 0, the wording changes nothing there. |
| R | the divergence resolver (§5.1) | **PROBE** | P-cert-tie: share of conflict sets where the top certification is held by two or more values. A high share means rule 1 rarely decides and rule 2 carries it. Can-fire: 6 offers over 5 levels always tie. |
| I1 | belief order instead of landing order | **PROBE** | P-I1: land conflicting pairs in both orders over generated sets plus real dir-sim claims. Count `order_sensitive` and cells where the first lander had lower certification. Kill if 0 on both inputs. Can-fire: lower-certification first-lander always; silence: equal values. |
| I6 | corroboration as a lane-set tie-break | **PROBE** | P-I6: count `rule3_decides`, `shared_lineage` and `stamp_false_overlap` (ids 3 and 67 collide under `id%64`). Kill if rule 3 never decides on real data, or every agreement is a child with its parent. Assert certification never rises. |
| I8 | land the verified prefix of a chain | **PROBE** | P-I8: `verified_discarded` = Σ(j−1) over chains refused at step j > 1. Kill if real chains have length 1, or a landed prefix is later contradicted. |
| I10 | rebase replays through a recorded Divergence | **PROBE** | Count replays that read a divergent cell. Kill at 0. |
| I5 | evidence counts instead of u8 F/C for revision | **PROBE** | Count winner flips between u8 F/C revision and `lance-graph-nal`'s i128 weights. Counts may only live in a sidecar outside the CE64. |
| D3 | ruff → OGAR alternatives as lanes | **PROBE** | Kill if no classid has more than one reading, or fixed precedence never disagrees with the parity oracles. |
| D4 | dir-sim source claims as lanes | **PROBE (narrow)** | The simulator holds ground truth. Kill if corroboration resolves a row wrongly or resolves nothing beyond abstention. Can-fire: a backsync copy loop is refused as not independent. |
| I11 | squash belief: recency vs MV-register | **PARK** until R exists | Dead by construction today: no landing reads the belief, so W0 cannot change (`w0_changed == 0`). Needs an operator DECISION. |
| I7 | ATMS nogoods from blame bitsets | **PARK** | It may refuse admission of a lane whose set contains a nogood. It must never steer eviction (2026-10-20 ruling). Needs generations first. |
| D1 | chess lanes | **PARK** | Kill test if revived: on the 24 Bratko–Kopec positions, the root move never differs from α-β at equal depth. |
| D2 | scheduling lanes | **PARK** | No scheduler crate exists. |
| I9, I10-vocabulary | Dung grounded labelling; Belnap Both/Neither | **ADOPT as vocabulary only** | The bilattice knowledge-order move is a trap: it raises a given to Both. |
| I12 | rerere memo of resolutions | **SKIP** | A second authority beside the ledger; no recurrence data. |
| I13 | value-directed slot spend (MCTS) | **SKIP** | Float pUCT/Q; operator kept eviction value-blind (2026-10-20). |
| I14 | vote, stationary mass or tolerance as head rule | **SKIP** | CONFLICTS-ANCHOR: X1/X7/X17 and the cc2 ruling. |
| D5 | query plans | **SKIP** | No belief conflict exists. |

Every probe needs:
- a committed, Rust-generated input (no `/tmp` fixtures);
- an exact integer count;
- a can-fire half and a stay-silent half.

Any auto_match probe must name its commit: the local tesseract-rs checkout
`157134f` ranks by f32 `expectation().total_cmp`, while master `22d2c59` uses
certification and the integer key.

## 7. Not searched

- report-rs: not attached to this session.
- The ruff `*_spo` alternative-reading machinery.
- `lance-graph-planner` `dp_enumerator` and `BeliefArena`: CLAIMED from search hits, not read.
- `lance-graph-supervisor` and `perturbation-sim` for scheduling.
- Primary papers not read: de Kleer 1986, AGM 1985, Dung 1995, Belnap 1977, AlphaZero beyond the abstract.
- The epistemic-frontier capstone and the frontier-clicks entry: found but not read in full.

"Nothing found" in these areas is not "nothing exists".

## 8. Open

- **CE64 bits 46..49.** The architecture doc's table reads them as the inference mantissa, and its 2026-10-17 box as activation i4. No resolver may read them until that is ruled.
- **No lawful corroboration input exists yet.** Lane independence is measured absent, so rule 3 has nothing to count until an independence source is declared.

STATUS: open | OUTCOME: exploration map; 5 ADOPT-NOW candidates, 8 PROBE, 4 PARK, 4 SKIP; nothing adopted | OPEN: operator picks; resolver shape; squash belief policy DECISION; bits 46..49 ruling
