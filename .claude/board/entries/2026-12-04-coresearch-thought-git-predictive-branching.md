# Coresearch: where branch-resolve-commit over integer beliefs pays off beyond OCR

**Date:** 2026-12-04 · **Status:** OPEN (exploration map; nothing adopted, nothing built) · **Council:** `/coresearch` (premise audit, 5 scouts, crosswalk, 3 co-architects)

## Question

Thought-git lanes W1..=63 each hold one integer belief on their `CausalEdge64`: F 24..31, C 32..39, certification in bits 59..63. The proposal: let up to 63 conflicting contexts reason in parallel, then resolve before anything lands on W0, in this order:
1. higher certification;
2. higher expectation from F/C;
3. corroboration by independent lanes;
4. givens are never overwritten;
5. an unresolved tie stays a Divergence.

A branch of a branch is chain-of-thought, and it lands only if its last step resolves. Where does this give a real advantage?

## Premise audit: split

- **Granularity.** A lane owns one edge (`slots.rs:101`) but writes many cells. The edge is `ZERO` at branch and carries no class (`slots.rs:164`). Thoughts write bare `u64` per cell (`fixtures.rs:44-48`). Nothing maps a cell to an edge. Ranking a per-cell Divergence by a per-lane belief files a per-cell question under a per-lane mechanism.
- **Certification** is earned for the measured edge's own relation (`pearl.rs:232-235`). It is comparable only between offers about one relation under one declared Reading. No source we read ranks a higher Pearl rung above higher F/C at a lower rung: the causal hierarchy theorem is about expressiveness. Grade: ABSTRACT-ONLY.
- **Rule 4** is anchor A3, a precondition: given cells never enter `offers` (`oracle.rs:74-85`). **Rule 5** is the default outcome, not a rule.
- **"Chain"** names two different things:
  - an in-lane thought sequence. Squash lands the final state of *all* Commit steps, so earlier steps land even when the last step is Plan or Prune (`squash.rs:32-52`);
  - branch-of-branch lineage (`slots.rs:219-228`).
- **The pool already resolves beliefs, by recency.** On squash the younger `belief_born` wins (`slots.rs:280-288`). Any belief order competes with this rule.

## Code facts (all read first-hand by the main thread unless marked)

- Thought-git has no resolver. `next_version` records a Divergence and the cell keeps its prior value (`oracle.rs:67-108`). `squash_gate` refuses on the first Divergence and picks its target by op count, then lowest id (`squash.rs:103-170`).
- **Rules 1 and 2 already run in integer form, outside thought-git.** tesseract-paperless `rank()`/`better()` order suggestions by:
  - certification `epi5>>2`;
  - then `c·(2f−255)`;
  - then evidence count.

  Certification comes from `pearl::reason`(SO) + `pearl::revise` over a sealed archive population under a declared Reading (`auto_match.rs:832-866, 903-932`). It is per target, not per lane.
- **W is still written as a position, against A1** (W is the lane, never a position or rank):
  - the suggestion's index in its list: `auto_match.rs:790-791`;
  - the triple's index in its sentence: `consistency.rs:797-811`, `tesseract-ogar/src/reasoning.rs:395-402`.
- **No live OCR or NNUE consumer of thought-git.** tesseract-rs names it only in a doc comment (`areas.rs:19-20`), and `nnue-dr64-probe/Cargo.toml` does not depend on it. Scout-verified over tesseract-rs `*.rs` + `Cargo.toml`. The real dependents are `cognitive-shader-driver` and `lance-graph-dir-sim`.
- **The integer stamp-overlap rule exists.** `contract::revision::GadamerRevision` computes `new_independent_roots = encounter − ancestry` as bitmasks. Only kinds with a new root are `IncreaseEligible` (`revision.rs:326-415`). It is not wired to lanes or offers.
- **Float decisions in scope:** OCR `decide_endorse` (f32, margin 0.02, `consistency.rs:424-439`), the planner's f32 strategy affinity and plan cost, `CausalEdge64::revision` (f32), and `support::select` (f32 weights). Scout-verified.

## Rulings that bind

- **R-CC2** (DECISION 2026-10-23, `2026-10-23-coresearch-thought-git-markov-cc2.md:166-208`):
  - agreement among lanes, at any count, never moves bits 59..63;
  - no majority vote and no ε on the D-TGA-5 gate;
  - the head is preferably a new synthesis that carries a proof.

  **This collides with proposed rule 3 as a ranking signal.**
- **R-F3:** lanes share manuscript, tokenizer and model, so they are not independent evidence (`2026-10-23-coresearch-thought-git-markov.md:18-19`).
- **RFC #1604** (PROPOSAL): outcomes include Contested, and latest-wins is banned for truth.
- **Open items:** the anomaly predicate (`thought-git-basics-v1.md:258`); D-SRAM-6 (candidate resolution, Queued); ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE.
- **R-5D:** a resolved Divergence must keep a witness.

## Per domain

| domain | cells | a lane writes | given | rule that decides today | cost of a wrong resolution | verdict |
|---|---|---|---|---|---|---|
| **OCR word correction** (tesseract-paperless `consistency.rs`) | (line, role) word | candidate lemma + integer edge | high-confidence OCR words | f32 margin 0.02 | silent text corruption | **strongest case.** Replace the float margin with per-cell rules 1→2→evidence; ties stay visible |
| OCR suggestions (`auto_match.rs`) | document × target | suggestion edge (a list today, not lanes) | the document's assigned metadata | rules 1→2→evidence, integer | wrong tag or correspondent; a human confirms | already solved natively. Only the W fix applies |
| report-rs reconciliation | basis field position | column→field mapping | approved FieldMapping / policy | refuses the whole revision on `AmbiguousIdentity` (`reconcile.rs:82-100`) | wrong column lands under a field | probe: per-cell refusal instead of per-revision, if a per-mapping evidence edge exists |
| dir-sim | address / node row | target-version row | observed W0 | lists claimants; sync order not observed (`validate.rs:669-680`) | wrong owner or routing | keep the Divergence. Resolving ownership by belief is a category error, because ownership is single-writer |
| chess (stockfish-rs, nnue-dr64-probe) | root move | i32 score | position + legal moves | negamax with strict `>` (no TT/PVS/MultiPV yet) | blunder | the engine must emit one move, so negamax is the resolver. Only borrow pool policy from it (TT replacement) |
| ruff → OGAR | method trigger slot | alternative trigger reading | ruff harvest facts | fixed precedence Depends > Constrains > Onchange; Unresolved/Invalid kept explicit | wrong recompute trigger | no alternative readings exist today; nothing to resolve |
| query plans | subgraph plan | plan + float cost | query + catalog | min f32 cost | slower plan, same answer | no truth conflict; scalar cost is the native mechanism |
| planning / scheduling | — | — | — | the kanban scheduler was deleted (`kanban_actor.rs:1-26`) | — | no consumer |

## Outside work (grade = how much was read)

| work | grade | has, thought-git lacks | thought-git has, it lacks |
|---|---|---|---|
| Tree of Thoughts 2305.10601 | SECTION-READ §2-4 | look-ahead scoring before landing; pruning by score | givens and recorded Contradictions. ToT scores are model opinion, not measured |
| Graph of Thoughts 2308.09687 | SECTION-READ §3-5 | aggregation (k offers → a new value); an integer verifier score (error count) | a protected base; removal stays consistent |
| Self-consistency 2203.11171 | SECTION-READ §1-3 | a defined vote; an agreement count correlates with accuracy; a plain count ≈ a weighted sum (Table 1) | the loser stays visible; givens. Its independence is only iid sampling |
| Speculative decoding 2211.17192, 2302.01318 | SECTION-READ (Alg. 1/2, App. A) | verify-then-accept with output provably identical to the verifier's; longest verified prefix; never slower than serial | 63 parallel drafts with typed refusals |
| AlphaZero 1712.01815 / MuZero 1911.08265 | SECTION-READ (search) | a selection policy for the next unit of work; integer visit counts | measured certification (self-play N/Q never earns Causes). pUCT is float |
| ATMS (de Kleer 1986) | SECONDHAND (paper unreachable) | many contexts without copying; minimal-environment labels; nogoods | ranking. A Divergence is a nogood only on a declared single-valued cell |
| AGM (1985) | SECTION-READ (SEP) | iteration-free postulates; entrenchment vocabulary | givens. The success postulate would break A3; ours is base revision without recovery |
| NARS revision / choice (NAL spec §3.4) | SECTION-READ | choice: higher expectation for a selective question; revision only on disjoint stamps | integer form; certification rungs from measured operators |
| Stockfish TT + Lazy SMP | SECTION-READ (summaries) + stockfish-rs read in full | replacement weighted by work invested; decisive scores override votes | givens; visible Divergence. GPL-3, concepts only |
| Dolt / git / MV-register | SECTION-READ (Dolt, Automerge) / SECONDHAND | conflict tables kept apart from constraint violations (we already do the same) | belief-based resolution |
| PostgreSQL SSI / CP-SAT | SECTION-READ | read-set conflicts (write skew); bound sharing between parallel workers | per-cell provenance |

## Missing machinery, named

1. **A per-cell resolver.** Today every Divergence is refused. Smallest shape (bridge architect): the resolution is itself a `Thought`. The consumer reads `Version.divergences`, picks per cell, and lands one Commit thought through the unchanged `next_version`.
   - The Divergence stays recorded in version v, which is the witness R-5D asks for.
   - The resolving thought is the new synthesis R-CC2 prefers.
   - Givens still win.
2. **Per-offer evidence.** A `Divergence` offer is `(value, thought: u32)`. The consumer supplies `Fn(Cell, u32) -> Option<(CausalEdge64, u32)>`, following the rebase caller-hook pattern (`spaces.rs:754-826`). Thought-git gets no cell→edge map.
3. **A shared integer key.** `better()` reads only the edge plus a count, so it can become a method on `CausalEdge64` (certification, `c·(2f−255)`). The comparability precondition (same relation, same Reading) stays with the caller.
4. **A source-root stamp per offer** (`EvidenceMask`), not lineage. Without it, corroboration can only launder copies.
5. **One authority between pool recency and any belief order** (slots.rs:280-288 vs RFC #1604). Needs a DECISION.
6. **Declared cell functionality** (single- vs multi-valued). `Version.cells` is single-valued by construction; a multi-valued fact is one cell per value.
7. **A landing rule for a chain:** longest verified prefix, as in speculative decoding, versus "all Commit steps" (today) versus "last step resolves" (proposed).
8. **W conformance in consumers** (A1).

## Falsifiers (pre-registered, not run; full text in the council scratch file arch3)

- **P-RANK.** A synthetic archive with held-out truth, where a rung-3 rule at c≈10 competes with a rung-1 rule at c≈250. Compare certification-first, expectation-first and keep-Divergence, counting (correct, wrong, abstained).
  - Rule 1 dies if the rung-3 pick is wrong.
  - Rule 1 is inert if the two orders never disagree across 1024 seeded archives.
- **P-COUNT.** Compare an evidence count with the F/C key on the same fixture. The F/C key dies if it never wins a document the count loses.
- **P-STAMP.** Two lanes offer the same value. With the same roots, C must not rise. With disjoint roots it may rise, by integer revision. Bits 59..63 must stay byte-equal in both cases (R-CC2). Any change there is a hard fail.
- **P-PREFIX.** A 5-step chain against an integer verifier table. Prefix landing dies if it changes a given or differs from the verifier alone. If it matches, it dies unless it makes fewer verifier calls.
- **P-RECENCY.** An older lane at rung 3, c=200 and a younger lane at rung 0, c=20 are squashed. Recency and a belief order keep different edges. "One resolution order" is false until a ruling picks one.
- **P-W.** Every edge's W equals its producing lane. Fails today at the three sites above. Conformance only; not evidence of an advantage.
- **P-OCR-CORR.** Integer per-cell rank against the f32 margin on a known-text fixture, counting corrupted words, endorsed corrections and visible ties. The idea dies if the corrupted count is not lower and the visible-tie count is not bounded.
- **Domain kills:**
  - chess: 200/200 positions give the same move with no node saving;
  - query plans: N/N give the same plan;
  - ruff→OGAR: 0 methods have two or more trigger readings;
  - dir-sim: no ground truth (sync order not recorded), so no probe can be built.

## Exploration map

| idea | verdict | note |
|---|---|---|
| Fix W = index in tesseract-paperless `auto_match`/`consistency` and tesseract-ogar `reasoning` | **ADOPT-NOW** | A1 conformance; P-W is its test. Cross-repo (tesseract-rs) |
| Name "thought sequence" vs "lineage" apart | **ADOPT-NOW** | naming only |
| Rule 4 as a precondition, rule 5 as the default (grounded UNDEC / RFC Contested) | **ADOPT-NOW** | restate the proposed order; no code |
| Resolution as a landed `Thought` over `Version.divergences`, with a consumer evidence hook | **PROBE** (P-RANK, P-COUNT) | no change to `next_version` |
| Per-cell NAL choice: certification as a gate within one relation + Reading, then `c·(2f−255)`, then evidence; full tie stays Divergence, never broken by id or recency | **PROBE** (P-RANK) | certification as a cross-lane sort key: **SKIP** |
| `CausalEdge64` selective-key method (lift `better()`) | **PARK** until P-RANK runs | a method on the carrier, not a free function |
| OCR word correction as the first real consumer | **PROBE** (P-OCR-CORR) | replaces an f32 decision |
| Corroboration as F/C-only revision behind `GadamerRevision`'s new-root gate | **PROBE** (P-STAMP) | needs a per-offer root stamp; never touches 59..63; never ranks |
| Corroboration as a ranking vote (rule 3 as proposed), Lazy-SMP weighted vote, MCTS counts as resolver input | **SKIP** | R-CC2 |
| Longest-verified-prefix chain landing | **PROBE** (P-PREFIX) | verifier = measured operator or the D-TGA-5 gate, never an LLM or a vote |
| Pool recency vs belief order | **DECISION needed** (P-RECENCY) | tension with RFC #1604 |
| report-rs per-cell refusal | **PROBE**, gated on a per-mapping evidence edge existing | |
| Work-invested eviction (TT replacement) | **PARK** | lifecycle only; never decides a cell |
| Read-set conflicts (SSI) as an anomaly-predicate candidate | **PARK** | feeds the open D-TGA anomaly predicate |
| ATMS environments over `written_by` masks; declared cell functionality | **PARK** | labels missing; no consumer asks yet |
| GoT aggregation | **PARK** | already the R-CC2 "new synthesis" head; no consumer |
| ToT scored pruning, MCTS selection, CP-SAT bound sharing | **SKIP** (now) | model opinion / float pUCT / no optimisation consumer |
| AGM success / maximal entrenchment for givens | **SKIP** | conflicts with A3; vocabulary only |
| Chess, query plans, ruff→OGAR, planning/scheduling, dir-sim resolution | **SKIP** as resolver domains | native mechanism already decides, there is nothing to resolve, or there is no consumer. Each has its kill line above |

## Not searched

- Linear P-EXO-12 epiphanies.
- The de Kleer 1986 primary text (unreachable).
- The Shapiro CRDT paper (fetch blocked).
- Primary sources for git, CPU speculation, Cascades, DuckDB and Spark (secondhand only).
- Stockfish C++ upstream (fetch summaries only, never the raw lines).
- tesseract-rs tests and fixtures, which were not run.
- Any paper read in full (all are SECTION-READ).

## Open for the operator

1. Which ideas to take forward. Candidates: the three ADOPT-NOW items; P-RANK + P-OCR-CORR as the first probe pair; P-STAMP.
2. Pool recency (younger belief wins) versus a belief order: which governs, and does RFC #1604 bind?
3. Should rule 3 be dropped as proposed, given R-CC2, and kept only as F/C revision gated by a new root?
