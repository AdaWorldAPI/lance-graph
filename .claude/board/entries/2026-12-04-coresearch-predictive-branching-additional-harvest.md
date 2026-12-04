# Coresearch: predictive branching beyond OCR — additional harvest

> **An additional harvest, not a replacement.** Two maps on the same question landed earlier the same day: `2026-12-04-coresearch-predictive-branching-beyond-ocr.md` and `2026-12-04-coresearch-thought-git-predictive-branching.md` (#2291). This third council ran independently and is kept beside them. Read the three together; where they disagree, the disagreement is information. What this harvest adds:
> - a **second premise pass** on the finished map: declared rules (givens, ClassView tiers) land, while beliefs only propose a resolution (§3);
> - a per-(cell, value) key with **pooled certification = the weakest** among agreeing offers, so one certified offer cannot lend its rung (§3);
> - the shared integer expectation key placed **beside the truth types, not in `certification.rs`** (§4, I4);
> - **report-rs ranks one key's candidates across sources by watermark**, against its own doc that watermarks compare only within one source (§3, D5);
> - the resolver **merged in #2292 unchanged**, so its per-thought lookup, raw certification shift and lane counting are now on main (§2, §4);
> - two consumers writing a **position into W** (§2).

**Date:** 2026-12-04 · **Status:** EXPLORATION MAP, ratifies nothing; docs only, nothing built · **Council:** `/coresearch` (premise gate, 6 scouts, crosswalk of 7 domains and 17 ideas, 3 co-architects, second premise pass on the map: its four corrections are applied in §3 and §4)

**Question.** Where else, besides document OCR, does branch-resolve-commit over integer beliefs give a real advantage? The setting: thought-git's `SlotPool` (W0 = main, W1..=63 = live thoughts), one `CausalEdge64` per live thought with W = its lane, and `oracle::next_version`, where a write against a given is a recorded Contradiction and two different offers for one cell are a recorded Divergence that does not land. The proposed resolution order:
1. higher certification;
2. higher expectation from F/C;
3. corroboration by independent lanes;
4. givens never overwritten;
5. an unresolved tie stays a visible Divergence.

Under the proposal, a chain lands only if its last step resolves.

**Scout swap, declared.** The code cartographer was split in two: one for the belief machinery, one for the domain surfaces, because the inside surface spans eight repositories. The remaining scouts were unchanged: internal prior art, literature, systems, concepts.

## 1. Premise gate: PREMISE-SPLIT

The question files a per-cell decision under a per-thought quantity.

- A Divergence is decided per cell (`oracle.rs:37-41, 89-100`). Certification and F/C exist once per thought (`slots.rs:27-32, 100-101`), and the oracle `Thought` carries no belief at all (`fixtures.rs:44-48`).
- Certification is earned per sealed `CertificationModel` (`lance-graph-contract` `certification.rs:118-136`, derived from folds at `:335-356`), never per offer.
- "Independent lanes" is undefined. Lineage lives only in the pool. Blame popcount counts lanes, not sources (`squash.rs:286-291`). The only independence notion in code is distinct `EvidenceSourceId`s (`certification.rs:164-174`).
- Pool squash keeps the younger belief (`slots.rs:282-288`), so cells an older thought wrote end up under a belief never earned for them.
- "Chain lands only if its last step resolves" does not match the code. Landing filters per thought by `Outcome::Commit` (`oracle.rs:72`), and "chain" has two meanings (pool lineage, `squash::Lane.chain`).
- Rule 4 is a precondition, not a rank: givens are filtered out before offers are collected (`oracle.rs:74-81`). Rule 5 matches the code as written.
- "Lane" has three meanings: `Cell.lane`, `squash::Lane` and `ThoughtLane` (= W). This entry uses "lane" only for W.

**The property belongs elsewhere.** Rules 1–3 can only decide a cell once each **offer** carries its own evidence: its own CE64, certified against its own sealed model, plus its own source mask. A per-thought belief cannot do it. The map below is built on that re-asked question.

## 2. What already exists (verified at source)

- **A resolver, merged while this map was written.** `resolve::decide` (`crates/lance-graph-thought-git/src/resolve.rs`) was commit `a87c812ce` on branch `ccr-0455e606-wmtsor` while the scouts read it, and merged to main in #2292 (`95c84dd2c`) with `resolve.rs` byte-identical; the lines cited below hold on main.
  - It ranks each offered value by:
    1. the certification of its best belief, through `Certification3::entails`;
    2. the integer key `c·(2f−255)`;
    3. the number of distinct offering lanes.
  - A value lands only if it is strictly ahead and its key is above 0; otherwise the Divergence stays open. Its commit message says the disable runs were verified.
  - Two defects, read at source:
    - it looks the belief up per thought (`resolve.rs:166-173`);
    - it reads certification as `epistemic_raw5() >> 2` (`resolve.rs:147`) instead of through `project_state5`, which `pearl::revise` requires.
- **Per-offer certification works with existing types.**
  - `pearl::reason` / `revise` certify one edge against one sealed model (planner `pearl.rs:283-426`).
  - tesseract-paperless `auto_match.rs:832-900` already gives every offer its own CE64 and model.
  - thought-git cannot, because it holds one belief per thought.
- **No shared integer expectation function.** Every `fn expectation*` on main returns f32: `causal-edge edge.rs:344`, planner `nars/truth.rs:36`, three in the contract. CE64 revision runs through f32 (`edge.rs:703`). The only integer form is two private copies: the resolver branch and `auto_match.rs:141-155`.
- **Consumers resolve privately.**
  - `auto_match` ranks certification, then expectation, then evidence. On a full tie the first target wins (`:915-934`), which breaks rule 5.
  - tesseract `consistency.rs` calls `resolve::decide` with two lanes per word. Every lane is Open, so expectation alone decides.
  - `nnue-dr64-probe` takes an `f·c`-weighted mean, with certification as an admission gate; it never picks a winner.
- **Two W (anchor A1) violations in consumers, both at tesseract-rs `6864cff`.**
  - `auto_match` sets W to the suggestion's list index (`set_w_slot(w)`, around `:790`).
  - `tesseract-ogar/src/reasoning.rs:385-404` sets W to a triple's position in its sentence.
- **Prior art.**
  - The lifecycle contract says "No automatic merge": review is authorization, never computation, and competing revisions of one source need "an explicit conflict decision".
  - Last-writer-wins is a pre-registered disable that must go red (`2026-10-20-d-tgb-0-preregistration.md`).
  - The Gadamer rule: re-reading inherited material never raises certification.
  - D-HL-3 (queued): independence is the evidential base, not the layer; a rule keyed on the layer is required to fail.
  - Lanes were measured not independent (2026-10-23 Markov coresearch). X17 (NARS pooling despite a shared source) is open.
  - No operator quote on the 1..5 order was found. Linear was not searched.

## 3. Domains (task 1)

| domain | cells | a lane writes | the given | decided today | rule that would decide | cost of a wrong resolution | verdict |
|---|---|---|---|---|---|---|---|
| D7 OCR / paperless (baseline) | a document field | a candidate value or match | the document bytes, admitted master data | cert → expectation → evidence; full tie: first wins (`auto_match.rs:915-934`) | 1, 2, 3 per offer, then 5 | wrong booking: HIGH | **PROBE**, after two fixes: remove the W writes; turn first-wins into a Divergence |
| D6 directory / IAM (dir-sim) | identity × attribute (enabled, recipient type, address) | one AD / Exchange / Intune observation | the immutable identity key (objectGUID / UPN) | conflicts listed, nothing lands (`validate.rs:466-497`, `iam_policy.rs:216-380`); "negative evidence wins" table exists, no merge path yet (`observe.rs:22-24`, claimed) | 4 (declared rule: negative wins) + distinct sources + 5 | wrong recipient or wrong access: HIGHEST | **PROBE**, proposal-only, never automatic |
| D5 report reconciliation | customer × report type × period cell | one source's value | the raw workbook value (blank, `-`, `offen`, `Impl.` are four facts) | highest (watermark, batch, source) (`report-rs source.rs:253-257, 470-478`); watermarks compare only within one source (`:26-28`) | none of 1–3. Values from different sources are incomparable: no strict maximum exists, so a Divergence is recorded and Stage B is not consulted (report sources carry no certification or F/C). The raw workbook value is a given only for the workbook source; report-rs declares no precedence between sources | wrong figure in a delivered report: HIGH | **PROBE**. The real finding: `src/source.rs` ranks candidates of one key across sources by `(Watermark, IngestBatchId, SourceId)` (`:253-257, :470-478`), against its own doc that watermarks compare only within one source (`:26-28`). Whether two sources ever write one key (`register`, `:313-319`) is untraced |
| D3 ruff → OGAR transcode | source construct → lowering or classid | a candidate lowering or classid | harvested source + codebook | declared kind order (declared > physical, `ogar-from-ruff lib.rs:341-360`; Depends > Constrains > Onchange, `:614-635`); classid first match, unmapped → 0 (`mint.rs:265-270`); codebook copies disagree → panic (`lance-graph-ogar lib.rs:184-207`) | 4 + 5 only; the order is declared, not believed | silent mis-addressing: HIGH | **PROBE**, as a visible Divergence + resolution record only; rules 1–3 never pick a classid (classids are never minted here) |
| D4 chess / NNUE (stockfish-rs) | position → root move | a variation with an i32 score | the position | first best by score (`trace.rs:311-317`); no transposition table (plan `:281-285`); candidates carry no move identity (plan `:457-463`, OPEN) | none: an i32 score already orders the moves totally, and rule 5 is wrong because a move must be played | weaker move | **SKIP** for resolution (a second search engine; search parity is a non-goal). Keep only the replay test (I11) |
| D1 query plans | DP memo group | a candidate plan | the logical query | strictly lower f64 cost, tie first-writer (`planner ir/mod.rs:219-255`) | none: cost is a domain number, not a belief | speed only | **SKIP** |
| D2 planning / scheduling | pipeline phase → strategy | an affinity | the request | f32 affinity (`selector.rs:56-136`); f64 sigma revision; no parallel alternatives elsewhere | none (floats, conflicts A4) | wasted cycles | **SKIP** |

**One shared shape for D3, D6 and D7: the declared-precedence register, in two stages.** A given or a declared rule is not a belief, so it is not a component of the belief ranking.

- **Stage A, declared.** Givens refuse a differing offer (a Contradiction, `oracle.rs:74-81`). A declared ClassView tier filters offers (declared before physical, negative evidence wins). Either may land, because applying a declaration is not a merge.
- **Stage B, beliefs.** This stage runs only among the offers Stage A leaves equal. The key is per (cell, value):
  1. certification: the weakest certification among the value's pooled offers. Taking the strongest would let one certified offer lend its rung to uncertified offers that merely agree;
  2. pooled source-disjoint evidence, counting only `EvidenceSourceId`s that certification has not already counted (`certification.rs:156-175`);
  3. integer expectation, computed from the pooled w+/w.

  A strict maximum is only **proposed** (I8) and lands after an explicit conflict decision. A tie stays a multi-value Divergence that keeps every offer and its evidence.

D3 and D6 usually decide in Stage A. D7, where the tier is uniform, decides in Stage B. `Certification3::entails` is a cumulative chain (`epistemic_state5.rs:223-255`), so Stage B's first component is a total order. Which value pooled certification should take (weakest vs. an alternative) is OPEN and is tested by C2/C3.

## 4. Exploration map (ideas)

| # | idea | outside source (read grade) | firewall | verdict |
|---|---|---|---|---|
| I1 | Evidence per (cell, value) offer: own CE64 + sealed model + source mask, held in the thought's row beside its delta, never in W0's edge or in W | ATMS labels (SECONDHAND: Provan 1988, Keppens 2004); NARS per statement (NAL spec §3.1–3.4, SECTION-READ); self-consistency per answer, MCTS per edge (SECTION-READ) | PASS as a record outside CE64 | **PROBE** (C1); the root of every other row |
| I4 | One shared integer expectation key `c·(2f−255)`, as a contract function beside the NARS/CE64 truth types, **not** in `certification.rs` (whose `compare` grounds certification in population masks; an F/C function there would blur A3) | NAL spec (SECTION-READ) | PASS; calling any of the f32 functions is a CONFLICT | **ADOPT-NOW** for the function only, plus a test that it orders exactly like the integer evidence form; replaces the two private copies. Its position below certification in any key waits for C2 |
| I8 | Resolution record beside the kept Divergence: `{cell, rule, value, accepted_by}`; the resolver proposes, an explicit conflict decision accepts | MV-register / git index stages 1/2/3, bitemporal records (SECTION-READ) | PASS; this is the seam that makes I17 admissible | **PROBE** |
| I11 | Merge-on-read equals a from-scratch replay after every branch, squash, rebase, rebase_onto and land | NNUE accumulator parity (Stockfish docs, SECTION-READ; stockfish-rs plan) | PASS | **ADOPT-NOW** as a property test over the oracle (C9); no new type |
| I2 | Dung preference-based argumentation as the specification: an offer is an argument; givens are unattacked; a tie leaves the grounded extension undecided (= rule 5); order-independent if and only if there is a strict maximum | Dung (Wikipedia, SECTION-READ); Amgoud–Cayrol, Modgil–Prakken (SECONDHAND) | PASS (semantics only) | **PROBE** as the order-independence test (C6) |
| I5 | Pool, then compare: sum the evidence of agreeing offers from disjoint sources, then compare values by expectation; rule 3 is absorbed into rule 2 | NAL revision (SECTION-READ); self-consistency Table 1: averaging without support counts 22 % vs majority vote 74 % (SECTION-READ) | CONFLICT; seam: pooling only over disjoint masks, integer w+/w counts, never raises certification | **PROBE** against the proposed order (C3) |
| I6 | Independence = disjoint evidential base as a u64 source mask per offer (`EvidenceSourceIds`); a child never corroborates its parent | NAL stamps (SECTION-READ); ATMS environments (SECONDHAND); Green–Karvounarakis–Tannen 2007 why-provenance §1–4 (SECTION-READ) | PASS inside the offer record; TRAP in W or any CE64 field | **PROBE** (C4); discharges D-HL-3 |
| I3 | Certification belongs to a relation; an offer names its relation through a declared ClassView rule (cell → relation map), not a new store | Pearl arXiv 1801.04016 (SECTION-READ) | PASS | **PROBE**, rides on I1 |
| I7 | Squash carries per-offer records (union, each record staying on its cell) instead of younger-wins | ATMS / NARS merge = union of supporting sets; CRDT LWW as the silent discard (SECTION-READ; Shapiro unread); Stockfish table eviction by `depth − 8·age` (SECTION-READ) | combining evidence is a TRAP (the rejected anomaly-aware squash; double counting); carrying records is a CONFLICT behind the seam "carry, don't combine" | **PROBE** (C5) |
| I9 | A descendant's offer supersedes its ancestor's, not a Divergence; the ancestry mask is read from `SlotPool::lineage` and passed to the oracle, never read from W | CRDT multi-value register (SECTION-READ) | CONFLICT; seam as stated; inheriting earns no root (Gadamer) | **PARK** until I1 lands |
| I10 | Chain landing: the longest verified prefix, up to the first Contradiction or open Divergence (a third option beside per-step and all-or-nothing) | speculative decoding, Leviathan 2022 and Chen 2023 (SECTION-READ) | PASS (each step still reaches Commit) | **PROBE** (C7) |
| I13 | Master-data survivorship per attribute (source trust → recency) as a declared class rule, without the always-a-winner and recency fallbacks | Informatica docs (SECTION-READ); Profisee (SECONDHAND) | CONFLICT; seam: trust declared as a given, a tie stays a Divergence | **PARK** (D6 probe decides it) |
| I12 | Nogoods from Contradictions and refused Divergences | ATMS (SECONDHAND); CP-SAT clause learning (READ-IN-FULL page) | PASS if they never decide a landing | **PARK**: new storage, no consumer |
| I14 | MCTS / Cascades value backup to choose among branches | AlphaZero, MuZero, Cascades (SECTION-READ) | PASS only in domain form; float statistics stay out of beliefs | **SKIP** for thought-git: the domains already have their number |
| I15 | Lazy-SMP style vote counting over lanes | Stockfish (SECTION-READ) | TRAP: counts correlated lanes (D-HL-3) | **SKIP** |
| I16 | Last-writer-wins / first-committer-wins | CRDT, MVCC (SECTION-READ / SECONDHAND) | TRAP: the D-TGB-0 pre-registered disable | **SKIP** |
| I17 | Automatic landing by rules 1–3 | the proposal itself | TRAP against "No automatic merge" | **SKIP** as automatic; admissible only as I8 |

**On the resolver (merged in #2292).** It merged as it stood, so the defects below are now on main. It needs:
- I1, reading offers rather than a per-thought belief;
- the declared `project_state5` reading in place of the raw shift;
- source masks (I6) in place of lane counting;
- I8, a proposal record rather than a silent landing.

Its decision rule (strict maximum, positive key, otherwise open) agrees with I2 and survives.

## 5. Outside works (task 2)

| work (read grade) | what it has that thought-git lacks | what thought-git has that it lacks |
|---|---|---|
| Tree of Thoughts (SECTION-READ) | a value/vote heuristic to expand and prune branches; backtracking search | givens never overwritten, recorded contradictions, visible ties, sparse deltas over one base, integer state |
| Graph of Thoughts (SECTION-READ) | aggregation as a scored operation | a gated merge (R1/R2) where refusal is a result; no LLM scoring |
| Self-consistency (SECTION-READ) | support counting per answer over independent samples | per-cell offers with lineage; ties kept visible instead of broken arbitrarily |
| Speculative decoding (SECTION-READ, both papers) | accept/reject with a distribution guarantee; longest-verified-prefix landing | many hypotheses at once; explicit givens |
| AlphaZero / MuZero (SECTION-READ, MuZero App. B) | value backup and visit statistics per edge; a learned prior | integer, deterministic, replayable state |
| ATMS (SECONDHAND: Provan 1988 §2, Keppens 2004) | per-datum labels of minimal assumption sets; nogoods; all contexts at once | a bounded pool with eviction; landing to a durable main; sparse per-row storage |
| AGM (SECONDHAND: SEP entry via a fetch summary, last ~8 % unread; the weakest source) | minimal-change postulates; entrenchment; screened revision (a protected core = rule 4) | an executable oracle with refusals in place of postulates |
| NARS revision (NAL spec §3.1–3.4, SECTION-READ; book not read) | evidence pooling with stamp disjointness; integer evidence counts w+, w; choice by expectation | a certification ladder independent of F/C (A3); givens as layer 0 |

**The finding across all eight.** Every work that settles conflicting values keeps evidence on the offer (datum, statement, answer, edge, position). Tree of Thoughts and Graph of Thoughts score whole branches, and only to pick a branch, never to settle a cell. Only ATMS leaves a tie visible. Speculative decoding is the only one whose landing comes with a guarantee.

## 6. Missing machinery

The resolver itself exists (§2). What is missing is what it should read and record:

- **M1** a per-(cell, value) offer record: its own CE64, the seal id of its sealed model, its source mask. It sits beside the thought's delta, never in an edge field.
- **M2** a cell → relation map, as a declared ClassView rule.
- **M3** a u64 source mask per offer, from `EvidenceSourceIds`, replacing lane counts.
- **M4** one shared integer expectation key in the contract.
- **M5** squash that carries per-offer records instead of letting the younger belief win.
- **M6** a resolution record beside the Divergence.
- **M7** later-vs-concurrent, from pool lineage passed in as a mask.
- **M8** a chain-landing rule: per-step, all-or-nothing, or longest verified prefix.
- **M9** nogoods (parked).
- **M10** W hygiene in the two consumers (§2).

## 7. Falsifiers (task 3, pre-registered shapes; none run)

**Shared fixture FX0.** A planted-truth generator committed in the repo:
- driven by a seeded xorshift64, with golden output sealed by FNV;
- every cell has a true integer value and optional givens;
- every offer carries a certification (0..5), F and C as u8, and a u64 source mask;
- noise rates in integer per mille.

**Rules for every probe.**
- A probe whose subset where the arms disagree is under 20 % of conflicts is reported as **VACUOUS**, a third outcome, never a pass.
- Read the disable run's exit status and its `test result:` line, never only a grep.
- All state is integer; no timing is a gate.

| claim | input | kill condition | disable that must go red | cost |
|---|---|---|---|---|
| C1 per-offer beats per-thought (I1) | thoughts writing 8–16 cells under one high belief, wrong on a planted 25 % | per-offer correct ≤ per-thought correct, or per-offer wrong > per-thought wrong | copy the thought's belief onto every offer: both arms must give equal counts | S |
| C2 certification first beats expectation first | integer causal model with a planted confounder: confounded observational offers with high F/C vs certified offers from executed interventions; scored on the disagreement subset; repeated on the D7 fixtures | cert-first correct ≤ exp-first correct | swap the order: the counts must swap exactly | M |
| C3 pool-then-compare beats rank-then-count-lanes (I5) | value A from 2–5 disjoint sources with moderate F/C vs value B from one source with higher expectation; planted error rate per source | pooling correct ≤ resolver correct. Pooling must also change at least 20 % of decisions and leave exactly the planted ties open | give every source one shared mask bit: the advantage must drop to 0 | S |
| C4 source masks remove false corroboration (I6) | parent/child echo chains vs one correct independent offer; at least 200 echo conflicts | wrong-landing difference = 0; when there are no chains, both arms must be identical | mint a fresh mask bit per child: equals lane counting | S |
| C5 carrying records loses fewer correct values than younger-wins (I7) | 200 seeded thoughts with chains through 63 slots; older thoughts strong and correct, younger weak and wrong; no anomaly signals | carry-loss ≥ younger-wins loss; when capacity ≥ thoughts, both must be equal | switch to younger-wins: equal counts | M |
| C6 order-independent if and only if strict maxima and ties stay open (I2) | 12–20 offers per cell, ≥30 % strict maxima, ≥30 % ties, 10 000 seeded landing/squash orders | more than 1 distinct W0 seal | a first-wins tiebreak must give more than 1 seal on the ties | S |
| C7 longest verified prefix beats all-or-nothing without a wrong cell (I10) | chains of 4–12 steps, first wrong step planted; a share of wrong steps invisible to the verifier | LVP wrong > all-or-nothing wrong, or LVP correct ≤ all-or-nothing correct | an always-accept verifier: LVP equals per-step and wrong > 0 | S |
| C8-D3 ruff → OGAR advantage is real | the ruff harvest over OGAR | the count of constructs with ≥2 candidates that neither the declared kind order nor the codebook decides is 0 | — | M |
| C8-D5 report advantage is real | report-rs plus a planted multi-source fixture, raw values as givens | 0 cells where the resolver differs from the (watermark, batch, source) winner, or the resolver is wrong on at least half of them; within one source, both must agree | — | M |
| C8-D6 identity advantage is real | dir-sim planted true state | every cell the resolver decides, per-attribute survivorship plus negative-wins also decides, with the same value | — | M |
| C8-D4 chess advantage is real | stockfish-rs, 400 seeded openings, fixed node budget | \|wins − losses\| < 40 and agreement with the teacher's root move differs by < 2 % of positions (expected to be killed) | — | L |
| C8-D1 query-plan advantage is real | seeded join graphs, 3–10 relations | same plan as the cost-min memo on ≥99 %, or summed rows ≥ the memo's (integer rows, no timing) | — | M |
| C9 merge-on-read equals full replay (I11) | seeded op sequences, each op type ≥50 times | more than 0 mismatches across every (lane, address) read | drop one row's XOR when squash folds a child: mismatches > 0 | M |

## 8. Not searched

- Linear: no operator rulings, epiphanies or decisions after 2026-11-06.
- de Kleer 1986 and the AGM paper themselves (both SECONDHAND).
- The Shapiro CRDT report, blocked by a bot wall.
- DuckDB's optimizer.
- Bench-Capon's value-based argumentation and the owl:sameAs paper (ABSTRACT-ONLY).
- Whether two report-rs sources ever write the same key: not traced.
- The dir-sim AD/Entra merge path: the source says none exists, which was not confirmed beyond that file.

"Not found" here never means "does not exist".

## Closeout

`STATUS: open | OUTCOME: exploration map. The proposed order ranks thoughts, not cell values; per-offer evidence (I1) is the root. ADOPT-NOW only the shared integer expectation key (I4) and the replay property test (I11). D4 and D1 SKIP; D7, D6, D5 and D3 PROBE. The resolver merged in #2292 with the per-thought lookup, the raw certification shift and lane counting; each needs a follow-up. | OPEN: which ideas to take forward (operator); whether a per-class policy may auto-accept a proposed resolution; chain-landing rule (C7).`
