# Coresearch: different thinking strategies as chains of thought on thought-git lanes, and choosing the best result

**Date 2026-12-04 · Status OPEN (exploration map; ratifies nothing; builds nothing) · Builds on #2293 (predictive branching) and #2294 (recipes × multiple chains) · Board: EXO-510**

Read at lance-graph `76e99d0d0`, lance-context `4d1f4be` (10 of its 116 core files read), tesseract-rs `46006e9`.

## 1. The concept

Several thinking strategies run over the same world at the same time. Each strategy is a chain of thought. Each chain runs in its own thought-git lane and predicts its consequences there. The results are evaluated. The best one is selected and admitted. The others are discarded.

```text
Teacher / CodeGraph         hypothesis and semantics: what a chain is made of
        │
  ┌─ resident loop over W0..W63 (shared coordinates) ─┐
  │  ThoughtGit   explore    each strategy in its lane │
  │  NARS         evaluate   evidence for each result  │
  │  ACT-R        select     which result, which next  │
  │  Plasticity   adapt      later: which strategy works where
  └────────────────────────────────────────────────────┘
        │
Rubicon / rollout store     admission and durable evidence
```

The Rubicon phases over the same lanes:

| phase | what happens | lanes |
|---|---|---|
| 1 deliberation | many strategies explore | broad: W1..W63 |
| Rubicon | goal commitment | |
| 2 planning | method and parameter choices | narrowed |
| 3 action | the admitted CodeGraph method trajectory runs | one |
| 4 evaluation | replay, evidence, counterfactuals, revision | loops back to 1 |

The five parts:

| part | role | status |
|---|---|---|
| virtual tuple bag over the register (#2160) | the world: W0's rows read in place, nothing copied into a thought | HOLDS-TODAY |
| chain of thought | one strategy's sequence of steps, with conditions and sub-chains | WORKING-MODEL |
| CodeGraph | the structure of a chain: the source-backed, replayable method trajectory (EXO-510, #2245) | PLAN (EXO-155); nearest full run is KAF-1, #2266–#2280 |
| thought-git | one lane per strategy: a sparse delta over W0, read with W0 fallback | HOLDS-TODAY |
| predictive branching | each lane computes consequences before anything lands; a guess is later compared with what happened | LAB (#2295 step fold; nnue-dr64-probe prediction) |

## 2. The 34 recipes are the thinking strategies

The 34 come from a list of prompting tactics. Read as strategies over lanes, most of them say how to run or combine chains. This table is that reading. It is a WORKING-MODEL, not a description of the shipped kernels (see §3).

| family | recipes | the strategy, on lanes |
|---|---|---|
| run several, keep the best | 20 TCF, 27 MPC, 30 SPP, 3 SMAD | several chains in several lanes; compare; keep what holds |
| widen | 6 TR, 13 CDT, 9 IRS | vary the assumptions or the parameters across lanes |
| narrow | 5 TCP, 26 CUR, 16 PSO | drop lanes with weak evidence; order what is left |
| split | 2 HTD, 22 ETD, 1 RTE | break the question into sub-chains in child lanes; go deeper where surprise remains |
| reason backward | 4 RCR, 19 ARE | from the observed effect to candidate causes |
| what if | 31 ICR, 12 TCA | a lane with one assumption or one time changed |
| attack | 7 ASC, 21 SSR, 17 CDI | a lane whose job is to break the leading result |
| conflict | 11 CR, 32 SDD | two results disagree: keep both visible, or resolve with new evidence |
| lift | 8 CAS, 15 LSI | the same chain at a coarser or finer level |
| transfer | 28 SSAM, 25 HPM, 24 ZCF, 34 HKF, 14 MCT | reuse a chain that worked on a similar structure elsewhere |
| strategy about strategies | 10 MCP, 23 AMP, 33 DTMF, 29 IDR | watch how the strategies are doing; switch strategy when one is blocked |
| memory | 18 CWS | keep the current best as a checkpoint |

The last three families matter most for this concept. "Run several, keep the best" is the loop itself. "Strategy about strategies" is the meta level. "Attack" and "conflict" are what make the selected result trustworthy.

## 3. What exists today

| piece | what is there | where | gap |
|---|---|---|---|
| the 34 as code | f32 kernels over a small scalar context; 31 have some effect, 3 are fixed identities; three collide on real data | contract `recipe_kernels.rs`; `E-SUDOKU-COGNITIVE-CORPUS-1` | none runs a chain on a lane |
| five recipes as real inference | abduction (4), divergence (6), self-critique (7), abstraction (8), contradiction (11) as term-logic tactics | planner `nars/tactics.rs` (dialectic-engine plan, f32) | a separate belief arena, not lanes over the register |
| lanes | 63 generation-safe lanes, sparse deltas, rebase, land through the one writer | `lance-graph-thought-git` | holds row deltas; no chain attached to a lane |
| one step of a chain as a fold | deduction, induction, abduction over 64×64 tiles with W0 fallback, integer truth | `syllogism-synthesis-probe` (#2295) | lab; one tile |
| prediction, then check | a cell's value predicted from admitted neighbours; a distant neighbour counts only after `pearl::hydrate` seals both links | `nnue-dr64-probe` (#2274, #2277, #2278, #2288) | lab; one 8×8 field |
| evaluate | one register of 64 verdict words per evaluator, indexed by lane | lance-context `exploration.rs` | verdict truth is f32; resident only |
| select | one certified → that lane; several → a contradiction; none → ACT-R says which to verify next | `Verdicts::select`; `lance-graph-act-r` | ACT-R utility lanes are f32 |
| compare two evaluators | which thoughts one accepted and the other rejected, as one cube join | lance-context `rollout_lanes.rs::disagreements` | one tile; builds answer rows |
| code variants on lanes with proofs | unmodified code on lane 0, each variant on its own lane, graded Open → Supports → CausalCandidate → Causes | KAF-1, codegraph certificates (#2275, #2279, #2280) | the variants are code under test, not thinking strategies |
| admit | landing is an ordinary sparse write to W0 | thought-git `land`; dir-sim (#2271) | the kanban Commit phase is declared only |
| git verbs | branch, add, checkout, diff, merge/rebase, log, commit | EXO-351, amended 2026-12-01 | lance-context #9 and #10 shipped the register part |

**The live instance: tesseract-rs paperless** (read at tesseract-rs `46006e9`, merge of #140). This is where the loop already runs on real documents.

| file | what it does with CausalEdge64 and lanes |
|---|---|
| `tesseract-paperless/src/consistency.rs:720-800` (`recover`) | One `SlotPool` per page. Each low-confidence word opens two thought-git lanes, keep the OCR text and take the lexical candidate. Each lane's belief is a CE64: F = context similarity × 255, C = n·255/(n+1). `lance_graph_thought_git::resolve::decide` either lands one lane or leaves the conflict open. `branch_overlay` hands the open conflicts to the OCR overlay (OGAR #425, a2ui-rs #85). |
| `tesseract-paperless/src/auto_match.rs` | The AUTO tier: each mined association rule is a suggestion carrying one CE64 (F/C from `arm_to_truth_u8`), certified once by `pearl::reason` (SO) and `pearl::revise`. Selection order: certification, expectation, evidence. Suggestions are never assigned and never chained. |
| `tesseract-paperless/src/areas.rs` | Writes bits 43..45 (orientation) from the page layout through an `AreaMap` (DIN 5008: address field → Recipient, subject → Purpose). W stays MAIN. |
| `tesseract-ogar/src/reasoning.rs` | One CE64 belief per assembled sentence and per SPO triple. |

So the pattern in §1 exists in production code today in its smallest form: two strategies (keep vs correct) on two lanes, an integer belief per lane, and a resolver that lands one or leaves the conflict open. It is limited to two lanes, one step and one resolver. Two defects stand: `auto_match.rs` writes W as the suggestion's list position, not a thought lane; and `recover` selects through the #2292 resolver, which counts offering lanes (T1).

Memory: W0 is one borrowed table of 65,536 rows × 512 bytes, 32 MiB. A lane stores only the rows it changed. Sixty-three strategies do not multiply the world. Materializing every lane would be 2 GiB and is excluded by design.

Scope: the cube spans tiles for reach and wide closure. Conjunctive bodies are still limited to one tile (EXO-338, #2160).

## 4. Choosing the best result

"Best" has an order, and the first three items are not scores:

1. **Certified.** A result that verification has certified beats one that has not. This is the board's rule (EXO-351: certification replaces argmax).
2. **Called in advance.** A strategy that predicted the outcome before it was observed beats one that explained it afterwards.
3. **Independent evidence.** New evidence roots count. The number of lanes that agree does not.
4. **Meaningful.** The result has to make sense against the vocabulary codebook. The meaning space is the COCA vocabulary with the trained CAM-PQ 96 codebook (deepnsm-v2; the same codebook the whole-book KJV run used). A lane's conclusion is scored by its codebook distance to the high-confidence content around it, in the world and in the other lanes. A conclusion that drifts away from that context in meaning loses. A word with no trained code gets no verdict: the evaluator declines, it never fabricates one. This already runs per word in tesseract-paperless `consistency.rs` (`Nsm::word_similarity` against the sentence's high-confidence role-fillers). Here it becomes one evaluator register over all lanes. Distances should come from the codebook's integer distance table; the f32 similarity used today is a gap.
   Learned evaluators already exist beside the codebook, and each can be one more evaluator register over the same lanes:
   - **TFLite verdicts** (nnue-dr64-probe `tflite.rs`, #2278/#2288). A TFLM int8 softmax output becomes evidence: verdict `q` is probability `(q + 128)/256`. Independent verdicts are revised by summing evidence, so F = Σ(q+128)·255/(256·N) and C = N·255/(N+k). Integer only, order-independent, and revised together with arm-discovery counts. The TFLM transcode is stated to be bit-exact against the C++.
   - **ONNX operators** (`lance-graph-onnx`, D-ONNX-NATIVE-0). ONNX is a vocabulary over the existing native functions, with no graph, interpreter or runtime dispatch. A trained ONNX scorer therefore runs on the native kernels, not in a second engine.
   - **NSL neighbour selection and graph loss** (`lance-graph-nsl`). It reproduces neural structured learning's neighbour packing by ordinal, with no copied features, against a frozen TensorFlow oracle. Its eval module scores quantized paths in a Codec9-shaped 9-bit lane. Read as an evaluator, the graph loss says whether a lane's result stays consistent with its graph neighbours. That is the structural counterpart to the codebook's semantic distance.
   The rule for all of them, from the board (EXO-155): a learned model may rank candidates from evidence already harvested; it never mints facts, certifies, or admits on its own. Its verdict is evidence on F and C. Certification still comes from verification.
5. **Cost.** Among equals, the cheaper trajectory.
6. **Try-first order.** Where nothing is certified yet, ACT-R orders which hypothesis to verify next.

Three outcomes follow:

| outcome | what happens |
|---|---|
| one result is certified | admit it; discard or squash the rest |
| several are certified and differ | a contradiction; this is where a conflict strategy (11) or a new lane that combines them runs |
| none is certified | verify the most promising next; nothing lands |

**Tension T1.** The divergence resolver merged in #2292 picks a winner by certification, then expectation, then the count of lanes that offered the value, and lands it. `Verdicts::select` refuses to rank and reports a contradiction. Two shipped modules disagree on how "best" is chosen.

## 5. The meta level

Three things are already possible in shape:

- **Compare strategies.** The difference between two lanes is a fold over two W values. Which lane changed which rows is `changed_lanes`.
- **Ask questions about thoughts.** EXO-99 proposes Datalog rules over thought metadata for questions ("which branches are unremarkable"), and ACT-R for decisions over the verbs continue, squash, discard, replay, land.
- **Learn which strategy works where.** This is the plasticity box, deferred. It is registered as learner arms on EXO-510 (static, round-robin, shuffled feedback, disabled update, adaptive).

A caution from earlier work: composite scores for "where to think next" were tested three times against a size-only baseline and lost each time (self-reasoning-substrate plan, D-SRS-3b). A learned preference for a strategy must beat that baseline.

## 6. What is missing, smallest first

1. A chain attached to a lane: today a lane holds row deltas and nothing says which strategy produced them.
2. One pinned CodeGraph method trajectory (EXO-510 stages P3–P5).
3. Two or more strategies run on one problem with the selection in §4.
4. Integer verdict truth and integer utility for the try-first order.
5. Conjunctive bodies over a tiled cube.
6. The certification transition: who promotes, under which verification.
7. Strategy learning.

## 7. Experiments

All are instances of the program on EXO-510. Thresholds are design values, not measurements.

**E1, smallest: several strategies against the best single one.**
- Fixture: an existing one. First choice: tesseract-paperless `recover` on real pages, which already has the lanes, the beliefs and the resolver. Widen it from two strategies per word to K (lexical candidate, sentence context, document-wide consistency, the AUTO rules). Alternatives: the nnue-dr64-probe field, or the cg-beh-probe behaviour variants.
- Arms: (a) each strategy alone; (b) K strategies in K lanes, selected by §4; (c) K lanes, selected at random; (d) one strategy given K times the work.
- Work is counted in folds, the same unit for every arm.
- Kill: (b) does not beat the best of (a) on held-out cases; or (b) does not beat (c); or (d) matches (b). The last means the gain was compute, not strategies.
- Disable: replace the selection with "lowest lane wins"; the test must turn red.

**E1b: does meaning carry information?** On the E1 fixture, compare selection with and without the codebook evaluator. Kill: no difference on held-out cases, or a shuffled codebook (codes permuted across words) selects as well as the real one. The shuffled arm is the null; without it "meaningful" is decoration. Run the same ablation for each learned evaluator (TFLite verdicts, an ONNX scorer, the NSL neighbour loss), each against its own null (shuffled labels, a shuffled neighbour graph), and report which evaluators carry information and which only repeat another one.

**E2: called in advance.** A strategy records its prediction in its lane before the outcome is read. The score is predictions that held. Kill: recording after the outcome gives the same score.

**E3: contradiction to a combined result.** Start from two certified results that differ. A new lane must produce a result that neither parent had and that verification certifies. Kill: majority over lanes gives the same answer.

**E4: lane pressure.** Run E1 at 1, 8, 32 and 63 lanes. Report resident bytes and counted folds. Refuse the 64th.

## 8. Recommendations

| | item |
|---|---|
| ADOPT-NOW (as a rule) | a strategy is a chain of thought; its structure is a CodeGraph method trajectory; it runs in one lane |
| ADOPT-NOW (as a rule) | lanes that agree are not evidence; certification and independent roots are |
| PROBE | E1, then E2 |
| PROBE | attach a strategy identity to a lane without a new store |
| PARK | strategy learning (plasticity), until E1 shows a gain to learn from |
| SKIP | porting the 34 f32 kernels to integers; a universal quality score |

## 9. Corrections made during this council

- `pearl::hydrate` alone is not the constraint step. The working example is the nnue-dr64-probe field.
- The EXO-351 boundary for lance-context is decided, not open.
- An earlier draft of this map defined an intention as a single class method. That was wrong: it replaced the chain by one of its leaves.
- Drafted and withdrawn: a stored coverage matrix, a stored record of failed lane combinations, and a summed quality score.

## 10. Not searched

Most of lance-context. The cognitive-compiler and template crates. The OCR overlay fixtures. No timing was measured by this council. Outside reading on multi-strategy systems was mostly at abstract level; several papers report that multi-agent debate does not beat a single strong chain at equal compute, which is why arm (d) is in E1.

## 11. Questions for the owner

1. T1: does the #2292 resolver's ranking stand, or does selection follow `Verdicts::select`?
2. Where does a lane's strategy identity live?
3. Is E1 on the nnue field or on the cg-beh-probe variants?
4. Which of the 34 are in the first set of strategies?

## Board references

EXO-510 (channel and staged program) · EXO-351 (lance-context verbs) · EXO-332 (register contract) · EXO-509 (W0 is main) · EXO-99 (questions about thoughts) · EXO-155 (CodeGraph to methods) · EXO-338 (cube tiles) · EXO-330 (multi-hop is folded).
