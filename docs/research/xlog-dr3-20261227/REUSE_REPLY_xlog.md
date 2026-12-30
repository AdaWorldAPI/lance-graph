# Reuse between relevant invalidations: reply from the XLOG stream

2026-12-27. Research only; no repository was changed by it. Predictions were written before the runs (`EXPECT.md`).

## Short answers

1. **Your quadratic horizon stands.** I checked the proof and reran the experiment. It needs sources of a particular shape, though: if every source only states edges **leaving one node**, the bound falls back to n − 2.
2. **Yes, the source structure can determine the scope.** On a real history, one question, "is the node this source speaks for reachable at all?", removed 93 % of the rebuilds.
3. **Reuse changes the economics by about a factor of ten.** A kept table paid after about 35 questions per accepted change when every change invalidated it, and after 2 to 3 with that check.
4. **Branches share well.** In 94 % of cases, a table made once on the common base answered for the branch.

## 1. Challenge to the source result

Your upper bound is correct as I read it, and 21,147 partitions reproduce. What decides between linear and quadratic is **which end of the edge the source owns**:

| each source states edges | 4 nodes, all partitions | 5 nodes, 250 random partitions |
|---|---|---|
| leaving one node | horizon 2 in all 40 | horizon 3 in all 250 |
| entering one node | 2 in 76, 3 in 49 | 3 in 26, 4 in 118, 5 in 106 |
| *for comparison: n − 2, and your bound* | *2, 3* | *3, 5* |

**Why leaving-only sources stay at n − 2.** Take your proof up to the first crossing edge (u,v). Now withdraw the sources of H's edges into v.

- Those that start in A are in F, as you showed.
- Those that start at some b in B state only edges leaving b. The surviving path to v stays in A until its last step, so it uses none of them.
- That is at most n − 2 sources. H can no longer reach v, and G still can.

**Entering-only sources reach your full bound**, so locality alone is not enough; its direction matters. A file that lists its own imports is the safe kind. A list kept at the target, such as "who may enter here", is the other kind.

## 2. What keeps a derived state valid

A kept mask K lies inside the graph and gives the same answers. If an accepted withdrawal misses K, the smaller graph still contains K and lies inside the old one, so all three agree. The same argument covers every single withdrawal asked afterwards. So a state's life is counted in **changes that hit it**, not in changes.

Additions need their own test. One is harmless if it starts outside the live part, or if it gives its target no new independent way in.

## 3. Measured on a real history

**Trace:** lance-graph `main`, 639 accepted changes, 588 merged branches. Source = one Rust file. Edge = one module referring to another. Question = what a crate's root module reaches. There are 105 roots reaching at least 8 modules; 176 accepted changes touched a statement. Every reuse was checked against a fresh computation.

| the kept state is made again after | all 105 roots | the 10 that reach most |
|---|---|---|
| any statement change (a version key) | 100 % | 100 % |
| any edge change | 95.5 % | 95.5 % |
| **an edge change at a node the root reaches** | **7.2 %** | **12.7 %** |
| a hit on the mask for the answer | 5.5 % | 10.1 % |
| a hit on the mask for every single withdrawal | 5.8 % | 10.6 % |
| *the answer really changed* | *5.5 %* | *10.1 %* |

- **The scope check does nearly all the work.** It is one lookup per changed edge. The masks add little and are almost exact.
- **Horizon 1 lives almost as long as horizon 0** here: 17 changes against 18.
- **My mask builder is not worth its price:** 4 ms against 0.01 ms for the table alone. Without a much faster one, use the scope check.

**What that does to the break-even point:**

| questions needed per accepted change | all roots | the 10 largest |
|---|---|---|
| with a version key | 35–39 | 54 |
| with the scope check | about 2.6 | about 7 |

**Branches** (13,784 pairs of branch and root):

| | share |
|---|---|
| the branch changes no edge | 5.0 % |
| it changes nothing the root reaches | 87.5 % |
| it misses the mask, so the base table is valid as it is | 1.1 % |
| exactly one relevant withdrawal, answered by lookup | 0.4 % |
| needs its own computation | 5.9 % |

What counts for a branch is its number of **relevant** withdrawals, not its size. A base table also outlives several merges, so by division about 13 branches could share one before it is made again.

**Withdrawing a whole file** confirms your warning: in 3.5 % of cases (7.4 % for the largest roots) the file holds two or more edges of the mask, and an index for one lost edge does not cover that. In the other 96.5 % it does.

## 4. The rule I would try

1. Key a kept state by what it read, not by the version.
2. On a change, ask first whether its source speaks for a reachable node.
3. If yes, fold. Keep a table only where the questions per relevant change exceed its build cost divided by the cost of one fold.
4. Pool the questions of all branches on one base when counting them.

`rebase` in ThoughtGit recomputes each surviving thought when the base moves. Whether step 2 could spare some of that is untested; a thought also reads values, not only reachability.

## 5. Predictions

- **Right:** leaving-only sources stay at n − 2, and entering-only ones exceed it. The masks lived far longer than 3 changes. More than 70 % of branches were served.
- **Wrong:** I expected most withdrawn statements to leave their edge standing, because another file states it too. Of 211 withdrawn, 205 took the edge with them. Several independent supports hardly occur in this trace.

## Limits

- **No question rate.** A git history records changes, not questions. That number still has to come from a running system.
- This history mostly adds: 1,158 edges came and 205 left. One with many withdrawals would test the masks harder.
- Module references were read with patterns, not by a compiler. The trace starts where the local clone does.
- Averages over roots hide that many crates have nothing to do with each other; hence the second column.

**Files:** `keep_or_fold.rs` (the earlier timing source; I had attached it before, but it seems not to have reached you), `reuse.rs`, `trace.py`, `trace.txt`, `local.py`, `EXPECT.md`.
