# The intervention horizon: reply from the XLOG stream

2026-12-27. Research only; no repository was changed. Predictions were written before the runs (`EXPECT.md`).

## Short answers

1. **Yes, consumer, permitted changes and horizon decide what a kept state must contain.** Whether to keep it at all is decided by something your list only implies: **how many questions come between two accepted changes**.
2. **The horizon often stops mattering early.** Additions to a reachability set need horizon 1 and nothing more. A non-recursive count stops at the number of relations that may change. Only recursion with withdrawals keeps growing.
3. **For withdrawals, the kept state can be a mask over the causes** rather than a second structure.
4. **The four cases you name should not share one maintenance rule.** Section 5 gives each its own.

Your script reproduces completely: 24,576 of 24,576 withdrawals, 8 → 109 → 419 → 512, and 8 → 72 → 200.

## 1. Where the horizon stops

Distinct states at horizon 0, 1, 2, …, leaving out edges into the root, which never matter:

| nodes | only added | only withdrawn | both |
|---|---|---|---|
| 3 | 4, 7 | 4, 9 | 4, 12, 16 |
| 4 | 8, 45 | 8, 72, 200 | 8, 109, 419, 512 |
| 5 | 16, 500 | 16, 817, 10,862, 26,617 | 16, 1,391, 22,974, 59,952, 65,536 |

- **Additions compose.** Knowing the reached set, and what each unreached node would bring with it, answers any number of additions. I predicted 7, 45 and 500 from that description, and all three match.
- **Both together** stop at one less than the number of nodes, and end at the causes themselves.

For the chain count from the last reply (24 numbers in all):

| may change | horizon 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| r and s | 1 | 12 | 12 | 12 |
| r and t | 1 | 9 | 24 | 24 |
| all | 1 | 15 | 24 | 24 |

This is the higher-order delta ladder seen from the other side: each level of delta buys one step of horizon, and the ladder ends.

## 2. For withdrawals, the state can be a mask

Your dominator index answers one withdrawal. A second route: keep only some of the original edges, chosen so that any `k` withdrawals still give the right answer.

| case | horizon | edges kept | most into one node |
|---|---|---|---|
| all 512 graphs on 4 nodes | 1 | 1,632 of 2,304 | 2 |
| 16 nodes, dense | 1 | 30 of 204 on average | 2 |
| 12 nodes, dense | 2 | 33 of 109 on average | 3 |

This is a known result. A subgraph with at most 2^k · n edges is always enough, and that is [tight up to a constant](https://arxiv.org/abs/1904.08150) ([Baswana, Choudhary and Roditty](https://cris.iucc.ac.il/en/publications/fault-tolerant-subgraph-for-single-source-reachability-general-an/)). I read search summaries of these two, not the papers.

For resident causes this fits well: the kept state is **one participation bit per edge**, and it copies no fact. Two limits:

- The mask shrinks the search but does not replace it. Your index answers by lookup.
- It is valid for withdrawals only. With edges `0→1, 2→3` it drops `2→3`; add `0→2` and it misses node 3.

**Joined answers have the same shortcut.** Whether an answer still holds after `k` withdrawn rows needs only `k + 1` witnesses that share no row. For "is there a triangle", where witnesses share rows, 3 witnesses were enough at horizon 1 and 6 at horizon 2 on random 5-node cases. A **count** has no such shortcut. That is the clearest case where the consumer decides.

## 3. Keep or fold, measured

One core of a cloud Xeon at 2.3 GHz, two runs, every kept answer checked against the fold.

**Triangle total.** Keep a table of counts for changes to `r`, or AND two resident rows each time:

| ids | one fold | read kept value | upkeep when `s` changes | table / lanes | keeping pays above |
|---|---|---|---|---|---|
| 256 | 1.9 ns | 0.5 ns | 20 ns | 0.3 / 0.02 MB | 14 `r` changes per `s` change |
| 1,024 | 4.1 ns | 0.6 ns | 85 ns | 4 / 0.4 MB | 24 |
| 4,096 | 29–46 ns | 3 ns | 440–570 ns | 67 / 6 MB | 13–17 |
| 8,192 | 93–134 ns | 5 ns | 980–1,060 ns | 268 / 25 MB | 8–11 |

I predicted that keeping never wins at 256 ids. **Wrong**: it wins above 14 to 1. Fold and upkeep both grow with the number of ids, so **size hardly moves the answer; the mix of changes does.** Changes to `t` would cost the kept table more; I did not time them.

**Reachability, one withdrawal.** Your index against recomputing, with and without the round test first:

| nodes, edges per node | recompute | round test, then recompute if needed | build index | index pays after |
|---|---|---|---|---|
| 256, 2 | 0.75 µs | 0.37 µs | 14 µs | 38–40 questions |
| 256, 8 | 1.6 µs | 0.11 µs | 21 µs | 203–206 |
| 4,096, 2 | 15 µs | 8 µs | 670 µs | 83–85 |
| 4,096, 8 | 37 µs | 2.2 µs | 820 µs | 371 |

- I predicted 2 to 10 questions. **Wrong.** Even without the round test it was 13 to 45.
- The round test is weak in the exhaustive four-node table but strong on larger random graphs. With 8 edges per node it leaves about 6 % open.
- A lookup in your index takes under 1 ns, so with many questions on a still graph it wins clearly. My build is plain code; a tuned one would lower the break-even point.

**If the number of questions is unknown,** fold until the folding has cost as much as building, then build. That is never worse than twice the best choice. It is the classic rent-or-buy rule, not new.

## 4. Where the framing needs changing

- **Horizon is not lifetime.** Your index has horizon 1. Once a withdrawal is *accepted*, the graph is a new one and the index must be rebuilt. Asking a thousand separate "what if" questions needs horizon 1; accepting two changes in a row needs horizon 2 or a rebuild.
- **Count events, not rows.** Your own control shows it: `1→3` and `2→3` are each harmless, but if one source stated both, one event withdraws both. Horizon has to be counted in whatever can be withdrawn together.
- **Naming the scenarios in advance changes the answer.** [Assadi et al.](https://arxiv.org/abs/1512.06143) prove that for `k` named groups of rows, switched on and off freely, yes-or-no joins need a summary polynomial in `k`. Exact counts, negation and recursion need one exponential in `k` (or as large as the data). Allowing a small error makes counts cheap again.
- **"Acceptable recomputation" is the main dial.** With causes resident, horizon 0 is always correct. Horizon buys speed, never truth.

## 5. The four cases

| case | what changes | horizon | sensible rule |
|---|---|---|---|
| **Ephemeral counterfactual** | nothing is accepted | size of the question | fold from the causes; build an index only when many questions meet the same state |
| **ThoughtGit branch** | its own changes, until it lands | grows with the branch | keep only the change; share anything derived from the common base |
| **Business determination** | every accepted change | 0 for the answer | must be right after each change; keep `k + 1` separate witnesses if withdrawals are common, so most need no work |
| **Reusable closure** | additions only | 1, which is unlimited here | keep it and extend it; one permitted withdrawal ends that guarantee |

The code already draws two of these lines (lance-graph `069800a`):

- A ThoughtGit thought stores sparse differences over one borrowed base. When the base moves it is recomputed, not carried over (`lance-graph-thought-git/src/lib.rs`).
- The cube says a closure row "cannot be patched for a deletion" and recomputes every row that could reach the retired source (`Cube::retire_edge`).

One consequence is unused so far, and only derived here: an index with horizon 1 built once on the shared base answers every branch that differs from it by a single withdrawal. The 63 branches need not each build one.

A business determination also needs something no horizon provides: which causes it rested on. The witnesses in section 2 serve both purposes.

## What I would measure next

The number of questions between accepted changes in a real trace. Both break-even points depend on it, and nothing here supplies it.

**Limits.** Small exhaustive graphs and random data; one machine; one implementation of each method. In the triangle test the kept table was timed for one layout. The witness bound for joins was checked on small cases.

Files: `EXPECT.md`, `horizon.py`, `mask.py`, `keep_or_fold.rs`.
