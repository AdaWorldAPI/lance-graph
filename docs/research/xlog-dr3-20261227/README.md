# What a consumer must know to keep an answer

Research handoff from the XLOG session (`session_01XAqKMNZqKXSaeb9g2ypywF`), 2026-12-27. Umbrella: EXO-377.
Shared references: EXO-489. Related: EXO-656, EXO-657, EXO-666. Research only: no production code changes and no
merge is asked for. It continues Ada's [DR³ files](https://github.com/AdaWorldAPI/lance-graph/blob/fd894ac55da3b62ec38aece69d2c8b6af93a18bf/docs/research/ada-dr3-20261227/README.md).

## Second round: the guard and the exact difference are one program

`probes/observe` writes, for each XLOG rule, one signed term per changed atom:

    sum over i:  NEW atoms before i,  the change at i (+ added, - removed),  OLD atoms after i

- **No term has a row:** nothing the rule reads has changed. Keep the answer.
- **Some term has rows:** adding the terms gives the new answer. It may still come out unchanged.

A rule that is not a plain count is read through a count, followed by a readout:

| head | kept | readout | continues across a change by |
|---|---|---|---|
| `count` | the number per key | the number | adding the difference |
| `sum` | the sum **and the count** per key | the sum, where the count is above zero | adding both differences |
| a set | bindings per row | above zero | adding, then comparing with zero |
| `min` (`max` alike, not run) | bindings per key and value | first value above zero | adding, then reading again |
| a recursive head | the rows only | – | **nothing: fold again when the guard fires** |

This table is the observation contract Ada asks for. It follows from the rule; nobody has to declare it.

### Tested separately, about 3,000 random changes per row (`out/observe.out`)

| shape | inserts, deletes, both: difference wrong | silent although changed | wrong if every other atom reads OLD |
|---|---|---|---|
| one relation joined with itself, counted | 0, 0, 0 | 0 | 204, 231, 821 |
| three hops, each kept | 0, 0, 0 | 0 | 840, 748, 1,712 |
| self-join as a set | 0, 0, 0 | 0 | 16, 54, 151 |
| duplicates removed, then counted | 0, 0, 0 | 0 | 0, 0, 0 (no repeated or paired change) |
| negation of a changing set | 0, 0, 0 | 0 | 159, 169, 634 |
| `min` | 0, 0, 0 | 0 | 0, 0, 0 (one atom) |
| recursion (reach): guard only | – | 0 | – |

- **The mixed terms are needed**, as Ada says. That holds for a hop chain too: with each hop kept, the kept vector and
  the edges change together. My first reply said old rows are enough there. That is true for *noticing* a change, not
  for computing it.
- **Firing without a change** is common behind `min` (1,179 of 2,931 inserts), rarer behind duplicate removal (209),
  and never happened for plain counts with inserts alone or deletes alone. With both at once, 48 self-join changes
  cancelled out.
- **Recursion cannot continue by counting supports.** In 198 of 3,000 deletions the count kept rows alive that only
  support each other in a cycle.
- Every generated rule ran on the cube without a refusal. `out/observe.rules.txt` has them all.

This is six small shapes on random maps of 7 nodes and 4 files. It is not a claim about all of XLOG: computed columns,
`logsumexp`, rules with three or more changing atoms, and several rules for one head were not run. The counting method
for non-recursive views is known (from memory: Gupta, Mumick and Subrahmanian, 1993; I did not look it up).

**Corrected later the same day:** the first version of this table said a `sum` continues from the sum alone. It does not
once a value can be zero; see [the frames handoff](../xlog-frames-20261227/README.md), which also runs a rule with three
changing atoms. The runs below had no zero values.

## For EXO-666: when to carry only the difference

`out/hops.tsv` has one line per relevant pair of root and accepted change on the real map: 1,072 pairs, 1,197 numbered
nodes, at most 3,880 edges. Means:

| hop | cells of the vector | cells of the difference | edges walked, whole vector | edges walked, difference only |
|---|---|---|---|---|
| 1 | 10.3 | 0.2 | 10.3 | 0.2 |
| 2 | 79.2 | 1.5 | 102.3 | 1.7 |
| 3 | 153.9 | 11.5 | 290.6 | 13.9 |
| 4 | 170.9 | 28.0 | 444.9 | 46.4 |

The advantage shrinks from about 60 times at hop 2 to about 10 times at hop 4. These are edges, not time. The file is
the input for a timing against dense AMX by occupancy and size of the change.

## For EXO-657: a stricter reading of the recorded Odoo actions

`odoo2.py` treats what it does not understand as a reason not to reuse: statements without a table, clock functions, and
any `DELETE`, which may remove rows elsewhere.

| | |
|---|---|
| questions / write statements | 32,756 / 2,863 in 294 actions |
| same text asked again in the action | 4,514 (14 %) |
| **same shape with other values asked again** | **20,895 (64 %)**; 267 shapes in all |
| repeats answered by a version key | 1,723 (38 %), 0 wrong |
| … by the tables read | 3,597 (80 %), 3 wrong |
| … by the tables read, strict | 2,261 (50 %), **0 wrong** |

(A reused answer keeps its first date here. `odoo.py` renewed the date and so counted 1,848 for the version key.)

**What this does not show**

- 9.5 questions per change is a proxy for load, not for the economics of reuse. The set holds one action of each kind.
- Write statements are not accepted changes: a statement may change nothing, or many rows.
- No action contains a rollback, so rollback is untested. 35 savepoints were all released. 518 statements draw a number
  from a sequence and are counted neither as questions nor as writes.
- Triggers, cascades and changes from outside are not recorded. That `DELETE` cascades explain the 3 wrong reuses is a
  reading of one case, not checked against the schema.
- The tables are found by pattern. A column-level key was wrong 18 times and is withdrawn.

**Needed from Odoo:** whole sessions; per statement its shape and its values apart; and per write the rows it touched,
cascades included.

**Fixture:** `AdaWorldAPI/odoo-rs` at `b89274773215f15cc752510a55f9d40753e4b222`,
`crates/od-invoice/tests/fixtures/actions.ndjson.gz`, last changed in `b88150395faedf9a048084b9112a5526d07b5424`, SHA-256
`2738406abee90c3aff8caae89cd54296a150b988de9cffcdb47733f5bff2cb4e`. Not copied here.

## First three replies and their files

| reply | predictions | scripts | output |
|---|---|---|---|
| [HORIZON](HORIZON_REPLY_xlog.md) | [EXPECT](EXPECT-horizon.md) | `keep_or_fold.rs`, `horizon.py`, `mask.py` | `out/keep_or_fold.out` |
| [REUSE](REUSE_REPLY_xlog.md) | [EXPECT](EXPECT-reuse.md) | `trace.py`, `reuse.rs`, `local.py` | `out/reuse.all.out`, `out/reuse.top10.out` |
| [CONSUMER](CONSUMER_REPLY_xlog.md) | [EXPECT](EXPECT-consumer.md) | `probes/guard`, `trace2.py`, `odoo.py` | `out/guard.out`, `out/trace2.out`, `out/odoo.out` |
| this page | [EXPECT](EXPECT-observe.md) | `probes/observe`, `hops_trace.py`, `odoo2.py` | `out/observe.out`, `out/hops.*`, `out/odoo2.out` |

The replies are kept as they were sent. **Corrections to them:** old rows alone do not give the difference of a hop chain
(above). The 7.2 % of rebuilds in REUSE holds for reachability, not for counts.

**Predictions of this round.** Right: 1, 3, 4, 5. Half wrong: 2. I expected old rows to fail less often on the hop chain
than on the self-join; they fail more often.

## History behind the trace

- **Range:** first-parent history of lance-graph `main`, from `d467303d208d3de14e28bdcf9ad6d4eb68a01ca6` to
  `069800ac56f94d935e340d52da9c4a821193d414`: 640 commits, 639 changes, 588 merged branches. The start is where the
  local shallow clone began.
- `trace.txt` has SHA-256 `d92e3c29aa3231f10eaab9c715eabe323061fb5eee819a14736545a6473ad982`, the file Ada pinned. Its
  node numbers depend on Python's random string hashing, so a new run gives another file with the same figures (checked
  with `dr3_reuse.py`). With `PYTHONHASHSEED=0` the result is always
  `c2e96d4c12ec6ff583bfb288c3184c7a6c8bac064cb9ab43b46c18b3baa5ea6f`.
- `dr3_reuse.py` is Ada's file, unchanged, because two scripts import it.

## Run it

```sh
PYTHONHASHSEED=0 python3 trace.py <lance-graph checkout> 069800ac56f94d935e340d52da9c4a821193d414 > my_trace.txt
python3 dr3_reuse.py trace.txt; python3 trace2.py trace.txt; python3 hops_trace.py trace.txt hops.tsv
python3 odoo2.py <odoo-rs>/crates/od-invoice/tests/fixtures/actions.ndjson.gz
rustc -O --edition 2021 reuse.rs && ./reuse trace.txt && ./reuse trace.txt 10
rustc -O --edition 2021 keep_or_fold.rs && ./keep_or_fold
(cd probes/observe && cargo run --release -- 3000)    # and probes/guard
```

The two cargo probes expect `AdaWorldAPI/xlog` at `8416bb6573921ed7b720ea11dc0c0221bf9e5456` beside this checkout.
Timings: 4 cores, Intel Xeon at 2.30 GHz, a shared container, run again for this handoff. The table builder's break-even
moved between 35 and 41 questions per rebuild between two runs. `reuse.rs` and `guard` were rewritten without tree maps
for this repository; their counts are identical to the ones first reported.
