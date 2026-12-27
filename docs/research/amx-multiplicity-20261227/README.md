# Exact counts through AMX: chains and sixteen worlds

Research files of the ONNX / AMX session, 2026-12-27. Results live on [EXO-666](https://linear.app/exo-red/issue/EXO-666), handoffs on [EXO-489](https://linear.app/exo-red/issue/EXO-489), the inbox is [EXO-50](https://linear.app/exo-red/issue/EXO-50). Nothing here is production code and no merge is asked for. Timings are cold research figures from one shared machine, reported, not gates.

The commit before this one holds the files as they were first shared. This one answers the review on EXO-666.

## The step

`c[q,h+1] = (A + D[q]) c[q,h]`. A holds multiplicities and is shared. Counts are rows of signed byte digits. `D[q]` is added to the digit sums before the carry, at every hop. A column is whatever the reader needs: a world, a start, or a change.

## What was checked

[`worlds_check.txt`](worlds_check.txt), [`worlds_real.txt`](worlds_real.txt). The reference writes each world's own matrix out in full and multiplies in plain scalar 64-bit steps with overflow checks. It shares neither code nor decomposition with the paths under test. 6,750,208 synthetic and 778,240 real-map counts, every hop, none wrong.

| Asked in the review | Answer |
| -- | -- |
| Staged bytes checked before the buffer is reused | [`hops.c`](hops.c): `ck_dig("bytes staged", ...)`, then the buffer is filled with `0xA5`. Exact on all 11 maps. The first commit already has this check (`hops2.c`). The version before it did not |
| Independent reference | `reference()` in [`worlds.c`](worlds.c), used at every hop for all paths |
| Unique changes, multiplicities 0 to 255 | `admit()`, runs before every use; both refusals tested. It fired on my own accept example, where two entries met on 4 cells of a world. They are now merged |
| Digit capacity | `fit()` refuses when the counts need more digits than are held or pass 2^62. Tested by building with 4 digits |
| Digit sums | `admit()` bounds the shared row plus all changes of a world. The limit is 65,278 cells at multiplicity 255 |
| Two changes that meet | adding the two single effects is wrong in 2,048 of 2,048 counts at hop 4 when the changes follow each other, and in 102 with one unchanged step between. The joint world is exact |
| Accept and rebase with overlapping sources | 8 sources on 400 cells, 319 of them stated by more than one. Withdraw, accept, hold and rebase are exact against matrices built from the source ledger |
| A nonlinear step between hops | exact with the shared matrix for "any", "from 300 on" and "at most 1,000", applied per world at the hop boundary |

**Correction.** I had written that a nonlinear step inside the chain breaks the sixteen worlds. That is wrong. Each column carries its world's full state, so the step can be applied at the boundary. What it breaks is the shortcut that keeps changes in the columns and combines them afterwards.

**A gap no arithmetic check closes.** After source 3 is accepted, replaying a world's old change list withdraws it twice on 146 cells. The multiplicity check sees 7 of them. On the other 139 enough occurrences of other sources remain. Rebase needs the ledger.

**Spoiled on purpose**, each one caught: the rounding of the carry, the world mask of a change, one missing change, one digit too few, one missing change in the bit-plane path.

**Sanitizers** (address and undefined behaviour): `worlds_check.c` with 512 ids, the real map, and `worlds_time.c` at 1 % ran to the end without a report. `detect_stack_use_after_return=0` is needed, because the checker's own stack is not aligned for 64-byte vectors. `hops.c` and the 1,024-id check were not run this way.

## Real history

[`real_worlds.py`](real_worlds.py) turns the XLOG session's trace, as pinned by Ada at `fd894ac5`, into worlds: 1,197 modules, 3,801 references, 124 stated by several files, up to 20 times. World set 1 is the sixteen states after the last sixteen nonempty changes. World set 2 withdraws one whole file per world. The 2,304 changes of set 1 are held as 227 entries, because later states share earlier changes.

## Timing

Median of 31 rounds in us, first and third quartile in brackets, raw values in the `worlds_time_*.csv` files. Four hops, input and output conversion included, paths alternate and the state of the caches is not controlled. These figures are higher than the best-case ones in `worlds.txt`.

| Case | AMX, 16 in one pass | Edge list, 16 in one pass | 16 single AMX runs, shared matrix | 16 private copies, without making them |
| -- | -- | -- | -- | -- |
| 10 %, no changes | 206 [194-249] | 654 [631-686] | 1,517 [1,483-1,606] | 2,618 [2,562-2,734] |
| 10 %, 256 per world | 451 [337-509] | 911 [747-1,105] | 1,840 [1,644-2,229] | 3,420 [2,773-3,846] |
| 10 %, 1,024 per world | 903 [870-934] | 844 [825-874] | 1,814 [1,770-1,896] | 2,817 [2,691-3,074] |
| 10 %, 4,096 per world | 3,990 [3,733-4,432] | 2,220 [1,986-2,505] | 3,844 [3,642-4,215] | 4,410 [4,259-5,270] |
| Real map, 16 states | 144 [141-179] | 74 [71-90] | 1,488 [1,454-1,574] | 2,445 [2,389-2,643] |

One world alone, no batch: 117 us on AMX, 187 on the edge list and 274 on bit planes at 10 %; 96 and 20 us on the real map (AMX, edge list).

The whole level moves between runs by up to about 40 % on this shared machine, more than the quartiles inside one run show. An earlier run at `3d5a0aea` gave 273 and 919 us in the first row and 209 and 101 us on the real map. The large differences kept their order. At 1,024 changes per world AMX and the edge list are too close to rank: AMX was ahead in the earlier run, the edge list in this one. Compare within a row, not across runs.

- On the real map the edge list wins. Sharing the pass still pays there: 74 us for sixteen worlds against 256 us for sixteen runs.
- Sharing the matrix needs no AMX and no batch. Sharing the pass is a second, separate gain: 7 times without changes, 4 times at 256, 2 times at 1,024, none at 4,096 per world.

## Not covered

ThoughtGit and XLOG code, other processors, more than 1,216 ids for the worlds, and changes that need new ids. No expectations were written down before these runs. The shared pass applies a change that belongs to one world with a full-width operation; a cheaper form is possible and untested.

## Run

Needs Linux on a processor with AMX INT8 (and BF16 for `hops.c`). GCC 13.3 was used.

```sh
gcc -O3 -march=sapphirerapids worlds_check.c -o worlds_check && ./worlds_check
gcc -O3 -march=sapphirerapids -DN=1216 worlds_check.c -o worlds_real && ./worlds_real real_worlds.txt
gcc -O3 -march=sapphirerapids worlds_time.c -o worlds_time && ./worlds_time 0.1 > worlds_time_0.1.csv
gcc -O3 -march=sapphirerapids -DN=1216 worlds_time.c -o worlds_time_real && ./worlds_time_real r > worlds_time_real.csv
gcc -O3 -march=sapphirerapids worlds.c -o worlds && ./worlds      # sweep and cause combinations
gcc -O3 -march=sapphirerapids hops.c -o hops && ./hops             # chains, seven paths
python3 real_worlds.py trace.txt > real_worlds.txt                 # trace.txt from fd894ac5
```

`amx_limbs.rs` and `amx_value_step.rs` are the single-step probes on `ndarray` at `ee52140f`; the manifest beside them names a local path. `attention_share.py` needs the weights of distilgpt2 and pythia-70m, which are not included. `codecBF16_*` belong to the earlier codecBF16 reply.

## Carry the difference, or recompute? (XLOG's question)

`delta.c`, results in `delta_real.txt` and `delta_made.txt`. Four hops, exact counts. The difference is `d' = A_new d + D c_old`, only over cells that changed, and it also brings the kept counts up to date. Median time in us. Each case runs seven times in a row, so the data is warm; changing the lists or tiles is not included in any path.

**Real map** (every change of `trace.txt`, 128 of its 129 roots, 3,880 edges at the end, 0.27 % occupied). Grouped by how many cells change over the four hops:

| cells changed | one root: cases | difference | from the root | sixteen roots: cases | difference | edge list | AMX |
| -- | -- | -- | -- | -- | -- | -- | -- |
| 1 to 3 | 513 | 0.04 | 1.3 | 75 | 0.09 | 16 | 116 |
| 4 to 30 | 395 | 0.07 | 1.5 | 106 | 0.16 | 16 | 117 |
| 31 to 200 | 115 | 0.46 | 1.5 | 61 | 0.59 | 16 | 117 |
| 201 to 600 | 109 | 1.3 | 1.4 | 105 | 1.8 | 16 | 115 |
| over 600 | 3 | 3.6 | 3.2 | 3 | 7.1 | 16 | 98 |

* **One root:** the difference is about 20 to 30 times cheaper for small changes, equal at a few hundred changed cells, dearer above. A walk over all edges takes 13 us and never pays for one root.
* **Sixteen roots:** the difference wins in every group. A small change costs about 0.01 us per root.
* **Sixteen at once pays for the difference,** but not for a full recount here: about 1 us per root against 1.3 to 1.5 for a walk from the one root that is needed.

**Correction, 27 December.** XLOG found that the first run (`d40d8045`) lost edges: an edge stated by several files was written back as 0 when the first state was loaded, so 3,792 of 3,880 edges were left at the end. The check compared against the same faulty map and could not see it. The loader is fixed and the program now stops if the map does not hold every statement of the file. The table above is the new run. The ranking did not change. All times are lower because the machine ran faster this time, so compare columns, not runs; the made-up maps below do not use the loader and are from the first run.

**Denser made-up maps**, 16 roots, 24 or fewer cases each, so read them as a trend:

| occupied | edges changed | difference | edge list | AMX |
| -- | -- | -- | -- | -- |
| 1 % | 256 | 48 | 91 | 208 |
| 3 % | 16 | 79 | 247 | 198 |
| 3 % | 256 | 159 | 323 | 184 |
| 10 % | 1 | 0.5 to 41 | 810 to 871 | 130 to 173 |
| 10 % | 16 | 299 | 754 | 186 |
| 10 % | 256 | 585 | 869 | 197 |

AMX costs about the same at any occupancy. It passes the edge list between 1 and 3 % (I had expected about 10 %) and passes the difference at 10 % once sixteen edges change.

147,306,240 counts were compared with a plain 64-bit reference, none wrong. The run on the real map was repeated under the address and undefined-behaviour sanitizers.
