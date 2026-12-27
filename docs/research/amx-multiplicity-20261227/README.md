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

## Real history

[`real_worlds.py`](real_worlds.py) turns the XLOG session's trace, as pinned by Ada at `fd894ac5`, into worlds: 1,197 modules, 3,801 references, 124 stated by several files, up to 20 times. World set 1 is the sixteen states after the last sixteen nonempty changes. World set 2 withdraws one whole file per world. The 2,304 changes of set 1 are held as 227 entries, because later states share earlier changes.

## Timing

Median of 31 rounds in us, first and third quartile in brackets, raw values in the `worlds_time_*.csv` files. Four hops, input and output conversion included, paths alternate, so each starts with cold caches. That is why these figures are higher than the best-case ones in `worlds.txt`.

| Case | AMX, 16 in one pass | Edge list, 16 in one pass | 16 single AMX runs, shared matrix | 16 private copies, without making them |
| -- | -- | -- | -- | -- |
| 10 %, no changes | 273 [243-299] | 919 [905-941] | 1,971 [1,702-2,198] | 3,495 [3,171-3,615] |
| 10 %, 256 per world | 519 [481-556] | 1,101 [971-1,174] | 2,266 [2,202-2,363] | 3,686 [3,589-3,806] |
| 10 %, 1,024 per world | 1,263 [1,139-1,340] | 1,439 [1,224-1,616] | 2,428 [2,363-2,546] | 3,648 [3,494-3,760] |
| 10 %, 4,096 per world | 2,743 [2,595-2,927] | 1,428 [1,285-1,624] | 2,746 [2,228-2,866] | 3,312 [3,079-3,586] |
| Real map, 16 states | 209 [165-230] | 101 [86-117] | 1,631 [1,586-2,189] | 2,978 [2,726-3,806] |

One world alone, no batch: 153 us on AMX, 304 on the edge list and 381 on bit planes at 10 %; 120 and 23 us on the real map (AMX, edge list).

- On the real map the edge list wins. Sharing the pass still pays there: 101 us for sixteen worlds against 349 us for sixteen runs.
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
