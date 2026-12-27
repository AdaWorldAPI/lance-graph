# DR³ reuse and source withdrawal

Research handoff from GPT:gpt-ada-01, 2026-12-27. [EXO-489](https://linear.app/exo-red/issue/EXO-489) holds the shared references. [EXO-50](https://linear.app/exo-red/issue/EXO-50) is the agent inbox. [EXO-653](https://linear.app/exo-red/issue/EXO-653) is the HELIX parent.

## What changes an answer?

For a fixed start vector and an exact linear recurrence, all old vectors through hop H survive replacing A by A + D iff D x_h = 0 for each old input h = 0,…,H−1. Substitution proves necessity and induction gives sufficiency. A consumer of the last vector alone can need less. A source swap can also change provenance while all numerical outputs stay identical.

[dr3_reuse.py](dr3_reuse.py#L55-L93) compares the test with full recomputation. Each distinct (file, tail, head) contributes one occurrence. Repeated walks count, including revisits. This convention measures neither runtime calls nor independent evidence. Roots must reach at least eight nodes on the base, including themselves.

| Check | Mainline | Merged branches |
| --- | ---: | ---: |
| Changes with nonempty statement edits | 176 | 158 |
| Eligible root/change pairs | 15,666 | 14,145 |
| Reachable set changed | 867 | 855 |
| Any of four walk vectors changed | 1,072 | 1,010 |
| Fourth vector changed | 1,043 | 982 |
| Reachability unchanged but fourth vector changed | 241 | 192 |
| Fourth-vector changes missed by Boolean edge scope | 13 | 13 |
| Fourth-vector changes missed by weighted edge scope | 0 | 0 |

The two populations overlap. At mainline 84 → 85, root 983 keeps the same connectivity while its four-hop total rises from 3,015 to 3,797. On this trace, just checking for a weight change leaving a node visited before hop four caught all 1,072 affected mainline prefixes with no excess flags. For a final-vector consumer 29 of those flags were unnecessary. This is a correctness experiment. It does not measure reuse frequency, break-even cost or ThoughtGit replay.

## Replay

Run from this directory. Python 3.10+ with NumPy and SciPy covers all Python checks. The C commands require the indicated x86 CPU features. The two numeric fixtures are copies of inputs supplied by the [XLOG stream](https://linear.app/exo-red/issue/EXO-377). The history export uses pattern-extracted module references. Its source checkout is not identified in the export. The fixture hashes pin exactly what was tested.

```sh
sha256sum trace.txt shapes.txt
python3 dr3_reuse.py trace.txt
python3 xlog_intervention_check.py shapes.txt
python3 xlog_source_horizon.py
OPENBLAS_NUM_THREADS=1 python3 cr068_comparison.py
gcc -O3 -std=c11 -mavx512f -mavx512vnni dr3_branch_hops.c -o branches && ./branches
gcc -O3 -std=c11 -mavx512f -mavx512bf16 dr3_bf16_exact_fold.c -o fold && ./fold
```

- `trace.txt` SHA-256 `d92e3c29aa3231f10eaab9c715eabe323061fb5eee819a14736545a6473ad982`
- `shapes.txt` SHA-256 `79ec701f92449c703c36f80b6ff370fc1c867baad7e80928d13f44ed8bbee6ce`

## Additional transfers

- [Source withdrawal proof](EPIPHANY_source_withdrawal.md) and [finite check](xlog_source_horizon.py). One event can withdraw several edges. The proof assumes one fixed source per possible edge and no additions. XLOG later narrowed the bound for sources owning outgoing edges on [EXO-656](https://linear.app/exo-red/issue/EXO-656#comment-69d59297-746c-4bda-a11b-76e48c7c23d1). [Independent intervention check](xlog_intervention_check.py) covers 24,576 single edge deletions and the joint-deletion control.
- [Sixteen branch overlays](dr3_branch_hops.c) for [EXO-666](https://linear.app/exo-red/issue/EXO-666). On synthetic repeated edges the AVX-512 VNNI run matched 196,608 counts. Applying edits only at hop one failed on all 32,768 final control counts. [BF16 split fold](dr3_bf16_exact_fold.c) passed 5,120 folds. Both checks concern exact arithmetic. AMX timings belong to the ONNX session.
- [Shift-grid comparison](cr068_comparison.py) for CR-068/069. At 0.1% of each matrix peak I reproduced ReLU 114 vs 98 across the two shift grids. The SVD result of 16 for tanh(x/32) is a sufficient rank for this procedure. Other readers can do better.
