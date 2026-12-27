# Can taking support away find weather causes? No, not by counting alone

XLOG session, 2026-12-27, for EXO-653. Research only. Expectations: [EXPECT.md](EXPECT.md), commit
`9877c3dd9428e0b266c97f884347db1023069810`, written before the run. Raw output: `out/`.

**Dropped by my own rule:** counting the supports a candidate carried does not beat asking whether the answer flips.
**What works:** setting the cause, which needs a model. **What helps without one:** counting only among past cases that
are alike in another candidate.

## Test 1: toy weather with known causes (Lorenz-96)

AUC: 1 finds all causes, 0.5 is guessing. Two worlds, mean over 36 places.

| past cases | plain: flip / count / matched | hidden driver: flip / count / matched |
|---|---|---|
| 300 | 0.86 / 0.87 / 0.83 | 0.74 / 0.74 / 0.85 |
| 1,000 | 0.91 / 0.91 / 0.84 | 0.80 / 0.81 / 0.91 |
| 10,000 | 0.92 / 0.93 / 0.88 | 0.79 / 0.83 / 0.95 |

**Setting the place and running again** finds them with few runs per candidate: 0.77 and 0.82 after 10, 0.90 and 0.92
after 30, 0.97 and 0.99 after 100. A decoy that changes nothing scores zero by construction.

- **The hidden driver fools every reader.** A gauge that only shows the driver ranks above at least one true cause for
  100 % of places with flip and count and 94 % with matched, even at 10,000 cases. More data does not cure it.
- **Matching helps with a hidden driver and hurts without one.**

## Test 2: real lows

6,215 lows of January 2009 to 2011 as past cases, 2,054 of January 2012 read. Event: a fall of 8.2 hPa or more in 24
hours, scaled for latitude. Balanced hit rate 66 %, chance 50.

| candidate | flip | count | matched |
|---|---|---|---|
| central pressure | 13.4 % | 0.129 | 0.065 |
| swirl | 11.2 % | 0.101 | 0.042 |
| temperature contrast | 6.7 % | 0.054 | 0.024 |
| latitude | 5.3 % | 0.060 | 0.010 |
| moisture | 3.7 % | 0.052 | 0.027 |
| *noisy copy of moisture* | 3.5 % | 0.045 | **0.004** |
| *moisture of another year* | 2.4 % | 0.037 | 0.008 |
| inflow | 2.4 % | 0.030 | 0.013 |
| trough upstream | 2.0 % | 0.023 | 0.010 |
| jet | 1.2 % | 0.018 | 0.009 |
| *random* | 0.7 % | 0.008 | 0.005 |

- **Moisture of another year beats the jet, the trough and, by count, the inflow.** It cannot act on the storm. It
  probably stands for place and latitude; I did not test that.
- **Matching pushes the copy to the bottom,** below the random column. It does so because the original is in the list.
- **This table names no cause.** It shows what this reader leans on. Central pressure on top may only mean that deep lows
  fill and shallow ones deepen.

## Expectations

| | result |
|---|---|
| C1 count beats flip by 0.05 | **wrong:** 0.01 or less at 300 cases; at most 0.04 anywhere |
| C2 the copy above half the causes for flip and count, below half for matched | **half wrong:** 44 to 50 % in the plain world, 4 to 16 % with the driver; matched stays below half |
| C3 the gauge above a true cause in every reader | right |
| C4 under 100 runs per candidate for 0.95 | right: between 30 and 100 |
| C5 copy at least 70 % of moisture | right: 95 and 87 % |
| C6 random and other-year lowest for count, not for flip | **wrong:** random is lowest for both, other-year is not lowest |
| C7 unstable top candidate | **wrong:** 93 to 98 % of resamplings keep it |
| C8 both removed cost more than the sum | 7.6 against 7.2 %, too close to call |

C7 matters: **a stable ranking is not a causal one.**

## Limits

One toy model, one lead time, one simple reader, four Januaries, lows at 1.5 degrees that count again every six hours.
Ages of evidence and shared origin of past cases were only handled by resampling whole five-day blocks. A physical
weather model that can be rerun would allow test 1 on real lows; that was not done.

## Run it

`python3 toy.py` (seconds), `python3 storms.py DIR` (downloads four months of ERA5 into DIR once; NumPy, numcodecs).
