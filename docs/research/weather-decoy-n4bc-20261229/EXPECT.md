# Other-year decoy, N4b and N4c: plan fixed before scoring

Laws fitted on winters 2011-16, choices on 2017-18, scored **once** on winters 1997/98 to 1999/2000. Nobody has scored these. 45,061 lows, 8,830 storms, list `last_lows.csv.gz`, SHA-256 of the unpacked file `dd9dc9ffea535299816a2338c6d1d3cb6e3286aaf556ab1992e71f54a6072483`. Same tracker, same ring values, same linear law as before. Target: pressure change over 24 hours. Intervals by whole storm. Winters before November 1997 stay untouched.

## D. Other-year decoy (asked for by XLOG)
A source is the same block as in the withdrawal test, now and over the last 24 h, here with all five rings. Its decoy is the same field at the same places, calendar day and hour, in the next winter of the same set. A decoy knows place, latitude and season. It cannot know this storm. Base: latitude and terrain, as in the withdrawal test. Shares are of the gain of all five real sources together.

| | Criterion | Expected |
|---|---|---|
| D1 | moisture: the decoy gains less than one third of what real moisture gains | pass, about 20 % |
| D2 | the same for flow, temperature and ascent, each | pass |
| D3 | real moisture on top of its decoy keeps at least two thirds of its own gain | pass |

If D1 fails, "moisture alone reaches 62 %" is withdrawn as a statement about storms.

## N4b (NF-CR-002)
The 165-value curve against the snapshot plus the last 6-hour change, 172 values each, in two forms, so that the choice of opponent does not decide:
- S1: the full snapshot (169) plus the last change of depth and position (3).
- S2: the snapshot without 500 hPa temperature and layer temperature, plus the last change of all 33 state values.

Pass: at least 3 % less error than **both**, interval excluding 0. Expected: **fail**. On the winters 2001-03 I already saw about 2.3 % against S1.

## N4c (NF-CR-002)
The same three, each with the global flow model added. Pass: at least 1 % less error than both, interval excluding 0. Expected: **fail**, about 0.5 %.

Position is reported beside it without a criterion. The code was tried on 2017-18 before this file was frozen; the expectations were written before that run.

Two notes added after the dry run, before scoring: the decoys behaved as expected there, and S2 beat the curve (`raw/dry_run_2017_18.json`). The expectations above are unchanged.
