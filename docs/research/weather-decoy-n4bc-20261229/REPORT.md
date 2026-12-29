# Other-year decoy, N4b and N4c: result

**Answer.** The five sources speak about this storm, not about place or season. But the movement curve is not worth more than the last speed: a snapshot plus the last 6-hour change of all state values does better, with and without the global flow model.

Plan frozen at `7c5e44714e6ecd9d1d64e600e5d502852791f4b0` before scoring. Scored once on winters 1997/98 to 1999/2000, never scored before. Pressure change over 24 h, intervals by storm.

## D. Other-year decoy (11,394 lows)
| Source | Real, alone | Same place and day, next winter | Decoy / real |
|---|---|---|---|
| Flow | 87 % | 7.1 % | 8 % [5, 12] |
| Pressure rings | 83 % | 3.3 % | 4 % [1, 6] |
| Temperature | 60 % | 4.6 % | 8 % [3, 12] |
| Moisture | 57 % | 6.0 % | 10 % [5, 16] |
| Ascent | 49 % | −0.4 % | −1 % [−3, 2] |

In % of what all five real sources gain together. All five decoys together reach 9 %.

| | Verdict | Expected |
|---|---|---|
| D1 moisture decoy below one third of real moisture | **pass** (10 %) | pass, about 20 % |
| D2 the same for flow, temperature, ascent | **pass** | pass |
| D3 real moisture on top of its decoy keeps two thirds | **pass** (89 %) | pass |

The earlier 62 % (other winters, fewer ring values) therefore stands as a statement about storms. It is still no statement about causes: a decoy from another year removes place and season, not a common driver such as the jet.

## N4b and N4c (11,420 and 11,321 lows)
| Curve (165 values) against | Pressure | Position |
|---|---|---|
| S1: snapshot plus last change of depth and track (172) | 1.8 % better [0.7, 2.9] | 1.0 % worse |
| S2: snapshot plus last change of all state values (172) | **1.8 % worse** [0.9, 2.7] | 3.9 % worse |
| S1, both with the flow model | 0.05 % [−0.9, 1.0] | 1.0 % worse |
| S2, both with the flow model | **1.0 % worse** [0.2, 1.8] | 2.8 % worse |

**N4b fails** (bar 3 % against both). **N4c fails** (bar 1 % against both). Expected: both fail. Not expected: S2 is better than the curve everywhere.

Errors in hPa: no change 9.38; S1 5.71, curve 5.61, S2 5.51; with flow model 4.59, 4.58, 4.54.

## What changes in my earlier account
- N4 stays passed as frozen, but its headline "recent history pays more than a finer picture of the moment" is too broad. What pays is **how fast everything is changing now**. States older than 6 hours are worth less than the finer picture they replace at equal size.
- It agrees with HELIX-LEARN-CC's contract (value and speed) and with the earlier result that an own tempo per value does not help.

## Limits
- Linear law, 1.5 degrees, 6-hourly. "Speed" is a 6-hour difference.
- Equal number of values, not equal information per value.
- The decoy uses one other winter per case.
- The criterion of three times Pangu's error stays failed.

Run: fetch the winters with `../weather-resident-20261227/scripts/fetch_era5_2008_2010.py` (years 1998-2000, folder `upper5`), then `prepare.py`, `flow48.py`, `test.py check`, `test.py score`.
