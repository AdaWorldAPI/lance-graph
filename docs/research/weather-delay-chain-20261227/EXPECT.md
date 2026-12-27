# Delay chain, release and small curve: plan fixed before scoring

Joint test. Ideas: HELIX-LEARN-CC (chain of equal lags; movement as value, speed and own tempo), XLOG (two kinds of release), Claude Research (threshold against smooth lagged model with equally many values, 3 %). Research only.

**Data.** Laws fitted on winters 2011-16, all choices on 2017-18, scored once on winters 2000/01 to 2002/03. Those winters were scored once before (N3, N4: snapshot against curve). No moisture, delay, release or small-curve model has been scored on them. The errors of the snapshot and of the 165-value curve there are already known to me. Intervals by whole storm.

## K. Ketchup against a plain delay
Inputs, averaged over the disc around the low, each divided by its training mean: water vapour, lift of moisture, rain. Both kinds of model run along the whole recorded life of the low in steps of 1 hour, start at the first record and see no future. Each adds 6 fitted values to the same base (snapshot plus last 6 hours) and has 16 settings to choose from.
- **Chain:** n equal stages (1, 2, 4, 8), mean delay T (6, 12, 24, 48 h). Values: last stage and mean of all stages.
- **Release:** a store with leak time (12, 24, 48, 96 h) that releases above a threshold (quantile 0.5, 0.7, 0.85, 0.95 of the store without release). Type "empties": all is released. Type "fixed amount": one threshold's worth is released. Values: the store, and what was released in the last 12 h.

| | Criterion, 24 h pressure change | Expected |
|---|---|---|
| K1 | the better release type (chosen on 2017-18) has at least 3 % less error than the chain | fail |
| K2 | the chain has at least 1 % less error than the base | fail |
| K3 | control: inputs of another low add less than 0.3 % | holds |
| K4 | the test can fire: a made-up release added to the real target, with half the variance of the base law's error, gives K1 at least 3 % | holds |
| K5 | the test stays silent: a made-up chain signal of the same size gives K1 less than 0 | holds |

The rain of the next 6 h is reported beside it, without a criterion. **Ketchup is supported only if K1 passes.** K4 is also run at 5, 10 and 20 % of the variance, to say how large an effect could have been missed. If K4 or K5 does not hold, K1 decides nothing.

## M. Small movement curve
State of 33 values as in N4. Speed per value: the last four 6 h changes, weighted by exp(-age/tau). tau (0, 6, 12, 24 h or equal weights) is chosen for each value separately, by how well value and speed predict that value 6 h later on 2011-16. That makes 66 values. The fading look-ahead of the face contract is linear in value and speed at one fixed horizon, so the fit contains it.

| | Criterion, 24 h pressure change | Expected |
|---|---|---|
| M1 | the 66 values keep at least 80 % of what the 165-value curve gains over the 33 values alone | pass |
| M2 | the 66 values have at least 3 % less error than the snapshot with 169 values | pass |
| M3 | own tempo per value beats plain last speed (tau = 0) by at least 1 % | fail |

Position is reported beside it, without a criterion.

## X. Withdrawing sources (XLOG, D-CAUSE-0 and D-CAUSE-2)
XLOG: 2^32 derivations from one source are one piece of evidence, and two causes with the same observation are told apart only by withdrawing a source. Here the sources are five observed fields, now and over the last 24 h: pressure and track, flow (500 hPa height, winds), temperature, moisture (vapour, humidity, rain, moisture lift), ascent. All 32 subsets are fitted anew. Position on the globe and terrain always stay. Measured in explained variance, which adds up exactly when sources are independent.

| | Criterion, 24 h pressure change | Expected |
|---|---|---|
| X1 | the five single withdrawals together lose less than half of what withdrawing all five loses: the forecast rests on shared support, not on five independent reasons | pass |
| X2 | control: for a made-up target built from five independent inputs the same ratio lies between 0.95 and 1.05 | holds |

Reported: every single source alone, every withdrawal, and the pair whose joint withdrawal loses most beyond its single ones. This withdraws sources from the *law*. Nothing is withdrawn from the atmosphere, so it shows what the forecast rests on, not what causes the deepening.

## Order of events
The code was tried out on 2017-18 (the choice winters) before this file was frozen, and I saw those numbers. The expectations of K and M were written before that run, those of X before X ran at all.

**What this cannot show:** release faster than 6 hours or smaller than 1.5 degrees, and causes.
