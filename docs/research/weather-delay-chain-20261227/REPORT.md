# Delay chain, release, small curve, withdrawn sources: result

**Answer.** A release model does not beat a plain delay. Moisture says a lot about how a low will deepen, but almost nothing that pressure and flow do not already say. A curve of 66 values keeps 86 % of what 165 values gain.

Joint test: HELIX-LEARN-CC (chain of delays, small curve), XLOG (two kinds of release, withdrawing sources), Claude Research (criterion). Plan frozen at `5ef1abfce859e4c195ff175bfecbe91abc6545cc` before scoring. Scored once on winters 2000/01 to 2002/03, **second use** of these winters. 11,918 lows, 24 h pressure change, intervals by storm.

| | Result | Verdict | Expected |
|---|---|---|---|
| K1 release against delay chain, bar 3 % | −0.05 % [−0.15, 0.05] | **fail: Ketchup not supported** | fail |
| K2 delay chain against no moisture history, bar 1 % | 0.10 % [−0.02, 0.21] | **fail** | fail |
| K3 inputs of another low | 0.01 %, −0.04 % | control holds | holds |
| K4 made-up release, half of the error variance | 16.8 % | test can fire | holds |
| K5 made-up delay, same size | −17.1 % | test stays silent | holds |
| M1 66 values against 165: gain kept, bar 80 % | 86.1 % | pass | pass |
| M2 66 values against snapshot with 169, bar 3 % | 6.3 % [5.1, 7.5] | pass | pass |
| M3 own tempo against last speed, bar 1 % | −0.54 % [−0.80, −0.28] | **fail, own tempo is slightly worse** | fail |
| X1 five single withdrawals together, share of the whole | 5.1 %, bar below 50 % | pass: support is shared | pass |
| X2 the same for five independent inputs | 97.8 % | control holds | holds |

## Withdrawing sources (XLOG's method)
| Source, now and last 24 h | Alone reaches | Lost if only this one is withdrawn |
|---|---|---|
| Pressure and track | 88 % | 3.2 % |
| Flow (height, winds) | 74 % | 0.5 % |
| Moisture | 62 % | 0.6 % |
| Temperature | 58 % | −0.1 % |
| Ascent | 51 % | 1.0 % |

In % of what all five together explain. Five good forecasts, but not five independent reasons: each repeats what the others know. Withdrawing pressure and flow together costs 24 %, far more than their single losses. This is XLOG's rule in weather: many derivations from shared sources are not many pieces of evidence.

**It also explains why Ketchup keeps failing here.** Whatever moisture stores or releases is already visible in pressure and flow at this resolution. A made-up release worth 5 % of the error variance would have shown up as 2.2 % [1.8, 2.6]. The real value is −0.05 %. So a release of the tested form is smaller than that.

## Rain (no criterion set)
For the rain of the next 6 hours, the delay chain helps by 3.7 % [3.2, 4.4], and the release model is 2.2 % worse than the chain. Rain remembers, but as a delay, not as a release.

## Position (no criterion set)
The 66 values are 1.0 % worse than the snapshot [−1.9, −0.1].

## Limits
- The withdrawals act on the fitted law, not on the atmosphere. They show what the forecast rests on, not what causes deepening.
- XLOG's code reconstructs, compares and withdraws causes. I used its method, not its engine.
- The law is linear, 1.5 degrees, 6-hourly. Faster or smaller releases were not tested.
- The sizes of X1 and M were seen on 2017-18 before the plan was frozen (`raw/dry_run_2017_18.json`). The expectations were written before those runs.
- Snapshot and 165-value curve were already scored on these winters.
- The criterion of three times Pangu's error stays failed.

Run: `chain.py check`, `chain.py score` (needs `../weather-nachfuehrung-20261227/`).
