# Nachführung: follow the low, then learn its evolution. Frozen before any result

Owner of this part: weather session (EXO-654). Thread: EXO-653, scientific channel EXO-656.

**Data.** ERA5 at 1.5°, 6-hourly, November to February. Fit winters 2011–16, choice 2017–18, score 2019–21 (seen before) and **2004–07 (never scored, never looked at)**.
Every criterion must hold on both score sets. A result on 2019–21 alone counts as exploration.
**Lows.** Central minima 30°–70° latitude, both hemispheres (south mirrored), depth ≥ 5 hPa, followed for at least 24 h unless stated. Tracking as before (nearest mutual minimum within 700 km in 6 h).
**Intervals.** 95 %, bootstrap over 5-day blocks. **Laws.** Ridge regression, penalty chosen on 2017–18. Same candidate penalties for all arms.
**Leakage.** Observed future positions are used only where marked *retrospective*. Forecast arms see nothing after the start time.
**Budget.** One pass over the data, no tuning on the score sets. If a criterion fails, no replacement criterion is added for it.

## A. Movement curves against snapshots (forecast, 24 h)
Arms. A: rings around the nearest fixed block centre, one time. B: rings around the low, one time. B': B plus the last 6 h change and motion (the law used so far). C: B' plus the states 6, 12, 18 and 24 h ago, taken around the low's own past positions. D0: B' plus the global flow model. D: C plus the global flow model.
- A1 following the low: B beats A by ≥ 3 % on pressure change and on displacement. Expect pass.
- A2 the longer curve: C beats B' by ≥ 1 % on both. Expect fail on pressure, pass on displacement.
- A3 order in time: C beats C with the four past states shuffled per low by ≥ 1 % on both. Expect fail.
- A4 with the flow model: D beats D0 by ≥ 1 % on both. Expect fail.
- A5 past states of another low gain < 0.2 %. Control.

## B. Observer motion against intrinsic change (reconstruction, 6 h)
Disc of 1,300 km, fields: pressure, 500 hPa height, 850 hPa temperature, water vapour, ascent, rain.
- B1 *retrospective*: moving the disc with the low removes ≥ 50 % of the mean squared 6 h change of pressure. Expect pass.
- B2 causal: moving it by the previous 6 h motion removes ≥ 30 %. Expect pass.
- B3 moving it by another low's displacement removes nothing. Control.
- B4 a linear law for the disc after following removes ≥ 20 % of what is left in pressure. Expect pass.
- B5 the same law in the frame turned to the direction of travel beats the compass frame by ≥ 1 %. Expect fail.

## C. Unwucht: does the centre wobble?
Three centres: pressure minimum, centroid of cyclonic vorticity at 850 hPa, centroid of the pressure deficit (both within 600 km).
Artefact control: a round low moved along smoothed observed tracks, sampled on the same grid, found by the same code.
- C1 the wobble of the minimum (second difference of the track) is ≥ 2 times the artefact. Expect pass.
- C2 the offset minimum minus vorticity centroid lowers the 24 h displacement error by ≥ 1 % beyond B'. Expect fail.
- C3 the offset turns steadily: mean resultant length of its 6 h turns ≥ 0.2 above shuffled pairs, with a mean turn whose interval excludes 0. Unsure.

## D. Rotating patterns against rotating air
Angular modes m = 1, 2, 3 of pressure, ascent, rain and water vapour, rings 500 and 750 km; turn of the phase in 6 h; tangential wind at 850 hPa for the turn of the air.
- D1 the patterns turn at less than half the rate of the air in every field and mode. Expect pass.
- D2 modes m = 3 of pressure are coherent from one state to the next (resultant length ≥ 0.3 above shuffled pairs). Expect pass.

## E. Ketchup: accumulation and delayed release
- E1 water vapour around the low leads rain: the lagged correlation at +6 h or later exceeds the simultaneous one by ≥ 0.02 (within lows, life-cycle mean removed). Expect fail.
- E2 threshold: hinges at the 50, 75 and 90 % points of vapour, lift, their product and the 24 h store (lift minus rain) beat a full quadratic of the same variables by ≥ 1 %, for 24 h pressure change and for rain in the next 6 h. Expect fail.
- E3 memory: the past 24 h of vapour, humidity, lift and rain alone add ≥ 1 % on pressure beyond B'. Expect fail.
- E4 relaxation: what a 6 h law leaves of the pressure change is anticorrelated (≤ −0.10) at some lag between 6 and 24 h. Grid noise of the minimum itself produces a negative value at 6 h; so 12 to 24 h decide. Expect fail.
- E5 hysteresis: at equal depth, rain is ≥ 1.3 times as strong while deepening as while filling. Expect pass. This alone is no evidence for delayed release.
The Ketchup hypothesis counts as supported only if E1 or E3 holds **and** E2 or E4 holds.

## F. Transfer and membership
- F1 C fitted on the northern hemisphere keeps ≥ 80 % of its error reduction on the southern, and the reverse. Expect pass.
- F2 the same between Atlantic and Pacific (north). Expect pass.
- F3 all lows, also those that vanish: share that vanish or merge within 24 h is reported; C predicts vanishing better than B' by ≥ 0.01 in AUC. Expect fail.

## G. Number format, for the codec owner
Values on the rings rounded before the laws are applied (fitted on exact values).
- G1 BF16 of the absolute values raises the 24 h pressure error of C by ≥ 5 %. Expect pass.
- G2 BF16 of the difference to the ring average, with the average kept in FP32, raises it by ≤ 0.2 %. Expect pass.
- G3 relative error of the weak mode m = 3 of pressure: reported for both.

## Verdicts are kept apart
Exactness, reconstruction (B), transfer (F), prediction (A, C2, E2, E3). A pass in one does not repair a fail in another. **The failed forecasting criterion (three times Pangu's error) stands and is not tested here.** The heating falsifier stays separate; winters before 2003/04 are left untouched for it.
Nothing here can show a cause. Timing and coupling are observations.
