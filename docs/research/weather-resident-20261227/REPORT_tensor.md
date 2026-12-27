# Second moments about any centre: Ada's three tensors, tested

**Result.** The algebra holds exactly. The forecast does not use it: one number per block, the summed wind energy, gains as much as all sixteen.

Notation: X unit position of a cell, V wind as a 3-D vector, W = X × V, a area.
S = Σ a V Vᵀ, M = Σ a W Wᵀ, C = Σ a sym(V Wᵀ). For any centre c, cᵀSc, cᵀMc and cᵀCc are the sums of radial², tangential² and minus radial × tangential wind, each weighted by sin² of the distance.
Expectations were written before the run (`expect/CRITERIA_TENSOR.md`).

| Test | Result | Verdict | Expected |
|---|---|---|---|
| T1 Exact for the centres of real lows, from fixed 3 × 3 blocks | 101,310 rings around 6,774 lows, largest relative error 2·10⁻¹³ (FP64) | pass | pass |
| T2 Stored size | 16 independent numbers, not 18, because trace S = trace M and trace C = 0 | pass | pass |
| T3 Storm motion added (rigid turn of the sphere) | closes at 71 numbers; S, M, C alone do not suffice | pass | pass |
| T3 Unit bearings instead of distance weights | two more numbers for every new centre: 161 for 80, 321 for 160 | does not close | as expected |
| T4 Lowers the 24-hour pressure error by 1 % beyond the averages | 0.7 / 0.5 % | **fail** | I expected a pass |
| T5 Beats the averages plus energy alone by 0.5 % | 0.0 / 0.0 % | **fail** | fail |
| T6 3 × 3 blocks keep 80 % of that gain | 88 / 108 %, of a gain that is itself too small | pass | I expected a fail |

Pairs are winters 2019–21 / 2008–10. The second set has been scored several times and is no longer fresh.

## What this means

- **Deepening reads how much wind energy surrounds the low, not how it is split between inward and around.** This agrees with the earlier result that most of the second-moment gain survives scrambled bearings.
- **For position** the picture is the same: tensors add 0.3 / 0.5 % to the averages, energy alone 0.4 / 0.5 %.
- **Size.** Values that change with the wind, per block and height: 6 for the averages, 16 for the tensors. A 3 × 3 block holds only 18 wind values. On this 1.5° grid the full state is larger than the cells. It pays only above 11 cells per block, for example on 0.25° data. Averages plus energy need 7.
- **Precision.** Near the centre and near its antipode the readout is a small difference of large terms. FP32 then has errors up to 2·10⁻⁴ relative, against 2·10⁻⁷ at 90°. At the pole nothing is lost in this test.
- **Still separate:** the membership of a moving ring, and normalised bearings.

## Limits

Only linear readers were tested, only the gain at 24 hours, only winter, only ERA5 at 1.5°. No running-time comparison was made. A consumer other than these two may need the tensors.

## Unchanged

The forecasting criterion failed (2.59 against 0.42 hPa, limit three times) and stays failed. The heating falsifier is not run yet: heating computed from the initial state only, at least 3 % on winters not used so far, and nothing from the same heating placed around another low. The rain that fell later was a diagnostic with leaked knowledge, not evidence of a cause.
