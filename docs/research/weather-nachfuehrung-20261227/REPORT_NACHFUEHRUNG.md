# Nachführung: weather part

**Answer.** Following the low pays, and its recent history pays more than a finer picture of the moment. With equal data the movement curve lowers the 24-hour pressure error by 8.5 % on sealed winters. But a global flow model already contains most of that: on top of it the curve adds 0.7 %, not distinguishable from zero. The Ketchup effect is not supported.

Two protocols, judged separately: NF-CR-001 (Claude Research, verdict there) and NACHF-001 (mine, frozen at `392a4575`). Pairs of numbers are winters 2019–21 / 2004–07 unless stated. The second set had never been scored before.

## NF-CR-001: sealed winters 2000/01 to 2002/03, scored once
Plan and list committed before scoring at `bae78599`. 11,918 lows, intervals by whole storm.

| Test | Result | Verdict | Expected |
|---|---|---|---|
| N4 curve (165 values) against snapshot (169 values), 24 h pressure change | 5.51 against 6.03 hPa: **8.5 % [7.2, 9.7]** less error, bar 3 % | **pass** | pass, 3 to 6 % |
| The same, displacement | −0.3 % [−1.3, 0.6] | no gain | not stated |
| Control: past in shuffled order | the right order has 5.8 % (pressure) and 1.7 % (position) less error | order matters | ≥ 1 % |
| Control: directions turned | the right directions have 2.9 % and 3.8 % less error | frame matters | |
| N3 fitted elsewhere, not refitted | keeps 86 to 108 % (pressure), 88 to 95 % (position), bar 80 % | **pass** | pass |
| N4t causal track | only past positions were used, nothing to compare | not applicable | |
| N2, N6 | not run | open | |

Bytes: 660 and 676 per low in FP32. Both laws are one linear read. The snapshot holds no tendency; the last 6 hours alone already gave 5.5 / 5.8 % in NACHF-001, so much of the gain is the recent trend. 42.9 % of lows are gone after 24 h and are not in these errors.

## NACHF-001

| | Result | Verdict | Expected |
|---|---|---|---|
| A1 rings on the low against a fixed block | 8.4 / 7.4 % pressure, 14.9 / 14.7 % position | pass | pass |
| A2 24 h of past beyond the last 6 h (five times the data) | 5.2 / 5.4 %, 4.3 / 4.4 % | pass | half |
| A3 right against shuffled order | 3.3 / 3.3 %, 2.1 / 2.0 % | pass | **fail** |
| A4 the past on top of the flow model | pressure 0.6 / 0.7 %, interval includes 0; position 1.7 / 1.1 % | **fail** | fail |
| A5 past of another low | −0.9 / −0.8 % | control holds | |
| B1 moving the disc removes ≥ 50 % of the 6 h pressure change | 22 / 20 % | **fail** | pass |
| B2 the same with the previous motion, ≥ 30 % | 19 / 16 % | **fail** | pass |
| B3 another low's motion removes nothing | pressure −42 / −45 %; ascent and rain +1 to +5 % | mostly holds | |
| B4 a linear law removes ≥ 20 % of the rest | 25 / 24 % | pass | pass |
| B5 travel frame against compass, ≥ 1 % | 1.0 / 1.2 % | pass, at the bar | fail |
| C1 wobble of the minimum ≥ 2 × grid artefact | 172 / 169 km against 0.2 km | pass, **weak control** | pass |
| C2 offset helps the 24 h position ≥ 1 % | 0.2 / 0.1 % | **fail** | fail |
| C3 offset turns steadily | resultant 0.85 against 0.2; 8° / 9° per 6 h | pass, see below | unsure |
| D1 patterns turn at less than half the rate of the air, everywhere | at 500 km 4° to 10° against 27°; at 750 km ascent m = 2, 3 is above half | **fail** | pass |
| D2 pressure m = 3 is coherent | 0.62 at 500 km, shuffled 0.01 | pass | pass |
| E1 vapour leads rain | +0.02 / +0.03 | pass, barely | fail |
| E2 thresholds beat a smooth law ≥ 1 % | 0.0 to 0.1 % | **fail** | fail |
| E3 24 h of moisture history ≥ 1 % | 0.5 / 0.7 % | **fail** | fail |
| E4 relaxation: negative rest at 12 to 24 h | +0.13 to +0.40 | **fail** | fail |
| E5 rain while deepening against filling | 1.5 / 1.5 times | pass | pass |
| F1, F2 transfer keeps ≥ 80 % | 83 to 101 % | pass | pass |
| F3 history predicts vanishing, AUC +0.01 | +0.007 / +0.004 | **fail** | fail |
| G1 BF16 on absolute values costs ≥ 5 % | 2.2 / 2.6 % | **fail** | pass |
| G2 BF16 on differences to the ring average costs ≤ 0.2 % | 0.00 / 0.00 % | pass | pass |

## What I learn from it

**1. The star map has to stay on the globe.** Moving the whole picture with the low makes 500 hPa height and 850 hPa temperature *worse* than not moving it (−12 / −17 % and −9 / −15 %). Their large gradient belongs to the Earth. Moving only the departure from the winter average and leaving the average in place turns both positive and helps pressure. Added after seeing section B, so exploratory:

| Share of the 6 h change removed | Move everything | Move the departure only |
|---|---|---|
| Pressure | 22 / 20 % | 31 / 26 % |
| Height 500 hPa | −12 / −17 % | 14 / 8 % |
| Temperature 850 hPa | −9 / −15 % | 11 / 8 % |
| Water vapour | 30 / 27 % | 37 / 35 % |

**2. The slow turning is mostly the turn of the track.** Lows bend left by 6° per 6 hours. Measured against the direction of travel, mode 1 of pressure, rain and vapour turns by only −0.6° to 1.0°. Modes 2 and 3 keep 1° to 7° of their own, far below the 27° of the air at 500 km. The pattern is a wave carried by the low, not dough turning with the air. Also exploratory.

**3. The wobble is mostly the path of the whole low.** The vorticity centroid wobbles almost as much (145 / 143 km rms) as the minimum. My artefact control was too easy, because a parabolic low is found exactly. A pointed low on the same grid gives 27 km. The distance between minimum and vorticity centroid, free of the observer, is 66 km (median) and changes by 82 / 81 km rms. So something real remains, at one grid spacing only. By NF-CR-001 that does not yet count as physical.

**4. No Ketchup.** The rule was E1 or E3, and E2 or E4. Only E1 holds, by a hair. Rain is a 6-hour sum ending at its time stamp, so vapour leads by about 3 hours. Rain follows the deepening, it does not precede it. What a snapshot law misses keeps its sign for 24 hours: persistence, the opposite of a release. Not tested: XLOG's distinction between emptying the store and releasing a fixed amount, and anything faster than 6 hours or smaller than 1.5°.

**5. For the codec.** Pressure in BF16 has steps of 4 hPa. That costs the forecast only 2 to 3 %, but the weak mode m = 3 is off by 34 %. As a difference to the ring average it is off by 0.25 %. A forecast score does not reveal the damage to a weak channel.

**6. Mode 1 and the centre** (asked by XLOG), pressure, sealed winters: at 500 km 2.95 hPa median amplitude, 0.19 hPa from an 11 km error of the centre, 1.46 hPa from half a cell. At 250 km half a cell gives more (1.60) than the whole amplitude (0.99): no reading there.

## Verdicts
- **Exactness:** nothing new here.
- **Reconstruction:** following alone fails its bars.
- **Transfer:** pass.
- **Prediction:** pass against snapshots at equal data. Fail as an addition to the flow model. **The standing criterion, three times Pangu's error, stays failed.**
Nothing here shows a cause.

## Errors of mine
- First run of section E had rain in metres instead of millimetres. Fixed and rerun, first output kept (`nachf_EFG.json`, and unchanged as `nachf_EFG_first_run.json`). Valid for E is `nachf_E.json`. No verdict changed.
- The parabolic control in C1, above.
- The sealed script stopped once on an array shape, before any scoring.
- NACHF-001 ran before I had read NF-CR-001.

## Reproduce
`cubes.py old`, `cubes.py fresh`, `evaluate.py A B C D E F G`, `followup.py`; `seal.py`, `cubes.py sealed`, `n4.py`. Data recipe: `../weather-resident-20261227/scripts/fetch_era5_2008_2010.py` with the winters 2004–2007 (`upper3`) and 2001–2003 (`upper4`). Winters before 2000/01 are untouched.
