# N3 and N4 of NF-CR-001, plan frozen before scoring

Protocol: NF-CR-001 (Claude Research, SHA-256 `6770696b8cb620b0efe59acf82b0b03399d947160c0c155e1734e0612b9dcb6d`). It has the verdict; this file fixes how I measure.
**Not blind:** NACHF-001 has been run and seen (winters 2004–07 and 2019–21). There the curve beat the 6-hour law, with five times the data. This test asks whether that survives an equal data budget.

**Sealed:** winters 2000/01, 2001/02, 2002/03 (ERA5, 1.5°, November to February): 46,211 lows, 8,854 storms. List `sealed_lows.csv`, SHA-256 `29f76c1673f7862d3321772c9198b5a50ebfdda6f477646c4fa7b0bf3297da46`. Tracker unchanged. No target has been evaluated. Scored once. Earlier winters stay untouched for the heating test.
**Fit** 2011–16, **choice** 2017–18, as before. Lows of depth ≥ 5 hPa with 24 h of past and still present after 24 h. Those that vanish are counted.

**Arms, equal budget (values per low that change with the weather):**
- B, one time, 169 values: latitude, central pressure, depth; mean winds (6); pressure rings m = 0, 1, 2 (25); nine further fields on five rings, m = 0, 1 (135).
- C, five times (now, 6, 12, 18, 24 h ago), 5 × 33 = 165 values: latitude, central pressure, depth, last step (2), mean winds (6); disc averages of ten fields (10); disc averages of m = 1 for pressure, height, temperature, vapour, ascent, rain (12).
- Terrain (30 fixed values), latitude² and pressure² go to both. The choice of the 33 values was made without trying others.
- Computation: both are one linear read of about 200 numbers.

**N4 pass:** C has at least 3 % less error than B for the 24 h central pressure change, interval excluding 0, resampling whole storms. Displacement is reported.
**Controls:** the four past states in shuffled order; the m = 1 parts of all times turned by one random angle per low; B limited to the same 33 values (what the reduction costs).
**N4t:** C uses past positions only. No observed future position enters, so there is no tracking oracle to remove. I report N4t as "not applicable", not as a pass.
**N3:** the full curve law of NACHF-001, fitted on one hemisphere or ocean, used on the other without refitting, keeps ≥ 80 % of the refitted gain, on the sealed winters.
**Expectations:** N4 pass at 3 to 6 %; shuffled order loses at least 1 %; N3 pass, lowest near 83 %.
