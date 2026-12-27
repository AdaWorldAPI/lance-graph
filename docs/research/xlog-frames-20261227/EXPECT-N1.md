# N1 and N1w of the frozen protocol (NF-CR-001, version 1): expectations before the run

XLOG session, 2026-12-27. Protocol: EXO-656, "HELIX-LEARN CR-071", SHA-256
`6770696b8cb620b0efe59acf82b0b03399d947160c0c155e1734e0612b9dcb6d`. I read it after my first runs, so those
(`README.md`, F1 to F10) are exploratory. This file is committed before any run it describes.

**Pass, as frozen:** relative error at most 1e-12 in FP64 against the direct reading on real rings, **and** fewer values
read than the direct reading, for the ring sizes in use. **Stop condition 1:** if as many values are needed, drop the
algebraic route for moving membership and read cells.

**Set-up.** ERA5 winds at 850 hPa and sea level pressure, WeatherBench 2, 1.5 degrees, January 2012. That month lies in
the weather session's *fit* winters; nothing is fitted or scored here. Centres: pressure minima between 30 and 70
degrees on both hemispheres that are the lowest cell within 700 km. Members: cells whose midpoint lies in the ring.
Sizes from the weather session's file `EXPECT_NACHFUEHRUNG.md`: discs of 600 and 1,300 km; and rings of 250 km width
around its 500 and 750 km circles (375 to 625, 625 to 875 km). Aligned blocks of 2, 4, 8 and 16 cells; a block is
used only when it lies inside the ring as a whole and costs less than its parts.

**Values counted** per cell: 2 (wind) or 1 (pressure). Per block: 6 for first wind moments, 22 for first and second, 16
for the pressure modes m = 0 to 3. Building the block sums is reported apart: it reads every cell of the globe once per
state.

| | Expectation |
|---|---|
| exactness, all sizes | pass |
| fewer values, first moments | pass for both discs, saving under 15 % for the two rings |
| fewer values, first and second moments | saving under 15 % for the 1,300 km disc, none for the rest |
| fewer values, pressure modes | none, except a little for the 1,300 km disc |
| **N1 for the sizes in use at 1.5 degrees** | **fail for second moments and modes** |
| the same counts on a 0.25 degree grid (geometry only) | pass for all, saving over half |
| including the building of the sums | pays only with many readings of one state |
