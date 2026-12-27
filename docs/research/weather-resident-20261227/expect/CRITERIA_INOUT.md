# Rising and sinking air as an in/out separation: criteria, written before the run

Question (Jan, 27 Dec): is the in/out split of Signed360 adjacent to ReLU/PReLU learning? With the codec's axis pointing up, its
sign is rising or sinking air. The earlier PReLU test split speeding up from slowing down, which is a different question.
Data, blocks, winters and large-field law as in CRITERIA_PHYSICS.md. All arms contain the large-field law plus the mean
vertical motion at 500 and 700 hPa (own block and eight neighbours), which has one slope for both directions.
- split: adds the mean of the rising part alone, computed cell by cell before averaging (a separate slope: PReLU).
- split of the block mean: the same kink applied after averaging (a kink without interior detail).
- control: the split from ten days away.
- wrong axis: the same construction for north-south wind at 500 hPa instead of vertical motion.
Bars
- S1 the split lowers the 12 h error of block-mean pressure by >= 1 % with the interval above 0; control < 0.3 %.
- S2 the split gains at least twice as much as the wrong axis.
- S3 the split must be made cell by cell: it gains at least twice as much as the split of the block mean.
Expectations: S1 unsure, S2 pass, S3 pass.

## Addendum, written while the first run was still going and before any of its results were seen: power sums instead of the split
Same base law. Arm "power sums": block means of w^2 and w^3 at 500 and 700 hPa, computed cell by cell (mergeable exactly).
S4 power sums reach at least 80 % of the 12 h gain of the cell-by-cell split. Expectation: unsure.
Reported without a bar: split and power sums together; sign only; tanh of ascent.
