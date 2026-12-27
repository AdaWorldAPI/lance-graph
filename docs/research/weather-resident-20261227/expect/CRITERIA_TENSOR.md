# Second moments about any centre: Ada's tensors S, M, C. Expectations, written before the run

S = sum a V V^T, M = sum a W W^T, W = X x V, C = sum a sym(V W^T). Readers c'Sc, c'Mc, c'Cc. X unit position, V wind as a 3-D vector.
Lows, targets (24 h), winters, rings and base (storm law with flow model) as in CRITERIA_FRAMES. The winters 2008-10 are no longer fresh.
T1 identity: the three readers equal the direct sums of sin^2(d) times radial^2, tangential^2 and radial*tangential, sign included,
   merged from fixed 3 x 3 blocks, for the centres of real lows: relative error < 1e-9.
T2 size: of the 18 stored numbers only 16 are independent, because trace S = trace M and trace C = 0. Checked by rank.
T3 storm motion (rigid rotation of the sphere): the second moments still close at a finite number, but S, M, C are not enough. Checked by rank.
   Unit bearings instead of distance weights: the rank keeps growing with the number of centres.
T4 prediction, single 1.5 deg cells: tensors on top of the first-moment readers lower the pressure error by >= 1 % on both sets.
T5 beyond energy: tensors beat the same first moments + sum a |V|^2 alone (one number) by >= 0.5 % on both sets.
T6 blocks of 3 x 3 cells keep >= 80 % of the T4 gain.
Expectations: T1, T2, T3 pass; T4 pass; T5 fail; T6 fail.
The heating falsifier (CRITERIA_FRAMES D) is untouched, and so is the failed forecasting criterion.
