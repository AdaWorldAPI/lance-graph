# One resident state, several readers. Criteria, written before the run

Lows, targets (24 h), fit/choice/score winters and base (storm law with global flow model) as in CRITERIA_BEARING.

A. Sixteen sums (n, E, W, A, B, C, D, F and U = sum w^2) on the real rings, FP64, merged from two halves:
 A1 first and second moments, radial frame moving with the storm AND compass frame, against direct per-cell values: relative error < 1e-9.
B. Harder control asked for by the XLOG session (turn the whole ring by one random angle per low, keeps smoothness; ring means east/north stay in the base):
 B1 radial/tangential means add >= 1 % on pressure beyond base + east/north means. B2 the turned version adds < 0.3 %.
C. Resident state for a centre that moves. On fixed cells store, per block, area a, S = sum a V, M = sum a X x V (V the wind as a 3-D vector, X the unit position).
 For any centre c: inflow*sin(d) summed = c.S ; circulation*sin(d) summed = c.M ; compass reader = the two components of S tangent at c. 7 numbers per block, height.
 C1 identity on the sphere against direct per-cell radial/tangential: < 1e-9.
 C2 with annuli of single 1.5 deg cells: (c.S, c.M) lowers the pressure error by >= 1 %.
 C3 compass reader of the same state lowers the position error by >= 0.5 %, and more than (c.S, c.M) does.
 C4 blocks of 3 x 3 cells keep >= 80 % of the C2 gain. C5 blocks of 6 x 6 cells keep >= 50 %.
 Expectations: A1, B1, B2, C1, C2, C3 pass; C4 pass; C5 fail.
D. Heat and moisture, a separate hypothesis: "missing latent heating explains the law's errors in deepening."
 Killing test with an unfair advantage: give the law the rain that really falls around the low at +6, +12, +18, +24 h.
 D1 if this lowers the 24 h pressure error by < 5 %, the hypothesis is rejected in this form.
 D2 if heating is the cause, the gain is larger in the moistest third of lows (humidity on rings) than in the driest third.
 A pass proves nothing by itself, because rain is also a consequence of deepening. Expectation: D1 survives, D2 passes.
 The earlier stop criterion (three times Pangu) is not reopened by any result here.
