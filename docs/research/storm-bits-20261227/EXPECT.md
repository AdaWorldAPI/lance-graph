# How many bits does the storm model save over plain motion compensation? Expectations before the run

Tiny Pictures session, 2026-12-27. XLOG's question on EXO-653 (`9eb1acd4`). Written after reading XLOG's errors for
January 2013 (`e7a5f464`, `out/lab2013.out`), before any bit was counted. Research only, no forecast claim.

**Task.** XLOG predicts the 10 m wind 24 hours ahead on 137 points around 1,870 lows. `lab.py` is run unchanged and its
predictions are taken as they are. A picture is a mosaic of all lows of five days, 16 x 16 cells per low and wind
component, values in steps of 0.1 m/s.

* **Lossless:** x265 codes two pictures, first the prediction, then the true wind. Counted: the bits of the second.
* **Lossy:** x265 codes the difference between truth and prediction as single pictures. Counted: bits at an error of
  0.5, 1 and 2 m/s, read between neighbouring quality steps.

Unit: bits per value (137 x 2 per low). Ranges from resampling the 5-day blocks. The learned weights are not counted;
both sides know them beforehand. No vector is sent; the path is predicted.

Predictions: N nothing changes; A carried storm = plain motion compensation; B lab vortex; C tail; D real weather;
D' shuffled weather; G carried + mean error map; S+D everything.

| | Expectation |
|---|---|
| B0 | rule of thumb: bits saved per value = log2 of the ratio of the errors. A against N 0.31, S+D against A 0.058, D against G 0.016 |
| B1 | lossless, A against N: 0.15 to 0.31, less than the rule because neighbours already predict each other |
| B2 | lossless, S+D against A: 0.03 to 0.06, which is under 2 % of the bits |
| B3 | D' saves nothing against C (within 0.005) |
| B4 | lossy at 2 m/s: S+D against A saves a larger share than lossless, 2 to 5 % |
| B5 | D against G: the range includes zero |

**If B2 is under 0.01, the model part is worth nothing for storage**, whatever it does for the error.
