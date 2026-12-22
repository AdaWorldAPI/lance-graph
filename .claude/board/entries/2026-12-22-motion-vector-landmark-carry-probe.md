# Finding: H.264 motion vectors carry where a face is, not its 52 expression scores

**Date:** 2026-12-22 · **Status:** MEASURED, criterion FAILED (aggregates only; footage, landmarks and probe stay in the session scratchpad) · **Coordination:** EXO-631

## Question and criterion

Can an encoder's own motion vectors replace running the face models between I-frames? Criterion fixed before the run: landmarks carried along the vectors must beat holding the I-frame's scores, for most people and overall, and shuffled vectors must not.

## Method

- **Footage:** NASA interview footage from archive.org, 10 s segments. 26 segments fetched; 6 had no usable single face. 20 clips, 7 speakers and 5,498 scored frames remain.
- **Encoding:** x264, CRF 23, I-frame every 30 frames, no B-frames, one reference frame, 24–30 fps. ffmpeg exported no motion vectors for H.265, so H.265 is not tested.
- **Reference:** MediaPipe FaceLandmarker on every decoded frame, no temporal smoothing. Error is the mean absolute difference over 51 scores. Intervals are 95 % bootstraps over the 7 people.
- **Vector reading checked** on a synthetic pan: +3, +2 px per frame reads back exactly.

## Results

| landmarks between I-frames | score error | against hold | people better | correlation with the true score change | position error, px |
|---|---|---|---|---|---|
| hold the I-frame | 0.0332 | – | – | 0 | 8.6 |
| motion vector of the block | 0.0443 | +33 % | 0/7 | 0.33 | 2.4 |
| motion vectors, smoothed | 0.0346 | +4 % [−2, +11] | 3/7 | 0.36 | 1.8 |
| smoothed vectors, shuffled over the face | 0.0454 | +37 % | 0/7 | 0.05 | 3.6 |
| vectors from another moment | 0.0454 | +37 % | 0/7 | 0.04 | 12.4 |
| dense optical flow on the pixels | 0.0353 | +6 % [−1, +12] | 1/7 | 0.39 | 1.7 |
| model re-run on the uncompressed frame (noise floor) | 0.0099 | −70 % | 7/7 | 0.96 | 0.5 |

1. **The criterion fails.** Carrying does not beat holding.
2. **The codec is not the weak link.** Optical flow on the full pixels fails in the same way.
3. **Position is tracked well,** but the Blendshape graph ignores position and size: the rigid part of the carried motion scores the same as hold.
4. **There is a weak expression signal.** It is local (0.36 against 0.04–0.05 for the controls) and too large in amplitude.

## Exploratory (chosen after seeing the results)

- **Damped change:** using 30–45 % of the carried score change, with the factor chosen on the other six people, lowers the error by 3.7 % [1.0, 7.0], 5/7 people. For both control arms the best factor is 0.
- **Vectors as a trigger for re-running the model:** no better than a fixed interval at the same number of runs (33 %, 20 % and 10 % of frames: +0.2 %, +1.6 %, +2.7 %, all intervals spanning 0). A trigger that sees the true landmarks is not clearly better either.
- **Fixed-interval baseline:** running on every third, fifth or tenth frame gives 0.0104, 0.0155 or 0.0225, averaged over all frames. Re-run frames count as zero error there, so these numbers are not comparable with the table above.

## OPEN

- Residuals and block types were not used; only motion vectors were tested.
- B-frames, several reference frames, ordinary camera streams and H.265 are untested, as are fast head turns and cuts.
