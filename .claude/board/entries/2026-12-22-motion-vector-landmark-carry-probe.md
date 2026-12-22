# Finding: a selection made once in the I-frame rides along the motion vectors, and the vectors read as motion of named facial parts

**Date:** 2026-12-22 · **Status:** MEASURED; first question (re-deriving 52 scores) FAILED, second (carrying a selection) PASSED (aggregates only; footage, landmarks and probe stay in the session scratchpad) · **Coordination:** EXO-631

## The two questions

A motion vector says where something goes, not where it is. Asking it to re-derive the 52 scores (part A) is the wrong question. The right one is part B: choose the regions once, in the I-frame, and let that choice move with the pixels, as a PDF's text layer makes recognition unnecessary. The decoder already has the vectors.

## A. Re-deriving the 52 scores

Can an encoder's own motion vectors replace running the face models between I-frames? Criterion fixed before the run: landmarks carried along the vectors must beat holding the I-frame's scores, for most people and overall, and shuffled vectors must not.

### Method

- **Footage:** NASA interview footage from archive.org, 10 s segments. 26 segments fetched; 6 had no usable single face. 20 clips, 7 speakers and 5,498 scored frames remain.
- **Encoding:** x264, CRF 23, I-frame every 30 frames, no B-frames, one reference frame, 24–30 fps. ffmpeg exported no motion vectors for H.265, so H.265 is not tested.
- **Reference:** MediaPipe FaceLandmarker on every decoded frame, no temporal smoothing. Error is the mean absolute difference over 51 scores. Intervals are 95 % bootstraps over the 7 people.
- **Vector reading checked** on a synthetic pan: +3, +2 px per frame reads back exactly.

### Results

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

### Exploratory (chosen after seeing the results)

- **Damped change:** using 30–45 % of the carried score change, with the factor chosen on the other six people, lowers the error by 3.7 % [1.0, 7.0], 5/7 people. For both control arms the best factor is 0.
- **Vectors as a trigger for re-running the model:** no better than a fixed interval at the same number of runs (33 %, 20 % and 10 % of frames: +0.2 %, +1.6 %, +2.7 %, all intervals spanning 0). A trigger that sees the true landmarks is not clearly better either.
- **Fixed-interval baseline:** running on every third, fifth or tenth frame gives 0.0104, 0.0155 or 0.0225, averaged over all frames. Re-run frames count as zero error there, so these numbers are not comparable with the table above.

## B. Carrying a selection

Same clips, people and encoding. No face model runs between I-frames.

**Mechanism.** One table per group of pictures: for each 8 px cell, the I-frame position it came from. Each P-frame reads the table through its vectors. An intra-coded cell has no source and keeps its entry, which is a three-operand select (inter ? carried : kept). Every mask is then the I-frame mask read through the table, so more masks need no more tracking. A synthetic pan moves a mask exactly after 20 steps.

**Masks.** Criterion fixed before the run: overlap (IoU) with the per-frame reference must beat the unmoved mask for at least 6 of 7 people, and vectors from another moment must not.

| region | unmoved | with the vectors | vectors from another moment | model re-run on the uncompressed frame | people better |
|---|---|---|---|---|---|
| face | 0.915 | **0.968** | 0.880 | 0.989 | 7/7 |
| mouth | 0.561 | **0.843** | 0.448 | 0.949 | 7/7 |
| eyes | 0.400 | **0.760** | 0.264 | 0.915 | 7/7 |

In frames 15 to 29 after the I-frame the mouth is still at 0.818 (unmoved 0.481) and the eyes at 0.721 (0.290).

**Named parts.** Ten parts assigned in the I-frame, vertical motion since then, head motion removed. Correlation with the reference; no criterion was fixed for this one.

| | correlation |
|---|---|
| vectors at the part itself | **0.66** [0.61, 0.71] |
| vectors at the other parts | −0.02 |
| vectors from another moment | −0.03 |
| optical flow on the pixels | 0.72 |

- Range over the parts: 0.56 (right upper eyelid, mouth corners) to 0.83 (nose tip). The own part beats the others for all ten parts in 7/7 people.
- The motion matches its own part best in 69 % of cases (chance 10 %).
- Mouth opening (lower minus upper lip): 0.81 [0.68, 0.89].
- Amplitude is too small: about 0.3 of the true motion for the eyelids, 0.4 to 0.7 for most parts, 0.98 for the chin.

## What follows

- The I-frame supplies identity (which cell is the lower lip); the vectors supply that part's motion. Attached to an anatomy such as FMA, a vector becomes a statement about a named structure.
- `modules/fma/manifest.yaml` is an empty placeholder today (`entity_types: {}`), so the parts here are MediaPipe landmark groups with plain names, not FMA identifiers.

## OPEN

- Mapping the parts to FMA classes, and from visible motion to the muscle that causes it. The second step is an inference, not a reading.
- What the vectors cannot carry: newly revealed content (an opening mouth, an opening eye). Residuals and intra blocks were not used.
- Correcting the amplitude, B-frames, several reference frames, ordinary camera streams, H.265, fast head turns and cuts.
- The cost of the table update is not measured.
