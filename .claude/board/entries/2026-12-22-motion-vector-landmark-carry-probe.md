# Finding: a selection made once in the I-frame rides along the motion vectors, and the vectors read as motion of named facial parts

**Date:** 2026-12-22 · **Status:** MEASURED; first question (re-deriving 52 scores) FAILED, second (carrying a selection) PASSED; one-sided motion weak in interviews (part D), clear when it is strong and the head is still (part E) (aggregates only; footage, landmarks and probe stay in the session scratchpad) · **Coordination:** EXO-631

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

## C. Global against local motion

**Method.** The I-frame supplies a 3D mesh. In each later frame the carried 2D points are fitted with a head pose (rotation, scale, 2D shift). What the pose does not explain is local motion. The pose reference is MediaPipe's own per-frame head matrix. No criterion was fixed for this part.

**Global: head rotation from the vectors alone.**

| | correlation | mean error | true motion, rms |
|---|---|---|---|
| nod (pitch) | 0.76 | 1.0° | 2.2° |
| turn (yaw) | 0.87 | 0.8° | 3.2° |
| tilt (roll) | 0.93 | 0.5° | 1.9° |

Vectors from another moment give 0.01 to 0.06.

**Local: ten named parts, vertical motion.** The pose is fitted either on the whole mesh or on 20 points close to bone (nasal bridge, eye corners, temples, cheekbones).

| part | pose from bone points | pose from the whole mesh |
|---|---|---|
| lower lip | 0.83 | 0.80 |
| chin | 0.79 | 0.71 |
| mouth corners | 0.68 | 0.49 |
| eyebrows | 0.44 | 0.52 |
| upper eyelids | 0.45 | 0.52 |
| upper lip | 0.40 | 0.54 |
| nose tip | **0.08** | 0.43 |
| mean of the ten | 0.52 [0.47, 0.58] | 0.55 [0.48, 0.63] |

- **Bone is the right anchor.** The nose tip has almost no motion of its own, and only the bone-anchored pose shows that. The whole-mesh fit also takes jaw motion for head motion: the chin's true local motion is 5.5 % of the face radius from bone, 2.9 % from the whole mesh.
- **Controls** with the bone anchor: vectors at other parts 0.08, from another moment 0.01. The own part is best in 7/7 people. Optical flow on the pixels gives 0.59.
- **Mouth opening** (lower minus upper lip): 0.82 [0.74, 0.89].
- **An earlier version of this entry was too high.** It removed only shift, size and tilt and reported 0.66, with 0.83 for the nose tip. That was mostly nodding.
- Amplitude was too small in that earlier fit (about 0.3 for the eyelids); it was not re-measured here.

## D. One side against the other

**Question.** Do the vectors show that one side of a lip, the chin or a mouth corner moves more than the other? Same clips, people and bone-anchored pose; no criterion was fixed. The signal is right minus left local motion since the I-frame. What head pose explains linearly is removed, for the vectors with the pose from the vectors only. Six to twelve mirrored landmarks per side, midline points left out.

**Up and down**

| pair | whole part | one-sided, vectors | vectors from another moment | optical flow | MediaPipe against itself (ceiling) | stronger side named correctly, strongest tenth |
|---|---|---|---|---|---|---|
| upper lip | 0.42 | 0.36 [0.23, 0.49] | −0.04 | 0.34 | 0.85 | 77 % [67, 86] |
| lower lip | 0.77 | 0.33 [0.21, 0.44] | 0.01 | 0.44 | 0.85 | 74 % [65, 82] |
| chin | 0.76 | 0.15 [0.08, 0.22] | 0.04 | 0.21 | 0.81 | 64 % [56, 71] |
| mouth corners | 0.72 | 0.35 [0.23, 0.46] | −0.07 | 0.41 | 0.84 | 77 % [69, 83] |
| upper eyelids | 0.58 | 0.12 [0.05, 0.18] | 0.01 | 0.18 | 0.80 | 64 % [59, 69] |
| eyebrows | 0.44 | 0.20 [0.07, 0.33] | 0.03 | 0.15 | 0.73 | 62 % [49, 74] |

**Sideways:** none. Against the midline of the same part, one side pulling further than the other gives −0.03 to 0.14, every interval spanning 0. The whole mouth shifting sideways shows weakly (0.27 to 0.33).

1. **Real but weak.** One-sided up/down motion of the lips and mouth corners is above the control. It is not enough to name a muscle: the side is wrong about one time in four even when the difference is large, where guessing is wrong one time in two.
2. **The chin is mostly head pose.** Pose explains 75 % of its apparent asymmetry; without removing it the vectors read −0.13.
3. **The difference is tiny.** It is 1.2 % of the face radius for lips and chin, about 0.7 px at the mean radius of 55 px. MediaPipe still agrees with itself, so the reference is not the limit.
4. **Neither the codec nor face size explains it.** Optical flow on the pixels is similar, and clips with larger faces are not better (rank correlation −0.28 to 0.13 over 20 clips).

**Limit:** interviews contain little deliberate one-sided expression (a smirk, a wink). Part E looks at footage that does.

## E. Strong one-sided expressions

Two supplied 10 s clips, 1280×704, encoded like the interviews, each also shrunk to interview face size. Clip 1 (generated): still head, a smirk on each side, a wink of each eye. Clip 2: natural expressions with the head turning (4.2° rms). Two clips show what is possible, not how often. Values are correlations with MediaPipe for right minus left, up and down; pose is not removed.

| | clip 1, radius 256 px | clip 1, radius 55 px | clip 2, radius 176 px | clip 2, radius 50 px |
|---|---|---|---|---|
| upper lip | 0.99 | 0.99 | 0.50 | −0.07 |
| lower lip | 0.99 | 0.99 | 0.70 | −0.20 |
| mouth corners | 0.99 | 0.99 | 0.69 | 0.16 |
| same, vectors from another moment | 0.08 to 0.10 | 0.08 to 0.09 | 0.33 to 0.50 | 0.43 to 0.54 |
| one-sided motion, mouth corners (rms, % of radius) | 6.9 | 7.0 | 2.5 | 2.8 |

1. **A clear smirk is read almost perfectly,** sideways too (0.97 to 0.98 for lips and mouth corners), and the correct side in every one of the strongest frames. Mouth corner at the first smirk: true +15.4 and −2.4 % of the radius, vectors +17.7 and −1.5.
2. **Face size is not the limit.** Shrinking clip 1 to interview size changes nothing for lips and mouth corners.
3. **In clip 2 it is not usable:** the control is as high as the signal, or higher.
4. **Likely cause: head tilt.** The two mouth corners are about one face radius apart, so 1° of error in the head tilt looks like a 1.7 % one-sided motion. The tilt from the vectors is wrong by 0.5° in the interviews and by 0.6° and 1.5° in clip 2. Ordinary one-sided motion is 1 to 3 %. Not tested by correcting the tilt.
5. **Eyelids stay hard.** Both winks are seen in groups of 30 frames (0.97 and 0.98 within the group), but the closing eye is mostly read too small, and carried over the whole clip from one I-frame the signal is lost (0.03). A lid that covers the eye is new content, not moved content.
6. **MediaPipe's pose is fooled too.** Its landmarks give up to 3.5° of apparent tilt in clip 1, the vectors 0.4° and optical flow 0.5°. So removing pose by regression, as in part D, can also remove a real smirk: on clip 1 it lowers 0.99 to 0.33.

## What follows

- The I-frame supplies identity (which cell is the lower lip); the vectors supply that part's motion. Bound to FMA classes, a vector becomes a statement about a named structure.
- Three levels of motion follow the bones: the skull (head pose), the mandible (one joint), and soft tissue. The binding of the ten parts to FMA classes, bones and muscles is a separate PR (`fma_face`).

## OPEN

- A steadier head tilt, for example from background or hairline cells, and whether that recovers small one-sided motion (part E, point 4).
- From visible motion to the muscle that causes it: an inference, not a reading.
- The skull against the spine: the shoulders were not tracked, so head motion is relative to the camera.
- What the vectors cannot carry: newly revealed content (an opening mouth, an opening eye). Residuals and intra blocks were not used.
- Correcting the amplitude, B-frames, several reference frames, ordinary camera streams, H.265, fast head turns and cuts.
- The cost of the table update is not measured.
