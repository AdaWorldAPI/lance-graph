# Finding: a selection made once in the I-frame rides along the motion vectors, and the vectors read as motion of named facial parts

**Date:** 2026-12-22 · **Status:** MEASURED; first question (re-deriving 52 scores) FAILED, second (carrying a selection) PASSED; one-sided motion weak in interviews (part D), clear when it is large (part E); a threshold on the measured size FAILED (part F) (aggregates only; footage, landmarks and probe stay in the session scratchpad) · **Coordination:** EXO-631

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
| mouth corners (mean of right and left) | 0.68 | 0.49 |
| eyebrows (mean of right and left) | 0.44 | 0.52 |
| upper eyelids (mean of right and left) | 0.45 | 0.52 |
| upper lip | 0.40 | 0.54 |
| nose tip | **0.08** | 0.43 |
| mean of the ten, paired rows counted twice | 0.52 [0.47, 0.58] | 0.55 [0.48, 0.63] |

- **Bone is the better anchor.** The whole-mesh fit takes jaw motion for head motion: the chin's true local motion is 5.5 % of the face radius from bone, 2.9 % from the whole mesh. For the nose tip the bone-anchored vectors do not follow the reference (0.08). That alone does not show that it hardly moves: its amplitude was not reported.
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

Eight supplied 10 s clips, encoded like the interviews, each also shrunk to about interview face size. One generated clip has a still head, a smirk on each side and a wink of each eye. Seven have natural expressions with the head turning and tilting. Values are correlations with MediaPipe for right minus left, up and down, averaged over clips or people; pose is not removed.

| | interviews | seven moving clips, full size | same, interview size | smirk clip, full size | same, interview size |
|---|---|---|---|---|---|
| upper lip | 0.30 | 0.53 | 0.40 | 0.99 | 0.99 |
| lower lip | 0.31 | 0.50 | 0.30 | 0.99 | 0.99 |
| mouth corners | 0.30 | 0.66 | 0.53 | 0.99 | 0.99 |
| chin | −0.12 | 0.11 | −0.11 | 0.97 | 0.95 |
| mouth corners, vectors from another moment | −0.03 | 0.19 | 0.18 | 0.10 | 0.08 |
| one-sided motion, mouth corners (rms, % of radius) | 2.1 | 2.8 | 2.7 | 6.9 | 7.0 |

**How often the stronger side is named correctly, by the true size of the difference** (lips and mouth corners; 50 % is guessing):

| difference, % of face radius | interviews | moving clips, full size | moving clips, interview size |
|---|---|---|---|
| 0.5 to 1 | 58 % | 67 % | 54 % |
| 1 to 2 | 65 % | 70 % | 67 % |
| 2 to 3 | 68 % | 83 % | 79 % |
| 3 to 5 | 75 % | 89 % | 89 % |
| 5 to 10 | 88 % | 97 % | 93 % |

1. **The size of the movement decides.** A clear smirk (15 to 20 % of the radius) is read almost perfectly, sideways too. Above about 3 % the side is right in 75 to 89 % of frames, above 5 % in 88 to 97 %. Most one-sided motion in the interviews is below 3 %. The controls stay near 50 % in the interviews; in the clips they reach up to 81 % in the largest bin, because a 10 s clip has only a few such moments.
2. **Face size matters little for large movements** and somewhat for small ones.
3. **Head tilt is a part of the error, not the main one.** Giving the vectors MediaPipe's own tilt raises the mouth corners from 0.30 to 0.40 in the interviews, 0.66 to 0.73 and 0.53 to 0.65 in the moving clips. The control does not rise with it. An earlier version of this entry named tilt as the likely cause and called a moving head unusable, from one clip; both were too strong.
4. **A denser pose fit helps a little.** Robust fitting on about 80 points of the forehead, nose, temples and cheekbones instead of 20 lowers the tilt error of the moving clips from 0.79° to 0.56° (0.94° to 0.78° at interview size). The mouth corners go from 0.66 to 0.70 and 0.53 to 0.62, better in 13 of 14 runs. The interviews do not change (0.30). The point set was not tuned.
5. **Eyelids stay hard.** In the smirk clip both winks are seen in groups of 30 frames (0.97 and 0.98 within the group), but the closing eye is mostly read too small, and carried over the whole clip from one I-frame the signal is lost (0.03). A lid that covers the eye is new content, not moved content.
6. **MediaPipe's pose is fooled by a smirk.** Its landmarks give up to 3.5° of apparent tilt in the smirk clip, the vectors 0.4° and optical flow 0.5°. So removing pose by regression, as in part D, can also remove a real smirk: there it lowers 0.99 to 0.33.

## F. A threshold on the measured size does not work

**Question.** Part E sorts by the true size, which is unknown in use. Can a one-sided movement be reported only when its *measured* size is large enough? Rule fixed before the run: the smallest measured size at which the side is right in at least 90 % of frames, chosen without the person or clip it is tested on.

**Result: no such threshold exists** up to 8 % of the face radius, in any of the 14 held-out runs, with the 20-point or the dense pose. Side named correctly, lips and mouth corners, dense pose:

| measured size at least | interviews | share of values kept | moving clips, full size | share kept |
|---|---|---|---|---|
| no threshold | 61 % | 100 % | 68 % | 100 % |
| 1 % | 64 % | 52 % | 79 % | 45 % |
| 2 % | 67 % | 28 % | 85 % | 25 % |
| 3 % | 66 % | 15 % | 85 % | 14 % |
| 5 % | 63 % | 5 % | 86 % | 5 % |

- **Why:** in the interviews the error of the measured difference (2.3 % of the radius, rms) is larger than the true difference (1.7 %). A large reading is then often a large error: where the vectors read 3 % or more, the median true difference is 1.6 %. In the moving clips the error is 1.7 % against 2.2 %.
- **People differ:** at 3 % the rate runs from 46 % to 89 % over the seven interviewees.
- **Other conditions, tried after seeing this:** few frames since the I-frame, a mouth that has hardly opened, little head tilt, or both lips and the mouth corners agreeing. None reaches 90 % in the interviews with a useful share of frames; the best is 77 % for the first five frames, at 0.5 % of the values.
- **Consequence:** nothing was added to `fma_face`. The vectors alone should not name the side of an expression. The side has to come from a model run on a frame that shows the expression. An I-frame gives only the side visible in that I-frame; an expression that starts later needs a new model run.

## What follows

- The I-frame supplies identity (which cell is the lower lip); the vectors supply that part's motion. Bound to FMA classes, a vector becomes a statement about a named structure.
- Three levels of motion follow the bones: the skull (head pose), the mandible (one joint), and soft tissue. The binding of the ten parts to FMA classes, bones and muscles is a separate PR (`fma_face`).

## OPEN

- What limits one-sided motion below about 3 % of the face radius, beyond head tilt. Optical flow does no better in part D, so the vectors alone are not the cause.
- From visible motion to the muscle that causes it: an inference, not a reading.
- The skull against the spine: the shoulders were not tracked, so head motion is relative to the camera.
- What the vectors cannot carry: newly revealed content (an opening mouth, an opening eye). Residuals and intra blocks were not used.
- Correcting the amplitude, B-frames, several reference frames, ordinary camera streams, H.265, fast head turns and cuts.
- The cost of the table update is not measured.
