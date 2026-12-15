# Finding: coded-substrate census of the face models, output contract and EWA (research only)

**Date:** 2026-12-15 · **Status:** OPEN — research and knowledge transfer; nothing implemented · **Coordination:** numerics EXO-630 / EXO-631, architecture EXO-152, consumer boundary EXO-640 · **Companions:** `2026-12-14-coresearch-face-bundle-u8-substrate.md` (the measured widths), `2026-12-15-tflite-to-dr-borrow-all-mapping.md` (reconciled G1–G5).

## Invariant applied (DECISION, operator, 2026-12-15; EXO-630)

- Every tanh-related operation goes through the admitted LUT8 / LUT9 / LUT[a,b] substrate, never a Fisher-z roundtrip to float.
- Preserve u8 magnitude plus canonical Codec9 polarity / presence, calibrated LUT domain identity, widened multiplication and accumulation, and at most one rounding per admitted result.
- FACET STRIDE comes before GEMM. DR `borrow_all` is the access shape. DT64 / F### is the sole behaviour authority.
- Coded nonlinear values are never linear operands.

## Method

An Opus subagent read the ndarray checkout that lance-graph-tflite resolves (`d06a8d4`): `codec9`, `simd::lut9`, `abakus/pm.rs` in full, codec8, and `splat3d`. It also read the board entries above, and counted operators in the three fixture models, whose SHA-256s match the oracle pins. The full report is in the session scratchpad. Rows marked VERIFIED were re-read by the orchestrator.

## Operator census (classes: 1 direct LUT · 2 LUT[a,b] · 3 integer arithmetic · 4 widened PmMac · 5 normalisation / coordinate reinterpretation · 6 missing primitive)

**What the models contain:**
- Detector 164 ops, landmarks 471, Blendshape 182, using exactly 22 operator types.
- **No TANH op.** The only tanh-related op is LOGISTIC: `tongue_out` in landmarks, and the 52 scores in Blendshape.

**By class:**
- **Class 4:** Conv2d / DepthwiseConv2d, over the exact `PmMac` (`pm.rs:1082-1201`). The single rounding is the requant (VERIFIED `resident.rs:296`).
- **Class 3:** Add, Sub, Neg, MaxPool and Relu, via the `*_pm` functions and the requant clamp.
- **Class 5:** Pad, Reshape, Transpose, StridedSlice, Concat, the Dequantize bake and the constant MUL.
- **Logistic:** LUT9 (class 1, passes at clip 6–6.5) or the boundary table on the accumulator (class 6 as an operator; measured 0.00098, the half-step optimum).
- **Class 2 (LUT[a,b]) has no customer** while activations stay linear Codec9: every binary op acts on linear codes, and Logistic is unary. This is an inference from the census.
- **Class 6, genuinely missing primitives:**
  - **No lane wider than 9 bits** (VERIFIED earlier this session; `abakus` and `codec9` read). The measured need is 12–14 bits in the landmark stem and 13 at the Blendshape entry; only a two-digit split in a scratch probe delivers it today.
  - **A boundary-table operator.** `lut9` takes a u8 magnitude.
  - **Correctly rounded integer a/√b as a named operator.** The pieces exist: `PowerSums`, `isqrt`, `div_round`.
  - **Requant epilogues** as named surfaces: per-sign for PReLU, and the common one, still inline.
  - **A named depthwise surface.** `PmMac` covers it numerically.
  - **A vector form of the one Div.**
- **No coded path runs these models today:** `resident.rs` reads int8 operands and requantizes to the int8 range (VERIFIED `resident.rs:272-296`), and the face models are FP16 / f32. Every width figure comes from scratch probes.

## Output contract

- **Blendshape:**
  - The boundary-table output code gives score = (1 + t/255)/2, affine in the score, so a renderer can use it as a linear weight.
  - A never-touched lane decodes to NaN and means "no coefficient", never 0.5.
  - The head adds 0.00098 (Codec9) or 0.00196 (u8). The binding error is upstream: 0.033–0.054 end to end even at W16A16, from crop shifts (CLAIMED, parent session).
- **Landmarks, resolution:**
  - One u8 code is 1 px over the 256 px crop, 0.25 px over a 64 px tile, and 1/16 px over a 16 px splat tile.
  - The measured exit (P15) costs 0.14–0.25 px as u8 / 9-bit against 0.001 px as an i32 accumulator.
- **Landmarks, local frames:**
  - **Existing:** `Morton8x8` (a 256×256 integer grid with no fractional part) and lab `hhtl16.rs`, which addresses relation bits, not pixels.
  - **Plan text only:** `TileLocalFrame` and `I16LocalTile` (the ndarray 3DGS plan; not found in ndarray `src`).
  - **Open:** the crop-to-image affine, and the frame of z.

## EWA (ndarray `splat3d`, read as prior mathematical work; its F32x16 form is not production authorisation)

The current f32 forms are in `project.rs:467-521`, `raster.rs:142-175` and `tile.rs:139,154`. No step is covered by the coded substrate as it stands:
- **Quadratic form q:** exact products and sums exist, but the conic spans orders of magnitude between splats, so one shared scale cannot hold it. A per-splat scale is open.
- **exp(−q/2):** `lut9` cannot carry it, because it requires an odd table with `table[0] == 0`. A `lut_u8` / `LookupU16` / boundary table would stand in; open.
- **Compositing:** the exact pieces exist (`mul_pm`, `PmMacWide`), but:
  - there is no per-lane u8×u8/255 rounding primitive;
  - T needs one rounding per splat (kept exact, it grows 8 bits per splat), so whether each T update is an admitted result is for EXO-630 / 631 to decide;
  - the f32 early-out at T < 1e-4 is below the smallest u8 step.
- **Comment mismatch in ndarray (not changed here):** `raster.rs:151` says "inside 3σ ellipse (power ≤ 0)", but `power = −0.5·q` is never positive for a positive-definite conic. The 3σ cutoff therefore comes only from the tile bounding box (VERIFIED `raster.rs:145-154`).

## Open

- **Main open question:** whether a fully coded path keeps task-level and visual precision end to end. Every width so far codes one layer or op class while the rest runs in f64; none has been composed on integer arithmetic.
- **Calibration:** the headroom and scale rule, which must become a compile-time `Calibration`.
- **Wide lanes:** how lanes wider than 9 bits are realized.
- **Requant rounding:** the requant multiplier's own Q31 rounding, and Codec8's double rounding at false ties (`codec8.rs:424`).
- **Landmark exit:** an accumulator plus scale, or tile-local codes.
- **EWA:** every table and rounding choice.
- **Encoder:** the run-time f64 encoder in `lance-graph-onnx::compare9`.
- **Licence:** the face images used for gating.
