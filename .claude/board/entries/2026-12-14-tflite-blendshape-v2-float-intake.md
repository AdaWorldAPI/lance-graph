# D-TFLP-BSV2-1: Blendshape V2 float-graph intake in lance-graph-tflite (EXO-628, PR C)

**Date** 2026-12-14 · **Status** SHIPPED-IN-PR (draft) · **Crate** `crates/lance-graph-tflite` (lab) · **Consumer** EXO-628 · **Claim** EXO-152 comment 2026-12-14

## What

MediaPipe Blendshape V2 (`face_blendshapes.tflite` from face_landmarker float16/1,
SHA-256 `4f36dded…2d2082`, 182 ops, 245 tensors) is an FP16-stored, FP32-computed
MLP-Mixer. The intake refused it at `UnknownOperator { code: 40 }`. This change admits it:

| Addition | Realization |
|---|---|
| MEAN 40, SUM 74 (`ReducerOptions`) | Sequential reference order (`reference_ops::ReduceSumImpl`, then `sum / (float)count`) |
| DIV 42, SQUARED_DIFFERENCE 99 | ndarray broadcasting `/`, `-`, `*`, the bodies of `lance_graph_onnx::{div, sub, mul}` |
| SQRT 75, RSQRT 76, NEG 59 | `ndarray::hpc::vml::{vssqrt, vsdiv, vsneg}`; `vssqrt` is `lance_graph_onnx::sqrt_f32` |
| FLOAT16 tensor type, DEQUANTIZE f16→f32 | `ndarray::simd::cast_f16_to_f32_batch` (IEEE-exact) |
| CONV_2D f32 | `reference_ops::Conv` order; taps outside the image skipped; bias added last |
| STRIDED_SLICE `shrink_axis_mask` | `strided_slice_logic`: stop = start + 1, and the axis is dropped |

Builtin types: 22 → 29.

## Evidence

The oracle is LiteRT 2.4.1 `BUILTIN_REF` on Linux x86-64 (`tools/blendshape_oracle.py`;
the corpus comes from AdaWorldAPI/myth `tests/fixtures/blendshape-v2-oracle/`).

- `certify_sites` over 4 strata (inputs 0, 41, 65, 66): **182/182 sites exact**, all on the Double lane.
- Whole graph: all 245 tensors bit-identical in each stratum.
- 67×52 corpus: **3484/3484 outputs bit-exact**. The scalar Rust oracle in myth reaches 1.31e-6.
- The norm epsilon is the FP16 constant at tensor 61 (bits `0x0011` = 1.0132789611816406e-6).
  It is widened exactly and feeds all 8 norm ADD sites of this model.

## Negative result

MEAN/SUM on ndarray `sum_axis` (lanes reassociated) certifies 2 of 18 MEAN sites, and
315 of 3484 outputs are exact. The reference's sequential f32 order is part of the TFLite
contract, so it needs a TFLite-specific adapter. It is not an alias of a reordered native sum.

## Not here

- F3## behaviour registration and DT64 binding (PR D).
- LUT8, LUT9 and resident Codec9 for this float graph. No int8 tensor exists in it.
  The tested blanket int9 weight calibration measured 2.7e-2 max output error and is rejected for G1.
- The face detector and FaceMesh V2 models.
