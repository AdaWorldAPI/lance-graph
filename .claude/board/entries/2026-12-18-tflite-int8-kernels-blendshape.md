# Finding: int8 MEAN / SUM / SQUARED_DIFFERENCE / DIV / SQRT / RSQRT / LOGISTIC in lance-graph-tflite, certified on the closed int8 Blendshape

**Date:** 2026-12-18 · **Status:** MEASURED — kernels shipped in the PR that adds this entry; the int8 graph's accuracy is a measured result, not a fix · **Coordination:** EXO-631 · **Companion:** `2026-12-15-face-models-coded-substrate-census.md`.

## What changed

- `crates/lance-graph-tflite/src/kernels_i8.rs`: the seven int8 kernels a closed int8 Blendshape needs, each the LiteRT v2.3.0 `BUILTIN_REF` path (source files named per kernel in the module table). Requantization is `ndarray::simd` (`srdhm_i32`, `rounding_divide_by_pot_i32`, `quantize_multiplier`). ndarray has no gemmlowp Newton-Raphson helper, so `one_over_one_plus_x_for_x_in_0_1` (DIV's `GetReciprocal`) and `GetInvSqrtQuantizedMultiplierExp` (RSQRT) are ported in that file on top of those primitives.
- `kernels::eval` routes int8 inputs of those seven builtins to them; the improved (float) lane no longer intercepts an int8 operator.
- `model::decode` reads a buffer stored by offset after the FlatBuffer (`bytes[offset..offset+size]`, bounds-checked; the layout `ai_edge_quantizer` exports). Offset 1 with size 0 is the empty placeholder. An offset outside the file is still refused.
- `tools/blendshape_int8_oracle.py` writes `fixtures/blendshape_int8/` (strata of fixture rows 0, 41, 65, 66, the 67-row corpus quantized to int8, and LiteRT's int8 outputs). The model is pinned at SHA-256 `f296d92d…7ffebcd2`.

## Measured

Model: the closed int8 export, 133 ops; every op is int8 in and out. The eight NEG ops were rewritten as `MUL(x, -1.0)` before quantization, and the FP32 outputs were bit-identical after the rewrite.

| check | result |
|---|---|
| site certification, 4 strata | 133/133 sites exact. Every builtin present: MEAN 18, SUM 1, SQUARED_DIFFERENCE 8, DIV 1, SQRT 1, RSQRT 8, LOGISTIC 1, plus the existing ADD/SUB/MUL/CONV_2D/TRANSPOSE/RESHAPE/STRIDED_SLICE/CONCATENATION |
| whole graph, 4 strata | 246/246 tensors bit-identical per stratum |
| 67-row corpus | 3484/3484 output codes equal LiteRT, on both the reference lane and `Lane::ResidentDouble` |
| disable check | SUM read as signed int8 instead of LiteRT's `uint8_t` reading: the SUM site drops to 0/1 |

**SUM detail.** The reference `QuantizedMeanOrSum<int8_t, kReference>` wrapper passes the data as `uint8_t`. The codes are summed as 0..=255 and the int8 zero point is subtracted unchanged. The result is clamped to 0..=255 and stored as the same byte. The disable check shows this reading is load-bearing.

**Accuracy against the float64 oracle.** 302 SDXL rows × 52 scores, scored with `lance_graph_onnx::compare::compare9` (identity table), aggregates only:

| arm | equal codes | rows all-equal | max code diff | mean Pearson |
|---|---|---|---|---|
| int8 graph, `Lane::ResidentDouble` | 3719/15704 (23.68 %) | 0/302 | 255 | 0.279 |
| int8 graph, reference kernels | 3719/15704 (23.68 %) | 0/302 | 255 | 0.279 |
| FP16 graph, reference kernels (control) | 15697/15704 (99.96 %) | 295/302 | 1 | 1.000 |

- The resident lane equals the int8 reference kernels on 15704/15704 scores. 24 of 133 ops per run have a resident realization.
- 0/88184 input values saturate at the int8 input quantization (scale 1.9707, zero point −128).
- The accuracy loss belongs to the int8 export (`static_wi8_ai8`, calibrated on fixture rows 0..32), not to the kernels: the kernels reproduce LiteRT exactly.

## OPEN

- Where the int8 graph loses accuracy: per-site drift against the FP16 graph on the same rows has not been measured. The normalization block (MEAN → SQUARED_DIFFERENCE → RSQRT at int8) is the first candidate, but it has not been tested.
- The #1336 pair route on this lane is unchanged and still open (census entry).
