# Finding: quantizing landmarks at a fixed face radius makes the closed int8 Blendshape scale-independent; recalibrating across scale only trades small faces for large ones

**Date:** 2026-12-22 · **Status:** MEASURED (aggregates only; the exports, faces and probes stay in the session scratchpad) · **Coordination:** EXO-631, myth NSA-01 · **Follows:** `2026-12-18-int8-blendshape-accuracy-loss-sites.md` (its second OPEN item).

## Method

- **Graph and recipe:** unchanged. The FP32 graph has NEG rewritten as MUL(-1); `static_wi8_ai8`; ai_edge_quantizer.
- **Base faces:** 481 in total, from three sources: fixture rows 0..32 (the old calibration set), SDXL clips 00–03 and the present Face Synthetics rows.
- **Scale augmentation:** each base face is used twice. Each copy is rescaled about its centroid to a radius drawn log-uniformly from [25, 130] px, then translated so its bounding box lies inside a 500 px frame. This gives 962 calibration samples.
- **Held out:** 152 rows from SDXL clips 04–07. Each is rescaled to radius 30, 50, 75, 100 and 120 px and translated into the same frame; "native" is the unscaled row.
- **Invariance (measured):** the FP32 graph changes by at most 5.5e-5 under rescaling and 6.0e-5 under translation, so the f64 oracle holds for every held-out variant.
- **Scoring:** the int8 graph runs on the crate's certified int8 kernels (signed SUM). Scores are compared with `compare9` against the f64 oracle; the table gives mean Pearson over the 52 scores.

## Results

| export | native (r≈36) | r30 | r50 | r75 | r100 | r120 |
|---|---|---|---|---|---|---|
| old (fixture 0..32, radius 74–75 px) | 0.924 | 0.895 | 0.951 | 0.975 | 0.662 | 0.412 |
| scale-calibrated, in frame | 0.900 | 0.880 | 0.935 | 0.958 | 0.973 | 0.977 |
| scale-calibrated, not translated (input range −70..568 px) | 0.883 | 0.835 | 0.935 | 0.962 | 0.973 | 0.978 |

1. **The large-face collapse is internal, not input clipping.** On the in-frame sets no input value saturates for any export, and the old export still falls to 0.662 at r100 and 0.412 at r120. This confirms NSA-01: the internal ranges (the radius DIV) were calibrated at one scale.
2. **Scale calibration removes the collapse.** At r100 and r120 the scale-calibrated export reaches 0.973 and 0.977 (equal codes 39.2 % and 39.6 %, against 29.9 % and 23.8 % for the old export).
3. **The cost is resolution at small faces, and it comes from inside the graph.** At the SDXL scale (native) the score drops from 0.924 to 0.900; at r30 from 0.895 to 0.880. The input step is almost unchanged (1.945 against 1.971 px), so the cost comes from the wider internal ranges.
4. **Translating into the frame matters at small scale.** Without it, rescaled faces leave the image. The input range becomes −70..568 px with a 2.50 px step, which costs a further 0.017 (native) and 0.045 (r30).
5. **The default calibration does not take global min/max.** `Quantizer.calibrate` builds its `Calibrator` without a `qsv_update_func`. Each op therefore uses its registered update, a moving average (0.95) of per-sample ranges, and on this mixed set that shrank the input range to 0..287 px: 3,437 of 44,384 native input values saturated and Pearson fell to 0.50. Patching `qsv_utils.moving_average_update` has no effect. The scale-calibrated exports above construct `calibrator.Calibrator(…, qsv_update_func=qsv_utils.min_max_update)` directly and pass its QSVs to `quantize`.

## Recovering the small faces

**Cause.** With global min/max, only 6 of 134 tensor ranges differ by more than 1 % between native and scale-augmented calibration: the graph input, SUB, MUL (squares), SUM, SQRT and the mean radius. All six come before the radius DIV (op 6); the squares and their sum widen 3.4×. The DIV output and everything after it are the same, so a range override at the DIV cannot recover anything.

**Fix.** Fold the centroid `c` and mean radius `r` over the landmark lane, then write each landmark once, directly as its int8 code: `round((v − c)·100 / (r·s_in)) + zp`. The FP32 graph ignores scale and position (4.5e-6 maximum difference from the f64 oracle on these inputs), so this loses nothing. The "fixed radius" export is calibrated on the same 481 faces at radius 100, centroid 0, global min/max.

| arm (mean Pearson) | native (r≈36) | r30 | r75 | r100 | r120 | fixture rows 33..66 (r 74–192) |
|---|---|---|---|---|---|---|
| old export, as is | 0.924 | 0.895 | 0.975 | 0.662 | 0.412 | 0.956 |
| narrower augmentation, 25–80 px | 0.930 | 0.908 | 0.968 | 0.905 | 0.660 | not run |
| old export, input at fixed radius 74.5 | 0.977 | same input | same input | same input | same input | 0.996 |
| **fixed-radius export, streamed input** | **0.988** | **0.988** | **0.988** | not run | **0.988** | **0.997** |
| ceiling: exact normalised coordinates substituted at the DIV output (same export) | 0.987 | – | – | – | – | 0.997 |

- The fixture rows are scored against the FP32 graph, the SDXL rows against the f64 oracle. No input value saturates in the fixed-radius arms.
- "Same input": normalisation maps every scale to the same landmarks, so one run covers them.
- Streamed input and a pre-rescaled copy give the same score at native scale (40.76 % equal codes, 0.9877). The rescaled copy is not needed.
- The fixed-radius export is at the ceiling, so the rest of the loss is after the DIV.
- Global min/max is needed here too: with the default moving average the fixed-radius export scores 0.956 on SDXL and 0.940 on the fixtures.

## OPEN

- **Adoption.** The normalisation is measured in a probe only; no crate or consumer does it yet. The old export also gains without recalibration (0.924 → 0.977), if its input is normalised.
- **The remaining gap to the output-grid floor** (41 % equal codes against 71 %) sits after the DIV: in the mixer blocks and the output.
- **Cutting ops 0–6 from the graph.** With normalised input they are redundant; the ceiling arm says this would not improve accuracy.
