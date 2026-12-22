# Finding: recalibrating the closed int8 Blendshape across face scale fixes large faces, costs 0.024 Pearson at the SDXL scale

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

## OPEN

- **Which export to adopt.** None is better at every scale. The scale-calibrated export wins at r ≥ 100 and loses about 0.015–0.024 at r ≤ 36. The choice depends on the deployment's face-size distribution, which is not measured here.
- **Recovering the small-face cost.** Untested options: narrowing the augmentation range to the deployment's face sizes, or per-tensor range overrides at the radius DIV only.
- **The remaining gap to the output-grid floor (≈39 % equal codes against 71 %)** is unchanged by recalibration.
