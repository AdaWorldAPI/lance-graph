# Finding: where the closed int8 Blendshape loses accuracy — the reference SUM, then the output grid

**Date:** 2026-12-18 · **Status:** MEASURED (aggregates only; probes in the session scratchpad) · **Coordination:** EXO-631 · **Follows:** `2026-12-18-tflite-int8-kernels-blendshape.md` (its first OPEN item).

## Method

- **Data:** 302 SDXL rows. The int8 closed export (133 ops) runs on the certified reference kernels. The yardstick is the FP32 graph with NEG rewritten as MUL(-1): same 133 ops, and all 246 tensor names match one-to-one.
- **Cumulative error:** rms(dequant(int8) − fp32) / rms(fp32) per tensor.
- **Local error:** the int8 op run on FP32 inputs quantized at its own scales, error in output steps.
- **Ideal:** the FP32 output rounded onto that tensor's grid. ≈0.29 steps is the rounding floor; higher values mean clipping.
- **Saturation:** the share of FP32 values outside the int8 range.
- **Causal check:** the graph re-run with only the SUM site replaced by a signed sum (a `Hook`, no crate change), scored against the f64 oracle with `compare9`.

## Results

1. **The SUM site dominates.** It is op 3, the norm of the input points (MUL → SUM → SQRT).
   - Local error: 109.8 output steps; the ideal is 0.29.
   - Cumulative relative error jumps from 0.045 to 5.06 at that op.
   - The reference `QuantizedMeanOrSum<int8_t, kReference>` reads the int8 codes as `uint8_t`. Its input has zero point −128, so every code below 0 is counted as 128..255.
   - This reading is specific to `BUILTIN_REF`: LiteRT's default resolver (with XNNPACK) gives a different SUM output on the 67 fixture rows, and 1765 of 3484 output codes differ between the two resolvers.

2. **The causal check, signed SUM only:**

   | arm (vs f64 oracle, `compare9`, identity table) | equal codes | max code diff | mean Pearson |
   |---|---|---|---|
   | int8, reference kernels (= LiteRT `BUILTIN_REF`) | 23.68 % | 255 | 0.279 |
   | int8, SUM read as signed | 38.50 % | 222 | 0.926 |
   | floor: FP16 scores rounded to the int8 output grid (1/256) | 71.06 % | 2 | 0.99995 |
   | FP16 graph (control) | 99.96 % | 1 | 1.000 |

3. **With the SUM signed,** the cumulative error stays between 0.02 and 0.12 through all four mixer blocks. It is 0.115 at the output logits and 0.336 after LOGISTIC; the relative measure is dominated by near-zero scores against the 1/256 step.

4. **Remaining excess over the rounding floor is clipping, not kernel error.** At these sites local ≈ ideal, and both are well above 0.29:
   - layer_norm2 RSQRT outputs: 2.87 / 4.01 steps, 0.9–1.5 % saturated;
   - the final CONV_2D logits: 1.86 steps, 2.43 % saturated.

   The calibration (fixture rows 0..32) does not cover the SDXL range there. The MULs fed by those RSQRTs inherit the clipping: local 2.5–3.7 steps.

## OPEN

- Whether to read SUM as signed in our int8 lane. That would leave LiteRT `BUILTIN_REF` parity, the crate's certification target, for that one op. The alternative is to rewrite the export so the norm avoids int8 SUM (e.g. MEAN × n).
- Calibration that covers SDXL-like inputs (RSQRT outputs, final logits). Not measured.
- The 38.5 % → 71 % gap after the SUM fix is split between accumulated drift (≈10 % relative at the logits) and the clipping above. No finer attribution has been run.
