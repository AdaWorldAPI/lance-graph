# Finding: a 9-bit lane on the int8 Blendshape — resolution helps, range does not

**Date:** 2026-12-18 · **Status:** MEASURED (simulation; aggregates only; probe in the session scratchpad) · **Coordination:** EXO-631 · **Follows:** `2026-12-18-tflite-int8-sum-signed.md` (its first OPEN item).

## Method

- **Graph:** the FP32 graph (NEG as `MUL(-1)`; the same 133 ops and 246 tensor names as the closed int8 export), run on the reference float kernels.
- **Rounding:** a `Hook` rounds every op output onto a grid derived from that tensor's int8 range in the export. Weights are optionally rounded the same way (per channel); biases stay float.
- **Rows and scoring:** 302 SDXL rows, scored with `compare9` (identity table) against the f64 oracle.
- **Validation:** the int8 arm (B) reproduces the real int8 kernels (R).

## Results

| arm | activations | weights | equal codes | max code diff | mean Pearson |
|---|---|---|---|---|---|
| R | real int8 kernels (signed SUM) | int8 | 38.49 % | 222 | 0.926 |
| B | int8 grid (simulated) | int8 | 38.61 % | 226 | 0.926 |
| G | int8 step, no clamp | int8 | 39.03 % | 241 | 0.926 |
| F | Codec9, int8 step, ±255 steps (range doubled) | int8 | 38.92 % | 224 | 0.926 |
| C | Codec9 ±255 over the int8 range (half step on two-sided tensors) | int8 | 40.30 % | 219 | 0.946 |
| D | Codec9 | Codec9 | 40.07 % | 219 | 0.945 |
| E | asymmetric 9-bit, 511 levels (half step everywhere) | Codec9 | 43.83 % | 172 | 0.978 |
| A | FP32, no rounding | float | 99.96 % | 1 | 1.000 |

## What it shows

- **Range is not the limit — on these SDXL rows.** Removing every clamp (G) recovers 0.4 points; doubling the range with the carry (F) recovers 0.3. This corrects item 4 of `2026-12-18-int8-blendshape-accuracy-loss-sites.md`. The per-site clipping it measured is real, but its end-to-end cost is small here.
  - **Scope (added 2026-12-18, from the myth session's NSA-01 on EXO-631).** This holds only because the SDXL faces sit inside the calibration's face scale: the entry chain saturates at 0.03 % at op 6 DIV, and not at all at the SUB and MUL before it. The calibration rows (fixture 0..32) all have a face radius of 73.97–75.07 px. On faces of 69.5–120.5 px (myth's ChatGPT set), the radius code saturates on 50 of 58 faces and the DIV's operand saturation becomes the first-order loss: substituting the oracle at that DIV alone takes L1 from 19,040 to 3,663. So a calibration population spanning the deployment face scale comes before width or residue work.
- **Resolution is the limit.**
  - A half step on every activation (E) lifts Pearson from 0.926 to 0.978.
  - Codec9 symmetric over the same range (C) gets only part of that, 0.946. Its half step lands on two-sided tensors only; on the one-sided ones (variances, RSQRT outputs, the sigmoid output) its step equals int8's.
- **Weights are not the limit.** 9-bit weights (D) change nothing against C.
- **The −128 asymmetry is not hit on these rows.** At the eight `MUL(x, −1)` sites, 0 of 234,352 inputs have a negation outside the output range.

## OPEN

- ⊘ WITHDRAWN (2026-12-18): "use the 9th bit as resolution on one-sided tensors". That is an Asym mode, and the Codec9 contract forbids it (`codec9.rs:18-21`: Sym only, `ZERO_POINT=0`). Arms E and the later centered arm are asymmetric grids, measurements only, not Codec9 lanes. See `2026-12-18-codec9-one-sided-centered-reading.md`.
- The remaining gap to FP32 is resolution beyond 9 bits. An earlier width sweep in this thread matched the FP16 twin only at 13-bit activations. Not re-measured here.
