# Finding: one loud value per tensor costs the Codec9 lane its quiet values; a scale palette per 64-lane register recovers about two thirds of that loss

**Date:** 2026-12-23 · **Status:** MEASURED (simulation on the Blendshape graph; aggregates only; probe in the session scratchpad); nothing implemented · **Coordination:** EXO-631 · **Follows:** `2026-12-22-int8-blendshape-scale-recalibration.md`, `2026-12-18-int8-blendshape-9bit-lane-sim.md`

## Question

A tensor has one Codec9 scale, set by its loudest value. Quiet values then get few of the 255 steps (the operator's "MP3 effect"). Can two roles be separated: a palette index that says *which distribution* (the scale), and the Codec9 code as the *needle* in it? Or is a second, residue code the better answer?

## Method

- **Graph:** FP32 Blendshape on the reference float kernels. Every int8 activation is rounded onto a Codec9 grid (±255, symmetric, exact zero); weights are int8 per channel. Input at fixed face radius 100.
- **Palette:** 256 fixed scales, eight per octave. The index is the smallest scale that holds the block's maximum.
- **Static scales** are calibrated on 481 faces. **Tested** on 152 SDXL faces not among them (f64 oracle) and 34 fixture rows (FP32 oracle). Mean Pearson over the 52 scores, `compare9`.
- **Contract:** Codec9 is unchanged. Its only knobs are rounding and scale (`ndarray::hpc::codec9`), and `Codec9Runtime` already takes the scale at run time.

## The effect exists

With one scale per tensor, 17 % of all values fall under 10 of the 255 steps and 5 % round to zero (mean over 134 tensors). In 19 tensors more than half do. The worst are the squared differences in the layer norms, 62 to 77 %.

## Results

| activation reading | SDXL, 152 faces | mean error of a score | fixtures, 34 rows | bytes per value |
|---|---|---|---|---|
| int8, one scale per tensor | 0.9876 | 0.0106 | 0.9973 | 1 |
| Codec9, one scale per tensor (today) | 0.9898 | 0.0089 | 0.9986 | 1.125 |
| Codec9, palette per channel, static | 0.9903 | 0.0085 | 0.9990 | 1.125 |
| Codec9, palette per position, static | 0.9938 | 0.0079 | 0.9993 | 1.125 |
| **Codec9, palette per 64-lane register, chosen live** | **0.9952** | **0.0063** | 0.9988 | 1.141 |
| the same, power-of-two scales only | 0.9943 | 0.0072 | 0.9987 | 1.141 |
| Codec9 plus a Codec9 residue, one scale per tensor | 0.9981 | 0.0044 | 0.9995 | 2.25 |
| ceiling: float activations, int8 weights | 0.9981 | 0.0044 | 0.9995 | – |
| control: channel scales shuffled | 0.363 | 0.109 | 0.454 | – |

Bytes per value leave out the static scale indices, which are stored once per model (one per value position in the "per position" arm).

- **Register palette against today:** +0.0054 [+0.0027, +0.0092] on SDXL (block bootstrap), better on 132 of 152 faces. That is 65 % of the gap to the ceiling for 1 extra byte per 64 values. On the fixtures the gain is small, +0.0003 [0.0000, +0.0005].
- **Residue closes the whole gap** and doubles the bytes. The int8 weights are then the limit.
- **Fixing only the loudest place is not enough.** The register palette on the eight squared-difference tensors alone gives +0.0013 of the 0.0083 gap. The loss is spread over the graph.
- **Power-of-two scales** (a shift instead of a multiply) keep most of the gain when used everywhere (+0.0045), but are worse than today when used on the squares only (−0.0029).

## Reading

- **Palette and residue answer different questions.** The palette restores the right step for a block; the residue adds digits. TurboVec's quantizer makes a similar split: per-coordinate calibration, then codes.
- **For linear operators** a register's scale factors out of its dot product. Sums across registers need their scales aligned first. In the layer norm one row is 64 values, exactly one register.
- **For nonlinear operators** a Codec9 table is valid for one scale only (`codec9.rs`, module docs). With a scale palette the table becomes `LUT[scale index, magnitude]`, 256 × 256 bytes. WORKING-MODEL, not built.
- **The residue pair is two numbers, not one wider scalar** (#1336). It is admissible where the operator distributes over the sum; nonlinear operators would need another route. The simulation adds the two before every operator, so it shows the numeric ceiling, not an admitted kernel.

## OPEN

- Integer kernels, their speed, and the exact alignment rule across registers. The simulation computes in float between roundings.
- Whether this holds for the landmark model and the EasyOCR recognizer.
- Loud and important are not the same: `2026-10-22-pal256-salience-mp3-probe.md` shows a quiet value can be the only discriminating one. The error of rare expressions was not examined separately.
