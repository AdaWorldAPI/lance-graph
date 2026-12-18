# Design: Codec9 one-sided lanes read as `step · (code + 255)` — the 9th bit as resolution

**Date:** 2026-12-18 · **Status:** WORKING-MODEL (design) backed by a MEASURED simulation; nothing implemented · **Coordination:** EXO-631 · **Follows:** `2026-12-18-int8-blendshape-9bit-lane-sim.md` (its first OPEN item).

## The problem

- **One-sided tensors waste the sign.** A symmetric Codec9 lane (value = `step · code`, code in −255..=255, −0 = presence) spends its sign on tensors that are never negative. On those it has int8's step.
- **This graph has many of them.** In the closed int8 Blendshape, 57 of 134 activation tensors are one-sided by their export range (variances, RSQRT outputs, squared differences, the sigmoid output and others).

## The reading

- **Per-lane metadata, not a new codeword.** A lane declares `scale` plus a `side` ∈ {two-sided, ≥0, ≤0}.
  - Two-sided: value = `scale · code` (unchanged).
  - `≥0` over `[0, hi]`: `scale = hi/510`, value = `scale · (code + 255)`.
  - `≤0` mirrors it: value = `−scale · (255 − code)`.
- **The codeword is untouched.**
  - Storage is still a Codec9 signed code.
  - −0 is still presence (NEVER_TOUCHED), and is never read through the offset.
  - The sign bit is **not** re-read as a 9th magnitude bit, and no two codes are decoded into one widened scalar. Both are ruled out (#1336, tenant 19, the 256:256 correction in the face census).
  - The offset is fixed (255), unlike int8's arbitrary zero point, so the asymmetry glitch of −128..+127 does not come back.
- **The kernel operand is `m = code + 255` ∈ 0..=510:** a u8 magnitude plus one carry bit. It works like int8's `q − zp` with a constant offset.

## Measured (simulation, 302 SDXL rows, `compare9` vs the f64 oracle; method as in the 9-bit entry)

| lane | equal codes | max code diff | mean Pearson |
|---|---|---|---|
| int8, real kernels (signed SUM) | 38.49 % | 222 | 0.926 |
| Codec9 symmetric on every tensor | 40.30 % | 219 | 0.946 |
| asymmetric 9-bit on every tensor (the 9-bit ceiling) | 43.83 % | 172 | 0.978 |
| **Codec9: centered one-sided, symmetric two-sided** | **43.99 %** | **149** | **0.980** |

Centering only the one-sided lanes reaches the 9-bit ceiling. Two-sided lanes lose nothing by staying symmetric (zero stays exact).

## Cost per consumer (what a one-sided input costs each op that reads it in this graph)

| consumer (sites reading a one-sided tensor) | handling of the offset |
|---|---|
| MEAN 10, SUM 1 | `Σ m` over n slots: the offset is `255·n`, one constant per output; the same as int8's `zp·n` term |
| ADD 8, SUB 2 | the offsets combine into one constant in the output requant |
| CONV_2D 8 | `Σ W·255` folds into the bias. With SAME padding, out-of-image taps are skipped, so border outputs need their own folded bias (one per border class) |
| MUL 24 | multiply the `m` operands directly, like int8's `(q − zp)` before the product; no cross terms |
| RSQRT 8, SQRT 1, DIV 1 | table over the 511 codes of the centered domain. **Gap:** `ndarray::simd::lut9` holds odd tables only (`table[0] == 0`), and a centered domain is not odd, so this needs a general 511-entry row |
| RESHAPE 1, STRIDED_SLICE 1 | positional; the lane's metadata travels with it |

## OPEN

- **General LUT9 row.** The general (non-odd) 511-entry LUT9 row for nonlinear ops on centered lanes: is it a new ndarray table shape, or a declared reading of an existing one? Not checked beyond `lut9`'s odd contract.
- **Where `side` comes from.** From the export range (as simulated) or from a calibration pass. One-sided by range is not the same as one-sided by data; this was not measured separately.
- **Beyond 9 bits.** An earlier width sweep in this thread matched the FP16 twin only at about 13-bit activations, and the census lists the #1336 pair route (two bytes kept as addresses, a law read produces the next byte) as open. The helix `ResidueEdge` shape (anchor and residue as two bytes, compared through a 256×256 LUT, never summed) is the same pair shape. Unmeasured on this graph.
- **Fisher-z companding.** The helix Signed360 / Fisher-z idea (a companded 8-bit grid) is testable as a non-uniform arm in the same simulation. It has not been run.
