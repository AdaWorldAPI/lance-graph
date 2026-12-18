# Finding: lance-graph-tflite's int8 SUM follows LiteRT's optimized kernel, not the BUILTIN_REF uint8_t defect

**Date:** 2026-12-18 · **Status:** MEASURED — shipped in the PR that adds this entry · **Coordination:** EXO-631 · **Follows:** `2026-12-18-int8-blendshape-accuracy-loss-sites.md` (its first OPEN item).

## Decision

**DECISION (operator, 2026-12-18):** parity with LiteRT means the functions an op is defined to compute, so a model runs as it does on LiteRT. It does not mean reproducing a defect.

**SCOPE:** `kernels_i8::reduce_i8`, SUM.

**BASIS:** `reduce.cc` `QuantizedMeanOrSum<int8_t, kReference>` hands int8 data to the kernel as `uint8_t`. The optimized path (`optimized/reduce.h:507-516`, LiteRT's default kernel) reads int8.

**REVISIT WHEN:** a LiteRT release changes either path.

## What changed

- **SUM:** our int8 SUM is now the optimized kernel: `round(sum · s_in/s_out − zp_in · scale · n) + zp_out` in f32, clamped to int8. MEAN keeps the reference fixed-point path, which reads int8 correctly.
- **Oracle tool:** `tools/blendshape_int8_oracle.py` writes a second oracle under `fixtures/blendshape_int8/opt/`, from `BUILTIN_WITHOUT_DEFAULT_DELEGATES`.

## Measured

| check | result |
|---|---|
| sites vs `BUILTIN_REF` | 132/133; only the SUM (site 3) differs |
| sites vs the optimized kernels | SUM 1/1; CONV_2D 8/19 (the optimized conv rounds differently); every other op exact |
| every site | bit-exact against one of the two LiteRT kernel sets |
| whole graph, 4 strata | 116 tensors before the SUM equal `BUILTIN_REF`; the SUM output equals the optimized kernel's |
| resident Codec9 lane | equals the reference lane on 3484/3484 codes |
| 302 SDXL rows vs the f64 oracle (`compare9`) | equal codes 23.68 % → 38.50 %; mean Pearson 0.279 → 0.926, the same on both lanes |

## OPEN

- The rest of the int8 loss is resolution and range: the 1/256 output grid floor is 71 %, plus clipping at RSQRT outputs and the final logits. The 9-bit Codec9 carrier (±255, symmetric, explicit ±0) is the operator's direction for that. It has not been measured on this graph.
- The int8 NEG-as-`MUL(x, −1)` rewrite cannot negate code −128 (int8's asymmetric range). How often it clips on these rows is unmeasured.
