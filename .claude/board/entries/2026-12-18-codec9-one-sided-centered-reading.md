# Rejected design: a centered (offset) Codec9 reading for one-sided lanes

**Date:** 2026-12-18 · **Status:** REJECTED-BY-CONTRACT (the measurement stands, labelled) · **Coordination:** EXO-631 · **Follows:** `2026-12-18-int8-blendshape-9bit-lane-sim.md`.

## Why it is rejected

- **The proposal.** Read one-sided lanes as `step · (code + 255)`, so that all 511 codes cover `[0, hi]`.
- **What that actually is.** An Asym mode with a fixed zero point of 255.
- **What the contract says.** `ndarray::hpc::codec9` (`codec9.rs:18-21`): *"Storage, polarity, Sym and NaN policy are intentionally NOT configurable. An Asym mode, a separate sign/validity plane, or an optional NaN policy would violate this contract. The only knobs are the nearest rounding mode and the scale."* The calibration must have `ZERO_POINT=0` (`codec9.rs:300`).
- **Codec9's 511 values are already the signed space.** The 9th bit is presence and polarity, not spare resolution.
- **The sanctioned way past ±255 is the carry.** `encode_checked` returns `Quantized9::Wide(i64)`: *"a wide path (an exact escape) can carry it, the way `abakus::pm` hands back a carry lane"* (`codec9.rs:175-187`).

## The measurement, kept and labelled

302 SDXL rows, `compare9` vs the f64 oracle; method as in the 9-bit entry.

| lane | contract | equal codes | mean Pearson |
|---|---|---|---|
| int8, real kernels (signed SUM) | — | 38.49 % | 0.926 |
| Codec9 symmetric, scale = max(\|lo\|, \|hi\|)/255 | valid | 40.30 % | 0.946 |
| centered offset reading on one-sided lanes | **forbidden (Asym)** | 43.99 % | 0.980 |

It shows what an asymmetric 9-bit grid would buy on this graph. It is not a Codec9 lane.

**Census, still useful for any route.** 57 of 134 activation tensors are one-sided by export range. Their consumers: MUL 24, MEAN 10, ADD/SUB 10, CONV_2D 8, RSQRT 8, and one each of SUM, SQRT, DIV, RESHAPE and STRIDED_SLICE.

## Also withdrawn

- **The Fisher-z companded arm, proposed and never run.** Quantizing in `arctanh` space materializes Fisher-z per element. Tanh stays normalized and is read through the admitted LUT8 / LUT9 / LUT[a,b] substrate only. The face census invariant says the same: "never a Fisher-z roundtrip to float".

## OPEN

- Within the contract, more precision comes from the carry (`Quantized9::Wide` / the `abakus::pm` carry lane), or from the pair route: two bytes kept as addresses, a law read producing the next byte (#1336, tenant 19; helix `ResidueEdge` has the same shape). Neither has been measured on this graph.
