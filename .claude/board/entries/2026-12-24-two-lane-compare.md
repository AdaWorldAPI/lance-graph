# Built: mask-risc compares two lanes of a table row by row

**Date:** 2026-12-24 · **Status:** TEST-PINNED (`crates/lance-graph-mask-risc/tests/lane_compare.rs`, `tests/no_alloc.rs`)

`Pred::GtI32Lanes`, `GeI32Lanes` and `EqI32Lanes` compare two `i32` lanes. `<` and `<=` are the same with the lanes swapped; `!=` is `AndNot { a: gate, b: equal }`; plain `Not` is right only without a gate, because it would set the excluded rows. They lower to `*_i32_pair_to_mask`, which `ndarray::simd` already exported. The compare visits every row whatever the gate; the gate costs one more `and`, and the histogram counts it.

Until now a rule such as `temp < target` needed one equality and one compare per distinct value of `target`.

## Measured (65,536 rows, 80 % present, gated count, reported, not gates)

| distinct values of `target` | lane pair | one compare per value | plain loop |
|---|---|---|---|
| 1 | 16 µs | 116 µs | 207 µs |
| 8 | 10 µs | 454 µs | 198 µs |
| 32 | 10 µs | 1,865 µs | 202 µs |

Bringing a kept plane up to date for one 256-row block takes 0.2 to 0.3 µs.

## OPEN

- `u32` lanes, and the front ends: `lance-graph-r2il` and `lance-graph-quack` still lower only a lane against a constant.
- A missing value is the caller's to exclude: pass both presence planes ANDed as the gate.
