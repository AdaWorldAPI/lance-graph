## 2026-12-26 — LayerNorm and GELU fold row by row, and `MatMul` keeps every product bit

**Status:** MEASURED. **Scope:** `tract-harvest-probe`, `lance-graph-onnx`, ndarray #469 and #472.

- `row_fold` groups f32 `Add`/`Sub`/`Mul`/`Div`/`Sqrt`/`Erf`, `Pow` by 2 and last-axis `ReduceMean` and runs the group one row (or one 512-element tile) at a time. Only a value read outside the group becomes an array. Every node keeps its own f32 operation, so the result is bit-identical to running the nodes one by one (`tests/row_fold.rs`).
- MiniLM folds into 6 GELUs of 6 nodes and 13 LayerNorms of 11. Values are dropped after their last reader, weights are read in place, and a run returns the graph outputs only.
- `MatMul` moved from `matmul_f32_batched` (f32, rounds at every step) to `matmul_f32_batched_wide` (exact f64 products, `add_mul` sum, one narrowing). On the tiny fixture it equals the correctly rounded result on every output; ONNX Runtime is up to 36 and 58 ULP away on the two products. The old test pinned the distance to ONNX Runtime, which measured the wrong thing: both rounded alike.
- Cost on MiniLM, one core, four interleaved rounds, against `main` before the change: 1x16 about half the time, 1x128 about a quarter less, 8x64 between 1 % and 32 % less. The exact product itself is not free: with the same folding, the f32 product is still about a third faster on the 8x64 batch.
- No work stealing and no per-thread copies: one core, folds and views only.

**OPEN:** f32 lanes hold half as many f64, so an exact product cannot reach f32 speed on one core. `Cast` f32 to bool is unregistered, so MiniLM needs its mask baked in. `Einsum` is next.
