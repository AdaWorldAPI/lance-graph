## 2026-12-26 — LayerNorm and GELU fold row by row, and `MatMul` keeps every product bit

**Status:** MEASURED where a test or run is named. **Scope:** `tract-harvest-probe`, `lance-graph-onnx`, ndarray #469 and #472.

- `row_fold` groups f32 `Add`/`Sub`/`Mul`/`Div`/`Sqrt`/`Erf`, `Pow` by 2 and last-axis `ReduceMean` and runs the group one row (or one 512-element tile) at a time. Only a value read outside the group becomes an array. Every node keeps its own f32 operation, so the result has the same bits as running the nodes one by one, NaN payloads aside (`tests/row_fold.rs`, with a sweep over 400 random graphs).
- MiniLM-L6 (`model.onnx` sha256 `6fd5d72fe458`) folds into 6 GELUs of 6 nodes and 13 LayerNorms of 11 (local run, not a test). Values are dropped after their last reader, weights are read in place, and a run returns the graph outputs only.
- `MatMul` has a new field on `matmul_f32_batched_wide` (exact f64 products, `add_mul` sum, one narrowing). On the tiny fixture every output is the correctly rounded one; ONNX Runtime is up to 36 and 58 ULP away on the two products. The exactness is that of the products: where large terms cancel, the f64 sum can still lose a small one.
- Registry version 10 follows D-DT64-6 D5. A changed behaviour is a new field at the end; the field it replaces stays as it was and is hidden (`RETIRED`). That holds for `MatMul` and for `Pow`, whose old field kept the rank of `x` where a longer exponent shape raises it. Version 9 (merged with #2495 before the review's fixes) did not: it changed `MatMul` at its ordinal and put `Gemm` before the generated fields.
- Cost on MiniLM, one core of a shared AVX-512 Xeon, against `3d55c284a`, two sessions of four interleaved rounds. 1x16 takes about half the time or less and 1x128 about a quarter less. For the 8x64 batch the sessions disagree (one 0.68 to 0.99 of the time before, one 0.78 to 1.57), so no difference is claimed. With the same folds the f32 product was faster on that batch in all eight rounds, by a factor of 1.1 to 2.1.
- No work stealing and no per-thread copies: one core, folds and views only.

**Review:** a 5+3 council read #2495. It found the `Pow` rank error, checks no test reached, an error bound that was wrong under cancellation, and the edit in place of `MatMul`. Each is fixed in the follow-up with a test that was red without the fix, or is stated as a limit in the module it concerns.

**OPEN:** a register holds half as many f64 as f32, so the exact product costs more on one core; how close it can get is not measured. `Cast` f32 to bool is unregistered, so MiniLM needs its mask baked in. `Einsum` is next.
