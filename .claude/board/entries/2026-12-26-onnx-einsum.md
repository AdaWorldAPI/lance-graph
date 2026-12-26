## 2026-12-26 — ONNX `Einsum` reads its operands in place

**Status:** MEASURED. **Scope:** `lance-graph-onnx`, `tract-harvest-probe`, ndarray #473.

- Split: the maths is `ndarray::simd::Einsum`; `lance_graph_onnx::nn::Einsum` adds the one ONNX rule numpy does not have (`...` has the same width in every operand); the admission is field 81, registry version 11.
- A diagonal, a transpose and a broadcast are strided views. Sums run in f64 on the exact-product kernel and narrow to f32 once.
- Oracle: four graphs in `fixtures/ops` (attention, diagonal, ellipsis, three operands) against ONNX Runtime 1.32, largest difference 1.0e-7 of the largest output.
- 46 operators registered; 117 of Tract's 163 missing.
- The equation syntax and the left-to-right order are Burn's `burn-einsum`; its execution reshapes and copies at each step and was not taken.

**OPEN:** a batch of plain dot products (`bi,bi->b`) is not vectorized over the batch. f32 only.
