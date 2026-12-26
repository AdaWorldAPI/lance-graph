## 2026-12-26 — ONNX `Gemm` runs on an f32 product that keeps every product bit

**Status:** MEASURED. **Scope:** `lance-graph-onnx`, `tract-harvest-probe`, ndarray #469.

- Split: the maths is `ndarray::simd::gemm_f32_wide`; the ONNX attributes, shape rules and refusals are `lance_graph_onnx::nn::Gemm`; the admission is one `Gemm` field in the probe registry. `blasgraph` is a sparse product over bit vectors and is not involved.
- Precision: an f32 x f32 product is exact in f64, so only the f64 `add_mul` sums round, then one narrowing. On one random 4x512 by 512x16 `Gemm` against exact rationals, that operation sequence gives the correctly rounded f32 on 64 of 64 outputs, ONNX Runtime 1.32 on 5 of 64.
- No operand is copied: a transpose and the broadcast of `C` are strided views.
- End to end: the small ReLU picture network's ONNX file, refused only on `Gemm` before, now loads unchanged. 200 of 200 validation images get ONNX Runtime's class; the largest output difference is 6.7e-6.
- `data/onnx_op_coverage.tsv` regenerated: 45 operators registered (it said 37), 118 of Tract's 163 missing.
- `d-onnx-native-v1` held `Gemm` back for the CompiledLinear identity defect. That defect is in approximate codebook tables of ndarray's Burn backend; this path has no codebook.

`MatMul` followed in the same pull request: `2026-12-26-onnx-row-folds-and-exact-matmul.md`.

**OPEN:** `Einsum` is next.
