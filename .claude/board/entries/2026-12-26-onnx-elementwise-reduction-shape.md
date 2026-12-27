## 2026-12-26 — 79 ONNX operators on ndarray's registers

**Status:** MEASURED. **Scope:** `lance-graph-onnx`, `tract-harvest-probe`, ndarray #475. **Card:** EXO-663.

- Split: the maths is `ndarray::simd` (`UnaryFn`, `ReduceFn`, `tensor_ops`); `lance_graph_onnx::elementwise` re-exports it with ONNX's names and defaults; the admission is registry version 12, fields after 81, so no earlier ordinal moves.
- BF16 and F16 are read in place, evaluated in f32 lanes and rounded once. One digest over all 65,536 values of both types and every function is the same on every backend.
- Oracle: 299 one-node graphs that cover each of the 147 new fields: 292 against ONNX Runtime 1.32, seven against the onnx package's reference evaluator where ONNX Runtime has no kernel for the type. 20 more are valid ONNX the probe has to refuse. An `Exact` field has to give the same bits, a `Bounded` one is within 4 ULP or 1.2e-7. Near 0 ONNX Runtime returns 0 where the result is not, for example `Elu(-1e-20)`. For `Gelu` with `tanh` and `Swish` it is up to 1.5e-6 from the exact value and ours is not, so those have a wider allowance.
- What the oracle found: `Shrink` and `ThresholdedRelu` give 0 for NaN; `Clip` without bounds clips infinity to the largest finite value; an omitted optional input shifts the arguments after it.
- 125 operators registered; 38 of Tract's 163 missing.

**OPEN:** the probe holds f32, i32, i64 and bool values only, so the BF16 and F16 paths are tested in ndarray, not through a graph. Normalizations, `Resize`, quantized, recurrent and control-flow operators are not in.
