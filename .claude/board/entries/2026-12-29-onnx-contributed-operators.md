# ONNX Runtime's contributed operators for language models (registry version 21)

**Status:** MEASURED against ONNX Runtime 1.32.0 (CPU), 20 one-node cases, 17 refusals.

`MatMulNBits`, `GatherBlockQuantized`, `SimplifiedLayerNormalization`,
`SkipSimplifiedLayerNormalization`, `GroupQueryAttention` and
`MultiHeadAttention` are in `lance-graph-onnx::contrib` and
`tract-harvest-probe/src/contrib_ops.rs`. The 4-bit product is
`ndarray::simd::matmul_blocks4_f32` (`_i8` where `accuracy_level` is 4), which
reads the codes in place; attention is `attention_f32`.

- A 28-layer 4-bit decoder (538 steps), its embedding and a vision encoder (758
  steps) resolve and run whole. Largest difference from ONNX Runtime: 7e-5 on
  logits up to 22, 4e-6 on image features up to 0.8, none on the embedding.
  Checked by hand; no model is in the repository.
- `SkipSimplifiedLayerNormalization` has the default epsilon 1e-12,
  `SimplifiedLayerNormalization` 1e-5.
- Against the f64 definition, ONNX Runtime's attention was off by up to 3e-7 in
  three cases, so attention is compared to within 5e-7.

**OPEN:** the decoder resolves with fixed input shapes only. With a symbolic
sequence length the shape subgraph stays UNKNOWN, so each length needs a plan.
**OPEN:** the 4-bit product runs on one thread.
**Fruit:** rows of a `MatMulNBits` on several threads; they do not depend on each other.
