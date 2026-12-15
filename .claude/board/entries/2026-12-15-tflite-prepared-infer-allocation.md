# Finding: heap traffic of one `Prepared::infer` call in lance-graph-tflite (model-agnostic receipt)

**Date:** 2026-12-15 · **Status:** OPEN — measured; no design proposed · **Crate:** `crates/lance-graph-tflite` (lab) · **Coordination:** Linear EXO-640 (consumer boundary for myth), EXO-631 (numerics). **Instrument:** `crates/lance-graph-tflite/tests/prepared_alloc.rs` (`#[ignore]`, models via `PREPARED_ALLOC_MODELS`).

## Provenance and what was discarded

The first measurement came from a face-specific facade (`FaceDetector`, `FaceMesh`, `Blendshapes`, pinned model specs) built on the earlier approval. The operator superseded that approval the same day: a face is consumer configuration, not a TFLite concept, and any expansion of `Prepared` must be model-agnostic (DECISION recorded on EXO-640). The facade was never committed or pushed; its files were moved out of the repository. What survives is the method: a counting global allocator around one `Prepared::infer`, now generic (any model, f32 inputs filled with 0.5).

## Method

- Counting `GlobalAlloc` over `System`, four separate quantities per call:
  - **allocation count:** `alloc` + `realloc` calls;
  - **cumulative bytes:** bytes requested by those calls (allocation traffic);
  - **peak live:** highest live heap above the pre-call baseline;
  - **retained:** live heap after the call (outputs dropped) minus before, net of the input `infer` consumes and frees.
- Per operator type: an observing `Hook` (no kernel replaced) takes the counter delta between consecutive `observe` calls. The first operator also carries the interpreter's set-up allocations.
- Lane: `Config::parity(Rounding::Double)` (LiteRT `BUILTIN_REF` float, the oracle lane). One warm-up call, then the measured call. Two runs, identical numbers.
- Witness models: the three face_landmarker float16/1 members (SHA-256 `b4578f35…`, `c7d54204…`, `4f36dded…`). They are conformance witnesses, not an API.

## Result (MEASURED)

| model | operators | allocations | cumulative | peak live | retained |
|---|---|---|---|---|---|
| detector | 164 | 1,382 | 18.0 MB | 10.2 MB | 519 B |
| FaceMesh V2 | 471 | 4,047 | 116.5 MB | 50.3 MB | 514 B |
| Blendshape V2 | 182 | 1,859 | 10.7 MB | 4.4 MB | 1,781 B |

By operator type (sites / allocations / cumulative):

- **detector:** Add 16 / 192 / 9.22 MB · Conv2d 21 / 126 / 2.31 MB · Relu 17 / 102 / 2.24 MB · DepthwiseConv2d 16 / 96 / 1.68 MB · Pad 11 / 99 / 1.36 MB · **Dequantize 74 / 519 / 0.65 MB** · Concatenation, MaxPool2d, Reshape ≤ 0.3 MB.
- **FaceMesh V2:** **Add 34 / 408 / 45.00 MB · Prelu 69 / 690 / 43.66 MB** · Conv2d 72 / 432 / 14.58 MB · **Dequantize 251 / 1,758 / 7.32 MB** · DepthwiseConv2d 34 / 204 / 4.51 MB · Pad, MaxPool2d, Reshape, Logistic ≤ 0.9 MB.
- **Blendshape V2:** Mul 26 / 311 / 3.00 MB · Dequantize 49 / 341 / 2.72 MB · Add 24 / 280 / 2.01 MB · SquaredDifference 8 / 112 / 1.20 MB · Conv2d 19 / 114 / 1.02 MB · Transpose 10 / 110 / 0.61 MB · the rest ≤ 0.1 MB.

The earlier facade figures (1,220 / 18.2 MB, 3,580 / 117.3 MB, 1,677 / 10.7 MB) measured a different window: they included the facade's input and output copies and excluded allocations made before the first observe. They agree in magnitude.

## Reading

- **This is traffic, not a leak:** retained is 0.5–1.8 KB per call; peak live is 41–57 % of the cumulative bytes.
- **Elementwise ops dominate the large model:** in FaceMesh V2, Add and Prelu make 76 % of the bytes (88.7 of 116.5 MB), roughly 1.3 MB per Add site and 0.6 MB per Prelu site, with 6–12 allocations per site.
- **Dequantize runs on every call in the parity lane:** 74 / 251 / 49 sites re-widen FP16 constants each inference (0.65 / 7.32 / 2.72 MB). Its result is constant per model. `exec.rs` folds these at prepare time only for the improved lanes.
- **Extrapolation, not measured:** the three models together make 7,288 allocations and 145.2 MB per pass. At 60 passes per second that would be about 437,000 allocations and 8.7 GB of allocation traffic per second.

## Open

- Which intermediates genuinely need materialisation, which are views or aliases, and what the 6–12 allocations per elementwise site are. A read of `kernels.rs`, `exec.rs`, `resident.rs`, OGAR `hotplug.rs`, the DT64 `BindStore` / `borrow_all` and the ndarray borrowed-output primitives is running; it will be recorded here. No scratch arena, allocator abstraction or runtime is proposed until that read answers whether the resident architecture already covers part of it.
- Every figure is the parity lane only. The improved lane (prepare-time FP16 folding) and the coded lanes are not measured.
