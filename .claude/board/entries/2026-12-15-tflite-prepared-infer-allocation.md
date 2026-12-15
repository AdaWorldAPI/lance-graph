# Finding: heap traffic of one `Prepared::infer` call in lance-graph-tflite (model-agnostic measurement)

**Date:** 2026-12-15 · **Status:** OPEN — measured; no design proposed · **Crate:** `crates/lance-graph-tflite` (lab) · **Coordination:** Linear EXO-640 (consumer boundary for myth), EXO-631 (numerics). **Instrument:** `crates/lance-graph-tflite/tests/prepared_alloc.rs` (`#[ignore]`, models via `PREPARED_ALLOC_MODELS`).

## Provenance and what was discarded

The first measurement came from a face-specific facade (`FaceDetector`, `FaceMesh`, `Blendshapes`, pinned model specs) built on the earlier approval. The operator superseded that approval the same day: a face is consumer configuration, not a TFLite concept, and any expansion of `Prepared` must be model-agnostic (DECISION recorded on EXO-640). The facade was never committed or pushed; its files were moved out of the repository. What survives is the method: a counting global allocator around one `Prepared::infer`, now generic (any model, f32 inputs filled with 0.5).

## Method

- Counting `GlobalAlloc` over `System`, four separate quantities per call:
  - **allocation count:** `alloc` + `realloc` calls;
  - **cumulative bytes:** bytes requested by those calls (allocation traffic);
  - **peak live:** highest live heap above the pre-call baseline;
  - **retained:** live heap after the call (outputs dropped) minus live heap before the inputs were built, since `infer` consumes and frees them (data, shape vectors and the outer `Vec`).
- Per operator type: an observing `Hook` (no kernel replaced) takes the counter delta between consecutive `observe` calls. The first operator also carries the interpreter's set-up allocations.
  - The deltas land in a fixed register indexed by the builtin's position: three `[usize; 33]` arrays on the stack. There is no map, no name key and no allocation; a name is resolved only when printing.
  - Because the hook allocates nothing, all four totals are the interpreter's own.
- **Corrected after review on 2026-12-15:**
  - The first version keyed the deltas in a `BTreeMap` by a formatted name string. That is serialization, not the register shape (#2160 / #2332, which #2345 applies).
  - Its allocations were counted in the totals: one string per operator site, plus map nodes. The counts were inflated by 165 / 472 / 185, and retained read 0.6–1.9 KB.
  - An intermediate version also under-counted retained by adding back only the input data bytes.
  - The per-operator rows were never affected, because the hook's allocations fell outside the measured deltas.
- Lane: `Config::parity(Rounding::Double)` (LiteRT `BUILTIN_REF` float, the oracle lane). One warm-up call, then the measured call. Two runs, identical numbers.
- Witness models: the three face_landmarker float16/1 members (SHA-256 `b4578f35…`, `c7d54204…`, `4f36dded…`). They are conformance witnesses, not an API.

## Result (MEASURED)

| model | operators | allocations | cumulative | peak live | retained |
|---|---|---|---|---|---|
| detector | 164 | 1,217 | 18.0 MB | 10.2 MB | 0 B |
| FaceMesh V2 | 471 | 3,575 | 116.5 MB | 50.3 MB | 0 B |
| Blendshape V2 | 182 | 1,674 | 10.7 MB | 4.4 MB | 0 B |

By operator type (sites / allocations / cumulative):

- **detector:** Add 16 / 192 / 9.22 MB · Conv2d 21 / 126 / 2.31 MB · Relu 17 / 102 / 2.24 MB · DepthwiseConv2d 16 / 96 / 1.68 MB · Pad 11 / 99 / 1.36 MB · **Dequantize 74 / 519 / 0.65 MB** · Concatenation, MaxPool2d, Reshape ≤ 0.3 MB.
- **FaceMesh V2:** **Add 34 / 408 / 45.00 MB · Prelu 69 / 690 / 43.66 MB** · Conv2d 72 / 432 / 14.58 MB · **Dequantize 251 / 1,758 / 7.32 MB** · DepthwiseConv2d 34 / 204 / 4.51 MB · Pad, MaxPool2d, Reshape, Logistic ≤ 0.9 MB.
- **Blendshape V2:** Mul 26 / 311 / 3.00 MB · Dequantize 49 / 341 / 2.72 MB · Add 24 / 280 / 2.01 MB · SquaredDifference 8 / 112 / 1.20 MB · Conv2d 19 / 114 / 1.02 MB · Transpose 10 / 110 / 0.61 MB · the rest ≤ 0.1 MB.

The earlier facade figures (1,220 / 18.2 MB, 3,580 / 117.3 MB, 1,677 / 10.7 MB) measured a different window: they included the facade's input and output copies and excluded allocations made before the first observe. They are within 0.3 % of the corrected counts.

## Reading

- **This is traffic, not a leak:** retained is 0 B per call; peak live is 41–57 % of the cumulative bytes.
- **Elementwise ops dominate the large model:** in FaceMesh V2, Add and Prelu make 76 % of the bytes (88.7 of 116.5 MB), roughly 1.3 MB per Add site and 0.6 MB per Prelu site, with 6–12 allocations per site.
- **Dequantize runs on every call in the parity lane:** 74 / 251 / 49 sites re-widen FP16 constants each inference (0.65 / 7.32 / 2.72 MB). Its result is constant per model. `exec.rs` folds these at prepare time only for the improved lanes.
- **Extrapolation, not measured:** the three models together make 6,466 allocations and 145.2 MB per pass. At 60 passes per second that would be about 388,000 allocations and 8.7 GB of allocation traffic per second.

## Where the traffic comes from, and what existing surfaces cover it

This is a read of `exec.rs`, `kernels.rs`, `improved.rs`, `resident.rs`, `lanes.rs` and `registered.rs` in lance-graph-tflite, plus `lance-graph-contract/src/hotplug.rs`, `lance-graph-dt64` (`BindStore`, `LaneBinding::borrow_all`), `lance-graph-onnx/src/nn.rs` and ndarray `d06a8d4`. An Opus subagent did the read; the full report with file:line is in the session scratchpad. Claims marked VERIFIED-IN-CODE were re-read by the orchestrator. No design is proposed here.

- **Index vectors (VERIFIED-IN-CODE, `kernels.rs:168-203`):**
  - `broadcast_index` builds one `usize` per output element plus two stride vectors.
  - Element-wise binary ops build one for each operand (`binary_indices`); Prelu builds one for α.
  - That is about 16 of every 20 bytes per element for Add and 8 of 12 for Prelu: roughly 36 of Add's 45 MB and 29 of Prelu's 43.7 MB in FaceMesh V2.
  - A stride walk that reads the operands in place avoids it. `lance-graph-onnx`'s `nn::walk` / `broadcast_pair` already do that, and ndarray's `vml::vsadd` / `vsmul` write into a caller-provided view.
- **Interpreter overhead (VERIFIED-IN-CODE, `exec.rs:169-256`):**
  - Every operator site pays 4 allocations: the `decoded` vector (built even when nothing is resident), `ins`, `out_t`, and the kernel's result vector.
  - Kernels add 8 for Add, 6 for Prelu, and 2 for Relu and Conv2d, which matches the measured 12 / 10 / 6 / 6 per site.
- **Lifetimes (VERIFIED-IN-CODE, `exec.rs:169-191`):**
  - `vals` keeps every intermediate until the subgraph ends, and graph outputs are cloned out.
  - Peak live (10.2 / 50.3 MB) is therefore close to all intermediates held at once, not a working set.
  - No last-use table exists. One can be derived at prepare time from `Op.inputs`, next to the existing per-site `Prepared::skip`.
  - Only `infer` can free early; `run` must keep every tensor for certification.
- **Parity Dequantize:**
  - It copies the binary16 bits into a new `Vec<F16>` only to change the type, then widens them (VERIFIED-IN-CODE, `kernels.rs:286-292`).
  - It runs on every call because the prepare-time fold applies only to improved lanes (`exec.rs:86`), and the registered parity run refuses any preparation that skipped sites (VERIFIED-IN-CODE, `registered.rs:240-245`).
  - Folding it in parity is therefore a question about that contract, not a code fix (OPEN).
- **Retained:** 0 B in a pass with the non-allocating `Reference` hook. The 0.6–1.9 KB reported earlier was the attributing hook's own map, which was alive at the measurement point. Nothing to fix in the interpreter.
- **Existing resident and binding surfaces (subagent read):**
  - `Resident9` is an int8 storage format whose kernels still allocate their outputs, so it does nothing for these f32 models.
  - `Prepared.constants` and `LaneHook`'s cached transposed FC weights already keep prepared operands across calls.
  - OGAR `hotplug.rs` declares classids and capabilities but binds no operands and holds no buffers.
  - DT64 `BindStore` has the shape of a prepared behaviour with operands bound by field position, but executes nothing. Registering a model graph as a method is open (`dt64/src/tflite.rs:29-30`).
  - `LaneBinding::borrow_all` borrows source-owned lanes, read-only, and a binding can be reused across calls: it can serve operands, not outputs.
  - ndarray has borrowed-output kernels for add, mul, f16→f32 and axpy / add_mul, but none were found for conv, depthwise, Prelu, Pad or Relu (OPEN).

**What has a home and what has none:**

| quantity | reducible within existing surfaces | no home yet |
|---|---|---|
| allocation count | the 4 interpreter allocations per site and the index vectors (`exec.rs`, `kernels.rs`) | the shape vector per `Value` |
| cumulative bytes | the index vectors (about 65 of FaceMesh's 116.5 MB) | parity Dequantize (contract question) |
| peak live | freeing at last use (`Prepared` + `infer`'s `vals`) | writing an output into a dead tensor's buffer: `Hook::replace`, `kernels::eval` and the `nn` kernels all return owned values, DT64 borrows are read-only, hotplug holds no storage |
| retained | nothing to do | — |

## Open

- Whether output storage should ever be borrowed, and if so where it lives. No existing surface holds it; nothing is proposed.
- Whether parity-lane Dequantize may be folded at prepare time without weakening the registered parity contract.
- The improved lane and the coded lanes are not measured; every figure here is the parity lane.
- The subagent counts per site come from reading the code against the measured totals; no per-kernel allocation trace was run.
