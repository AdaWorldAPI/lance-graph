# Finding: the float parity kernels spent their time on addresses, not on arithmetic or allocation

**Date:** 2026-12-23 · **Status:** DONE — implemented in `crates/lance-graph-tflite/src/direct.rs` · **Crate:** `crates/lance-graph-tflite` (lab) · **Follows:** `2026-12-15-tflite-prepared-infer-allocation.md` (which located the index vectors) · **Consumer:** myth's Face Landmarker (EXO-640), whose only lane is this parity lane.

## Question

Is one FaceMesh V2 + Blendshape V2 pass slow because of the models' arithmetic, the heap memory allocated per frame, or the way operands are addressed?

## Measured before the change

- ADD took 25–28 % of FaceMesh V2 and PRELU 16–25 %. Both compute one flat index per output element with a division per dimension and write it to a `Vec<usize>` before the first addition.
- Convolution recomputed one address per filter tap and output channel, one channel at a time. Building with wasm `simd128` changed nothing, because no loop used a vector.
- Memory recycled between frames (a size-class free list as global allocator, same kernels) did not help: -9 % to +5 % natively, +1 % to +22 % in wasm, within this machine's noise. Allocation was not the bottleneck.

## Change

- `zip_map`: a broadcast walk over whole lines, reading both operands in place; only a line's start is an address. ADD, SUB, MUL, PRELU, LESS and the int8 ADD, SUB, MUL, DIV and SQUARED_DIFFERENCE use it. `binary_indices` is gone.
- `conv` / `depthwise`: sixteen output channels per tap on `ndarray::simd::F32x16`, four pixels at a time where the filter is inside the image. Product and sum stay separately rounded and in the reference order, one lane per channel. CONV_2D transposes sixteen channels' filter weights at a time into one reused block, on each call.
- PAD uses the existing `lance_graph_onnx::nn::pad`.

No API, option or lane changed; every caller of `Prepared::infer` gets it.

## Result (reported, not gates: this is the float oracle lane)

- **Bit-identical.** Every tensor of the three face models, old against new kernels in one binary: 4,888 of 4,888, natively and in wasm. The LiteRT `BUILTIN_REF` parity tests for detector, FaceMesh V2, Blendshape V2 and int8 Blendshape pass unchanged.
- **Speed**, FaceMesh V2 + Blendshape V2, one core, same binary: 7.6x natively (x86-64 baseline), 5.7x in wasm `simd128`. Myth's live camera page (headless Chromium, software GL, recorded clip as camera): 2.0 to 8.8 results per second.
- **Heap traffic** per call: FaceMesh V2 116.5 to 51.9 MB, Blendshape V2 10.7 to 6.2 MB, detector 18.0 to 10.8 MB. Peak live is unchanged (50.3 / 4.3 / 10.2 MB).
- **Disable runs:** a fused multiply-add, filter rows summed backwards and a line start that is not reset each fail the new unit tests.

Not run: `easyocr` and the Blendshape V2 float64 accuracy gate, whose fixtures are not on this machine.

## Open

- Peak live: `infer` still keeps every intermediate to the end; buffers reused across frames need a home first (see the earlier entry).
- The filter transpose could be prepared once instead of per call.
- With this change, recycled memory saved between 0 and 26 % in a prototype, depending on model and target and noisy; not measured on the final code.
- MAX_POOL, MEAN and TRANSPOSE still compute an address per element.
