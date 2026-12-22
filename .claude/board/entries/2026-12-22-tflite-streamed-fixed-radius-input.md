# Built: landmarks streamed into the int8 Blendshape at a fixed face radius

**Date:** 2026-12-22 · **Status:** TEST-PINNED (`crates/lance-graph-tflite/src/landmarks.rs`, `tests/blendshape_int8.rs`) · **Coordination:** EXO-631 · **Measurements behind it:** PR #2455.

## What exists

- **`Landmarks`** borrows the landmark lane (packed, or with a stride and a pointer table into a larger mesh). `frame()` folds the centroid and mean radius over it.
- **`Landmarks::write_codes`** writes each coordinate once, as its int8 code, with the face placed at a `FixedRadius`. There is no gathered or rescaled landmark copy. It reports how many codes saturated, and refuses non-finite or coincident landmarks.
- **`Prepared::landmark_input`** does the same on the graph input's own grid. The input register is the one landmark buffer it allocates.

The caller supplies the placement the export was calibrated at, because the model file does not record it.

## Results

| input (mean Pearson, reference kernels) | r30 | r75 | r120 |
|---|---|---|---|
| pinned export, fixture rows 33..66, streamed at radius 74.5 | 0.996 | 0.996 | 0.996 |
| pinned export, same rows, quantized as they are | 0.982 | 0.996 | 0.466 |

- The first two rows are the ignored test's output against LiteRT's float scores.
- The fixed-radius export from #2455 scores 0.9877 through this API on the 152 held-out SDXL faces, native and rescaled to 30 and 120 px. That equals the probe.
- Input step per face (146 landmarks, best of 200, one machine): about 1.4 µs, against 0.7 µs for plain quantization of the same lane.

## OPEN

- No consumer calls it yet, and the tests still pin the old export. The fixed-radius export is not in any repository.
