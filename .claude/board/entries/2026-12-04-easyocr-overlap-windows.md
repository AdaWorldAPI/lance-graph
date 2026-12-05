# 2026-12-04 — EasyOCR TFLite: wide lines in overlapping windows

**Status:** MEASURED (lab). **D-id:** D-TFLP-LAB-2, open point "800 px squeeze". **Corrects** a finding in `2026-12-04-easyocr-reference-pipeline.md` (below).

## What changed

The EasyOCR TFLite recognizer has a fixed `[1, 64, 800, 1]` input. A line wider than 800 px at height 64 used to be squeezed into it.

`easyocr::recognize_line(.., Some(overlap))` now handles such lines differently:

- **No squeeze:** the line keeps its aspect ratio.
- **Windows:** it is read in 800-wide windows, with the last window aligned to the line's right end.
- **Stitching:** each output step is kept in the window that owns its input columns. Step t covers columns 4t..4t+8, and the seam is the midpoint of each overlap. The stitched steps are decoded with CTC once.

Lines that fit 800 px are unchanged. The capped path is one window of the capped resize, still byte-identical to the oracle input on all 9 strata. The squeeze run over the 70 lines reproduces the earlier output byte for byte.

## Measured

Same 70 fixed line crops; 49 are wider than 800 px at height 64 (up to 1,088).

| run, 49 wide lines | CER | exact | only the full stop wrong | other errors |
|---|---|---|---|---|
| squeeze (previous behaviour) | 0.0206 | 16 | 32 | 1 |
| windows, overlap 0, 64, 160 or 320 | 0.0200 | 18 | 28 | 3 |
| EasyOCR's own pipeline, float (`recognize`) | 0.0131 | 28 | 20 | 1 |

All 70 lines: squeeze CER 0.0210 / 24 exact; windows CER 0.0205 / 26 exact. The narrow lines are identical in both.

- **Overlap has no effect on this data.** Every wide line needs exactly two windows. With the last window aligned to the right end, any overlap up to 512 px yields the same two windows and the same seam.
- **New errors.** Windows introduce one seam error ("barked at the" → "barked a the") and two "w" → "W".

## Correction

`2026-12-04-easyocr-reference-pipeline.md` says the remaining gap to EasyOCR's own pipeline "is the 800 px squeeze". Measured here, removing the squeeze recovers 2 of those lines: 18 exact against 28 for EasyOCR's own float pipeline. Most of the gap is not the squeeze.

The remaining candidates, not separated yet:

- the w8a8 quantization of the Qualcomm export;
- EasyOCR's preprocessing (cv2 resize then PIL bicubic, versus our single bilinear resize).

## Open

- Separate the quantization from the preprocessing. Feed EasyOCR's own uncapped recognizer input through the windows into our TFLite model. That needs the `easyocr` reference environment again; it was removed for disk space.
- Seam placement: cut inside the gap between words instead of at the overlap midpoint.
