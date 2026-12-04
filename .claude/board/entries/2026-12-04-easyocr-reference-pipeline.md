# 2026-12-04 — EasyOCR's own pipeline on the same lines: the full-stop error is the model's

**Status:** MEASURED (lab). **D-id:** D-TFLP-LAB-2, open point "EasyOCR's own pipeline". Follows `2026-12-04-three-lane-ocr-cer.md`.

## Setup

- **Package:** `easyocr` 1.7.2 on CPU PyTorch 2.15, English model (`english_g2.pth`, detector `craft_mlt_25k.pth`). Script: `crates/tflite-harvest-probe/tools/easyocr_reference.py`.
- **Input:** the same 70 fixed line crops (tesseract-rs `corpus/pages/page_01..10`).
- **Runs:**
  - **E1:** `readtext`, the full EasyOCR pipeline: detector, boxes expanded by 10% of their height, contrast handling, recognizer.
  - **E2:** `recognize` on the whole crop: EasyOCR's own resize and padding, then its recognizer. By default EasyOCR quantizes the recognizer on CPU; **E2f** turns that off (`--float`).
  - **E3:** the exact tensor EasyOCR's `AlignCollate` hands its recognizer, right-padded to 800 with its last column, run through our native TFLite recognizer.

## Measured

All 70 lines:

| run | CER | exact | only the full stop wrong | full stop read as |
|---|---|---|---|---|
| ours: TFLite w8a8 + our preprocessing | 0.0210 | 24 | 44 | `:` 36, none 5 |
| E2 EasyOCR recognizer (CPU-quantized) | 0.0173 | 32 | 36 | `:` 30, none 4 |
| E2f EasyOCR recognizer, float | 0.0169 | 33 | 35 | `:` 30 |
| E1 EasyOCR detector + recognizer | 0.0306 | 12 | 32 | `:` 19, none 12 (+26 lines with other errors, e.g. a trailing `_`) |

E2 and E2f differ on 1 of 70 lines.

The 21 lines whose EasyOCR width is at most 800 (E3 is only valid there; the other 49 resize to 832–1,088 px, wider than the TFLite input):

| run | CER | exact | only the full stop wrong |
|---|---|---|---|
| ours | 0.0220 | 8 | 12 |
| E3 EasyOCR tensor → our TFLite | 0.0254 | 6 | 14 |
| E2 EasyOCR recognizer | 0.0271 | 5 | 15 |
| E1 full EasyOCR | 0.0441 | 1 | 12 (+8 other) |

## Findings

- **The full-stop error comes from EasyOCR's English recognizer.** EasyOCR's own code reads the final full stop as `:` on 30 of 70 lines, float or quantized. It is not caused by our TFLite port, the Qualcomm w8a8 export, or our preprocessing.
- **On lines that fit 800 px, our native path is not worse than EasyOCR's own:** 8 exact against 5 (E2) and 1 (E1).
- ⊘ **SUPERSEDED by `2026-12-04-easyocr-overlap-windows.md`:** removing the squeeze recovers only 2 of these lines; most of the gap is not the squeeze. Original claim: **The remaining gap is the 800 px squeeze.** EasyOCR's own pipeline keeps the aspect ratio at height 64, so 49 of 70 lines come out wider than 800 px. The TFLite model has a fixed `[1, 64, 800, 1]` input, so we squeeze those lines to 800. On those 49 lines E2 has 27 exact lines and we have 16.
- **EasyOCR's detector hurts on single-line crops.** E1 is worse than E2 because detection splits or trims the crop and adds characters such as a trailing `_`.

## Open

- The 800 px squeeze: split wide lines into overlapping windows, or accept it. Only the second needs no change to the fixed-input model.
- None on the full stop: it is a property of this recognizer, and a lane vote already outvotes it.
