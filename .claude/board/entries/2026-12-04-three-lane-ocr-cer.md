# 2026-12-04 — Three OCR lanes on native code: Tesseract LSTM, PaddleOCR ONNX, EasyOCR TFLite

**Status:** MEASURED (lab). **D-id:** D-TFLP-LAB-2. Follows D-TFLP-LAB-1 (#2299) and the PaddleOCR polyfill (#2296).

## Setup

Each lane runs through its own native path, never through an external runtime:

- **Tesseract:** tesseract-rs `LstmRecognizer::recognize_image_file`, plain and with the dictionary. This is the path that produced its golden line files; the runner reproduces all 7 byte for byte.
- **PaddleOCR:** latin PP-OCRv5 mobile rec through the `tract-harvest-probe` polyfill. Each line runs at its natural width (one pinned model per width). ONNX Runtime with optimization disabled runs on the same input as a check.
- **EasyOCR:** the w8a8 recognizer through `tflite-harvest-probe`, with the certified plan (double rounding everywhere, single for int8 FULLY_CONNECTED). The Rust preprocessing equals the oracle's `input.u8` byte for byte on all 9 strata.

Ground truth:

- **Lines:** the 70 text lines of tesseract-rs `corpus/pages/page_01..10`. They are cut by row projection and paired in order with `gt.txt`; every page gave exactly 7 bands for 7 lines. Each band is grown until its rows hold no ink, so no crop has ink touching an edge. The first cut did not do this, and 23 of 70 crops lost the bottom rows of the full stop and the descenders; the numbers below are from the fixed crops.
- **Cells:** the 28 cells of `corpus/lab/lab_table_ruled`, cut from its ground-truth geometry.

CER is the summed Levenshtein edits over the summed ground-truth characters.

## Measured

Page lines (70 lines, 2,193 characters):

| lane | CER | exact lines |
|---|---|---|
| PaddleOCR (polyfill) | 0.0000 | 70/70 |
| Tesseract, dictionary | 0.0005 | 69/70 |
| Tesseract, plain | 0.0014 | 67/70 |
| EasyOCR (TFLite) | 0.0210 | 24/70 |

Table cells (28 cells, 184 characters):

| lane | CER | exact cells |
|---|---|---|
| PaddleOCR (polyfill) | 0.0000 | 28/28 |
| EasyOCR (TFLite) | 0.0054 | 27/28 |
| Tesseract, plain and dictionary (identical) | 0.0815 | 19/28 |

- **Paddle polyfill vs ORT, now on 98 inputs instead of 1:**
  - argmax equal at 5,317/5,317 steps on the lines and 567/567 on the cells;
  - largest logit difference 2.1e-4 on the lines and 5.9e-5 on the cells;
  - decoded text equal on all 98.
- **Tesseract errors:**
  - Lines: "A cool" → "Acool" and "A cat" → "Acat", 3 lines. The dictionary fixes 2 of them.
  - Cells: it drops the spaces around the dash in all 6 ranges ("13.5-17.5"), and reads `l` after a slash as `|` ("mmol/|", 3 cells). The dictionary changes nothing on the cells.
- **EasyOCR errors:**
  - Lines: on 44 of the 70 lines the only error is the final full stop, read as `:` (36), dropped (5), `;`, " ." or ":.". Two lines read "w" as "W".
  - Cells: one spacing slip ("0.7 -1.3").
  - **The full-stop error depends on the crop.** A white margin added around the fixed crops changes it:

    | extra margin | exact lines | only the full stop wrong | other errors |
    |---|---|---|---|
    | none | 24 | 44 | 2 |
    | +4 px | 42 | 25 | 3 |
    | +8 px | 16 | 20 | 34 |
    | +12 px | 4 | 8 | 58 |
    | +16 px | 4 | 16 | 50 |

    A small margin removes about half the full-stop errors; a larger one adds new errors (for example a leading `~`). Even at the best margin, 25 lines still end in `:` or nothing. EasyOCR's own pipeline (detector boxes expanded by 10% of their height, contrast adjustment) was not run, so how much of the rest is the model is open.
- **Overlap:** no line or cell is wrong in all three lanes. A two-of-three line vote (two lanes agree → that text; otherwise PaddleOCR) is exact on 70/70 lines and 28/28 cells.
- **Between the clipped and the fixed cut:** PaddleOCR (70/70) and plain Tesseract (67/70) are unchanged, and read the clipped full stops correctly. Tesseract with the dictionary moves from 70/70 to 69/70 ("Acool" stays on one line). EasyOCR moves from 25 to 24 exact lines; its large changes come from the margin, not from the clipping.

## Caveats

- The page corpus is clean, generated print with 38 distinct characters. Two lanes are perfect on it, so it separates the lanes weakly.
- **Crop placement moves the numbers.** On my earlier ad-hoc cell crops, PaddleOCR scored 27/28 and EasyOCR 23/28, with every slash dropped. On these geometry-based crops they score 28/28 and 27/28.
- The vote's fallback lane (PaddleOCR) is the best lane on both sets, which flatters the vote. Its agreement rate (67/70 lines, 27/28 cells) is the honest part.
- Only English sentences and numbers. No umlauts, and EasyOCR's charset has none.

## Open

- How much of EasyOCR's full-stop error remains with its own preprocessing: run EasyOCR's Python pipeline (detector margin, contrast adjustment) on the same lines.
- A harder set (Khasi-OCR-36K awaits the dataset authors' approval; noisy scans; umlauts).
- Wire the per-lane certification registers into the vote: a lane whose sites are all certified exact vs. one with only Related sites.
