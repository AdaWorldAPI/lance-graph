# 2026-12-04 — Three OCR lanes on native code: Tesseract LSTM, PaddleOCR ONNX, EasyOCR TFLite

**Status:** MEASURED (lab). **D-id:** D-TFLP-LAB-2. Follows D-TFLP-LAB-1 (#2299) and the PaddleOCR polyfill (#2296).

## Setup

Each lane runs through its own native path, never through an external runtime:

- **Tesseract:** tesseract-rs `LstmRecognizer::recognize_image_file`, plain and with the dictionary. This is the path that produced its golden line files; the runner reproduces all 7 byte for byte.
- **PaddleOCR:** latin PP-OCRv5 mobile rec through the `tract-harvest-probe` polyfill. Each line runs at its natural width (one pinned model per width). ONNX Runtime with optimization disabled runs on the same input as a check.
- **EasyOCR:** the w8a8 recognizer through `tflite-harvest-probe`, with the certified plan (double rounding everywhere, single for int8 FULLY_CONNECTED). The Rust preprocessing equals the oracle's `input.u8` byte for byte on all 9 strata.

Ground truth:

- **Lines:** the 70 text lines of tesseract-rs `corpus/pages/page_01..10`. They are cut by row projection and paired in order with `gt.txt`; every page gave exactly 7 bands for 7 lines.
- **Cells:** the 28 cells of `corpus/lab/lab_table_ruled`, cut from its ground-truth geometry.

CER is the summed Levenshtein edits over the summed ground-truth characters.

## Measured

Page lines (70 lines, 2,193 characters):

| lane | CER | exact lines |
|---|---|---|
| PaddleOCR (polyfill) | 0.0000 | 70/70 |
| Tesseract, dictionary | 0.0000 | 70/70 |
| Tesseract, plain | 0.0014 | 67/70 |
| EasyOCR (TFLite) | 0.0205 | 25/70 |

Table cells (28 cells, 184 characters):

| lane | CER | exact cells |
|---|---|---|
| PaddleOCR (polyfill) | 0.0000 | 28/28 |
| EasyOCR (TFLite) | 0.0054 | 27/28 |
| Tesseract, plain and dictionary (identical) | 0.0815 | 19/28 |

- **Paddle polyfill vs ORT, now on 98 inputs instead of 1:**
  - argmax equal at 5,633/5,633 steps on the lines and 567/567 on the cells;
  - largest logit difference 2.1e-4 on the lines and 5.9e-5 on the cells;
  - decoded text equal on all 98.
- **Tesseract errors:**
  - Lines: "A cool" → "Acool", 3 lines. The dictionary fixes all 3.
  - Cells: it drops the spaces around the dash in all 6 ranges ("13.5-17.5"), and reads `l` after a slash as `|` ("mmol/|", 3 cells). The dictionary changes nothing on the cells.
- **EasyOCR errors:**
  - Lines: 45 of the 70 lines end wrong. The full stop is read as `:` (most), `;`, `,`, " ." or dropped. Two lines read "w" as "W".
  - Cells: one spacing slip ("0.7 -1.3").
  - Whether the full-stop error is the model or a difference from EasyOCR's own preprocessing is not established.
- **Overlap:** no line or cell is wrong in all three lanes. A two-of-three line vote (two lanes agree → that text; otherwise PaddleOCR) is exact on 70/70 lines and 28/28 cells.

## Caveats

- The page corpus is clean, generated print with 38 distinct characters. Two lanes are perfect on it, so it separates the lanes weakly.
- **Crop placement moves the numbers.** On my earlier ad-hoc cell crops, PaddleOCR scored 27/28 and EasyOCR 23/28, with every slash dropped. On these geometry-based crops they score 28/28 and 27/28.
- The vote's fallback lane (PaddleOCR) is the best lane on both sets, which flatters the vote. Its agreement rate (67/70 lines, 27/28 cells) is the honest part.
- Only English sentences and numbers. No umlauts, and EasyOCR's charset has none.

## Open

- Whether EasyOCR's full stop error is model-intrinsic: run EasyOCR's own Python pipeline on the same lines.
- A harder set (Khasi-OCR-36K awaits the dataset authors' approval; noisy scans; umlauts).
- Wire the per-lane certification registers into the vote: a lane whose sites are all certified exact vs. one with only Related sites.
