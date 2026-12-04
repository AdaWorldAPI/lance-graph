# 2026-12-04 — PaddleOCR line recognizer runs through the ONNX polyfill

**Status:** MEASURED (lab). **Crate:** `crates/tract-harvest-probe`.

## What changed

13 registry rows added (72 hand-written; 78 total): Identity (f32/i64/bool),
ReduceMean with an `axes` attribute, Slice i64, Squeeze i64, Flatten f32, Relu,
HardSigmoid, BatchNormalization (inference), GlobalAveragePool, AveragePool and
Conv (im2col on `ndarray::simd::matmul_f32_batched`, groups/depthwise, bias).
Float attributes are now listed only under an explicit rule.

## Model

PaddleOCR `latin_PP-OCRv5_mobile_rec` (ONNX, Apache-2.0, sha256
`7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498`), opset 7
converted to 13 with the input pinned to `[1,3,48,W]`. `tools/fetch_paddle_rec.py`
builds the fixture (gitignored) and the ORT reference.

## Measurements

- Triage before: 1,081 nodes, 345 unbound across 11 op types. After: 0 unbound.
- Fixture line (tesseract-rs `page_01`, line 1, natural width 488): logits
  max abs diff vs ORT 1.79e-6; argmax equal at all 61 steps; greedy CTC text
  identical ("The old clock ticked all night.").
- Preprocessing: a fixed width of 320 misreads the line; the natural width
  `ceil(48·w/h)` rounded up to 8 reads it exactly.
- Lab ruled table (28 cell crops from ground-truth geometry, recognition only):
  Paddle 27/28, EasyOCR TFLite w8a8 23/28; the error sets do not overlap.
  Tesseract was not run on the same crops.

## Falsifiers

- 9 unit tests on the new bodies (e.g. Conv that ignores padding gives a
  corner of 12 instead of 45; AveragePool `count_include_pad` changes only the
  corner).
- Disable run: HardSigmoid with `beta` zeroed turns
  `paddle_rec_logits_against_ort` and `paddle_rec_greedy_ctc_text_matches_ort`
  red (exit 101). Restored, both green.

## Open

- The end-to-end tests are `#[ignore]` and need the fetched fixture; CI does
  not run them.
- TFLite leaf for the EasyOCR recognizer (WHILE loops for the BiLSTMs) is not
  built.
- Three-lane comparison (Tesseract LSTM, Paddle ONNX, EasyOCR TFLite) by CER
  on the corpus is not run; same model in two formats is not an independent
  lane.
