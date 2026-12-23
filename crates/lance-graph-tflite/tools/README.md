# Fixtures for lance-graph-tflite

The model and the oracle dumps are not committed (`fixtures/` is gitignored).
To rebuild them:

1. The model: EasyOCR recognizer, TFLite w8a8, Qualcomm AI Hub v0.68.0
   (model card: Apache-2.0).

   ```bash
   curl -L -o /tmp/easyocr.zip https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/easyocr/releases/v0.68.0/easyocr-tflite-w8a8.zip
   ```

   The zip's sha256 is `e657817c241f9605923bae2293ab29f565a7e113755f0f946a783c9b465a1f15`.
   Copy its `recognizer.tflite` (sha256
   `a6439adb2ef7967636c0417ac4029a31b0e48d90d1d1c7193c3b19e8424753fb`) to
   `fixtures/easyocr/recognizer.tflite`.

2. Input lines (grey PGM). The strata used for the measurements in the board
   entry are tesseract-rs `corpus/lines/img_{16,24,40,64,100}.pgm`, a crop of
   `corpus/pages/page_01.pgm` (rows 54..84, cols 42..343) named `line1`, and
   the first text line of `page_02..04.pgm` cut with `crop_lines.py`:

   ```bash
   python3 -I tools/crop_lines.py page_02.pgm /tmp/p02_ 1
   ```

3. The oracle: LiteRT (`ai_edge_litert`) with the reference kernels
   (`OpResolverType.BUILTIN_REF`) and `experimental_preserve_all_tensors`.
   It writes the preprocessed input, every main-graph tensor and the decoded
   text:

   ```bash
   python3 -I tools/oracle.py fixtures/easyocr/recognizer.tflite /tmp/p02_0.pgm fixtures/easyocr/p02_0
   ```

   It also prints how far the default (optimized) kernels are from the
   reference kernels; they are not the parity target.

Then `cargo test --release -- --include-ignored` and
`cargo run --release --example certify`.

## Closed int8 Blendshape V2

`tools/blendshape_int8_oracle.py MODEL CORPUS_DIR fixtures/blendshape_int8`
needs `ai_edge_litert` and `tflite`. MODEL is the closed int8 export pinned in
the script; its board entry is
`.claude/board/entries/2026-12-18-tflite-int8-kernels-blendshape.md`.
CORPUS_DIR is myth `tests/fixtures/blendshape-v2-oracle`. The script writes four
strata of every tensor, the corpus quantized to int8, and LiteRT's int8 outputs,
twice: from the reference kernels (`BUILTIN_REF`) and, under `opt/`, from the
optimized kernels without delegates. The SUM is certified against `opt/`,
because the reference SUM reads int8 data as `uint8_t`.
Then run `cargo test --release --test blendshape_int8 -- --ignored`.

The export fits one face size only. Feed it with `Prepared::landmark_input`
(`src/landmarks.rs`), which places each face at the radius the export was
calibrated at: `FixedRadius { radius: 74.5, centroid: [250.0; 2] }` for the
pinned export. The model file does not record that placement. The test
`streamed_landmarks_hold_their_accuracy_at_every_face_size` also needs
`fixtures/blendshape_v2`.

## Three-lane comparison (Tesseract LSTM, PaddleOCR ONNX, EasyOCR TFLite)

Ground truth: tesseract-rs `corpus/pages/page_01..10` (70 text lines; cut
with `crop_lines.py PAGE.pgm OUT/page_NN_ 100`, paired in order with the
page's `gt.txt`, kept only where the band count equals the line count) and
`corpus/lab/lab_table_ruled` (28 cells; `crop_cells.py`).

- **EasyOCR TFLite:** `cargo run --release --example recognize -- fixtures/easyocr/recognizer.tflite <lines...>`.
  This uses the certified plan (W1 everywhere, W2 for int8 FULLY_CONNECTED).
  `--check-preprocess fixtures/easyocr` checks the Rust preprocessing against
  every oracle `input.u8`.
- **PaddleOCR ONNX polyfill:** in `crates/tract-harvest-probe`, run
  `python3 -I tools/paddle_lines.py OUT <lines...>`, then
  `cargo run --release --example paddle_recognize -- OUT/jobs.tsv`.
  The first step pins one model per natural width and writes the ONNX Runtime
  logits beside our own.
- **Tesseract LSTM:** `tools/tess_runner.rs` is a `main.rs` for a stand-alone
  cargo project depending on tesseract-rs `crates/tesseract-ocr` and
  `crates/tesseract-core` by path. It calls `LstmRecognizer::recognize_image_file`,
  the path that produced tesseract-rs `corpus/golden/lines/*.txt`, or
  `recognize_image_file_with_dict` with `--dict`. Usage:
  `tess-runner <corpus/model> [--dict] <lines...>`, one `stem<TAB>text` line per image.
- **Score:** `python3 -I tools/score_lanes.py GT.tsv PADDLE_OUT tesseract=T.tsv easyocr=E.tsv ...`.
  It reports CER per lane, error overlap, the polyfill vs ORT comparison, and
  a two-of-three line vote.

## EasyOCR's own pipeline as a reference

`tools/easyocr_reference.py [--float] MODEL_DIR OUT_DIR <lines...>` needs
`pip install easyocr` (CPU PyTorch is enough). It writes:

- `e1_readtext.tsv`: the full EasyOCR pipeline, detector included.
- `e2_recognize.tsv`: EasyOCR's recognizer on the whole crop.
- One `<stem>.e3.pgm` per line: the exact tensor EasyOCR's recognizer receives, as an 800×64 image. `examples/recognize.rs` applies an identity resize to it, so EasyOCR's preprocessing can run on our native TFLite model.

`--float` turns off EasyOCR's default CPU quantization of the recognizer.
