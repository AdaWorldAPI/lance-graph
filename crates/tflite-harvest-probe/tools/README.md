# Fixtures for tflite-harvest-probe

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
