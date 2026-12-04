#!/usr/bin/env python3
"""Fixture for tests/paddle_rec.rs: the PaddleOCR latin_PP-OCRv5_mobile_rec
line recognizer (Apache-2.0) with ONNX Runtime outputs as the oracle.

Nothing here is committed. Fetched and derived files go to
fixtures/paddle_rec/ (gitignored). The model download is SHA-256 pinned; a
mismatch aborts. Run from the crate root with a grey or colour line crop
(PNG or PGM):

    python3 tools/fetch_paddle_rec.py path/to/line.png

Steps:
  1. fetch inference.onnx and the dictionary;
  2. read the line image, take W_line = ceil(48 * w / h) and
     W = W_line rounded up to a multiple of 8;
  3. pin the model input to [1, 3, 48, W] and convert the graph to opset 13;
  4. preprocess like PaddleOCR rec: grey, three identical channels, resize to
     (W_line, 48) bilinear, scale to [0, 1], (x - 0.5) / 0.5, right-pad with
     0.0 to W, layout [1, 3, 48, W] float32 little-endian;
  5. run ONNX Runtime with graph optimisation disabled;
  6. write model.onnx, input.f32, ort_out.f32, dict.txt, expected.txt (the
     greedy CTC text of the ORT output) and meta.json {"width": W, "steps": T},
     where T is the second dimension of the ORT output.
"""
import hashlib, json, math, os, sys, urllib.request
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

MODEL_URL = "https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx"
MODEL_SHA256 = "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498"
DICT_URL = "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/ppocrv5_latin_dict.txt"
HEIGHT = 48
OPSET = 13
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "paddle_rec")


def download(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def fetch_model():
    local = os.path.join(OUT, "inference.onnx")
    if not os.path.exists(local):
        with open(local, "wb") as f:
            f.write(download(MODEL_URL))
    data = open(local, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != MODEL_SHA256:
        sys.exit(f"inference.onnx: sha256 {got} != pinned {MODEL_SHA256}")
    return data


def fetch_dict():
    local = os.path.join(OUT, "dict.txt")
    if not os.path.exists(local):
        with open(local, "wb") as f:
            f.write(download(DICT_URL))
    text = open(local, "rb").read().decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [l[:-1] if l.endswith("\r") else l for l in lines]


def preprocess(path):
    """Returns (array [1, 3, 48, W] float32, W)."""
    img = Image.open(path).convert("L")
    w, h = img.size
    line_w = math.ceil(HEIGHT * w / h)
    width = -(-line_w // 8) * 8
    grey = np.asarray(img.resize((line_w, HEIGHT), Image.BILINEAR), dtype=np.float32) / 255.0
    grey = (grey - 0.5) / 0.5
    plane = np.zeros((HEIGHT, width), dtype=np.float32)
    plane[:, :line_w] = grey
    x = np.stack([plane, plane, plane])[None, :, :, :].astype(np.float32)
    return np.ascontiguousarray(x), width


def pin_and_convert(model_bytes, width):
    m = onnx.load_from_string(model_bytes)
    real = [i for i in m.graph.input if i.name not in {t.name for t in m.graph.initializer}]
    dims = real[0].type.tensor_type.shape.dim
    for d, v in zip(dims, [1, 3, HEIGHT, width]):
        d.ClearField("dim_param")
        d.dim_value = v
    # Output dims stay symbolic (the converter and the checker need a
    # shape field); ORT reports the concrete output shape.
    for v in list(m.graph.value_info):
        m.graph.value_info.remove(v)
    m = onnx.version_converter.convert_version(m, OPSET)
    onnx.checker.check_model(m)
    return m, real[0].name


def greedy_ctc(logits, dictionary):
    """logits [T, C]: index 0 is the blank, 1..C-2 the dictionary, C-1 a space."""
    classes = logits.shape[1]
    if classes != len(dictionary) + 2:
        sys.exit(f"{classes} classes but {len(dictionary)} dictionary lines")
    text, prev = [], 0
    for best in logits.argmax(axis=1):
        if best != prev and best != 0:
            text.append(" " if best == classes - 1 else dictionary[best - 1])
        prev = best
    return "".join(text)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: fetch_paddle_rec.py <line-image.png|pgm>")
    os.makedirs(OUT, exist_ok=True)
    model_bytes = fetch_model()
    dictionary = fetch_dict()
    x, width = preprocess(sys.argv[1])

    m, input_name = pin_and_convert(model_bytes, width)
    converted = m.SerializeToString()
    with open(os.path.join(OUT, "model.onnx"), "wb") as f:
        f.write(converted)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(converted, so, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {input_name: x})
    out = np.ascontiguousarray(out.astype("<f4"))
    if out.ndim != 3 or out.shape[0] != 1:
        sys.exit(f"unexpected ORT output shape {out.shape}")
    steps = int(out.shape[1])

    x.astype("<f4").tofile(os.path.join(OUT, "input.f32"))
    out.tofile(os.path.join(OUT, "ort_out.f32"))
    text = greedy_ctc(out[0], dictionary)
    with open(os.path.join(OUT, "expected.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump({"width": width, "steps": steps}, f)

    print("input", list(x.shape), "output", list(out.shape))
    print("onnxruntime", ort.__version__, "opset", OPSET)
    print("model sha256", hashlib.sha256(converted).hexdigest())
    print("text:", repr(text))


if __name__ == "__main__":
    main()
