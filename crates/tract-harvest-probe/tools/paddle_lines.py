"""Prepare many lines for the PaddleOCR polyfill and run ONNX Runtime on them.

usage: python3 -I tools/paddle_lines.py OUTDIR LINE.pgm [LINE.pgm ...]

For each line: the PaddleOCR preprocessing (height 48, natural width
ceil(48 w / h) rounded up to 8, normalised to [-1, 1], grey replicated to
three channels, right-padded with zeros), the model pinned to that width and
converted to opset 13 (one model file per distinct width), the ORT reference
logits (graph optimisation disabled), and a job line for
`examples/paddle_recognize.rs`. Needs the model and dictionary that
`fetch_paddle_rec.py` downloads (sha256-pinned).
"""
import os
import sys

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_paddle_rec as F  # noqa: E402  (same directory; pins, preprocessing, conversion)


def main():
    out = os.path.abspath(sys.argv[1])
    lines = sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    os.makedirs(F.OUT, exist_ok=True)  # the model/dictionary cache fetch_paddle_rec.py also creates
    model_bytes = F.fetch_model()
    dictionary = F.fetch_dict()
    sessions = {}
    jobs = []
    for path in lines:
        stem = os.path.splitext(os.path.basename(path))[0]
        x, width = F.preprocess(path)
        model_path = os.path.join(out, f"model_w{width}.onnx")
        if width not in sessions:
            m, input_name = F.pin_and_convert(model_bytes, width)
            data = m.SerializeToString()
            with open(model_path, "wb") as f:
                f.write(data)
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sessions[width] = (ort.InferenceSession(data, so, providers=["CPUExecutionProvider"]), input_name)
        sess, input_name = sessions[width]
        (y,) = sess.run(None, {input_name: x})
        x.astype("<f4").tofile(os.path.join(out, f"{stem}.in.f32"))
        np.ascontiguousarray(y.astype("<f4")).tofile(os.path.join(out, f"{stem}.ort.f32"))
        jobs.append(f"{stem}\t{model_path}\t{os.path.join(out, stem + '.in.f32')}\t{width}\t{os.path.join(out, stem + '.ours.f32')}\n")
    with open(os.path.join(out, "jobs.tsv"), "w") as f:
        f.writelines(jobs)
    with open(os.path.join(out, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(dictionary) + "\n")
    print(f"{len(jobs)} lines, {len(sessions)} distinct widths")


if __name__ == "__main__":
    main()
