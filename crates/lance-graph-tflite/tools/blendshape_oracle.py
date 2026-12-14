"""LiteRT reference-kernel oracle for MediaPipe Blendshape V2 (EXO-628 G2/C).
usage: python -I blendshape_oracle.py MODEL CORPUS_DIR OUTROOT
  MODEL       face_blendshapes.tflite (SHA-256 4f36dded...2d2082)
  CORPUS_DIR  myth tests/fixtures/blendshape-v2-oracle (inputs_67x146x2.f32, litert_67x52.f32)
Writes OUTROOT/model.tflite, OUTROOT/inputs_67x146x2.f32, OUTROOT/litert_67x52.f32 and, per
stratum, OUTROOT/s<NN>/ with every main-graph tensor as <index>.bin plus index.json
(the format of tools/oracle.py, read by fixtures::load_stratum)."""

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import tflite  # flatbuffer schema (pinned in the Blendshape-Bridge requirements)
from ai_edge_litert import interpreter as I

SOURCE_SHA = "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082"
# Published fixture, the NumPy-vs-LiteRT worst perturbation, closed eyes coarse / refined lids.
STRATA = [0, 41, 65, 66]

model, corpus, out = sys.argv[1:4]
with open(model, "rb") as fh:
    raw = fh.read()
assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, (
    "not the pinned Blendshape V2 model"
)
# LiteRT appends its own scratch tensors after the model's; dump model tensors only.
MODEL_TENSORS = tflite.Model.GetRootAsModel(raw, 0).Subgraphs(0).TensorsLength()
os.makedirs(out, exist_ok=True)
shutil.copyfile(model, os.path.join(out, "model.tflite"))
for f in ("inputs_67x146x2.f32", "litert_67x52.f32"):
    shutil.copyfile(os.path.join(corpus, f), os.path.join(out, f))
X = np.fromfile(os.path.join(corpus, "inputs_67x146x2.f32"), "<f4").reshape(
    67, 1, 146, 2
)
Y = np.fromfile(os.path.join(corpus, "litert_67x52.f32"), "<f4").reshape(67, 52)


def run(x, keep):
    it = I.Interpreter(
        model_content=raw,
        num_threads=1,
        experimental_op_resolver_type=I.OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=keep,
    )
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it


for s in STRATA:
    d = os.path.join(out, f"s{s:02d}")
    os.makedirs(d, exist_ok=True)
    ref = run(X[s], True)
    y = ref.get_tensor(ref.get_output_details()[0]["index"])
    assert np.array_equal(y, Y[s]), (
        f"stratum {s}: preserve-all run differs from the corpus"
    )
    assert np.array_equal(
        y, run(X[s], False).get_tensor(ref.get_output_details()[0]["index"])
    )
    index = []
    for t in ref.get_tensor_details():
        if t["index"] >= MODEL_TENSORS:
            continue
        try:
            v = ref.get_tensor(t["index"])
        except ValueError:
            continue
        np.ascontiguousarray(v).tofile(os.path.join(d, f"{t['index']}.bin"))
        index.append(
            {
                "index": t["index"],
                "name": t["name"],
                "dtype": str(v.dtype),
                "shape": list(v.shape),
                "scales": [],
                "zero_points": [],
            }
        )
    with open(os.path.join(d, "index.json"), "w") as fh:
        json.dump({"text": "", "tensors": index}, fh, indent=1)
    print(f"stratum s{s:02d}: {len(index)} tensors, output equals corpus row {s}")
