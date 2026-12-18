"""LiteRT reference-kernel oracle for the closed int8 Blendshape V2 export (EXO-631).
usage: python -I blendshape_int8_oracle.py MODEL CORPUS_DIR OUTROOT
  MODEL       face_blendshapes_int8_closed.tflite: the Blendshape V2 float graph with its eight
              NEG ops rewritten as MUL(x, -1.0), quantized by ai_edge_quantizer static_wi8_ai8
              (calibration on fixture rows 0..32). Every op has int8 inputs and outputs.
  CORPUS_DIR  myth tests/fixtures/blendshape-v2-oracle (inputs_67x146x2.f32)
Writes OUTROOT/model.tflite, OUTROOT/inputs_67x146x2.i8 (the corpus quantized with the model's
input scale and zero point), OUTROOT/litert_67x52.i8 (LiteRT BUILTIN_REF outputs) and, per
stratum, OUTROOT/s<NN>/ with every main-graph tensor as <index>.bin plus index.json (the format
of tools/oracle.py, read by fixtures::load_stratum)."""

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import tflite
from ai_edge_litert import interpreter as I

SOURCE_SHA = "f296d92d18eae02c0896fee3a7230f27905fe4f5b1f5e382b76edf9d7ffebcd2"
STRATA = [0, 41, 65, 66]

model, corpus, out = sys.argv[1:4]
with open(model, "rb") as fh:
    raw = fh.read()
assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, "not the pinned closed int8 export"
MODEL_TENSORS = tflite.Model.GetRootAsModel(raw, 0).Subgraphs(0).TensorsLength()
os.makedirs(out, exist_ok=True)
shutil.copyfile(model, os.path.join(out, "model.tflite"))
X = np.fromfile(os.path.join(corpus, "inputs_67x146x2.f32"), "<f4").reshape(67, 1, 146, 2)


def run(x, keep, resolver=I.OpResolverType.BUILTIN_REF):
    it = I.Interpreter(
        model_content=raw,
        num_threads=1,
        experimental_op_resolver_type=resolver,
        experimental_preserve_all_tensors=keep,
    )
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it


probe = run(np.zeros((1, 146, 2), np.int8), False)
inp = probe.get_input_details()[0]
assert inp["dtype"] == np.int8
sc, zp = inp["quantization"]
# The quantization the interpreter's own QUANTIZE would apply: round half away from zero.
Q = np.clip(np.sign(X / sc) * np.floor(np.abs(X / sc) + 0.5) + zp, -128, 127).astype(np.int8)
Q.tofile(os.path.join(out, "inputs_67x146x2.i8"))
oi = probe.get_output_details()[0]["index"]

def dump(root, resolver):
    """The 67 outputs and the strata of every main-graph tensor under one resolver."""
    os.makedirs(root, exist_ok=True)
    Y = np.stack([run(Q[r], False, resolver).get_tensor(oi).ravel() for r in range(67)])
    assert Y.dtype == np.int8 and Y.shape == (67, 52)
    Y.tofile(os.path.join(root, "litert_67x52.i8"))
    for s in STRATA:
        d = os.path.join(root, f"s{s:02d}")
        os.makedirs(d, exist_ok=True)
        ref = run(Q[s], True, resolver)
        assert np.array_equal(ref.get_tensor(oi).ravel(), Y[s]), f"stratum {s}: preserve-all differs"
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
        print(f"{root} s{s:02d}: {len(index)} tensors")


# Two oracles: the reference kernels (BUILTIN_REF) in OUTROOT, and LiteRT's optimized
# kernels without delegates (BUILTIN_WITHOUT_DEFAULT_DELEGATES) in OUTROOT/opt. The
# reference SUM hands int8 data to its kernel as uint8_t; the optimized SUM reads int8.
for sub, resolver in (
    ("", I.OpResolverType.BUILTIN_REF),
    ("opt", I.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES),
):
    dump(os.path.join(out, sub), resolver)
print(f"input scale {sc} zero point {zp}; 67 outputs written per oracle")
