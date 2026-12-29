"""Does every fixture mean the same at the newer opsets the registry admits?

Raises the opset number of each ONNX Runtime case of `fixtures/ops/single.json`
one version at a time and compares ONNX Runtime with itself: no use of the Rust
code. Run from the crate directory. Expected to be listed (ONNX Runtime 1.32):

- `INVALID_GRAPH` or `FAIL`: the old form is no longer ONNX (`axes` as an attribute of a
  reduction from 18, `Split` without `num_outputs` from 18, `axis` as an
  attribute of `DFT` from 20, the names `bilinear` and `bicubic` from 20).
- `NOT_IMPLEMENTED`: ONNX Runtime has no kernel for the new version.
- New kernels that round differently: `Attention` from 25, at most 2.4e-7 away,
  `ReduceLogSum` and `ReduceLogSumExp` at 28, at most 4.8e-7.
"""

import collections
import json

import numpy as np
import onnx
import onnxruntime as ort

NEWEST = 28  # `NEWEST` in src/registry.rs
TYPES = {"f32": np.uint32, "i64": np.int64, "i32": np.int32, "u8": np.uint8, "i8": np.int8, "u32": np.uint32, "u64": np.uint64, "bool": np.bool_}


def dec(e):
    a = np.array(e["data"], TYPES[e["type"]]).reshape(e["shape"])
    return a.view(np.float32) if e["type"] == "f32" else a


ort.set_default_logger_severity(4)
opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
found, same = collections.defaultdict(set), 0
for c in json.load(open("fixtures/ops/single.json"))["cases"]:
    if c["oracle"] != "ort":
        continue
    model = onnx.load_from_string(bytes.fromhex(c["model"]))
    del model.graph.value_info[:]
    feeds = {k: dec(v) for k, v in c["inputs"].items()}
    want = [dec(v) for v in c["outputs"].values()]
    op = model.graph.node[0].op_type
    for version in range(max(18, model.opset_import[0].version + 1), NEWEST + 1):
        model.opset_import[0].version = version
        try:
            got = ort.InferenceSession(model.SerializeToString(), opts).run(None, feeds)
        except Exception as e:
            found[op, str(e).split(" : ")[2]].add(version)
            continue
        got = [np.asarray(y) for y in got]
        if all(w.shape == y.shape and np.array_equal(w, y, equal_nan=w.dtype.kind == "f") for w, y in zip(want, got)):
            same += 1
        else:
            off = max(float(np.max(np.abs(w.astype(float) - y.astype(float)))) if w.shape == y.shape else np.inf for w, y in zip(want, got))
            found[op, f"differs by {off:.1e}"].add(version)
print(same, "the same")
for (op, what), versions in sorted(found.items()):
    print(f"{op}: {what} at {sorted(versions)}")
