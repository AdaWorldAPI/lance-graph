#!/usr/bin/env python3
"""Small ONNX graphs of whole layers with ONNX Runtime's outputs, for
tests/ort_ops.rs. Writes fixtures/ops/<name>.onnx and fixtures/ops/ort.json
(input and output bits). Everything is generated here from a fixed seed; no
model is fetched. Run from the crate root:

    python3 tools/gen_ops.py
"""
import json, os
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T

OUT = "fixtures/ops"
rng = np.random.default_rng(20261226)


def rand(*shape):
    return rng.standard_normal(shape).astype(np.float32)


def f32(v):
    return np.array(v, np.float32)


def layer_norm(axes_input):
    axes = {} if axes_input else {"axes": [-1]}
    extra = ["axes"] if axes_input else []
    nodes = [h.make_node("ReduceMean", ["x"] + extra, ["mean"], **axes),
             h.make_node("Sub", ["x", "mean"], ["d"]),
             h.make_node("Pow", ["d", "two"], ["sq"]),
             h.make_node("ReduceMean", ["sq"] + extra, ["var"], **axes),
             h.make_node("Add", ["var", "eps"], ["v"]),
             h.make_node("Sqrt", ["v"], ["sd"]),
             h.make_node("Div", ["d", "sd"], ["unit"]),
             h.make_node("Mul", ["unit", "scale"], ["s"]),
             h.make_node("Add", ["s", "bias"], ["y"])]
    inits = {"two": f32(2), "eps": f32(1e-12), "scale": rand(24), "bias": rand(24)}
    if axes_input:
        inits["axes"] = np.array([-1], np.int64)
    return nodes, inits, {"x": rand(2, 5, 24)}, 18 if axes_input else 13


def gelu():
    nodes = [h.make_node("Div", ["x", "root2"], ["a"]),
             h.make_node("Erf", ["a"], ["b"]),
             h.make_node("Add", ["b", "one"], ["c"]),
             h.make_node("Mul", ["x", "c"], ["d"]),
             h.make_node("Mul", ["d", "half"], ["y"])]
    return nodes, {"root2": f32(np.sqrt(2)), "one": f32(1), "half": f32(0.5)}, {"x": rand(2, 5, 24)}, 13


def gemm(**attrs):
    a, b = (7, 4) if attrs.get("transA") else (4, 7), (5, 7) if attrs.get("transB") else (7, 5)
    c = {"c": rand(5)} if "beta" in attrs else {}
    return [h.make_node("Gemm", ["a", "w", *c], ["y"], **attrs)], {"w": rand(*b), **c}, {"a": rand(*a)}, 13


def einsum(eq, *shapes):
    names = [f"x{i}" for i in range(len(shapes))]
    return [h.make_node("Einsum", names, ["y"], equation=eq)], {}, {n: rand(*s) for n, s in zip(names, shapes)}, 13


def bits(a):
    return [int(v) for v in np.ascontiguousarray(a, np.float32).view(np.uint32).ravel()]


CASES = {
    "layer_norm": lambda: layer_norm(False),
    "layer_norm_18": lambda: layer_norm(True),
    "gelu": gelu,
    "gemm": lambda: gemm(),
    "gemm_all": lambda: gemm(alpha=0.5, beta=-2.0, transA=1, transB=1),
    "einsum_attention": lambda: einsum("bqhd,bkhd->bhqk", (2, 5, 3, 8), (2, 6, 3, 8)),
    "einsum_ellipsis": lambda: einsum("...ij,jk", (2, 3, 4, 5), (5, 6)),
    "einsum_diagonal": lambda: einsum("iij,jk->ki", (4, 4, 5), (5, 3)),
    "einsum_three": lambda: einsum("ij,jk,kl->li", (3, 4), (4, 5), (5, 6)),
}

RANK = {"gemm": 2, "gemm_all": 2, "einsum_attention": 4, "einsum_ellipsis": 4, "einsum_diagonal": 2, "einsum_three": 2}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    manifest = {"ort": ort.__version__, "cases": {}}
    for name, build in CASES.items():
        nodes, inits, feeds, opset = build()
        for i, n in enumerate(nodes):
            n.name = f"n{i}_{n.op_type}"
        g = h.make_graph(nodes, name,
                         [h.make_tensor_value_info(k, T.FLOAT, v.shape) for k, v in feeds.items()],
                         [h.make_tensor_value_info("y", T.FLOAT, [None] * RANK.get(name, 3))],
                         [nh.from_array(v, k) for k, v in inits.items()])
        m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)], ir_version=8,
                         producer_name="tract-harvest-probe")
        onnx.checker.check_model(m)
        data = m.SerializeToString()
        with open(f"{OUT}/{name}.onnx", "wb") as f:
            f.write(data)
        y = ort.InferenceSession(data, opts).run(None, feeds)[0]
        manifest["cases"][name] = {
            "inputs": {k: {"shape": list(v.shape), "bits": bits(v)} for k, v in feeds.items()},
            "y": {"shape": list(y.shape), "bits": bits(y)},
        }
    with open(f"{OUT}/ort.json", "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
        f.write("\n")
