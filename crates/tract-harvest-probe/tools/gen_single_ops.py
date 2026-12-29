#!/usr/bin/env python3
"""One-node ONNX models with their outputs, for tests/single_ops.rs. Writes
fixtures/ops/single.json: the model as hex, the typed inputs and outputs (f32 as
bits). The oracle is ONNX Runtime; where it has no kernel for the types, the
reference evaluator of the onnx package. Everything is generated here from a
fixed seed. Run from the crate root:

    python3 tools/gen_single_ops.py
"""
import json
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

rng = np.random.default_rng(20261226)
inf, nan = np.inf, np.nan
F, I, J, B = np.float32, np.int64, np.int32, np.bool_
CASES = []


def case(op, inputs, opset=13, outputs=1, consts=(), tag="", refused=False, out_names=None, contrib=False, **attrs):
    """`inputs`: arrays, or None for one left out. `consts`: positions given as initializers.
    `refused`: valid ONNX that the probe must not run. `contrib`: an operator only ONNX Runtime
    defines, which the onnx package can neither check nor type."""
    feeds, inits, names = {}, [], []
    for i, v in enumerate(inputs):
        names.append("" if v is None else f"x{i}")
        if isinstance(v, onnx.TensorProto):  # a type numpy does not have
            v.name = f"x{i}"
            inits.append(v)
        elif v is not None:
            v = np.asarray(v)
            if i in consts:
                inits.append(nh.from_array(v, f"x{i}"))
            else:
                feeds[f"x{i}"] = v
    outs = [f"y{i}" for i in range(outputs)] if out_names is None else list(out_names)
    named_outs = [o for o in outs if o]
    # ONNX Runtime keeps this one in the default domain.
    domain = "com.microsoft" if contrib and op != "SimplifiedLayerNormalization" else None
    node = h.make_node(op, names, outs, name="n", domain=domain, **attrs)
    # Output types come from inference; shapes stay open. Empty optional-output
    # slots name no tensor and appear neither in graph outputs nor ORT results.
    vis = [h.make_tensor_value_info(k, h.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k, v in feeds.items()]
    graph = h.make_graph([node], op, vis, [onnx.ValueInfoProto(name=o) for o in named_outs], inits)
    versions = [h.make_opsetid("", opset)] + ([h.make_opsetid(domain, 1)] if domain else [])
    model = h.make_model(graph, opset_imports=versions, ir_version=10 if contrib else 8)
    typed = model if contrib else onnx.shape_inference.infer_shapes(model, strict_mode=False)
    if contrib:
        ort.InferenceSession(typed.SerializeToString())
    else:
        onnx.checker.check_model(typed)
    raw = typed.SerializeToString()
    if refused:
        CASES.append({"name": f"{op} {tag}", "oracle": "refused", "model": raw.hex(), "inputs": {k: enc(v) for k, v in feeds.items()}})
        return
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.log_severity_level = 4
        ys, oracle = ort.InferenceSession(raw, opts).run(None, feeds), "ort"
    except Exception:
        if contrib:
            raise
        ys, oracle = ReferenceEvaluator(typed).run(None, feeds), "reference"
    CASES.append({"name": op + (f" {tag}" if tag else ""), "oracle": oracle, "model": raw.hex(),
                  "inputs": {k: enc(v) for k, v in feeds.items()},
                  "outputs": {k: enc(np.asarray(v)) for k, v in zip(named_outs, ys)}})


def enc(a):
    kind = {"float32": "f32", "float16": "f16", "int64": "i64", "int32": "i32", "bool": "bool", "uint8": "u8", "int8": "i8", "uint32": "u32", "uint64": "u64"}[a.dtype.name]
    flat = np.ascontiguousarray(a).ravel()
    flat = flat.view(np.uint32) if kind == "f32" else flat
    return {"type": kind, "shape": list(a.shape), "data": [int(v) for v in flat]}


def rand(*shape):
    return rng.standard_normal(shape).astype(F)


def ints(lo, hi, *shape):
    return rng.integers(lo, hi, shape, dtype=I)


def floats(lo=None, hi=None):
    """Special values, then a sweep of the domain."""
    v = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -1.5, -2.5, 3.0, 1e-3, -1e-3, 1e-20, -1e-20, 7.75, -7.75, 20.0, -20.0,
         60.0, -60.0, inf, -inf, nan]
    if lo is None:
        lo, hi = -12, 12
    else:
        v = [x for x in v if lo <= x <= hi]
    return np.concatenate([np.array(v, F), rng.uniform(lo, hi, 40).astype(F)])


def vec(*v):
    return np.array(v, I)


def unary():
    for op in ["Asinh", "Atan", "Sinh", "Cosh", "Softplus", "Softsign", "HardSwish", "Reciprocal", "Round", "Sign", "Ceil",
               "Floor", "Exp", "Tanh", "Tan"]:
        case(op, [floats()], 14)
    case("Asin", [floats(-1, 1)]); case("Acos", [floats(-1, 1)]); case("Atanh", [floats(-0.99, 0.99)])
    case("Acosh", [floats(1, 50)]); case("Log", [floats(0, 50)])
    case("Mish", [floats()], 18); case("Gelu", [floats()], 20); case("Gelu", [floats()], 20, tag="tanh", approximate="tanh")
    case("Swish", [floats()], 24); case("Swish", [floats()], 24, tag="alpha", alpha=0.5)
    for op in ["Celu", "Elu", "LeakyRelu", "ThresholdedRelu"]:
        case(op, [floats()]); case(op, [floats()], tag="alpha", alpha=0.75)
    case("Selu", [floats()]); case("Selu", [floats()], tag="attrs", alpha=1.25, gamma=2.0)
    case("Shrink", [floats()]); case("Shrink", [floats()], tag="attrs", lambd=1.0, bias=0.25)
    x = floats()
    case("Clip", [x]); case("Clip", [x, F(-1), F(2)], tag="both"); case("Clip", [x, None, F(2)], tag="max")
    case("Clip", [x, F(3), F(2)], tag="crossed"); case("Clip", [ints(-9, 9, 12), I(-2), I(3)], tag="i64")
    case("IsInf", [x]); case("IsInf", [x], tag="down", detect_positive=0); case("IsInf", [x], tag="up", detect_negative=0)
    case("Not", [rng.random((3, 50)) < 0.5]); case("BitwiseNot", [ints(-99, 99, 9)], 18)
    fin = np.array([0.0, -0.0, 0.4, -0.4, 1.9, -1.9, 1e-30, 77.5, -77.5], F)
    for to, name in [(1, "f32"), (6, "i32"), (7, "i64"), (9, "bool")]:
        for v in [fin, vec(0, 1, -5, 2**20 + 1), np.array([0, 1, -5, 2**24 + 1], J), np.array([True, False, True])]:
            case("Cast", [v], tag=f"{v.dtype} to {name}", to=to)
    case("Cast", [np.array([nan, inf, -inf], F)], tag="NaN to bool", to=9)
    for like in [F(0), I(0), J(0), np.True_]:
        case("CastLike", [fin, np.asarray(like)], 15, tag=f"{np.asarray(like).dtype}")
    for v in [vec(0, 1, -5), np.array([0, 1, -5], J), np.array([True, False])]:
        case("CastLike", [v, F(0)], 15, tag=f"{v.dtype} to f32")
    case("Dropout", [rand(3, 4)], outputs=2); case("Dropout", [rand(3, 4), F(0.3), np.False_], outputs=2, consts=(1, 2), tag="ratio")
    case("Dropout", [rand(3, 4), None, np.False_], outputs=2, consts=(2,), tag="no ratio")


def several():
    a, b, c = rand(2, 1, 5), rand(3, 1), rand(5)
    for op in ["Max", "Min", "Sum", "Mean"]:
        case(op, [a, b, c]); case(op, [a], tag="one"); case(op, [rand(4, 40), rand(4, 40)], tag="pair")
    case("Max", [np.array([1, nan, 3], F), np.array([nan, 2, 2], F)], tag="NaN")
    for op in ["Max", "Min"]:
        case(op, [ints(-9, 9, 2, 1, 5), ints(-9, 9, 3, 1), ints(-9, 9, 5)], tag="i64")
    n, d = np.array([-7.5, 7.5, -7.5, 7.5, 5.0, 0.0, 1e10], F), np.array([2.0, -2.0, -2.0, 2.0, inf, 3.0, 7.0], F)
    case("Mod", [n, d], tag="f32", fmod=1)
    n, d = vec(-7, 7, -7, 7, 6, 0), vec(3, -3, -3, 3, 3, -3)
    case("Mod", [n, d], tag="i64"); case("Mod", [n, d], tag="i64 fmod", fmod=1)
    case("Mod", [ints(-50, 50, 4, 1), ints(1, 9, 5)], tag="i64 broadcast")
    for op in ["BitwiseAnd", "BitwiseOr", "BitwiseXor"]:
        case(op, [ints(-99, 99, 3, 1), ints(-99, 99, 4)], 18)
    for op in ["Or", "Xor"]:
        case(op, [rng.random((3, 70)) < 0.5, rng.random((3, 70)) < 0.5]); case(op, [rng.random((3, 1)) < 0.5, rng.random(70) < 0.5], tag="broadcast")
    x, y = np.round(rand(3, 70)), np.round(rand(3, 70))
    x[0, :4], y[0, :4] = [nan, 0.0, inf, nan], [nan, -0.0, inf, 1.0]
    for op in ["Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual"]:
        case(op, [x, y], tag="f32"); case(op, [x, F(1)], tag="f32 scalar"); case(op, [F(1), x], tag="f32 scalar left")
        case(op, [x[:, :1], y[0]], tag="f32 broadcast"); case(op, [x, np.zeros((1, 1, 1), F)], tag="f32 rank")
        case(op, [ints(-3, 3, 3, 70), ints(-3, 3, 3, 70)], tag="i64"); case(op, [ints(-3, 3, 3, 1), ints(-3, 3, 7)], tag="i64 broadcast")
        case(op, [ints(-3, 3, 70), I(1)], tag="i64 scalar")
    case("PRelu", [rand(2, 3, 4), rand(3, 1)])


def reductions():
    x = np.abs(rand(3, 4, 20)) + F(0.1)
    for op in ["ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceProd", "ReduceSumSquare", "ReduceMax", "ReduceMin"]:
        v = x if op == "ReduceLogSum" else x * np.where(rng.random(x.shape) < 0.5, F(1), F(-1))
        case(op, [v]); case(op, [v], tag="keep 0", axes=[1], keepdims=0); case(op, [v], tag="two axes", axes=[-1, 0])
        case(op, [v, vec(2)], 18, consts=(1,), tag="input"); case(op, [v], 18, tag="noop", noop_with_empty_axes=1)
    case("ReduceSum", [x]); case("ReduceSum", [x, vec(0, 2)], consts=(1,), tag="input", keepdims=0)
    for op in ["ReduceMax", "ReduceMin"]:
        case(op, [ints(-99, 99, 3, 4, 5)], tag="i64", axes=[0, 2], keepdims=0); case(op, [ints(-99, 99, 3, 4, 5)], tag="i64 all")
    case("GlobalMaxPool", [rand(2, 3, 4, 5)]); case("GlobalLpPool", [rand(2, 3, 4, 5)]); case("GlobalLpPool", [rand(2, 3, 4, 5)], tag="p 1", p=1)
    case("LpNormalization", [rand(3, 4)]); case("LpNormalization", [np.array([[1, -2], [0, 0]], F)], tag="p 1", p=1, axis=1)
    case("LpNormalization", [rand(3, 4)], tag="axis", axis=0)
    t = np.array([[2, 5, 5, 1], [3, 3, 0, 3]], F)
    for op in ["ArgMax", "ArgMin"]:
        case(op, [t]); case(op, [t], tag="last", axis=-1, select_last_index=1); case(op, [t], tag="keep 0", axis=1, keepdims=0)
        case(op, [t.astype(I)], tag="i64", axis=1)
    for v, name in [(rand(3, 6), "f32"), (ints(-9, 9, 3, 6), "i64")]:
        case("CumSum", [v, I(1)], tag=name); case("CumSum", [v, I(0)], tag=f"{name} exclusive reverse", exclusive=1, reverse=1)
    case("Hardmax", [t]); case("Hardmax", [t], tag="axis", axis=0)
    case("LogSoftmax", [rand(3, 9) * 8]); case("LogSoftmax", [rand(3, 9, 2)], tag="axis", axis=1)


def shapes():
    f, i, b = rand(3, 7, 4), ints(-99, 99, 3, 7, 4), rng.random((3, 7, 4)) < 0.5
    for v in [f, i, i.astype(J), b]:
        t = str(v.dtype)
        case("Size", [v], tag=t); case("Split", [v, vec(2, 4, 1)], outputs=3, consts=(1,), tag=t, axis=1)
        case("Tile", [v, vec(1, 2, 3)], consts=(1,), tag=t)
        case("GatherND", [v, np.array([[0, -1], [2, 3]], I)], tag=t)
        case("NonZero", [np.where(b, v, np.zeros_like(v))], tag=t)
        case("Compress", [v, np.array([True, False, True, True])], tag=t); case("Compress", [v, np.array([False, True, True])], tag=f"{t} axis", axis=0)
        case("Trilu", [v], 14, tag=t); case("Trilu", [v, I(-1)], 14, consts=(1,), tag=f"{t} lower", upper=0)
        case("ScatterElements", [v, np.array([[[0, -1, 2, 1]]], I), v[2:, 6:, :]], tag=t, axis=0)
        case("ScatterND", [v, np.array([[0, 1], [2, -1]], I), v[:2, 0]], tag=t)
    case("Split", [f], outputs=4, tag="equal", axis=2); case("Split", [f], 18, outputs=2, tag="uneven", axis=1, num_outputs=2)
    case("GatherND", [f, np.array([[1], [2], [6]], I)], tag="batch", batch_dims=1)
    at, up = np.array([[1, 0, 1], [2, 2, 0]], I), rand(2, 3)
    for r, op in [("add", 16), ("mul", 16), ("max", 18), ("min", 18)]:
        for v, u in [(rand(4, 4), up), (ints(-9, 9, 4, 4), ints(-9, 9, 2, 3))]:
            case("ScatterElements", [v, at, u], op, tag=f"{r} {v.dtype}", axis=1, reduction=r)
            case("ScatterND", [v, np.array([[1], [1]], I), v[2:] + u[0, 0]], op, tag=f"{r} {v.dtype}", reduction=r)
    for v in [rand(1, 8, 2, 3), ints(0, 99, 2, 8, 2, 3), ints(0, 99, 2, 8, 2, 3).astype(J)]:
        case("DepthToSpace", [v], tag=f"{v.dtype}", blocksize=2); case("DepthToSpace", [v], tag=f"{v.dtype} CRD", blocksize=2, mode="CRD")
    for v in [rand(2, 3, 4, 6), ints(0, 99, 2, 3, 4, 6), ints(0, 99, 2, 3, 4, 6).astype(J)]:
        case("SpaceToDepth", [v], tag=f"{v.dtype}", blocksize=2)
    p = vec(0, 1, 2, 1, 0, 0)
    for v in [f, i, i.astype(J)]:
        case("Pad", [v, p], consts=(1,), tag=str(v.dtype)); case("Pad", [v, p, v.dtype.type(5)], consts=(1, 2), tag=f"{v.dtype} value")
    case("Pad", [f, vec(1, 2, 0, 3), F(-1), vec(-1, 0)], 18, consts=(1, 2, 3), tag="axes")
    case("Pad", [f, vec(1, 2, 0, 3), None, vec(-1, 0)], 18, consts=(1, 3), tag="axes, no value")
    case("EyeLike", [rand(3, 5)]); case("EyeLike", [rand(3, 5)], tag="k i64", k=-1, dtype=7); case("EyeLike", [ints(0, 9, 4, 3)], tag="i64", k=1)
    case("EyeLike", [ints(0, 9, 4, 3).astype(J)], tag="i32")
    at = np.array([[0, 2, -1], [5, -3, 1]], I)
    case("OneHot", [at, I(3), np.array([0, 1], F)], consts=(1,)); case("OneHot", [at, vec(4), vec(-1, 7)], consts=(1,), tag="axis i64", axis=1)
    case("OneHot", [at, F(3), np.array([5, 7], J)], consts=(1,), tag="i32"); case("OneHot", [at, I(3), np.array([False, True])], consts=(1,), tag="bool")
    x = rand(2, 3, 7, 8)
    case("MaxPool", [x], kernel_shape=[2, 2]); case("MaxPool", [x], tag="pads", kernel_shape=[3, 2], strides=[2, 1], pads=[1, 0, 1, 1])


def refusals():
    x, i = rand(2, 3, 5, 5), ints(-9, 9, 3, 4)
    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("Cast", [np.array([1.0, nan], F)], tag="NaN to i64", to=7); no("Cast", [np.array([3e9], F)], tag="3e9 to i32", to=6)
    no("Cast", [np.array([-2.0**63, 2.0**63], F)], tag="2^63 to i64", to=7); no("Cast", [vec(2**31)], tag="2^31 to i32", to=6)
    no("Cast", [x], tag="to f16", to=10); no("CastLike", [x, np.array([1.0], np.float16)], 15, consts=(1,), tag="f16")
    no("Mod", [i, I(0)], tag="by 0"); no("Mod", [x, x], tag="f32 without fmod")
    no("CumSum", [vec(2**62, 2**62), I(0)], tag="outside i64")
    no("Dropout", [x, F(0.5), np.True_], outputs=2, consts=(1, 2), tag="training")
    no("Pad", [x, vec(0, 0, 1, 1, 0, 0, 1, 1)], consts=(1,), tag="reflect", mode="reflect")
    no("Pad", [x, vec(0, 0, -1, 0, 0, 0, 0, 0)], consts=(1,), tag="negative")
    no("MaxPool", [x], tag="dilation", kernel_shape=[2, 2], dilations=[2, 2]); case("MaxPool", [x], tag="same", kernel_shape=[2, 2], auto_pad="SAME_UPPER")
    no("MaxPool", [x], tag="ceil", kernel_shape=[2, 2], ceil_mode=1); no("MaxPool", [x], tag="indices", outputs=2, kernel_shape=[2, 2])
    no("MaxPool", [rand(1, 2, 9)], tag="1-D", kernel_shape=[3])
    no("GlobalLpPool", [x], tag="p 3", p=3)
    no("GatherND", [i, np.array([[3]], I)], tag="out of range"); no("ScatterND", [i, np.array([[-4]], I), i[:1]], tag="out of range")



def carriers():
    # Appended last so the RNG draws and case order above never move.
    u8, i8, u32, u64 = np.uint8, np.int8, np.uint32, np.uint64
    base = {
        u8: np.arange(84).reshape(3, 7, 4).astype(u8),
        i8: ((np.arange(84).reshape(3, 7, 4) % 13) - 6).astype(i8),
        u32: np.arange(84).reshape(3, 7, 4).astype(u32),
        u64: (np.arange(84).reshape(3, 7, 4) * 3).reshape(3, 7, 4).astype(u64),
    }
    small = {u8: np.array([[0, 1, 7], [15, 128, 255]], u8),
             i8: np.array([[-128, -1, 0], [7, 63, 127]], i8),
             u32: np.array([[0, 7, 255], [65536, 100000, 2147483647]], u32),
             u64: np.array([[0, 7, 255], [65536, 100000, 2147483647]], u64)}
    for dt, src in small.items():
        for to in (9, 1, 6, 7):
            case("Cast", [src], to=to, tag=f"{src.dtype} to {to}")
    for to in (2, 3, 12, 13):
        for src in (np.array([0.0, 1.0, 9.5, -0.0], F), np.array([0, 1, 9, 3], np.int32),
                    np.array([0, 1, 9, 3], I), np.array([True, False, True, False])):
            case("Cast", [src], to=to, tag=f"{src.dtype} to {to}")

    for dt, v in base.items():
        t = str(v.dtype)
        case("Size", [v], tag=t)
        case("Split", [v, vec(2, 4, 1)], outputs=3, consts=(1,), tag=t, axis=1)
        case("Tile", [v, vec(1, 1, 2)], consts=(1,), tag=t)
        case("Trilu", [v], 14, tag=t)
        d4 = (np.arange(48).reshape(1, 8, 2, 3) % 7 - (3 if dt == i8 else 0)).astype(dt)
        case("DepthToSpace", [d4], blocksize=2, tag=t)
        s4 = np.arange(48).reshape(1, 2, 4, 6).astype(dt)
        case("SpaceToDepth", [s4], blocksize=2, tag=t)
        case("Pad", [v, vec(0, 1, 0, 1, 0, 0)], consts=(1,), tag=t)
        case("OneHot", [np.array([[0, 1], [2, -1]], I), vec(4), np.array([1, 0], dtype=dt)], consts=(1,), tag=t)
        case("GatherND", [v, np.array([[0, -1], [2, 3]], I)], tag=t)
        case("ScatterElements", [v, np.array([[[0, 1, 2, 1]]], I), v[2:, 6:, :]], tag=t, axis=0)
        case("ScatterND", [v, np.array([[0, 1], [2, -1]], I), v[:2, 0]], tag=t)
        case("NonZero", [v], tag=t)
        keep = np.array([True, False, True, False, True, False, True])
        case("Compress", [v, keep], axis=1, tag=t)

        case("Identity", [v], tag=t)
        case("Reshape", [v, vec(21, 4)], consts=(1,), tag=t)
        case("Unsqueeze", [v, vec(0, 4)], consts=(1,), tag=t)
        case("Squeeze", [v[:, :1, :].copy(), vec(1)], consts=(1,), tag=t)
        case("Flatten", [v], axis=1, tag=t)
        case("Concat", [v, v], axis=1, tag=t)
        case("Transpose", [v], perm=[2, 0, 1], tag=t)
        case("Slice", [v, vec(0, 1), vec(2, 5)], consts=(1, 2), tag=t)
        case("Expand", [v[:, :1, :].copy(), vec(3, 7, 4)], consts=(1,), tag=t)

    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("Cast", np.array([-1.0], F), tag="to u8 negative", to=2)
    no("Cast", np.array([256.0], F), tag="to u8 256", to=2)
    no("Cast", np.array([128.0], F), tag="to i8 128", to=3)
    no("Cast", np.array([-129.0], F), tag="to i8 -129", to=3)
    no("Cast", np.array([-1.0], F), tag="to u32 negative", to=12)
    no("Cast", np.array([4294967296.0], F), tag="to u32 2^32", to=12)
    no("Cast", np.array([-1.0], F), tag="to u64 negative", to=13)
    no("Cast", np.array([18446744073709551616.0], F), tag="to u64 2^64", to=13)
    no("Cast", np.array([-1], I), tag="i64 -1 to u8", to=2)
    no("Cast", np.array([256], I), tag="i64 256 to u8", to=2)
    no("Cast", np.array([-129], I), tag="i64 -129 to i8", to=3)
    no("Cast", np.array([-1], np.int32), tag="i32 -1 to u32", to=12)
    no("Cast", np.array([2147483648], u32), tag="u32 2^31 to i32", to=6)
    no("Cast", np.array([3000000000], u64), tag="u64 out of i32 to i32", to=6)
    no("Cast", np.array([1], u8), tag="u8 to i8 cross cast unregistered", to=3)
    no("Cast", np.array([1], u32), tag="u32 to u8 cross cast unregistered", to=2)
    no("Cast", np.array([1], i8), tag="i8 to u64 cross cast unregistered", to=13)
    no("Cast", np.array([1], u64), tag="u64 to uint16 unregistered", to=4)



def normalizations():
    # Step 1: appended after carriers so every earlier case stays byte-identical.
    x = rng.standard_normal((2, 3, 4)).astype(F)
    s_last = np.array([1.2, 0.7, -0.5, 2.0], F)
    b_last = np.array([0.1, -0.2, 0.3, 0.4], F)
    case("LayerNormalization", [x, s_last], 17, tag="default axis and no bias")
    case("LayerNormalization", [x, np.ones((3, 4), F), np.zeros((3, 4), F)], 17, outputs=3, tag="axis 1 three outputs", axis=1)
    case("LayerNormalization", [x, s_last, b_last], 18, tag="opset 18 eps", epsilon=0.01, axis=-1)

    r = rng.standard_normal((2, 3, 4)).astype(F) * 3 + 1
    case("RMSNormalization", [r, s_last], 23, tag="default")
    case("RMSNormalization", [r, np.ones((3, 4), F)], 23, tag="axis 1 eps", axis=1, epsilon=0.0001)

    inst = (rng.integers(-48, 49, (2, 3, 4, 5)).astype(F) / 16.0).astype(F)
    case("InstanceNormalization", [inst, np.array([1.0, 2.0, -0.5], F), np.array([0.1, -0.3, 0.0], F)], 13, tag="per channel")
    case("InstanceNormalization", [inst, np.ones(3, F), np.zeros(3, F)], 18, tag="opset 18 eps", epsilon=0.001)

    gx = rng.standard_normal((2, 4, 3, 3)).astype(F)
    case("GroupNormalization", [gx, np.array([1.0, -1.0, 2.0, 0.5], F), np.array([0.0, 0.5, -0.5, 1.0], F)], 21, tag="opset 21 per channel", num_groups=2)

    m = rng.standard_normal((2, 3, 4, 5)).astype(F)
    case("MeanVarianceNormalization", [m], 13, tag="axes 0 2 3 explicit", axes=[0, 2, 3])
    case("MeanVarianceNormalization", [m], 13, tag="axes 1 3", axes=[1, 3])
    case("MeanVarianceNormalization", [m], 18, tag="negative axes", axes=[-1, 0])

    case("LRN", [m], 13, tag="size 5 defaults", size=5)
    case("LRN", [m], 13, tag="size 3 attrs", size=3, alpha=0.01, beta=0.5, bias=2.0)
    case("LRN", [m], 18, tag="opset 18 size 5", size=5)

    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("LayerNormalization", [x, s_last], 17, tag="stash_type f16 refused", stash_type=10)
    no("LayerNormalization", [x, np.ones(5, F)], 17, tag="scale shape mismatch refused", axis=-1)
    no("InstanceNormalization", [inst, np.ones(2, F), np.zeros(3, F)], 13, tag="scale length wrong refused")
    case("GroupNormalization", [gx, np.ones(4, F), np.zeros(4, F)], 22, num_groups=2, tag="opset 22")
    no("LRN", [m], 13, tag="size 0 refused", size=0)

def quantized():
    # Step 2: appended last so earlier RNG draws and cases never move.
    U8, I8 = np.uint8, np.int8
    u8s = lambda v: np.array(v, dtype=U8)
    i8s = lambda v: np.array(v, dtype=I8)
    f32s = lambda v: np.array(v, dtype=F)

    x = np.array([-1.0, -0.5, 0.5, 1.5, 2.5, 3.5, -2.5, 300.0, -300.0], F)
    case("QuantizeLinear", [x, f32s(1.0)], 13, tag="scalar scale default zp and axis")
    case("QuantizeLinear", [x, f32s(1.0), u8s(10)], 13, tag="u8 zp ties saturate", consts=(1, 2))
    case("QuantizeLinear", [x, f32s(1.0), i8s(-3)], 18, tag="i8 zp ties saturate", consts=(1, 2))
    case("QuantizeLinear", [x, f32s([1.0])], 13, tag="one element scale vector", consts=(1,))

    xa = (rng.integers(-40, 41, (2, 4)).astype(F)) / 4.0
    case("QuantizeLinear", [xa, np.array([0.5, 2.0], F), np.array([3, -7], I8)], 13, tag="per axis axis 0 nonuniform", axis=0, consts=(1, 2))
    xb = (rng.integers(-50, 51, (2, 3)).astype(F)) / 2.0
    case("QuantizeLinear", [xb, np.array([0.5, 1.0, 2.0], F), np.array([3, 4, 5], U8)], 13, tag="per axis axis 1 u8 zp", axis=1, consts=(1, 2))
    case("QuantizeLinear", [xb, np.array([0.5, 1.0, 2.0], F)], 13, tag="per axis axis -1 no zp", axis=-1, consts=(1,))

    case("DequantizeLinear", [u8s([0, 1, 10, 200, 255]), f32s(0.25), u8s(17)], 13, tag="u8 scalar", consts=(1, 2))
    xd = np.array([[1, 2, 3, 4], [250, -5, 0, 7]], np.int32).astype(np.int32)
    case("DequantizeLinear", [np.array([[10, 20, 30, 40], [1, 2, 3, 4]], I8), np.array([0.5, 2.0, 1.0, 0.25], F), np.array([1, -3, 0, 2], I8)], 13, tag="i8 per axis default axis 1")
    case("DequantizeLinear", [xd, f32s(0.5), np.array(5, J)], 13, tag="i32 input nonzero zp", consts=(1, 2))
    case("DequantizeLinear", [np.array([[3, 7, 11]], U8), np.array([0.125], F)], 18, tag="u8 one element scale no zp", consts=(1,))
    case("DequantizeLinear", [np.array([[3, 7, 11], [2, -4, 9]], I8), np.array([0.5, 0.25, 2.0], F)], 13, tag="i8 axis 1 no zp nonuniform", axis=1, consts=(1,))

    case("DynamicQuantizeLinear", [np.array([0.0, -1.0, 2.0, 1.0], F)], 13, tag="mixed range", outputs=3)
    case("DynamicQuantizeLinear", [np.zeros((3, 4), F)], 13, tag="all zeros scale one", outputs=3)
    case("DynamicQuantizeLinear", [np.array([-2.0, -1.0, -0.5], F)], 13, tag="all negative", outputs=3)
    case("DynamicQuantizeLinear", [rand(4, 5) * 7.0], 18, tag="random opset 18", outputs=3)

    am = rng.integers(0, 256, (5, 7)).astype(U8)
    bi = rng.integers(-128, 128, (7, 6)).astype(I8)
    bu = rng.integers(0, 256, (7, 6)).astype(U8)
    ai = rng.integers(-128, 128, (5, 7)).astype(I8)
    case("MatMulInteger", [am, bu], 13, tag="u8 u8 no zp")
    case("MatMulInteger", [am, bi, u8s(128), i8s(-17)], 13, tag="u8 i8 scalar zp", consts=(2, 3))
    case("MatMulInteger", [ai, bu, i8s(-40), u8s(33)], 13, tag="i8 u8 scalar zp", consts=(2, 3))
    case("MatMulInteger", [ai, bi, i8s(5), i8s(-9)], 13, tag="i8 i8 asymmetric zp", consts=(2, 3))

    xc = rng.integers(0, 20, (1, 4, 6, 6)).astype(U8)
    wu = rng.integers(0, 9, (4, 2, 3, 3)).astype(U8)
    wi = rng.integers(-8, 9, (4, 2, 3, 3)).astype(I8)
    case("ConvInteger", [xc, wu], 13, tag="u8 u8 group 2 default rest", group=2)
    case("ConvInteger", [xc, wi, u8s(7), i8s(-3)], 13, tag="u8 i8 scalar zp pads group 2", group=2, consts=(2, 3), pads=[1, 1, 1, 1])
    xci = rng.integers(-10, 11, (2, 4, 5, 5)).astype(I8)
    case("ConvInteger", [xci, wu, i8s(-2), u8s(4)], 13, tag="i8 u8 group 2 stride 2", consts=(2, 3), group=2, strides=[2, 2], pads=[1, 0, 1, 2])
    case("ConvInteger", [xci, wi, i8s(0), i8s(2)], 18, tag="i8 i8 dilation 2 asym pads group 2", group=2, consts=(2, 3), dilations=[2, 2], pads=[2, 1, 0, 1], kernel_shape=[3, 3])

    sa, sb, sy = f32s(0.03125), f32s(0.0625), f32s(0.125)
    case("QLinearMatMul", [am, sa, u8s(10), bu, sb, u8s(20), sy, u8s(7)], 13, tag="u8 u8 u8 native", consts=(1, 2, 4, 5, 6, 7))
    case("QLinearMatMul", [am, f32s(0.5), u8s(3), bi, f32s(0.25), i8s(-4), f32s(1.0), u8s(128)], 13, tag="u8 i8 u8 ties and asym zp", consts=(1, 2, 4, 5, 6, 7))
    case("QLinearMatMul", [ai, f32s(0.05), i8s(-5), bi, f32s(0.03), i8s(2), f32s(0.08), i8s(-11)], 13, tag="i8 i8 i8 native", consts=(1, 2, 4, 5, 6, 7))
    case("QLinearMatMul", [ai, sa, i8s(-2), bu, sb, u8s(15), sy, u8s(100)], 13, tag="i8 u8 u8 ref", consts=(1, 2, 4, 5, 6, 7))
    case("QLinearMatMul", [am, f32s(0.1), u8s(200), bi, f32s(0.1), i8s(-100), f32s(0.02), i8s(-50)], 13, tag="i8 output saturation", consts=(1, 2, 4, 5, 6, 7))

    xcv = rng.integers(0, 30, (1, 3, 5, 5)).astype(U8)
    wcv = rng.integers(-3, 4, (4, 3, 3, 3)).astype(I8)
    bias = np.array([100, -200, 5000, -10], J)
    case("QLinearConv", [xcv, f32s(0.05), u8s(4), wcv, f32s(0.1), i8s(0), f32s(0.2), u8s(9), bias], 13, tag="scalar w scale with i32 bias", consts=(1, 2, 4, 5, 6, 7, 8), pads=[1, 1, 1, 1])
    case("QLinearConv", [xcv, f32s(0.05), u8s(4), wcv, np.array([0.1, 0.2, 0.5, 0.05], F), i8s(0), f32s(0.2), u8s(9)], 13, tag="per channel w scale no bias", consts=(1, 2, 4, 5, 6, 7), pads=[0, 1, 1, 0], strides=[2, 2])
    xciq = rng.integers(-15, 16, (2, 4, 6, 6)).astype(I8)
    wciq = rng.integers(-4, 5, (4, 2, 3, 3)).astype(I8)
    case("QLinearConv", [xciq, f32s(0.25), i8s(-3), wciq, f32s(0.5), i8s(1), f32s(0.5), i8s(-7), bias], 13, tag="i8 conv group 2 ties", consts=(1, 2, 4, 5, 6, 7, 8), group=2, pads=[1, 1, 1, 1])

    # Valid ONNX the probe refuses on explicit boundaries.
    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    case("QuantizeLinear", [x, f32s(1.0)], 19, tag="opset 19 saturate attribute", saturate=1)
    case("QuantizeLinear", [xb, np.ones((2, 2), F)], 21, tag="opset 21 block_size", block_size=2, axis=1)
    no("QLinearMatMul", [am[:2], np.array([0.1, 0.2], F), u8s(0), bu[:, :2], f32s(0.1), u8s(0), f32s(0.1), u8s(0)], 13,
       tag="non scalar a_scale refused", consts=(1, 2, 4, 5, 6, 7))
    no("QLinearMatMul", [am[:2], f32s(0.1), np.array([0, 1], U8), bu[:, :2], f32s(0.1), u8s(0), f32s(0.1), u8s(0)], 13,
       tag="non scalar a_zero_point refused", consts=(1, 2, 4, 5, 6, 7))
    case("ConvInteger", [xc, wu], 13, tag="auto_pad SAME_UPPER", group=2, auto_pad="SAME_UPPER")
    case("QLinearConv", [xcv, f32s(0.05), u8s(4), wcv, f32s(0.1), i8s(0), f32s(0.2), u8s(9)], 13, tag="auto_pad SAME_LOWER", group=1, auto_pad="SAME_LOWER")
    case("DequantizeLinear", [np.array([1, 2], U8), f32s(0.5)], 19, tag="opset 19 dequantize")
    no("QuantizeLinear", [xb, np.array([0.5, 1.0], F)], 13, tag="axis out of range per axis refused", axis=5)

def shapes_search():
    # Step 3: appended after quantized so every earlier RNG draw and case stays put.
    U8, I8 = np.uint8, np.int8
    f32s = lambda v: np.array(v, dtype=F)

    tk = np.array([[2.0, 1.0, 2.0, 1.0, 0.5], [5.0, 5.0, 1.0, 4.0, 4.0]], F)
    case("TopK", [tk, np.array([3], I)], 13, outputs=2, tag="largest default ties sorted", consts=(1,))
    case("TopK", [tk, np.array([2], I)], 13, outputs=2, tag="smallest axis 0", largest=0, axis=0)
    case("TopK", [(rng.integers(-40, 40, (3, 6)).astype(J)), np.array([4], I)], 18, outputs=2, tag="i32 axis 1 largest 0", largest=0, axis=-1)
    case("TopK", [rng.integers(-50, 50, (4, 3)).astype(I), np.array([3], I)], 13, outputs=2, tag="i64 axis 0", axis=0, consts=(1,))

    sd = np.arange(9, dtype=F).reshape(3, 3)
    sidx = np.array([[2, -1], [1, 0], [0, 2]], I)
    su = np.full((3, 2), 7.5, F)
    case("Scatter", [sd, sidx, su], 9, tag="opset 9 axis 1 negative index", axis=1)
    case("Scatter", [sd.astype(J), np.array([[1, 0], [2, 1]], I), np.full((2, 2), 3, J)], 10, tag="opset 10 i32 data", axis=1, consts=(1,))
    case("Scatter", [sd.astype(I) + 20, np.array([[0], [2]], I), np.full((2, 1), -5, I)], 10, tag="opset 10 i64 axis 0", axis=0)
    case("Scatter", [sd, np.array([[1], [0]], np.int32), np.full((2, 1), 4.0, F)], 10, tag="i32 indices axis 0", axis=0, consts=(1,))

    case("BitShift", [np.array([1, 250, 128, 255], U8), np.array([8, 2, 7, 9], U8)], 13, tag="u8 left full width wrap", direction="LEFT")
    case("BitShift", [np.array([65536, 4000000000, 32, 1], np.uint32), np.array([16, 31, 32, 0], np.uint32)], 13, tag="u32 right full width", direction="RIGHT")
    case("BitShift", [np.array([1, 1 << 40, 7], np.uint64), np.array([3, 24, 64], np.uint64)], 13, tag="u64 left", direction="LEFT")
    case("BitShift", [np.array([1 << 63, 99], np.uint64), np.array([63, 70], np.uint64)], 18, tag="u64 right big shifts", direction="RIGHT")

    b = np.array([[[0, 0, 2, 2], [0.1, 0.1, 2.1, 2.1], [10, 10, 12, 12], [0, 0, 4, 4], [20, 20, 21, 21]]], F)
    sc = np.array([[[0.9, 0.8, 0.7, 0.5, 0.4], [0.95, 0.85, 0.6, 0.2, 0.1]]], F)
    case("NonMaxSuppression", [b, sc, np.array([2], I), np.array([0.5], F)], 13, tag="max 2 iou 0.5", consts=(2, 3))
    case("NonMaxSuppression", [b, sc, np.array([3], I), np.array([0.5], F), np.array([0.5], F)], 13, tag="0d thresholds with score th", consts=(2, 3, 4))
    case("NonMaxSuppression", [b, sc], 13, tag="default max 0 empty")
    case("NonMaxSuppression", [b, sc, np.array([0], I), np.array([0.5], F)], 13, tag="explicit max 0 empty", consts=(2, 3))

    ctx = (rng.integers(-4, 5, (1, 2, 4, 4)).astype(F))
    ctw = (rng.integers(-3, 4, (2, 3, 3, 3)).astype(F))
    case("ConvTranspose", [ctx, ctw], 13, tag="defaults 3x3")
    case("ConvTranspose", [ctx, ctw, np.array([0.5, -1.0, 2.0], F)], 13, tag="strides 2 pads output_padding bias",
         consts=(2,), strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])
    case("ConvTranspose", [ctx, ctw], 18, tag="spatial output_shape 7", strides=[2, 2], pads=[1, 1, 1, 1], output_shape=[7, 7])
    gcx = np.ones((2, 4, 4, 4), F) * 0.5
    gw = (rng.integers(-2, 3, (4, 2, 3, 3)).astype(F))
    case("ConvTranspose", [gcx, gw], 13, tag="group 2 dilation 2", group=2, dilations=[2, 2], pads=[2, 2, 2, 2], kernel_shape=[3, 3])

    rx = (np.arange(32, dtype=F)).reshape(1, 1, 4, 8)
    e = np.array([], F)
    case("Resize", [rx, e, np.array([1, 1, 1.5, 1.25], F)], 13, tag="linear asymmetric nonuniform", mode="linear", coordinate_transformation_mode="asymmetric")
    case("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag="linear half_pixel", mode="linear", coordinate_transformation_mode="half_pixel")
    case("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag="linear align_corners", mode="linear", coordinate_transformation_mode="align_corners")
    case("Resize", [rx, e, np.array([1, 1, 1.0, 1.5], F)], 17, tag="pytorch_half_pixel mixed scale 1", mode="linear", coordinate_transformation_mode="pytorch_half_pixel")
    case("Resize", [rx, e, None, np.array([1, 1, 6, 8], I)], 13, tag="sizes linear asymmetric", mode="linear", coordinate_transformation_mode="asymmetric")
    case("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag="nearest default round_prefer_floor and coord default")
    for nm in ("floor", "ceil", "round_prefer_ceil"):
        case("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag=f"nearest {nm} half_pixel", mode="nearest", coordinate_transformation_mode="half_pixel", nearest_mode=nm)

    gx = (np.arange(64, dtype=F) / 2.0).reshape(1, 2, 4, 8)
    gvals = (rng.integers(-5, 6, (1, 3, 4, 2)).astype(F)) * 0.25
    case("GridSample", [gx, gvals], 16, tag="opset 16 bilinear zeros align 0", mode="bilinear", padding_mode="zeros", align_corners=0)
    case("GridSample", [gx, gvals], 18, tag="bilinear border align 1", mode="bilinear", padding_mode="border", align_corners=1)
    case("GridSample", [gx, gvals], 16, tag="bicubic zeros", mode="bicubic", padding_mode="zeros", align_corners=0)
    case("GridSample", [gx, gvals], 16, tag="bicubic border align 1", mode="bicubic", padding_mode="border", align_corners=1)
    case("GridSample", [gx, gvals], 20, tag="opset 20 linear default mode and zeros", align_corners=0)
    case("GridSample", [gx, gvals], 20, tag="opset 20 linear border", mode="linear", padding_mode="border", align_corners=1)
    case("GridSample", [gx, gvals], 20, tag="opset 20 cubic zeros", mode="cubic", padding_mode="zeros", align_corners=0)

    # Valid ONNX refused on explicit boundaries.
    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("TopK", [tk, np.array([2], I)], 13, outputs=2, tag="sorted 0 arbitrary order refused", sorted=0)
    no("Scatter", [sd, sidx, su], 10, tag="axis out of range refused", axis=5)
    no("BitShift", [np.array([1, 2], U8), np.array([1, 2], U8)], 13, tag="direction sideways refused", direction="SIDEWAYS")
    no("NonMaxSuppression", [b, sc], 13, tag="center_point_box 1 refused", center_point_box=1)
    case("ConvTranspose", [ctx, ctw], 13, tag="auto_pad SAME_UPPER", auto_pad="SAME_UPPER")
    no("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag="cubic mode refused", mode="cubic")
    no("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 13, tag="tf_crop_and_resize coord refused", coordinate_transformation_mode="tf_crop_and_resize")
    no("Resize", [rx, e, np.array([1, 1, 1.5, 1.5], F)], 18, tag="opset 18 antialias refused", antialias=0)
    no("GridSample", [gx, gvals], 16, tag="reflection padding refused", padding_mode="reflection")
    no("GridSample", [gx, gvals], 16, tag="nearest mode refused", mode="nearest")


def review_fixes():
    # Review regressions appended at the very end so all earlier RNG draws and cases stay put.
    # TopK treats -0.0 and +0.0 as numerically equal (ORT verified index 0 tie-break).
    k1 = np.array([1], I)
    case("TopK", [np.array([-0.0, 0.0], F), k1], 18, outputs=2, tag="signed zeros neg pos largest 1", sorted=1)
    case("TopK", [np.array([0.0, -0.0], F), k1], 18, outputs=2, tag="signed zeros pos neg largest 1", sorted=1)
    case("TopK", [np.array([-0.0, 0.0], F), k1], 18, outputs=2, tag="signed zeros largest 0", sorted=1, largest=0)
    # pytorch_half_pixel with singleton output axis uses source coordinate 0 (ONNX spec; ORT verified 0).
    rx1 = np.array([[[[0.0, 10.0, 20.0, 30.0]]]], F)
    e1 = np.array([], F)
    case("Resize", [rx1, e1, np.array([1.0, 1.0, 1.0, 0.25], F)], 17, tag="pytorch_half_pixel downsample singleton output",
         mode="linear", coordinate_transformation_mode="pytorch_half_pixel")


def case_sig(op, inputs, opset=17, outputs=1, consts=(), tag="", refused=False, **attrs):
    """Like `case`, but pre-marks f32 output type and shape presence: ONNX's
    shape inference leaves `elem_type` unset for STFT and DFT(dft_length)."""
    from onnx import TensorProto
    feeds, inits, names = {}, [], []
    for i, v in enumerate(inputs):
        names.append("" if v is None else f"x{i}")
        if v is not None:
            v = np.asarray(v)
            if i in consts:
                inits.append(nh.from_array(v, f"x{i}"))
            else:
                feeds[f"x{i}"] = v
    outs = [f"y{i}" for i in range(outputs)]
    node = h.make_node(op, names, outs, name="n", **attrs)
    vis = [h.make_tensor_value_info(k, h.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k, v in feeds.items()]
    ovis = [h.make_tensor_value_info(o, TensorProto.FLOAT, []) for o in outs]
    graph = h.make_graph([node], op, vis, ovis, inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=8)
    typed = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(typed)
    raw = typed.SerializeToString()
    if refused:
        CASES.append({"name": f"{op} {tag}", "oracle": "refused", "model": raw.hex(), "inputs": {k: enc(v) for k, v in feeds.items()}})
        return
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.log_severity_level = 4
        ys, oracle = ort.InferenceSession(raw, opts).run(None, feeds), "ort"
    except Exception:
        ys, oracle = ReferenceEvaluator(typed).run(None, feeds), "reference"
    CASES.append({"name": op + (f" {tag}" if tag else ""), "oracle": oracle, "model": raw.hex(),
                  "inputs": {k: enc(v) for k, v in feeds.items()},
                  "outputs": {k: enc(np.asarray(v)) for k, v in zip(outs, ys)}})


def signal():
    # Step 4: appended after shapes_search so earlier RNG draws and cases stay put.
    for op in ("HannWindow", "HammingWindow", "BlackmanWindow"):
        case_sig(op, [np.array(8, I)], 17, tag="default periodic 0d size")
        case_sig(op, [np.array(6, I)], 17, tag="periodic 0 0d size", periodic=0, output_datatype=1)
        case_sig(op, [np.array(7, I)], 18, tag="symmetric size 7 opset 18", periodic=0)

    case_sig("MelWeightMatrix", [np.array(8, I), np.array(64, I), np.array(16000, I), np.array(20.0, F), np.array(4000.0, F)], 17, tag="mel 8 bins dft 64")
    case_sig("MelWeightMatrix", [np.array(12, I), np.array(96, I), np.array(22050, I), np.array(30.0, F), np.array(7000.0, F)], 18, tag="mel 12 bins 22k5")

    # ORT's f32 DFT kernel leaves ~1e-6 libm twiddle residuals on mathematically
    # zero bins, so ORT-backed fixtures use impulses at t=0 (exact angle 0, all
    # bins exactly c) and delta spectra for inverse (exact c/n scaling).
    # General random-signal accuracy is checked against the f64 reference
    # evaluator and in the facade unit tests.
    imp8 = np.zeros((2, 8, 1), F)
    imp8[:, 0, 0] = [1.5, -2.25]
    case_sig("DFT", [imp8], 17, tag="impulse real default axis 1")
    case_sig("DFT", [imp8], 17, tag="impulse real onesided", onesided=1)
    case_sig("DFT", [imp8, np.array(16, I)], 17, tag="impulse zero-padded to dft length 16 power of two")
    case_sig("DFT", [imp8, np.array(4, I)], 18, tag="impulse truncated to dft length 4")

    cimp = np.zeros((1, 8, 2), F)
    cimp[0, 0, :] = [1.25, -0.75]
    case_sig("DFT", [cimp], 17, tag="complex impulse input forward")
    # Random complex input with onesided=1 is backed by the f64 ReferenceEvaluator on ORT-less combos.
    csig = rng.standard_normal((1, 8, 2)).astype(F)
    case_sig("DFT", [csig], 17, tag="random complex onesided reference evaluator", axis=1, onesided=1)

    dinv = np.zeros((1, 8, 2), F)
    dinv[0, 0, 0] = 12.0  # n=8, X[0] = 12 -> inverse DC contribution 1.5 everywhere
    case_sig("DFT", [dinv], 17, tag="delta spectrum inverse scales by 1/n", inverse=1)
    irfft_in = np.array([[[6.0, 0.0], [-1.0, 0.5], [0.0, 0.0], [1.0, -0.5], [0.5, 0.0]]], F)
    case_sig("DFT", [irfft_in], 17, tag="irfft default n from bins", inverse=1, onesided=1)
    case_sig("DFT", [irfft_in, np.array(8, I)], 17, tag="irfft explicit dft length 8", inverse=1, onesided=1)
    ax0 = np.zeros((4, 3, 1), F)
    ax0[0, :, 0] = [1.5, -0.5, 2.0]
    case_sig("DFT", [ax0], 17, tag="impulse along axis 0 non-complex transform", axis=0)

    # ORT's f32 STFT kernel also uses f32 twiddles (~5e-7 noise vs exact f64 on random
    # inputs). Non-overlapping per-frame impulses at frame-local t=0 give exact
    # bins in both ORT and our f64 path, covering windows, hops, batch and onesided.
    s_sig = np.zeros((1, 32, 1), F)
    s_sig[0, [0, 8, 16, 24], 0] = [0.5, -1.25, 2.0, 0.75]
    win8 = np.array([0.1, 0.5, 0.9, 1.0, 1.0, 0.9, 0.5, 0.1], F)
    win4 = np.array([0.5, 0.25, 0.75, 1.0], F)
    case_sig("STFT", [s_sig, np.array(8, I), win8], 17, tag="window 8 inferred frame length impulse frames", consts=(1,))
    case_sig("STFT", [s_sig, np.array(8, I), win8], 17, tag="window 8 onesided 0", onesided=0, consts=(1,))
    case_sig("STFT", [s_sig, np.array(8, I), None, np.array(8, I)], 17, tag="frame_length 8 window omitted impulse frames", consts=(1, 3))
    case_sig("STFT", [s_sig, np.array(8, I), win8, np.array(8, I)], 17, tag="window and frame_length both present equal", consts=(1, 2, 3))
    s_imp2 = np.zeros((2, 32, 1), F)
    s_imp2[0, [0, 8, 16, 24], 0] = [0.5, -1.25, 2.0, 0.75]
    s_imp2[1, [0, 8, 16, 24], 0] = [-0.5, 0.25, 1.5, -0.75]
    case_sig("STFT", [s_imp2, np.array(4, I), win4], 18, tag="batch 2 window 4 hop 4", consts=(1,))
    case_sig("STFT", [s_imp2, np.array(8, I)], 18, tag="no window and default frame length full signal impulse at 0", consts=(1,))

    # Valid ONNX refused on explicit boundaries.
    no = lambda op, inputs, *a, **k: case_sig(op, inputs, *a, refused=True, **k)
    no("HannWindow", [np.array(8, I)], 17, tag="output_datatype float16 refused", output_datatype=10)
    no("HammingWindow", [np.array(8, I)], 17, tag="periodic 2 refused", periodic=2)
    no("BlackmanWindow", [np.array(8, J)], 17, tag="int32 size refused")
    case_sig("HannWindow", [np.array(8, I)], 19, tag="opset 19 window")
    no("MelWeightMatrix", [np.array(8, I), np.array(64, I), np.array(16000, I), np.array(20.0, F), np.array(4000.0, F)], 17,
       tag="mel output_datatype float64 refused", output_datatype=11)
    case("DFT", [imp8], 19, tag="dft opset 19")
    no("DFT", [imp8], 17, tag="dft axis on complex pair axis refused", axis=-1)
    no("DFT", [imp8], 17, tag="dft inverse 2 refused", inverse=2)
    no("STFT", [s_sig.reshape(32, 1), np.array(4, I)], 17, tag="stft 2d signal rank refused", consts=(1,))
    no("STFT", [s_sig, np.array(8, I)], 17, tag="stft onesided 2 refused", onesided=2, consts=(1,))
    case("STFT", [s_sig, np.array(8, I)], 19, tag="stft opset 19", consts=(1,))


def attention():
    # Step 5: appended after signal so earlier RNG draws and cases stay put.
    # Official opset-23 text edge cases covered:
    # - RoPE: 4-D [B,H,S,D] vs 3-D [B,S,hidden] (num_heads required and dividing hidden),
    #   full vs partial even rotary_embedding_dim (coords >= rot unchanged), half-split
    #   (interleaved=0, pairs k, k+half) vs interleaved=1 (pairs 2k, 2k+1), 2-D cache with
    #   2-D int64 position_ids vs 3-D [B,S,rot/2] cache without position_ids.
    #   Refused: interleaved outside {0,1}, missing num_heads on 3-D, odd rot dim, opset != 23.
    # - Attention: 4-D MHA, is_causal=1 with no KV cache (key j <= query i, offset 0),
    #   explicit scale, additive f32 mask and boolean keep mask (True = attend), cross
    #   attention Sq != Skv, GQA Hq % Hkv == 0, 3-D packed [B,S,H*D] with explicit head attrs.
    #   Refused: softcap != 0, qk_matmul_output_mode != 0, softmax_precision attr (unlisted),
    #   present_key/present_value outputs requested, past_key/past_value supplied.
    def c3(b, s, half):
        t = rng.uniform(-2.0, 2.0, (b, s, half)).astype(F)
        return np.cos(t).astype(F), np.sin(t).astype(F)

    x4 = rng.normal(size=(2, 3, 4, 8)).astype(F)
    c4, s4 = c3(2, 4, 4)
    case("RotaryEmbedding", [x4, c4, s4], 23, tag="4d full default half split")
    cp, sp = c3(2, 4, 3)
    case("RotaryEmbedding", [x4, cp, sp], 23, tag="4d interleaved partial rot 6", interleaved=1, rotary_embedding_dim=6)
    cq, sq = c3(2, 4, 2)
    case("RotaryEmbedding", [x4, cq, sq], 23, tag="4d half split partial rot 4", rotary_embedding_dim=4)
    x3 = rng.normal(size=(2, 5, 24)).astype(F)
    c5, s5 = c3(2, 5, 3)
    case("RotaryEmbedding", [x3, c5, s5], 23, tag="3d num_heads 4", num_heads=4)
    px = rng.normal(size=(1, 2, 4, 6)).astype(F)
    c2, s2 = np.cos(rng.uniform(-2, 2, (10, 3))).astype(F), np.sin(rng.uniform(-2, 2, (10, 3))).astype(F)
    case("RotaryEmbedding", [px, c2, s2, np.array([[0, 2, 5, 1]], I)], 23, tag="position_ids 2d cache")
    case("RotaryEmbedding", [x4, c4, s4], 23, tag="interleaved 2 refused", refused=True, interleaved=2)
    case_sig("RotaryEmbedding", [x3, c5, s5], 23, refused=True, tag="3d without num_heads refused")
    case("RotaryEmbedding", [x4, cq, sq], 23, tag="odd rotary_embedding_dim refused", refused=True, rotary_embedding_dim=3)
    case("RotaryEmbedding", [x4, c4, s4], 24, tag="opset 24")

    q4 = rng.normal(size=(1, 2, 4, 8)).astype(F)
    k4 = rng.normal(size=(1, 2, 4, 8)).astype(F)
    v4 = rng.normal(size=(1, 2, 4, 8)).astype(F)
    case("Attention", [q4, k4, v4], 23, tag="4d default")
    case("Attention", [q4, k4, v4], 23, tag="4d causal offset 0", is_causal=1)
    case("Attention", [q4, k4, v4], 23, tag="4d explicit scale", scale=0.5)
    fm = np.zeros((1, 2, 4, 4), F)
    fm[:, :, :, 3] = -100.0
    case("Attention", [q4, k4, v4, fm], 23, tag="4d float additive mask")
    bm = np.ones((1, 1, 4, 4), B)
    bm[0, 0, 0, 2:] = False
    bm[0, 0, 1, 3:] = False
    case("Attention", [q4, k4, v4, bm], 23, tag="4d bool keep mask broadcast")
    qc = rng.normal(size=(1, 2, 4, 8)).astype(F)
    kc = rng.normal(size=(1, 2, 6, 8)).astype(F)
    vc = rng.normal(size=(1, 2, 6, 8)).astype(F)
    case("Attention", [qc, kc, vc], 23, tag="cross 4d default")
    case("Attention", [qc, kc, vc], 23, tag="cross 4d causal", is_causal=1)
    qg = rng.normal(size=(1, 4, 3, 8)).astype(F)
    kg = rng.normal(size=(1, 2, 3, 8)).astype(F)
    vg = rng.normal(size=(1, 2, 3, 8)).astype(F)
    case("Attention", [qg, kg, vg], 23, tag="gqa 4d inferred heads")
    case("Attention", [rng.normal(size=(1, 4, 16)).astype(F) for _ in range(3)], 23, tag="3d packed qkv", q_num_heads=4, kv_num_heads=4)
    case("Attention", [rng.normal(size=(1, 4, 16)).astype(F), rng.normal(size=(1, 4, 8)).astype(F), rng.normal(size=(1, 4, 8)).astype(F)], 23, tag="3d gqa q16 kv8", q_num_heads=4, kv_num_heads=2)
    case("Attention", [q4, k4, v4], 23, tag="softcap refused", refused=True, softcap=1.5)
    case("Attention", [q4, k4, v4], 23, tag="qk_matmul_output_mode 1 refused", refused=True, qk_matmul_output_mode=1)
    case("Attention", [q4, k4, v4], 23, tag="softmax_precision refused", refused=True, softmax_precision=1)
    case_sig("Attention", [q4, k4, v4], 23, outputs=2, refused=True, tag="present_key output refused")
    pk = rng.normal(size=(1, 2, 2, 8)).astype(F)
    case("Attention", [q4, k4, v4, None, pk, pk], 23, tag="past_key past_value refused", refused=True)


def recurrent():
    # Step 6: appended after attention so earlier RNG draws and cases stay put.
    # Official opset-14 text edge cases covered:
    # - layout=0 [seq, batch, ...] (layout=1 explicitly refused); hidden_size omitted
    #   (inferred from R/W) or explicit; default activations only (RNN Tanh, GRU
    #   Sigmoid/Tanh, LSTM Sigmoid/Tanh/Tanh — custom activations/alpha/beta unlisted).
    # - direction forward / reverse (Y flipped back to input time positions, Y_h final
    #   hidden) / bidirectional (N=2; W/R/B/h0/c0/P concatenated on axis 0; reverse half
    #   runs t=S-1..0).
    # - B layout [Wb_gates, Rb_gates]; LSTM W gate order [i,o,f,c] vs P order [Pi,Po,Pf]
    #   with Po multiplying current C_t and Pi/Pf multiplying C_{t-1}; GRU
    #   linear_before_reset 0 ((r*h)@Rh^T + Rbh + Wbh) vs 1 (r*(h@Rh^T + Rbh) + Wbh);
    #   optional clip applied to gate preactivation before activation; optional initial_h/c.
    # - sequence_lens refused: ONNX T1 is int32 and Tract's importer only admits a
    #   constant uniform length equal to seq_length, so partial sequences cannot reach
    #   the probe faithfully. input_forget != 0 refused (ONNX REF ignores it).
    def wm(sh):
        return (rng.normal(size=sh) * 0.4).astype(F)

    S, Bn, I, H = 5, 2, 3, 4
    x = rng.normal(size=(S, Bn, I)).astype(F)
    w1 = wm((1, H, I)); r1 = wm((1, H, H))
    case("RNN", [x, w1, r1], 14, tag="forward default", outputs=2)
    case("RNN", [x, w1, r1], 14, tag="reverse Y aligned", outputs=2, direction="reverse")
    wb = wm((2, H, I)); rb = wm((2, H, H))
    case("RNN", [x, wb, rb, np.zeros((2, 2 * H), F), None, np.full((2, Bn, H), 0.1, F)], 14, tag="bidirectional bias h0", outputs=2, direction="bidirectional")
    case("RNN", [x, w1, r1], 14, tag="explicit hidden_size and clip", outputs=2, hidden_size=4, clip=0.5)

    gw1 = wm((1, 3 * H, I)); gr1 = wm((1, 3 * H, H))
    case("GRU", [x, gw1, gr1], 14, tag="forward default", outputs=2, hidden_size=4)
    case("GRU", [x, gw1, gr1, None, None, np.full((1, Bn, H), -0.2, F)], 14, tag="linear_before_reset 1 with h0", outputs=2, linear_before_reset=1, hidden_size=4)
    gb1 = rng.normal(size=(1, 6 * H)).astype(F) * 0.3
    case("GRU", [x, gw1, gr1, gb1], 14, tag="lbr 0 bias split and clip", outputs=2, clip=0.8, linear_before_reset=0, hidden_size=4)
    case("GRU", [x, np.tile(gw1, (2, 1, 1)), np.tile(gr1, (2, 1, 1)), np.tile(gb1, (2, 1))], 18, tag="bidirectional lbr 1 opset 18", outputs=2, direction="bidirectional", linear_before_reset=1, hidden_size=4)

    lw1 = wm((1, 4 * H, I)); lr1 = wm((1, 4 * H, H))
    case("LSTM", [x, lw1, lr1], 14, tag="forward default", outputs=3)
    lb1 = rng.normal(size=(1, 8 * H)).astype(F) * 0.2
    case("LSTM", [x, lw1, lr1, lb1, None, np.zeros((1, Bn, H), F), np.full((1, Bn, H), 0.2, F)], 14, tag="reverse B and initial h c", outputs=3, direction="reverse", hidden_size=4)
    case("LSTM", [x, lw1, lr1, lb1], 14, tag="bias and clip", outputs=3, clip=0.9, hidden_size=4)
    p1 = (rng.normal(size=(1, 3 * H)) * 0.15).astype(F)
    case("LSTM", [x, lw1, lr1, lb1, None, None, None, p1], 14, tag="peephole P iof mapping", outputs=3, hidden_size=4)
    case("LSTM", [x, np.tile(lw1, (2, 1, 1)), np.tile(lr1, (2, 1, 1)), np.tile(lb1, (2, 1))], 14, tag="bidirectional LSTM", outputs=3, direction="bidirectional", hidden_size=4)

    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("RNN", [x, w1, r1, None, np.full((Bn,), S, np.int32)], 14, tag="sequence_lens refused", outputs=2)
    no("RNN", [np.transpose(x, (1, 0, 2)).copy(), w1, r1], 14, tag="layout 1 refused", outputs=2, layout=1)
    no("RNN", [x, w1, r1], 14, tag="custom activations refused", outputs=2, activations=["Relu"])
    case("RNN", [x, w1, r1], 22, tag="opset 22", outputs=2)
    no("GRU", [x, gw1, gr1], 14, tag="linear_before_reset 2 refused", outputs=2, linear_before_reset=2)
    no("LSTM", [x, lw1, lr1], 14, tag="input_forget 1 refused", outputs=3, input_forget=1)
    case("LSTM", [x, lw1, lr1], 14, tag="Y and Y_h without Y_c", outputs=2)



def recurrent_optional():
    # Appended last so all earlier RNG draws and case byte strings stay unchanged.
    S2, B2, I2, H2 = 4, 2, 3, 3
    xs = rng.normal(size=(S2, B2, I2)).astype(F)
    wl = (rng.normal(size=(1, 4 * H2, I2)) * 0.3).astype(F)
    rl = (rng.normal(size=(1, 4 * H2, H2)) * 0.3).astype(F)
    w_r = (rng.normal(size=(1, H2, I2)) * 0.3).astype(F)
    r_r = (rng.normal(size=(1, H2, H2)) * 0.3).astype(F)
    for mask in [(1,1,1), (1,1,0), (1,0,1), (1,0,0), (0,1,1), (0,1,0), (0,0,1)]:
        label = f"demand {mask[0]}{mask[1]}{mask[2]}"
        names3 = ["seq" if mask[0] else "", "hid" if mask[1] else "", "cell" if mask[2] else ""]
        case("LSTM", [xs, wl, rl], 14, tag=f"optional {label}", out_names=names3)
    case("RNN", [xs, w_r, r_r], 14, tag="optional Y only", out_names=["only_seq"])
    case("RNN", [xs, w_r, r_r], 14, tag="optional empty Y with Y_h", out_names=["", "only_h"])
    case("RNN", [xs, w_r, r_r], 14, tag="slot 0 name is arbitrary", out_names=["tensor_named_like_h"])
    gw3 = (rng.normal(size=(1, 3 * H2, I2)) * 0.3).astype(F)
    gr3 = (rng.normal(size=(1, 3 * H2, H2)) * 0.3).astype(F)
    case("GRU", [xs, gw3, gr3], 14, tag="optional Y only", out_names=["g_seq"])
    case("GRU", [xs, gw3, gr3], 14, tag="optional empty Y with Y_h", out_names=["", "g_h"])


def packed_heads():
    # Appended last, no RNG draws, so all earlier cases stay unchanged.
    # Head size 2 is no multiple of the 3 KV heads, but the head counts match.
    q = (np.arange(12, dtype=F) / 12).reshape(1, 2, 6)
    case("Attention", [q, q, q], 23, tag="3d packed head size not a multiple of heads", q_num_heads=3, kv_num_heads=3)
    # 3 query heads over 2 KV heads do not divide, though the head size 2 does.
    k = (np.arange(8, dtype=F) / 8).reshape(1, 2, 4)
    case("Attention", [q, k, k], 23, tag="3d packed heads not divisible refused", refused=True, q_num_heads=3, kv_num_heads=2)
    # No case here where this crate rounds once and ONNX Runtime 1.32 does not:
    # LRN with a large channel outside the window (inf there), RMSNormalization
    # and Attention scores above the f32 range, GroupNormalization with an epsilon
    # below 2^-24, MeanVarianceNormalization without variance. The unit tests in
    # lance-graph-onnx cover them.


def quantized_edges():
    # Appended last, no RNG draws, so all earlier cases stay unchanged.
    # No NaN case: it gives the zero point here and the lowest code in ONNX
    # Runtime. The unit tests in lance-graph-onnx cover it.
    # The scale of these ranges is 0 or infinite in f32.
    case("DynamicQuantizeLinear", [F([1e-43, 0])], outputs=3, tag="range too small refused", refused=True)
    case("DynamicQuantizeLinear", [F([3e38, -3e38])], outputs=3, tag="range too large refused", refused=True)


def batched_matmul():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    own = np.random.default_rng(20261229)
    U8, I8 = np.uint8, np.int8
    codes = lambda t, *s: own.integers(np.iinfo(t).min, np.iinfo(t).max + 1, s).astype(t)
    case("MatMulInteger", [codes(U8, 2, 5, 7), codes(I8, 7, 6), U8(131), I8(0)], 13, tag="3-D by weight", consts=(1, 2, 3))
    case("MatMulInteger", [codes(I8, 2, 5, 7), codes(I8, 7, 6), I8(-9), codes(I8, 6)], 13, tag="3-D by weight, zp per column", consts=(1, 2, 3))
    case("MatMulInteger", [codes(U8, 3, 5, 7), codes(U8, 3, 7, 6), U8(17), U8(200)], 13, tag="3-D by 3-D")
    case("MatMulInteger", [codes(U8, 2, 1, 5, 7), codes(I8, 3, 7, 6), U8(3), I8(-4)], 18, tag="4-D by 3-D, batches broadcast")
    case("MatMulInteger", [codes(U8, 5, 7), codes(I8, 2, 7, 6)], 13, tag="2-D by 3-D no zp")
    case("MatMulInteger", [codes(U8, 2, 5, 7), codes(I8, 2, 7, 6), U8(3), codes(I8, 2, 1, 6)], 13, tag="3-D by 3-D, zp per batch and column")
    case("MatMulInteger", [codes(U8, 7), codes(I8, 7, 6)], 13, tag="1-D refused", refused=True)
    qmm = lambda a, za, b, zb, zy, sy, **k: case("QLinearMatMul", [a, F(0.02), za, b, F(0.01), zb, F(sy), zy], 13, consts=(1, 2, 4, 5, 6, 7), **k)
    qmm(codes(U8, 2, 5, 7), U8(120), codes(I8, 7, 6), I8(3), U8(128), 0.06, tag="3-D by weight")
    qmm(codes(I8, 3, 5, 7), I8(-9), codes(I8, 3, 7, 6), I8(4), I8(-5), 0.06, tag="3-D by 3-D")
    qmm(codes(U8, 2, 1, 5, 7), U8(130), codes(U8, 3, 7, 6), U8(125), U8(99), 0.06, tag="4-D by 3-D, batches broadcast")


def newer_opsets():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    own = np.random.default_rng(20261230)
    U8, I8 = np.uint8, np.int8
    x = own.normal(size=(2, 5, 3)).astype(F) * 40
    s2 = own.uniform(0.1, 0.5, (2, 3, 3)).astype(F)
    z2 = own.integers(-20, 20, (2, 3, 3)).astype(I8)
    case("QuantizeLinear", [x, s2, z2], 21, tag="blocks of 2, last one short", axis=1, block_size=2)
    case("QuantizeLinear", [x, s2], 23, tag="blocks, output_dtype i8, precision f32", axis=-2, block_size=2, output_dtype=3, precision=1)
    case("QuantizeLinear", [x, F(0.4), I8(5)], 25, tag="output_dtype as the zero point", output_dtype=3)
    q = own.integers(0, 256, (2, 5, 3)).astype(U8)
    case("DequantizeLinear", [q, s2, own.integers(0, 256, (2, 3, 3)).astype(U8)], 21, tag="blocks of 2, last one short", axis=1, block_size=2)
    case("DequantizeLinear", [q, s2], 23, tag="blocks no zp, output_dtype f32", axis=-2, block_size=2, output_dtype=1)
    q0 = own.integers(-128, 128, (5, 4)).astype(I8)
    case("DequantizeLinear", [q0, own.uniform(0.1, 0.5, (2, 4)).astype(F), own.integers(-9, 9, (2, 4)).astype(I8)], 21, tag="blocks on axis 0", axis=0, block_size=3)
    case("Cast", [F([1.5, -2, 0])], 19, tag="to i32 with saturate", to=6, saturate=0)
    case("CastLike", [F([1.5, -2, 0]), J([0])], 24, tag="saturate and round_mode", saturate=1, round_mode="up")
    case("Resize", [own.normal(size=(1, 1, 4, 4)).astype(F), None, F([1, 1, 2, 1.5])], 19, tag="opset 19 linear", mode="linear")
    # In eighths: elsewhere ONNX Runtime's f32 cubic is up to 9e-7 from the exact value.
    case("GridSample", [own.normal(size=(1, 1, 4, 4)).astype(F), (own.integers(-10, 11, (1, 3, 3, 2)) / 8).astype(F)], 22, tag="opset 22 cubic", mode="cubic")
    case("Attention", [own.normal(size=(1, 2, 3, 4)).astype(F)] * 3, 24, tag="opset 24", is_causal=1)
    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("QuantizeLinear", [x, F(0.4)], 21, tag="output_dtype u16 refused", output_dtype=4)
    no("AveragePool", [own.normal(size=(1, 1, 6, 6)).astype(F)], 19, tag="dilations 2 refused", kernel_shape=[2, 2], dilations=[2, 2])
    no("Resize", [own.normal(size=(1, 1, 4, 4)).astype(F), None, F([1, 1, 2, 2])], 19, tag="half_pixel_symmetric refused", mode="linear", coordinate_transformation_mode="half_pixel_symmetric")
    no("DFT", [own.normal(size=(1, 6, 1)).astype(F)], 20, tag="opset 20 axis as input refused")
    no("Attention", [own.normal(size=(1, 2, 3, 4)).astype(F)] * 3 + [None, None, None, np.array([2], I)], 24, tag="nonpad_kv_seqlen refused")
    no("Attention", [own.normal(size=(1, 2, 3, 4)).astype(F)] * 3, 25, tag="left_window_size refused", left_window_size=1)
    case_sig("DFT", [own.normal(size=(1, 6, 1)).astype(F)], 20, tag="opset 20 of a constant refused", consts=(0,), refused=True)


def qlinear_matmul_rows_and_columns():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    # ONNX Runtime has a kernel for a value per column of b only; the reference
    # evaluator gives the others, but not the vector [M] for a, which the unit
    # tests in lance-graph-onnx cover.
    own = np.random.default_rng(20261231)
    U8, I8 = np.uint8, np.int8
    codes = lambda t, *s: own.integers(np.iinfo(t).min, np.iinfo(t).max + 1, s).astype(t)
    scale = lambda by, *s: (by * own.uniform(0.6, 1.4, s)).astype(F)
    point = lambda t, *s: own.integers(-9, 10, s).astype(I8) if t is I8 else own.integers(118, 138, s).astype(U8)

    def qmm(sa, sb, a=(), b=(), y=(), t=I8, **k):
        case("QLinearMatMul", [codes(U8, *sa), scale(0.02, *a), point(U8, *a), codes(t, *sb), scale(0.01, *b), point(t, *b), scale(0.06, *y), point(U8, *y)], 21, consts=(1, 2, 4, 5, 6, 7), **k)

    qmm((5, 7), (7, 6), b=(6,), tag="b per column")
    qmm((5, 7), (7, 6), b=(6,), t=U8, tag="b u8 per column")
    qmm((2, 5, 7), (7, 6), b=(6,), tag="3-D by weight, b per column")
    qmm((2, 5, 7), (2, 7, 6), b=(2, 1, 6), tag="3-D, b per batch and column")
    qmm((5, 7), (7, 6), a=(5, 1), tag="a per row")
    qmm((2, 5, 7), (7, 6), a=(2, 5, 1), b=(6,), tag="a per batch and row, b per column")
    qmm((5, 7), (7, 6), y=(5, 1), tag="y per row")
    qmm((2, 5, 7), (7, 6), b=(6,), y=(2, 1, 6), tag="y per batch and column")
    qmm((5, 7), (7, 6), b=(7,), tag="b_scale of the wrong length refused", refused=True)
    qmm((5, 7), (7, 6), y=(5,), tag="y_scale as a vector refused", refused=True)


def any_axis():
    # Appended last, with its own seed, so all earlier cases stay unchanged.
    x = np.random.default_rng(20261229).standard_normal((3, 4, 5, 2)).astype(F)
    i1, i2 = np.array([2, 0, -1, 2], I), np.array([[1, -3], [0, 2]], I)
    case("Gather", [x[..., 0, 0], i2], tag="rows of a matrix")
    case("Gather", [x, i2], tag="axis 0 rank 4")
    case("Gather", [x[..., 0, 0], i1], tag="columns of a matrix", axis=1)
    case("Gather", [x, np.array([[1, 0, 2], [2, 2, -3]], I)], tag="axis 1, 2 x 3 indices", axis=1)
    case("Gather", [x, i1], consts=(1,), tag="axis 1", axis=1)
    case("Gather", [x, np.array(-2, I)], consts=(1,), tag="scalar index drops the axis", axis=2)
    case("Gather", [x, i2.astype(J)], tag="last axis, i32", axis=-2)
    case("Gather", [x[0, 0, :, 0], np.array(1, I)], tag="a scalar from a vector")
    case("Gather", [x, np.zeros((0,), I)], tag="no index", axis=1)
    for keep in (0, 1):
        k = f"keepdims {keep}"
        case("ReduceMean", [x], tag=f"last axis {k}", axes=[-1], keepdims=keep)
        case("ReduceMean", [x], tag=f"axis 1 {k}", axes=[1], keepdims=keep)
        case("ReduceMean", [x], tag=f"axes 2 3 {k}", axes=[2, 3], keepdims=keep)
        case("ReduceMean", [x], tag=f"axes 0 -2 {k}", axes=[0, -2], keepdims=keep)
        case("ReduceMean", [x], tag=f"all {k}", keepdims=keep)
        case("ReduceMean", [x, np.array([1, 3], I)], 18, consts=(1,), tag=f"axes input {k}", keepdims=keep)
        case("ReduceMean", [x, np.array([], I)], 18, consts=(1,), tag=f"noop {k}", keepdims=keep, noop_with_empty_axes=1)
    for ax in (0, 1, 2, 3):
        case("Softmax", [x * 8], tag=f"axis {ax}", axis=ax)
    case("Softmax", [x * 8], tag="axis -3", axis=-3)
    no = lambda *a, **k: case(*a, refused=True, **k)
    no("Gather", [x, np.array([4], I)], consts=(1,), tag="constant index outside", axis=1)
    no("Gather", [x, np.array([4], I)], tag="index outside", axis=1)
    no("ReduceMean", [x[:, :0]], tag="mean of nothing", axes=[1])


def automatic_padding():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    # Even kernels and extents, so that the padding is odd and its side shows.
    own = np.random.default_rng(20270101)
    U8, I8 = np.uint8, np.int8
    # Whole numbers: ONNX Runtime's f32 convolutions round at every step.
    whole = lambda *s: own.integers(-20, 21, s).astype(F)
    codes = lambda t, *s: own.integers(np.iinfo(t).min, np.iinfo(t).max + 1, s).astype(t)
    x, w = whole(2, 4, 7, 6), whole(6, 2, 4, 3)
    small = own.integers(-20, 21, (6, 2, 4, 3)).astype(I8)
    for mode in ("SAME_UPPER", "SAME_LOWER", "VALID"):
        k = dict(auto_pad=mode)
        case("Conv", [x, w, whole(6)], 13, consts=(1, 2), tag=mode, group=2, strides=[2, 1], **k)
        case("MaxPool", [x], 13, tag=mode, kernel_shape=[4, 3], strides=[2, 2], **k)
        case("AveragePool", [x], 13, tag=mode, kernel_shape=[4, 3], strides=[2, 2], **k)
        case("AveragePool", [x], 13, tag=mode + " count_include_pad", kernel_shape=[4, 3], strides=[2, 2], count_include_pad=1, **k)
        case("ConvInteger", [codes(U8, 2, 4, 7, 6), codes(I8, 6, 2, 4, 3), U8(99)], 13, consts=(2,), tag=mode, group=2, strides=[2, 1], **k)
        case("QLinearConv", [codes(U8, 2, 4, 7, 6), F(0.02), U8(120), small, F(0.05), I8(0), F(0.05), U8(130)], 13, consts=(1, 2, 3, 4, 5, 6, 7), tag=mode, group=2, strides=[2, 1], **k)
        case("ConvTranspose", [whole(1, 2, 3, 4), whole(2, 3, 5, 4)], 13, tag=mode, strides=[2, 1], **k)
        case("ConvTranspose", [whole(1, 2, 3, 4), whole(2, 3, 4, 4)], 13, tag=mode + " output_shape", strides=[2, 1], output_shape=[7, 6], **k)
    # A kernel of 1 with stride 2 asks for no padding.
    case("Conv", [x, whole(3, 4, 1, 1)], 13, consts=(1,), tag="SAME_UPPER kernel 1 stride 2", strides=[2, 2], auto_pad="SAME_UPPER")
    case("Conv", [x, whole(3, 4, 3, 3)], 13, consts=(1,), tag="VALID dilation 2", dilations=[2, 2], auto_pad="VALID")
    case("ConvTranspose", [whole(1, 2, 3, 3), whole(2, 1, 3, 3)], 13, tag="output_shape one larger", strides=[2, 2], output_shape=[8, 8])
    # ONNX Runtime refuses SAME with a dilation: these are from the reference evaluator.
    case("Conv", [x, whole(3, 4, 2, 3)], 13, consts=(1,), tag="SAME_UPPER dilation 3 and 2", strides=[2, 1], dilations=[3, 2], auto_pad="SAME_UPPER")
    case("Conv", [x, whole(3, 4, 2, 3)], 13, consts=(1,), tag="SAME_LOWER dilation 3 and 2", strides=[2, 1], dilations=[3, 2], auto_pad="SAME_LOWER")
    case("ConvInteger", [codes(U8, 1, 4, 7, 6), codes(I8, 3, 4, 2, 3), U8(99)], 13, consts=(2,), tag="SAME_UPPER dilation 3 and 2", strides=[2, 1], dilations=[3, 2], auto_pad="SAME_UPPER")
    no = lambda op, inputs, *a, **k: case(op, inputs, *a, refused=True, **k)
    no("Conv", [x, whole(3, 4, 3, 3)], 13, consts=(1,), tag="pads with auto_pad refused", pads=[1, 1, 1, 1], auto_pad="SAME_UPPER")
    no("ConvTranspose", [whole(1, 2, 3, 3), whole(2, 1, 2, 2)], 13, tag="SAME_UPPER kernel 2 stride 3 refused", strides=[3, 3], auto_pad="SAME_UPPER")


def one_and_three_axes():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    # Whole numbers: ONNX Runtime's f32 convolutions round at every step.
    own = np.random.default_rng(20270102)
    U8, I8 = np.uint8, np.int8
    whole = lambda *s: own.integers(-20, 21, s).astype(F)
    codes = lambda t, *s: own.integers(np.iinfo(t).min, np.iinfo(t).max + 1, s).astype(t)
    small = lambda *s: own.integers(-20, 21, s).astype(I8)
    # Extents, kernels, strides, dilations and pads differ on every axis.
    for name, x, k, s, d, p, up in (
        ("1-D", [9], [3], [2], [2], [1, 2], [4]),
        ("3-D", [7, 6, 5], [2, 3, 1], [2, 1, 3], [3, 1, 2], [1, 2, 0, 0, 1, 1], [3, 2, 4]),
    ):
        case("Conv", [whole(2, 4, *x), whole(6, 2, *k), whole(6)], 13, consts=(1, 2), tag=name + " group 2", group=2, strides=s, dilations=d, pads=p)
        case("Conv", [whole(2, 4, *x), whole(3, 4, *k)], 13, consts=(1,), tag=name + " defaults")
        case("Conv", [whole(1, 4, *x), whole(4, 1, *k)], 13, consts=(1,), tag=name + " depthwise SAME_LOWER", group=4, strides=[2] * len(x), auto_pad="SAME_LOWER")
        case("ConvInteger", [codes(U8, 2, 4, *x), codes(I8, 6, 2, *k), U8(99), I8(-3)], 13, consts=(2, 3), tag=name + " zero points", group=2, strides=s, dilations=d, pads=p)
        case("QLinearConv", [codes(U8, 2, 4, *x), F(0.02), U8(120), small(6, 2, *k), F([0.05, 0.1, 0.2, 0.1, 0.05, 0.1]), np.zeros(6, I8), F(0.1), U8(130), own.integers(-500, 500, 6).astype(J)], 13, consts=(1, 2, 3, 4, 5, 6, 7, 8), tag=name + " per channel, bias", group=2, strides=s, dilations=d, pads=p)
        case("ConvTranspose", [whole(2, 4, *up), whole(4, 3, *k), whole(6)], 13, tag=name + " group 2", group=2, strides=s, dilations=d, pads=p, output_padding=[int(max(q) > 1) for q in zip(s, d)])
        case("ConvTranspose", [whole(1, 2, *up), whole(2, 3, *[4] * len(x))], 13, tag=name + " SAME_UPPER", strides=[2] * len(x), auto_pad="SAME_UPPER")
        case("ConvTranspose", [whole(1, 2, *up), whole(2, 3, *[3] * len(x))], 13, tag=name + " output_shape", strides=[2] * len(x), output_shape=[2 * u for u in up])
    case("Conv", [whole(1, 1, 3, 3, 3, 3), whole(1, 1, 2, 2, 2, 2)], 13, consts=(1,), tag="4-D refused", refused=True)


def contributed():
    # Appended last with its own generator, so all earlier cases stay unchanged.
    own = np.random.default_rng(20270103)
    U8 = np.uint8
    one = lambda op, inputs, **k: case(op, inputs, 21, contrib=True, **k)
    no = lambda op, inputs, **k: one(op, inputs, refused=True, **k)
    real = lambda *s: own.standard_normal(s).astype(F)
    # Whole numbers and powers of two: ONNX Runtime's sums are f32 at every step.
    whole = lambda *s: own.integers(-9, 10, s).astype(F)
    step = lambda *s: own.choice(np.array([0.25, 0.5, 1, 2, -1], F), s)
    code = lambda *s: own.integers(0, 256, s).astype(U8)

    # 70 columns in blocks of 32 are three blocks, the last one not full.
    a, b, sc, zp = whole(2, 3, 70), code(50, 3, 16), step(50, 3), code(50, 2)
    k = dict(K=70, N=50, bits=4, block_size=32)
    one("MatMulNBits", [a, b, sc, zp], consts=(1, 2, 3), tag="zero points", **k)
    one("MatMulNBits", [a[0], b, sc], consts=(1, 2), tag="no zero points", accuracy_level=1, **k)
    one("MatMulNBits", [whole(1, 64), code(200, 4, 8), step(800)], consts=(1, 2), tag="block 16, flat scales", K=64, N=200, block_size=16)
    no("MatMulNBits", [a, code(50, 3, 32), sc], consts=(1, 2), tag="8 bits refused", K=70, N=50, bits=8, block_size=32)
    no("MatMulNBits", [a, b, sc, None, None, whole(50)], consts=(1, 2, 5), tag="bias refused", **k)
    no("MatMulNBits", [a, b, sc, whole(50, 3)], consts=(1, 2, 3), tag="f32 zero points refused", **k)

    def four(t, *s):
        # 21 is uint4, 22 int4: two to a byte, the earlier one low.
        v = own.integers(0, 16, int(np.prod(s)) + 1).astype(U8)[: int(np.prod(s))]
        v = np.append(v, np.zeros(len(v) % 2, U8))
        return onnx.TensorProto(data_type=t, dims=s, raw_data=(v[::2] | v[1::2] << 4).tobytes())

    # An odd number of columns: every second row starts within a byte.
    k = dict(block_size=16, gather_axis=0, quantize_axis=1)
    one("GatherBlockQuantized", [four(21, 7, 37), I([[6, 0, -7], [1, -1, 3]]), real(7, 3), four(21, 7, 3)], consts=(2,), tag="zero points", **k)
    one("GatherBlockQuantized", [four(21, 7, 37), J([5, 1]), real(7, 3)], consts=(2,), tag="i32, no zero points", **k)
    one("GatherBlockQuantized", [four(21, 4, 130), I(2), real(4, 2)], consts=(2,), tag="defaults")
    no("GatherBlockQuantized", [four(22, 7, 37), I([5, 1]), real(7, 3)], consts=(2,), tag="int4 refused", **k)
    no("GatherBlockQuantized", [four(21, 7, 32), I([5, 1]), real(1, 32)], consts=(2,), tag="blocks down the columns refused", block_size=16, gather_axis=1, quantize_axis=0)
    no("GatherBlockQuantized", [four(21, 7, 37), I([7]), real(7, 3)], consts=(2,), tag="outside refused", **k)

    x = real(2, 3, 8)
    one("SimplifiedLayerNormalization", [x, real(8)], consts=(1,), tag="defaults")
    one("SimplifiedLayerNormalization", [x, real(3, 8)], consts=(1,), tag="axis 1", axis=1, epsilon=0.25, stash_type=1)
    no("SimplifiedLayerNormalization", [x, real(8)], consts=(1,), tag="deviation refused", outputs=2)
    # So small that the default epsilon decides.
    skip = lambda f=1.0, **k: one("SkipSimplifiedLayerNormalization", [x * F(f), real(2, 3, 8) * F(f), real(8)], consts=(2,), **k)
    skip(tag="epsilon", epsilon=1e-6)
    skip(1e-6, tag="default epsilon")
    skip(tag="with the sum", epsilon=1e-6, out_names=["y0", "", "", "y3"])
    no("SkipSimplifiedLayerNormalization", [x, x, real(8), real(8)], consts=(2, 3), tag="bias refused")

    # ONNX Runtime wants a head size that is a multiple of 16 here.
    q, kv = real(2, 3, 64), lambda n: real(2, n, 32)
    count = lambda *v: np.array(v, J)
    turn = [np.cos(real(9, 8)), np.sin(real(9, 8))]
    k = dict(outputs=3, num_heads=4, kv_num_heads=2)
    one("GroupQueryAttention", [q, kv(3), kv(3), None, None, count(2, 2), J(3)], tag="no cache", **k)
    # ... and one row at a time where several tokens meet a cache.
    row = [q[:1], real(1, 3, 32), real(1, 3, 32), real(1, 2, 4, 16), real(1, 2, 4, 16), count(6), J(7)]
    one("GroupQueryAttention", row + turn, tag="cache and rotary", do_rotary=1, scale=0.3, local_window_size=-1, softcap=0.0, **k)
    one("GroupQueryAttention", row + turn, tag="interleaved", do_rotary=1, rotary_interleaved=1, **k)
    one("GroupQueryAttention", [q[:, :1], kv(1), kv(1), real(2, 2, 4, 16), real(2, 2, 4, 16), count(4, 4), J(5)] + turn, tag="one token", do_rotary=1, **k)
    no("GroupQueryAttention", [q, kv(3), kv(3), None, None, count(2, 1), J(3)], tag="padded row refused", **k)
    no("GroupQueryAttention", [q, kv(3), kv(3), real(2, 2, 9, 16), real(2, 2, 9, 16), count(2, 2), J(3)], tag="spare room refused", **k)
    no("GroupQueryAttention", [q, kv(3), kv(3), None, None, count(2, 2), J(3)], tag="window refused", local_window_size=2, **k)
    no("GroupQueryAttention", [q, kv(3), kv(3), None, None, count(2, 2), J(3), None, None, None, real(2, 1, 3, 3)], tag="attention bias refused", **k)
    no("GroupQueryAttention", [q, kv(3), kv(3), None, None, count(2, 2), J(3)], tag="softcap refused", softcap=2.0, **k)

    one("MultiHeadAttention", [q, real(2, 5, 64), real(2, 5, 64)], tag="defaults", num_heads=4)
    one("MultiHeadAttention", [q, q, q], tag="scale", num_heads=8, scale=0.125)
    no("MultiHeadAttention", [q, q, q, real(192)], tag="bias refused", num_heads=4)
    no("MultiHeadAttention", [q, q, q, None, None, real(2, 4, 3, 3)], tag="attention bias refused", num_heads=4)
    # Tables narrower than half a head turn only its first elements.
    row = [real(1, 3, 128), real(1, 3, 64), real(1, 3, 64), real(1, 2, 4, 32), real(1, 2, 4, 32), count(6), J(7)]
    for i in (0, 1):
        one("GroupQueryAttention", row + turn, tag="half a turn" + ", interleaved" * i, do_rotary=1, rotary_interleaved=i, **k)
    no("GroupQueryAttention", [q, kv(3), real(2, 3, 16), None, None, count(2, 2), J(3)], tag="narrower value refused", **k)
    no("MultiHeadAttention", [q, real(2, 5, 64), real(2, 5, 32)], tag="narrower value refused", num_heads=4)
    # A 127 in every block makes the rounding of A to 8 bits exact.
    ones = whole(3, 70); ones[:, ::32] = 127
    one("MatMulNBits", [ones, b, sc, zp], consts=(1, 2, 3), tag="A in 8 bits", accuracy_level=4, K=70, N=50, bits=4, block_size=32)


if __name__ == "__main__":
    for part in (unary, several, reductions, shapes, refusals, carriers, normalizations, quantized, shapes_search, review_fixes, signal, attention, recurrent, recurrent_optional, packed_heads, quantized_edges, batched_matmul, newer_opsets, qlinear_matmul_rows_and_columns, any_axis, automatic_padding, one_and_three_axes, contributed):
        part()
    with open("fixtures/ops/single.json", "w") as f:
        json.dump({"ort": ort.__version__, "onnx": onnx.__version__, "cases": CASES}, f, separators=(",", ":"))
        f.write("\n")
    print(len(CASES), "cases;", [c["name"] for c in CASES if c["oracle"] == "reference"], "from the reference evaluator")
