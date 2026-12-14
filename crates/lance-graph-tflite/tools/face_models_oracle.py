"""Oracle for the MediaPipe face models (EXO-628, PR E): LiteRT BUILTIN_REF outputs
and an independent float64 ground truth (numpy, the graph's ops implemented
directly from the FP16 weights widened exactly to float64; LiteRT is NOT used
for the truth).

usage: python -I face_models_oracle.py detector  MODEL OUTDIR
       python -I face_models_oracle.py landmarks MODEL OUTDIR
       python -I face_models_oracle.py blendshape MODEL_DIR_FIXTURE      (adds truth_67x52.f64)
       python -I face_models_oracle.py quant KIND FIXTURE_DIR            (Codec9-width measurements)
       python -I face_models_oracle.py sim KIND MODEL FIXTURE_DIR        (idealised Codec9 conv lane error)

detector/landmarks write OUTDIR/{model.tflite, inputs.f32, litert_o<j>.f32,
truth_o<j>.f64, meta.json}. Inputs are seeded synthetic: detector uniform
[-1, 1] (128x128x3), landmarks uniform [0, 1] (256x256x3); three strata =
seeds 0, 1, 2 with four inputs each."""

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import tflite
from ai_edge_litert import interpreter as lit

SHA = {
    "detector": "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    "landmarks": "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5",
    "blendshape": "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082",
}
SHAPE = {"detector": (128, 128, 3), "landmarks": (256, 256, 3)}
LOW = {"detector": -1.0, "landmarks": 0.0}
STRATA = (0, 1, 2)
PER_STRATUM = 4

OPS = {
    getattr(tflite.BuiltinOperator, k): k
    for k in dir(tflite.BuiltinOperator)
    if not k.startswith("_")
}


class Graph:
    def __init__(self, raw):
        self.m = tflite.Model.GetRootAsModel(raw, 0)
        self.g = self.m.Subgraphs(0)
        self.consts = {}
        for i in range(self.g.TensorsLength()):
            t = self.g.Tensors(i)
            buf = self.m.Buffers(t.Buffer()).DataAsNumpy()
            if isinstance(buf, int) or len(buf) == 0:
                continue
            dt = {0: "<f4", 1: "<f2", 2: "<i4"}[t.Type()]
            arr = np.frombuffer(bytes(buf), dtype=dt).reshape(
                [t.Shape(j) for j in range(t.ShapeLength())]
            )
            # exact widening: binary16/binary32 -> float64
            self.consts[i] = arr.astype(np.float64 if t.Type() != 2 else np.int64)
        self.ops = []
        for k in range(self.g.OperatorsLength()):
            o = self.g.Operators(k)
            code = self.m.OperatorCodes(o.OpcodeIndex())
            name = OPS[max(code.DeprecatedBuiltinCode(), code.BuiltinCode())]
            self.ops.append(
                (
                    name,
                    o,
                    [o.Inputs(j) for j in range(o.InputsLength())],
                    [o.Outputs(j) for j in range(o.OutputsLength())],
                )
            )

    def shape(self, i):
        t = self.g.Tensors(i)
        return [t.Shape(j) for j in range(t.ShapeLength())]

    def options(self, o, cls):
        opt = cls()
        tb = o.BuiltinOptions()
        opt.Init(tb.Bytes, tb.Pos)
        return opt


def same_pad(n, k, s):
    out = -(-n // s)
    total = max((out - 1) * s + k - n, 0)
    return out, total // 2, total - total // 2


def windows(x, kh, kw, sh, sw, padding, fill):
    _, h, w, _ = x.shape
    if padding == 0:  # SAME
        oh, pt, pb = same_pad(h, kh, sh)
        ow, pl, pr = same_pad(w, kw, sw)
    else:
        oh, pt, pb = (h - kh) // sh + 1, 0, 0
        ow, pl, pr = (w - kw) // sw + 1, 0, 0
    xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), constant_values=fill)
    for ky in range(kh):
        for kx in range(kw):
            yield (
                ky,
                kx,
                xp[:, ky : ky + sh * oh : sh, kx : kx + sw * ow : sw, :],
            )


def act(x, a):
    return np.maximum(x, 0.0) if a == 1 else x


def run_f64(gr, x, q=None):
    """Evaluate the graph in float64 from the exactly widened constants."""
    v = dict(gr.consts)
    v[gr.g.Inputs(0)] = x.astype(np.float64)
    for k, (name, o, ins, outs) in enumerate(gr.ops):
        a = [v.get(i) if i >= 0 else None for i in ins]
        if q is not None and name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            a = q.apply(k, a)
        if name == "DEQUANTIZE":
            r = a[0]
        elif name == "CONV_2D":
            op = gr.options(o, tflite.Conv2DOptions)
            w = a[1]
            acc = 0.0
            for ky, kx, win in windows(
                a[0],
                w.shape[1],
                w.shape[2],
                op.StrideH(),
                op.StrideW(),
                op.Padding(),
                0.0,
            ):
                acc = acc + np.tensordot(win, w[:, ky, kx, :], axes=([3], [1]))
            r = act(acc + a[2], op.FusedActivationFunction())
        elif name == "DEPTHWISE_CONV_2D":
            op = gr.options(o, tflite.DepthwiseConv2DOptions)
            w = a[1]
            acc = 0.0
            for ky, kx, win in windows(
                a[0],
                w.shape[1],
                w.shape[2],
                op.StrideH(),
                op.StrideW(),
                op.Padding(),
                0.0,
            ):
                acc = acc + win * w[0, ky, kx, :]
            r = act(acc + a[2], op.FusedActivationFunction())
        elif name == "MAX_POOL_2D":
            op = gr.options(o, tflite.Pool2DOptions)
            r = None
            for _, _, win in windows(
                a[0],
                op.FilterHeight(),
                op.FilterWidth(),
                op.StrideH(),
                op.StrideW(),
                op.Padding(),
                -np.inf,
            ):
                r = win if r is None else np.maximum(r, win)
            r = act(r, op.FusedActivationFunction())
        elif name in ("ADD", "SUB", "MUL"):
            f = {"ADD": np.add, "SUB": np.subtract, "MUL": np.multiply}[name]
            r = f(a[0], a[1])
        elif name == "DIV":
            r = a[0] / a[1]
        elif name == "RELU":
            r = np.maximum(a[0], 0.0)
        elif name == "PRELU":
            r = np.where(a[0] >= 0, a[0], a[0] * a[1])
        elif name == "PAD":
            p = a[1].astype(int)
            r = np.pad(a[0], [(int(p[d, 0]), int(p[d, 1])) for d in range(len(p))])
        elif name in ("MEAN", "SUM"):
            op = gr.options(o, tflite.ReducerOptions)
            ax = tuple(int(i) for i in a[1].reshape(-1))
            f = np.mean if name == "MEAN" else np.sum
            r = f(a[0], axis=ax, keepdims=bool(op.KeepDims()))
        elif name == "SQRT":
            r = np.sqrt(a[0])
        elif name == "RSQRT":
            r = 1.0 / np.sqrt(a[0])
        elif name == "NEG":
            r = -a[0]
        elif name == "SQUARED_DIFFERENCE":
            r = (a[0] - a[1]) ** 2
        elif name == "LOGISTIC":
            r = 1.0 / (1.0 + np.exp(-a[0]))
        elif name == "RESHAPE":
            r = a[0].reshape(gr.shape(outs[0]))
        elif name == "TRANSPOSE":
            r = np.transpose(a[0], [int(i) for i in a[1]])
        elif name == "CONCATENATION":
            op = gr.options(o, tflite.ConcatenationOptions)
            r = np.concatenate(a, axis=op.Axis())
        elif name == "STRIDED_SLICE":
            op = gr.options(o, tflite.StridedSliceOptions)
            sl = []
            for d in range(a[0].ndim):
                b = None if op.BeginMask() >> d & 1 else int(a[1][d])
                e = None if op.EndMask() >> d & 1 else int(a[2][d])
                if op.ShrinkAxisMask() >> d & 1:
                    sl.append(int(a[1][d]))
                else:
                    sl.append(slice(b, e, int(a[3][d])))
            r = a[0][tuple(sl)]
        else:
            raise NotImplementedError(name)
        v[outs[0]] = r
    return [v[g] for g in [gr.g.Outputs(j) for j in range(gr.g.OutputsLength())]]


class Codec9Sim:
    """Idealised resident Codec9 / PmMac convolution (a LOWER bound on its error):
    weights per output channel on 255 levels (scale max|w|/255), the conv input
    on 255 levels with a per-tensor scale calibrated as max|x|/255 over the
    corpus; products and sums are then exact (float64 stands in for the integer
    accumulator), and no other op adds error. `only` restricts the encoding to
    the given conv op indices (per-layer sensitivity)."""

    def __init__(self, cal=None, only=None):
        self.cal = {} if cal is None else cal
        self.rec = cal is None
        self.only = only

    def apply(self, k, a):
        if self.rec:
            self.cal[k] = max(self.cal.get(k, 0.0), float(np.abs(a[0]).max()))
            return a
        if self.only is not None and k not in self.only:
            return a
        sx = self.cal[k] / 255.0
        w = a[1]
        ax = tuple(range(1, w.ndim))
        sw = np.abs(w).max(axis=ax, keepdims=True) / 255.0
        sw[sw == 0] = 1.0
        xq = np.rint(a[0] / sx) * sx if sx > 0 else a[0]
        return [xq, np.rint(w / sw) * sw] + list(a[2:])


def quant_sim(kind, model, fx):
    """Whole-graph and per-layer error of the idealised Codec9 lane."""
    raw = load(kind, model)
    gr = Graph(raw)
    n_out = gr.g.OutputsLength()
    X = np.fromfile(os.path.join(fx, "inputs.f32"), "<f4").reshape((-1,) + SHAPE[kind])
    T = [
        np.fromfile(os.path.join(fx, f"truth_o{j}.f64"), "<f8").reshape(len(X), -1)
        for j in range(n_out)
    ]
    rec = Codec9Sim()
    for x in X:
        run_f64(gr, x[None], rec)
    cal = rec.cal
    convs = sorted(cal)
    res = {}
    for label, only in (("all", None),):
        outs = [run_f64(gr, x[None], Codec9Sim(cal, only)) for x in X]
        for j in range(n_out):
            e = np.abs(np.stack([np.ravel(o[j]) for o in outs]) - T[j])
            res.setdefault("all", []).append((float(e.max()), float(e.mean())))
    # per-layer sensitivity on the first four inputs: max abs error of output 0
    sens = []
    for k in convs:
        errs = []
        for i in range(min(4, len(X))):
            r = run_f64(gr, X[i][None], Codec9Sim(cal, {k}))
            errs.append(np.abs(np.ravel(r[0]) - T[0][i]))
        sens.append(np.stack(errs))
    # one-way ANOVA over layers (groups = layers, samples = |error| values):
    # eta^2 = SS_between / SS_total, from the power sums n, sum, sum_sq.
    n = np.array([s.size for s in sens], dtype=np.float64)
    sm = np.array([s.sum() for s in sens])
    sq = np.array([(s.astype(np.float64) ** 2).sum() for s in sens])
    gm = sm.sum() / n.sum()
    ss_t = sq.sum() - n.sum() * gm * gm
    ss_b = (n * (sm / n - gm) ** 2).sum()
    order = np.argsort([-s.max() for s in sens])[:5]
    print(
        f"{kind}: idealised Codec9 conv lane vs float64 truth, per output (max, mean):"
    )
    for j, (mx, mn) in enumerate(res["all"]):
        print(f"  o{j}: max {mx:.3e} mean {mn:.3e}")
    print(
        f"  per-layer ANOVA over {len(convs)} conv layers on o0: eta^2 = {ss_b / ss_t:.4f}"
    )
    print(
        "  most sensitive layers (op index: max |err| on o0): "
        + ", ".join(f"{convs[i]}:{sens[i].max():.2e}" for i in order)
    )


def litert(raw, x):
    it = lit.Interpreter(
        model_content=raw,
        num_threads=1,
        experimental_op_resolver_type=lit.OpResolverType.BUILTIN_REF,
    )
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x.astype(np.float32))
    it.invoke()
    d = {t["name"]: t["index"] for t in it.get_output_details()}
    return [it.get_tensor(d[n]) for n in OUT_NAMES]


def load(kind, path):
    with open(path, "rb") as fh:
        raw = fh.read()
    assert hashlib.sha256(raw).hexdigest() == SHA[kind], f"not the pinned {kind} model"
    return raw


def face(kind, model, out):
    global OUT_NAMES
    raw = load(kind, model)
    gr = Graph(raw)
    OUT_NAMES = [
        gr.g.Tensors(gr.g.Outputs(j)).Name().decode()
        for j in range(gr.g.OutputsLength())
    ]
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(model, os.path.join(out, "model.tflite"))
    xs = []
    for s in STRATA:
        rng = np.random.default_rng(s)
        for _ in range(PER_STRATUM):
            xs.append(
                rng.uniform(LOW[kind], 1.0, (1,) + SHAPE[kind]).astype(np.float32)
            )
    X = np.concatenate(xs)
    X.astype("<f4").tofile(os.path.join(out, "inputs.f32"))
    lit_out, truth = [], []
    for x in X:
        lit_out.append(litert(raw, x[None]))
        truth.append(run_f64(gr, x[None]))
    for j in range(len(OUT_NAMES)):
        np.concatenate([np.ravel(o[j]) for o in lit_out]).astype("<f4").tofile(
            os.path.join(out, f"litert_o{j}.f32")
        )
        np.concatenate([np.ravel(t[j]) for t in truth]).astype("<f8").tofile(
            os.path.join(out, f"truth_o{j}.f64")
        )
    meta = {
        "inputs": len(X),
        "strata": list(STRATA),
        "per_stratum": PER_STRATUM,
        "outputs": [
            {"name": n, "shape": list(np.shape(lit_out[0][j]))}
            for j, n in enumerate(OUT_NAMES)
        ],
    }
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{kind}: {len(X)} inputs, outputs {meta['outputs']}")


def blendshape(fx):
    raw = load("blendshape", os.path.join(fx, "model.tflite"))
    gr = Graph(raw)
    X = np.fromfile(os.path.join(fx, "inputs_67x146x2.f32"), "<f4").reshape(
        67, 1, 146, 2
    )
    t = np.stack([run_f64(gr, x)[0].reshape(52) for x in X])
    t.astype("<f8").tofile(os.path.join(fx, "truth_67x52.f64"))
    L = np.fromfile(os.path.join(fx, "litert_67x52.f32"), "<f4").reshape(67, 52)
    print(
        "blendshape truth written; LiteRT max/mean abs err vs truth:",
        float(np.abs(L - t).max()),
        float(np.abs(L - t).mean()),
    )


def quant(kind, fx):
    """Codec9 width measurement over the rank>=2 FP16 weight tensors: how many
    values are exactly `code * scale` (code in -255..255, scale per output
    channel max|w|/255), and the significand bits (of the 11 stored) a value
    needs, from the binary16 pattern."""
    with open(os.path.join(fx, "model.tflite"), "rb") as fh:
        gr = Graph(fh.read())
    tot = exact = nz = 0
    need = np.zeros(12, dtype=np.int64)
    for i, w in gr.consts.items():
        if gr.g.Tensors(i).Type() != 1 or w.ndim < 2:
            continue
        w2 = w.reshape(w.shape[0], -1)
        s = np.abs(w2).max(axis=1, keepdims=True) / 255.0
        s[s == 0] = 1.0
        exact += int(np.sum(np.rint(w2 / s) * s == w2))
        tot += w2.size
        bits = w2.astype(np.float16).view(np.uint16).astype(np.int64)
        man = np.where((bits >> 10 & 31) == 0, bits & 1023, (bits & 1023) | 1024)
        for m in man[man != 0]:
            pass
        m = man[man != 0]
        low = np.log2(m & -m).astype(int)
        top = np.floor(np.log2(m)).astype(int)
        need += np.bincount(top - low + 1, minlength=12)[:12]
        nz += m.size
    frac = need / max(nz, 1)
    print(
        f"{kind}: {tot} FP16 weights, {exact} exactly code*scale "
        f"({exact / tot:.4f}); significand bits needed (1..11) fractions "
        + " ".join(f"{b}:{frac[b]:.3f}" for b in range(1, 12))
    )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("detector", "landmarks"):
        face(cmd, sys.argv[2], sys.argv[3])
    elif cmd == "blendshape":
        blendshape(sys.argv[2])
    elif cmd == "sim":
        quant_sim(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "quant":
        quant(sys.argv[2], sys.argv[3])
