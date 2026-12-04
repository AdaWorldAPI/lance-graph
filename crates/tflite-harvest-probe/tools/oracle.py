"""LiteRT reference-kernel oracle for the EasyOCR recognizer.
usage: oracle.py MODEL PGM OUTDIR
Writes input.u8, every non-constant main-graph tensor as <index>.bin, and index.json."""
import sys, json, os
import numpy as np
from ai_edge_litert import interpreter as I

CHARSET = "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ €ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

def read_pgm(p):
    b = open(p, 'rb').read()
    parts = b.split(maxsplit=4)
    assert parts[0] == b'P5', parts[0]
    w, h, mx = int(parts[1]), int(parts[2]), int(parts[3])
    assert mx == 255
    return np.frombuffer(parts[4][:w*h], np.uint8).reshape(h, w)

def preprocess(img, H=64, W=800):
    h, w = img.shape
    nw = min(W, max(1, int(np.ceil(w * H / h))))
    # bilinear resize (deterministic, numpy only), then pad right with the last column
    ys = (np.arange(H) + 0.5) * h / H - 0.5
    xs = (np.arange(nw) + 0.5) * w / nw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    fy = np.clip(ys - np.floor(ys), 0, 1)[:, None]; fx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    f = img.astype(np.float64)
    r = (f[y0][:, x0] * (1 - fx) + f[y0][:, x1] * fx) * (1 - fy) + (f[y1][:, x0] * (1 - fx) + f[y1][:, x1] * fx) * fy
    out = np.empty((H, W), np.uint8)
    out[:, :nw] = np.clip(np.rint(r), 0, 255).astype(np.uint8)
    out[:, nw:] = out[:, nw - 1:nw]
    return out.reshape(1, H, W, 1)

def ctc(codes):
    idx = codes.reshape(-1, codes.shape[-1]).argmax(1)
    s, prev = [], 0
    for i in idx:
        if i != prev and i != 0:
            s.append(CHARSET[i - 1])
        prev = i
    return ''.join(s)

def run(model, x, resolver, keep):
    it = I.Interpreter(model_path=model, experimental_op_resolver_type=resolver,
                       experimental_preserve_all_tensors=keep)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]['index'], x)
    it.invoke()
    return it

model, pgm, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
x = preprocess(read_pgm(pgm))
x.tofile(os.path.join(out, 'input.u8'))
ref = run(model, x, I.OpResolverType.BUILTIN_REF, True)
ref2 = run(model, x, I.OpResolverType.BUILTIN_REF, False)
opt = run(model, x, I.OpResolverType.BUILTIN, False)
oi = ref.get_output_details()[0]['index']
y = ref.get_tensor(oi); y2 = ref2.get_tensor(oi); yo = opt.get_tensor(oi)
print('ref deterministic:', np.array_equal(y, y2))
print('ref vs optimized: equal codes', int((y == yo).sum()), '/', y.size, 'max code diff', int(np.abs(y.astype(int) - yo.astype(int)).max()))
print('ref text:', repr(ctc(y))); print('opt text:', repr(ctc(yo)))
index = []
for d in ref.get_tensor_details():
    try:
        t = ref.get_tensor(d['index'])
    except ValueError:
        continue
    q = d['quantization_parameters']
    np.ascontiguousarray(t).tofile(os.path.join(out, f"{d['index']}.bin"))
    index.append({'index': d['index'], 'name': d['name'], 'dtype': str(t.dtype), 'shape': list(t.shape),
                  'scales': [float(s) for s in q['scales'][:4]], 'zero_points': [int(z) for z in q['zero_points'][:4]]})
json.dump({'text': ctc(y), 'tensors': index}, open(os.path.join(out, 'index.json'), 'w'), indent=1)
print('tensors written:', len(index))
