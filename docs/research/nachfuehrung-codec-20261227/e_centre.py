"""python e_centre.py A|B n: how far x265 moves the found centre of the low, km"""
import json, pickle, subprocess, sys; from common import *
H = 96; Q = .04; rng = np.random.default_rng(3); W = sys.argv[1]; NR = int(sys.argv[2])
def enc(v, par):                                      # v: integers 0..4095 [t, H, H]
    o = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray12le', '-s', f'{H}x{H}', '-r', '24', '-i', '-', '-c:v', 'libx265', '-preset', 'slow', '-x265-params', par + ':info=0:log-level=none:pools=1:frame-threads=1', '-f', 'hevc', '-'], input=v.astype('<u2').tobytes(), stdout=subprocess.PIPE, check=True).stdout; return o
def dec(b): return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-f', 'hevc', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'gray12le', '-'], input=b, stdout=subprocess.PIPE, check=True).stdout, '<u2').reshape(-1, H, H).astype(float)
q = lambda f: np.clip(np.round((f - 900) / Q), 0, 4095).astype(int)
p = load(W, 'mslp') / 100; la0 = lats(W)[0]; SP = {}; N6 = []; N7 = {}
def cut(t, i, j):                                     # H x H cells, centre at (i, j), cubic if not whole
    if t not in SP: SP[t] = spline(p[t])
    y, x = np.meshgrid(np.arange(H) - H//2 + i, np.arange(H) - H//2 + j + PAD, indexing='ij')
    return map_coordinates(SP[t], [y, x], order=3, prefilter=False, mode='nearest') if i % 1 or j % 1 else padded(p[t])[np.clip(y.astype(int), 0, 240), x.astype(int)].astype(float)
for depth, a in pickle.load(open(f'data/{W}_tracks.pkl', 'rb'))[NR:NR+1]:
    c = np.clip(a[:, 3], H//2, 240 - H//2); mid = len(a) // 2; ts = a[:, 0].astype(int); j = np.unwrap(a[:, 4], period=1440); j -= 1440 * np.floor(j[mid] / 1440)
    assert H//2 - PAD <= j.min() and j.max() <= 1440 + PAD - H//2 - 1, 'track leaves the padded field'
    fix = np.array([cut(t, round(c[mid]), round(j[mid])) for t in ts]); fol = np.array([cut(t, round(y), round(x)) for t, y, x in zip(ts, c, j)]); sub = np.array([cut(t, y, x) for t, y, x in zip(ts, c, j)])
    o = rng.permutation(len(a)); tu = np.array([np.rot90(f, k) for f, k in zip(fol, rng.integers(0, 4, len(a)))]); L = 'lossless=1'
    b = len(enc(q(fol), L)) / len(a)
    def centre(f):
        c = f[32:64, 32:64]; i, j = np.unravel_index(c.argmin(), c.shape); i += 32; j += 32; e = []
        for x, y, z in ((f[i-1, j], f[i, j], f[i+1, j]), (f[i, j-1], f[i, j], f[i, j+1])): k = x - 2*y + z; e.append(0 if k <= 0 else np.clip((x - z) / 2 / k, -.5, .5))
        return np.array([i + e[0], j + e[1]])
    lat = np.cos(np.radians(la0 - .25 * c)); true = np.array([centre(f) for f in fol]); out = [W, depth]
    km = lambda g: np.hypot(*((np.array([centre(f) for f in g]) - true) * np.stack([np.ones_like(lat), lat], 1)).T) * 27.8
    st = (fol.max() - fol.min()) / 255; out.append(km(np.round(fol / st) * st).tolist())
    for part in (10, 40, 100):
        lo, hi = -10., 51.
        for _ in range(6): m = (lo + hi) / 2; n = len(enc(q(fol), f'crf={m:.2f}')) / len(fol); lo, hi = (m, hi) if n > b / part else (lo, m)
        out.append(km(dec(enc(q(fol), f'crf={hi:.2f}')) * Q + 900).tolist())
    print(json.dumps(out))
