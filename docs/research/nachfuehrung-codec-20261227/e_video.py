"""python e_video.py [A|B] n: window and n-th strongest low, one line of json; N6 (lossless x265, fixed window against a window that follows) and N7 (lossy x265 and a weak wave, against mode residuals with their own scale, both searched for the same size; e_video_sum.py marks where they miss it)"""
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
    assert H//2 - PAD <= j.min() and j.max() <= 1440 + PAD - H//2, 'track leaves the padded field'
    fix = np.array([cut(t, round(c[mid]), round(j[mid])) for t in ts]); fol = np.array([cut(t, round(y), round(x)) for t, y, x in zip(ts, c, j)]); sub = np.array([cut(t, y, x) for t, y, x in zip(ts, c, j)])
    o = rng.permutation(len(a)); tu = np.array([np.rot90(f, k) for f, k in zip(fol, rng.integers(0, 4, len(a)))]); L = 'lossless=1'
    b = [len(enc(q(v), L)) / len(a) for v in (fix, fol, sub, fix[o], fol[o], tu)]; assert (dec(enc(q(fol), L)) == q(fol)).all(); N6.append([depth] + b)
    # N7: a weak wave turning 10 degrees an hour, m = 2 (inside the mode list) or m = 5 (outside), all the time or for three hours
    A = .3; la = la0 - .25 * (c[:, None] + np.arange(H) - H//2); cl = np.cos(np.radians(la0 - .25 * c)); dy = -.25 * (np.arange(H) - H//2)[None, :, None] * np.ones((len(a), 1, H)); dx = .25 * (np.arange(H) - H//2)[None, None] * cl[:, None, None]
    dy = dy + .25 * (c - np.round(c))[:, None, None]; dx = dx - .25 * (j - np.round(j))[:, None, None] * cl[:, None, None]; rho = np.hypot(dx, dy); th = np.arctan2(dy, dx); hr = np.arange(len(a))[:, None, None]
    band = np.where((rho > 2) & (rho < 6), np.sin(np.pi * (rho - 2) / 4) ** 2, 0)
    CRF = {}
    def code(v, tgt):                                 # x265 at the wanted size per frame; the quality number is searched once per size, on the field without a wave
        if tgt not in CRF:
            lo, hi = -10., 51.
            for _ in range(7):
                m = (lo + hi) / 2; n = len(enc(q(fol), f'crf={m:.2f}')) / len(fol); lo, hi = (m, hi) if n > tgt else (lo, m)
            CRF[tgt] = hi
        e = enc(q(v), f'crf={CRF[tgt]:.2f}'); return dec(e) * Q + 900, len(e) / len(v)
    B = np.stack([np.where((rho > r - 1.6) & (rho < r + 1.6), np.cos(np.pi * (rho - r) / 3.2) ** 2, 0) * f for r in (1.6, 3.2, 4.8, 6.4) for f in [np.ones_like(th)] + [g(m * th) for m in (1, 2, 3) for g in (np.cos, np.sin)]], -1); PI = np.array([np.linalg.pinv(b_.reshape(-1, 28), rcond=1e-6) for b_ in B])
    def both(v):                                      # x265 plus 28 mode numbers an hour, 8 bits each with its own scale
        extra = 28 + 28 * 4 / len(v); d, n = code(v, target - extra); r = v - d; z = np.einsum('tkn,tn->tk', PI, r.reshape(len(v), -1))
        s = abs(z).max(0) / 127; return d + np.einsum('tyxk,tk->tyx', B, np.round(z / s) * s), n + extra
    for part in (10, 40, 100):                        # share of the lossless bits; only 10 was frozen
        target = b[1] / part
        base = {f.__name__: f(fol) if f is both else code(fol, target) for f in (both,)}; base['code'] = code(fol, target)
        for m in (2, 5):
            w = A * band * np.cos(m * th - np.radians(10 * m) * hr); n2 = (w ** 2).sum((1, 2))
            for kind in ('always', 'burst'):
                on = np.ones(len(a), bool) if kind == 'always' else (np.arange(len(a)) // 1 % 12 < 3) & (np.arange(len(a)) >= 6)
                v = fol + w * on[:, None, None]
                for nme, fn in (('x265', lambda v: code(v, target)), ('x265 + modes', both)):
                    d, n = fn(v); d0, n0 = base['code' if nme == 'x265' else 'both']
                    gain = ((d - d0) * w).sum((1, 2)) / n2; err = ((d - v) * w).sum((1, 2)) / n2
                    N7.setdefault((part, m, kind, nme), []).append([gain[on].mean(), abs(gain[~on]).mean() if (~on).any() else 0, np.sqrt((err ** 2).mean()), np.sqrt(((d - v) ** 2).mean()), n / b[1]])
print(json.dumps([W, N6[0], [[*k, v[0]] for k, v in N7.items()]]))
