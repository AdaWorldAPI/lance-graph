"""Shared: load a window, find and link lows, read rings around a centre. Pressure in hPa, angles east = 0, north = 90."""
import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter, spline_filter
D = 'data/'; NT = 73; PAD = 160                      # 40 degrees of wrap on each side
def load(w, v): return np.load(D + f'{w}_{v}.npy')
def lats(w): return (80 if w == 'A' else -20) - 0.25 * np.arange(241)
def padded(f): return np.concatenate([f[..., -PAD:], f, f[..., :PAD]], -1)
def dist(la1, lo1, la2, lo2):
    a, b, c, d = map(np.radians, (la1, lo1, la2, lo2))
    s = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))
def lows(w):
    """every minimum of a 3 x 3 degree box between 30 and 65 degrees, linked to the nearest one within 2 degrees an hour later"""
    p = load(w, 'mslp') / 100; la = lats(w); pts = []
    for t in range(NT):
        q = padded(p[t]); m = (q == minimum_filter(q, 13))[:, PAD:-PAD] & ((abs(la) >= 30) & (abs(la) <= 65))[:, None]
        out = []
        for i, j in zip(*np.nonzero(m)):
            c = q[i-1:i+2, j+PAD-1:j+PAD+2].astype(float); f = []
            for a, b, d in ((c[0, 1], c[1, 1], c[2, 1]), (c[1, 0], c[1, 1], c[1, 2])):
                k = a - 2 * b + d; f.append(0.0 if k <= 0 else float(np.clip((a - d) / 2 / k, -.5, .5)))
            out.append((i, j, i + f[0], j + f[1], float(p[t, i, j])))
        pts.append(out)
    open_, done = [[(0, *x)] for x in pts[0]], []; births = len(pts[0])
    for t in range(1, NT):
        P = np.array([x[2:4] for x in pts[t]]).reshape(-1, 2); used = set(); keep = []
        for tr in sorted(open_, key=len, reverse=True):
            i, j = tr[-1][3:5]; d = dist(la[0] - .25 * i, .25 * j, la[0] - .25 * P[:, 0], .25 * P[:, 1])
            k = next((k for k in np.argsort(d) if k not in used and d[k] <= 2), None)
            if k is None: done.append(tr)
            else: used.add(k); tr.append((t, *pts[t][k])); keep.append(tr)
        new = [[(t, *x)] for k, x in enumerate(pts[t]) if k not in used]; births += len(new); open_ = keep + new
    fates = dict(minima=sum(map(len, pts)), tracks=births, ended=len(done), open_at_end=len(open_))
    al = [np.array(t) for t in done + open_]
    return p, [a for a in al if len(a) >= 49], al, fates
R = np.arange(1, 11.0)                                # rings, degrees of great circle
NA = 128; TH = 2 * np.pi * np.arange(NA) / NA
def ring_points(lat, lon, rho=R, th=TH):
    a = np.radians(np.asarray(rho))[:, None]; b = np.pi / 2 - th[None]; l = np.radians(lat)
    s = np.sin(l) * np.cos(a) + np.cos(l) * np.sin(a) * np.cos(b); L = np.arcsin(s)
    return np.degrees(L), lon + np.degrees(np.arctan2(np.sin(b) * np.sin(a) * np.cos(l), np.cos(a) - np.sin(l) * s))
def spline(f): return spline_filter(padded(f).astype(float), order=3, mode='nearest')
def rings(sp, top, i, j, rho=R, order=3):
    la, lo = ring_points(top - .25 * i, .25 * j, rho); 
    return map_coordinates(sp, [(top - la) * 4, (lo * 4 + PAD)], order=order, prefilter=False, mode='nearest')
def modes(g, m=6):                                    # complex: g = c0 + sum Re(c_m e^{i m th})
    c = np.fft.fft(g, axis=-1)[..., :m] / g.shape[-1]; c[..., 1:] *= 2; return c
