"""python e_bits.py: N4 (weak wave under the full field at 8 bits), N5 (BF16), N8 (a disc that moves: cells in and out), other weather channels"""
import pickle; from common import *
rng = np.random.default_rng(2)
def bf16(a):                                          # nearest, ties to even, from float32
    u = np.frombuffer(np.asarray(a, '<f4').tobytes(), '<u4').astype('u8'); r = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16
    return np.frombuffer(r.astype('<u4').tobytes(), '<f4').reshape(np.shape(a)).astype(float)
def patch(p, la0, r, h=44):                           # square of cells around a centre, with ring radius and angle of every cell
    i, j = int(round(r[3])), int(round(r[4])); assert h <= i <= 240 - h, 'patch leaves the window'; I = np.arange(i-h, i+h+1); J = np.arange(j-2*h, j+2*h+1)
    la, lo = np.meshgrid(la0 - .25*I, .25*J, indexing='ij'); c = (la0 - .25*r[3], .25*r[4]); rho = dist(*c, la, lo)
    th = np.arctan2(la - c[0], (lo - c[1]) * np.cos(np.radians(c[0]))); return p[np.ix_(I, J % 1440)], rho, th
SZ = [3, 1, .3, .1, .03, .01]
print('N4 N5  wave m=2 on rings 3..7 degrees, size in steps of the shared 8-bit scale; error of the recovered size in % (rms over hours and random phases)')
for w in 'AB':
    p = load(w, 'mslp') / 100; la0 = lats(w)[0]; T = pickle.load(open(f'data/{w}_tracks.pkl', 'rb')); E = []; info = []
    for depth, a in T[:5]:
        for k in range(1, len(a), 4):
            f, rho, th = patch(p[int(a[k, 0])], la0, a[k]); prev, _, _ = patch(p[int(a[k-1, 0])], la0, a[k-1])
            f = f.astype(float); prev = prev.astype(float); step = (f.max() - f.min()) / 255
            shp = ((rho > 3) & (rho < 7)) * np.sin(np.pi * np.clip((rho - 3) / 4, 0, 1)) ** 2 * np.cos(2 * th - rng.uniform(0, 2 * np.pi))
            rec = lambda q, A: ((q(f + A * shp) - q(f)) * shp).sum() / (shp ** 2).sum() / A - 1
            res = f - prev; rs = (res.max() - res.min()) / 255; row = []
            for s in SZ:
                A = s * step; ws = A / 127
                row.append([rec(lambda g: np.round((g - f.min()) / step) * step, A), rec(lambda g: np.round((g - prev) / rs) * rs, A),
                            (np.round(A * shp / ws) * ws * shp).sum() / (shp ** 2).sum() / A - 1, rec(lambda g: bf16(g), A), rec(lambda g: bf16(g - 1013), A)])
            E.append(row); info.append((step, rs))
    E = 100 * np.sqrt((np.array(E) ** 2).mean(0)); m = np.median(info, 0)
    print(f'  {w}: shared step {m[0]:.2f} hPa, step of the difference to one hour before {m[1]:.3f} hPa;', len(info), 'hours')
    print('      size/step  ' + ''.join(f'{s:>9}' for s in SZ))
    for k, n in enumerate(('full field, shared scale', 'difference to last hour', 'wave alone, own scale', 'BF16 of pressure', 'BF16 of pressure - 1013')): print(f'      {n:26s}' + ''.join(f'{v:9.2f}' for v in E[:, k]))
print('N8  disc of 9 degrees (1000 km) following the low, pressure as integers of 0.01 hPa')
for w in 'AB':
    p = np.round(load(w, 'mslp')).astype(np.int64) - 100000; la = lats(w); la0 = la[0]; T = pickle.load(open(f'data/{w}_tracks.pkl', 'rb')); lo = .25 * np.arange(1440)
    cl = np.cos(np.radians(la))[:, None]; n = np.stack([cl * np.cos(np.radians(lo)), cl * np.sin(np.radians(lo)), np.broadcast_to(np.sin(np.radians(la))[:, None], (241, 1440))])
    W = np.concatenate([np.ones((1, 241, 1440)), np.round(n * 32767)]).astype(np.int64)       # weights fixed to the cell: sum and three moments
    disc = lambda r: dist(la0 - .25*r[3], .25*r[4], la[:, None], lo[None]) <= 9
    bad = tot = 0; new = {1: [], 6: []}; ch = []; miss = []
    for _, a in T[:5]:
        d = [disc(r) for r in a]; f = p[int(a[0, 0])]; S = (W * (f * d[0])).sum((1, 2)); G = (W * (p[int(a[0, 0])] * d[0])).sum((1, 2)); lazy = G.copy()
        for k in range(1, len(a)):
            e = d[k] & ~d[k-1]; l = d[k-1] & ~d[k]; keep = d[k] & d[k-1]
            S += (W[:, e] * f[e]).sum(1) - (W[:, l] * f[l]).sum(1)                             # one frame held still
            q, q0 = p[int(a[k, 0])], p[int(a[k-1, 0])]; dq = (q - q0) * keep
            G += (W[:, e] * q[e]).sum(1) - (W[:, l] * q0[l]).sum(1) + (W * dq).sum((1, 2))     # the field changes too
            lazy += (W[:, e] * q[e]).sum(1) - (W[:, l] * q0[l]).sum(1)                         # change inside not read
            t1 = (W * (f * d[k])).sum((1, 2)); t2 = (W * (q * d[k])).sum((1, 2)); bad += (S != t1).sum() + (G != t2).sum(); tot += 8; miss.append(abs(lazy[0] - t2[0]) / d[k].sum() / 100)
            new[1].append(e.sum() / d[k].sum())
            if k >= 6: new[6].append((d[k] & ~d[k-6]).sum() / d[k].sum())
            z = lambda x: np.floor((x + 10000) / 60); ch.append((z(q)[keep] != z(q0)[keep]).mean())
    print(f'  {w}: {tot} sums, {bad} wrong; new cells after 1 h {100*np.mean(new[1]):.1f} %, after 6 h {100*np.mean(new[6]):.1f} %; cells that stay but change their 8-bit value within an hour {100*np.mean(ch):.0f} %; mean pressure off by up to {max(miss):.1f} hPa if those are not read')
