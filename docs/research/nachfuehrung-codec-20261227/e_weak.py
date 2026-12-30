"""python e_weak.py: test N5 of NF-CR-001. A weak wave (1 % of the dominant amplitude) through BF16, a moving observer and sums over the track"""
import ctypes, pickle, sys; from common import *
from numpy.ctypeslib import ndpointer
lib = ctypes.CDLL('./bf.so'); U = ndpointer('<u2', flags='C'); lib.bf_pass.argtypes = [U, U, ctypes.c_long, ndpointer('<f4', flags='C')]
def b16(a): u = np.asarray(a, '<f4').view('<u4').astype('u8'); return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')
def f16(b): return (b.astype('<u4') << 16).view('<f4').astype(float)
r1 = lambda x: float(f16(b16(np.array([x])))[0])
H, W2 = 64, 160; N = H * W2                          # 16 x 40 degrees of cells around the low
def geo(la0, i0, j0, lat, lon):
    la = la0 - .25 * (i0 + np.arange(H)); lo = .25 * (j0 + np.arange(W2)); la, lo = np.meshgrid(la, lo, indexing='ij'); a, b, c, d = map(np.radians, (lat, lon, la, lo))
    rho = dist(lat, lon, la, lo); th = np.arctan2(np.cos(a) * np.sin(c) - np.sin(a) * np.cos(c) * np.cos(d - b), np.sin(d - b) * np.cos(c)); return rho, th, np.cos(c)
band = lambda rho: np.where((rho > 3) & (rho < 7), np.sin(np.pi * np.clip((rho - 3) / 4, 0, 1)) ** 2, 0)
def weights(rho, th, cl):                             # reads the size of a wave band * cos(2 th - phase) as a complex number
    g = band(rho) * cl; return np.stack([g * np.cos(2 * th), g * np.sin(2 * th)]) / (g * band(rho)).sum() * 2
def run(ch, w):                                       # ch: 16 fields; w: up to 16 weight rows
    b = b16(np.stack(ch).reshape(16, N)); v = np.ascontiguousarray(b.T.reshape(N // 2, 2, 16).transpose(0, 2, 1)); ww = np.zeros((16, N), '<u2'); ww[:len(w)] = b16(w.reshape(len(w), N)); z = np.zeros((16, 16), '<f4')
    if lib.bf_pass(ww, v, N, z): raise RuntimeError('bf_pass failed')
    return z.astype(float)
NAME = ['a pressure', 'b pressure - 1013', 'c minus last hour', 'd minus vortex and slope', 'e own lane']
rows = {n: [] for n in NAME}; same = 0; own = []; cen = []; FR = {k: [] for k in (0, .125, .25, .5, 1., 2.)}; doms = []
def centre(f, k=1):                                   # lowest cell and parabola, in cells
    i, j = np.unravel_index(f[8:-8, 8:-8].argmin(), (H - 16, W2 - 16)); i += 8; j += 8; o = []
    for a, b, c in ((f[i-1, j], f[i, j], f[i+1, j]), (f[i, j-1], f[i, j], f[i, j+1])): q = a - 2*b + c; o.append(0 if q <= 0 else np.clip((a - c) / 2 / q, -.5, .5))
    return np.array([i + o[0], j + o[1]])
for w in 'AB':
    p = load(w, 'mslp') / 100; X = [load(w, v) for v in ('u10', 'v10', 'tcwv')]; la0 = lats(w)[0]
    for depth, a in pickle.load(open(f'data/{w}_tracks.pkl', 'rb'))[:5]:
        cut = lambda q, t, i0, j0: q[t, i0:i0+H][:, (np.arange(W2) + j0) % 1440].astype(float)
        P0 = [(int(np.clip(round(r[3]) - H//2, 0, 241 - H)), int(round(r[4])) - W2//2) for r in a]
        dom = max(abs(cut(p, int(r[0]), *o) - 1013).max() for r, o in zip(a, P0)); A = .01 * dom; doms.append(A)
        Z = {n: [] for n in NAME}; L = {n: [] for n in NAME}; ref = []; ang = []
        for k in range(1, len(a)):
            r = a[k]; t = int(r[0]); i0, j0 = P0[k]; lat, lon = la0 - .25 * r[3], .25 * r[4]; rho, th, cl = geo(la0, i0, j0, lat, lon); wt = weights(rho, th, cl)
            ph = np.radians(20 * k); wave = A * band(rho) * np.cos(2 * th - ph); f = cut(p, t, i0, j0); last = cut(p, t - 1, i0, j0)
            # round vortex (ring means, straight between rings) and one slope, taken without the wave: the prediction both sides know
            rg = np.arange(0, 32, .5); bi = np.clip((rho / .5).astype(int), 0, 62); m = np.bincount(bi.ravel(), f.ravel(), 63) / np.maximum(np.bincount(bi.ravel(), minlength=63), 1)
            pre = np.interp(rho, rg[:63] + .25, m); s = np.stack([rho * np.cos(th), rho * np.sin(th)], -1); ok = rho < 10; co = np.linalg.lstsq(s[ok], (f - pre)[ok], rcond=None)[0]; pre = pre + (s @ co) * (rho < 10)
            F = lambda q: [q, q - 1013, q - last, q - pre]
            ch = F(f + wave) + F(f) + [wave, np.zeros_like(f)] + [cut(x, t, i0, j0) for x in X] + [f, f - 1013, f * 100]
            z = run(ch, wt); z = z[0] + 1j * z[1]; ex = lambda q: complex(*(wt * q).sum((1, 2)))
            quiet = [np.zeros_like(f)] * 16; quiet[8] = wave; q8 = run(quiet, wt); same += (q8[:2, 8] != run(ch, wt)[:2, 8]).sum()
            ref.append(ex(wave)); ang.append(ph)
            for n, i in zip(NAME, range(5)):
                if i < 4: Z[n].append(z[i] - ex(F(f)[i])); L[n].append(z[4 + i] - ex(F(f)[i]))     # against the exact reading without the wave
                else: Z[n].append(z[8]); L[n].append(z[9])
            Z.setdefault('raw', []).append([z[0], z[1], z[2], z[3], z[8]]); Z.setdefault('rawx', []).append([ex(g) for g in F(f)] + [0])
            ll = lambda c: (la0 - .25 * (i0 + c[0]), .25 * (j0 + c[1])); fx = ll(centre(f)); cen.append([dist(*fx, *ll(centre(f16(b16(g))))) * 111.2 for g in (f, f - 1013, f - 1000)])
            if k % 6 == 0:
                rad = 5.; amp = max(depth, 5) * 1.6                                                # a perfectly round vortex with a slope, no wave
                g = lambda la1, lo1: (lambda R_, T_, c_: -amp * np.exp(-(R_ / rad) ** 2 / 2) + .5 * R_ * np.cos(T_) * (R_ < 20))(*geo(la0, i0, j0, la1, lo1))
                rnd = g(lat, lon)
                for d in FR:
                    q = np.radians(37 * k); wo = weights(*geo(la0, i0, j0, lat + d * np.sin(q), lon + d * np.cos(q) / np.cos(np.radians(lat)))); FR[d].append(abs(complex(*(wo * rnd).sum((1, 2)))) / A)
        ref = np.array(ref); turn = np.exp(-1j * np.array(ang)); raw, rawx = np.array(Z['raw']), np.array(Z['rawx'])
        own.append(np.sqrt((abs(rawx[:, :4]) ** 2).mean(0)) / A)
        def speed(z): return np.degrees(np.polyfit(np.arange(len(z)), np.unwrap(np.angle(z)), 1)[0]) / 2
        for i, n in enumerate(NAME):
            z, l = np.array(Z[n]), np.array(L[n]); tot = (ref * turn).sum()
            acc = 0; b = 0j
            for x, y in zip(raw[:, i], turn): x *= y; b = complex(r1(b.real + r1(x.real)), r1(b.imag + r1(x.imag)))
            f32 = np.float32(0) + (raw[:, i] * turn).astype('<c8').sum(dtype='<c8'); base = (rawx[:, i] * turn).sum()
            rows[n].append([np.sqrt((abs(z - ref) ** 2).mean()) / A, np.sqrt((abs(l) ** 2).mean()) / A, abs((z * turn).mean() - tot / len(z)) / abs(tot / len(z)), abs(speed(z) / speed(ref) - 1),
                            abs(f32 - base - tot) / abs(tot), abs(b - base - tot) / abs(tot)])
print(f'N5: weak wave 1 % of the largest anomaly = {min(doms):.2f} to {max(doms):.2f} hPa, ten tracks. error in % of the weak amplitude: mean over tracks (worst track). limit 10')
print('                            one hour, rms     left when wave absent   size over the track    turning speed      track sum FP32     track sum in BF16')
for n in NAME:
    v = 100 * np.array(rows[n]); print(f'  {n:25s}' + ''.join(f'{x:8.2f} ({y:7.2f})   ' for x, y in zip(v.mean(0), v.max(0))))
o = np.array(own); print('  the storm itself has a wave of this kind, times the weak one, median (largest) over tracks: ' + '  '.join(f'{n[0]} {np.median(v):.1f} ({v.max():.1f})' for n, v in zip(NAME, o.T)) + '. In a shared lane both are one number')
print('  own lane: numbers that change when the other fifteen lanes are filled:', same)
print('frame: a perfectly round vortex with a slope and no wave, read as a wave, % of the weak amplitude, by distance of the assumed centre (degrees)')
for d, v in FR.items(): print(f'  {d:5.3f}  median {100*np.median(v):7.2f}  worst {100*max(v):7.2f}')
c = np.array(cen); print('centre found in the rounded field against the unrounded one, km, median / 95th percentile / worst')
for n, v in zip(('pressure', 'pressure - 1013', 'pressure - 1000'), c.T): print(f'  {n:16s} {np.median(v):6.1f} {np.percentile(v, 95):6.1f} {v.max():6.1f}')
