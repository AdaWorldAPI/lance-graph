"""python e_moves.py: N1 (chain against composed read), N3 (wavenumber 1 against a misplaced centre), N9 (how to store mode curves), following"""
import pickle; from common import *
rng = np.random.default_rng(1)
def shift(f, dy, dx, order=1):                        # reads f at (y + dy, x + dx), periodic patch
    y, x = np.indices(f.shape); return map_coordinates(f, [y + dy, x + dx], order=order, mode='grid-wrap')
T = {w: pickle.load(open(f'data/{w}_tracks.pkl', 'rb')) for w in 'AB'}
print('N1  amplitude left of a wave of 8 cells after 72 hourly moves along the real tracks, moves of shorter tracks repeated from the start (128 x 128 cells)')
y, x = np.indices((128, 128)); 
for w in 'AB':
    out = []
    for _, a in T[w]:
        d = np.resize(np.diff(a[:, 3:5], axis=0), (72, 2))
        for wave in ('east', 'north', 'both'):
            k = 2 * np.pi / 8; ph = k * {'east': x, 'north': y, 'both': x + y}[wave]; f0 = np.cos(ph)
            amp = lambda g: 2 * abs((g * np.exp(-1j * ph)).mean())
            row = []
            for order in (1, 3):
                g = f0
                for s in d: g = shift(g, *s, order)
                row += [amp(g), amp(shift(f0, *d.sum(0), order))]
            g = f0; whole = np.zeros(2)               # whole-cell moves, address only
            for s in np.diff(np.round(np.cumsum(np.vstack([[0, 0], d]), 0)), axis=0).astype(int): g = np.roll(g, -s, (0, 1))
            out.append(row + [amp(g)])
    o = np.array(out); print(f'  {w}: bilinear chained {np.median(o[:,0]):.3f} (best {o[:,0].max():.3f})  bilinear composed median {np.median(o[:,1]):.3f} worst {o[:,1].min():.3f}'
          f' | cubic chained {np.median(o[:,2]):.3f}  composed worst {o[:,3].min():.3f} | whole cells chained {o[:,4].min():.6f}')
print('N3  false wavenumber 1 of a round vortex (40 hPa deep, 5 degrees wide) moved along the tracks, largest ring value / depth; centre taken as')
def vortex(la0, lat, lon, amp=40., rad=5.):
    la = la0 - .25 * np.arange(241); lo = .25 * np.arange(1440); return 1010 - amp * np.exp(-(dist(lat, lon, la[:, None], lo[None]) / rad) ** 2 / 2)
for w in 'AB':
    la0 = lats(w)[0]; o = []
    for _, a in T[w][:6]:
        for r in a[::9]:
            g = r[3:5] + rng.uniform(-.5, .5, 2); f = vortex(la0, la0 - .25 * g[0], .25 * g[1]).astype('<f4'); sp = spline(f)
            i, j = np.unravel_index(f.argmin(), f.shape); c = f[i-1:i+2, np.arange(j-1, j+2) % 1440].astype(float); s = []
            for u, v, z in ((c[0,1], c[1,1], c[2,1]), (c[1,0], c[1,1], c[1,2])): s.append(np.clip((u - z) / 2 / (u - 2*v + z), -.5, .5))
            o.append([abs(modes(rings(sp, la0, *q))[:, 1]).max() / 40 for q in ((i, j), (i + s[0], j + s[1]), g)])
    o = np.array(o) * 100; print(f'  {w}: grid point median {np.median(o[:,0]):.2f} % max {o[:,0].max():.2f} % | parabola {np.median(o[:,1]):.2f} % max {o[:,1].max():.2f} % | true centre {o[:,2].max():.3f} %')
print('N3  real lows: share of the wavenumber 1 power on rings 1..10 degrees explained by one vector per hour (2 numbers)')
def explained(a1, shape):                             # a1 [t, r] complex, shape [t, r] real
    k = (a1 * shape).sum(1) / (shape ** 2).sum(1); return 1 - (abs(a1 - k[:, None] * shape) ** 2).sum() / (abs(a1) ** 2).sum(), k
C = {}
for w in 'AB':
    p = load(w, 'mslp') / 100; la0 = lats(w)[0]; SP = [spline(q) for q in p]; print('   ', w, 'depth | displacement  background slope  displacement with another hour s profile | centre error it implies, km')
    fr = []
    for depth, a in T[w]:
        rho = np.arange(.5, 10.6, .5); c = modes(np.array([rings(SP[int(r[0])], la0, r[3], r[4], rho) for r in a])); C[w, len(fr)] = (a, c[:, 1::2])
        f0 = c[:, :, 0].real; df = (f0[:, 2::2] - f0[:, :-2:2]); a1 = c[:, 1:-1:2, 1]        # d/drho over 1 degree, at rings 1..10
        e = explained(a1, df); g = explained(a1, np.broadcast_to(R, a1.shape)); s = explained(a1, df[rng.permutation(len(df))])
        fr.append([depth, e[0], g[0], s[0], np.median(abs(e[1])) * 111.2]); 
    fr = np.array(fr)
    for r in fr: print('     %5.1f | %5.2f %5.2f %5.2f | %6.0f' % tuple(r))
    print(f'     median {np.median(fr[:,1]):.2f} {np.median(fr[:,2]):.2f} {np.median(fr[:,3]):.2f}; tracks with more than half explained by a displacement: {(fr[:,1] > .5).sum()} of {len(fr)}')
print('N9  storing mode curves of one ring (5 degrees) in 16 bits per mode and hour; median relative error in %, all tracks')
def polar(z, lo, hi):
    r = np.clip(np.round(255 * (np.log(np.maximum(abs(z), lo)) - np.log(lo)) / np.log(hi / lo)), 0, 255); a = np.round(np.angle(z) * 256 / 2 / np.pi) % 256
    return lo * (hi / lo) ** (r / 255) * np.exp(2j * np.pi * a / 256)
def pair(z, s): return (np.clip(np.round(z.real / s * 127), -127, 127) + 1j * np.clip(np.round(z.imag / s * 127), -127, 127)) * s / 127
for w in 'AB':
    Z = np.concatenate([c[:, 4, 1:6] for (v, _), (_, c) in C.items() if v == w]); top = abs(Z).max(); s = np.abs(np.stack([Z.real, Z.imag])).max((0, 1))
    rel = lambda q: 100 * np.median(abs(q - Z) / abs(Z), 0); worst = lambda q: 100 * np.percentile(abs(q - Z) / abs(Z), 99, 0)
    print(f'  {w}: median size m=1..5, hPa', np.round(np.median(abs(Z), 0), 2), ' largest', round(float(top), 1), ' smallest value anywhere', f'{abs(Z).min():.4f}')
    for n, q in (('angle + log radius, one range 1e-4..1', polar(Z, top / 1e4, top)), ('pair, one scale for all modes', pair(Z, top)), ('pair, own scale per mode', pair(Z, s))):
        print(f'      {n:40s} median', np.round(rel(q), 1), ' 99th percentile', np.round(worst(q), 1))
    q = pair(Z, s); print('      adding 16 stored curves: pair error / size of the sum', np.round(100 * np.median(abs((q - Z)[:len(Z)//16*16].reshape(-1, 16, 5).sum(1)) / abs(Z[:len(Z)//16*16].reshape(-1, 16, 5).sum(1)), 0), 1), '%')
print('following: hour-to-hour change of pressure on the rings, rms hPa, earth-fixed against moving with the low; then time order')
for w in 'AB':
    p = load(w, 'mslp') / 100; la0 = lats(w)[0]; SP = [spline(q) for q in p]; rows = []
    for k, (depth, a) in enumerate(T[w]):
        g = lambda t, r: rings(SP[int(t)], la0, r[3], r[4])
        mv = np.array([g(r[0], r) for r in a]); fx = np.array([g(b[0], a_) - g(a_[0], a_) for a_, b in zip(a[:-1], a[1:])])
        rms = lambda q: np.sqrt((q ** 2).mean()); z = modes(mv)[:, :, 1:4]; z = z.reshape(len(z), -1)
        ex = lambda z: np.sqrt((abs(z[2:] - 2 * z[1:-1] + z[:-2]) ** 2).mean() / (abs(z[2:] - z[1:-1]) ** 2).mean())
        st = np.sqrt((abs(np.diff(z, axis=0)) ** 2).mean() / (abs(z) ** 2).mean()); sc = z[rng.permutation(len(z))]
        tu = (z.reshape(len(z), 10, 3) * np.exp(1j * rng.uniform(0, 2*np.pi, len(z))[:, None, None] * np.arange(1, 4))).reshape(len(z), -1)
        step = lambda z: np.sqrt((abs(np.diff(z, axis=0)) ** 2).mean() / (abs(z) ** 2).mean())
        rows.append([depth, rms(fx), rms(np.diff(mv, axis=0)), step(z), ex(z), step(sc), step(tu)])
    r = np.array(rows); print('  ', w, ' depth | fixed  following | step/size of the modes 1..3  straight-line guess/step | step scrambled  step randomly turned')
    for q in r[:5]: print('     %5.1f | %5.2f %5.2f | %5.3f %5.2f | %5.2f %5.2f' % tuple(q))
    print('     median all  | %5.2f %5.2f | %5.3f %5.2f | %5.2f %5.2f' % tuple(np.median(r, 0)[1:]))
