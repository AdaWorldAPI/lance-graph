"""Added AFTER sections B to D were seen. Exploration, no frozen criterion is replaced.
1 star map: the background stays on the globe, only the departure from it moves with the low
2 harder grid control: a pointed low (cone) instead of a parabolic one; wobble of the offset itself
3 does the slow turn of the patterns come from the turn of the track?"""
import sys, json, time, numpy as np
sys.argv = ['x', 'none']; exec(open('/home/claude/bundle/nachfuehrung-20261227/evaluate.py').read().split("LAM = (")[0].replace("SEC = sys.argv[1:] or list('ABCDEFG')", "SEC=[]")); src = open('/home/claude/bundle/nachfuehrung-20261227/cubes.py').read()
O = {}
G = {}; exec(src[src.index('RR = np.array'):src.index("raw = [")].replace(', n = len(R)', '').replace('; n = len(R)', ''), dict(np=np), G); samp = None
ns = {'np': np}; exec(src[src.index('RR = np.array'):src.index("raw = [")].replace('; n = len(R)', ''), ns); samp, shift = ns['samp'], ns['shift']
raw = [('mean_sea_level_pressure', None), ('geopotential', 500), ('temperature', 850), ('total_column_water_vapour', None), ('vertical_velocity', 500), ('vertical_velocity', 700), ('total_precipitation_6hr', None)]
U = '/home/claude/data/upper'; A = np.load(U + '/a.npy', mmap_mode='r'); nm = [tuple(q[:2]) for q in json.load(open(U + '/names.json'))]; tt = np.load(U + '/t.npy'); wy = 1970 + (tt.astype('datetime64[M]').astype(int) + 2) // 12; fitt = np.nonzero(wy <= 2016)[0]
def six(f): return np.stack([f[0] / 100, f[1] / 9.81, f[2], f[3], -(f[4] + f[5]) / 2, f[6] * 1e3])
clim = six([np.mean([np.asarray(A[nm.index(r), i:i + 200]).mean(0) for i in range(fitt[0], fitt[-1] - 199, 200)], 0) for r in raw]).astype('f8')
print('climate of the fit winters', round(time.time() - t0), 's', flush=True); F6 = FLD[:6]
for k in NAME:
    s = DS[SETS[k]]; q = np.nonzero(s.good & (s.nxt >= 0) & (s.set == k))[0]; e = {}
    now = np.asarray(s.cube[q][:, :6]).astype('f8'); nx = np.sort(s.nxt[q]); own = np.asarray(s.cube[nx][:, :6]).astype('f8')[np.argsort(np.argsort(s.nxt[q]))]
    bg = lambda c, i: np.where((s.R[q, 0] == 0)[:, None, None, None], samp(clim, c[:, 0], c[:, 1]), samp(clim[:, :, ::-1], c[:, 0], c[:, 1]))
    p0, p1, pe = s.R[q, 2:4], s.R[s.nxt[q], 2:4], shift(s.R[q, 2:4], s.pvm[q]); b0, b1 = bg(p0, 0), bg(p1, 0); m = lambda x: ((x ** 2).mean(-1) @ wr).mean(0)
    fixed = s.ERR[q][:, :, 0].astype('f8').mean(0); a = m(own - now); b = m((own - b1) - (now - b0)); O.setdefault(NAME[k], {})['star map: share of the 6 h change removed, %'] = {f: {'move everything': round(100 * (1 - a[i] / fixed[i]), 1), 'move the departure, keep the background': round(100 * (1 - b[i] / fixed[i]), 1)} for i, f in enumerate(F6)}
    # 2: cone
    inner = q[(s.prv[s.prv[q]] >= 0) & (s.nxt[s.nxt[q]] >= 0)]; r = np.random.default_rng(3); n = 20000
    def pos(kind):
        d = r.uniform(-.75, .75, (n, 2)); gx, gy = np.meshgrid(np.arange(-3, 4) * 1.5, np.arange(-3, 4) * 1.5, indexing='ij'); la = r.uniform(35, 65, n); cx = np.cos(np.deg2rad(la))[:, None, None]; rr = np.hypot((gx - d[:, 0, None, None]) * cx, gy - d[:, 1, None, None]); v = rr if kind == 'cone' else rr ** 2
        w = v[:, 1:-1, 1:-1].reshape(n, -1).argmin(1); i, j = w // 5 + 1, w % 5 + 1; J = np.arange(n); of = lambda a, b, c: np.clip(.5 * (a - c) / np.maximum(a - 2 * b + c, 1e-9), -.5, .5); x = (i - 3 + of(v[J, i - 1, j], v[J, i, j], v[J, i + 1, j])) * 1.5; y = (j - 3 + of(v[J, i, j - 1], v[J, i, j], v[J, i, j + 1])) * 1.5
        return np.stack([(x - d[:, 0]) * cx[:, 0, 0], y - d[:, 1]], 1) * 111.2
    e = [pos('cone') for _ in range(3)]; rms = lambda v: round(float(np.sqrt((v ** 2).sum(1).mean())), 1); sec = (s.mv - s.pvm)[inner]; off = -s.CEN[:, :2]; so = off[s.nxt[inner]] - 2 * off[inner] + off[s.prv[inner]]; ps = sec - so
    O[NAME[k]]['wobble, rms km'] = {'minimum': rms(sec), 'pointed low on the grid': rms(e[2] - 2 * e[1] + e[0]), 'minimum relative to the vorticity centroid': rms(so), 'median of that': round(float(np.median(np.hypot(*so.T))), 1), 'after dropping the 5 % largest, minimum': rms(sec[np.hypot(*sec.T) < np.quantile(np.hypot(*sec.T), .95)])}
    # 3: turn of the track and turn in the travel frame
    z = lambda v: (v[:, 0] + 1j * v[:, 1]) / np.maximum(np.hypot(*v.T), 1e-9); f = q[(np.hypot(*s.pvm[q].T) > 100) & (np.hypot(*s.mv[q].T) > 100)]; h = z(s.mv[f]) * np.conj(z(s.pvm[f])); ang = lambda v: round(float(np.rad2deg(np.angle(v.mean()))), 1); t = {'track itself': ang(h)}
    c0 = np.asarray(s.cube[f]).astype('f8'); ns_ = np.sort(s.nxt[f]); c1 = np.asarray(s.cube[ns_]).astype('f8')[np.argsort(np.argsort(s.nxt[f]))]
    for fld in ('msl', 'pr', 'tc'):
        for mm in (1, 2, 3): u0, u1 = [(x[:, fi[fld], 1] * np.exp(-1j * mm * th)).mean(-1) for x in (c0, c1)]; st = u1 / np.maximum(abs(u1), 1e-12) * np.conj(u0 / np.maximum(abs(u0), 1e-12)); t[f'{fld} m{mm}, compass'] = round(ang(st) / mm, 1); t[f'{fld} m{mm}, against the track'] = round(ang(st * np.conj(h) ** mm) / mm, 1)
    O[NAME[k]]['turn per 6 h, deg counterclockwise, 500 km'] = t
    print(NAME[k]); [print('  ', a, json.dumps(b)) for a, b in O[NAME[k]].items()]; sys.stdout.flush()
json.dump(O, open(D + '/nachf_followup.json', 'w'), indent=1)
