"""Storm-following ring values, fixed-centre rings, motion errors and centroids. No evaluation here.
usage: cubes.py old|new|fresh"""
import sys, json, time, numpy as np
D = '/home/claude/results/resident-weather'
key = sys.argv[1]
U = {'old': '/home/claude/data/upper', 'new': '/home/claude/data/upper2', 'fresh': '/home/claude/data/upper3', 'sealed': '/home/claude/data/upper4'}[key]
z = np.load(D + {'old': '/storm_features.npz', 'new': '/storm_features_new.npz', 'fresh': '/storm_features_fresh.npz', 'sealed': '/storm_features_sealed.npz'}[key])
R = z['R']; nxt = np.load(D + '/storm_next.npy') if key == 'old' else z['nxt']
prv = np.full(len(R), -1); prv[nxt[nxt >= 0]] = np.nonzero(nxt >= 0)[0]
A = np.load(U + '/a.npy', mmap_mode='r'); nm = [tuple(q[:2]) for q in json.load(open(U + '/names.json'))]; ix = {n: i for i, n in enumerate(nm)}
lat = np.load(U + '/lat.npy'); oro = np.load(U + '/orog.npy'); lsm = np.load(U + '/lsm.npy'); assert lat[0] < lat[-1]
RR = np.array([250, 500, 750, 1000, 1300.]); th = np.arange(16) * 2 * np.pi / 16; n = len(R)
FLD = ['msl', 'z5', 'T8', 'tc', 'w', 'pr', 'lift', 'q', 'T5', 'u8', 'v8']; NF = 6      # first six: motion test
def ringtab(la, rr=RR):
    p = np.deg2rad(la)[:, None, None]; d = rr[None, :, None] / 6371.; b = th[None, None, :]
    s = np.sin(p) * np.cos(d) + np.cos(p) * np.sin(d) * np.cos(b)
    return (np.rad2deg(np.arcsin(s)) + 90) / 1.5, np.rad2deg(np.arctan2(np.sin(b) * np.sin(d) * np.cos(p), np.cos(d) - np.sin(p) * s)) / 1.5
def samp(F, lo, la, rr=RR):   # F (k,lon,lat) -> (n,k,ring,16)
    yi, dx = ringtab(la, rr); xi = lo[:, None, None] / 1.5 + dx
    y0 = np.clip(np.floor(yi).astype(int), 0, 119); fy = yi - y0; x0 = np.floor(xi).astype(int); fx = xi - x0
    g = lambda a, b: F[:, (x0 + a) % 240, y0 + b]
    return np.moveaxis((1 - fx) * (1 - fy) * g(0, 0) + fx * (1 - fy) * g(1, 0) + (1 - fx) * fy * g(0, 1) + fx * fy * g(1, 1), 0, 1)
def kmv(a, b): dl = (b[..., 0] - a[..., 0] + 180) % 360 - 180; return np.stack([dl * 111.2 * np.cos(np.deg2rad((a[..., 1] + b[..., 1]) / 2)), (b[..., 1] - a[..., 1]) * 111.2], -1)
def shift(p, d): la = np.clip(p[:, 1] + d[:, 1] / 111.2, 15, 85); return np.stack([p[:, 0] + d[:, 0] / (111.2 * np.cos(np.deg2rad((p[:, 1] + la) / 2))), la], 1)
raw = [('mean_sea_level_pressure', None), ('geopotential', 500), ('temperature', 850), ('total_column_water_vapour', None), ('vertical_velocity', 500), ('vertical_velocity', 700),
       ('total_precipitation_6hr', None), ('specific_humidity', 700), ('temperature', 500), ('u_component_of_wind', 850), ('v_component_of_wind', 850), ('u_component_of_wind', 500), ('v_component_of_wind', 500)]
def fields(t, h):
    f = [np.asarray(A[ix[r], t]).astype('f4') for r in raw]; f = f if h == 0 else [x[:, ::-1] for x in f]; s = 1 if h == 0 else -1
    return np.stack([f[0] / 100, f[1] / 9.81, f[2], f[3], -(f[4] + f[5]) / 2, f[6] * 1e3, np.maximum(-f[5], 0) * f[7] * 1e3, f[7] * 1e3, f[8], f[9], s * f[10]]), f[11], s * f[12]
rng = np.random.default_rng(6)
CUBE = np.lib.format.open_memmap(D + f'/cube_{key}.npy', 'w+', 'f4', (n, len(FLD), 5, 16))
FIX = np.zeros((n, len(FLD) - 2 + 2, 5, 3), 'f4'); FW = np.zeros((n, 5), 'f4')            # fixed block centre: harmonics 0,c1,s1; centre pressure, winds
ERR = np.full((n, NF, 4), np.nan, 'f4')     # weighted mean squared 6 h change: fixed, own motion (retrospective), previous motion, other low's motion
CEN = np.full((n, 4), np.nan, 'f4')         # vorticity centroid and pressure-deficit centroid relative to the minimum, km
wr = RR * np.array([250, 250, 250, 275, 300.]); wr = wr / wr.sum()
ti = R[:, 1].astype(int); hs = R[:, 0].astype(int); mv = np.zeros((n, 2)); j = np.nonzero(nxt >= 0)[0]; mv[j] = kmv(R[j, 2:4], R[nxt[j], 2:4])
pvm = np.zeros((n, 2)); i = np.nonzero(prv >= 0)[0]; pvm[i] = kmv(R[prv[i], 2:4], R[i, 2:4])
oth = mv[rng.permutation(j)]; om = np.zeros((n, 2)); om[j] = oth
order = np.lexsort((ti,)); T = np.unique(ti); t0 = time.time(); prevF = {}
cosl = np.cos(np.deg2rad(lat))
for t in T:
    I = order[np.searchsorted(ti[order], t):np.searchsorted(ti[order], t, 'right')]
    for h in (0, 1):
        F, u5, v5 = fields(t, h); L = I[hs[I] == h]
        # errors for lows of the previous state whose successor is now
        Q = prevF.get(h)
        if Q is not None and len(Q):
            q = Q[nxt[Q] >= 0]
            if len(q):
                old = CUBE[q][:, :NF]; p = R[q, 2:4]
                for k, c in enumerate((p, R[nxt[q], 2:4], shift(p, pvm[q]), shift(p, om[q]))):
                    e = ((samp(F[:NF], c[:, 0], c[:, 1]) - old) ** 2).mean(-1) @ wr
                    if k == 2: e[prv[q] < 0] = np.nan
                    ERR[q, :, k] = e
        prevF[h] = L
        if not len(L): continue
        CUBE[L] = samp(F, R[L, 2], R[L, 3])
        blo = np.floor(R[L, 2] / 15) * 15 + 6.75; bla = np.clip(np.floor((R[L, 3] - 16.5) / 9), 0, 7) * 9 + 21.; v = samp(F, blo, bla)
        FIX[L] = np.stack([v.mean(-1), (v * np.cos(th)).mean(-1) * 2, (v * np.sin(th)).mean(-1) * 2], -1)
        c0 = samp(np.stack([F[0], u5, v5]), blo, bla, np.array([1.]))[:, :, 0].mean(-1); FW[L] = np.concatenate([c0, kmv(np.stack([blo, bla], 1), R[L, 2:4])], 1)
        # centroids within 600 km
        u, w = F[9], F[10]; dx = 111.2e3 * 1.5 * 2; vo = (np.roll(w, -1, 0) - np.roll(w, 1, 0)) / (dx * np.maximum(cosl, .05)) - np.gradient(u * cosl, axis=1) * 2 / dx / np.maximum(cosl, .05)
        ox = np.arange(-14, 15); oy = np.arange(-4, 5); x0 = np.rint(R[L, 2] / 1.5).astype(int); y0 = np.rint((R[L, 3] + 90) / 1.5).astype(int)
        gx = x0[:, None, None] + ox[None, :, None]; gy = np.clip(y0[:, None, None] + oy[None, None, :], 0, 120); la = lat[gy]
        d = kmv(R[L, None, None, 2:4], np.stack([(gx * 1.5) + 0 * la, la + 0. * gx], -1)); inn = np.hypot(d[..., 0], d[..., 1]) < 600; ar = np.cos(np.deg2rad(la))
        rim = np.array(CUBE[L][:, 0, 1:3].mean((1, 2)))[:, None, None]
        for k, wt in enumerate((np.maximum(vo[gx % 240, gy], 0), np.maximum(rim - F[0][gx % 240, gy], 0))):
            wt = wt * inn * ar; s = wt.sum((1, 2)); CEN[L, 2 * k:2 * k + 2] = ((wt[..., None] * d).sum((1, 2)) / np.maximum(s, 1e-12)[:, None])
    if t % 1000 == 0: print(key, t, len(T), round(time.time() - t0), 's', flush=True)
CUBE.flush(); np.savez(D + f'/nachf_{key}.npz', FIX=FIX, FW=FW, ERR=ERR, CEN=CEN, mv=mv, pvm=pvm, prv=prv, nxt=nxt)
print('finished', key, n, round(time.time() - t0), 's')
