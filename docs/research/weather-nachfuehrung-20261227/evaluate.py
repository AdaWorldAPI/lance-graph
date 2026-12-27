"""Nachfuehrung: all sections of EXPECT_NACHFUEHRUNG.md. usage: evaluate.py [A B C ...]"""
import sys, json, time, gc, numpy as np
D = '/home/claude/results/resident-weather'; sys.path.insert(0, D)
SEC = sys.argv[1:] or list('ABCDEFG'); OUT = {}; t0 = time.time()
RR = np.array([250, 500, 750, 1000, 1300.]); wr = RR * np.array([250, 250, 250, 275, 300.]); wr /= wr.sum(); th = np.arange(16) * 2 * np.pi / 16
KEY = ['msl', 'z5', 'T8', 'T5', 'dT', 'w', 'pr', 'tc', 'q', 'lift', 'oro', 'lsm']; FLD = ['msl', 'z5', 'T8', 'tc', 'w', 'pr', 'lift', 'q', 'T5', 'u8', 'v8']; fi = {k: i for i, k in enumerate(FLD)}; ki = {k: i for i, k in enumerate(KEY)}
def kmv(a, b): dl = (b[..., 0] - a[..., 0] + 180) % 360 - 180; return np.stack([dl * 111.2 * np.cos(np.deg2rad((a[..., 1] + b[..., 1]) / 2)), (b[..., 1] - a[..., 1]) * 111.2], -1)
class S: pass
DS = {}
for key, u in (('old', 'upper'), ('fresh', 'upper3')):
    s = S(); z = np.load(D + ('/storm_features.npz' if key == 'old' else '/storm_features_fresh.npz')); s.R, s.H, s.W = z['R'], z['H'], z['W']
    q = np.load(D + f'/nachf_{key}.npz'); s.__dict__.update({k: q[k] for k in q.files}); s.cube = np.load(D + f'/cube_{key}.npy', mmap_mode='r'); s.tt = np.load(f'/home/claude/data/{u}/t.npy'); s.n = len(s.R)
    s.ti = s.R[:, 1].astype(int); s.wy = (1970 + (s.tt.astype('datetime64[M]').astype(int) + 2) // 12)[s.ti]; s.g = s.tt.astype('datetime64[D]').astype(int)[s.ti] // 5; s.hr = s.tt.astype('datetime64[h]').astype(int)
    s.P = [np.arange(s.n)]
    for k in range(4): s.P.append(np.where(s.P[-1] >= 0, s.prv[s.P[-1]], -1))
    s.N = [np.arange(s.n)]
    for k in range(4): s.N.append(np.where(s.N[-1] >= 0, s.nxt[s.N[-1]], -1))
    s.set = np.full(s.n, 'xx');
    if key == 'old': s.set[s.wy <= 2016] = 'tr'; s.set[(s.wy >= 2017) & (s.wy <= 2018)] = 'va'; s.set[s.wy >= 2019] = 'te'
    else: s.set[:] = 'fr'
    s.good = (s.R[:, 5] >= 5) & (s.P[4] >= 0); DS[key] = s
SETS = {'tr': 'old', 'va': 'old', 'te': 'old', 'fr': 'fresh'}; NAME = {'te': '2019-21', 'fr': 'FRESH 2004-07'}
print({k: (s.n, int(s.good.sum())) for k, s in DS.items()}, round(time.time() - t0), 's', flush=True)
def boot(a, b, g):
    k = np.unique(g, return_inverse=True)[1]; K = k.max() + 1; x = np.bincount(k, a, K); y = np.bincount(k, b, K); q = np.random.default_rng(1).integers(0, K, (2000, K))
    return [round(float(100 * (1 - np.sqrt(x.sum() / y.sum()))), 2)] + [round(float(v), 2) for v in np.quantile(100 * (1 - np.sqrt(x[q].sum(1) / y[q].sum(1))), [.025, .975])]
LAM = (1e-4, 1e-3, 1e-2, .05, .2, 1.)
def fit(X, Y):     # X, Y: dict of sets; returns prediction function
    mu = X['tr'].mean(0); sd = X['tr'].std(0) + 1e-6 * (abs(mu) + 1e-6); Z = ((X['tr'] - mu) / sd).astype('f8'); ym = Y['tr'].mean(0); G = Z.T @ Z; b = Z.T @ (Y['tr'] - ym); n = len(Z); best = None; del Z
    Zv = (X['va'] - mu) / sd
    for l in LAM:
        w = np.linalg.solve(G + np.eye(len(G)) * l * n, b); e = ((Zv @ w + ym - Y['va']) ** 2).mean()
        if best is None or e < best[0]: best = (e, l, w)
    f = lambda x: ((x - mu) / sd) @ best[2] + ym; f.lam = best[1]; return f
def pick(fn, ok): return {k: fn(DS[SETS[k]])[ok(DS[SETS[k]]) & (DS[SETS[k]].set == k)] for k in SETS}
fl = lambda s, ks, hm: s.H[:, [ki[k] for k in ks]][..., hm].reshape(s.n, -1)
DYN = ['z5', 'T8', 'T5', 'dT', 'w', 'pr', 'tc', 'q', 'lift']
scal = lambda s: np.concatenate([s.R[:, 3:6], s.R[:, 3:5] ** 2], 1); ter = lambda s: fl(s, ['oro', 'lsm'], [0, 1, 2]); snap = lambda s: np.concatenate([fl(s, ['msl'], [0, 1, 2, 3, 4]), fl(s, DYN, [0, 1, 2])], 1)
fA = lambda s: np.concatenate([scal(s), ter(s), s.FIX.reshape(s.n, -1), s.FW], 1); fB = lambda s: np.concatenate([scal(s), ter(s), snap(s), s.W], 1)
tend = lambda s: np.concatenate([(s.R[:, 4] - s.R[s.P[1], 4])[:, None], s.pvm], 1); fB1 = lambda s: np.concatenate([fB(s), tend(s)], 1)
def past(s, order=None, who=None, sn=snap):
    P = np.stack(s.P[1:], 1).copy()
    if order is not None: o = np.argsort(np.random.default_rng(order).random(P.shape), 1); P = np.take_along_axis(P, o, 1)
    x = np.concatenate([snap(s) if sn is snap else sn(s), s.R[:, 3:6], s.pvm, s.W], 1) if sn is snap else sn(s); out = np.concatenate([x[P[:, k]] for k in range(4)], 1).astype('f4')
    if sn is snap: out[:, [k * x.shape[1] + x.shape[1] - 10 for k in range(4)]] -= s.R[:, 4:5].astype('f4')   # past central pressure as difference to now
    if who is not None:
        q = np.nonzero(s.good)[0]; r = np.random.default_rng(who)
        for st in np.unique(s.set): i = q[s.set[q] == st]; out[i] = out[r.permutation(i)]
    return out
ahead = lambda k: (lambda s: s.good & (s.N[k] >= 0)); a24 = ahead(4)
dp = lambda k: (lambda s: (s.R[s.N[k], 4] - s.R[:, 4])[:, None]); dx = lambda k: (lambda s: kmv(s.R[:, 2:4], s.R[s.N[k], 2:4])); grp = lambda s: s.g
def score(arms, tgt, ok, pairs, label, ref=None):
    Y = pick(tgt, ok); g = pick(grp, ok); E = {k: {} for k in NAME}; o = {}; F = {}
    for a, fn in arms.items():
        X = pick(fn, ok) if callable(fn) else fn; f = fit(X, Y); F[a] = f
        for k in NAME: E[k][a] = ((f(X[k]) - Y[k]) ** 2).sum(1)
        del X; gc.collect()
    if ref is not None:
        r = pick(ref, ok)
        for k in NAME: E[k]['reference'] = ((r[k] - Y[k]) ** 2).sum(1)
    for k in NAME: o[NAME[k]] = dict(n=len(g[k]), rmse={a: round(float(np.sqrt(e.mean())), 3) for a, e in E[k].items()}, **{f'{a} vs {b}': boot(E[k][a], E[k][b], g[k]) for a, b in pairs})
    OUT[label] = o; show(label); return E, F, g
def show(l): print('==', l, round(time.time() - t0), 's'); [print('  ', k, json.dumps(v)) for k, v in OUT[l].items()]; sys.stdout.flush(); json.dump(OUT, open(D + f'/nachf_{"".join(SEC)}.json', 'w'), indent=1)
cat = lambda *f: (lambda s: np.concatenate([q(s) for q in f], 1)); fC = cat(fB1, past)
TG = (('pressure', dp(4), lambda s: np.zeros((s.n, 1))), ('position', dx(4), lambda s: s.pvm * 4))
if 'A' in SEC:
    for nme, tg, ref in TG:
        score({'A': fA, 'B': fB, "B'": fB1, 'C': fC, 'C shuffled': cat(fB1, lambda s: past(s, order=3)), 'C other low': cat(fB1, lambda s: past(s, who=4))}, tg, a24,
              [('B', 'A'), ("B'", 'B'), ('C', "B'"), ('C', 'C shuffled'), ('C other low', "B'"), ('C', 'reference')], 'A 24 h ' + nme, ref)
    c = [''.join(x['source']) for x in json.load(open('/home/claude/results/notebook.ipynb'))['cells'] if x['cell_type'] == 'code']; c = [x for x in c if "'core of another low':'bsitgx'" in x and 'nb_=json' not in x and 'src=[' not in x][-1]; h = c[:c.index("def boot(a,b,g)")]
    a_ = "('new','/storm_features_new.npz',None,'/psi_new.npy',('new',),U2)"; assert h.count(a_) == 1; h = h.replace(a_, "('new','/storm_features_fresh.npz',None,'/psi_fresh.npy',('fresh',),'/home/claude/data/upper3')").replace("dtype='U3'", "dtype='U5'"); G = {}; exec(h, G)
    for k, m in (('old', 'old'), ('fresh', 'new')): d = G['DAT'][m]; DS[k].flow = np.concatenate([d['CR'][:, 0].reshape(DS[k].n, -1), d['CR'][:, 1].reshape(DS[k].n, -1), d['TK'][:, 0], d['TK'][:, 1]], 1); DS[k].hasf = d['setid'] != '  '
    a24f = lambda s: a24(s) & s.hasf & np.isfinite(s.flow).all(1); flow = lambda s: s.flow
    for nme, tg, ref in TG: score({"B'": fB1, 'D0': cat(fB1, flow), 'D': cat(fC, flow)}, tg, a24f, [('D0', "B'"), ('D', 'D0')], 'A with flow model ' + nme, ref)
def harm(v, M): return np.stack([(v * np.exp(-1j * m * th)).mean(-1) for m in M], -1)     # v (...,16); theta = bearing, clockwise from north
if 'B' in SEC:
    o = {}
    for k in NAME:
        s = DS[SETS[k]]; q = s.good & (s.nxt >= 0) & (s.set == k) & np.isfinite(s.ERR).all((1, 2)); e = s.ERR[q].astype('f8'); g = s.g[q]; o[NAME[k]] = {'n': int(q.sum())}
        for i, f in enumerate(FLD[:6]): o[NAME[k]][f] = {nm: [round(float(100 * (1 - e[:, i, j].mean() / e[:, i, 0].mean())), 1)] for j, nm in ((1, 'own motion, retrospective'), (2, 'previous motion'), (3, 'other low'))}
    OUT['B share of the mean squared 6 h change removed, %'] = o; show('B share of the mean squared 6 h change removed, %')
    ok = lambda s: s.good & (s.nxt >= 0)
    def law(turn):
        X, Y, full, g = {}, {}, {}, {}
        for k in SETS:
            s = DS[SETS[k]]; q = np.nonzero(ok(s) & (s.set == k))[0]; a = np.asarray(s.cube[q][:, :9]).astype('f8'); b = np.asarray(s.cube[np.sort(s.nxt[q])][:, 0]).astype('f8')[np.argsort(np.argsort(s.nxt[q]))]
            hd = np.arctan2(s.pvm[q, 0], s.pvm[q, 1]) * turn; ha = harm(a, range(4)) * np.exp(1j * np.arange(4) * hd[:, None, None, None]); hb = harm(b - a[:, 0], range(4)) * np.exp(1j * np.arange(4) * hd[:, None, None])
            ha[:, 0, :, 0] -= s.R[q, 4][:, None]; r = lambda z: np.concatenate([z.real.reshape(len(q), -1), z.imag[..., 1:].reshape(len(q), -1)], 1); sp = np.hypot(*s.pvm[q].T)
            X[k] = np.concatenate([r(ha[:, :1]), r(ha[:, 1:, :, :2]), scal(s)[q], s.pvm[q], sp[:, None], np.cos(hd)[:, None], np.sin(hd)[:, None]], 1); W = np.sqrt(wr[None, :, None] * np.array([1, 2, 2, 2.])); Y[k] = r(hb * W); full[k] = ((b - a[:, 0]) ** 2).mean(-1) @ wr; g[k] = s.g[q]
        f = fit(X, Y); return {k: full[k] - (Y[k] ** 2).sum(1) + ((f(X[k]) - Y[k]) ** 2).sum(1) for k in NAME}, full, g
    c0, full, g = law(0.); c1, _, _ = law(1.); ms = lambda a, b, g: [round(float(100 * (1 - a.sum() / b.sum())), 1)]
    OUT['B law after following, pressure'] = {NAME[k]: {'law removes of the rest (mean square, %)': ms(c0[k], full[k], g[k]), 'travel frame vs compass (rmse, %)': boot(c1[k], c0[k], g[k])} for k in NAME}; show('B law after following, pressure')
if 'C' in SEC:
    o = {}
    for k in NAME:
        s = DS[SETS[k]]; q3 = s.good & (s.nxt >= 0) & (s.set == k); p3 = np.nonzero(q3)[0]; sec = s.mv - s.pvm
        m0 = s.H[:, 0, :, 0]; sm = s.R[:, 2:4].copy(); ii = np.nonzero((s.nxt >= 0) & (s.prv >= 0))[0]; d = sec[ii] / 4; sm[ii, 1] += d[:, 1] / 111.2; sm[ii, 0] += d[:, 0] / (111.2 * np.cos(np.deg2rad(sm[ii, 1])))
        def found(i, prof):   # round low with ring profile prof at sm[i], on the grid
            gx = np.rint(sm[i, 0] / 1.5).astype(int)[:, None, None] + np.arange(-6, 7)[None, :, None]; gy = np.rint((sm[i, 1] + 90) / 1.5).astype(int)[:, None, None] + np.arange(-3, 4)[None, None, :]
            r = np.linalg.norm(kmv(sm[i][:, None, None], np.stack([gx * 1.5 + 0. * gy, gy * 1.5 - 90 + 0. * gx], -1)), axis=-1); rr = np.concatenate([[0], RR]); pf = np.concatenate([0 * prof[:, :1], prof], 1); b = np.clip(np.searchsorted(rr, r) - 1, 0, 4); I = np.arange(len(i))[:, None, None]
            f = (r - rr[b]) / (rr[b + 1] - rr[b]); v = np.where(b == 0, pf[I, 1] * (r / 250) ** 2, pf[I, b] * (1 - f) + pf[I, np.minimum(b + 1, 5)] * f); w = v[:, 1:-1, 1:-1].reshape(len(i), -1).argmin(1); a, c = w // 5 + 1, w % 5 + 1; J = np.arange(len(i)); of = lambda A, B, C: np.clip(.5 * (A - C) / np.maximum(A - 2 * B + C, 1e-3), -.5, .5)
            x = (gx[J, a, 0] + of(v[J, a - 1, c], v[J, a, c], v[J, a + 1, c])) * 1.5; y = (gy[J, 0, c] + of(v[J, a, c - 1], v[J, a, c], v[J, a, c + 1])) * 1.5 - 90; return kmv(sm[i], np.stack([x, y], 1))
        inner = p3[(s.prv[s.prv[p3]] >= 0) & (s.nxt[s.nxt[p3]] >= 0)]; pr = m0[inner]; e = [found(i, pr) for i in (s.prv[inner], inner, s.nxt[inner])]; art = e[2] - 2 * e[1] + e[0]
        cen = s.CEN[:, :2]; cv = sec[inner] + cen[s.nxt[inner]] - 2 * cen[inner] + cen[s.prv[inner]]; ce = s.CEN[:, 2:]; cd = sec[inner] + ce[s.nxt[inner]] - 2 * ce[inner] + ce[s.prv[inner]]; rms = lambda v: round(float(np.sqrt((v ** 2).sum(1).mean())), 1); med = lambda v: round(float(np.median(np.hypot(*v.T))), 1)
        off = -cen; z = off[:, 0] + 1j * off[:, 1]; big = p3[(abs(z[p3]) > 50) & (abs(z[s.nxt[p3]]) > 50)]; u = z / np.maximum(abs(z), 1e-9); st = u[s.nxt[big]] * np.conj(u[big]); pm = np.random.default_rng(2).permutation(len(big)); sh = u[s.nxt[big]][pm] * np.conj(u[big])
        gg = np.unique(s.g[big], return_inverse=True)[1]; Kq = np.random.default_rng(1).integers(0, gg.max() + 1, (1000, gg.max() + 1)); cr = np.bincount(gg, st.real) + 1j * np.bincount(gg, st.imag); tb = np.angle(cr[Kq].sum(1) * np.exp(-1j * np.angle(st.sum())))
        o[NAME[k]] = dict(n=len(inner), wobble_rms_km={'minimum': rms(sec[inner]), 'grid artefact': rms(art), 'vorticity centroid': rms(cv), 'pressure centroid': rms(cd)}, wobble_median_km={'minimum': med(sec[inner]), 'grid artefact': med(art), 'vorticity centroid': med(cv), 'pressure centroid': med(cd)}, ratio=round(rms(sec[inner]) / rms(art), 2), offset_median_km=med(off[p3]),
                          turn={'n': len(big), 'resultant': round(float(abs(st.mean())), 3), 'shuffled': round(float(abs(sh.mean())), 3), 'mean turn deg per 6 h, counterclockwise': [round(float(np.rad2deg(np.angle(st.mean()))), 1)] + [round(float(np.rad2deg(np.angle(st.mean()) + v)), 1) for v in np.quantile(tb, [.025, .975])]})
    OUT['C wobble'] = o; show('C wobble')
    score({"B'": fB1, "B' + vorticity offset": cat(fB1, lambda s: s.CEN[:, :2]), "B' + both offsets": cat(fB1, lambda s: s.CEN)}, dx(4), a24, [("B' + vorticity offset", "B'"), ("B' + both offsets", "B'")], 'C offset and 24 h position')
if 'D' in SEC:
    o = {}
    for k in NAME:
        s = DS[SETS[k]]; q = np.nonzero(s.good & (s.nxt >= 0) & (s.set == k))[0]; a = np.asarray(s.cube[q]).astype('f8'); b = np.asarray(s.cube[np.sort(s.nxt[q])]).astype('f8')[np.argsort(np.argsort(s.nxt[q]))]; vt = -a[:, fi['u8']] * np.cos(th) + a[:, fi['v8']] * np.sin(th); pm = np.random.default_rng(2).permutation(len(q)); oo = {}
        for r in (1, 2):
            air = np.rad2deg(vt[:, r].mean() * 21600 / (RR[r] * 1e3)); oo[f'air at {int(RR[r])} km, deg per 6 h'] = round(float(air), 1)
            for f in ('msl', 'w', 'pr', 'tc'):
                ha, hb = harm(a[:, fi[f], r], (1, 2, 3)), harm(b[:, fi[f], r], (1, 2, 3)); ua, ub = ha / np.maximum(abs(ha), 1e-12), hb / np.maximum(abs(hb), 1e-12); st = (ub * np.conj(ua)).mean(0); sh = (ub[pm] * np.conj(ua)).mean(0); am = [np.corrcoef(abs(ha[:, m]), abs(hb[:, m]))[0, 1] for m in range(3)]
                oo[f'{f} {int(RR[r])} km'] = {f'm{m + 1}': dict(turn=round(float(np.rad2deg(np.angle(st[m])) / (m + 1)), 1), coherence=round(float(abs(st[m])), 2), shuffled=round(float(abs(sh[m])), 2), amplitude_correlation=round(float(am[m]), 2)) for m in range(3)}
        o[NAME[k]] = oo
    OUT['D patterns, counterclockwise turn'] = o; show('D patterns, counterclockwise turn')
if 'E' in SEC:
    dm = lambda s, f: s.H[:, ki[f], :, 0] @ wr * (1e3 if f == 'pr' else 1.); o = {}   # rain in mm; the first run had metres here
    for s in DS.values():
        s.tid = np.arange(s.n)
        for i in np.argsort(s.ti, kind='stable'):
            if s.prv[i] >= 0: s.tid[i] = s.tid[s.prv[i]]
        s.store = sum((2.2 * dm(s, 'lift') - dm(s, 'pr'))[np.maximum(p, 0)] for p in s.P)
    for k in NAME:
        s = DS[SETS[k]]; q = (s.R[:, 5] >= 5) & (s.set == k); V = {'vapour': dm(s, 'tc'), 'lift': dm(s, 'lift'), 'rain': dm(s, 'pr'), 'deepening': np.where((s.nxt >= 0) & (s.prv >= 0), -(s.R[s.nxt, 4] - s.R[s.prv, 4]) / 2, np.nan)}
        mn = np.full(s.n, np.inf); np.minimum.at(mn, s.tid, s.R[:, 4]); tm = np.zeros(s.n); w = np.nonzero(s.R[:, 4] == mn[s.tid])[0]; tm[s.tid[w[::-1]]] = s.hr[s.ti[w[::-1]]]; ph = np.clip((s.hr[s.ti] - tm[s.tid]) / 6, -8, 8).astype(int) + 8; A_ = {}
        for v, x in V.items():
            y = np.where(q & np.isfinite(x), x, np.nan); ok = np.isfinite(y)
            for _ in range(3):
                for c in (ph, s.tid): m = np.bincount(c[ok], y[ok], s.n + 20) / np.maximum(np.bincount(c[ok], minlength=s.n + 20), 1); y = y - m[c]
            A_[v] = y
        def lag(a, b, l): i = np.arange(s.n); j = (s.N[l] if l >= 0 else s.P[-l]); u = (j >= 0); x, y = A_[a][i[u]], A_[b][j[u]]; f = np.isfinite(x) & np.isfinite(y); return round(float(np.corrcoef(x[f], y[f])[0, 1]), 3)
        o[NAME[k]] = {f'{a} now, {b} later (lag h: r)': {6 * l: lag(a, b, l) for l in range(-4, 5)} for a, b in (('vapour', 'rain'), ('lift', 'rain'), ('rain', 'deepening'), ('vapour', 'deepening'))}
        c = q & (s.nxt >= 0) & (s.prv >= 0); ch = V['deepening']; b = np.minimum((s.R[:, 5] / 3).astype(int), 12); num = den = 0
        for v in range(13):
            u, d = c & (b == v) & (ch > .5), c & (b == v) & (ch < -.5)
            if min(u.sum(), d.sum()) > 30: w = min(u.sum(), d.sum()); num += w * V['rain'][u].mean(); den += w * V['rain'][d].mean()
        o[NAME[k]]['rain while deepening / while filling, equal depth'] = round(float(num / den), 2)
    OUT['E lags and hysteresis'] = o; show('E lags and hysteresis')
    def base4(s): v = np.stack([dm(s, 'tc'), dm(s, 'lift'), dm(s, 'tc') * dm(s, 'lift'), s.store], 1); return v
    s = DS['old']; q = s.good & (s.set == 'tr'); v = base4(s)[q]; mu, sd = v.mean(0), v.std(0); kn = np.quantile((v - mu) / sd, [.5, .75, .9], axis=0)
    def quad(s): v = (base4(s) - mu) / sd; return np.concatenate([v] + [v[:, i:i + 1] * v[:, i:] for i in range(4)], 1)
    def hin(s): v = (base4(s) - mu) / sd; return np.concatenate([np.maximum(v - c, 0) for c in kn], 1)
    score({'C': fC, 'C + quadratic': cat(fC, quad), 'C + quadratic + hinges': cat(fC, quad, hin)}, dp(4), a24, [('C + quadratic', 'C'), ('C + quadratic + hinges', 'C + quadratic')], 'E threshold, 24 h pressure')
    score({'C': fC, 'C + quadratic': cat(fC, quad), 'C + quadratic + hinges': cat(fC, quad, hin)}, lambda s: dm(s, 'pr')[s.nxt][:, None], ahead(1), [('C + quadratic', 'C'), ('C + quadratic + hinges', 'C + quadratic')], 'E threshold, rain of the next 6 h')
    wet = lambda s: fl(s, ['tc', 'q', 'lift', 'pr'], [0, 1, 2]); score({"B'": fB1, "B' + wet past": cat(fB1, lambda s: past(s, sn=wet))}, dp(4), a24, [("B' + wet past", "B'")], 'E memory of moisture, 24 h pressure')
    o = {}
    for nme, fn in (('snapshot law', fB), ('law with past', fC)):
        X, Y = pick(fn, ahead(1)), pick(dp(1), ahead(1)); f = fit(X, Y)
        for k in NAME:
            s = DS[SETS[k]]; r = np.full(s.n, np.nan); r[ahead(1)(s) & (s.set == k)] = (Y[k] - f(X[k]))[:, 0]; c = {}
            for l in range(1, 5): j = s.N[l]; u = (j >= 0); a, b = r[u], r[j[u]]; z = np.isfinite(a) & np.isfinite(b); c[6 * l] = round(float(np.corrcoef(a[z], b[z])[0, 1]), 3)
            o.setdefault(NAME[k], {})[nme + ', autocorrelation of the rest'] = c
    OUT['E relaxation'] = o; show('E relaxation')
if 'F' in SEC:
    X, i4 = pick(fC, a24), {k: np.nonzero(a24(DS[SETS[k]]) & (DS[SETS[k]].set == k))[0] for k in SETS}; o = {}
    lon = {k: DS[SETS[k]].R[i4[k], 2] % 360 for k in SETS}; sh = {k: DS[SETS[k]].R[i4[k], 0] for k in SETS}
    REG = {'north': lambda k: sh[k] == 0, 'south': lambda k: sh[k] == 1, 'Atlantic': lambda k: (sh[k] == 0) & (lon[k] >= 280), 'Pacific': lambda k: (sh[k] == 0) & (lon[k] >= 120) & (lon[k] < 240)}
    for nme, tg, ref in TG:
        Y, Q = pick(tg, a24), pick(ref, a24)
        for a, b in (('north', 'south'), ('south', 'north'), ('Atlantic', 'Pacific'), ('Pacific', 'Atlantic')):
            fs = {c: fit({k: X[k][REG[c](k)] for k in ('tr', 'va')}, {k: Y[k][REG[c](k)] for k in ('tr', 'va')}) for c in (a, b)}
            for k in NAME:
                m = REG[b](k); e = lambda f: float(np.sqrt(((f(X[k][m]) - Y[k][m]) ** 2).sum(1).mean())); r = float(np.sqrt(((Q[k][m] - Y[k][m]) ** 2).sum(1).mean())); t, w = e(fs[a]), e(fs[b]); o.setdefault(NAME[k], {})[f'{nme}: learned {a}, used {b}'] = dict(reference=round(r, 2), transferred=round(t, 2), home=round(w, 2), kept_pct=round(100 * (r - t) / (r - w), 1))
    OUT['F transfer'] = o; show('F transfer'); del X; gc.collect()
    ok = lambda s: s.good & (s.ti + 4 < len(s.hr)) & (s.hr[np.minimum(s.ti + 4, len(s.hr) - 1)] - s.hr[s.ti] == 24); van = lambda s: (s.N[4] < 0).astype('f8')[:, None]; Y = pick(van, ok); o = {k: {} for k in NAME.values()}
    from scipy.stats import rankdata
    for a, fn in (("B'", fB1), ('C', fC)):
        X = pick(fn, ok); f = fit(X, Y)
        for k in NAME: y = Y[k][:, 0] > 0; r = rankdata(f(X[k])[:, 0]); o[NAME[k]]['AUC ' + a] = round(float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())), 4)
    for k in NAME:
        s = DS[SETS[k]]; q = np.nonzero(ok(s) & (s.set == k))[0]; o[NAME[k]]['share gone within 24 h, %'] = round(100 * float(Y[k].mean()), 1); last = np.nonzero((s.R[:, 5] >= 5) & (s.nxt < 0) & (s.set == k) & (s.prv >= 0) & (s.hr[np.minimum(s.ti + 1, len(s.hr) - 1)] - s.hr[s.ti] == 6))[0]; mg = 0; bt = {}
        for i, r in enumerate(s.R): bt.setdefault((int(r[0]), int(r[1])), []).append(i)
        for i in last: J = bt.get((int(s.R[i, 0]), int(s.R[i, 1]) + 1), []); mg += bool(len(J)) and np.linalg.norm(kmv(s.R[i, 2:4][None], s.R[J][:, 2:4]), axis=1).min() < 700
        o[NAME[k]]['of those, another low within 700 km (merged), %'] = round(100 * mg / max(len(last), 1), 1)
    OUT['F lows that vanish'] = o; show('F lows that vanish')
if 'G' in SEC:
    def bf(x): b = np.asarray(x, 'f4').view('u4').astype('u8'); return ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype('u4').view('f4')
    def feats(s, i, mode):
        c = np.asarray(s.cube[np.sort(i)])[np.argsort(np.argsort(i))][:, :9].copy(); pc = s.R[i, 4].astype('f4')
        if mode == 'abs': c = bf(c); pc = bf(pc)
        if mode == 'ref': m = c.mean(-1, keepdims=True); c = m + bf(c - m)
        c = c.astype('f8'); c[:, 0] -= pc[:, None, None]; h = harm(c, (0, 1, 2)); a = lambda z: np.concatenate([z.real.reshape(len(i), -1), z.imag[..., 1:].reshape(len(i), -1)], 1); return np.concatenate([a(h[:, :1]), a(h[:, 1:, :, :2]), pc[:, None].astype('f8')], 1), harm(c[:, 0], (3,))[..., 0]
    def full(k, mode):
        s = DS[SETS[k]]; q = np.nonzero(a24(s) & (s.set == k))[0]; x = [feats(s, s.P[l][q], mode) for l in range(5)]; pc = [v[0][:, -1:] for v in x]
        return np.concatenate([x[0][0]] + [np.concatenate([x[l][0][:, :-1], pc[0] - pc[l]], 1) for l in range(1, 5)] + [scal(s)[q][:, [0, 3]], ter(s)[q], s.W[q], s.pvm[q]], 1), x[0][1]
    Y = pick(dp(4), a24); g = pick(grp, a24); X = {k: full(k, 'exact') for k in SETS}; f = fit({k: X[k][0] for k in ('tr', 'va')}, Y); o = {}
    for k in NAME:
        e = {'exact': ((f(X[k][0]) - Y[k]) ** 2).sum(1)}; w = {}
        for m in ('abs', 'ref'): x = full(k, m); e[m] = ((f(x[0]) - Y[k]) ** 2).sum(1); d = abs(x[1] - X[k][1]); w[m] = [round(float(100 * np.sqrt((d ** 2).mean() / (abs(X[k][1]) ** 2).mean())), 2)]
        o[NAME[k]] = dict(n=len(g[k]), rmse={a: round(float(np.sqrt(v.mean())), 4) for a, v in e.items()}, error_raised_pct={m: round(float(100 * (np.sqrt(e[m].mean() / e['exact'].mean()) - 1)), 3) for m in ('abs', 'ref')}, weak_mode_m3_error_pct=w)
    OUT['G BF16'] = o; show('G BF16')
print('all sections done', round(time.time() - t0), 's')
