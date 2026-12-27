"""N3 and N4 of NF-CR-001 on the sealed winters. Plan: EXPECT_N4.md"""
import sys, json
s = open('/home/claude/bundle/nachfuehrung-20261227/evaluate.py').read(); s = s[:s.index("if 'A' in SEC:")]
for a, b in (("SEC = sys.argv[1:] or list('ABCDEFG')", "SEC = ['N4']"), ("(('old', 'upper'), ('fresh', 'upper3'))", "(('old', 'upper'), ('sealed', 'upper4'))"), ("'/storm_features_fresh.npz'", "'/storm_features_sealed.npz'"), ("s.set[:] = 'fr'", "s.set[:] = 'se'"), ("'te': 'old', 'fr': 'fresh'", "'se': 'sealed'"), ("NAME = {'te': '2019-21', 'fr': 'FRESH 2004-07'}", "NAME = {'se': 'SEALED 2001-03'}")): assert s.count(a) == 1, a; s = s.replace(a, b)
exec(s)
for d in DS.values():
    d.tid = np.arange(d.n)
    for i in np.argsort(d.ti, kind='stable'):
        if d.prv[i] >= 0: d.tid[i] = d.tid[d.prv[i]]
grp = lambda s: s.tid            # whole storms
TEN = ['msl'] + DYN; SIX = ['msl', 'z5', 'T8', 'tc', 'w', 'pr']; area = lambda s, k, h: s.H[:, [ki[x] for x in k]][..., h].transpose(0, 1, 3, 2).reshape(s.n, -1, 5) @ wr if isinstance(h, list) else s.H[:, [ki[x] for x in k]][..., h] @ wr
fixed = lambda s: np.concatenate([s.R[:, 3:5] ** 2, ter(s)], 1)
def one(s, turn=None):
    m1 = area(s, SIX, [1, 2])        # per field: cos then sin
    if turn is not None:
        c, q = np.cos(turn), np.sin(turn); a, b = m1[:, 0::2], m1[:, 1::2]; m1 = np.stack([a * c[:, None] - b * q[:, None], a * q[:, None] + b * c[:, None]], -1).reshape(s.n, -1)
    return np.concatenate([s.R[:, 3:6], s.pvm, s.W, area(s, TEN, 0), m1], 1)
def curve(order=None, turn=False):
    def f(s):
        a = np.random.default_rng(12).uniform(0, 2 * np.pi, s.n) if turn else None; x = one(s, a[s.tid] if turn else None); P = np.stack(s.P[1:], 1)
        if order is not None: P = np.take_along_axis(P, np.argsort(np.random.default_rng(order).random(P.shape), 1), 1)
        return np.concatenate([x] + [x[P[:, k]] for k in range(4)] + [fixed(s)], 1)
    return f
Bq = lambda s: np.concatenate([s.R[:, 3:6], s.W, snap(s), fixed(s)], 1); d = DS['old']
print('values that change with the weather: B', Bq(d).shape[1] - fixed(d).shape[1], '| C', curve()(d).shape[1] - fixed(d).shape[1], flush=True)
arms = {'B equal budget': Bq, 'C equal budget': curve(), 'C past shuffled': curve(order=5), 'C directions turned': curve(turn=True), 'B with the 33 values': lambda s: np.concatenate([one(s), fixed(s)], 1), 'full B': fB, 'full C': fC}
for nme, tg, ref in TG: score(arms, tg, a24, [('C equal budget', 'B equal budget'), ('C equal budget', 'C past shuffled'), ('C equal budget', 'C directions turned'), ('C equal budget', 'B with the 33 values'), ('full C', 'C equal budget'), ('C equal budget', 'reference')], 'N4 ' + nme, ref)
d = DS['sealed']; q = d.good & (d.ti + 4 < len(d.hr)); q &= d.hr[np.minimum(d.ti + 4, len(d.hr) - 1)] - d.hr[d.ti] == 24; OUT['N4 lows gone within 24 h, %'] = {NAME['se']: round(100 * float((d.N[4][q] < 0).mean()), 1)}; show('N4 lows gone within 24 h, %')
X, i4 = pick(fC, a24), {k: np.nonzero(a24(DS[SETS[k]]) & (DS[SETS[k]].set == k))[0] for k in SETS}; o = {}
lon = {k: DS[SETS[k]].R[i4[k], 2] % 360 for k in SETS}; sh = {k: DS[SETS[k]].R[i4[k], 0] for k in SETS}
REG = {'north': lambda k: sh[k] == 0, 'south': lambda k: sh[k] == 1, 'Atlantic': lambda k: (sh[k] == 0) & (lon[k] >= 280), 'Pacific': lambda k: (sh[k] == 0) & (lon[k] >= 120) & (lon[k] < 240)}
for nme, tg, ref in TG:
    Y, Q = pick(tg, a24), pick(ref, a24)
    for a, b in (('north', 'south'), ('south', 'north'), ('Atlantic', 'Pacific'), ('Pacific', 'Atlantic')):
        fs = {c: fit({k: X[k][REG[c](k)] for k in ('tr', 'va')}, {k: Y[k][REG[c](k)] for k in ('tr', 'va')}) for c in (a, b)}; m = REG[b]('se'); e = lambda p: float(np.sqrt(((p - Y['se'][m]) ** 2).sum(1).mean())); r, t, w = e(Q['se'][m]), e(fs[a](X['se'][m])), e(fs[b](X['se'][m])); o[f'{nme}: learned {a}, used {b}'] = dict(n=int(m.sum()), reference=round(r, 2), transferred=round(t, 2), refitted=round(w, 2), kept_pct=round(100 * (r - t) / (r - w), 1))
OUT['N3'] = {NAME['se']: o}; show('N3')
# tracking error next to mode 1 (asked for by XLOG), pressure at 500 km
C = np.asarray(DS['sealed'].cube[np.nonzero(DS['sealed'].good)[0]][:, 0]).astype('f8'); m0 = C.mean(-1); amp = abs((C * np.exp(-1j * th)).mean(-1)) * 2; sl = np.gradient(m0, RR, axis=1); sh_ = lambda km: abs(sl) * km
OUT['mode 1 of pressure against a misplaced centre, hPa, median'] = {NAME['se']: {f'{int(RR[r])} km': dict(amplitude=round(float(np.median(amp[:, r])), 2), from_11_km_grid_error=round(float(np.median(sh_(11)[:, r])), 2), from_half_a_cell_83_km=round(float(np.median(sh_(83)[:, r])), 2)) for r in range(5)}}; show('mode 1 of pressure against a misplaced centre, hPa, median')
