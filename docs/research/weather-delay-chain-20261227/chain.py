"""Delay chain against release, and the small movement curve. Plan: EXPECT.md. usage: chain.py check | score"""
import sys
MODE = sys.argv[1]; src = open('/home/claude/bundle/nachfuehrung-20261227/n4.py').read(); src = src[:src.index('arms = {')]
sys.argv = sys.argv[:1]; exec(src); OUT = {}
def show(l): print('==', l, round(time.time() - t0), 's'); print('  ', json.dumps(OUT[l]), flush=True); json.dump(OUT, open(D + f'/chain_{MODE}.json', 'w'), indent=1)
if MODE == 'check':          # dry run without the scored winters: 2017-18 stand in for them
    NAME.clear(); NAME['va'] = '2017-18 (dry run)'
TS = list(NAME)[0]
dm = lambda s, f: s.H[:, ki[f], :, 0] @ wr * (1e3 if f == 'pr' else 1.)
INP = ('tc', 'lift', 'pr'); MEAN = np.array([dm(DS['old'], f)[DS['old'].set == 'tr'].mean() for f in INP])
for s in DS.values():
    s.x = np.stack([dm(s, f) for f in INP], 1) / MEAN; s.age = np.zeros(s.n, int); o = np.argsort(s.ti, kind='stable')
    for i in o:
        if s.prv[i] >= 0: s.age[i] = s.age[s.prv[i]] + 1
    s.lev = [np.nonzero(s.age == a)[0] for a in range(s.age.max() + 1)]
def run(s, x, step, init, out):   # along each life; input linear between records, 6 steps of 1 h
    Z = np.zeros((s.n,) + init(x[:1]).shape[1:]); O = np.zeros((s.n, 6)); Z[s.lev[0]] = init(x[s.lev[0]]); O[s.lev[0]] = out(Z[s.lev[0]])
    for L in s.lev[1:]:
        p = s.prv[L]; z = Z[p].copy()
        for h in range(6): z = step(z, x[p] + (x[L] - x[p]) * (h + .5) / 6, h)
        Z[L] = z; O[L] = out(z)
    return O
def chain(n, T):
    def step(z, u, h):
        k = 1 - np.exp(-n / T); q = z.copy()
        for i in range(n): q[..., i] = z[..., i] + k * ((u if i == 0 else z[..., i - 1]) - z[..., i])
        return q
    return lambda s, x: run(s, x, step, lambda x: np.repeat(x[..., None], n, -1), lambda z: np.concatenate([z[..., -1], z.mean(-1)], 1))
QT = {}
def release(kind, leak, qu):      # state: store, released this 6 h, released the 6 h before
    d = np.exp(-1 / leak)
    def mk(th):
        def step(z, u, h):
            z = z.copy()
            if h == 0: z[..., 2] = z[..., 1]; z[..., 1] = 0
            S = z[..., 0] * d + u; f = S > th; r = np.where(f, S if kind == 'empties' else th, 0.); z[..., 0] = S - r; z[..., 1] += r; return z
        return step
    init = lambda x: np.stack([x * 0, x * 0, x * 0], -1); out = lambda z: np.concatenate([z[..., 0], z[..., 1] + z[..., 2]], 1)
    if (leak, qu) not in QT: s = DS['old']; QT[leak, qu] = np.quantile(run(s, s.x, mk(np.full(3, np.inf)), init, out)[s.set == 'tr'][:, :3], qu, axis=0)
    return lambda s, x: run(s, x, mk(QT[leak, qu]), init, out)
SETT = {'chain': [chain(n, T) for n in (1, 2, 4, 8) for T in (6, 12, 24, 48)], **{k: [release(k, l, q) for l in (12, 24, 48, 96) for q in (.5, .7, .85, .95)] for k in ('empties', 'fixed amount')}}
LAB = {'chain': [f'n={n}, T={T} h' for n in (1, 2, 4, 8) for T in (6, 12, 24, 48)], **{k: [f'leak {l} h, quantile {q}' for l in (12, 24, 48, 96) for q in (.5, .7, .85, .95)] for k in ('empties', 'fixed amount')}}
CACHE = {k: [{d: f(s, s.x) for d, s in DS.items()} for f in v] for k, v in SETT.items()}; print('models run', round(time.time() - t0), 's', flush=True)
def other(s):                     # inputs of another low at the same age
    r = np.random.default_rng(8); x = s.x.copy()
    first = s.lev[0]; perm = dict(zip(first, r.permutation(first))); m = np.full(s.n, -1)
    for i in first: m[i] = perm[i]
    for L in s.lev[1:]: q = m[s.prv[L]]; m[L] = np.where(s.nxt[q] >= 0, s.nxt[q], q)
    return s.x[m]
class Law:                        # base law, then additions solved with the same ridge
    def __init__(L, ok): L.ok = ok; L.X = {k: v.astype('f8') for k, v in pick(fB1, ok).items()}; L.g = pick(grp, ok); L.idx = {k: np.nonzero(ok(DS[SETS[k]]) & (DS[SETS[k]].set == k))[0] for k in SETS}
    def err(L, add, Y): f = fit({k: np.concatenate([L.X[k], add[k]], 1) if add else L.X[k] for k in ('tr', 'va')}, Y); return {k: ((f(np.concatenate([L.X[k], add[k]], 1) if add else L.X[k]) - Y[k]) ** 2).sum(1) for k in ('va', TS)}
    def take(L, c): return {k: c[SETS[k]][L.idx[k]] for k in SETS}
def contest(L, Y):
    base = L.err(None, Y); best = {}
    for m, cs in CACHE.items():
        e = [L.err(L.take(c), Y) for c in cs]; i = int(np.argmin([q['va'].mean() for q in e])); best[m] = (i, e[i])
    rel = min(('empties', 'fixed amount'), key=lambda m: best[m][1]['va'].mean()); return base, best, rel
def k_test(ok, tgt, label, inject=True):
    L = Law(ok); Y = pick(tgt, ok); base, best, rel = contest(L, Y); g = L.g[TS]; r = lambda e: round(float(np.sqrt(e[TS].mean())), 3)
    o = {'n': len(g), 'rmse': {'base': r(base), **{m: r(b[1]) for m, b in best.items()}}, 'chosen': {m: LAB[m][b[0]] for m, b in best.items()}, 'release type chosen': rel, 'K1 release vs chain': boot(best[rel][1][TS], best['chain'][1][TS], g), 'K2 chain vs base': boot(best['chain'][1][TS], base[TS], g), 'release vs base': boot(best[rel][1][TS], base[TS], g)}
    oth = {d: other(s) for d, s in DS.items()}
    for m in ('chain', rel): e = L.err(L.take({d: SETT[m][best[m][0]](s, oth[d]) for d, s in DS.items()}), Y); o[f'K3 {m}, other low, vs base'] = boot(e[TS], base[TS], g)
    OUT[label] = o; show(label)
    if not inject: return
    v = base['va'].mean(); o2 = {}
    for nme, c in (('release', CACHE['empties'][5]), ('chain', CACHE['chain'][10])):
        sg = L.take({d: q[:, 4] if nme == 'release' else q[:, 1] for d, q in c.items()})      # release of lift in the last 12 h; chain of lift, last stage
        ft = fit({k: L.X[k] for k in ('tr', 'va')}, {k: sg[k][:, None] for k in ('tr', 'va')}); sd = np.sqrt(((ft(L.X['va'])[:, 0] - sg['va']) ** 2).mean())   # the part the base cannot see
        for sh in ((.05, .1, .2, .5) if nme == 'release' else (.5,)):
            Y2 = {k: Y[k] + np.sqrt(sh * v) / sd * sg[k][:, None] for k in SETS}; b2, be2, r2 = contest(L, Y2); o2[f'made-up {nme}, {int(sh * 100)} % of the error variance'] = {'release vs chain': boot(be2[r2][1][TS], be2['chain'][1][TS], g), 'chain vs base': boot(be2['chain'][1][TS], b2[TS], g)}
    OUT['K4, K5 can it fire, does it stay silent'] = o2; show('K4, K5 can it fire, does it stay silent')
k_test(a24, dp(4), 'K 24 h pressure'); k_test(ahead(1), lambda s: dm(s, 'pr')[s.nxt][:, None], 'K rain of the next 6 h', inject=False)
# small curve
def changes(s): x = one(s); P = np.stack(s.P, 1); return x, np.stack([x[P[:, k]] - x[P[:, k + 1]] for k in range(4)], 1)
TAU = (0., 6., 12., 24., np.inf); W_ = np.stack([(np.arange(4) == 0) * 1. if t == 0 else np.exp(-6 * np.arange(4) / t) for t in TAU]); W_ /= W_.sum(1, keepdims=True)
s = DS['old']; q = s.good & (s.nxt >= 0) & (s.set == 'tr'); x, c = changes(s); y = x[s.nxt[q]]; E_ = []
for w in W_:
    v = np.einsum('k,nkf->nf', w, c[q]); e = []
    for f in range(x.shape[1]): A = np.stack([np.ones(q.sum()), x[q, f], v[:, f]], 1); b = np.linalg.lstsq(A, y[:, f], rcond=None)[0]; e.append(((A @ b - y[:, f]) ** 2).mean())
    E_.append(e)
ch = np.argmin(E_, 0); print('tempo chosen (0, 6, 12, 24 h, equal):', np.bincount(ch, minlength=5).tolist(), 'values per state', x.shape[1])
def small(own=True):
    def f(s): x, c = changes(s); w = W_[ch] if own else W_[np.zeros(len(ch), int)]; return np.concatenate([x, np.einsum('fk,nkf->nf', w, c), fixed(s)], 1)
    return f
OUT['tempo chosen, values per tau'] = dict(zip(('0', '6', '12', '24', 'equal'), np.bincount(ch, minlength=5).tolist()))
arms = {'33 values': lambda s: np.concatenate([one(s), fixed(s)], 1), 'snapshot 169': Bq, 'curve 165': curve(), 'small curve 66': small(), 'value and last speed 66': small(False)}
for nme, tg, ref in TG:
    Y, g = pick(tg, a24), pick(grp, a24)[TS]; e = {}
    for a, fn in arms.items(): X = pick(fn, a24); f = fit(X, Y); e[a] = ((f(X[TS]) - Y[TS]) ** 2).sum(1)
    R_ = {a: float(np.sqrt(v.mean())) for a, v in e.items()}; OUT['M ' + nme] = {'n': len(g), 'rmse': {a: round(v, 3) for a, v in R_.items()}, 'M1 share of the gain kept, %': round(100 * (R_['33 values'] - R_['small curve 66']) / (R_['33 values'] - R_['curve 165']), 1), 'M2 small vs snapshot': boot(e['small curve 66'], e['snapshot 169'], g), 'M3 own tempo vs last speed': boot(e['small curve 66'], e['value and last speed 66'], g), 'small vs curve 165': boot(e['small curve 66'], e['curve 165'], g)}; show('M ' + nme)
# withdrawing sources
import itertools
SRC = {'pressure and track': ['msl'], 'flow': ['z5'], 'temperature': ['T8', 'T5', 'dT'], 'moisture': ['tc', 'q', 'pr', 'lift'], 'ascent': ['w']}; SN = list(SRC)
def block(s, nme):
    x = fl(s, SRC[nme], [0, 1, 2, 3, 4] if nme.startswith('press') else [0, 1, 2]); P = s.P[1:]
    if nme.startswith('press'): e = np.concatenate([s.R[:, 4:6], s.pvm], 1); x = np.concatenate([x, e, s.R[:, 4:5] ** 2], 1)
    if nme == 'flow': x = np.concatenate([x, s.W], 1)
    return np.concatenate([x] + [x[p] for p in P], 1)
def ladder(B, base, Y, g):
    ev = {}
    for r in range(6):
        for sub in itertools.combinations(range(5), r):
            X = {k: np.concatenate([base[k]] + [B[i][k] for i in sub], 1).astype('f8') for k in base}; f = fit(X, Y); ev[sub] = float(((f(X[TS]) - Y[TS]) ** 2).mean()); del X
    full, none = ev[tuple(range(5))], ev[()]; wo = lambda *o: ev[tuple(i for i in range(5) if i not in o)]; tot = none - full; return ev, tot, [100 * (wo(i) - full) / tot for i in range(5)], [100 * (none - ev[(i,)]) / tot for i in range(5)], {(i, j): 100 * (wo(i, j) - full) / tot for i, j in itertools.combinations(range(5), 2)}
Y = pick(dp(4), a24); B = [pick(lambda s, n_=n_: block(s, n_).astype('f4'), a24) for n_ in SN]; base = pick(lambda s: np.concatenate([s.R[:, 3:4], s.R[:, 3:4] ** 2, ter(s)], 1), a24)
ev, tot, out1, only, pr2 = ladder(B, base, Y, None); ij = max(pr2, key=lambda k: pr2[k] - out1[k[0]] - out1[k[1]])
OUT['X sources, 24 h pressure'] = {'rmse with nothing, with all': [round(ev[()] ** .5, 3), round(ev[(0, 1, 2, 3, 4)] ** .5, 3)], 'lost when withdrawn alone, % of the whole gain': dict(zip(SN, np.round(out1, 1).tolist())), 'gained when alone, %': dict(zip(SN, np.round(only, 1).tolist())), 'X1 sum of single withdrawals / all': round(sum(out1) / 100, 3), 'strongest pair': [SN[ij[0]], SN[ij[1]], round(pr2[ij], 1)], 'all subsets, rmse': {' + '.join(SN[i] for i in k) or 'none': round(v ** .5, 3) for k, v in ev.items()}}; show('X sources, 24 h pressure')
r = np.random.default_rng(3); n_ = {k: len(Y[k]) for k in Y}; Bm = [{k: r.normal(size=(n_[k], 10)) for k in Y} for _ in SN]; Ym = {k: sum(q[k].sum(1, keepdims=True) for q in Bm) + 5 * r.normal(size=(n_[k], 1)) for k in Y}
OUT['X2 five independent inputs, same ratio'] = round(sum(ladder(Bm, base, Ym, None)[2]) / 100, 3); show('X2 five independent inputs, same ratio')
print('done', round(time.time() - t0), 's')
