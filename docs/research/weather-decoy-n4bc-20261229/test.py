"""Plan: EXPECT.md. usage: test.py check | score"""
import sys
MODE = sys.argv[1]; src = open('/home/claude/bundle/nachfuehrung-20261227/n4.py').read(); src = src[:src.index('arms = {')]
for a, b in (("('sealed', 'upper4')", "('last', 'upper5')"), ("'/storm_features_sealed.npz'", "'/storm_features_last.npz'"), ("'se': 'sealed'", "'se': 'last'"), ("'SEALED 2001-03'", "'1997/98 to 1999/2000'")): assert src.count(a) == 1, a; src = src.replace(a, b)
sys.argv = sys.argv[:1]; exec(src); OUT = {}
def show(l): print('==', l, round(time.time() - t0), 's'); print('  ', json.dumps(OUT[l]), flush=True); json.dump(OUT, open(D + f'/decoy_{MODE}.json', 'w'), indent=1)
if MODE == 'check': NAME.clear(); NAME['va'] = '2017-18 (dry run)'
TS = list(NAME)[0]; KS = ('tr', 'va') + ((TS,) if TS != 'va' else ()); SETS = {k: SETS[k] for k in KS}
E5 = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1) / 16 * np.array([1, 2, 2])
for k, s in DS.items():
    s.real = np.zeros((s.n, 11, 5, 3), 'f4')
    for i in range(0, s.n, 20000): s.real[i:i + 20000] = np.asarray(s.cube[i:i + 20000]) @ E5
    s.dec = np.load(D + f'/decoy_{k}.npy', mmap_mode='r')[..., :3].astype('f4'); s.dok = np.isfinite(s.dec).all((1, 2, 3)); s.dok = s.dok & np.all([s.dok[p] | (p < 0) for p in s.P], 0)
SRC = {'pressure rings': ['msl'], 'flow': ['z5', 'u8', 'v8'], 'temperature': ['T8', 'T5'], 'moisture': ['tc', 'q', 'pr', 'lift'], 'ascent': ['w']}
ok = lambda s: a24(s) & s.dok
def blk(nme, which): j = [fi[f] for f in SRC[nme]]; return pick(lambda s: (lambda x: np.concatenate([x[p] for p in s.P], 1))(getattr(s, which)[:, j].reshape(s.n, -1)), ok)
base = pick(lambda s: np.concatenate([s.R[:, 3:4], s.R[:, 3:4] ** 2, ter(s)], 1), ok); Y = pick(dp(4), ok); g = pick(grp, ok)[TS]
def err(*B): X = {k: np.concatenate([base[k]] + [b[k] for b in B], 1).astype('f8') for k in KS}; f = fit(X, Y); return ((f(X[TS]) - Y[TS]) ** 2).sum(1)
q_ = np.unique(g, return_inverse=True)[1]; Kq = np.random.default_rng(1).integers(0, q_.max() + 1, (1000, q_.max() + 1))
def share(a, b, c): # (a-b)/(a-c) in %, interval by storm
    A, B, C = (np.bincount(q_, v) for v in (a, b, c)); r = lambda A, B, C: 100 * (A - B) / (A - C); return [round(float(r(A.sum(), B.sum(), C.sum())), 1)] + [round(float(v), 1) for v in np.quantile(r(A[Kq].sum(1), B[Kq].sum(1), C[Kq].sum(1)), [.025, .975])]
RB = {n: blk(n, 'real') for n in SRC}; e0 = err(); eA = err(*RB.values()); o = {'n': len(g), 'rmse base': round(float(np.sqrt(e0.mean())), 3), 'rmse all five real': round(float(np.sqrt(eA.mean())), 3)}; DB = {}
for n in SRC: DB[n] = blk(n, 'dec'); er, ed, eb = err(RB[n]), err(DB[n]), err(DB[n], RB[n]); o[n] = {'real alone, % of all five': share(e0, er, eA), 'decoy alone, % of all five': share(e0, ed, eA), 'decoy / real, %': share(e0, ed, er), 'real on top of decoy, % of real gain': [round(float(100 * (ed.sum() - eb.sum()) / (e0.sum() - er.sum())), 1)]}
o['all five decoys, % of all five real'] = share(e0, err(*DB.values()), eA); OUT['D decoy'] = o; show('D decoy'); del RB, DB
for s in DS.values(): del s.real, s.dec
# N4b, N4c
C165 = curve(); chg = lambda s: (lambda x: x - x[s.P[1]])(one(s))
S1 = cat(Bq, tend); S2 = lambda s: np.concatenate([s.R[:, 3:6], s.W, fl(s, ['msl'], [0, 1, 2, 3, 4]), fl(s, [k for k in DYN if k not in ('T5', 'dT')], [0, 1, 2]), chg(s), fixed(s)], 1)
d = DS['old']; print('values that change: ', [f(d).shape[1] - fixed(d).shape[1] for f in (C165, S1, S2)])
def contest(label, arms, okk):
    for nme, tg, ref in TG:
        Yk, gg = pick(tg, okk), pick(grp, okk)[TS]; e = {}
        for a, fn in arms.items(): X = pick(fn, okk); f = fit(X, Yk); e[a] = ((f(X[TS]) - Yk[TS]) ** 2).sum(1); del X
        r = ((pick(ref, okk)[TS] - Yk[TS]) ** 2).sum(1); OUT[f'{label} {nme}'] = {'n': len(gg), 'rmse': {**{a: round(float(np.sqrt(v.mean())), 3) for a, v in e.items()}, 'no change': round(float(np.sqrt(r.mean())), 3)}, 'curve vs S1': boot(e['curve'], e['S1'], gg), 'curve vs S2': boot(e['curve'], e['S2'], gg)}; show(f'{label} {nme}')
contest('N4b', {'curve': C165, 'S1': S1, 'S2': S2}, a24)
c = [''.join(x['source']) for x in json.load(open('/home/claude/results/notebook.ipynb'))['cells'] if x['cell_type'] == 'code']; c = [x for x in c if "'core of another low':'bsitgx'" in x and 'nb_=json' not in x and 'src=[' not in x][-1]; h = c[:c.index("def boot(a,b,g)")]
a_ = "('new','/storm_features_new.npz',None,'/psi_new.npy',('new',),U2)"; assert h.count(a_) == 1; h = h.replace(a_, "('new','/storm_features_last.npz',None,'/psi_last.npy',('last',),'/home/claude/data/upper5')").replace("dtype='U3'", "dtype='U5'"); G = {}; exec(h, G)
for k, m in (('old', 'old'), ('last', 'new')): w = G['DAT'][m]; s = DS[k]; s.flow = np.concatenate([w['CR'][:, 0].reshape(s.n, -1), w['CR'][:, 1].reshape(s.n, -1), w['TK'][:, 0], w['TK'][:, 1]], 1); s.hasf = w['setid'] != '  '
fw = lambda s: s.flow; contest('N4c', {'curve': cat(C165, fw), 'S1': cat(S1, fw), 'S2': cat(S2, fw)}, lambda s: a24(s) & s.hasf & np.isfinite(s.flow).all(1)); print('done', round(time.time() - t0), 's')
