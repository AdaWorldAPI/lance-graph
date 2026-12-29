"""Lows, rings, flow model and other-year decoys for winters 1997/98 to 1999/2000. No target is evaluated."""
import json, sys, time, hashlib, subprocess, numpy as np
D = '/home/claude/results/resident-weather'; U5 = '/home/claude/data/upper5'; N = '/home/claude/bundle/nachfuehrung-20261227/'; sys.path.insert(0, D); t0 = time.time()
s = open(N + 'seal.py').read()
for a, b in (('/home/claude/data/upper4', U5), ('storm_features_sealed', 'storm_features_last'), (N + 'sealed_lows.csv', '/home/claude/bundle/weather-decoy-n4bc-20261229/last_lows.csv')): assert a in s, a; s = s.replace(a, b)
exec(s, {}); print('lows', round(time.time() - t0), 's', flush=True)
c = open(N + 'cubes.py').read(); c = c.replace("'sealed': '/home/claude/data/upper4'}", "'sealed': '/home/claude/data/upper4', 'last': '" + U5 + "'}").replace("'sealed': '/storm_features_sealed.npz'}", "'sealed': '/storm_features_sealed.npz', 'last': '/storm_features_last.npz'}"); assert c.count("'last'") == 2
sys.argv = ['cubes.py', 'last']; exec(c, {'__name__': 'x'}); print('rings', round(time.time() - t0), 's', flush=True)
import core
nm = json.load(open(U5 + '/names.json')); ix = {(n, l): i for i, (n, l, _) in enumerate(nm)}; A = np.load(U5 + '/a.npy', mmap_mode='r'); t = np.load(U5 + '/t.npy'); lat = np.load(U5 + '/lat.npy'); oro = np.load(U5 + '/orog.npy'); lsm = np.load(U5 + '/lsm.npy')
K = json.load(open(D + '/core_constants.json')); C = core.Core(K['R1'], K['R2'], oro, lsm, lat, tauE=K['tauE'], tauH=K['tauH']); C.F = np.load(D + '/core_forcing.npy'); ps = np.zeros((len(t), 3, 43, 43), 'c8')
for i in range(0, len(t), 100): f = lambda n: np.stack([np.asarray(A[ix[n, l], i:i + 100]) for l in (300, 500, 850)], 1); ps[i:i + 100] = C.psi_obs(f('u_component_of_wind'), f('v_component_of_wind'))
np.save(D + '/psi_last.npy', ps); print('flow observed', round(time.time() - t0), 's', flush=True)
# other-year decoys: same place, same calendar day and hour, next winter of the same set
src = c[:c.index('raw = [')]; src2 = c[c.index('raw = ['):c.index('rng = np.random')]
for key, u in (('old', 'upper'), ('last', 'upper5')):
    g = {}; sys.argv = ['x', key]; exec(src + src2, g); R = g['R']; tt = np.load(f'/home/claude/data/{u}/t.npy'); w = 1970 + (tt.astype('datetime64[M]').astype(int) + 2) // 12; cal = np.array([str(x)[5:13] for x in tt]); cal = np.where(np.char.startswith(cal, '02-29'), np.char.replace(cal, '02-29', '02-28'), cal)
    pos = {(int(a), b): i for i, (a, b) in enumerate(zip(w, cal))}; ws = sorted(set(w.tolist())); nx = {a: ws[(i + 1) % len(ws)] for i, a in enumerate(ws)}; oth = np.array([pos.get((nx[int(a)], b), -1) for a, b in zip(w, cal)]); assert (oth >= 0).mean() > .99, (oth >= 0).mean()
    ti = R[:, 1].astype(int); hs = R[:, 0].astype(int); Q = np.lib.format.open_memmap(D + f'/decoy_{key}.npy', 'w+', 'f4', (len(R), 11, 5, 5)); th = g['th']; E = np.stack([np.ones(16), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)], 1) / 16 * np.array([1, 2, 2, 2, 2])
    o = np.argsort(ti, kind='stable'); T, st = np.unique(ti[o], return_index=True)
    for t_, I in zip(T, np.split(o, st[1:])):
        if oth[t_] < 0: Q[I] = np.nan; continue
        for h in (0, 1):
            L = I[hs[I] == h]
            if len(L): Q[L] = g['samp'](g['fields'](oth[t_], h)[0], R[L, 2], R[L, 3]) @ E
    Q.flush(); print('decoy', key, len(R), 'without partner', round(float((oth < 0).mean()), 4), round(time.time() - t0), 's', flush=True)
print('ready', round(time.time() - t0), 's')
