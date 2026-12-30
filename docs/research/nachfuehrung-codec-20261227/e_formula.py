"""python e_formula.py: XLOG's formula (EXO-653, 6612ac84): a slope g also moves the minimum by g/k, so wavenumber 1 = g (r - f'(r)/k). One vector per hour for every model"""
import pickle; from common import *
RH = np.arange(.25, 8.3, .25)                                             # rings every quarter degree
def models(sp, la0, i, j, kk):
    c = modes(rings(sp, la0, i, j, RH)); f = c[:, 0].real; f0 = map_coordinates(sp, [[i], [j + PAD]], order=3, prefilter=False, mode='nearest')[0]
    df = np.gradient(np.r_[f0, f], .25)[1:]; n = int(round(kk / .25)) - 1; k = 2 * (f[n] - f0) / kk ** 2; return c[:, 1], RH, df, k
def share(a, shapes):                                                     # one complex number per hour
    r = [((x * s).sum() / (s ** 2).sum()) for x, s in zip(a, shapes)]; return 1 - sum((abs(x - q * s) ** 2).sum() for x, q, s in zip(a, r, shapes)) / sum((abs(x) ** 2).sum() for x in a), np.array(r)
la0 = 80.; la = la0 - .25 * np.arange(241); lo = .25 * np.arange(1440)     # control: round lows on a slope, minimum found on the grid
def made(g, rad, amp=20.):
    d = dist(50., 150., la[:, None], lo[None]); f = -amp * np.exp(-(d / rad) ** 2 / 2) + g * (lo - 150) * np.cos(np.radians(50)) * (abs(lo - 150) < 30); i, j = np.unravel_index((f + (d > 4) * 99).argmin(), f.shape)
    e = [np.clip((u - w) / 2 / (u - 2*v + w), -.5, .5) for u, v, w in ((f[i-1, j], f[i, j], f[i+1, j]), (f[i, j-1], f[i, j], f[i, j+1]))]; return spline(f), i + e[0], j + e[1]
sel = [('0.25..1', RH <= 1), ('1..3', (RH >= 1) & (RH <= 3)), ('3..8', RH >= 3)]
def table(name, S):
    for kk in (.5, 1.):
        A = [models(*s, kk) for s in S]; A = [m for m in A if m[3] > 0]; out = []
        for lab, q in sel:
            a = [m[0][q] for m in A]; out.append((lab, share(a, [m[1][q] for m in A])[0], share(a, [(m[1] - m[2] / m[3])[q] for m in A])[0], share(a, [m[2][q] for m in A])[0]))
        print(f'  {name}, curvature from {kk} degree, {len(A)} hours: ' + ' | '.join('%s: slope %.2f formula %.2f displacement %.2f' % o for o in out))
print('share of wavenumber 1 explained by one vector per hour'); print('control, made-up round lows with a slope')
S = [made(g, r) for g in (.2, .5, 1.) for r in (3., 4., 5.)]; table('made up', [(s, la0, i, j) for s, i, j in S])
for w in 'AB':
    p = load(w, 'mslp') / 100; la0 = lats(w)[0]; T = pickle.load(open(f'data/{w}_tracks.pkl', 'rb')); SP = {}
    for nm, sub in (('deep', T[:5]), ('all', T)):
        S = []
        for _, a in sub:
            for r in a[::3]:
                t = int(r[0]); SP.setdefault(t, spline(p[t])); S.append((SP[t], la0, r[3], r[4]))
        table(f'{w} {nm}', S)
