"""python e_slope.py: looked at AFTER N3 failed (not frozen). What is the wavenumber 1 part of a tracked low?"""
import pickle; from common import *
for w in 'AB':
    p = load(w, 'mslp') / 100; la0 = lats(w)[0]; T = pickle.load(open(f'data/{w}_tracks.pkl', 'rb')); SP = [spline(q) for q in p]; o = []; follow = 0
    for depth, a in T:
        rho = np.arange(.5, 10.6, .5); g = np.array([rings(SP[int(r[0])], la0, r[3], r[4], rho) for r in a]); c = modes(g)[:, 1::2]; c0 = modes(g)[:, :, 0].real
        a1 = c[:, :, 1]; df = c0[:, 2::2] - c0[:, :-2:2]; a1 = a1[:, :9]; df = df[:, :9]; r9 = np.broadcast_to(R[:9], a1.shape)
        def ex(sh, n, wt):                             # wt: power of the ring weight, 0 or -1 (relative to radius)
            u = r9[:, :n] ** wt; k = (a1[:, :n] * sh[:, :n] * u**2).sum(1) / (sh[:, :n] ** 2 * u**2).sum(1); return 1 - (abs((a1[:, :n] - k[:, None] * sh[:, :n]) * u) ** 2).sum() / (abs(a1[:, :n] * u) ** 2).sum()
        # tied: background slope s plus the shift it causes, a pressure minimum has no slope: a1 = s (r - f'(r) / f''(0))
        cur = df[:, :1]; tied = r9 - df / np.where(abs(cur) < 1e-3, 1e-3, cur)
        fx = [np.sqrt(((rings(SP[int(b[0])], la0, x[3], x[4]) - rings(SP[int(x[0])], la0, x[3], x[4])) ** 2).mean()) for x, b in zip(a[:-1], a[1:])]
        mv = np.sqrt((np.diff(g[:, 1::2], axis=0) ** 2).mean((1, 2))); follow += np.mean(mv ** 2) < np.mean(np.square(fx))
        o.append([ex(df, 9, 0), ex(r9, 9, 0), ex(tied, 9, 0), ex(df, 4, -1), ex(r9, 4, -1), ex(tied, 4, -1)])
    print(w, 'share explained by one vector, median over tracks. rings 1..9: displacement %.2f slope %.2f slope with the shift it causes %.2f | rings 1..4, each ring equal: %.2f %.2f %.2f' % tuple(np.median(o, 0)), '| following is quieter in', follow, 'of', len(T))
