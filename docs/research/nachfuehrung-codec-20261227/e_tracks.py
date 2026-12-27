"""python e_tracks.py: inventory of the lows of both windows; saves the long tracks"""
import pickle; from common import *
for w in 'AB':
    p, long_, al, f = lows(w); la0 = lats(w)[0]
    n = np.array([len(a) for a in al]); print(w, f, 'tracks >= 6 h', (n >= 6).sum(), '>= 24 h', (n >= 24).sum(), '>= 48 h', len(long_))
    depth, step = [], []
    for a in long_:
        sp = [spline(p[int(t)]) for t in a[::12, 0]]
        depth.append(np.mean([rings(s, la0, x[3], x[4], [5.]).mean() - x[5] for s, x in zip(sp, a[::12])]))
        step.append(np.median(dist(la0 - .25*a[:-6, 3], .25*a[:-6, 4], la0 - .25*a[6:, 3], .25*a[6:, 4])) * 111.2)
    order = np.argsort(depth)[::-1]
    print('  depth against the 5 degree ring, hPa:', np.round(np.array(depth)[order], 1)); print('  median move in 6 h, km:', np.round(np.array(step)[order]).astype(int))
    pickle.dump([(depth[k], long_[k]) for k in order], open(f'data/{w}_tracks.pkl', 'wb'))
