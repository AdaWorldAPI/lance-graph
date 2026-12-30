"""python e_chain.py: a weak wave (1 %) moved 72 times along real tracks, rounded after every move; error against FP64, own lane and beside the dominant field"""
import pickle; from common import *
from scipy.ndimage import spline_filter as sf
def b16(a): u = np.asarray(a, '<f4').view('<u4').astype('u8'); return (((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16).astype('<u4').view('<f4').astype(float)
f32 = lambda a: a.astype('<f4').astype(float); n = 128; y, x = np.indices((n, n)); k = 2 * np.pi / 16
def shift(f, d): return map_coordinates(sf(f, order=3, mode='grid-wrap'), [y + d[0], x + d[1]], order=3, prefilter=False, mode='grid-wrap')
def lin(f, d): return map_coordinates(f, [y + d[0], x + d[1]], order=1, mode='grid-wrap')
print('error of the weak wave in % of its size after 72 moves (what is lost to resampling alone is in the FP64 column): median (worst) over ten tracks')
weak = .4 * np.cos(k * (x + y)); big = 40 * np.cos(2 * np.pi * x / n) * np.cos(2 * np.pi * y / n)
rows = {}; short = 0
for w in 'AB':
    for _, a in pickle.load(open(f'data/{w}_tracks.pkl', 'rb'))[:5]:
        d = np.resize(np.diff(a[:, 3:5], axis=0), (72, 2)); short += len(a) < 73; end = d.sum(0); want = .4 * np.cos(k * (x + end[1] + y + end[0])); size = np.sqrt((want ** 2).mean())
        for nm, mv in (('linear', lin), ('cubic', shift)):
            res = {}
            for r, rd in (('FP64', lambda v: v), ('FP32', f32), ('BF16', b16)):
                own, sh, bg = rd(weak), rd(weak + big), big
                for s in d: own, sh, bg = rd(mv(own, s)), rd(mv(sh, s)), mv(bg, s)
                res[r] = own, sh - bg
            for r in res: rows.setdefault((nm, r), []).append([np.sqrt(((res[r][i] - res['FP64'][0]) ** 2).mean()) / size for i in (0, 1)] + [np.sqrt(((res[r][0] - want) ** 2).mean()) / size])
        one = b16(shift(b16(weak), end)); two = b16(shift(b16(weak + big), end)) - shift(big, end); ref = shift(weak, end); rows.setdefault(('cubic, read once', 'BF16'), []).append([np.sqrt(((v - ref) ** 2).mean()) / size for v in (one, two)] + [np.sqrt(((one - want) ** 2).mean()) / size])
print(f'  {short} of the ten tracks are shorter than 73 hours; their moves are repeated from the start to reach 72')
for (nm, r), v in rows.items():
    v = 100 * np.array(v); print(f'  {nm:17s} {r}: rounding, own lane {np.median(v[:,0]):8.3f} ({v[:,0].max():8.3f})  shared with a field 100 times as large {np.median(v[:,1]):8.3f} ({v[:,1].max():8.3f})  | total error, own lane {np.median(v[:,2]):6.1f} ({v[:,2].max():6.1f})')
