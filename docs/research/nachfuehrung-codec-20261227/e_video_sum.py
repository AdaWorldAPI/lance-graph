"""python e_video_sum.py < video.json: tables of N6 and N7"""
import json, sys; import numpy as np
D = [json.loads(l) for l in sys.stdin if l[0] == '[']
for W in 'AB':
    X = sorted([d for d in D if d[0] == W], key=lambda d: -d[1][0]); x = np.array([d[1] for d in X]); N7 = {}
    for d in X:
        for b, m, k, n, v in d[2]: N7.setdefault((b, m, k, n), []).append(v)
    print(f'N6 {W}: bytes per frame, 96 x 96 cells, 0.04 hPa, lossless (the following window decoded and compared)\n   depth   fixed  following  following to the fraction of a cell | fixed scrambled  following scrambled  following, frames turned')
    for r in x: print('   %5.1f %7.0f %7.0f %7.0f | %7.0f %7.0f %7.0f' % tuple(r))
    s = x[:, 1:].sum(0); print('   together, against the fixed window: ' + ' '.join(f'{v:+.1f} %' for v in 100 * (s / s[0] - 1)), f'| following scrambled against following {100*(s[4]/s[1]-1):+.1f} %')
    print(f'N7 {W}: wave of 0.3 hPa on 2..6 degrees at 1/10 (frozen), 1/40 and 1/100 (added later) of the lossless bits. kept share | share left when off | rms error of the wave reading / size | rms error of the field, hPa | bits / lossless')
    print('   one quality number per size; crf 51 is the limit, so the sizes of the two arms differ where the budget is not reached. last column: bits of x265 + modes / bits of x265, * = more than 2 % apart for the mean or for any low, no comparison at equal bits')
    for k, v in N7.items(): r = np.mean(v, 0)[4] / np.mean(N7[k[:3] + ('x265',)], 0)[4]; print('   1/%-3d m=%d %-7s %-13s' % k, ' %6.2f %6.2f %6.2f %7.3f %6.3f' % tuple(np.mean(v, 0)), f' {r:5.2f}' + ('*' if max(abs(r - 1), *abs(np.array(v)[:, 4] / np.array(N7[k[:3] + ('x265',)])[:, 4] - 1)) > .02 else ' '), ' kept per low:', np.round(np.array(v)[:, 0], 2), *([' bits against x265 per low:', np.round(np.array(v)[:, 4] / np.array(N7[k[:3] + ('x265',)])[:, 4], 2)] if 'modes' in k[3] else []))
