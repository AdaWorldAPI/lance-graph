"""python amx_data.py: 64 x 256 cells around each strong low, 4 variables x 4 hours as signed bytes with one scale per variable"""
import pickle; from common import *
with open('data/amx.bin', 'wb') as f:
    for w in 'AB':
        V = [load(w, v) for v in ('mslp', 'u10', 'v10', 'tcwv')]; T = pickle.load(open(f'data/{w}_tracks.pkl', 'rb'))
        for _, a in T[:5]:
            for r in a[0:len(a)-3:6]:
                i0 = int(np.clip(round(r[3]) - 32, 0, 241-64)); J = (np.arange(256) + int(round(r[4])) - 100) % 1440; t = int(r[0]); out = []
                for v in V:
                    q = v[t:t+4, i0:i0+64][:, :, J]; mid = (q.max() + q.min()) / 2; out.append(np.round((q - mid) / (q.max() - mid) * 127).astype('i1'))
                f.write(np.float32(lats(w)[0] - .25 * i0).tobytes()); f.write(np.concatenate(out).tobytes())
