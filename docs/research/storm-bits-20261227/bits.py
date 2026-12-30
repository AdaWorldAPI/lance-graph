"""python bits.py DATA_DIR: bits x265 needs for the true wind when it is given each prediction (see EXPECT.md)"""
import sys, subprocess, json, os, tempfile, hashlib, numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
Z = dict(np.load(sys.argv[1] + '/pred.npz')); Z['O'] = 0 * Z['A']; T, blk, M = Z['truth'], Z['block'], Z['disc']; STEP = .1; WIDE = 32
NAMES = ['O', 'N', 'A', 'B', 'C', 'D', "D'", 'G', 'S+D']; B = np.unique(blk); n = {b: (blk == b).sum() * T[0].size for b in B}
q = lambda v: np.round(v / STEP).astype(int)
def mosaic(v):                                        # low x 2 x 137 integers -> one picture, 0 outside the disc
    t = np.zeros((2 * len(v), 16, 16), int); t[:, :13, :13][:, M] = v.reshape(-1, M.sum()); h = -(-len(t) // WIDE)
    t = np.concatenate([t, np.zeros((h * WIDE - len(t), 16, 16), int)]); return t.reshape(h, WIDE, 16, 16).swapaxes(1, 2).reshape(16 * h, -1) + 2048
def unmosaic(p, k): h = p.shape[0] // 16; return (p.reshape(h, 16, WIDE, 16).swapaxes(1, 2).reshape(-1, 16, 16)[:2 * k, :13, :13][:, M] - 2048).reshape(k, 2, -1)
def x265(pics, par):                                  # sizes of the coded pictures in bits, and the decoded pictures
    a = np.stack(pics); assert a.min() >= 0 and a.max() < 4096; s = f'{a.shape[2]}x{a.shape[1]}'; fd, f = tempfile.mkstemp('.hevc'); os.close(fd)
    try:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray12le', '-s', s, '-r', '24', '-i', '-', '-c:v', 'libx265', '-preset', 'slow', '-x265-params', par + ':bframes=0:scenecut=0:info=0:log-level=none:pools=1:frame-threads=1', f], input=a.astype('<u2').tobytes(), check=True)
        z = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'packet=size', '-of', 'csv=p=0', f], stdout=subprocess.PIPE, check=True).stdout.split()
        d = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-f', 'rawvideo', '-pix_fmt', 'gray12le', '-'], stdout=subprocess.PIPE, check=True).stdout, '<u2').reshape(a.shape)
    finally: os.remove(f)
    return [8 * int(x.strip(b',')) for x in z], d.astype(int)
QP = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
def job(a):
    kind, m, b = a; k = blk == b; t, p = T[k], Z[m][k]
    if kind == 'lossless': pics = [mosaic(q(p)), mosaic(q(t))]; z, d = x265(pics, 'lossless=1'); assert len(z) == 2 and (d == np.stack(pics)).all(); return [*a[:2], int(b), z[1]]
    if kind == 'intra': pics = [mosaic(q(t) - q(p))]; z, d = x265(pics, 'lossless=1'); assert (d[0] == pics[0]).all(); return [*a[:2], int(b), z[0]]
    r = t - p; o = []
    for v in QP: z, d = x265([mosaic(q(r))], f'qp={v}:aq-mode=0'); o.append([z[0], float(((unmosaic(d[0], k.sum()) * STEP - r) ** 2).sum())])
    return [*a[:2], int(b), o]
F = sys.argv[1] + '/bits.json'                        # finished jobs are kept, for the same input and the same code of the coding part only
KEY = hashlib.sha256(open(sys.argv[1] + '/pred.npz', 'rb').read() + open(__file__, 'rb').read().split(b'F = sys.argv')[0]).hexdigest()
R = json.load(open(F)) if os.path.exists(F) else {}; R = R['jobs'] if isinstance(R, dict) and R.get('key') == KEY else []; have = {tuple(r[:3]) for r in R}
def keep():
    with open(F + '.new', 'w') as f: json.dump({'key': KEY, 'jobs': R}, f)
    os.replace(F + '.new', F)
with ThreadPoolExecutor(4) as ex:
    for f in as_completed([ex.submit(job, (k, m, b)) for k in ('lossless', 'intra', 'lossy') for m in NAMES for b in B if (k, m, b) not in have]): R.append(f.result()); keep()
G = {(k, m, b): v for k, m, b, v in R}; rng = np.random.default_rng(5); S = [B] + [rng.choice(B, len(B)) for _ in range(1000)]; N = np.array([sum(n[b] for b in s) for s in S])
tot = lambda k, m: np.array([sum(G[k, m, b] for b in s) for s in S]) / N
def at(m, e):                                         # bits per value at an error of e m/s, straight line in log error between quality steps
    o = []
    for s, c in zip(S, N): a = np.array([G['lossy', m, b] for b in s]).sum(0) / c; o.append(np.interp(np.log(e), np.log(np.sqrt(a[:, 1])), a[:, 0]))
    return np.array(o)
V = {'lossless, prediction as reference picture': lambda m: tot('lossless', m), 'lossless, difference coded alone': lambda m: tot('intra', m), **{f'difference, error {e} m/s': (lambda m, e=e: at(m, e)) for e in (.5, 1, 2)}}
E = {m: np.array([sum(((Z[m] - T)[blk == b] ** 2).sum() for b in s) for s in S]) / N for m in NAMES}
P = [('N', 'O'), ('A', 'O'), ('A', 'N'), ('B', 'A'), ('C', 'B'), ('D', 'C'), ("D'", 'C'), ('G', 'A'), ('D', 'G'), ('S+D', 'A')]
def ideal(m):                                         # no x265: a normal distribution of the difference with all its correlations, learned on the other blocks
    r = (T - Z[m]).reshape(len(T), -1); o = {}
    for b in B: u, v = r[blk != b], r[blk == b]; c = np.cov(u.T) + .02 * np.eye(u.shape[1]); w = v - u.mean(0); o[b] = (.5 * (w @ np.linalg.inv(c) * w).sum() + len(v) * .5 * (np.linalg.slogdet(c)[1] + len(c) * np.log(2 * np.pi))) / np.log(2) - v.size * np.log2(STEP)
    return np.array([sum(o[b] for b in s) for s in S]) / N
V['no codec: correlated normal distribution'] = ideal
a = np.array([G['lossy', 'A', b] for b in B]).sum(0) / N[0]; print('quality steps for A, error in m/s:', np.round(np.sqrt(a[:, 1]), 2))
C = {k: {m: f(m) for m in NAMES} for k, f in V.items()}
print('bits per value'); print(' ' * 44 + ''.join(f'{m:>8}' for m in NAMES)); print(f'{"error of the prediction, m/s":44s}' + ''.join(f'{np.sqrt(E[m][0]):8.3f}' for m in NAMES))
for k in V: print(f'{k:44s}' + ''.join(f'{C[k][m][0]:8.3f}' for m in NAMES))
print('bits saved per value (95 % range over 5-day blocks), and share of the bits')
for x, y in P:
    print(f'  {x} against {y}: rule of thumb {np.log2(E[y][0] / E[x][0]) / 2:.3f}')
    for k in V: d = C[k][y] - C[k][x]; print(f'      {k:44s}{d[0]:+.3f} ({np.quantile(d[1:], .025):+.3f} to {np.quantile(d[1:], .975):+.3f})  {100 * d[0] / C[k][y][0]:+.1f} %')
