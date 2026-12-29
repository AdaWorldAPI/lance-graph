"""48 h runs of the unchanged flow model for the new winters. No target is evaluated."""
import json, sys, numpy as np
D = '/home/claude/results/resident-weather'; U = '/home/claude/data/upper5'; sys.path.insert(0, D); import core
t = np.load(U + '/t.npy'); K = json.load(open(D + '/core_constants.json')); C = core.Core(K['R1'], K['R2'], np.load(U + '/orog.npy'), np.load(U + '/lsm.npy'), np.load(U + '/lat.npy'), tauE=K['tauE'], tauH=K['tauH']); C.F = np.load(D + '/core_forcing.npy'); ps = np.load(D + '/psi_last.npy')
h = t.astype('datetime64[h]').astype(int); i = np.arange(2, len(t) - 8); I = i[(h[i] - h[i - 2] == 12) & (h[i + 8] - h[i] == 48)]; out = np.zeros((len(I), 3, 3, 43, 43), 'c8')
for a in range(0, len(I), 40):
    o = C.run(ps[I[a:a + 40]], 48, (12, 24, 48), 1800.)
    for j, k in enumerate((12, 24, 48)): out[a:a + 40, j] = o[k]
np.savez(D + '/core_last.npz', I=I, P=out); print('flow runs', len(I))
