"""Closure checks: which per-value statistics survive a change of frame without the population.
Run: python3 closure.py (numpy only)."""
import numpy as np
r = np.random.default_rng(1); X = r.integers(0, 200, (500, 60)); C = r.integers(-40, 41, 500)
# 1 power sums: shift is a fixed triangular matrix (integers, exact)
S = np.stack([(X**k).sum(1) for k in range(4)], 1); Y = X + C[:, None]; c = C
P = np.stack([S[:, 0], S[:, 1] + c*S[:, 0], S[:, 2] + 2*c*S[:, 1] + c*c*S[:, 0], S[:, 3] + 3*c*S[:, 2] + 3*c*c*S[:, 1] + c**3*S[:, 0]], 1)
print("power sums 0..3 after a shift, wrong:", int((P != np.stack([(Y**k).sum(1) for k in range(4)], 1)).sum()))
# 2 softmax mass 2^x: shift by an integer = exponent addition, in BF16 bits, for EVERY normal value (no M >= 128 needed)
def bf(x): b = np.asarray(x, 'f4').view('u4').astype('u8'); return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype('u2')
def fb(h): return (h.astype('u4') << 16).view('f4')
w = np.arange(65536).astype('u2'); e = (w >> 7) & 255; bad = n = 0
for k in range(1, 8):
    ok = (e > 0) & (e + k < 255); n += ok.sum(); bad += (fb((w[ok] + (k << 7)).astype('u2')) != fb(w[ok]) * 2.0**k).sum()
print("BF16 word + (k << 7) = value x 2^k:", int(n), "cases, wrong:", int(bad))
# 3 angle codes: harmonics turn by a phase; index addition is exact modulo 256
H = r.integers(0, 256, (500, 60)); a = r.integers(0, 256, 500); z = np.exp(2j*np.pi*H/256)
print("harmonics 1..3 after a turn, largest error:", max(np.abs((np.exp(2j*np.pi*m*((H + a[:, None]) % 256)/256)).sum(1) - np.exp(2j*np.pi*m*a/256)*(z**m).sum(1)).max() for m in (1, 2, 3)))
# 4 ReLU sums at one threshold do NOT determine another; the full threshold table does, by a change of address
def T2(x): n = np.bincount(x + 100, minlength=512)[::-1]; return np.cumsum(np.cumsum(n))[::-1]
bad = sum(int((T2(Y[i])[100+max(C[i], 0):400] != T2(X[i])[100+max(C[i], 0)-C[i]:400-C[i]]).sum()) for i in range(500))
print("threshold table after a shift read at a shifted address, wrong:", bad)
p, q = np.array([10, 30]), np.array([20, 20]); f = lambda x, b: np.maximum(x - b, 0).sum()
print("same count, sum and ReLU at 5:", (f(p, 5), f(q, 5)), "but ReLU at 25:", (f(p, 25), f(q, 25)))
# 5 equal moments 0..3, different ReLU: moments never replace a kink
p, q = np.array([0, 4, 5]), np.array([1, 2, 6]); print("equal power sums 0..2:", [(int((p**k).sum()), int((q**k).sum())) for k in range(3)], "ReLU at 4:", (f(p, 4), f(q, 4)))
