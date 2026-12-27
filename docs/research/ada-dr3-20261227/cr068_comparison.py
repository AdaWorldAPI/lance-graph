#!/usr/bin/env python3
"""CR-068 and XLOG shift-grid comparison. Run as python cr068_comparison.py.
Requires NumPy and SciPy. Synthetic only, no model files.

CR-068 describes s,c in 0..255, GELU x*Phi(x/32). Its step convention
is inferred from the numbers. XLOG laws.py uses shifts -60..316, x>=0
and a tanh surrogate for GELU. Positive constant scaling cancels under
normalization by each matrix's own maximum absolute value.

We scan all SVD truncations. These are sufficient ranks for this procedure
and tolerance. They are not minima over every possible basis and reader.
"""
import numpy as np
from scipy.special import ndtr


def ranks(y, tolerances):
    err = np.array(y, dtype=np.float64, copy=True)
    u, s, v = np.linalg.svd(err, full_matrices=False)
    found = [None] * len(tolerances)
    for k, sigma in enumerate(s, 1):
        err -= sigma * np.outer(u[:, k-1], v[k-1])
        peak = np.max(np.abs(err))
        for i, tol in enumerate(tolerances):
            if found[i] is None and peak <= tol:
                found[i] = k
        if None not in found:
            return tuple(found)
    raise RuntimeError("full SVD failed to reach requested accuracy")


for lo, hi in [(0, 255), (-60, 316)]:
    x = np.arange(256.)[None, :] - np.arange(lo, hi+1.)[:, None]
    rows = {
        "ReLU": np.maximum(x, 0),
        "PReLU, slope .1": np.maximum(x, .1*x),
        "tanh(x/32)": np.tanh(x/32),
        "tanh(x/8)": np.tanh(x/8),
        "GELU, normal CDF": x * ndtr(x/32),
        "GELU, XLOG surrogate": .5*x*(1+np.tanh(.7978846*x/32)),
        "step, x > 0": x > 0,
        "step, x >= 0": x >= 0,
    }
    print("grid",lo,hi,"  ranks at 0.1% and 1% of matrix peak")
    for name,y in rows.items():
        peak = np.max(np.abs(y))
        result = ranks(y, [.001*peak,.01*peak])
        print(f"{name:25s} {result}")
    fixed = ranks(rows["ReLU"], [.255,.315])
    print("ReLU at absolute tolerance .255 and .315",fixed)
    assert fixed == ((114,97) if lo == 0 else (115,98))
