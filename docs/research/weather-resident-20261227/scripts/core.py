"""Three-level quasi-geostrophic core on the sphere (300, 500, 850 hPa), spectral T42, many starts at once.
Air rotation (potential vorticity) is carried by the flow; the flow is recovered from it globally after every step."""
import numpy as np
a = 6.371e6; OM = 7.2921e-5; T = 42; F0 = 2 * OM * np.sin(np.deg2rad(45))


def legendre(mu, T):
    """Orthonormal P_l^m(mu) for int P^2 dmu = 1, and H = (1-mu^2) dP/dmu. Shapes (m, l, lat)."""
    n = T + 2; P = np.zeros((T + 1, n, len(mu))); s = np.sqrt(1 - mu**2)
    for m in range(T + 1):
        P[m, m] = np.sqrt(.5) if m == 0 else P[m - 1, m - 1] * s * np.sqrt((2 * m + 1) / (2 * m))
        if m + 1 < n: P[m, m + 1] = np.sqrt(2 * m + 3) * mu * P[m, m]
        for l in range(m + 2, n):
            c = np.sqrt((4 * l * l - 1) / (l * l - m * m)); d = np.sqrt(((l - 1)**2 - m * m) / (4 * (l - 1)**2 - 1))
            P[m, l] = c * (mu * P[m, l - 1] - d * P[m, l - 2])
    H = np.zeros_like(P); m = np.arange(T + 1)
    for l in range(n):
        e = np.sqrt(np.maximum(((l + 1)**2 - m**2) / (4 * (l + 1)**2 - 1), 0)); g = np.sqrt(np.maximum((l**2 - m**2) / max(4 * l**2 - 1, 1), 0)) if l else 0 * m
        nx = P[:, l + 1] if l + 1 < n else 0
        H[:, l] = -l * e[:, None] * nx + ((l + 1) * g[:, None] * P[:, l - 1] if l else 0)
    return P[:, :T + 1], H[:, :T + 1]


class Core:
    def __init__(s, R1, R2, oro, lsm, lat, H0=9000., tauE=3., tauH=1.0):
        s.mu, s.w = np.polynomial.legendre.leggauss(64); s.nlon = 128
        P, H = legendre(s.mu, T); tri = np.tril(np.ones((T + 1, T + 1))).T[:, :, None]  # l >= m
        s.P = (P * tri).astype('f4'); s.H = (H * tri).astype('f4'); s.Pw = (s.P * s.w).astype('f4'); s.m = np.arange(T + 1)
        l = np.arange(T + 1); s.lap = -(l * (l + 1)) / a**2
        k1, k2 = 1 / R1**2, 1 / R2**2; s.S = np.array([[-k1, k1, 0], [k1, -k1 - k2, k2], [0, k2, -k2]])
        M = np.stack([s.S + np.eye(3) * z for z in s.lap]); M[0] = np.eye(3); s.inv = np.linalg.inv(M).astype('f4'); s.inv[0] = 0; s.fwd = M.astype('f4'); s.fwd[0] = 0
        # observation grid (regular latitude with poles): quadrature weights in mu
        phi = np.deg2rad(lat); n = len(lat) - 1; th = np.arange(n + 1) * np.pi / n; w = np.zeros(n + 1); k = np.arange(1, n // 2 + 1)
        for j in range(n + 1): w[j] = (1 if j in (0, n) else 2) / n * (1 - np.sum(np.where(k == n // 2, 1, 2) / (4 * k * k - 1) * np.cos(2 * k * th[j])))
        s.ow = w; Po, Ho = legendre(np.sin(phi), T); c = np.cos(phi); ic = np.where(c > 1e-6, 1 / np.maximum(c, 1e-6), 0)
        s.oP = (Po * tri); s.oPv = (Po * tri * w * ic).astype('f4'); s.oHu = (Ho * tri * w * ic).astype('f4')
        o = s.ana_obs(np.maximum(oro, 0)[None])[0] ; s.hs = s.grid(s.filt(o)[None])[0]; ls = s.grid(s.filt(s.ana_obs(lsm[None])[0])[None])[0]
        s.qh = s.anal(F0 * s.hs[None] / H0)[0]; s.fg = (2 * OM * s.mu).astype('f4')
        s.kE = ((1 + .5 * np.clip(ls, 0, 1) + .5 * np.clip(s.hs / 1000, 0, 2)) / (tauE * 86400)).astype('f4')
        s.nu = ((l * (l + 1) / (T * (T + 1)))**4 / (tauH * 86400)).astype('f4'); s.F = 0
        s.icos2 = (1 / (a**2 * (1 - s.mu**2))).astype('f4'); s.im = (1j * s.m).astype('c8')

    def filt(s, c): l = np.arange(T + 1); return c * np.exp(-(l * (l + 1) / (T * (T + 1)))**2 * .7)
    # coefficient layout (..., m, l); grid (..., lat, lon)
    def _syn(s, c, B):
        f = np.matmul(np.moveaxis(c, -2, 0).reshape(T + 1, -1, T + 1), B)                     # (m, batch, lat)
        f = np.moveaxis(f, 0, -1).reshape(*c.shape[:-2], len(s.mu), T + 1); return np.fft.irfft(f, s.nlon, norm='forward').astype('f4')
    def grid(s, c): return s._syn(c.astype('c8'), s.P)
    def dlat(s, c): return s._syn(c.astype('c8'), s.H)     # cos(phi) d/dphi
    def dlon(s, c): return s._syn((c * s.im[:, None]).astype('c8'), s.P)
    def anal(s, g):
        f = np.fft.rfft(g, norm='forward')[..., :T + 1].astype('c8'); sh = f.shape
        f = np.moveaxis(f, -1, 0).reshape(T + 1, -1, sh[-2]); return np.moveaxis(np.matmul(f, s.Pw.transpose(0, 2, 1)).reshape(T + 1, *sh[:-2], T + 1), 0, -2)
    def ana_obs(s, x):   # x (..., lon, lat)
        f = np.fft.rfft(np.swapaxes(x, -1, -2), norm='forward')[..., :T + 1]; return np.einsum('...ym,mly->...ml', f, s.oP * s.ow, optimize=True)
    def psi_obs(s, u, v):  # winds (batch, level, lon, lat) -> streamfunction coefficients
        fu, fv = [np.fft.rfft(np.swapaxes(x, -1, -2), norm='forward')[..., :T + 1].astype('c8') for x in (u, v)]; sh = fu.shape
        g = lambda f, B: np.moveaxis(np.matmul(np.moveaxis(f, -1, 0).reshape(T + 1, -1, sh[-2]), B.transpose(0, 2, 1)).reshape(T + 1, *sh[:-2], T + 1), 0, -2)
        z = (g(fv, s.oPv) * s.im[:, None] + g(fu, s.oHu)) / a; lp = np.where(s.lap == 0, 1, s.lap); p = z / lp; p[..., 0] = 0; return p.astype('c8')
    def q_of(s, p): return np.einsum('lij,...jml->...iml', s.fwd, p, optimize=True).astype('c8')
    def p_of(s, q): return np.einsum('lij,...jml->...iml', s.inv, q, optimize=True).astype('c8')
    def tend(s, q, F=None):
        p = s.p_of(q); qt = q.copy(); qt[..., 2, :, :] += s.qh
        J = s.dlon(p) * (s.dlat(qt) + (2 * OM * (1 - s.mu**2)).astype('f4')[:, None]) - s.dlat(p) * s.dlon(qt)
        g = -J * s.icos2[:, None]; g[..., 2, :, :] -= s.kE * s.grid(p[..., 2, :, :] * s.lap)
        return s.anal(g) - q * s.nu + (s.F if F is None else F)
    def run(s, p0, hours, out, dt=1200.):
        q = s.q_of(p0); res = {}; k = int(3600 / dt)
        for i in range(hours * k):   # third-order Runge-Kutta (low storage)
            t1 = s.tend(q); t2 = s.tend(q + dt / 3 * t1); t3 = s.tend(q + 2 * dt / 3 * t2); q = q + dt / 4 * (t1 + 3 * t3)
            if (i + 1) % k == 0 and (i + 1) // k in out: res[(i + 1) // k] = s.p_of(q)
        return res
