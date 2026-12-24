"""Compiled celerite likelihood (Numba). Same model as v39_rn_models.gp_linear_loglike:
rescaled GP plus white noise, with per-band offsets (prior sd 0.50 mag) marginalized.
tests: scripts/r2_fastgp_check.py compares it with celerite2 and the original function."""
import ctypes
import math
import os
import numpy as np
if os.environ.get("R2_MSVCP"):   # Windows machines without the Visual C++ runtime
    ctypes.WinDLL(os.environ["R2_MSVCP"])
from numba import njit


def coeffs(m, x):
    """Rows (a, b, c, d, is_complex) of celerite terms, matching celerite2 1:1."""
    def sho(s, p, q):
        q = max(q, 0.5 + 1e-9); f = math.sqrt(4 * q * q - 1); c = math.pi / p / q; return (s * s, s * s / f, c, c * f, 1.0)
    def m32(s, r, eps=0.01):
        w = math.sqrt(3) / r; return (s * s, w * s * s / eps, w, eps, 1.0)
    if m == "M2": return np.array([sho(x[0], x[1], 1 / max(x[2], 1e-6))])
    if m == "M4": return np.array([m32(x[0], x[1])])
    if m == "M2RN": return np.array([sho(x[0], x[1], 1 / max(x[2], 1e-6)), m32(x[3], x[4])])
    s, r, eps = x[0], x[1], 0.005; w = math.sqrt(5) / r; c0 = 2 / (3 * eps * eps) + 2 / 3
    return np.array([(s * s * c0, 0.0, w, 0.0, 0.0), (s * s * (1 - c0), s * s / eps, w, eps * w, 1.0)])


@njit(cache=True, fastmath=False)
def ll_core(C, t, y, e2, b, nb, jit, sb, tau2):
    n = len(t); J = 0
    for k in range(C.shape[0]): J += 2 if C[k, 4] > 0 else 1
    U = np.zeros(J); V = np.zeros(J); cc = np.zeros(J); W = np.zeros(J); S = np.zeros((J, J)); ph = np.zeros(J)
    R = nb + 1; F = np.zeros((J, R)); zp = np.zeros(R); M = np.zeros((R, R)); asum = 0.0; q = 0
    for k in range(C.shape[0]):
        asum += C[k, 0]; cc[q] = C[k, 2]; q += 1
        if C[k, 4] > 0: cc[q] = C[k, 2]; q += 1
    ld = 0.0; dp = 1.0; z = np.zeros(R); lj = 0.0; t0 = t[0]; UU = np.zeros(J)
    for i in range(n):
        s = sb[b[i]]; lj += math.log(s); q = 0
        for k in range(C.shape[0]):
            if C[k, 4] > 0:
                co = math.cos(C[k, 3] * (t[i] - t0)); si = math.sin(C[k, 3] * (t[i] - t0))
                U[q] = C[k, 0] * co + C[k, 1] * si; U[q + 1] = C[k, 0] * si - C[k, 1] * co; V[q] = co; V[q + 1] = si; q += 2
            else: U[q] = C[k, 0]; V[q] = 1.0; q += 1
        z[:] = 0.0; z[0] = y[i] / s; z[1 + b[i]] = 1.0 / s
        d = (e2[i] + jit[b[i]] ** 2) / (s * s) + asum
        if i > 0:
            dt = t[i] - t[i - 1]
            for a in range(J): ph[a] = math.exp(-cc[a] * dt)
            for a in range(J):
                for c in range(J): S[a, c] = ph[a] * ph[c] * (S[a, c] + dp * W[a] * W[c])
                for r in range(R): F[a, r] = ph[a] * (F[a, r] + W[a] * zp[r])
            for a in range(J):
                x = 0.0
                for c in range(J): x += U[c] * S[c, a]
                UU[a] = x
            for a in range(J):
                d -= UU[a] * U[a]
                for r in range(R): z[r] -= U[a] * F[a, r]
        else: UU[:] = 0.0
        if not d > 0: return -1e30
        for a in range(J): W[a] = (V[a] - UU[a]) / d
        ld += math.log(d); dp = d
        for r in range(R):
            zp[r] = z[r]
            for c in range(r + 1): M[r, c] += z[r] * z[c] / d
    A = np.zeros((nb, nb)); v = np.zeros(nb); out = -0.5 * n * math.log(2 * math.pi) - 0.5 * ld - 0.5 * M[0, 0] - lj - 0.5 * nb * math.log(tau2)
    for r in range(nb):
        for c in range(r + 1):
            x = M[r + 1, c + 1] + (1 / tau2 if r == c else 0.0)
            for k in range(c): x -= A[r, k] * A[c, k]
            if r == c: A[r, r] = math.sqrt(x)
            else: A[r, c] = x / A[c, c]
        x = M[r + 1, 0]
        for k in range(r): x -= A[r, k] * v[k]
        v[r] = x / A[r, r]; out += 0.5 * v[r] ** 2 - math.log(A[r, r])
    return out


def make_ll(lc, tau=0.50):
    t = np.asarray(lc["t"], float); y = np.asarray(lc["y"], float); e2 = np.asarray(lc["err"], float) ** 2; b = np.asarray(lc["b_idx"], np.int64); nb = int(lc["n_bands"])
    return lambda m, x, j, s: ll_core(coeffs(m, x), t, y, e2, b, nb, np.asarray(j, float), np.asarray(s, float), tau * tau)
