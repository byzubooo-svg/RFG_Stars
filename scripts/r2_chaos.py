#!/usr/bin/env python3
"""Revision R2: is the variability consistent with a LINEAR (Gaussian) damped oscillator?

A Gaussian-process fit uses second-order statistics only, so a chaotic pulsator can also
prefer the damped oscillator. This test looks beyond second order. For the best-fitting SHO we
compute the one-step forecast errors e_i (standardized innovations) and the forecast state
(value u and slope v predicted from the past only). If the process is linear and Gaussian,
e_i is independent of any function of (u, v); nonlinear dynamics leave quadratic and cubic
dependence. Statistic: T = -(n/2) ln(1 - dR2) for adding the 7 quadratic/cubic terms in (u, v) to
a linear regression.  The null distribution comes from SHO simulations on the same cadence,
refitted exactly like the data.
Positive controls on every target cadence: (i) R Sct, windows of the AAVSO light curve rescaled
in time to the target's period; (ii) a chaotic Roessler oscillator in the funnel regime.

  python scripts/r2_chaos.py star <canon>      python scripts/r2_chaos.py rsct      python scripts/r2_chaos.py assemble
"""
import json, os, sys, time, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
from pathlib import Path
import numpy as np, pandas as pd
import scipy.linalg as sl
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
import celerite2
from celerite2 import terms
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "revision_r2" / "chaos"; OUT.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
NNULL, NPOW = int(os.environ.get("R2_NNULL", 1000)), int(os.environ.get("R2_NPOW", 400))


def bin_series(t, y, e, w):
    g = np.floor((t - t[0]) / w).astype(int); W = 1 / e ** 2; s = np.bincount(g, W); k = s > 0
    return (np.bincount(g, W * t)[k] / s[k], np.bincount(g, W * y)[k] / s[k], 1 / np.sqrt(s[k]))


def fit_sho(t, y, e, p0, full=False):
    lo = np.log([1e-3, p0 / 2, 0.5, 1e-4]); hi = np.log([3.0, p0 * 2, 200, 0.5]); sd = np.std(y)

    import r2_fastgp as G
    z = (np.asarray(t, float), np.asarray(y - y.mean(), float), np.asarray(e, float) ** 2, np.zeros(len(t), np.int64)); one = np.ones(1)

    def nll(th):
        if np.any(th < lo) or np.any(th > hi): return 1e10
        s, p, q, j = np.exp(th); v = G.ll_core(G.coeffs('M2', (s, p, 1 / q)), *z, 1, np.array([j]), one, 0.25)   # mean offset marginalized
        return -v if np.isfinite(v) else 1e10
    best = None
    for q0 in (1.5, 6.0):
        r = minimize(nll, np.log([sd, p0, q0, 0.01]), method="Nelder-Mead", options=dict(maxfev=260, xatol=.01, fatol=.02))
        if best is None or r.fun < best.fun: best = r
    return np.exp(best.x), best.fun


def sho_kernel(dt, s, p, q):
    """SHO covariance and its derivative with respect to lag (dt > 0), underdamped (Q > 0.5)."""
    w = 2 * np.pi / p; a = w / (2 * q); eta = np.sqrt(max(1 - 1 / (4 * q * q), 1e-9)); b = eta * w; d = np.abs(dt)
    E = s * s * np.exp(-a * d); C, S = np.cos(b * d), np.sin(b * d); r = a / b
    return E * (C + r * S), E * (-(a * r + b) * S)


def statistic(t, y, e, th):
    s, p, q, j = th; y = y - y.mean(); K, D = sho_kernel(t[:, None] - t[None], s, p, q)
    L = np.linalg.cholesky(K + np.diag(e ** 2 + j ** 2)); z = sl.solve_triangular(L, y, lower=True)
    m = y - np.diag(L) * z; G = np.triu(sl.solve_triangular(L, np.triu(D, 1), lower=True), 1)   # column i uses only rows < i
    v = G.T @ z; u = m / s; v = v * p / (2 * np.pi * s)
    k = np.zeros(len(t), bool); k[5:] = True; k &= np.r_[False, np.diff(t) < p / 4]
    u, v, z = u[k], v[k], z[k]; n = len(z)
    if n < 25: return np.nan, n
    X0 = np.c_[np.ones(n), u, v]; X1 = np.c_[X0, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3]
    rss = lambda X: np.sum((z - X @ np.linalg.lstsq(X, z, rcond=None)[0]) ** 2)
    return 0.5 * n * np.log(rss(X0) / rss(X1)), n


def simulate_sho(t, e, th, rng):
    gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=th[0], rho=th[1], Q=th[2]), mean=0.0); gp.compute(t, diag=np.full(len(t), 1e-10))
    return np.asarray(gp.dot_tril(rng.normal(size=len(t)))).ravel() + rng.normal(0, np.hypot(e, th[3]))


_R = {}
def roessler():
    if "x" not in _R:
        f0 = OUT / "roessler.npz"
        if f0.exists(): z = np.load(f0); _R.update(x=z["x"], t=z["t"], P=float(z["P"])); return _R
        a, b, c = 0.30, 0.20, 8.5; h = 0.1; T = 6.0 * 6000
        s = solve_ivp(lambda _, x: [-x[1] - x[2], x[0] + a * x[1], b + x[2] * (x[0] - c)], (0, T), [1, 1, 0], t_eval=np.arange(500, T, h), rtol=1e-8, atol=1e-8)
        x = s.y[0]; x = (x - x.mean()) / x.std(); f = np.fft.rfftfreq(len(x), h); P = np.abs(np.fft.rfft(x)) ** 2
        w = np.convolve(P, np.ones(41) / 41, "same"); _R.update(x=x, t=s.t - s.t[0], P=1 / f[1:][np.argmax(w[1:])]); np.savez(f0, x=x, t=_R['t'], P=_R['P'])
    return _R


def rsct():
    if "rs" not in _R:
        d = pd.read_csv(ROOT / "data/raw/aavso_rsct/rsct_visual_3day.csv"); _R["rs"] = (d.jd.values, d.mag.values, d.err.values)
    return _R["rs"]


P_RSCT = 71.0   # d, dominant cycle length of R Sct (half of the 142 d formal period)


def chaotic(kind, t, e, th, rng):
    span = t[-1] - t[0]
    if kind == "roessler":
        R = roessler(); k = R["P"] / th[1]; t0 = rng.uniform(0, R["t"][-1] - span * k); s = np.interp(t0 + (t - t[0]) * k, R["t"], R["x"])
    else:
        x, m, _ = rsct(); k = P_RSCT / th[1]; need = min(span * k, 0.98 * (x[-1] - x[0])); k = need / span
        t0 = rng.uniform(x[0], x[-1] - need); q = t0 + (t - t[0]) * k; i = np.clip(np.searchsorted(x, q), 1, len(x) - 1); s = np.interp(q, x, m); s[(x[i] - x[i - 1]) > 20] = np.nan
    ok = np.isfinite(s); s = (s - np.nanmean(s)) / np.nanstd(s) * th[0]
    return t[ok], s[ok] + rng.normal(0, np.hypot(e, th[3]))[ok], e[ok]


def star_series(c):
    import r2_fits as F
    lc = F.real_lc(c); a = np.load(ROOT / f"results/revision_r2/posteriors/real_{c}_M2.npz")["samples"]; md = np.median(a, 0); nb = lc["n_bands"]
    s = np.r_[1.0, md[3 + nb:]]; b = lc["b_idx"]; y = lc["y"].copy(); jit = md[3:3 + nb]; e = np.hypot(lc["err"], jit[b]) / s[b]
    y = y / s[b]
    for k in range(nb): y[b == k] -= np.average(y[b == k], weights=1 / e[b == k] ** 2)
    good = np.abs(y - np.median(y)) < 6 * 1.4826 * np.median(np.abs(y - np.median(y)))
    o = np.argsort(lc["t"][good]); return lc["t"][good][o], y[good][o], e[good][o], md[1]


def run_star(c):
    t0 = time.time(); t, y, e, p = star_series(c); rng = np.random.default_rng([31, sum(map(ord, c))]); t, y, e = bin_series(t, y, e, p / 16)
    th, _ = fit_sho(t, y, e, p); T, n = statistic(t, y, e, th)
    if not np.isfinite(T):   # too few closely spaced epochs for a one-step forecast test
        r = dict(star=c, n_binned=len(t), n_used=n, theta=th.tolist(), testable=False); (OUT / f"{c}.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r)); return
    one = lambda tt, yy, ee: statistic(tt, yy, ee, fit_sho(tt, yy, ee, th[1])[0])[0]
    null = np.array([one(t, simulate_sho(t, e, th, rng), e) for _ in range(NNULL)]); null = null[np.isfinite(null)]; crit = np.percentile(null, 95)
    pw = {}
    for kind in ("rsct", "roessler"):
        v = np.array([one(*chaotic(kind, t, e, th, rng)) for _ in range(NPOW)]); v = v[np.isfinite(v)]; pw[kind] = dict(power=float((v > crit).mean()) if len(v) else None, n=len(v), median=float(np.median(v)) if len(v) else None)
    r = dict(star=c, testable=True, n_binned=len(t), n_used=n, theta=th.tolist(), T=float(T), p=float((1 + (null >= T).sum()) / (1 + len(null))), crit95=float(crit), null_median=float(np.median(null)), power=pw, secs=time.time() - t0)
    (OUT / f"{c}.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r))


def run_rsct():
    """R Sct itself, in five consecutive ~10.4 yr windows at full AAVSO density."""
    x, m, e = rsct(); rng = np.random.default_rng(99); out = []
    for k, ed in enumerate(np.array_split(np.arange(len(x)), 5)):
        t, y, er = bin_series(x[ed], m[ed], e[ed], P_RSCT / 16); th, nl = fit_sho(t, y, er, P_RSCT); T, n = statistic(t, y, er, th)
        null = np.array([statistic(t, z, er, fit_sho(t, z, er, th[1])[0])[0] for z in (simulate_sho(t, er, th, rng) for _ in range(min(NNULL, 400)))])
        out.append(dict(window=[float(t[0]), float(t[-1])], n=n, theta=th.tolist(), T=float(T), p=float((1 + (null >= T).sum()) / (1 + len(null))), crit95=float(np.percentile(null, 95)))); print(out[-1], flush=True)
    (OUT / "RSCT.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "star": run_star(sys.argv[2])
    elif sys.argv[1] == "rsct": run_rsct()
    elif sys.argv[1] == "all":
        from concurrent.futures import ProcessPoolExecutor
        import r2_fits as F
        roessler(); todo = [c for c in F.STARS if not (OUT / f"{c}.json").exists()]
        with ProcessPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(run_star, todo))
