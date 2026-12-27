#!/usr/bin/env python3
"""Independent check of the main evidences and quality factors.

Written from the description in the paper, not from the project's code: it imports none of it.
Differences from the main analysis: own data preparation, celerite2's own kernels and likelihood,
offsets and sinusoids marginalized as an augmented linear system, and tempered sequential Monte
Carlo with differential-evolution moves in place of nested sampling.

  python scripts/r6_independent.py <star> [particles]
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, celerite2
from celerite2 import terms
from scipy.interpolate import LSQUnivariateSpline
from scipy.special import erf, erfinv, logsumexp
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "review" / "independent"
SPLINE = {"IRAS05113+1347", "IRAS19500-1709"}


def prepare(star):
    d = pd.read_parquet(ROOT / f"results/v37/prepared/cool_lcs/{star}.parquet"); sky = d.band.astype(str).str.startswith("SP2"); other = d[~sky]
    if sky.any() and (len(other) >= 200 or (len(other) >= 80 and other.mag.median() < 11.8)): d = other   # Sky Patrol not used for bright or well-observed stars
    d = d[np.isfinite(d.mag) & (d.err > 0) & (d.err < 1)]; n = d.band.value_counts(); d = d[d.band.isin(n[n >= 25].index)]; T, Y, E, B = [], [], [], []
    names = sorted(d.band.unique(), key=lambda b: (b not in ("V", "zg"), -n[b]))
    for k, b in enumerate(names):
        g = d[d.band == b].sort_values("t"); err = np.full(len(g), float(os.environ["VUO_ERR"])) if os.environ.get("VUO_ERR") and b in ("V", "Rc", "B") else g.err.values   # no errors are archived for this photometry
        t, y, w = g.t.values, g.mag.values, 1 / err ** 2; new = np.r_[True, np.diff(t) >= 1e-4]; i = np.cumsum(new) - 1; W = np.bincount(i, w)
        t, y, e = np.bincount(i, t) / np.bincount(i), np.bincount(i, w * y) / W, W ** -.5
        if star in SPLINE: nk = max(1, int((t[-1] - t[0]) / 500) - 1); y = y - LSQUnivariateSpline(t, y, np.linspace(t[0], t[-1], nk + 2)[1:-1], w=1 / e, k=3)(t)
        else: x = t - t.mean(); y = y - np.polyval(np.polyfit(x, y, 1, w=1 / e), x)
        T.append(t); Y.append(y); E.append(e); B.append(np.full(len(t), k))
    T, Y, E, B = map(np.concatenate, (T, Y, E, B)); o = np.argsort(T, kind="stable"); return T[o] - T.min(), Y[o], E[o], B[o], len(names)


def mat52(s, r, eps=.005):
    w = np.sqrt(5) / r; c = 2 / (3 * eps ** 2) + 2 / 3; return terms.RealTerm(a=s * s * c, c=w) + terms.ComplexTerm(a=s * s * (1 - c), b=s * s / eps, c=w, d=eps * w)


def problem(star, model):
    t, y, e, b, nb = prepare(star); T = t[-1] - t[0]; tm = t - t.mean(); lg = lambda u, a, c: a * (c / a) ** u; F = erf(4 / np.sqrt(2)); nk = {"osc": 3, "n32": 2, "n52": 2, "coh32": 4, "osc32": 5}[model]

    def prior(u):   # unit cube -> parameters
        x = np.array(u, float)
        if model.startswith("osc"): x[0], x[1], x[2] = lg(u[0], 1e-3, 1), lg(u[1], 15, 250), .5 * np.sqrt(2) * erfinv(u[2] * F)
        if model == "osc32": x[3], x[4] = lg(u[3], 1e-3, 1), lg(u[4], 1, T)
        if model in ("n32", "n52"): x[0], x[1] = lg(u[0], 1e-3, 1), lg(u[1], 1, T)
        if model == "coh32": x[0], x[1], x[2], x[3] = lg(u[0], 15, 250), lg(u[1], 15, 250), lg(u[2], 1e-3, 1), lg(u[3], 1, T)
        x[nk:nk + nb] = lg(np.asarray(u[nk:nk + nb]), 1e-3, .2); x[nk + nb:] = .3 + 1.2 * np.asarray(u[nk + nb:]); return x

    def like(x):
        sc = np.r_[1.0, x[nk + nb:]][b]; k = None
        if model.startswith("osc"): k = terms.SHOTerm(sigma=x[0], rho=x[1], Q=max(1 / max(x[2], 1e-6), .5 + 1e-9))
        if model == "osc32": k = k + terms.Matern32Term(sigma=x[3], rho=x[4])
        if model == "n32": k = terms.Matern32Term(sigma=x[0], rho=x[1])
        if model == "n52": k = mat52(x[0], x[1])
        if model == "coh32": k = terms.Matern32Term(sigma=x[2], rho=x[3])
        A = np.zeros((len(t), nb)); A[np.arange(len(t)), b] = 1 / sc; p = np.full(nb, .5)
        if model == "coh32": A = np.c_[A, *[f(2 * np.pi * tm / q) for q in x[:2] for f in (np.sin, np.cos)]]; p = np.r_[p, np.full(4, .25)]
        g = celerite2.GaussianProcess(k, mean=0.); g.compute(t, diag=(e ** 2 + x[nk:nk + nb][b] ** 2) / sc ** 2); z = y / sc; A = A * p   # unit-variance weights
        G = np.eye(len(p)) + A.T @ g.apply_inverse(A); h = A.T @ g.apply_inverse(z); return g.log_likelihood(z) + .5 * h @ np.linalg.solve(G, h) - .5 * np.linalg.slogdet(G)[1] - np.log(sc).sum()
    return prior, like, nk + 2 * nb - 1


def smc(a):
    star, model, N, seed = a; t0 = time.time(); prior, like, nd = problem(star, model); rng = np.random.default_rng([seed, *map(ord, star + model)])

    def L(u):
        try: v = like(prior(u)); return v if np.isfinite(v) else -1e30
        except Exception: return -1e30
    U = rng.random((N, nd)); l = np.array([L(u) for u in U]); beta = lnz = 0.; ncall = N
    while beta < 1:
        lo, hi = 0., 1 - beta; ess = lambda d: np.exp(2 * logsumexp(d * l) - logsumexp(2 * d * l))
        if ess(hi) < .6 * N:
            for _ in range(50): m = .5 * (lo + hi); lo, hi = (m, hi) if ess(m) > .6 * N else (lo, m)
            d = lo
        else: d = hi
        lnz += logsumexp(d * l) - np.log(N); w = np.exp(d * l - logsumexp(d * l)); beta = min(1., beta + d) if d < 1 - beta else 1.
        i = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(N)) / N).clip(0, N - 1); U, l = U[i], l[i]; moved = 0.; gam = 2.38 / np.sqrt(2 * nd)
        for s in range(60):
            for half in (0, 1):   # update one half with differences taken from the other half
                me = np.arange(half, N, 2); ot = np.arange(1 - half, N, 2); r1, r2 = rng.choice(ot, len(me)), rng.choice(ot, len(me)); g = np.where(rng.random(len(me)) < .1, 1., gam * rng.uniform(.4, 1.2, len(me)))
                V = U[me] + g[:, None] * (U[r1] - U[r2]) + 1e-5 * rng.normal(size=(len(me), nd)); ok = ((V > 0) & (V < 1)).all(1); v = np.array([L(q) if k else -np.inf for q, k in zip(V, ok)]); ncall += ok.sum()
                acc = np.log(rng.random(len(me))) < beta * (v - l[me]); U[me[acc]], l[me[acc]] = V[acc], v[acc]; moved += acc.mean() / 2
            if moved > 6: break   # each particle has moved about six times
    X = np.array([prior(u) for u in U]); r = dict(star=star, model=model, seed=seed, lnz=float(lnz), ncall=int(ncall), secs=time.time() - t0)
    if model.startswith("osc"): r |= dict(P=np.percentile(X[:, 1], [2.5, 50, 97.5]).tolist(), Q=np.percentile(1 / np.clip(X[:, 2], 1e-6, None), [2.5, 50, 95]).tolist())
    if model == "coh32": r |= dict(P1=np.percentile(X[:, 0], [2.5, 50, 97.5]).tolist(), P2=np.percentile(X[:, 1], [2.5, 50, 97.5]).tolist())
    return r


if __name__ == "__main__":
    star = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; OUT.mkdir(parents=True, exist_ok=True); T = [(star, m, N, s) for m in ("osc", "n32", "n52", "coh32", "osc32") for s in (1, 2)]; R = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(smc, T): print(r, flush=True); R.append(r)
    (OUT / f"{star}.json").write_text(json.dumps(R, indent=1))
