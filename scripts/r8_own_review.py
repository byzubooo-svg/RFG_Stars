#!/usr/bin/env python3
"""Tests of the internal review (rules: review/PLAN.md, F to H).
  python scripts/r8_own_review.py check | rich <star> | hidden <star> | adequacy <star>"""
import json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import r5_review as X
from r5_review import R, G, V, F, terms, core, SLO, SHI, PLO, PHI
import celerite2
OUT = X.ROOT / "results" / "revision_r8"; NP = dict(CA=2, CH=2, C3=3)
SEVEN = ["AFGL2688", "IRAS04296+3429", "IRAS07134+1005", "IRAS19500-1709", "IRAS22223+4327", "IRAS22272+5435", "IRAS23304+6147"]


def columns(kind, t, P):
    d = t - .5 * (t[0] + t[-1]); s = d / (.5 * (t[-1] - t[0])); c = []; w = []
    for p in P:
        a = 2 * np.pi * d / p; b = [np.cos(a), np.sin(a)]; c += b; w += [.25] * 2
        if kind == "CA": c += [x * s ** k for k in (1, 2) for x in b]; w += [.125] * 4
        if kind == "CH": c += [np.cos(2 * a), np.sin(2 * a)]; w += [.125] * 2
    return np.column_stack(c), np.array(w)


def prep(lc):
    o = np.argsort(lc["t"], kind="stable"); t, y, e, b = (np.asarray(lc[k])[o] for k in ("t", "y", "err", "b_idx")); return t.astype(float), y.astype(float), e.astype(float), b.astype(np.int64), int(lc["n_bands"])


def fit(lc, kind, nlive, dlogz, rng):
    t, y, e, b, nb = prep(lc); k = NP[kind]; n = k + 2; rhi = max(lc["baseline"], 100.); X0, w = columns(kind, t, [50.] * k); pv = np.r_[np.full(nb, .5), w] ** 2; Xt = np.zeros(len(w), bool)

    def pt(u):
        x = np.empty_like(u); x[:k] = [R._logu(v, PLO, PHI) for v in u[:k]]; x[k], x[k + 1] = R._logu(u[k], SLO, SHI), R._logu(u[k + 1], 1., rhi); V._band_prior(u, x, n, nb); return x

    def ll(x):
        j, sb = V._unpack(x, n, nb); return core(np.array([*G.coeffs("M4", x[k:k + 2])]), t, y, e * e, b, nb, np.asarray(j, float), np.asarray(sb, float), columns(kind, t, x[:k])[0], Xt, pv)
    fit.ll = ll
    if not nlive: return pt
    _, eq, ess, z, er, nc, hit = R._run(R._safe(ll), pt, n + 2 * nb - 1, nlive, dlogz, 10 ** 7, rng); return dict(lnz=float(z), ess=float(ess), hit=bool(hit), pct=np.percentile(eq[:, :n], [2.5, 50, 97.5], axis=0).T.tolist())


def _rich(a):
    s, m, rep = a; t0 = time.time(); r = fit(X.lc_of(s), m, *((40, 5.) if X.FAST else (500, .1)), np.random.default_rng([81, rep, *map(ord, s + m)])) | dict(star=s, model=m, rep=rep, secs=time.time() - t0)
    p = OUT / "rich"; p.mkdir(parents=True, exist_ok=True); (p / f"{s}_{m}_{rep}.json").write_text(json.dumps(r)); return s, m, rep, round(r["lnz"], 2), r["hit"], round(r["secs"])


def _hidden(a):
    s, k = a; lc = X.lc_of(s); rng = np.random.default_rng([82, SEVEN.index(s), k]); lu = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b))); t, y, e, b, nb = prep(lc); d = t - .5 * (t[0] + t[-1])
    P = lu(35, 160); P2 = P * math.exp(rng.choice([-1, 1]) * rng.uniform(.04, .15)); A = lu(.02, .1); a2 = A * rng.uniform(.4, 1); sr = A * lu(1, 3); rho = lu(30, 300); h = rng.uniform(0, 2 * np.pi, 2)
    f = A * np.cos(2 * np.pi * d / P + h[0]) + a2 * np.cos(2 * np.pi * d / P2 + h[1]) + (X.draw(terms.Matern32Term(sigma=sr, rho=rho), t, rng) if k % 2 == 0 else X.draw52(sr, rho, t, rng)); sb = np.ones(nb); sb[1:] = .78
    L = dict(lc, t=t, err=e, b_idx=b, y=sb[b] * f + rng.normal(0, np.hypot(e, float(os.environ.get("SIM_JIT", .015))))); r = dict(star=s, k=k, truth=dict(P1=P, P2=P2, A1=A, A2=a2, srn=sr, rho=rho)); t0 = time.time()
    for m in ("c3", "o", "o3", "3", "5"): q = X.fit(L, m, *((40, 5., 10 ** 6) if X.FAST else (250, .3, 3 * 10 ** 6)), np.random.default_rng([83, k, *map(ord, s + m)])); r[m] = q["lnz"]; r["hit"] = r.get("hit", False) or q["hit"]
    r["secs"] = time.time() - t0; p = OUT / "hidden"; p.mkdir(parents=True, exist_ok=True); (p / f"{s}_{k}.json").write_text(json.dumps(r)); return s, k, "D %.1f O-N %.1f" % (r["c3"] - max(r["o"], r["o3"]), r["o"] - r["3"])


def adequacy(s, nsim=500):
    lc = X.lc_of(s); t, y, e, b, nb = prep(lc); D = X.ROOT / "results/revision_r5/real"
    if not D.exists(): D = X.ROOT / "review/results/real"
    j = {m: json.loads((D / f"{s}_{m}_0.json").read_text()) for m in ("o", "o3")}; m = max(j, key=lambda q: j[q]["lnz"]); x = [p[2] for p in j[m]["pct"]]
    from scipy.optimize import minimize
    n = len(x); f = X.fit(lc, m, 0, 0, 0, None); ll = X.fit.ll; z0 = np.r_[np.full(nb, math.log(.01)), np.full(nb - 1, .8)]
    g = lambda q: -ll(np.r_[x, np.exp(q[:nb]), q[nb:]]) if np.all((q[:nb] > math.log(1e-3)) & (q[:nb] < math.log(.2))) and np.all((q[nb:] > .3) & (q[nb:] < 1.5)) else 1e10
    q = minimize(g, z0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-3, fatol=1e-2)).x; jit = np.exp(q[:nb]); sb = np.r_[1., q[nb:]][b]; k = terms.SHOTerm(sigma=x[0], rho=x[1], Q=max(1 / x[2], .5 + 1e-9))
    if m == "o3": k = k + terms.Matern32Term(sigma=x[3], rho=x[4])
    v = (e * e + jit[b] ** 2) / sb ** 2; gp = celerite2.GaussianProcess(k, mean=0.); gp.compute(t, diag=v); Bm = np.zeros((len(t), nb)); Bm[np.arange(len(t)), b] = 1 / sb

    def stats(w):   # w: data in units of the reference band; offsets per band removed by generalized least squares
        c = np.linalg.solve(Bm.T @ gp.apply_inverse(Bm), Bm.T @ gp.apply_inverse(w)); r = np.asarray(gp.solve_tril(w - Bm @ c)) if hasattr(gp, "solve_tril") else None
        if r is None: r = white(w - Bm @ c)
        r = np.ravel(r); return np.var(r), np.mean((r - r.mean()) ** 4) / np.var(r) ** 2 - 3, np.corrcoef(r[1:], r[:-1])[0, 1], np.mean(np.abs(r) > 4)
    Kd = np.asarray(k.get_value(t[:, None] - t[None])) + np.diag(v); C = np.linalg.cholesky(Kd)
    from scipy.linalg import solve_triangular
    white = lambda w: solve_triangular(C, w, lower=True)
    real = stats(y / sb); rng = np.random.default_rng([84, *map(ord, s)]); S = np.array([stats(C @ rng.normal(size=len(t))) for _ in range(nsim)])
    out = dict(star=s, model=m, n=len(t), jitter=jit.tolist(), scale=q[nb:].tolist(), names=["variance", "excess kurtosis", "lag-1 correlation", "fraction beyond 4 sigma"], real=[float(a) for a in real], sim_mean=S.mean(0).tolist(), sim_lo=np.percentile(S, 2.5, 0).tolist(), sim_hi=np.percentile(S, 97.5, 0).tolist())
    p = OUT / "adequacy"; p.mkdir(parents=True, exist_ok=True); (p / f"{s}.json").write_text(json.dumps(out, indent=1)); print(s, m, [(a, round(r, 3), round(l, 3), round(h, 3)) for a, r, l, h in zip(out["names"], real, out["sim_lo"], out["sim_hi"])])


def _clip(a):
    s, m, rep, n = a; t0 = time.time(); lc = clipped(s)[0]; r = X.summ(m, X.fit(lc, m, *X.SET, np.random.default_rng([85, rep, *map(ord, s + m)]))) | dict(star=s, rep=rep, removed=n, secs=time.time() - t0)
    p = OUT / "clip"; p.mkdir(parents=True, exist_ok=True); (p / f"{s}_{m}_{rep}.json").write_text(json.dumps(r)); return s, m, rep, round(r["lnz"], 1), round(r["secs"])


def clipped(s, cut=4.5):
    """Remove points with large forecast errors under a two-component noise model (no oscillation)."""
    from scipy.linalg import solve_triangular
    lc = X.lc_of(s); t, y, e, b, nb = prep(lc); f = OUT / f"_noise_{s}.npy"
    if f.exists(): x = np.load(f)
    else: r = X.fit(lc, "33", 250, .3, 10 ** 7, np.random.default_rng(86)); x = np.median(r["eq"], 0); OUT.mkdir(parents=True, exist_ok=True); np.save(f, x)
    from scipy.optimize import minimize
    X.fit(lc, "33", 0, 0, 0, None); ll = X.fit.ll; g = lambda q: -ll(np.r_[x, np.exp(q[:nb]), q[nb:]]) if np.all((q[:nb] > math.log(1e-3)) & (q[:nb] < math.log(.2))) and np.all((q[nb:] > .3) & (q[nb:] < 1.5)) else 1e10
    q = minimize(g, np.r_[np.full(nb, math.log(.01)), np.full(nb - 1, .8)], method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-3, fatol=1e-2)).x; sb = np.r_[1., q[nb:]][b]; v = (e * e + np.exp(q[:nb])[b] ** 2) / sb ** 2
    k = terms.Matern32Term(sigma=x[0], rho=x[1]) + terms.Matern32Term(sigma=x[2], rho=x[3]); keep = np.ones(len(t), bool)
    for _ in range(5):
        C = np.linalg.cholesky(np.asarray(k.get_value(t[keep][:, None] - t[keep][None])) + np.diag(v[keep])); w = (y / sb)[keep]; B = np.zeros((keep.sum(), nb)); B[np.arange(keep.sum()), b[keep]] = 1 / sb[keep]; W = solve_triangular(C, np.c_[w, B], lower=True); c = np.linalg.lstsq(W[:, 1:], W[:, 0], rcond=None)[0]; z = W[:, 0] - W[:, 1:] @ c; bad = np.abs(z) > cut
        if not bad.any(): break
        keep[np.where(keep)[0][bad]] = False
    return dict(lc, t=t[keep], y=y[keep], err=e[keep], b_idx=b[keep]), int((~keep).sum())


def check():
    s = "IRAS23304+6147"; lc = X.lc_of(s); t, y, e, b, nb = prep(lc); rng = np.random.default_rng(0)
    for m in NP:
        pt = fit(lc, m, 0, 0, None); k = NP[m]; w = 0
        for _ in range(15): x = pt(rng.uniform(.05, .95, k + 2 + 2 * nb - 1)); j, sb = V._unpack(x, k + 2, nb); c, p = columns(m, t, x[:k]); w = max(w, abs(fit.ll(x) - R.gp_linear_loglike(terms.Matern32Term(sigma=x[k], rho=x[k + 1]), t, y, e, b, nb, j, sb, c, p)))
        print(m, "largest difference %.1e" % w); assert w < 1e-5


if __name__ == "__main__":
    p, a = sys.argv[1], (sys.argv + [""])[2]
    if p == "check": check()
    elif p == "rich": X.pool(_rich, [(a, m, r) for m in NP for r in (0, 1)])
    elif p == "hidden": X.pool(_hidden, [(a, k) for k in range(20)])
    elif p == "clip": n = clipped(a)[1]; print(a, "removed", n, flush=True); X.pool(_clip, [(a, m, r, n) for m, k in (("c3", 2), ("o", 1), ("o3", 1), ("o5", 1), ("3", 1), ("5", 1), ("uu", 1), ("33", 1), ("35", 1)) for r in range(k)])
    else: adequacy(a)
