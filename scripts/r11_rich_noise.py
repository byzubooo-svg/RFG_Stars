#!/usr/bin/env python3
"""Coherent models with varying amplitude (CA), harmonics (CH), or three modes (C3), with Matern-5/2 or two noise terms (rules: review/PLAN.md, N).
  python scripts/r11_rich_noise.py check | <star>"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import r5_review as X, r8_own_review as Y
from r5_review import R, G, V, F, terms, core, SLO, SHI, PLO, PHI
OUT = X.ROOT / "results/revision_r11"; NOISE = {"3": "M4", "5": "M52"}


def fit(lc, kind, noise, nlive, dlogz, rng):
    t, y, e, b, nb = Y.prep(lc); k = Y.NP[kind]; n = k + 2 * len(noise); rhi = max(lc["baseline"], 100.); X0, w = Y.columns(kind, t, [50.] * k); pv = np.r_[np.full(nb, .5), w] ** 2; Xt = np.zeros(len(w), bool)

    def pt(u):
        x = np.empty_like(u); x[:k] = [R._logu(v, PLO, PHI) for v in u[:k]]
        for i in range(len(noise)): x[k + 2 * i], x[k + 2 * i + 1] = R._logu(u[k + 2 * i], SLO, SHI), R._logu(u[k + 2 * i + 1], 1., rhi)
        V._band_prior(u, x, n, nb); return x

    def ll(x):
        j, sb = V._unpack(x, n, nb); C = [r for i, c in enumerate(noise) for r in G.coeffs(NOISE[c], x[k + 2 * i:k + 2 * i + 2])]
        return core(np.array(C), t, y, e * e, b, nb, np.asarray(j, float), np.asarray(sb, float), Y.columns(kind, t, x[:k])[0], Xt, pv)
    fit.ll = ll
    if not nlive: return pt
    _, eq, ess, z, er, nc, hit = R._run(R._safe(ll), pt, n + 2 * nb - 1, nlive, dlogz, 10 ** 7, rng); return dict(lnz=float(z), ess=float(ess), hit=bool(hit), pct=np.percentile(eq[:, :n], [2.5, 50, 97.5], axis=0).T.tolist())


def job(a):
    s, m, q, rep = a; t0 = time.time(); r = fit(X.lc_of(s), m, q, *((40, 5.) if X.FAST else (500, .1)), np.random.default_rng([111, rep, *map(ord, s + m + q)])) | dict(star=s, model=m, noise=q, rep=rep, secs=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{s}_{m}_{q}_{rep}.json").write_text(json.dumps(r)); return s, m, q, rep, round(r["lnz"], 2), r["hit"], round(r["secs"])


def check():
    s = "IRAS23304+6147"; lc = X.lc_of(s); rng = np.random.default_rng(5); t, y, e, b, nb = Y.prep(lc)
    for m in Y.NP:   # one term: the function used for test F; two terms: the general likelihood
        pt = fit(lc, m, "3", 0, 0, None); l1 = fit.ll; Y.fit(lc, m, 0, 0, None); l0 = Y.fit.ll; k = Y.NP[m]; x = [pt(rng.uniform(.05, .95, k + 2 + 2 * nb - 1)) for _ in range(10)]; d = max(abs(l1(v) - l0(v)) for v in x)
        pt = fit(lc, m, "33", 0, 0, None); d2 = 0
        for _ in range(8):
            v = pt(rng.uniform(.05, .95, k + 4 + 2 * nb - 1)); j, sb = V._unpack(v, k + 4, nb); c, p = Y.columns(m, t, v[:k]); K = terms.Matern32Term(sigma=v[k], rho=v[k + 1]) + terms.Matern32Term(sigma=v[k + 2], rho=v[k + 3]); d2 = max(d2, abs(fit.ll(v) - R.gp_linear_loglike(K, t, y, e, b, nb, j, sb, c, p)))
        print(m, "largest differences %.1e %.1e" % (d, d2)); assert max(d, d2) < 1e-5


if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else: X.pool(job, [(sys.argv[1], m, q, r) for m in Y.NP for q in ("5", "35") for r in (0, 1)])
