#!/usr/bin/env python3
"""Single coherent mode, and two noise components on both sides (rules: review/PLAN.md, L).
  python scripts/r10_two_noise.py check | <star>"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import r5_review as X
from r5_review import R, F, V, terms
OUT = X.ROOT / "results/revision_r10"; MODELS = ("s3", "s5", "s33", "s35", "c33", "c35", "o33", "o35")


def job(a):
    s, m, rep = a; t0 = time.time(); r = X.summ(m, X.fit(X.lc_of(s), m, *X.SET, np.random.default_rng([101, rep, *map(ord, s + m)]))) | dict(star=s, rep=rep, secs=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{s}_{m}_{rep}.json").write_text(json.dumps(r)); return s, m, rep, round(r["lnz"], 2), r["hit"], round(r["secs"])


def check():
    s = "IRAS23304+6147"; lc = X.lc_of(s); o = np.argsort(lc["t"], kind="stable"); t, y, e, b = (np.asarray(lc[k])[o] for k in ("t", "y", "err", "b_idx")); nb = lc["n_bands"]; rng = np.random.default_rng(3); d = t - .5 * (t[0] + t[-1])
    for m in ("s3", "s33", "c33"):
        pt = X.fit(lc, m, 0, 0, 0, None); n = sum(X.SIZE[c] for c in m); w = 0; k0 = X.SIZE[m[0]]
        for _ in range(15):
            x = pt(rng.uniform(.05, .95, n + 2 * nb - 1)); j, sb = V._unpack(x, n, nb); k = terms.Matern32Term(sigma=x[k0], rho=x[k0 + 1])
            if m.endswith("33"): k = k + terms.Matern32Term(sigma=x[k0 + 2], rho=x[k0 + 3])
            c = np.column_stack([f(2 * np.pi * d / p) for p in x[:k0] for f in (np.cos, np.sin)]); w = max(w, abs(X.fit.ll(x) - R.gp_linear_loglike(k, t, y, e, b, nb, j, sb, c, np.full(c.shape[1], .25))))
        print(m, "largest difference %.1e" % w); assert w < 1e-5


if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else: X.pool(job, [(sys.argv[1], m, r) for m in MODELS for r in (0, 1)])
