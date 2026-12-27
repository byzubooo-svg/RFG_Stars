#!/usr/bin/env python3
"""Single coherent mode, and two noise components on both sides (rules: review/PLAN.md, L).
  python scripts/r10_two_noise.py check | <star> | samples <star> | sim <k>/<n>      (samples and sim: PLAN, M)"""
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


def samples(a):
    s, m = a; r = X.fit(X.lc_of(s), m, *X.SET, np.random.default_rng([102, *map(ord, s + m)])); q = r["eq"]; k = np.random.default_rng(0).permutation(len(q))[:8000]
    p = OUT / "samples"; p.mkdir(parents=True, exist_ok=True); np.savez_compressed(p / f"{s}_{m}.npz", samples=q[k].astype(np.float32), lnz=r["lnz"], hit=r["hit"]); return s, m, round(r["lnz"], 2), X.summ(m, r)["Q"]


def sim(k):
    s = "IRAS22223+4327"; t0 = time.time(); lc = X.lc_of(s); o = np.argsort(lc["t"], kind="stable"); t, e, b = (np.asarray(lc[q])[o] for q in ("t", "err", "b_idx")); nb = lc["n_bands"]; rng = np.random.default_rng([103, k]); lu = lambda a, c: float(np.exp(rng.uniform(np.log(a), np.log(c))))
    d = t - .5 * (t[0] + t[-1]); P = lu(70, 110); A = lu(.025, .06); h = rng.uniform(0, 2 * np.pi, 2); f = A * np.cos(2 * np.pi * d / P + h[0]); tr = dict(P1=P, A1=A, modes=1 + k % 2)
    if k % 2: P2 = P * float(np.exp(rng.choice([-1, 1]) * rng.uniform(.04, .15))); A2 = A * rng.uniform(.4, 1); f = f + A2 * np.cos(2 * np.pi * d / P2 + h[1]); tr |= dict(P2=P2, A2=float(A2))
    f = f + X.draw(terms.Matern32Term(sigma=.006, rho=1.1), t, rng) + (X.draw(terms.Matern32Term(sigma=.038, rho=22.), t, rng) if (k // 2) % 2 == 0 else X.draw52(.038, 22., t, rng)); sb = np.ones(nb); sb[1:] = .78
    L = dict(lc, t=t, err=e, b_idx=b, y=sb[b] * f + rng.normal(0, np.hypot(e, .006))); r = dict(k=k, truth=tr, hit=False)
    for m in ("s33", "s35", "c33", "c35", "o3", "o5", "o33", "o35"): q = X.fit(L, m, *((40, 5., 10 ** 6) if X.FAST else (250, .3, 10 ** 7)), np.random.default_rng([104, k, *map(ord, m)])); r[m] = float(q["lnz"]); r["hit"] |= bool(q["hit"])
    r["D_all"] = max(r[m] for m in ("s33", "s35", "c33", "c35")) - max(r[m] for m in ("o3", "o5", "o33", "o35")); r["secs"] = time.time() - t0; p = OUT / "sim22223"; p.mkdir(parents=True, exist_ok=True); (p / f"{k}.json").write_text(json.dumps(r)); return k, tr["modes"], round(r["D_all"], 1), round(r["secs"])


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
    elif sys.argv[1] == "samples": X.pool(samples, [(sys.argv[2], m) for m in ("o33", "o35")])
    elif sys.argv[1] == "sim": a, n = map(int, sys.argv[2].split("/")); X.pool(sim, range(a, 40, n))
    else: X.pool(job, [(sys.argv[1], m, r) for m in MODELS for r in (0, 1)])
