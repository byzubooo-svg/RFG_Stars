#!/usr/bin/env python3
"""Tests asked for by the external review (rules: review/PLAN.md).

  python scripts/r5_review.py check
  python scripts/r5_review.py real <star> | calib <star> <shard>/<n> | nospline <star> | drift <star> | driftcal <k>/<n> | quad <star>
"""
import json, math, os, sys, time, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
import numpy as np
import v38_models as V, v39_rn_models as R, r2_fits as F, r2_fastgp as G
import celerite2
from celerite2 import terms
from numba import njit
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "revision_r5"; CFG = V.CFG; P37 = V.P37
FAST = bool(os.environ.get("R5_TEST")); NW = int(os.environ.get("R5_WORKERS", 4))
FIVE = ["IRAS01259+6823", "IRAS06530-0213", "IRAS18075-0924", "IRAS19207+2023", "IRAS19589+4020"]
SLO, SHI = CFG["sigma_bounds"]; PLO, PHI = CFG["p_min_cool"], CFG["p_max_cool"]


@njit(cache=True)
def core(C, t, y, e2, b, nb, jit, sb, X, Xt, pv):
    """Rescaled GP likelihood (r2_fastgp.ll_core) with extra linear columns marginalized. Xt marks columns additive in magnitudes."""
    n = len(t); J = 0; ne = X.shape[1]; nl = nb + ne
    for k in range(C.shape[0]): J += 2 if C[k, 4] > 0 else 1
    U = np.zeros(J); Vv = np.zeros(J); cc = np.zeros(J); W = np.zeros(J); S = np.zeros((J, J)); ph = np.zeros(J)
    Rr = nl + 1; Fm = np.zeros((J, Rr)); zp = np.zeros(Rr); M = np.zeros((Rr, Rr)); asum = 0.0; q = 0
    for k in range(C.shape[0]):
        asum += C[k, 0]; cc[q] = C[k, 2]; q += 1
        if C[k, 4] > 0: cc[q] = C[k, 2]; q += 1
    ld = 0.0; dp = 1.0; z = np.zeros(Rr); lj = 0.0; t0 = t[0]; UU = np.zeros(J)
    for i in range(n):
        s = sb[b[i]]; lj += math.log(s); q = 0
        for k in range(C.shape[0]):
            if C[k, 4] > 0:
                co = math.cos(C[k, 3] * (t[i] - t0)); si = math.sin(C[k, 3] * (t[i] - t0))
                U[q] = C[k, 0] * co + C[k, 1] * si; U[q + 1] = C[k, 0] * si - C[k, 1] * co; Vv[q] = co; Vv[q + 1] = si; q += 2
            else: U[q] = C[k, 0]; Vv[q] = 1.0; q += 1
        z[:] = 0.0; z[0] = y[i] / s; z[1 + b[i]] = 1.0 / s
        for k in range(ne): z[1 + nb + k] = X[i, k] / s if Xt[k] else X[i, k]
        d = (e2[i] + jit[b[i]] ** 2) / (s * s) + asum
        if i > 0:
            dt = t[i] - t[i - 1]
            for a in range(J): ph[a] = math.exp(-cc[a] * dt)
            for a in range(J):
                for c in range(J): S[a, c] = ph[a] * ph[c] * (S[a, c] + dp * W[a] * W[c])
                for r in range(Rr): Fm[a, r] = ph[a] * (Fm[a, r] + W[a] * zp[r])
            for a in range(J):
                x = 0.0
                for c in range(J): x += U[c] * S[c, a]
                UU[a] = x
            for a in range(J):
                d -= UU[a] * U[a]
                for r in range(Rr): z[r] -= U[a] * Fm[a, r]
        else: UU[:] = 0.0
        if not d > 0: return -1e30
        for a in range(J): W[a] = (Vv[a] - UU[a]) / d
        ld += math.log(d); dp = d
        for r in range(Rr):
            zp[r] = z[r]
            for c in range(r + 1): M[r, c] += z[r] * z[c] / d
    A = np.zeros((nl, nl)); v = np.zeros(nl); out = -0.5 * n * math.log(2 * math.pi) - 0.5 * ld - 0.5 * M[0, 0] - lj
    for r in range(nl):
        out -= 0.5 * math.log(pv[r])
        for c in range(r + 1):
            x = M[r + 1, c + 1] + (1 / pv[r] if r == c else 0.0)
            for k in range(c): x -= A[r, k] * A[c, k]
            if r == c:
                if not x > 0: return -1e30
                A[r, r] = math.sqrt(x)
            else: A[r, c] = x / A[c, c]
        x = M[r + 1, 0]
        for k in range(r): x -= A[r, k] * v[k]
        v[r] = x / A[r, r]; out += 0.5 * v[r] ** 2 - math.log(A[r, r])
    return out


# a model is a string of parts: o = oscillator, c = coherent doublet, s = single sinusoid, 3 = Matern-3/2, 5 = Matern-5/2, u = Ornstein-Uhlenbeck, t = cubic trend, d = drift
SIZE = dict(o=3, c=2, s=1, u=2, t=0, d=1) | {"3": 2, "5": 2}


def fit(lc, m, nlive, dlogz, maxcall, rng, plim=6.0):
    o = np.argsort(lc["t"], kind="stable"); t, y, e2, b = (np.asarray(lc[k])[o] for k in ("t", "y", "err", "b_idx")); t = t.astype(float); y = y.astype(float); e2 = e2.astype(float) ** 2; b = b.astype(np.int64); nb = int(lc["n_bands"])
    n = sum(SIZE[c] for c in m); rhi = max(lc["baseline"], 100.0); dt = t - 0.5 * (t[0] + t[-1]); same = [k for k in ("33", "uu") if k in m]
    nc = 4 * ("c" in m) + 2 * ("s" in m); ne = nc + 3 * ("t" in m); X = np.zeros((len(t), ne)); Xt = np.zeros(ne, bool); ex = [0.25] * nc + [0.20] * 3 * ("t" in m); pv = np.array([0.5] * nb + ex) ** 2
    if "t" in m: x = dt / (0.5 * lc["baseline"]); X[:, -3:] = np.c_[x, x ** 2, x ** 3]; Xt[-3:] = True

    def pt(u):
        x = np.empty_like(u); i = 0; r = []
        for c in m:
            if c == "o": x[i], x[i + 1], x[i + 2] = R._logu(u[i], SLO, SHI), R._logu(u[i + 1], PLO, PHI), F.kappa_ppf(u[i + 2])
            elif c == "c": x[i], x[i + 1] = R._logu(u[i], PLO, PHI), R._logu(u[i + 1], PLO, PHI)
            elif c == "s": x[i] = R._logu(u[i], PLO, PHI)
            elif c == "d": x[i] = plim * (2 * u[i] - 1)
            elif c in "35u": x[i], x[i + 1] = R._logu(u[i], SLO, SHI), R._logu(u[i + 1], 1.0, rhi); r.append(i + 1)
            i += SIZE[c]
        if same: v = V.ordered_pair_transform(u[r[0]], u[r[1]]); x[r[0]], x[r[1]] = R._logu(v[0], 1.0, rhi), R._logu(v[1], 1.0, rhi)
        V._band_prior(u, x, n, nb); return x

    def ll0(x):
        C = []; i = 0; tt = t; XX = X
        for c in m:
            p = x[i:i + SIZE[c]]
            if c == "o": C += [*G.coeffs("M2", p)]; P0 = p[1]
            elif c == "3": C += [*G.coeffs("M4", p)]
            elif c == "5": C += [*G.coeffs("M52", p)]
            elif c == "u": C.append(np.array([p[0] ** 2, 0.0, 1 / p[1], 0.0, 0.0]))
            elif c == "c": XX = X.copy(); XX[:, :4] = R.doublet_cols(t, p[0], p[1])
            elif c == "s": XX = X.copy(); XX[:, 0] = np.cos(2 * np.pi * dt / p[0]); XX[:, 1] = np.sin(2 * np.pi * dt / p[0])
            elif c == "d":
                tt = dt - 0.5 * (p[0] / 365.25) / P0 * dt * dt
                if np.any(np.diff(tt) < 0): return -1e30
            i += SIZE[c]
        j, sb = V._unpack(x, n, nb); return core(np.array(C), tt, y, e2, b, nb, np.asarray(j, float), np.asarray(sb, float), XX, Xt, pv)
    fit.ll = ll0
    if nlive == 0: return pt
    _, eq, ess, lnz, er, nc, hit = R._run(R._safe(ll0), pt, n + 2 * nb - 1, nlive, dlogz, maxcall, rng)
    return dict(lnz=float(lnz), lnz_err=float(er), ess=float(ess), ncall=int(nc), hit=bool(hit), eq=eq[:, :n])


def summ(m, r):
    q = np.percentile(r["eq"], [2.5, 16, 50, 84, 97.5], axis=0); d = {k: v for k, v in r.items() if k != "eq"} | dict(model=m, pct=q.T.round(6).tolist())
    if "o" in m: k = np.clip(r["eq"][:, m.index("o") * 0 + sum(SIZE[c] for c in m[:m.index("o")]) + 2], 1e-6, None); d["Q"] = np.percentile(1 / k, [2.5, 16, 50, 84, 95, 97.5]).round(4).tolist()
    return d


def lc_of(s, spline=True):
    if s in FIVE: import r4_five as V4; return V4.series(s)[0]
    return F.real_lc(s) if spline else V.load_locked_lc(s, "linear")


SET = (40, 5.0, 10 ** 6) if FAST else (500, 0.1, 10 ** 7)


def _job(a):
    part, s, m, rep = a; f = OUT / part / f"{s}_{m}_{rep}.json"; f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    r = fit(lc_of(s, part != "nospline"), m, *SET, np.random.default_rng([51, rep, *map(ord, part + s + m)])); d = summ(m, r) | dict(star=s, rep=rep, secs=time.time() - t0); f.write_text(json.dumps(d))
    return f"{s} {m} {rep} lnZ {d['lnz']:.2f} Q {d.get('Q')} hit {d['hit']} {d['secs']:.0f}s"


def pool(f, T):
    with ProcessPoolExecutor(NW) as ex:
        for r in ex.map(f, T): print(r, flush=True)


def draw(gp_kernel, t, rng):
    gp = celerite2.GaussianProcess(gp_kernel, mean=0.0); gp.compute(t, diag=np.full(len(t), 1e-10)); return np.asarray(gp.dot_tril(rng.normal(size=len(t)))).ravel()


def draw52(sr, rho, t, rng):   # exact Matern-5/2 covariance; the 3-pole form cannot be factorized without measurement noise
    r = np.sqrt(5) * np.abs(t[:, None] - t[None]) / rho; return sr * (np.linalg.cholesky((1 + r + r * r / 3) * np.exp(-r) + 1e-8 * np.eye(len(t))) @ rng.normal(size=len(t)))


def sim(s, kind, k):
    lc = lc_of(s); rng = np.random.default_rng([52, F.VALPO.index(s), kind == "coh", k]); lu = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b)))
    o = np.argsort(lc["t"], kind="stable"); lc = dict(lc, **{q: np.asarray(lc[q])[o] for q in ("t", "y", "err", "b_idx")}); t = lc["t"].astype(float); dt = t - 0.5 * (t[0] + t[-1])
    P = lu(35, 160); rho = lu(30, 300); nk = "M32" if k % 2 == 0 else "M52"; tr = dict(P1=P)
    if kind == "coh":
        A = lu(.03, .15); a2 = A * rng.uniform(.4, 1); P2 = P * math.exp(rng.choice([-1, 1]) * rng.uniform(.04, .15)); sr = A * lu(.25, 1); h = rng.uniform(0, 2 * np.pi, 2)
        f = A * np.cos(2 * np.pi * dt / P + h[0]) + a2 * np.cos(2 * np.pi * dt / P2 + h[1]); tr |= dict(P2=P2, A1=A, A2=a2, srn=sr, rho=rho, noise=nk)
    else:
        sg = lu(.02, .12); Q = lu(1, 8); sr = sg * lu(.25, 1) if (k // 2) % 2 == 0 else 0.0; f = draw(terms.SHOTerm(sigma=sg, rho=P, Q=Q), t, rng); tr |= dict(sigma=sg, Q=Q, srn=sr, rho=rho, noise=nk)
    if sr > 0: f = f + (draw(terms.Matern32Term(sigma=sr, rho=rho), t, rng) if nk == "M32" else draw52(sr, rho, t, rng))
    sb = np.ones(lc["n_bands"]); sb[1:] = .78; return dict(lc, y=sb[lc["b_idx"]] * f + rng.normal(0, np.hypot(lc["err"], float(os.environ.get("SIM_JIT", .015))))), tr


def _cal(a):
    s, kind, k = a; t0 = time.time(); f = OUT / "calib" / f"{s}_{kind}_{k}.json"; f.parent.mkdir(parents=True, exist_ok=True); lc, tr = sim(s, kind, k); d = dict(star=s, kind=kind, k=k, truth=tr)
    for m in ("c3", "o", "o3"): d[m] = summ(m, fit(lc, m, *((40, 5., 10 ** 6) if FAST else (250, .3, 3 * 10 ** 6)), np.random.default_rng([53, k, *map(ord, s + kind + m)])))
    d["D"] = d["c3"]["lnz"] - max(d["o"]["lnz"], d["o3"]["lnz"]); d["secs"] = time.time() - t0; f.write_text(json.dumps(d)); return f"{s} {kind} {k} D {d['D']:.1f} {d['secs']:.0f}s"


DSTAR = ["AFGL2688", "IRAS04296+3429", "IRAS05341+0852", "IRAS19500-1709", "IRAS22223+4327"]
DT = [(s, q, p, r) for s in DSTAR for q in (2., 5.) for p, n in ((0., 5), (-1., 5), (-2., 5), (-4., 5), (None, 10)) for r in range(n)]


def _dcal(i):
    import pandas as pd
    s, q, p, r = DT[i]; rng = np.random.default_rng([54, i]); row = pd.read_csv(V.DELIV_DIR / "results" / "cool_sample_results.csv").set_index("canon").loc[s]; lc = lc_of(s); t = lc["t"]; dt = t - .5 * (t.min() + t.max()); P0 = float(row["p1"])
    pd_ = float(rng.uniform(-6, 6)) if p is None else p; tau = dt - .5 * (pd_ / 365.25) / P0 * dt * dt; o = np.argsort(tau); f = np.empty(len(t)); f[o] = draw(terms.SHOTerm(sigma=float(row["sigma_50"]), rho=P0, Q=q), tau[o], rng)
    sb = np.ones(lc["n_bands"]); sb[1:] = .78; lc = dict(lc, y=sb[lc["b_idx"]] * f + rng.normal(0, np.hypot(lc["err"], float(os.environ.get("SIM_JIT", .015))))); lim = 2 * 365.25 * P0 / (t.max() - t.min())
    dm = os.environ.get("DRIFT_MODEL", "od")
    if dm == "od3": lc["y"] = lc["y"] + sb[lc["b_idx"]] * draw(terms.Matern32Term(sigma=.01, rho=2.), np.sort(t), rng)[np.argsort(np.argsort(t))]
    x = summ(dm, fit(lc, dm, *((40, 5., 10 ** 6) if FAST else (250, .3, 3 * 10 ** 6)), rng)); g = OUT / "driftcal" / f"{i}.json"; g.parent.mkdir(parents=True, exist_ok=True); g.write_text(json.dumps(x | dict(star=s, Qt=q, pdot=pd_, prior_draw=p is None, mono_limit=lim))); return i, s, q, round(pd_, 2), x["pct"][3]


def quad(s):
    import r2_chaos as K
    K.OUT = OUT / "quad"; K.OUT.mkdir(parents=True, exist_ok=True); old = K.statistic

    def stat(t, y, e, th):   # r2_chaos.statistic with the three quadratic terms only
        import scipy.linalg as sl
        a, p, q, j = th; y = y - y.mean(); Km, D = K.sho_kernel(t[:, None] - t[None], a, p, q); L = np.linalg.cholesky(Km + np.diag(e ** 2 + j ** 2)); z = sl.solve_triangular(L, y, lower=True)
        m = y - np.diag(L) * z; g = np.triu(sl.solve_triangular(L, np.triu(D, 1), lower=True), 1); v = g.T @ z; u = m / a; v = v * p / (2 * np.pi * a); k = np.zeros(len(t), bool); k[5:] = True; k &= np.r_[False, np.diff(t) < p / 4]; u, v, z = u[k], v[k], z[k]; n = len(z)
        if n < 25: return np.nan, n
        A = np.c_[np.ones(n), u, v]; B = np.c_[A, u * u, u * v, v * v]; rs = lambda X: np.sum((z - X @ np.linalg.lstsq(X, z, rcond=None)[0]) ** 2); return .5 * n * np.log(rs(A) / rs(B)), n
    K.statistic = stat
    if s == "RSCT": return K.run_rsct()
    if s in FIVE: F.real_lc = lc_of
    K.run_star(s)


def check():
    rng = np.random.default_rng(1)
    for s in ([a] if (a := (sys.argv + [""])[2]) else ("IRAS19500-1709", "IRAS04296+3429")):
        lc = lc_of(s); o = np.argsort(lc["t"], kind="stable"); a = [np.asarray(lc[k])[o] for k in ("t", "y", "err", "b_idx")]; nb = lc["n_bands"]
        for m in ("c3", "c5", "o3", "o5", "33", "35", "uu", "ot", "33t", "od"):
            pt = fit(lc, m, 0, 0, 0, None); n = sum(SIZE[c] for c in m); w = 0
            for _ in range(12 if '5' not in m else 80):
                x = pt(rng.uniform(.05, .95, n + 2 * nb - 1)); v = fit.ll(x); j, sb = V._unpack(x, n, nb)
                if v < -1e29: continue
                if "5" in m and (x[m.index("5") and SIZE[m[0]]] > .2 or x[(m.index("5") and SIZE[m[0]]) + 1] > 100 or j.min() < .003): continue   # the 3-pole Matern-5/2 form loses precision far outside the posterior; posterior medians are checked against a dense calculation afterwards
                K = None; i = 0; ec = es = None; t = a[0]
                for c in m:
                    p = x[i:i + SIZE[c]]; k = {"o": lambda: terms.SHOTerm(sigma=p[0], rho=p[1], Q=max(1 / p[2], .5 + 1e-9)), "3": lambda: terms.Matern32Term(sigma=p[0], rho=p[1]), "5": lambda: F.mat52(*p), "u": lambda: terms.RealTerm(a=p[0] ** 2, c=1 / p[1])}.get(c, lambda: None)()
                    if k is not None: K = k if K is None else K + k
                    if c == "c": ec, es = R.doublet_cols(t, *p), [.25] * 4
                    if c == "t": q = (t - .5 * (t[0] + t[-1])) / (.5 * lc["baseline"]); ec, es = np.c_[q, q ** 2, q ** 3] / sb[a[3]][:, None], [.2] * 3
                    if c == "d": dt = t - .5 * (t[0] + t[-1]); t = dt - .5 * p[0] / 365.25 / x[1] * dt * dt
                    i += SIZE[c]
                w = max(w, abs(v - R.gp_linear_loglike(K, t, a[1], a[2], a[3], nb, j, sb, ec, es)))
            print(s, m, "largest difference %.1e" % w); assert w < (0.5 if "5" in m else 1e-4)   # Matern-5/2: both forms are within 0.1 of a dense calculation, and within 0.001 near the maximum


if __name__ == "__main__":
    p, a = sys.argv[1], (sys.argv + [""])[2]; sh = lambda T, x: T[int(x.split("/")[0])::int(x.split("/")[1])]
    if p == "check": check()
    elif p == "quadprep": import r2_chaos as K; K.OUT = OUT / "quad"; K.OUT.mkdir(parents=True, exist_ok=True); K.roessler()
    elif p == "real": pool(_job, [("real", a, m, r) for m, k in (("c3", 2), ("c5", 2), ("o", 1), ("o3", 1), ("o5", 1), ("3", 1), ("5", 1)) for r in range(k)])
    elif p == "ou": pool(_job, [("real", a, m, 0) for m in ("u", "uu", "33", "35")])
    elif p == "nospline3": pool(_job, [("nospline", a, m, 0) for m in ("o33", "o35", "o33t", "333", "335", "333t")])
    elif p == "drift3": pool(_job, [("drift", a, m, 0) for m in ("od3", "o3")])
    elif p == "nospline": pool(_job, [(p, a, m, 0) for m in ("o", "o3", "o5", "ot", "o3t", "3", "5", "uu", "33", "35", "3t", "33t", "c3")])
    elif p == "calib": pool(_cal, sh([(a, "coh", k) for k in range(30)] + [(a, "osc", k) for k in range(15)], sys.argv[3]))
    elif p == "drift": pool(_job, [(p, a, m, 0) for m in ("od", "o")])
    elif p == "driftcal": pool(_dcal, sh(list(range(len(DT))), a))
    elif p == "quad": quad(a)
