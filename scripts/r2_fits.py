#!/usr/bin/env python3
"""Revision R2: refits with full posterior samples saved.

Every model uses the unguided P in [15, 250] d prior (no GLS window), and otherwise the
locked priors and likelihoods of v3.7-v3.9:
  M2    stochastically driven damped oscillator (SHO)
  M4    Matern-3/2 red noise          M52  Matern-5/2 red noise (3-pole celerite2 form)
  M2RN  SHO + Matern-3/2 red noise
Columns: M2 [sigma, P, kappa], M4/M52 [sigma, rho], M2RN [sigma, P, kappa, sig_rn, rho_rn],
then per-band jitters and band scales.  kappa = 1/Q.

  python scripts/r2_fits.py real  [--workers N]
  python scripts/r2_fits.py mock  [--workers N]   (populations with known truth)
Finished fits are skipped, so an interrupted run can be restarted.
"""
import argparse, json, math, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v38_models as V
import v39_rn_models as R
import r2_fastgp as G
import celerite2
from celerite2 import terms
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm

ROOT = V.ROOT; OUT = ROOT / "results" / "revision_r2"
P37, CFG = V.P37, V.CFG
TN = truncnorm(0.0, CFG["kappa_max"] / CFG["kappa_sigma"], loc=0.0, scale=CFG["kappa_sigma"])
NCORE = {"M2": 3, "M4": 2, "M52": 2, "M2RN": 5}
STARS = ["AFGL2688", "IRAS04296+3429", "IRAS05113+1347", "IRAS05341+0852", "IRAS07134+1005", "IRAS19500-1709",
         "IRAS20000+3239", "IRAS21289+5815", "IRAS22223+4327", "IRAS22272+5435", "IRAS23304+6147", "IRASZ02229+6208"]


def kappa_ppf(u):
    """Closed form of TN.ppf: half-normal(0.5) truncated at 2 (four sigma)."""
    return 0.5 * float(ndtri(0.5 + min(max(u, 1e-9), 1 - 1e-9) * (ndtr(4.0) - 0.5)))


def mat52(sigma, rho, eps=0.005):
    w0 = math.sqrt(5.0) / rho; e2 = eps * eps; c0 = 2.0 / (3.0 * e2) + 2.0 / 3.0; s2 = sigma * sigma
    return terms.RealTerm(a=s2 * c0, c=w0) + terms.ComplexTerm(a=s2 * (1 - c0), b=s2 / eps, c=w0, d=eps * w0)


def kernel(m, x):
    if m == "M4": return terms.Matern32Term(sigma=x[0], rho=x[1])
    if m == "M52": return mat52(x[0], x[1])
    k = terms.SHOTerm(sigma=x[0], rho=x[1], Q=1.0 / max(x[2], 1e-6))
    return k if m == "M2" else k + terms.Matern32Term(sigma=x[3], rho=x[4])


def fit(lc, m, nlive, dlogz, maxcall, rng):
    t, y, err, b, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    n = NCORE[m]; slo, shi = CFG["sigma_bounds"]; rhi = max(lc["baseline"], 100.0)

    def pt(u):
        x = np.empty_like(u); x[0] = R._logu(u[0], slo, shi)
        if m in ("M4", "M52"): x[1] = R._logu(u[1], 1.0, rhi)
        else:
            x[1] = R._logu(u[1], CFG["p_min_cool"], CFG["p_max_cool"]); x[2] = kappa_ppf(u[2])
            if m == "M2RN": x[3], x[4] = R._logu(u[3], slo, shi), R._logu(u[4], 1.0, rhi)
        V._band_prior(u, x, n, nb); return x

    core = G.make_ll(lc)

    @R._safe
    def ll(x):
        j, s = V._unpack(x, n, nb); return core(m, x, j, s)

    _, eq, ess, lnz, e, nc, hit = R._run(ll, pt, n + 2 * nb - 1, nlive, dlogz, maxcall, rng)
    return dict(samples=eq.astype(np.float32), lnz=lnz, lnz_err=e, ess=ess, ncall=nc, hit=hit)


def real_lc(c):
    import pandas as pd
    row = pd.read_csv(V.DELIV_DIR / "results" / "cool_sample_results.csv").set_index("canon").loc[c]
    return V.load_locked_lc(c, str(row["detrend_used"]))


# mock populations: ln Q ~ N(mu, s) truncated to Q > 0.5, ten Valparaiso cadences
MOCK = {d + str(k): v for k in range(10) for d, v in {"A": (0.5, 0.3, 1.0), "B": (1.2, 0.3, 1.0), "C": (0.8, 0.7, 1.0), "D": (0.8, 0.4, 0.5)}.items()}  # mu, s, f_osc
VALPO = [s for s in STARS if s not in ("IRAS20000+3239", "IRAS21289+5815")]


def mock_lc(pop, c):
    mu, s, f = MOCK[pop]; i = VALPO.index(c)
    rng = np.random.default_rng([20261223, ord(pop[0]), int(pop[1:]), i]); lc = real_lc(c)
    while True:
        q = math.exp(rng.normal(mu, s))
        if q > 0.5: break
    osc = (i % 2 == 0) if f < 1 else True
    P = math.exp(rng.normal(math.log(80), 0.4)); P = min(max(P, 25), 200); sig = math.exp(rng.normal(math.log(0.05), 0.4))
    rho = math.exp(rng.uniform(math.log(15), math.log(100)))
    k = terms.SHOTerm(sigma=sig, rho=P, Q=q) if osc else terms.Matern32Term(sigma=sig, rho=rho)
    gp = celerite2.GaussianProcess(k, mean=0.0); gp.compute(lc["t"], diag=np.full(len(lc["t"]), 1e-10))
    sb = np.ones(lc["n_bands"]); sb[1:] = 0.78
    y = sb[lc["b_idx"]] * P37.draw_gp_sample(gp, len(lc["t"]), rng) + rng.normal(0, np.hypot(lc["err"], float(os.environ.get("SIM_JIT", 0.01))))
    return dict(lc, y=y), dict(osc=osc, Q=q, P=P, sigma=sig, rho=rho)


def work(a):
    kind, tag, c, m = a; t0 = time.time(); warnings.filterwarnings("ignore")
    rng = np.random.default_rng([7, abs(hash(0)) % 7, *map(ord, tag + c + m)])
    if kind == "real": lc, truth, cfg, d = real_lc(c), {}, (350, 0.1, 5_000_000), OUT / "posteriors"
    else: (lc, truth), cfg, d = mock_lc(tag, c), (130, 0.3, 1_000_000), OUT / "mock"
    r = fit(lc, m, *cfg, rng); r.update({"truth_" + k: v for k, v in truth.items()})
    np.savez_compressed(d / f"{tag}_{c}_{m}.npz", secs=time.time() - t0, **r)
    return f"{tag} {c} {m} lnz={r['lnz']:.2f} ess={r['ess']:.0f} hit={r['hit']} {time.time()-t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=["real", "mock"]); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0); A = ap.parse_args()
    if A.part == "real": T = [("real", "real", c, m) for m in ("M2", "M4", "M52", "M2RN") for c in (VALPO if m == "M2RN" else STARS)]; d = OUT / "posteriors"
    else: T = [("mock", p, c, m) for p in MOCK for c in VALPO for m in ("M2", "M4")]; d = OUT / "mock"
    (OUT / "posteriors").mkdir(parents=True, exist_ok=True); (OUT / "mock").mkdir(exist_ok=True)
    T = [a for a in T if not (d / f"{a[1]}_{a[2]}_{a[3]}.npz").exists()]
    i, n = map(int, A.shard.split("/")); T = T[i::n]; T = T[: A.limit] if A.limit else T; print(len(T), "fits", flush=True)
    with ProcessPoolExecutor(A.workers) as ex:
        for f in as_completed([ex.submit(work, a) for a in T]): print(f.result(), flush=True)
