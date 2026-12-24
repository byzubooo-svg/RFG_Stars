#!/usr/bin/env python3
"""Fit the five stars missed by the original ZTF query (plan and rules: five/PLAN.md).

  python scripts/r4_five.py prepare <dir with pilot light curves>
  python scripts/r4_five.py primary|rn|free|chaos|red2|tail <star>      python scripts/r4_five.py pop <dir with the paper's posteriors>
"""
import json, os, shutil, sys, time, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; LC = ROOT / "five" / "lcs"; OUT = ROOT / "results" / "revision_r4"; POST = OUT / "posteriors"
META = {"IRAS01259+6823": (22.3892, 68.6547), "IRAS06530-0213": (103.882083, -2.290833), "IRAS18075-0924": (272.562917, -9.392778), "IRAS19207+2023": (290.732917, 20.481944), "IRAS19589+4020": (300.17875, 40.485833)}
FAST = bool(os.environ.get("R4_TEST"))


def prepare(src):
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    LC.mkdir(parents=True, exist_ok=True)
    for s, (ra, de) in META.items():
        d = pd.read_parquet(Path(src) / f"{s}.parquet"); d = d[d.survey == "ZTF"].sort_values(["band", "t"]); c = SkyCoord(ra * u.deg, de * u.deg); t = Time(d.t.values, format="jd", scale="utc")
        loc = __import__("astropy.coordinates", fromlist=["EarthLocation"]).EarthLocation.from_geodetic(-116.8650 * u.deg, 33.3564 * u.deg, 1712 * u.m)
        b = (t.tdb + (t.light_travel_time(c, "barycentric", location=loc) - t.light_travel_time(c, "heliocentric", location=loc))).jd
        pd.DataFrame(dict(t=b, mag=d.mag.values, err=d.err.values, band=d.band.values, source="ZTF_DR24")).to_parquet(LC / f"{s}.parquet", index=False); print(s, len(d), "max shift %.1f s" % (np.abs(b - d.t.values).max() * 86400))


def series(s):
    """Light curve and period seeds, with the pipeline's own rule for the detrending."""
    import v38_models as V
    P, C = V.P37, V.CFG; raw = pd.read_parquet(LC / f"{s}.parquet"); lc = P.clean_and_detrend(raw, mode="linear"); k = P.gls_prewhiten_seeds(lc, C["p_min_cool"], C["p_max_cool"])
    assert lc["baseline"] >= C["min_baseline_periods"] * k["p1"], "fails the five-cycle cut"
    if k["has_slow_power"]: lc = P.clean_and_detrend(raw, mode="spline500"); k = P.gls_prewhiten_seeds(lc, C["p_min_cool"], C["p_max_cool"])
    return lc, k


def primary(s):
    import v38_models as V
    P = V.P37; P.CKPT_DIR = OUT / "primary"; P.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if FAST: P.CONFIG.update(nlive_real=40, dlogz_real=5., nlive_rob=40, dlogz_rob=5., wwz_n_mc=10, ep_n_realizations=3)
    r = P.analyze_single_cool_star((s, pd.read_parquet(LC / f"{s}.parquet"), {"target": s})); assert r is not None
    print({k: r[k] for k in ("target", "n_obs", "bands", "detrend_used", "p1", "Q_50", "dlnz_M1_M2", "dlnz_M2_M4", "runtime_s")})


def _rn(a):
    import v38_models as V, v39_rn_models as R
    s, m = a; lc, k = series(s); g = V.CFG; n, dz = (40, 5.) if FAST else (g["nlive_real"], g["dlogz_real"]); rng = np.random.default_rng([41, *map(ord, s + m)]); t0 = time.time()
    r = V.fit_m1h_seeded(lc, k, n, dz, 5_000_000, rng) if m == "M1H" else {"M1RN": R.fit_m1rn, "M2RN": R.fit_m2rn}[m](lc, k, n, dz, g["maxcall_real"], rng)
    r = {a: (b if isinstance(b, (int, bool, str)) else float(b)) for a, b in r.items() if np.ndim(b) == 0} | dict(star=s, model=m, p1_seed=k["p1"], p2_seed=k["p2"], secs=time.time() - t0)
    (OUT / "rn").mkdir(parents=True, exist_ok=True); (OUT / "rn" / f"{s}_{m}.json").write_text(json.dumps(r, indent=1)); return s, m, r["lnz"], round(r["secs"])


def _free(a):
    import r2_fits as F
    s, m = a; lc, _ = series(s); rng = np.random.default_rng([7, *map(ord, "real" + s + m)]); t0 = time.time(); r = F.fit(lc, m, *((40, 5., 10 ** 6) if FAST else (350, 0.1, 5_000_000)), rng)
    POST.mkdir(parents=True, exist_ok=True); np.savez_compressed(POST / f"real_{s}_{m}.npz", secs=time.time() - t0, **r); return s, m, r["lnz"], r["ess"], r["hit"], round(time.time() - t0)


def _red2(a):
    """Two-component red noise with no oscillation: the fair null for oscillator plus red noise (added after the first results)."""
    import v38_models as V, v39_rn_models as R, r2_fits as F
    s, m = a; lc, _ = series(s); g = V.CFG; nb = lc["n_bands"]; lo, hi = g["sigma_bounds"]; top = max(lc["baseline"], 100.0); n, dz = (40, 5.) if FAST else (350, 0.1); rng = np.random.default_rng([43, *map(ord, s + m)]); t0 = time.time()
    if m == "2OU": r = V.fit_m4_2ou(lc, n, dz, 5_000_000, rng); z, ess, hit, md = r["lnz"], r["ess"], r["hit_maxcall"], [r[k] for k in ("sig1_50", "rho1_50", "sig2_50", "rho2_50")]
    else:
        second = {"M4M4": lambda a, b: F.terms.Matern32Term(sigma=a, rho=b), "M4M52": F.mat52}[m]

        def pt(u):
            x = np.empty_like(u); x[0], x[2] = R._logu(u[0], lo, hi), R._logu(u[2], lo, hi)
            v = V.ordered_pair_transform(u[1], u[3]) if m == "M4M4" else (u[1], u[3])
            x[1], x[3] = R._logu(v[0], 1.0, top), R._logu(v[1], 1.0, top); V._band_prior(u, x, 4, nb); return x

        @R._safe
        def ll(x):
            j, sb = V._unpack(x, 4, nb); return R.gp_linear_loglike(F.terms.Matern32Term(sigma=x[0], rho=x[1]) + second(x[2], x[3]), lc["t"], lc["y"], lc["err"], lc["b_idx"], nb, j, sb)
        _, eq, ess, z, _, _, hit = R._run(ll, pt, 4 + 2 * nb - 1, n, dz, 5_000_000, rng); md = np.median(eq[:, :4], 0).tolist()
    (OUT / "red2").mkdir(parents=True, exist_ok=True); (OUT / "red2" / f"{s}_{m}.json").write_text(json.dumps(dict(star=s, model=m, lnz=float(z), ess=float(ess), hit=bool(hit), median=md, secs=time.time() - t0), indent=1)); return s, m, float(z), md


def tail(s):
    """Fraction of R Sct-like and Roessler signals on this cadence that look as linear as the data."""
    import r2_fits as F, r2_chaos as X
    F.real_lc = lambda c: series(c)[0]; rng = np.random.default_rng(5); t, y, e, p = X.star_series(s); t, y, e = X.bin_series(t, y, e, p / 16); th, _ = X.fit_sho(t, y, e, p); T = X.statistic(t, y, e, th)[0]; r = dict(star=s, T=float(T))
    for k in ("rsct", "roessler"):
        v = [X.statistic(*a, X.fit_sho(*a, th[1])[0])[0] for a in (X.chaotic(k, t, e, th, rng) for _ in range(6 if FAST else 400))]; v = np.array(v); v = v[np.isfinite(v)]; r[k] = dict(n=len(v), frac_le=float((v <= T).mean()))
    (OUT / "chaos").mkdir(parents=True, exist_ok=True); (OUT / "chaos" / f"{s}_tail.json").write_text(json.dumps(r, indent=1)); print(r)


def pool(f, s, ms):
    with ProcessPoolExecutor(2 if FAST else 4) as ex:
        for r in ex.map(f, [(s, m) for m in ms]): print(r, flush=True)


def chaos(s):
    import r2_fits as F, r2_chaos as X
    F.real_lc = lambda c: series(c)[0]; d = ROOT / "results/revision_r2/posteriors"; q = d / f"real_{s}_M2.npz"
    if not q.exists(): d.mkdir(parents=True, exist_ok=True); shutil.copy(POST / q.name, q)
    X.OUT = OUT / "chaos"; X.OUT.mkdir(parents=True, exist_ok=True); X.run_star(s)


def pop(src):
    import r2_fits as F, r2_hierarchical as H
    d = OUT / "_all"; d.mkdir(parents=True, exist_ok=True)
    for f in [*Path(src).glob("real_*.npz"), *POST.glob("real_*.npz")]: shutil.copy(f, d / f.name)
    V9 = [c for c in F.VALPO if c != "AFGL2688"]; A = list(META); S3 = A[1:4]; res = {}
    # an oscillator plus red noise has two components, so for the five stars its null averages the two single and three two-component noise models
    z5 = {s: [float(np.load(POST / f"real_{s}_{m}.npz")["lnz"]) for m in ("M4", "M52")] + [json.loads((OUT / "red2" / f"{s}_{m}.json").read_text())["lnz"] for m in ("2OU", "M4M4", "M4M52")] for s in A}
    red5 = {s: float(np.logaddexp.reduce(v) - np.log(len(v))) for s, v in z5.items()}; load0 = H.load
    for n, st, kw in (("a_nine", V9, {}), ("b_nine_plus_five", V9 + A, {}), ("c_nine_plus_three", V9 + S3, {}), ("a_nine_rn", V9, dict(osc="M2RN")), ("b_nine_plus_five_rn", V9 + A, dict(osc="M2RN")), ("c_nine_plus_three_rn", V9 + S3, dict(osc="M2RN")), ("five_only", A, {})):
        H.load = (lambda dd, tag, c, m, o=load0: dict(lnz=red5[c]) if m in ("M4", "M52") and c in red5 else o(dd, tag, c, m)) if n.endswith("_rn") else load0
        r, _ = H.infer(st, d, "real", **kw); res[n] = r; print(f"{n:22s} Q {r['median_Q']} s {r['scatter_lnQ']} f {r['f_osc']}")
    print(json.dumps({k: res["b_nine_plus_five"][k] for k in ("P_osc", "Q_shrunk", "dlnZ_osc_red", "min_ess")}, indent=1)); (OUT / "population.json").write_text(json.dumps(res, indent=1)); shutil.rmtree(d)


if __name__ == "__main__":
    a, b = sys.argv[1:3]
    {"prepare": prepare, "primary": primary, "rn": lambda s: pool(_rn, s, ("M1RN", "M2RN", "M1H")), "free": lambda s: pool(_free, s, ("M2", "M4", "M52", "M2RN")), "chaos": chaos, "red2": lambda s: pool(_red2, s, ("2OU", "M4M4", "M4M52")), "tail": tail, "pop": pop}[a](b)
