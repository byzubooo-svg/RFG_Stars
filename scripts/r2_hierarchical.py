#!/usr/bin/env python3
"""Revision R2: hierarchical (population) model for the damping of cool post-AGB stars.

Star i is a damped oscillator with probability f, or aperiodic red noise with 1 - f.
Oscillators have ln Q ~ Normal(mu, s), truncated at the critical-damping limit Q > 0.5.
    L_i(mu, s, f) = f Z2_i <p(kappa|mu,s) / pi(kappa)>_i + (1 - f) Zred_i
where <> averages the star's own M2 posterior samples (importance reweighting, so the
per-star prior pi is divided out) and Zred averages the Matern-3/2 and Matern-5/2 evidences
(equal prior weight on the two red-noise kernels).  (mu, s, f) are integrated on a grid.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import truncnorm, norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "revision_r2"
TN = truncnorm(0.0, 4.0, loc=0.0, scale=0.5)
MU = np.linspace(np.log(0.5), np.log(20), 121); S = np.linspace(0.03, 1.8, 60); FR = np.linspace(0.005, 0.995, 100)
LQMIN = np.log(0.5)


def load(d, tag, c, m):
    return np.load(d / f"{tag}_{c}_{m}.npz")


from scipy.special import log_ndtr
HL = 0.5 * np.log(2 * np.pi)
lpn = lambda x, m, s: -0.5 * ((x - m) / s) ** 2 - np.log(s) - HL      # Normal log density
ltr = lambda m, s: log_ndtr((m - LQMIN) / s)                          # log P(ln Q > LQMIN)
_C = {}


def reweight(kappa, thin=1500):
    """<p(kappa|mu,s)/pi(kappa)> on the (MU, S) grid, and the worst effective sample size."""
    k = np.clip(kappa.astype(float), 1e-4, 2.0); k = k[:: max(1, len(k) // thin)]
    lq = -np.log(k); lpi = TN.logpdf(k) + np.log(k)          # prior density of ln Q
    out = np.empty((len(MU), len(S))); ess = np.empty_like(out)
    for j, s in enumerate(S):
        lp = lpn(lq[None], MU[:, None], s) - ltr(MU[:, None], s) - lpi[None]
        w = np.exp(lp); out[:, j] = w.mean(1); ess[:, j] = w.sum(1) ** 2 / np.maximum((w ** 2).sum(1), 1e-300)
    return out, ess


def infer(stars, d, tag, osc="M2", reds=("M4", "M52"), s_scale=0.7):
    LS = norm.logpdf(S, 0, s_scale); logL = np.repeat(LS[None, :, None], len(MU), 0) * np.ones((1, 1, len(FR)))
    per, W = {}, {}
    for c in stars:
        a = load(d, tag, c, osc); key = (str(d), tag, c, osc)
        if key not in _C: _C[key] = reweight(a["samples"][:, 2])
        w, e = _C[key]; W[c] = (w, e)
        zr = np.logaddexp.reduce([float(load(d, tag, c, m)["lnz"]) for m in reds]) - np.log(len(reds))
        dz = float(a["lnz"]) - zr; per[c] = dz
        logL = logL + np.logaddexp(np.log(FR) + (dz + np.log(np.maximum(w, 1e-300)))[..., None], np.log1p(-FR))
    p = np.exp(logL - logL.max()); p /= p.sum()
    pm, ps, pf = p.sum((1, 2)), p.sum((0, 2)), p.sum((0, 1))
    q = lambda g, x: [float(np.interp(v, np.cumsum(x), g)) for v in (.025, .16, .5, .84, .975)]
    pms = p.sum(2); res = {"stars": list(stars), "median_Q": np.exp(q(MU, pm)).round(3).tolist(), "scatter_lnQ": np.round(q(S, ps), 3).tolist(),
           "f_osc": np.round(q(FR, pf), 3).tolist(), "P_osc": {}, "dlnZ_osc_red": {c: round(v, 2) for c, v in per.items()}, "Q_shrunk": {}, "min_ess": {}}
    for c in stars:
        w, e = W[c]; r = per[c] + np.log(np.maximum(w, 1e-300))[..., None] + np.log(FR) - np.log1p(-FR)
        res["P_osc"][c] = round(float((p / (1 + np.exp(-np.clip(r, -700, 700)))).sum()), 4)
        res["min_ess"][c] = round(float((pms * e).sum()), 0)
        # shrunken posterior of Q given that the star oscillates
        k = np.clip(load(d, tag, c, osc)["samples"][:, 2].astype(float), 1e-4, 2)[::3]; lq = -np.log(k); lpi = TN.logpdf(k) + np.log(k); tot = np.zeros(len(k))
        for im in range(0, len(MU), 3):
            for js in range(0, len(S), 3):
                if pms[im, js] > 1e-7: tot += pms[im, js] / w[im, js] * np.exp(lpn(lq, MU[im], S[js]) - ltr(MU[im], S[js]) - lpi)
        o = np.argsort(k)[::-1]; cs = np.cumsum(tot[o]) / tot.sum(); res["Q_shrunk"][c] = [round(float(1 / k[o][np.searchsorted(cs, v)]), 2) for v in (.025, .5, .975)]
    # population predictive for a new oscillator
    rng = np.random.default_rng(1); i, j = np.unravel_index(rng.choice(pms.size, 20000, p=pms.ravel()), pms.shape); x = rng.normal(MU[i], S[j]); x = x[x > LQMIN]
    res["Q_new_star"] = np.round(np.exp(np.percentile(x, [2.5, 50, 97.5])), 2).tolist()
    return res, dict(pm=pm, ps=ps, pf=pf, pms=pms)


if __name__ == "__main__":
    import r2_fits as F
    d = OUT / "posteriors"; V9 = [c for c in F.VALPO if c != "AFGL2688"]; sh = [c for c in F.STARS if c != "IRAS21289+5815"]
    runs = {"baseline": (V9, {}), "with_AFGL2688": (F.VALPO, {}), "all_11_shells": (sh, {}), "all_12": (F.STARS, {}), "oscillator_plus_red_noise": (V9, dict(osc="M2RN")),
            "red=Matern-3/2 only": (V9, dict(reds=("M4",))), "red=Matern-5/2 only": (V9, dict(reds=("M52",))), "scatter prior x0.5": (V9, dict(s_scale=.35)), "scatter prior x2": (V9, dict(s_scale=1.4))}
    out = {}
    for n, (st, kw) in runs.items():
        if not all((d / f"real_{c}_{kw.get('osc', 'M2')}.npz").exists() for c in st): print(n, 'waiting for fits'); continue
        out[n], g = infer(st, d, "real", **kw); r = out[n]; print(f"{n:28s} medQ {r['median_Q']} s {r['scatter_lnQ']} f {r['f_osc']}")
        if n == "baseline": np.savez(OUT / "hier_baseline_grid.npz", MU=MU, S=S, FR=FR, **g)
    print(json.dumps({k: out["baseline"][k] for k in ("P_osc", "Q_shrunk", "min_ess", "Q_new_star", "dlnZ_osc_red")}))
    mk = {}
    for pop, (mu, s, f) in F.MOCK.items():
        fs = list((OUT / "mock").glob(f"{pop}_*_M*.npz"))
        if len(fs) < 20: continue
        r, g = infer(F.VALPO, OUT / "mock", pop, reds=("M4",)); t = {c: load(OUT / "mock", pop, c, "M2") for c in F.VALPO}
        r["truth"] = dict(median_Q=float(np.exp(mu)), s=s, f=f, osc={c: bool(t[c]["truth_osc"]) for c in t}, Q={c: float(t[c]["truth_Q"]) for c in t}); mk[pop] = r
        print("mock", pop, "true Q %.2f s %.2f f %.1f" % (np.exp(mu), s, f), "->", r["median_Q"], r["scatter_lnQ"], r["f_osc"])
        print("   P_osc osc", [r["P_osc"][c] for c in t if r["truth"]["osc"][c]], "red", [r["P_osc"][c] for c in t if not r["truth"]["osc"][c]])
    if mk:
        qi = lambda t, r: float(r[0] <= t <= r[4]); q6 = lambda t, r: float(r[1] <= t <= r[3])
        cov = {}
        for name, key, tr in (("median_Q", "median_Q", "median_Q"), ("scatter", "scatter_lnQ", "s"), ("fraction", "f_osc", "f")):
            use = [r for r in mk.values() if not (name == "fraction" and r["truth"]["f"] == 1.0)]   # f = 1 is a boundary value
            cov[name] = dict(n=len(use), cover95=float(np.mean([qi(r["truth"][tr], r[key]) for r in use])) if use else None, cover68=float(np.mean([q6(r["truth"][tr], r[key]) for r in use])) if use else None)
        po = np.array([r["P_osc"][c] for r in mk.values() for c in r["P_osc"] if r["truth"]["osc"][c]]); pr = np.array([r["P_osc"][c] for r in mk.values() for c in r["P_osc"] if not r["truth"]["osc"][c]])
        cov["P_osc"] = dict(n_osc=len(po), n_red=len(pr), osc_gt_half=float((po > .5).mean()), osc_gt_95=float((po > .95).mean()), red_gt_half=float((pr > .5).mean()) if len(pr) else None, red_gt_95=float((pr > .95).mean()) if len(pr) else None)
        sq = [(r["truth"]["Q"][c], r["Q_shrunk"][c]) for r in mk.values() for c in r["Q_shrunk"] if r["truth"]["osc"][c]]; cov["Q_individual"] = dict(n=len(sq), cover95=float(np.mean([a <= t <= b for t, (a, _, b) in sq])))
        mk["summary"] = cov; print("CALIBRATION", json.dumps(cov, indent=1))
    (OUT / "hierarchical.json").write_text(json.dumps({"real": out, "mock": mk}, indent=1))
