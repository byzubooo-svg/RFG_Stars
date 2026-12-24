#!/usr/bin/env python3
"""Revision R2 figures: priors, likelihoods and posteriors; population model; linearity test."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import truncnorm, gaussian_kde
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]; R2 = ROOT / "results" / "revision_r2"; FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
STARS = ["IRAS22223+4327", "IRAS04296+3429", "IRAS23304+6147", "IRAS19500-1709", "IRAS22272+5435", "AFGL2688", "IRASZ02229+6208", "IRAS07134+1005", "IRAS05113+1347", "IRAS05341+0852", "IRAS20000+3239", "IRAS21289+5815"]
nm = lambda c: c.replace("IRAS", "IRAS ").replace("AFGL", "AFGL ").replace("-", "\u2212")
PRI, LIK, POST = "#9a9a9a", "#d07a1f", "#2b5c9e"; TN = truncnorm(0, 4, loc=0, scale=.5)


def dens(x, g, lo, hi):
    """KDE with reflection at the prior bounds."""
    k = gaussian_kde(np.r_[x, 2 * lo - x, 2 * hi - x], bw_method=0.22 * (x.std() / np.r_[x, 2 * lo - x, 2 * hi - x].std())  if x.std() > 0 else None)
    return 3 * k(g)


def prior_lik_post():
    fig, ax = plt.subplots(12, 3, figsize=(7.1, 9.0)); L = [(np.log(1e-3), 0.0), (np.log(15), np.log(250)), (np.log(.5), np.log(50))]
    for i, c in enumerate(STARS):
        s = np.load(R2 / f"posteriors/real_{c}_M2.npz")["samples"].astype(float)[:6000]; X = [np.log(s[:, 0]), np.log(s[:, 1]), -np.log(np.clip(s[:, 2], .02, 2))]
        for j, (x, (lo, hi)) in enumerate(zip(X, L)):
            a = ax[i, j]; g = np.linspace(lo, hi, 700); po = dens(x, g, lo, hi)
            pr = np.full_like(g, 1 / (hi - lo)) if j < 2 else TN.pdf(np.exp(-g)) * np.exp(-g)
            lk = np.where(pr > 1e-6, po / pr, 0); lk[po < 2e-2 * po.max()] = np.nan; m = po.max()
            a.fill_between(np.exp(g), po / m, color=POST, alpha=.35, lw=0); a.plot(np.exp(g), po / m, color=POST, lw=1); a.plot(np.exp(g), pr / m if j == 2 else pr / m, color=PRI, lw=1.2, ls="--"); a.plot(np.exp(g), lk / np.nanmax(lk), color=LIK, lw=.9)
            a.set_xscale("log"); a.set_yticks([]); a.set_ylim(0, 1.12); a.set_xlim(np.exp(lo), np.exp(hi)); a.spines["left"].set_visible(False); a.minorticks_off()
            a.set_xticks([[.001, .01, .1, 1], [15, 30, 60, 120, 250], [.5, 1, 2, 5, 10, 50]][j]); a.set_xticklabels([["0.001", "0.01", "0.1", "1"], ["15", "30", "60", "120", "250"], ["0.5", "1", "2", "5", "10", "50"]][j] if i == 11 else [])
        ax[i, 0].text(.02, .95, nm(c), transform=ax[i, 0].transAxes, va="top", fontsize=7.5)
    for j, t in enumerate(["Amplitude $\\sigma$ (mag)", "Period $P$ (d)", "Quality factor $Q$"]): ax[11, j].set_xlabel(t)
    h = [plt.Line2D([], [], color=PRI, ls="--", lw=1.2), plt.Line2D([], [], color=LIK, lw=1), plt.Line2D([], [], color=POST, lw=1)]
    fig.legend(h, ["Prior", "Marginal likelihood", "Posterior"], loc="upper center", ncol=3, frameon=False); fig.subplots_adjust(.02, .055, .985, .965, .12, .28); fig.savefig(FIG / "fig_r2_prior_like_post.pdf"); plt.close(fig)


def population():
    H = json.loads((R2 / "hierarchical.json").read_text()); B = H["real"]["baseline"]; G = np.load(R2 / "hier_baseline_grid.npz")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1])); a = ax[0]
    for i, c in enumerate(B["stars"][::-1]):
        q = 1 / np.clip(np.load(R2 / f"posteriors/real_{c}_M2.npz")["samples"][:, 2], .01, 2); r = np.percentile(q, [2.5, 50, 97.5]); s = B["Q_shrunk"][c]
        a.plot(r[[0, 2]], [i + .16] * 2, color="#9a9a9a", lw=1.2); a.plot(r[1], i + .16, "o", color="#9a9a9a", ms=3.5); a.plot([s[0], s[2]], [i - .16] * 2, color=POST, lw=1.6); a.plot(s[1], i - .16, "o", color=POST, ms=4)
    m = B["median_Q"]; a.axvspan(m[0], m[4], color=LIK, alpha=.18, lw=0); a.axvline(m[2], color=LIK, lw=1); a.set_yticks(range(len(B["stars"]))); a.set_yticklabels([nm(c) for c in B["stars"][::-1]], fontsize=7); a.set_xscale("log"); a.minorticks_off(); a.set_xticks([.5, 1, 2, 5, 10, 20]); a.set_xticklabels(["0.5", "1", "2", "5", "10", "20"]); a.set_xlabel("Quality factor $Q$")
    a.set_title("(a) Individual fits (gray), pooled (blue)", fontsize=8, loc="left"); a = ax[1]
    p = G["pms"].T; o = np.sort(p.ravel())[::-1]; cs = o.cumsum(); lv = [o[np.searchsorted(cs, v)] for v in (.95, .68)]; a.contourf(np.exp(G["MU"]), G["S"], p, levels=[*lv, p.max() * 1.01], colors=["#b9cce3", "#5f8bbf"]); a.set_xscale("log"); a.minorticks_off(); a.set_xticks([1, 2, 5, 10]); a.set_xticklabels(["1", "2", "5", "10"]); a.set_xlim(.6, 12); a.set_xlabel("Population median $Q$"); a.set_ylabel("Scatter in $\\ln Q$"); a.set_title("(b) Population", fontsize=8, loc="left"); a = ax[2]
    a.plot(G["FR"], G["pf"] / G["pf"].max(), color=POST, lw=1.4); a.fill_between(G["FR"], G["pf"] / G["pf"].max(), color=POST, alpha=.3, lw=0); a.axhline(1 / len(G["FR"]) / G["pf"].max(), color=PRI, ls="--", lw=1.1); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1.08); a.set_xlabel("Fraction that oscillate"); a.set_title("(c) Posterior and prior (dashed)", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1); fig.savefig(FIG / "fig_r2_population.pdf"); plt.close(fig)


def linearity():
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True); D = {c: json.loads((R2 / f"chaos/{c}.json").read_text()) for c in STARS}
    for i, c in enumerate(STARS[::-1]):
        d = D[c]
        if not d["testable"]: ax[0].text(1.2, i, "too sparse to test", fontsize=6.5, va="center", color="#777777"); continue
        ax[0].plot([d["null_median"], d["crit95"]], [i, i], color="#9a9a9a", lw=5, alpha=.55, solid_capstyle="butt"); ax[0].plot(d["T"], i, "o", color=POST if d["p"] > .05 else "#b3261e", ms=5)
        ax[1].plot(d["power"]["rsct"]["power"], i + .12, "s", color=LIK, ms=4.5); ax[1].plot(d["power"]["roessler"]["power"], i - .12, "D", color="#5d7f3a", ms=4)
    ax[0].set_yticks(range(12)); ax[0].set_yticklabels([nm(c) for c in STARS[::-1]], fontsize=7); ax[0].set_xlabel("Nonlinearity statistic $T$"); ax[0].set_xscale("log"); ax[0].set_title("(a) Data (points) and linear null, median to 95% (bars)", fontsize=8, loc="left")
    ax[1].set_xlim(-.03, 1.03); ax[1].axvline(.05, color=PRI, ls=":", lw=1); ax[1].set_xlabel("Probability of detecting nonlinearity"); ax[1].set_title("(b) Power on the same cadence", fontsize=8, loc="left"); ax[1].legend([plt.Line2D([], [], marker="s", color=LIK, ls=""), plt.Line2D([], [], marker="D", color="#5d7f3a", ls="")], ["R Sct light curve", "Chaotic R\u00f6ssler model"], frameon=False, fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(FIG / "fig_r2_linearity.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in (prior_lik_post, population, linearity):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f(); print("wrote", f.__name__)
