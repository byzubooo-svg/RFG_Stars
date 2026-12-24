"""v3.9 red-noise-residual comparators.

M1_RN : stationary two-mode doublet (P1, P2 in the locked +-3% seed windows, Occam-corrected
        exactly as M1) whose residuals are a Matern-3/2 GP (same kernel and priors as M4)
        plus per-band white jitter.
M2_RN : SHO oscillator (same priors as M2) plus the same Matern-3/2 red-noise term.

Both use the Eq. (2) rescaled-GP likelihood with ALL linear weights (per-band offsets,
prior sd 0.50 mag; sinusoid weights, prior sd 0.25 mag) marginalized analytically, so the
linear-weight priors are identical to M1 and the offset prior identical to M2/M4.
In the s_b-rescaled space the model y = offset_b + s_b*(sinusoids + red noise) + white
becomes y/s_b = offset_b/s_b + sinusoids + red noise + white/s_b, so the sinusoid columns
enter unscaled and the band scaling applies to the red noise as it does in M4.
"""
from __future__ import annotations

import math

import celerite2
import dynesty
import numpy as np
from celerite2 import terms
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import truncnorm

import v38_models as V

P37, CFG = V.P37, V.CFG


def doublet_cols(t, p1, p2):
    dt = t - 0.5 * (t.min() + t.max())
    w1, w2 = 2.0 * np.pi / p1, 2.0 * np.pi / p2
    return np.column_stack([np.cos(w1 * dt), np.sin(w1 * dt), np.cos(w2 * dt), np.sin(w2 * dt)])


def gp_linear_loglike(kernel, t, y, err, b_idx, nb, jits, s_b, extra_cols=None, extra_std=None):
    """Rescaled GP likelihood with per-band offsets and optional extra linear columns
    (given in rescaled space) marginalized under independent Gaussian priors."""
    s_vec = s_b[b_idx]
    X = np.column_stack([(b_idx == b).astype(float) for b in range(nb)]) / s_vec[:, None]
    stds = np.full(nb, CFG["offset_prior_std"])
    if extra_cols is not None:
        X = np.hstack([X, extra_cols])
        stds = np.concatenate([stds, np.asarray(extra_std, float)])
    y_t = y / s_vec
    var_t = (err ** 2 + jits[b_idx] ** 2) / s_vec ** 2
    gp = celerite2.GaussianProcess(kernel, mean=0.0)
    gp.compute(t, diag=var_t)
    ll0 = float(gp.log_likelihood(y_t))
    ci_y = np.asarray(gp.apply_inverse(y_t), float).ravel()
    ci_X = np.asarray(gp.apply_inverse(X), float)
    A = X.T @ ci_X + np.diag(1.0 / stds ** 2)
    b = X.T @ ci_y
    L = cho_factor(A, lower=True)
    return (ll0 + 0.5 * float(b @ cho_solve(L, b)) - float(np.sum(np.log(np.diag(L[0]))))
            - float(np.sum(np.log(stds))) - float(np.sum(np.log(s_vec))))


def m1rn_loglike(t, y, err, b_idx, nb, jits, s_b, p1, p2, sig_rn, rho_rn):
    sw = CFG["linear_prior_std"]
    return gp_linear_loglike(terms.Matern32Term(sigma=sig_rn, rho=rho_rn), t, y, err, b_idx, nb,
                             jits, s_b, doublet_cols(t, p1, p2), [sw] * 4)


def m2rn_loglike(t, y, err, b_idx, nb, jits, s_b, sig, rho, q, sig_rn, rho_rn):
    k = terms.SHOTerm(sigma=sig, rho=rho, Q=q) + terms.Matern32Term(sigma=sig_rn, rho=rho_rn)
    return gp_linear_loglike(k, t, y, err, b_idx, nb, jits, s_b)


def _windows(seeds):
    frac, pmin, pmax = CFG["seed_window_frac"], CFG["p_min_cool"], CFG["p_max_cool"]
    w = lambda p: (max(pmin, p * (1 - frac)), min(pmax, p * (1 + frac)))  # noqa: E731
    return w(seeds["p1"]), w(seeds["p2"]), pmin, pmax


def _logu(u, lo, hi):
    return math.exp(math.log(lo) + u * math.log(hi / lo))


def _run(loglike, prior_transform, ndim, nlive, dlogz, maxcall, rstate):
    s = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive,
                              sample="rslice", bound="multi", rstate=rstate)
    s.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    return V._finish(s, maxcall)


def _safe(f):
    def g(x):
        try:
            v = f(x)
            return v if np.isfinite(v) else -1e30
        except Exception:
            return -1e30
    return g


def fit_m1rn(lc, seeds, nlive, dlogz, maxcall, rstate):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    (a1, b1), (a2, b2), pmin, pmax = _windows(seeds)
    sig_lo, sig_hi = CFG["sigma_bounds"]
    rho_hi = max(lc["baseline"], 100.0)
    n_nl = 4
    ndim = n_nl + 2 * nb - 1

    def pt(u):
        x = np.empty_like(u)
        x[0], x[1] = _logu(u[0], a1, b1), _logu(u[1], a2, b2)
        x[2], x[3] = _logu(u[2], sig_lo, sig_hi), _logu(u[3], 1.0, rho_hi)
        V._band_prior(u, x, n_nl, nb)
        return x

    @_safe
    def ll(x):
        jits, s_b = V._unpack(x, n_nl, nb)
        return m1rn_loglike(t, y, err, b_idx, nb, jits, s_b, x[0], x[1], x[2], x[3])

    _, eq, ess, lnz, lnz_err, ncall, hit = _run(ll, pt, ndim, nlive, dlogz, maxcall, rstate)
    occam = P37.occam_log_volume(a1, b1, pmin, pmax) + P37.occam_log_volume(a2, b2, pmin, pmax)
    med = np.median(eq[:, :4], axis=0)
    return {"lnz": lnz + occam, "lnz_raw": lnz, "lnz_err": lnz_err, "occam": occam, "ess": ess,
            "ncall": ncall, "hit_maxcall": hit, "P1_50": float(med[0]), "P2_50": float(med[1]),
            "sig_rn_50": float(med[2]), "rho_rn_50": float(med[3])}


def fit_m2rn(lc, seeds, nlive, dlogz, maxcall, rstate):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    (a1, b1), _, pmin, pmax = _windows(seeds)
    sig_lo, sig_hi = CFG["sigma_bounds"]
    rho_hi = max(lc["baseline"], 100.0)
    tn_k = truncnorm(0.0, CFG["kappa_max"] / CFG["kappa_sigma"], loc=0.0, scale=CFG["kappa_sigma"])
    n_nl = 5
    ndim = n_nl + 2 * nb - 1

    def pt(u):
        x = np.empty_like(u)
        x[0], x[1] = _logu(u[0], sig_lo, sig_hi), _logu(u[1], a1, b1)
        x[2] = float(tn_k.ppf(np.clip(u[2], 1e-9, 1 - 1e-9)))
        x[3], x[4] = _logu(u[3], sig_lo, sig_hi), _logu(u[4], 1.0, rho_hi)
        V._band_prior(u, x, n_nl, nb)
        return x

    @_safe
    def ll(x):
        jits, s_b = V._unpack(x, n_nl, nb)
        return m2rn_loglike(t, y, err, b_idx, nb, jits, s_b, x[0], x[1], 1.0 / max(x[2], 1e-6), x[3], x[4])

    _, eq, ess, lnz, lnz_err, ncall, hit = _run(ll, pt, ndim, nlive, dlogz, maxcall, rstate)
    occam = P37.occam_log_volume(a1, b1, pmin, pmax)
    q = 1.0 / np.clip(eq[:, 2], 1e-6, None)
    q025, q50, q95 = np.percentile(q, [2.5, 50.0, 95.0])
    med = np.median(eq[:, :5], axis=0)
    return {"lnz": lnz + occam, "lnz_raw": lnz, "lnz_err": lnz_err, "occam": occam, "ess": ess,
            "ncall": ncall, "hit_maxcall": hit, "sigma_50": float(med[0]), "P1_50": float(med[1]),
            "Q_025": float(q025), "Q_50": float(q50), "Q_95": float(q95),
            "sig_rn_50": float(med[3]), "rho_rn_50": float(med[4])}
