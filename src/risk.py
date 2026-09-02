"""
Risk-conditioned inference (Eq. 10-11), in one place.

The rule is needed identically on every benchmark, so it lives in one module
and every caller imports it. Re-implementing it per driver would make "the same
protocol" a claim rather than a fact.

The rule shifts the predicted Delta toward a conservative baseline as the
predicted uncertainty rises:

    Delta_risk = (1 - w) * mu + w * Delta_base,
    w          = sigmoid(gamma * (sigma_n - tau_sigma)),   Delta_base = 0

Two properties of the protocol matter more than the formula:

* ``gamma`` and ``tau_sigma`` are chosen on a chronological validation slice
  carved out of the TRAINING period, per seed and per window size, and then
  held fixed on the test set.
* ``sigma`` is normalized with VALIDATION-slice statistics, and the same
  reference is reused when the rule is applied to the test set. Normalizing
  test sigma by test statistics would make one sample's risk weight depend on
  the whole test distribution and would make ``tau_sigma`` mean different
  things at selection time and at application time.
"""
import numpy as np

from src.losses import eval_metrics, reconstruct

GAMMA_GRID = (1.0, 2.0, 4.0)
TAU_SIG_GRID = (1.0, 1.5, 2.0)


def norm_sigma(sig, ref_mean, ref_std):
    return (sig - ref_mean) / (ref_std + 1e-8)


def risk_conditioned_delta(mu_delta, sig_n, gamma, tau_sig, dx_base=0.0):
    """Eq. (10)-(11). Returns the adjusted Delta and the realized weight w."""
    w = 1.0 / (1.0 + np.exp(-gamma * (sig_n - tau_sig)))
    return (1 - w) * mu_delta + w * dx_base, w


def select_risk_params(mu_va_delta, sig_va, ctx, gammas=GAMMA_GRID,
                       taus=TAU_SIG_GRID, criterion="MAE"):
    """Choose (gamma, tau_sigma) on the validation slice; return the reference
    sigma statistics alongside, so the test-time application uses them too."""
    ref_mean, ref_std = float(sig_va.mean()), float(sig_va.std())
    sig_va_n = norm_sigma(sig_va, ref_mean, ref_std)
    best, best_cfg = None, (gammas[0], taus[0])
    for g in gammas:
        for ts in taus:
            dx_v, _ = risk_conditioned_delta(mu_va_delta, sig_va_n, g, ts)
            pv = reconstruct(dx_v, ctx["base_va"])
            score = eval_metrics(ctx["true_level_va"], pv, ctx["s_va"])[criterion]
            if best is None or score < best:
                best, best_cfg = score, (g, ts)
    return best_cfg[0], best_cfg[1], ref_mean, ref_std, float(best)
