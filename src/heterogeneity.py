"""
Which series does the Delta-series representation actually help, and why?

The v1 manuscript reports a 47-75% MAE reduction from the Delta-series
representation and describes it as the framework's strongest and most
consistent component. Run the same comparison on hourly Abilene or GEANT and
the reduction is a couple of percent, sometimes negative. Both results are
correct; what is missing is the variable that separates them.

This module supplies the candidate explanations and the machinery to test
them. Each series is described by statistics that are computable **before any
model is trained** and are invariant to the scale of the traffic:

``S1 headroom``
    MASE-1 of the original-series model: its MAE divided by the in-sample MAE
    of a no-change forecast. Above 1 the level model is worse than predicting
    no change at all, which is precisely the regime in which reformulating the
    target as a change can help. This is the mechanistic candidate, and unlike
    the others it needs one trained model, so it is passed in rather than
    computed here.

``lag-1 autocorrelation of the level``
    How close the series already is to a random walk. High persistence means a
    level model can approximate the identity and little is left for
    differencing to recover.

``lag-1 autocorrelation of the Delta``
    Strongly negative values indicate mean-reverting, over-differenced
    dynamics, where differencing amplifies noise instead of removing drift.

``coefficient of variation`` and ``Delta kurtosis``
    Volatility and tail weight: how much of the error budget is concentrated
    in rare, large movements.

``shock rate`` and ``series length``
    Exposure and statistical power.

The point of stating these in advance is that the analysis is then a test, not
a search. ``gain_regression`` fits one pre-specified linear model of the
realized gain on the standardized descriptors and reports coefficients with
standard errors, so a reader can see which candidate survives adjustment for
the others rather than being shown the single scatter plot that looked best.
"""
import numpy as np
import pandas as pd

from src.data_utils import chrono_split, make_delta, shock_labels, windowize
from src.datasets import load_series, resolve

DESCRIPTORS = ["S1 headroom (MASE-1)", "Lag1 AC (level)", "Lag1 AC (Delta)",
               "CV", "Delta kurtosis", "Shock rate (%)", "log10 N"]

# With fewer than about ten series per predictor the seven-descriptor model is
# overfit and its individual coefficients are unstable -- on 38 series it
# reports a large R-squared while reordering which descriptor "wins" from one
# resample to the next. CORE is the pre-specified pair: the mechanistic
# candidate, plus the one data statistic that could explain the gain without
# any model at all. They are close to uncorrelated in practice, so the pair is
# reportable where the full model is not.
CORE_DESCRIPTORS = ["S1 headroom (MASE-1)", "Lag1 AC (level)"]


def _lag1(a):
    a = np.asarray(a, float)
    if len(a) < 3 or a.std() == 0:
        return np.nan
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])


def _kurtosis(a):
    a = np.asarray(a, float)
    sd = a.std()
    return float(np.mean(((a - a.mean()) / sd) ** 4) - 3.0) if sd > 0 else np.nan


def describe_series(spec, region, traffic, tau=2.0, W=None, ratio=0.8):
    """Pre-training, scale-free description of one series.

    Every statistic is computed on the model-development period only, so a
    descriptor can be used to explain test-period behaviour without having
    peeked at it.
    """
    spec = resolve(spec)
    W = W or spec.main_window
    x, _, art = load_series(spec, region, traffic, return_mask=True)
    dx, _ = make_delta(x)
    fit = np.arange(int(len(dx) * ratio))
    s, _, _ = shock_labels(dx, tau=tau, two_sided=True, fit_idx=fit)
    _, _, sy = windowize(dx, s, W)
    _, te = chrono_split(len(sy), ratio)

    x_dev, dx_dev = x[:int(len(x) * ratio)], dx[fit]
    return {
        "dataset": spec.key, "label": spec.label, "resolution": spec.resolution,
        "Region": region, "Traffic": traffic, "N": len(x),
        "log10 N": float(np.log10(len(x))),
        "Mean level": float(np.mean(x_dev)),
        "CV": float(np.std(x_dev) / np.mean(x_dev)) if np.mean(x_dev) else np.nan,
        "Lag1 AC (level)": _lag1(x_dev),
        "Lag1 AC (Delta)": _lag1(dx_dev),
        "Delta kurtosis": _kurtosis(dx_dev),
        "Shock rate (%)": float(s[fit].mean() * 100),
        "Test shocks": int(sy[te].sum()),
        "Artifacts": int(art.sum()),
    }


def standardize_columns(df, cols):
    Z = df[cols].astype(float).copy()
    keep = [c for c in cols if Z[c].notna().all() and Z[c].std(ddof=0) > 0]
    Z = Z[keep]
    return (Z - Z.mean()) / Z.std(ddof=0), keep


def gain_regression(df, target, descriptors=None, min_rows=12):
    """OLS of the realized gain on standardized descriptors.

    Returns a coefficient table with standard errors, t statistics and
    two-sided p values, plus R-squared and n. Standardizing the predictors
    makes the coefficients directly comparable: each is the change in the gain,
    in percentage points, associated with a one-standard-deviation change in
    that descriptor with the others held fixed.

    The p values come from the usual normal-theory formulas and assume
    independent, homoscedastic residuals. Series from the same dataset are not
    independent, so these should be read as a ranking device rather than as
    calibrated evidence -- which is why ``per_dataset_spearman`` below reports
    the within-dataset rank correlations alongside.
    """
    from scipy import stats

    descriptors = descriptors or DESCRIPTORS
    d = df.dropna(subset=[target]).copy()
    if len(d) < min_rows:
        return pd.DataFrame(), {"n": len(d), "note": "too few series"}
    Z, used = standardize_columns(d, descriptors)
    y = d[target].astype(float).values
    X = np.column_stack([np.ones(len(Z)), Z.values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    if dof <= 0:
        return pd.DataFrame(), {"n": len(d), "note": "not enough degrees of freedom"}
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = beta / np.where(se > 0, se, np.nan)
    p = 2 * stats.t.sf(np.abs(t), dof)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan
    tab = pd.DataFrame({"term": ["(intercept)"] + used, "beta": beta,
                        "std err": se, "t": t, "p": p})
    return tab, {"n": len(d), "R2": r2,
                 "adj R2": 1 - (1 - r2) * (len(y) - 1) / dof if ss_tot > 0 else np.nan,
                 "dof": dof, "target": target}


def marginal_correlations(df, target, descriptors=None):
    """Spearman rank correlation of the gain with each descriptor, overall."""
    from scipy.stats import spearmanr

    descriptors = descriptors or DESCRIPTORS
    rows = []
    for c in descriptors:
        sub = df[[c, target]].dropna()
        if len(sub) < 6 or sub[c].std() == 0:
            continue
        rho, p = spearmanr(sub[c], sub[target])
        rows.append(dict(descriptor=c, n=len(sub), spearman_rho=float(rho),
                         p=float(p)))
    out = pd.DataFrame(rows, columns=["descriptor", "n", "spearman_rho", "p"])
    if not len(out):          # too few series to correlate anything
        return out
    return out.sort_values("spearman_rho", key=np.abs, ascending=False)


def within_dataset_pooled(df, target, descriptor, group="dataset"):
    """The correct powered test of a within-dataset association.

    ``per_dataset_spearman`` below answers "does it hold inside each dataset?"
    but splits the sample into four groups of 7-12 series, so none of them can
    reach significance on its own even when the association is strong and
    consistent. Subtracting each dataset's mean from both variables and
    correlating the residuals asks the same question of all series at once: it
    removes every between-dataset difference -- scale, resolution, measurement
    pipeline, traffic regime -- and keeps only variation among series that
    share a source.

    Reporting this ALONGSIDE the raw pooled correlation is what distinguishes
    a real relationship from four clusters lying on a line. A descriptor whose
    pooled correlation comes entirely from between-dataset offsets has an
    effective sample size of four, not thirty-eight; one that survives
    demeaning does not.
    """
    from scipy.stats import spearmanr

    d = df[[group, descriptor, target]].dropna()
    if len(d) < 8:
        return {"n": len(d), "note": "too few series"}
    xw = d[descriptor] - d.groupby(group)[descriptor].transform("mean")
    yw = d[target] - d.groupby(group)[target].transform("mean")
    rho_w, p_w = spearmanr(xw, yw)
    g = d.groupby(group).mean(numeric_only=True)
    rho_b, p_b = (spearmanr(g[descriptor], g[target]) if len(g) >= 3
                  else (float("nan"), float("nan")))
    rho_p, p_p = spearmanr(d[descriptor], d[target])
    return {"descriptor": descriptor, "target": target, "n_series": len(d),
            "n_groups": int(d[group].nunique()),
            "pooled_rho": float(rho_p), "pooled_p": float(p_p),
            "within_rho": float(rho_w), "within_p": float(p_w),
            "between_rho": float(rho_b), "between_p": float(p_b)}


def per_dataset_spearman(df, target, descriptor):
    """The same rank correlation computed WITHIN each dataset.

    A correlation pooled over datasets can be produced entirely by differences
    between datasets -- four clusters on a line look like a strong association
    with n in the dozens when the effective n is four. Recomputing it inside
    each dataset is the cheapest check that the relationship also holds among
    series that share a source, a resolution and a measurement pipeline.
    """
    from scipy.stats import spearmanr

    rows = []
    for key, sub in df.groupby("dataset", sort=False):
        s = sub[[descriptor, target]].dropna()
        if len(s) < 6 or s[descriptor].std() == 0:
            continue
        rho, p = spearmanr(s[descriptor], s[target])
        rows.append(dict(dataset=key, n=len(s), spearman_rho=float(rho),
                         p=float(p)))
    return pd.DataFrame(rows, columns=["dataset", "n", "spearman_rho", "p"])
