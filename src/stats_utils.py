"""
Multi-seed aggregation and paired significance testing.

Reviewer A: "report the results across multiple random seeds ... so it's
possible for readers to tell apart real effects from run-to-run variability".

The design used throughout is a PAIRED seed design: every configuration in a
comparison is trained on the SAME set of seeds, so seed s of configuration A
and seed s of configuration B share initialization and mini-batch order up to
the architectural difference under test. This removes the seed as a nuisance
factor and makes paired tests (Wilcoxon signed-rank, paired permutation) the
correct instrument rather than two-sample tests.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ----------------------------------------------------------------- aggregation
def agg_seeds(df, key_cols, metric_cols, fmt="{:.4f}"):
    """Collapse per-seed rows into 'mean ± std' report strings.

    Returns a frame carrying the raw mean/std/n alongside the formatted
    string, so downstream code can both typeset and compute.
    """
    key_cols = [c for c in key_cols if c in df.columns]
    metric_cols = [c for c in metric_cols if c in df.columns]
    g = df.groupby(key_cols, sort=False)[metric_cols]
    mean, std, n = g.mean(), g.std(ddof=1), g.count()

    out = mean.reset_index()[key_cols].copy()
    for m in metric_cols:
        out[f"{m} mean"] = mean[m].values
        out[f"{m} std"] = std[m].values
        out[m] = [f"{fmt.format(a)} ± {fmt.format(b)}"
                  for a, b in zip(mean[m].values, std[m].values)]
    out["n_seeds"] = n[metric_cols[0]].values
    return out


def report_table(df, key_cols, metric_cols, fmt="{:.4f}"):
    """Publication-ready view: keys + 'mean ± std' columns only."""
    a = agg_seeds(df, key_cols, metric_cols, fmt)
    keep = [c for c in a.columns if c in key_cols or c in metric_cols] + ["n_seeds"]
    return a[keep]


# ------------------------------------------------------------- paired analysis
def paired_permutation_p(d, n_perm=20000, seed=0):
    """Two-sided exact/Monte-Carlo sign-flip test on paired differences."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    if len(d) <= 20:                      # exact enumeration
        from itertools import product
        signs = np.array(list(product([-1.0, 1.0], repeat=len(d))))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * np.abs(d)).mean(axis=1))
    return float((null >= obs - 1e-12).mean())


def cohens_dz(d):
    """Paired effect size (mean difference / sd of differences)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def paired_compare(df, key_col, metric, baseline, variants=None,
                   seed_col="seed", n_perm=20000):
    """Compare each variant against `baseline` on matched seeds.

    Negative mean difference = the variant improves on the baseline for
    error-type metrics (lower is better).
    """
    piv = df.pivot_table(index=seed_col, columns=key_col, values=metric)
    if baseline not in piv.columns:
        raise KeyError(f"baseline '{baseline}' not in {list(piv.columns)}")
    variants = variants or [c for c in piv.columns if c != baseline]

    rows = []
    for v in variants:
        pair = piv[[baseline, v]].dropna()
        d = (pair[v] - pair[baseline]).values      # <0 => variant better
        if len(d) < 2:
            continue
        try:
            _, w_p = wilcoxon(pair[v].values, pair[baseline].values)
        except ValueError:
            w_p = 1.0
        rows.append({
            "Metric": metric,
            "Baseline": baseline,
            "Variant": v,
            "n_seeds": len(d),
            f"{metric} (baseline)": pair[baseline].mean(),
            f"{metric} (variant)": pair[v].mean(),
            "Mean Diff": d.mean(),
            "Std Diff": d.std(ddof=1),
            "Improved in k/n seeds": f"{int((d < 0).sum())}/{len(d)}",
            "Wilcoxon p": w_p,
            "Permutation p": paired_permutation_p(d, n_perm),
            "Cohen's dz": cohens_dz(d),
        })
    return pd.DataFrame(rows)


def significance_note(p, alpha=0.05, n=None):
    """Honest one-line verdict, including a power caveat for small n."""
    if np.isnan(p):
        return "not evaluable"
    verdict = "significant" if p < alpha else "not significant"
    if n is not None and n < 10 and p >= alpha:
        return f"{verdict} at alpha={alpha} (n={n}; low power — absence of evidence)"
    return f"{verdict} at alpha={alpha}"
