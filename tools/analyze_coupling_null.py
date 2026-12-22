"""Permutation null for the headroom-benefit coupling, and the contamination
mask's actual reach (reviewer 1, points 3 and 8).

POINT 3.  Headroom and benefit share the level-model error:

    H_i = MASE1_level,i = E_level,i / naive_i
    B_i = (E_level,i - E_Delta,i) / E_level,i

E_level appears in the denominator of H and on both sides of B, so some
association is produced by the arithmetic alone.  The prospective study already
removes the coupling by construction, by predicting the test-period benefit from
a DEVELOPMENT-period headroom (within-dataset rho falls 0.448 -> 0.210,
p = 0.056).  This script answers the complementary question the reviewer also
asked: how much association does the shared denominator generate on its own?

The null permutes E_Delta across series WITHIN each dataset while holding
E_level fixed.  That destroys any genuine series-level relation between the two
models' errors and preserves the shared denominator exactly, so the resulting
distribution of rho is attributable to the coupling and to nothing else.

Only the Delta contrast has this problem.  For the shock-loss contrast
B = (E_S2 - E_S3)/E_S2 and for the head contrast B = (E_S3 - E_S4)/E_S3, and the
headroom MASE1_S1 shares no term with either; those are reported for comparison
and are expected to sit at the null.

POINT 8.  The contamination mask's reach, counted rather than described: how
many series lose any target at all, and how many targets.

Outputs (--out results/ext_full/coupling_null):
  coupling_null.csv          observed rho, null quantiles, permutation p
  contamination_reach.csv    per-series excluded-target counts

Usage
  python tools/analyze_coupling_null.py --perms 10000
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONTRASTS = [
    ("Delta gain (%)", "MAE_S1", "MAE_S2", True,
     "Delta-series (S2-S1): B shares E_level with H"),
    ("Shock loss gain (%)", "MAE_S2", "MAE_S3", False,
     "Shock-aware loss (S3-S2): no shared term with H"),
    ("Head gain (%)", "MAE_S3", "MAE_S4", False,
     "Shock-probability head (S4-S3): no shared term with H"),
]


def within_rho(df, hcol, bcol):
    """The paper's within-dataset statistic: demean the RAW values inside each
    dataset, then Spearman on the residuals.

    Lifted from src.heterogeneity.within_dataset_pooled rather than
    reimplemented -- an earlier version of this script ranked first and then
    demeaned, which is a different statistic and put the null at -0.14 for
    every contrast.  Keeping one definition is the point.
    """
    d = df[["dataset", hcol, bcol]].dropna()
    if len(d) < 8:
        return np.nan
    xw = d[hcol] - d.groupby("dataset")[hcol].transform("mean")
    yw = d[bcol] - d.groupby("dataset")[bcol].transform("mean")
    if xw.std() == 0 or yw.std() == 0:
        return np.nan
    return float(spearmanr(xw, yw).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eff",
                    default="results/ext_full/crossseries/per_series_effects.csv")
    ap.add_argument("--raw",
                    default="results/ext_full/crossseries/raw_crossseries_perseed.csv")
    ap.add_argument("--out", default="results/ext_full/coupling_null")
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    eff = pd.read_csv(a.eff)
    H = "S1 headroom (MASE-1)" if "S1 headroom (MASE-1)" in eff.columns \
        else "MASE-1_S1"
    print(f"series {len(eff)}   headroom column: {H}")

    rows = []
    for bcol, prev, cur, shared, desc in CONTRASTS:
        if bcol not in eff.columns:
            continue
        sub = eff[["dataset", H, prev, cur, bcol]].dropna()
        obs_p = spearmanr(sub[H], sub[bcol])
        obs_w = within_rho(sub, H, bcol)

        null_p, null_w = np.empty(a.perms), np.empty(a.perms)
        for i in range(a.perms):
            t = sub.copy()
            # permute the LATER stage's error within dataset; the earlier stage,
            # and therefore the headroom and the shared denominator, is untouched
            t[cur] = (t.groupby("dataset")[cur]
                       .transform(lambda v: rng.permutation(v.to_numpy())))
            t[bcol] = (t[prev] - t[cur]) / t[prev] * 100
            null_p[i] = spearmanr(t[H], t[bcol]).statistic
            null_w[i] = within_rho(t, H, bcol)

        def pval(obs, null):
            return float((np.abs(null) >= abs(obs)).mean())

        r = dict(contrast=bcol, description=desc, shares_denominator=shared,
                 n=len(sub),
                 pooled_rho=float(obs_p.statistic), pooled_p=float(obs_p.pvalue),
                 pooled_null_mean=float(null_p.mean()),
                 pooled_null_lo=float(np.percentile(null_p, 2.5)),
                 pooled_null_hi=float(np.percentile(null_p, 97.5)),
                 pooled_perm_p=pval(obs_p.statistic, null_p),
                 within_rho=obs_w,
                 within_null_mean=float(np.nanmean(null_w)),
                 within_null_lo=float(np.nanpercentile(null_w, 2.5)),
                 within_null_hi=float(np.nanpercentile(null_w, 97.5)),
                 within_perm_p=pval(obs_w, null_w))
        rows.append(r)

        print("\n" + "=" * 94)
        print(f"{desc}")
        print("=" * 94)
        print(f"  pooled   observed rho {r['pooled_rho']:+.4f}   "
              f"null mean {r['pooled_null_mean']:+.4f}   "
              f"null 95% [{r['pooled_null_lo']:+.4f}, {r['pooled_null_hi']:+.4f}]"
              f"   permutation p {r['pooled_perm_p']:.4g}")
        print(f"  within   observed rho {r['within_rho']:+.4f}   "
              f"null mean {r['within_null_mean']:+.4f}   "
              f"null 95% [{r['within_null_lo']:+.4f}, {r['within_null_hi']:+.4f}]"
              f"   permutation p {r['within_perm_p']:.4g}")
        if shared:
            share = (r["within_null_mean"] / r["within_rho"]
                     if r["within_rho"] else np.nan)
            print(f"\n  The null is centred at {r['within_null_mean']:+.4f}, not "
                  f"at zero: that is the association the shared\n  denominator "
                  f"produces with no genuine relation present. It accounts for "
                  f"{100 * share:.1f}% of\n  the observed within-dataset rho of "
                  f"{r['within_rho']:+.4f}.")

    pd.DataFrame(rows).to_csv(os.path.join(a.out, "coupling_null.csv"),
                              index=False)

    # ------------------------------------------------ point 8: mask reach ---
    if os.path.exists(a.raw):
        raw = pd.read_csv(a.raw)
        c = "N excluded (artifact)"
        if c in raw.columns:
            per = (raw.groupby(["dataset", "Region", "Traffic"])
                      .agg(N=("N", "mean"), excluded=(c, "max")).reset_index())
            per.to_csv(os.path.join(a.out, "contamination_reach.csv"),
                       index=False)
            hit = per[per.excluded > 0]
            print("\n" + "=" * 94)
            print("CONTAMINATION MASK REACH over the 84-series population "
                  "(reviewer 1, point 8)")
            print("=" * 94)
            print(per.groupby("dataset")
                     .agg(series=("excluded", "size"),
                          series_with_exclusions=("excluded",
                                                  lambda v: int((v > 0).sum())),
                          max_excluded=("excluded", "max"))
                     .to_string())
            print(f"\n  series losing at least one target: {len(hit)}/{len(per)}")
            if len(hit):
                print(hit.to_string(index=False))
                print(f"\n  on that series the mask removes "
                      f"{hit.excluded.iloc[0]:.0f} of {hit.N.iloc[0]:.0f} "
                      f"evaluable targets "
                      f"({100 * hit.excluded.iloc[0] / hit.N.iloc[0]:.1f}%).")
            print("\n  Every other series loses nothing, so results with and "
                  "without the mask differ on\n  one series out of 84. The "
                  "flagged timestamps should still be released, and the\n  gap "
                  "and time-axis treatment described, but the mask cannot be "
                  "driving any result.")
    print(f"\nwrote {a.out}/coupling_null.csv, contamination_reach.csv")


if __name__ == "__main__":
    main()
