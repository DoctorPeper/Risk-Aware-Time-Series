"""Shared events across series of the same network (reviewer 1, point 7).

The reviewer's concern is that averaging over seeds does not make the 84 series
independent, because "multiple series may share the same network events", and
asks for "temporally aligned block resampling that preserves shared events".

A temporally aligned block bootstrap needs per-observation errors for all 84
series.  The released artifacts store per-observation predictions only for the
four primary series; the cross-series study stores per-series aggregates.
Rather than approximate the bootstrap with data it does not have, this script
answers the question the bootstrap is meant to answer -- how much independent
information the 84 series carry -- by measuring the synchronization of the
shock events themselves, which is what the series share.

For every pair of series within a network the shock indicators are aligned on
the common timestamps and compared:

  Jaccard        |A and B| / |A or B| over shock-labelled timestamps
  phi            the point-biserial (Pearson) correlation of the indicators

An effective number of independent series is then taken as the Kish-style

    n_eff = n^2 / sum_ij rho_ij ,  rho clipped at 0,

which equals n when the series are uncorrelated and 1 when they move together.
The pooled sign test is re-read against n_eff: the observed proportion is held
fixed and the binomial test is recomputed at the reduced sample size, giving
the p-value the test would have had if each network contributed only its
independent content.

Outputs (--out results/ext_full/shared_events):
  pair_overlap.csv        every within-network series pair
  effective_n.csv         per network and pooled, with the re-read sign test

Usage
  python tools/analyze_shared_events.py
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw",
                    default="results/ext_full/crossseries/raw_crossseries_perseed.csv")
    ap.add_argument("--eff",
                    default="results/ext_full/crossseries/per_series_effects.csv")
    ap.add_argument("--out", default="results/ext_full/shared_events")
    ap.add_argument("--tau", type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from src.data_utils import make_delta, shock_labels
    from src.datasets import load_series, resolve

    series = (pd.read_csv(a.raw)[["dataset", "Region", "Traffic"]]
              .drop_duplicates().reset_index(drop=True))
    print(f"series: {len(series)}")

    # shock indicator and timestamps per series, rebuilt from the data
    lab = {}
    for _, r in series.iterrows():
        spec = resolve(r.dataset)
        x, dates, _ = load_series(spec, r.Region, r.Traffic, return_mask=True)
        dx, _ = make_delta(x)
        fit = np.arange(int(len(dx) * 0.8))
        s, _, _ = shock_labels(dx, tau=a.tau, two_sided=True, fit_idx=fit)
        lab[(r.dataset, r.Region, r.Traffic)] = (
            pd.to_datetime(dates[1:]).values, s.astype(bool))

    rows = []
    for ds, g in series.groupby("dataset"):
        keys = [tuple(k) for k in g[["dataset", "Region", "Traffic"]].to_numpy()]
        for k1, k2 in itertools.combinations(keys, 2):
            t1, s1 = lab[k1]
            t2, s2 = lab[k2]
            common, i1, i2 = np.intersect1d(t1, t2, return_indices=True)
            if len(common) < 50:
                continue
            u, v = s1[i1], s2[i2]
            both = int((u & v).sum())
            either = int((u | v).sum())
            jac = both / either if either else np.nan
            phi = (float(np.corrcoef(u.astype(float), v.astype(float))[0, 1])
                   if u.std() > 0 and v.std() > 0 else np.nan)
            rows.append(dict(dataset=ds, a=f"{k1[1]}/{k1[2]}",
                             b=f"{k2[1]}/{k2[2]}", n_common=len(common),
                             n_both=both, jaccard=jac, phi=phi))
    pair = pd.DataFrame(rows)
    pair.to_csv(os.path.join(a.out, "pair_overlap.csv"), index=False)

    print("\n" + "=" * 92)
    print("WITHIN-NETWORK SHOCK SYNCHRONIZATION")
    print("=" * 92)
    print(pair.groupby("dataset").agg(pairs=("phi", "size"),
                                      median_jaccard=("jaccard", "median"),
                                      median_phi=("phi", "median"),
                                      max_phi=("phi", "max"))
          .to_string(float_format=lambda v: f"{v:.3f}"))

    # ---- effective sample size, Kish style ---------------------------------
    recs = []
    for ds, g in pair.groupby("dataset"):
        n = int(series[series.dataset == ds].shape[0])
        rho = g.phi.fillna(0).clip(lower=0)
        # sum over the full matrix: n diagonal ones plus twice the upper pairs
        denom = n + 2.0 * rho.sum()
        n_eff = n * n / denom if denom > 0 else float(n)
        recs.append(dict(dataset=ds, n_series=n, median_phi=float(g.phi.median()),
                         n_eff=float(n_eff)))
    ef = pd.DataFrame(recs)

    e = pd.read_csv(a.eff)
    col = "Delta gain (%)"
    tot_n, tot_k, tot_eff = 0, 0, 0.0
    for _, r in ef.iterrows():
        v = e.loc[e.dataset == r.dataset, col].dropna()
        v = v[v != 0]
        tot_n += len(v)
        tot_k += int((v > 0).sum())
        tot_eff += r.n_eff * len(v) / r.n_series
    ef.to_csv(os.path.join(a.out, "effective_n.csv"), index=False)

    print("\n" + "=" * 92)
    print("EFFECTIVE NUMBER OF INDEPENDENT SERIES")
    print("=" * 92)
    print(ef.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    p_raw = binomtest(tot_k, tot_n, 0.5).pvalue
    k_eff = int(round(tot_k / tot_n * tot_eff))
    n_eff_i = int(round(tot_eff))
    p_eff = binomtest(k_eff, n_eff_i, 0.5).pvalue
    print(f"\npooled sign test on the global Delta benefit")
    print(f"  as reported        {tot_k}/{tot_n}   p = {p_raw:.4g}")
    print(f"  at effective n     {k_eff}/{n_eff_i}   p = {p_eff:.4g}"
          f"   (same proportion, reduced sample)")
    print(f"\n  n_eff / n = {tot_eff / tot_n:.3f}: the 84 series carry the "
          f"independent content of about {tot_eff:.0f}.")
    print("  A temporally aligned block bootstrap over all 84 series would "
          "need per-observation\n  errors, which the released artifacts store "
          "only for the four primary series; the\n  cross-series study would "
          "have to be re-run with prediction dumps to provide them.")
    print(f"\nwrote {a.out}/pair_overlap.csv, effective_n.csv")


if __name__ == "__main__":
    main()
