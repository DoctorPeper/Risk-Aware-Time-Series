"""Turn the Study 8 / Study 9 dumps into the numbers a reply letter can quote.

Everything here is paired.  Within one seed the S2 fit is identical across the
alpha grid (the invariant check proves it), so Delta = metric(alpha) -
metric(alpha=0) removes the seed effect entirely.

A NOTE ON TESTS, because it is easy to get this wrong: with n = 5 paired
observations the exact two-sided Wilcoxon signed-rank and sign tests have a
floor of 2 / 2^5 = 0.0625.  Neither can ever report p < 0.05, however large the
effect -- a 23% degradation and no effect at all both come back "not
significant".  So this script reports a paired t-test, which uses the
magnitudes, together with a 95% confidence interval, and alongside them the
blunter and more honest statistic: the size of the alpha effect measured in
units of one seed's standard deviation.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/ext_full"
A = os.path.join(ROOT, "alpha")
B = os.path.join(ROOT, "alpha_ablation")
PERSEED = sys.argv[2] if len(sys.argv) > 2 else "ladder_alpha_perseed.csv"
try:
    from scipy import stats
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


def rule(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------- Study 8 ---
tr = pd.read_csv(os.path.join(A, "alpha_trace.csv"))
su = pd.read_csv(os.path.join(A, "alpha_summary.csv"))
ep = tr[tr.epoch > 0]

rule("Study 8  the sign argument, measured")
print(f"runs                                   "
      f"{tr.groupby(['dataset','stage','seed','a_init']).ngroups}")
print(f"epochs observed                        {len(ep)}")
print(f"epochs with mean d(loss)/d(a) < 0      {int((ep.grad_a_mean < 0).sum())}")
print(f"epochs with mean shock base loss < 0   "
      f"{int((ep.shock_base_mean < 0).sum())}   (min {ep.shock_base_mean.min():+.4g})")
mono = ep.groupby(["dataset", "stage", "seed", "a_init"]).alpha.apply(
    lambda v: bool(v.is_monotonic_decreasing))
print(f"runs with alpha monotonically decreasing  {int(mono.sum())}/{len(mono)}")
s5 = ep[ep.stage == "S5"]
print(f"S5 only: epochs with shock NLL < 0      "
      f"{int((s5.shock_base_mean < 0).sum())}/{len(s5)}"
      f"   (min {s5.shock_base_mean.min():+.4g})")

rule("Study 8  alpha is set by the step budget, not by the data")
m = su[su.a_init == 0.0]
print(f"alpha_best / alpha_0   min {(m.alpha_best/np.log(2)).min():.3f}"
      f"   median {(m.alpha_best/np.log(2)).median():.3f}"
      f"   max {(m.alpha_best/np.log(2)).max():.3f}   (n={len(m)})")
if HAVE_SCIPY:
    for col in ("alpha_final", "alpha_best"):
        r = stats.spearmanr(m.steps, m[col])
        print(f"Spearman(steps, {col:11s}) = {r.statistic:+.4f}   p = {r.pvalue:.3g}")
print("\nper network (a_init = 0, mean over seeds and stages):")
print(m.groupby("dataset").agg(n_train=("n_train", "first"),
                               steps=("steps", "mean"),
                               alpha_best=("alpha_best", "mean"),
                               alpha_final=("alpha_final", "mean"))
       .sort_values("steps").to_string(float_format=lambda v: f"{v:.4g}"))

ini = os.path.join(A, "alpha_init.csv")
if os.path.exists(ini):
    rule("Study 8  sensitivity to initialization (reviewer 1, point 1)")
    s = pd.read_csv(ini)
    s = s[s.seed == 0]
    print("alpha at the restored checkpoint, by a_init:")
    print(s.pivot_table(index=["dataset", "stage"], columns="a_init",
                        values="alpha_best")
           .to_string(float_format=lambda v: f"{v:.4g}"))
    s = s.assign(retained=s.alpha_best / s.alpha_init)
    print("\nretained fraction alpha_best / softplus(a_init):")
    print(s.pivot_table(index=["dataset", "stage"], columns="a_init",
                        values="retained")
           .to_string(float_format=lambda v: f"{v:.3f}"))
    bands = s.groupby("a_init").alpha_best.agg(["min", "max"]).sort_index()
    print("\nrange of final alpha per initialisation:")
    print(bands.to_string(float_format=lambda v: f"{v:.4g}"))
    overlap = any(bands["min"].iloc[i + 1] <= bands["max"].iloc[i]
                  for i in range(len(bands) - 1))
    print(f"\nbands overlap: {overlap}"
          f"  -> alpha {'can' if overlap else 'never'} leaves the neighbourhood "
          f"of its initialisation")

# ---------------------------------------------------------------- Study 9 ---
f = os.path.join(B, PERSEED)
if not os.path.exists(f):
    print(f"\n{f} not found -- Study 9 section skipped.")
    sys.exit(0)
d = pd.read_csv(f)
METRICS = ["MASE-1", "Shock MASE-1"]
print(f"\n[Study 9 source: {PERSEED}; alpha grid "
      f"{sorted(d.alpha_target.dropna().unique())}]")

rule("Study 9  seed-to-seed spread at alpha = 0 (the noise floor)")
base = d[d.alpha_target == 0.0]
noise = base.groupby(["dataset", "Stage"])[METRICS].agg(["mean", "std"])
for mt in METRICS:
    noise[(mt, "sd/mean %")] = 100 * noise[(mt, "std")] / noise[(mt, "mean")]
print(noise.round(4).to_string())

rule("Study 9  paired alpha effect: metric(alpha) - metric(alpha=0), per seed")
rows = []
for (ds, st), g in d.groupby(["dataset", "Stage"]):
    b = g[g.alpha_target == 0.0].set_index("seed")
    for al, h in g.groupby("alpha_target"):
        if al == 0.0:
            continue
        h = h.set_index("seed")
        for mt in METRICS:
            delta = (h[mt] - b[mt]).dropna()
            if delta.empty:
                continue
            rel = 100 * delta / b.loc[delta.index, mt]
            rec = dict(dataset=ds, Stage=st, alpha=al, metric=mt, n=len(rel),
                       mean_pct=rel.mean(), sd_pct=rel.std(),
                       n_worse=int((delta > 0).sum()))
            if HAVE_SCIPY and len(rel) >= 3 and rel.std() > 0:
                t = stats.ttest_rel(h.loc[rel.index, mt], b.loc[rel.index, mt])
                rec["t_p"] = float(t.pvalue)
                half = (stats.t.ppf(0.975, len(rel) - 1)
                        * rel.std(ddof=1) / np.sqrt(len(rel)))
                rec["ci_lo"], rec["ci_hi"] = rel.mean() - half, rel.mean() + half
            rows.append(rec)
eff = pd.DataFrame(rows)
eff.to_csv(os.path.join(B, "alpha_paired_effects.csv"), index=False)

for mt in METRICS:
    e = eff[(eff.metric == mt) & (eff.Stage != "S2")]
    print(f"\n--- {mt}: change vs alpha = 0, in % "
          f"(mean over paired seeds; negative = better) ---")
    print(e.pivot_table(index=["dataset", "Stage"], columns="alpha",
                        values="mean_pct")
           .to_string(float_format=lambda v: f"{v:+.2f}"))
    if "t_p" in e:
        n_t = len(e.dropna(subset=["t_p"]))
        sig = e[e.t_p < 0.05]
        print(f"\npaired t-test p < 0.05: {len(sig)}/{n_t} cells "
              f"(exact Wilcoxon cannot reach 0.05 at n = 5; floor 0.0625)")
        better = sig[sig.mean_pct < 0]
        worse = sig[sig.mean_pct > 0]
        print(f"  significantly BETTER than alpha = 0: {len(better)}")
        if len(better):
            print(better[["dataset", "Stage", "alpha", "mean_pct",
                          "ci_lo", "ci_hi", "t_p"]]
                  .sort_values("mean_pct")
                  .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        print(f"  significantly WORSE  than alpha = 0: {len(worse)}")
        if len(worse):
            print(worse[["dataset", "Stage", "alpha", "mean_pct",
                         "ci_lo", "ci_hi", "t_p"]]
                  .sort_values("mean_pct", ascending=False).head(10)
                  .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

rule("Study 9  effect size: alpha-grid spread in units of one seed's sd")
nf = base.groupby(["dataset", "Stage"])[METRICS].std()
nm = base.groupby(["dataset", "Stage"])[METRICS].mean()
out = []
for mt in METRICS:
    for (ds, st), g in d[d.Stage != "S2"].groupby(["dataset", "Stage"]):
        sweep = g.groupby("alpha_target")[mt].mean()
        spread = 100 * (sweep.max() - sweep.min()) / sweep.mean()
        sd = 100 * nf.loc[(ds, st), mt] / nm.loc[(ds, st), mt]
        out.append(dict(metric=mt, dataset=ds, Stage=st,
                        best_alpha=float(sweep.idxmin()),
                        alpha_spread_pct=spread, seed_sd_pct=sd,
                        ratio=spread / sd if sd else np.nan))
o = pd.DataFrame(out)
print(o.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(f"\nmedian ratio {o.ratio.median():.2f}   "
      f"cells with ratio < 2 (not separable from run noise): "
      f"{int((o.ratio < 2).sum())}/{len(o)}")

rule("Study 9  early stopping confound at large alpha")
es = d[d.Stage == "S3"].pivot_table(index="dataset", columns="alpha_target",
                                    values="stop_epoch", aggfunc="mean")
print("mean stop_epoch for S3 by alpha (training length is not held fixed):")
print(es.to_string(float_format=lambda v: f"{v:.1f}"))
print("\nA weighted objective degrades the monitoring MSE sooner, so a large "
      "alpha also means far fewer epochs.  At the top of the grid 'more shock "
      "weight' and 'less training' are not separable in this design.")
print(f"\nwrote {B}/alpha_paired_effects.csv")
