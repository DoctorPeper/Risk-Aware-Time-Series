"""Study 11 -- select the risk-conditioning parameters on the cost they target.

The released S6 chooses (gamma, tau_sigma) by minimising validation MAE, then
is evaluated under an asymmetric cost. That is a mismatch the decision-cost
analysis made visible: MAE is symmetric, the objective is not, and the best
constant shrinkage stayed at 0.64 for every cost ratio from 1 to 10 -- the
selection simply does not respond to asymmetry. Reviewer 1's fourth point asks
what happens when the selection criterion is the cost the rule is meant to
reduce. This runner answers that, and in doing so gives S6 its strongest
available form before it is compared against the quantile rule.

The cost is the one used throughout:

    C(y, yhat) = mean[ kappa * max(y - yhat, 0) + max(yhat - y, 0) ]

so kappa is the price of underprediction relative to overprediction.

Four selection rules are run on identical predictions, which is what makes the
comparison a comparison of selection rather than of training:

  MAE          the released rule: validation MAE, symmetric. The reference.
  cost         validation cost at the same kappa the test is scored at. This
               is the charitable reading of S6 the reviewer asks for.
  cost-mixed   validation cost at a FIXED kappa = 5 while test kappa varies,
               which is the realistic case where the deployed ratio differs
               from the one tuned for. Reported because selecting per kappa
               quietly assumes the operator retunes for every cost ratio.
  quantile     no (gamma, tau_sigma) at all: the Gaussian cost-optimal
               quantile of the same predictive distribution,
               yhat = y_t + mu + Phi^{-1}(q) * sigma_level with
               q = kappa / (kappa + 1). This is the ceiling S6 is being
               measured against, computed from the same fit.

What this can and cannot settle. If cost-based selection closes the gap to the
quantile, the earlier conclusion was an artifact of the criterion and the
manuscript must be corrected. If the gap persists, the conclusion stands on
stronger ground than before, because S6 will have been given the selection it
was entitled to. Either way the direction decomposition still applies: the
runner therefore also records the cost split by the sign of the predicted
change, so a gain that is merely directional cannot be mistaken for one that
uses the uncertainty.

Note on what is selected where. Every selection uses the held-out monitoring
slice only -- the final 20% of the development period. sigma's reference
statistics (mean and sd, used to z-score it) also come from that slice, as in
the released code, so the test-time application uses no test-period quantity.

Outputs (--out results/ext_full/cost_selection):
  selection_perseed.csv   one row per (dataset, seed, kappa, rule): the chosen
                          parameters, the validation score they were chosen
                          by, and the test cost, globally and on shocks
  selection_summary.csv   seed means with paired CIs against the MAE rule
  direction_perseed.csv   test cost split by sign of the predicted change

Usage
  python run_cost_selection.py --device cuda --seeds 1      # smoke test
  python run_cost_selection.py --device cuda --seeds 10     # the study
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import expand, resolve
from src.pipeline import (LADDER_EPOCHS, PATIENCE, _fit_shock_variant, denorm,
                          loader, prep, set_seed)
from src.risk import (GAMMA_GRID, TAU_SIG_GRID, norm_sigma, reconstruct,
                      risk_conditioned_delta)

RATIOS = (1, 2, 5, 10)
MIXED_KAPPA = 5.0   # the ratio 'cost-mixed' tunes for, whatever the test ratio


def cost(y, yhat, cr):
    """Piecewise-linear asymmetric cost; cr = kappa prices underprediction."""
    e = np.asarray(y, float) - np.asarray(yhat, float)
    return float(np.mean(cr * np.clip(e, 0, None) + np.clip(-e, 0, None)))


def fit_s5(key, seed, tau, device, patience):
    """One S5 fit: heteroscedastic regression with the auxiliary head.

    Returns everything both the selection and the evaluation need, in the two
    unit systems they use. mu and sigma come out of the network on the
    STANDARDISED Delta target; mu is denormalised for reconstruction, while
    sigma is kept in both forms -- z-scored against the validation slice for
    the gating rule (which only ever sees its z-score, so its scale cancels)
    and multiplied by the target sd for the quantile rule (which needs it in
    level units to add to a level forecast).
    """
    set_seed(seed)
    c = prep(key, None, None, tau, resolve(key).main_window, use_delta=True,
             horizon=1)
    s_tr = c["s_tr"]
    dl = loader(c["Xtr"], c["ytr"], s=s_tr, bs=64)
    pos_w = torch.tensor([(len(s_tr) - s_tr.sum()) / max(s_tr.sum(), 1)],
                         dtype=torch.float32, device=device)
    # ``patience=None`` means "the released early-stopping rule"; the fitting
    # routine itself takes a number, so the default is resolved here exactly as
    # stage_ladder resolves it.
    pat = PATIENCE if patience is None else int(patience)
    mu, logvar, mu_va, logvar_va, ep = _fit_shock_variant(
        c, dl, pos_w, device, seed, LADDER_EPOCHS, 0.5,
        heteroscedastic=True, with_head=True, patience=pat)

    sig_te = np.sqrt(np.exp(logvar))        # standardised Delta units
    sig_va = np.sqrt(np.exp(logvar_va))
    ref_mean, ref_std = float(sig_va.mean()), float(sig_va.std())
    return dict(
        ctx=c, stop_epoch=ep,
        mu_te=denorm(mu, c), mu_va=denorm(mu_va, c),
        sig_te_n=norm_sigma(sig_te, ref_mean, ref_std),
        sig_va_n=norm_sigma(sig_va, ref_mean, ref_std),
        # level-scale sigma for the quantile rule
        sig_te_level=sig_te * c["ytr_sd"], sig_va_level=sig_va * c["ytr_sd"])


def _eval_mask(c, scope):
    v = np.asarray(c["valid_te"], bool)
    return v & np.asarray(c["s_te"], bool) if scope == "shock" else v


def select_params(f, criterion, kappa, gammas=GAMMA_GRID, taus=TAU_SIG_GRID):
    """Grid-search (gamma, tau_sigma) on the monitoring slice.

    criterion 'MAE' reproduces the released rule exactly; 'cost' uses the
    asymmetric cost at ``kappa``. Only validation arrays are touched.

    The grid matters as much as the criterion. The released grid is 3x3
    (gamma in {1,2,4}, tau_sigma in {1,1.5,2}), which is coarse enough that a
    symmetric and an asymmetric criterion can land on the same point -- in
    which case "cost selection does not help" would be a statement about the
    grid, not about the criterion. Run the study twice, once on the released
    grid so the MAE arm reproduces the paper and once on a finer one, and
    report both.
    """
    surf = surface(f, criterion, kappa, gammas, taus)
    i = int(np.argmin(surf["score"]))
    return surf["gamma"][i], surf["tau"][i], float(surf["score"][i])


def surface(f, criterion, kappa, gammas=GAMMA_GRID, taus=TAU_SIG_GRID):
    """The whole validation score surface, not only its minimum.

    Keeping the surface is what lets the study say something when the two
    criteria agree. If cost-based and MAE-based selection land on the same
    point, that can mean the criterion does not matter here, or that the grid
    is too coarse to express the difference, or that the minimum is pinned to
    a boundary and neither criterion was free to move. Those are different
    conclusions and the surface distinguishes them.
    """
    c = f["ctx"]
    yv, bv = c["true_level_va"], c["base_va"]
    vv = np.asarray(c["valid_va"], bool)
    gs, ts_, sc, mw = [], [], [], []
    for g in gammas:
        for ts in taus:
            dx, w = risk_conditioned_delta(f["mu_va"], f["sig_va_n"], g, ts)
            pv = reconstruct(dx, bv)
            s = (float(np.mean(np.abs(yv[vv] - pv[vv]))) if criterion == "MAE"
                 else cost(yv[vv], pv[vv], kappa))
            gs.append(float(g))
            ts_.append(float(ts))
            sc.append(s)
            mw.append(float(w.mean()))
    return dict(gamma=np.array(gs), tau=np.array(ts_),
                score=np.array(sc), mean_w=np.array(mw))


def on_boundary(g, ts, gammas, taus):
    """True when the chosen point sits on the edge of the grid.

    A boundary minimum means the criterion wanted to go further than the grid
    allowed, so the selected value is a property of the grid rather than of
    the criterion, and the grid should be widened before the number is
    quoted.
    """
    return bool(g in (min(gammas), max(gammas))
                or ts in (min(taus), max(taus)))


def quantile_forecast(f, kappa, split="te"):
    """Gaussian cost-optimal quantile on the same predictive distribution."""
    c = f["ctx"]
    q = kappa / (kappa + 1.0)
    base = c["base_te"] if split == "te" else c["base_va"]
    mu = f["mu_te"] if split == "te" else f["mu_va"]
    sig = f["sig_te_level"] if split == "te" else f["sig_va_level"]
    return base + mu + norm.ppf(q) * sig


def evaluate_rules(f, key, seed, gammas=GAMMA_GRID, taus=TAU_SIG_GRID):
    """Every selection rule, on identical predictions."""
    c = f["ctx"]
    rows, dir_rows, surf_rows = [], [], []
    for kappa in RATIOS:
        plain = reconstruct(f["mu_te"], c["base_te"])      # S5, no gating

        # How much the criterion can possibly matter, measured rather than
        # assumed: the agreement between the two validation surfaces over the
        # same grid. A Spearman near 1 means every grid point is ranked the
        # same way by MAE and by the asymmetric cost, so no selection rule
        # built on this grid can separate them -- which is a result about the
        # rule, not a failure of the experiment.
        sm = surface(f, "MAE", None, gammas, taus)
        sct = surface(f, "cost", kappa, gammas, taus)
        rho = (float(stats.spearmanr(sm["score"], sct["score"]).statistic)
               if len(sm["score"]) > 2 else np.nan)
        for j in range(len(sm["score"])):
            surf_rows.append(dict(
                dataset=key, seed=seed, kappa=kappa,
                gamma=sm["gamma"][j], tau_sigma=sm["tau"][j],
                mean_w=sm["mean_w"][j], val_MAE=sm["score"][j],
                val_cost=sct["score"][j]))

        rules = {}
        for rule, crit, kap in (("MAE", "MAE", None),
                                ("cost", "cost", kappa),
                                ("cost-mixed", "cost", MIXED_KAPPA)):
            g, ts, vscore = select_params(f, crit, kap, gammas, taus)
            dx, w = risk_conditioned_delta(f["mu_te"], f["sig_te_n"], g, ts)
            rules[rule] = dict(pred=reconstruct(dx, c["base_te"]), gamma=g,
                               tau_sigma=ts, val_score=vscore,
                               mean_w=float(w.mean()))
        # At kappa = 1 the cost is symmetric, q = 0.5 and Phi^{-1}(0.5) = 0, so
        # the quantile rule must reduce to the ungated S5 forecast exactly.
        # That identity is the one closed-form check available on these
        # predictions: if it fails, the sigma units or the reconstruction are
        # wrong and every cost number below is wrong with them.
        if kappa == 1:
            qp = quantile_forecast(f, 1)
            dev = float(np.max(np.abs(qp - plain)))
            if dev > 1e-9 * max(float(np.max(np.abs(plain))), 1.0):
                raise SystemExit(
                    f"quantile(kappa=1) does not reduce to S5 on {key} "
                    f"seed {seed}: max deviation {dev:.3e}. Refusing to "
                    f"report cost numbers.")

        rules["quantile"] = dict(pred=quantile_forecast(f, kappa), gamma=np.nan,
                                 tau_sigma=np.nan, mean_w=np.nan,
                                 val_score=cost(
                                     c["true_level_va"][np.asarray(c["valid_va"], bool)],
                                     quantile_forecast(f, kappa, "va")[
                                         np.asarray(c["valid_va"], bool)],
                                     kappa))
        rules["S5 plain"] = dict(pred=plain, gamma=np.nan, tau_sigma=np.nan,
                                 mean_w=np.nan, val_score=np.nan)

        for rule, d in rules.items():
            rec = dict(dataset=key, seed=seed, kappa=kappa, rule=rule,
                       gamma=d["gamma"], tau_sigma=d["tau_sigma"],
                       val_score=d["val_score"], mean_w=d["mean_w"],
                       stop_epoch=f["stop_epoch"],
                       surface_spearman=rho,
                       boundary=(on_boundary(d["gamma"], d["tau_sigma"],
                                             gammas, taus)
                                 if np.isfinite(d["gamma"]) else False))
            for scope in ("global", "shock"):
                m = _eval_mask(c, scope)
                rec[f"cost {scope}"] = (cost(c["true_level_te"][m], d["pred"][m],
                                             kappa) if m.any() else np.nan)
                rec[f"n {scope}"] = int(m.sum())
            rows.append(rec)

            # Direction split: the sign of the PREDICTED change, which is what
            # a shrinkage rule acts on. Without this a gain that merely raises
            # forecasts where a decrease is predicted reads as a gain from
            # uncertainty.
            m = _eval_mask(c, "global")
            up = m & (f["mu_te"] > 0)
            dn = m & (f["mu_te"] <= 0)
            dir_rows.append(dict(
                dataset=key, seed=seed, kappa=kappa, rule=rule,
                cost_up=cost(c["true_level_te"][up], d["pred"][up], kappa)
                        if up.any() else np.nan,
                cost_dn=cost(c["true_level_te"][dn], d["pred"][dn], kappa)
                        if dn.any() else np.nan,
                n_up=int(up.sum()), n_dn=int(dn.sum()),
                shift_up=float(np.mean(d["pred"][up] - plain[up]))
                         if up.any() else np.nan,
                shift_dn=float(np.mean(d["pred"][dn] - plain[dn]))
                         if dn.any() else np.nan))
    return rows, dir_rows, surf_rows


def summarize(df):
    """Paired comparison of every rule against the released MAE selection."""
    out = []
    base = df[df.rule == "MAE"].set_index(["dataset", "seed", "kappa"])
    for (key, kappa, rule), g in df.groupby(["dataset", "kappa", "rule"]):
        if rule == "MAE":
            continue
        for scope in ("global", "shock"):
            col = f"cost {scope}"
            a, b = [], []
            for _, r in g.iterrows():
                k = (key, r.seed, kappa)
                if k in base.index:
                    a.append(float(r[col]))
                    b.append(float(base.loc[k, col]))
            a, b = np.asarray(a, float), np.asarray(b, float)
            ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
            if ok.sum() < 2:
                continue
            rel = 100.0 * (a[ok] - b[ok]) / b[ok]
            t = stats.ttest_rel(a[ok], b[ok])
            h = (stats.t.ppf(0.975, ok.sum() - 1)
                 * rel.std(ddof=1) / np.sqrt(ok.sum()))
            out.append(dict(dataset=key, kappa=kappa, rule=rule, scope=scope,
                            n=int(ok.sum()), mean_cost=float(a[ok].mean()),
                            mae_rule_cost=float(b[ok].mean()),
                            rel_vs_MAE_pct=float(rel.mean()),
                            ci_lo=float(rel.mean() - h),
                            ci_hi=float(rel.mean() + h),
                            p_value=float(t.pvalue)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/ext_full/cost_selection")
    ap.add_argument("--fixed-epochs", action="store_true")
    ap.add_argument("--gammas", default=",".join(f"{g:g}" for g in GAMMA_GRID),
                    help="gamma grid; the default is the released one, so the "
                         "MAE arm reproduces the paper")
    ap.add_argument("--taus", default=",".join(f"{t:g}" for t in TAU_SIG_GRID),
                    help="tau_sigma grid; widen it to give the cost criterion "
                         "room to differ from MAE")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pat = LADDER_EPOCHS if a.fixed_epochs else None
    gammas = tuple(float(v) for v in a.gammas.split(","))
    taus = tuple(float(v) for v in a.taus.split(","))
    print(f"grid: gamma {gammas}  tau_sigma {taus} "
          f"({len(gammas) * len(taus)} points)")
    rows, dir_rows, surf_rows = [], [], []
    for key in expand(a.datasets):
        for sd in range(a.seeds):
            print(f"[{key}] seed {sd}", flush=True)
            f = fit_s5(key, sd, a.tau, a.device, pat)
            r, d, sf = evaluate_rules(f, key, sd, gammas, taus)
            rows += r
            dir_rows += d
            surf_rows += sf

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "selection_perseed.csv"), index=False)
    pd.DataFrame(dir_rows).to_csv(
        os.path.join(a.out, "direction_perseed.csv"), index=False)
    pd.DataFrame(surf_rows).to_csv(
        os.path.join(a.out, "surface_perseed.csv"), index=False)

    s = summarize(df)
    s.to_csv(os.path.join(a.out, "selection_summary.csv"), index=False)

    print("\n== selected parameters (mean over seeds) ==")
    print(df[df.rule != "S5 plain"]
          .groupby(["dataset", "kappa", "rule"])[["gamma", "tau_sigma"]]
          .mean().round(3).to_string())

    print("\n== can the criterion matter here? ==")
    diag = (df[df.rule.isin(("MAE", "cost"))]
            .groupby(["dataset", "kappa"])
            .agg(surface_spearman=("surface_spearman", "mean"),
                 boundary_frac=("boundary", "mean"),
                 same_point=("gamma", lambda g: float(g.nunique() == 1)))
            .reset_index())
    print(diag.round(4).to_string(index=False))
    if (diag.boundary_frac > 0).any():
        print("  NOTE: some selections sit on the grid boundary -- the "
              "criterion wanted to go further than the grid allowed. Widen "
              "--gammas/--taus before quoting the selected values.")
    if (diag.surface_spearman > 0.99).all():
        print("  The two validation surfaces rank every grid point alike "
              "(Spearman > 0.99), so no selection rule on this grid can "
              "separate MAE from the asymmetric cost. The released rule was "
              "therefore not disadvantaged by its criterion.")

    print("\n== test cost vs the released MAE selection "
          "(negative = cheaper) ==")
    for scope in ("global", "shock"):
        print(f"-- {scope} --")
        for _, r in s[s.scope == scope].iterrows():
            star = "*" if r.p_value < 0.05 else " "
            print(f"  {star} {r.dataset:16s} k={r.kappa:<3g} {r.rule:12s} "
                  f"{r.rel_vs_MAE_pct:+7.2f}% "
                  f"[{r.ci_lo:+.2f},{r.ci_hi:+.2f}] p={r.p_value:.3g}")

    print(f"\nwrote {a.out}/selection_perseed.csv, selection_summary.csv, "
          f"direction_perseed.csv")


if __name__ == "__main__":
    main()
