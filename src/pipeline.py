"""
Dataset-agnostic experiment pipeline.

Every trainable configuration the paper reports is fitted and scored here, on
any benchmark registered in ``src.datasets``. Three properties matter enough to
name up front:

* a **validity mask**, so targets whose value or input window contains an
  interpolated measurement artifact are excluded from scoring rather than
  quietly credited to the model;
* **scale-free metrics** (``src.metrics``), so results from series differing by
  ten orders of magnitude in volume can be pooled at all;
* **resolution-aware windows**, so an input window means "one seasonal cycle"
  on hourly and on daily data alike.

Everything else -- the chronological 80/20 split, the monitoring slice taken
from the last 20% of the development period, training-period-only shock
statistics, training-period-only standardization, and the risk-parameter
selection protocol -- is deliberately identical to v1, because the point of the
extension is to test whether the v1 findings survive a change of dataset, not
to change the method at the same time.
"""
import numpy as np
import pandas as pd
import torch

from src import metrics as M
from src.data_utils import (chrono_split, make_delta, shock_labels, standardize,
                            windowize, windowize_h)
from src.datasets import load_series, resolve
from src.losses import reconstruct, soft_shock_loss
from src.models import (DLinear, NLinear, ProposedGRU, RNNForecaster,
                        SimpleInformer, SimpleTransformer)
from src.risk import norm_sigma, risk_conditioned_delta, select_risk_params
from src.train_utils import loader, predict_point, set_seed, train_point

# The constructor receives the input window size, because the linear
# baselines are window-parameterized while the recurrent and attention models
# are not; each entry therefore takes W and ignores it if it does not need it.
ARCHITECTURES = (("LSTM", lambda W: RNNForecaster("lstm")),
                 ("GRU", lambda W: RNNForecaster("gru")),
                 ("Transformer", lambda W: SimpleTransformer()),
                 ("Informer", lambda W: SimpleInformer()),
                 ("DLinear", lambda W: DLinear(W)),
                 ("NLinear", lambda W: NLinear(W)))

ALL_STAGES = ("S1", "S2", "S3", "S4", "S5", "S6")

# One training protocol for every configuration compared in this module.
#
# Earlier versions ran S1/S2 with early stopping and S3-S5 for a fixed epoch
# budget. That made the S3-S2 contrast -- the paper's shock-loss result --
# confound the objective under test with the way the model was fitted, in the
# one place the ladder claims to isolate a single component. Every stage now
# uses the same rule: at most LADDER_EPOCHS epochs, early stopping on the
# monitoring slice with patience PATIENCE, and restoration of the best state.
# The cap is the one S1/S2 and the architecture grid already used, so adding the
# rule to S3-S5 changes exactly the stages that lacked it and leaves the rest
# reproducing bit for bit.
#
# The monitored quantity is the point-prediction MSE on the monitoring slice
# for EVERY stage, including the heteroscedastic one. Using each stage's own
# training objective would reintroduce the asymmetry: a stage selected on NLL
# and a stage selected on MSE are not selected by the same rule, and the ladder
# would again differ in two things at once. Selecting on point error is also
# what the evaluation scores, and what the risk-parameter search in src.risk
# already uses.
LADDER_EPOCHS = 60
PATIENCE = 10

STAGE_NAMES = {
    "S1": "GRU (original-series)",
    "S2": "+ Delta-series",
    "S3": "+ Adaptive shock-aware loss",
    "S4": "+ Shock-probability head",
    "S5": "+ Heteroscedastic regression (NLL)",
    "S6": "+ Risk-conditioned inference (PROPOSED)",
}


def train_fit_idx(n, ratio=0.8):
    """Indices of the Delta-series belonging to the model-development period."""
    return np.arange(int(n * ratio))


# ------------------------------------------------------------------ preparation
def prep(spec, region=None, traffic=None, tau=2.0, W=7, use_delta=True,
         ratio=0.8, val_frac=0.2, horizon=1,
         use_delta_x=None, use_delta_y=None):
    """Tensors, reconstruction bases, shock masks and evaluation masks.

    The evaluation mask deserves a word. A window is scored only if neither its
    target nor any observation in its input span was interpolated. The mask is
    derived from the Delta-series artifact flags for BOTH the level and the
    Delta configuration, which means the original-series and Delta-series
    models are scored on exactly the same test targets. Without that, the
    headline Delta-vs-original comparison would be taken over two slightly
    different evaluation sets and the reduction it reports would be partly an
    artifact of which samples each configuration happened to be scored on.

    ``horizon`` selects a direct H-step-ahead task. Three things generalize
    together, and they have to generalize consistently or the comparison stops
    meaning anything:

    * the Delta-series target becomes the H-step change
      ``d^H_t = x_t - x_{t-H}``, so the reconstruction
      ``x_{t+H} = x_t + d^H_{t+H}`` still adds a predicted change to the last
      OBSERVED level rather than to a forecast of it;
    * the MASE-1 denominator becomes the H-step no-change forecast, so
      ``MASE < 1`` keeps its meaning ("beats persistence at this horizon") and
      headroom stays comparable across horizons;
    * the input window ends H steps before the target
      (:func:`windowize_h`), so no observation from inside the forecast
      horizon reaches the model.

    The shock label is deliberately NOT redefined per horizon: a shock is a
    property of the traffic (Eq. 4, on the one-step difference), not of the
    forecasting task, so the shock-only subset at every horizon contains the
    same events and the horizons stay comparable.

    At ``horizon=1`` every branch reduces to the one-step construction exactly.
    """
    spec = resolve(spec)
    H = int(horizon)
    x, dates, art = load_series(spec, region, traffic, return_mask=True)

    # one-step Delta and its shock labels: the shock definition never changes
    dx1, _ = make_delta(x)                         # length N-1
    s1, mu_d, sd_d = shock_labels(dx1, tau=tau, two_sided=True,
                                  fit_idx=train_fit_idx(len(dx1), ratio))
    shock_at = s1[H - 1:]          # shock label of time j+H, length N-H

    dH = x[H:] - x[:-H]                            # length N-H
    x_base = x[:-H]                # reconstruct x[j+H] = x_base[j] + dH[j]
    true_level_arr = x[H:]
    art_dH = art[H:] | art[:-H]    # a Delta is contaminated if either end was

    # ``use_delta`` switches the input window and the target together, which
    # is what the ladder's S2 does.  Reviewer 1 point 6 asks for the two to be
    # separated, so they can be set independently; both default to use_delta,
    # and with the defaults this is the same construction as before (windowize_h
    # is pure, so calling it twice on one signal reproduces the single call).
    ux = use_delta if use_delta_x is None else bool(use_delta_x)
    uy = use_delta if use_delta_y is None else bool(use_delta_y)
    Xw, _, idx = windowize_h(dH if ux else true_level_arr, W, H)
    _, yw, _ = windowize_h(dH if uy else true_level_arr, W, H)
    tgt = idx + H
    syw = shock_at[tgt].astype(np.int64)
    artw, art_tgt, _ = windowize_h(art_dH.astype(np.float32), W, H)
    valid_w = ~(artw.astype(bool).any(axis=1) | art_tgt.astype(bool))

    base_w = x_base[tgt]
    true_level = true_level_arr[tgt]
    dates_w = dates[H:][tgt]

    # Chronological 80/20 development/test split. The development period is
    # split again: the earlier 80% of it (64% of the series) fits the model and
    # the final 20% (16% of the series) is HELD OUT for model selection --
    # early stopping and the risk-parameter grid.
    #
    # The slice used to be left inside the training set. Instrumenting the
    # stopping epoch showed what that cost: the monitored loss was in-sample,
    # so it fell almost monotonically, patience never fired, and S2/S3/S4 ran
    # to the epoch cap in essentially every run while S1 stopped on its own at
    # roughly half of it. "Early stopping with patience 10" was then true only
    # formally, and the stages being compared were separated by their training
    # budget as well as by the component under test. Holding the slice out
    # makes the monitored loss out-of-sample, so the rule it implements is the
    # rule the paper describes.
    tr, te = chrono_split(len(Xw), ratio)
    k_va = int(len(tr) * (1.0 - val_frac))
    fit, va = tr[:k_va], tr[k_va:]

    # Standardization statistics come from the fitting portion alone, so the
    # held-out slice is out-of-sample for the scaling as well as for the loss.
    Xtr, Xte, _, _ = standardize(Xw[fit], Xw[te])
    Xva = (Xw[va] - Xw[fit].mean()) / (Xw[fit].std() + 1e-8)
    ytr_mu, ytr_sd = yw[fit].mean(), yw[fit].std() + 1e-8
    ytr = (yw[fit] - ytr_mu) / ytr_sd
    yva = (yw[va] - ytr_mu) / ytr_sd

    # The MASE denominators and the shock labels are properties of the SERIES,
    # not of a fitted model: they define the evaluation subset and the scaling
    # every configuration is judged against, so they are estimated once on the
    # whole development period and are identical across configurations. No test
    # observation enters either.
    lvl_tr = true_level[tr]
    # the no-change reference for a direct H-step task is the H-step naive
    # forecast; at H = 1 this is the one-step denominator used throughout
    denom1 = M.naive_denominator(lvl_tr, H)
    denom_s = M.naive_denominator(lvl_tr, spec.season)

    # The prospective (development-only) headroom analysis needs the error of
    # the no-change forecast ON THE MONITORING SLICE, not on the development
    # period as a whole: it is the denominator of a scaled error computed over
    # exactly the targets the level model is scored on there. Taking it from
    # those targets themselves -- |x_t - x_{t-H}| at each monitored target --
    # keeps numerator and denominator on one sample, which is what makes the
    # ratio readable as "how far the level model is from persistence, measured
    # without touching the test period". No test observation enters it.
    _va_gap = np.abs(true_level[va] - base_w[va])
    _va_ok = valid_w[va]
    denom1_va = float(_va_gap[_va_ok].mean()) if _va_ok.any() else float("nan")

    return dict(
        spec=spec, region=region or spec.primary[0],
        traffic=traffic or spec.primary[1], tau=tau, W=W,
        # ``to_level`` branches on this, and reconstruction is a property of
        # the TARGET representation, not of the input window.
        use_delta=uy, use_delta_x=ux, use_delta_y=uy,
        horizon=H,
        Xtr=Xtr, ytr=ytr, ytr_mu=ytr_mu, ytr_sd=ytr_sd,
        Xte=Xte, y_raw_te=yw[te], s_te=syw[te], base_te=base_w[te],
        true_level_te=true_level[te], dates_te=dates_w[te], valid_te=valid_w[te],
        # Absolute position of each scored target, so an analysis can recover
        # which observations of the ORIGINAL series a target spans. Target j
        # is x[H + tgt[j]], its reconstruction base is x[tgt[j]], and the
        # one-step changes inside its forecast horizon are
        # dx1[tgt[j] : tgt[j] + H]. Two studies need this and both would
        # otherwise reconstruct the indexing by hand from dates: the
        # within-horizon shock population (reviewer 1 point 11) and the
        # temporally aligned bootstrap over series with different test
        # windows (reviewer 1 point 7). Carrying the index is exact where
        # re-deriving it is not.
        tgt_te=tgt[te], tgt_va=tgt[va],
        Xva=Xva, yva=yva, s_va=syw[va], base_va=base_w[va],
        true_level_va=true_level[va], valid_va=valid_w[va],
        # shock labels of the FITTING windows: what the adaptive loss up-weights
        # and what the auxiliary head's positive weight is computed from
        s_tr=syw[fit],
        denom1=denom1, denom_s=denom_s, denom1_va=denom1_va,
        mu_delta_train=float(mu_d), sd_delta_train=float(sd_d),
        n_train=len(fit), n_test=len(te), n_val=len(va),
        n_test_shocks=int((syw[te] * valid_w[te]).sum()),
        n_artifact_excluded=int((~valid_w[te]).sum()),
    )


def denorm(pred_std, ctx):
    return pred_std * ctx["ytr_sd"] + ctx["ytr_mu"]


def to_level(pred_signal, ctx):
    return reconstruct(pred_signal, ctx["base_te"]) if ctx["use_delta"] else pred_signal


def score(ctx, pred_level):
    """Global and shock-only metrics on the evaluable test subset."""
    return M.evaluate(ctx["true_level_te"], pred_level, ctx["s_te"],
                      valid=ctx["valid_te"], denom1=ctx["denom1"],
                      denom_s=ctx["denom_s"])


def to_level_va(pred_signal, ctx):
    return reconstruct(pred_signal, ctx["base_va"]) if ctx["use_delta"] else pred_signal


def score_va(ctx, pred_level_va):
    """The same metric block, on the HELD-OUT monitoring slice.

    This exists for one analysis. Headroom is defined as the level model's
    error relative to a no-change forecast, and the Delta-series benefit is
    defined as the reduction from that same level model's error; measured on
    the test period, the two quantities share a term, and a reader is entitled
    to ask how much of their association that alone produces. Scoring the level
    model on the monitoring slice gives a headroom estimate that is computed
    before the test period is touched at all, so pairing it with the test-period
    benefit leaves the predictor and the outcome with no observation in common.

    The scaling denominator is the no-change error on the monitored targets
    (``denom1_va``) rather than the development-period denominator, so the
    ratio compares numerator and denominator on one sample. The seasonal
    denominator is not carried over: it would need lagged levels the monitoring
    slice does not store, and headroom is a one-step-persistence statement.
    """
    m = M.evaluate(ctx["true_level_va"], pred_level_va, ctx["s_va"],
                   valid=ctx["valid_va"], denom1=ctx["denom1_va"])
    return {f"Val {k}": v for k, v in m.items()}


# ------------------------------------------------------------------- experiments
def arch_grid(spec, region=None, traffic=None, tau=2.0, device="cpu", seed=0,
              windows=None, horizon=1, models=None):
    """Original-series vs Delta-series across architectures and windows.

    Both configurations see the same seed, the same windows and, by
    construction of ``valid_te``, the same test targets.

    NLinear deserves a note. On an original-series window it already predicts
    a change and reconstructs the level, so it is a Delta-series model with a
    single linear layer. Its two rows are therefore expected to be close to one
    another, and the size of the gap between NLinear-on-levels and the
    Delta-series recurrent models is the cleanest available measure of how much
    the reformulation -- rather than the network -- is doing.
    """
    spec = resolve(spec)
    windows = windows or spec.windows
    archs = ARCHITECTURES if models is None else tuple(
        (n, c) for n, c in ARCHITECTURES if n in set(models))
    rows = []
    for name, ctor in archs:
        for W in windows:
            for use_delta in (False, True):
                set_seed(seed)
                ctx = prep(spec, region, traffic, tau, W, use_delta=use_delta,
                           horizon=horizon)
                model = train_point(ctor(W), loader(ctx["Xtr"], ctx["ytr"]),
                                    device, epochs=LADDER_EPOCHS,
                                    patience=PATIENCE,
                                    val=(ctx["Xva"], ctx["yva"]))
                lvl = to_level(denorm(predict_point(model, ctx["Xte"], device), ctx),
                               ctx)
                r = dict(dataset=spec.key, Region=ctx["region"],
                         Traffic=ctx["traffic"], Model=name, Window=W,
                         seed=seed, tau=tau, horizon=ctx["horizon"])
                r["Input Type"] = "Delta-series" if use_delta else "Original-series"
                r.update(score(ctx, lvl))
                rows.append(r)
    return pd.DataFrame(rows)


def _fit_shock_variant(ctx, dl, pos_w, device, seed, epochs, lam_bce,
                       heteroscedastic, with_head, patience=PATIENCE,
                       alpha_log=None, a_init=0.0, freeze_alpha=False,
                       force_proposed=False):
    """One training run of the shock-aware family (stages S3/S4/S5).

    The three stages differ only in which of two switches is on -- an auxiliary
    shock-probability head, and a heteroscedastic rather than point regression
    objective -- so they share one training routine. Keeping them in separate
    copies is how the optimizer, the epoch budget or the adaptive-alpha
    parameterization silently drift apart between stages that a table then
    presents as a controlled comparison.

    Model selection is the same rule ``train_point`` applies to S1 and S2:
    monitor the point-prediction MSE on the monitoring slice after every epoch,
    stop after ``patience`` epochs without improvement, and restore the best
    state. ``alpha`` is restored with the weights, since it is part of the
    fitted model even though only the predictions are read back.
    """
    set_seed(seed)
    # The released ladder switches backbone with the component: S2/S3 use
    # RNNForecaster and S4/S5 use ProposedGRU.  For a factorial over the three
    # components that is a confound, so ``force_proposed`` keeps ProposedGRU
    # everywhere and simply ignores the heads a cell does not use.
    model = ProposedGRU().to(device) \
        if (with_head or heteroscedastic or force_proposed) \
        else RNNForecaster("gru").to(device)
    # ``freeze_alpha`` turns the shock weight into a fixed hyperparameter:
    # the tensor is a constant and is kept out of the optimizer, so nothing but
    # the model is fitted.  Everything else -- seed, optimizer, epoch budget,
    # stopping rule -- is untouched, which is what makes a sweep over a_init
    # with freeze_alpha=True an ablation of alpha alone.
    alpha = torch.full((1,), float(a_init), device=device,
                       requires_grad=not freeze_alpha)
    params = list(model.parameters())
    if not freeze_alpha:
        params.append(alpha)
    opt = torch.optim.Adam(params, lr=1e-3)

    xv_mon = torch.tensor(ctx["Xva"]).to(device)
    yv_mon = torch.tensor(ctx["yva"]).to(device)
    best, wait, best_state = float("inf"), 0, None

    stop_epoch = 0
    n_steps = 0
    for ep in range(epochs):
        stop_epoch = ep + 1
        model.train()
        grad_a_sum, shock_sum, shock_n, n_batches = 0.0, 0.0, 0, 0
        for xb, yb, sb in dl:
            xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
            opt.zero_grad()
            a = torch.nn.functional.softplus(alpha)
            if isinstance(model, ProposedGRU):
                mu, logvar, logit = model(xb)
            else:
                mu, logvar, logit = model(xb), None, None
            if heteroscedastic:
                inv = torch.exp(-logvar)
                nll = 0.5 * ((yb - mu) ** 2 * inv + logvar)
                loss = ((1.0 + a * sb.float()) * nll).mean()
            else:
                loss = soft_shock_loss(mu, yb, sb, alpha=a)
            if with_head:
                loss = loss + lam_bce * torch.nn.functional.\
                    binary_cross_entropy_with_logits(logit, sb.float(),
                                                     pos_weight=pos_w)
            loss.backward()
            if alpha_log is not None:
                n_batches += 1
                grad_a_sum += (float(alpha.grad.detach().cpu())
                               if alpha.grad is not None else float("nan"))
                with torch.no_grad():
                    if sb.any():
                        base = (nll.detach() if heteroscedastic
                                else ((mu - yb) ** 2).detach())
                        shock_sum += float(base[sb.bool()].sum())
                        shock_n += int(sb.sum())
            opt.step()
            n_steps += 1

        # identical stopping rule to train_point: validation point error
        model.eval()
        with torch.no_grad():
            out_v = model(xv_mon)
            mu_v = out_v[0] if isinstance(out_v, tuple) else out_v
            monitor = torch.nn.functional.mse_loss(mu_v, yv_mon).item()
        if alpha_log is not None:
            alpha_log.append(dict(
                epoch=stop_epoch, steps=n_steps,
                a_raw=float(alpha.detach().cpu()),
                alpha=float(torch.nn.functional.softplus(
                    alpha.detach()).cpu()),
                grad_a_mean=grad_a_sum / max(n_batches, 1),
                shock_base_mean=(shock_sum / shock_n if shock_n
                                 else float("nan")),
                monitor=monitor))
        if monitor < best - 1e-6:
            best, wait = monitor, 0
            best_state = ({k: v.detach().clone()
                           for k, v in model.state_dict().items()},
                          alpha.detach().clone())
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state[0])
        with torch.no_grad():
            alpha.copy_(best_state[1])

    if alpha_log is not None:
        # epoch == -1 marks the early-stopping checkpoint that is restored and
        # scored -- not the end-of-training value.
        alpha_log.append(dict(
            epoch=-1, steps=n_steps,
            a_raw=float(alpha.detach().cpu()),
            alpha=float(torch.nn.functional.softplus(alpha.detach()).cpu()),
            grad_a_mean=float("nan"), shock_base_mean=float("nan"),
            monitor=best))

    model.eval()
    with torch.no_grad():
        xt = torch.tensor(ctx["Xte"]).to(device)
        xv = torch.tensor(ctx["Xva"]).to(device)
        if isinstance(model, ProposedGRU):
            mu_te, logvar_te, _ = model(xt)
            mu_va, logvar_va, _ = model(xv)
            out = (mu_te.cpu().numpy(), logvar_te.cpu().numpy(),
                   mu_va.cpu().numpy(), logvar_va.cpu().numpy())
        else:
            out = (model(xt).cpu().numpy(), None, model(xv).cpu().numpy(), None)
    return out + (stop_epoch,)


def stage_ladder(spec, region=None, traffic=None, tau=2.0, device="cpu", seed=0,
                 W=None, lam_bce=0.5, stages=ALL_STAGES, horizon=1,
                 score_val=False, a_init=0.0, freeze_alpha=False,
                 patience=None):
    """The incremental framework, one component at a time (v1 Table 15).

    S1 GRU on the original series
    S2 + Delta-series representation                (Eq. 1-3)
    S3 + adaptive soft shock-aware loss             (Eq. 6)
    S4 + shock-probability head                     (Eq. 7)
    S5 + heteroscedastic regression                 (Eq. 8-9)
    S6 + risk-conditioned inference == PROPOSED     (Eq. 10-11)

    The epoch budget, the optimizer and the risk-parameter selection protocol
    are fixed here and shared by every stage; only the component under test
    changes from one stage to the next.

    ``stages`` restricts which stages are trained. The cross-series study runs
    hundreds of series and needs only the S1/S2 contrast plus the shock head,
    so paying for the heteroscedastic and risk stages on every one of them
    would buy nothing. Skipped stages are simply absent from the returned
    frame; S6 additionally pulls in S5, since it is an inference rule applied
    to S5's uncertainty estimate.
    """
    spec = resolve(spec)
    W = W or spec.main_window
    # ``patience=None`` keeps the released early-stopping rule.  Setting it to
    # the epoch budget disables stopping without touching anything else, which
    # is how the alpha sweep holds the number of gradient steps fixed: a
    # weighted objective degrades the monitored loss sooner, so a large alpha
    # otherwise also means far fewer epochs and "more shock weight" cannot be
    # separated from "less training".  Best-state restore still applies, so
    # model selection stays out-of-sample either way.
    pat = PATIENCE if patience is None else int(patience)
    stages = tuple(stages)
    if "S6" in stages and "S5" not in stages:
        stages = stages + ("S5",)
    rows, preds = [], {}

    def rec(stage, ctx, pred, extra=None, pred_va=None):
        r = dict(dataset=spec.key, label=spec.label, Region=ctx["region"],
                 Traffic=ctx["traffic"], Window=W, tau=tau, seed=seed,
                 horizon=int(horizon), Stage=stage,
                 Configuration=STAGE_NAMES[stage],
                 a_init=float(a_init),
                 alpha_mode="fixed" if freeze_alpha else "learned")
        r.update(score(ctx, pred))
        # Off by default: adding columns is free, but the monitoring-slice
        # forward pass is not, and every existing artifact was produced without
        # it. Turning it on changes nothing that is already scored -- no RNG is
        # consumed by an eval-mode forward pass -- so a run with score_val=True
        # reproduces the test-period numbers of a run without it, which is the
        # cross-check the prospective-headroom study runs first.
        if score_val and pred_va is not None:
            r.update(score_va(ctx, pred_va))
            r["Val naive MAE"] = ctx["denom1_va"]
        if extra:
            r.update(extra)
        rows.append(r)
        preds[f"{stage.lower()}_level"] = pred

    # ---- S1 : GRU on the original (level) series ---------------------------
    if "S1" in stages:
        set_seed(seed)
        c0 = prep(spec, region, traffic, tau, W, use_delta=False,
                  horizon=horizon)
        m1 = train_point(RNNForecaster("gru"), loader(c0["Xtr"], c0["ytr"]), device,
                         epochs=LADDER_EPOCHS, patience=pat,
                         val=(c0["Xva"], c0["yva"]))
        va1 = (to_level_va(denorm(predict_point(m1, c0["Xva"], device), c0), c0)
               if score_val else None)
        rec("S1", c0, to_level(denorm(predict_point(m1, c0["Xte"], device), c0), c0),
            extra=dict(stop_epoch=getattr(m1, "stop_epoch", float("nan"))),
            pred_va=va1)

    # ---- S2 : + Delta-series ----------------------------------------------
    set_seed(seed)
    c = prep(spec, region, traffic, tau, W, use_delta=True, horizon=horizon)
    s_tr = c["s_tr"]
    if "S2" in stages:
        m2 = train_point(RNNForecaster("gru"), loader(c["Xtr"], c["ytr"]), device,
                         epochs=LADDER_EPOCHS, patience=pat,
                         val=(c["Xva"], c["yva"]))
        va2 = (to_level_va(denorm(predict_point(m2, c["Xva"], device), c), c)
               if score_val else None)
        rec("S2", c, to_level(denorm(predict_point(m2, c["Xte"], device), c), c),
            extra=dict(stop_epoch=getattr(m2, "stop_epoch", float("nan"))),
            pred_va=va2)

    dl = loader(c["Xtr"], c["ytr"], s=s_tr, bs=64)
    pos_w = torch.tensor([(len(s_tr) - s_tr.sum()) / max(s_tr.sum(), 1)],
                         dtype=torch.float32, device=device)

    # ---- S3 : + adaptive soft shock-aware loss -----------------------------
    if "S3" in stages:
        mu, _, mu_va, _, ep3 = _fit_shock_variant(c, dl, pos_w, device, seed,
                                              LADDER_EPOCHS, lam_bce,
                                              heteroscedastic=False,
                                              with_head=False,
                                              a_init=a_init,
                                              freeze_alpha=freeze_alpha,
                                              patience=pat)
        rec("S3", c, to_level(denorm(mu, c), c), extra=dict(stop_epoch=ep3),
            pred_va=(to_level_va(denorm(mu_va, c), c) if score_val else None))

    # ---- S4 : + shock-probability head -------------------------------------
    if "S4" in stages:
        mu, _, mu_va, _, ep4 = _fit_shock_variant(c, dl, pos_w, device, seed,
                                              LADDER_EPOCHS, lam_bce,
                                              heteroscedastic=False,
                                              with_head=True,
                                              a_init=a_init,
                                              freeze_alpha=freeze_alpha,
                                              patience=pat)
        rec("S4", c, to_level(denorm(mu, c), c), extra=dict(stop_epoch=ep4),
            pred_va=(to_level_va(denorm(mu_va, c), c) if score_val else None))

    # ---- S5 : + heteroscedastic regression ---------------------------------
    sig = w_t = dx_risk = None
    gamma = tau_sig = float("nan")
    if "S5" in stages:
        mu5, logvar5, mu_va, logvar_va, ep5 = _fit_shock_variant(
            c, dl, pos_w, device, seed, LADDER_EPOCHS, lam_bce,
            heteroscedastic=True, with_head=True,
            a_init=a_init, freeze_alpha=freeze_alpha, patience=pat)
        rec("S5", c, to_level(denorm(mu5, c), c), extra=dict(stop_epoch=ep5),
            pred_va=(to_level_va(denorm(mu_va, c), c) if score_val else None))

        # ---- S6 : + risk-conditioned inference == PROPOSED -----------------
        if "S6" in stages:
            sig_va = np.sqrt(np.exp(logvar_va))
            gamma, tau_sig, ref_mean, ref_std, va_score = select_risk_params(
                denorm(mu_va, c), sig_va, c)
            sig = np.sqrt(np.exp(logvar5))
            dx_risk, w_t = risk_conditioned_delta(
                denorm(mu5, c), norm_sigma(sig, ref_mean, ref_std), gamma, tau_sig)
            rec("S6", c, reconstruct(dx_risk, c["base_te"]),
                extra=dict(gamma=gamma, tau_sigma=tau_sig, val_MAE=va_score,
                           mean_w=float(w_t.mean())))
            # aliases matching the v1 prediction-dump schema, so the
            # decision-oriented evaluation reads either layout unchanged
            preds.update(plain_delta=denorm(mu5, c), risk_delta=dx_risk,
                         plain_level=preds["s5_level"],
                         risk_level=preds["s6_level"],
                         sigma=sig, w=w_t, gamma=gamma, tau_sigma=tau_sig)

    # everything a post-hoc decision-oriented evaluation needs, no retraining
    preds.update(y_true_level=c["true_level_te"], base=c["base_te"],
                 y_true_delta=c["y_raw_te"], valid=c["valid_te"],
                 shock=c["s_te"], denom1=c["denom1"], denom_s=c["denom_s"],
                 # target positions and timestamps: needed to score the
                 # within-horizon shock population and to align series with
                 # different test windows on a common calendar
                 tgt=c["tgt_te"], dates=c["dates_te"], horizon=int(horizon),
                 window=int(W), tau=float(tau))
    return pd.DataFrame(rows), preds
