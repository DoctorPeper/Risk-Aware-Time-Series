"""
Scale-free forecasting metrics for the multi-dataset comparison.

The benchmark spans traffic volumes from tens of gigabytes per day to
thousands, so a table of MAEs across datasets says nothing: the dataset with
the largest links would dominate every average regardless of model quality.
Every cross-dataset statement in the extended study is therefore made on
metrics that are invariant to the scale of the series.

MASE  (mean absolute scaled error)
    MAE divided by the in-sample MAE of a naive forecast. Two denominators are
    reported. The one-step denominator (m = 1) is the natural reference for a
    one-step-ahead task and is exactly the error of "predict no change" -- the
    same zero-Delta baseline the risk-conditioned rule shrinks toward, so
    MASE_1 < 1 is a direct statement that the model beats that baseline.
    The seasonal denominator (m = 7 for daily, 24 for hourly) references
    "same time last cycle" instead, which is the harder baseline in traffic
    with a strong diurnal or weekly profile. Both denominators are estimated on
    the TRAINING period only, so they carry no test information and stay fixed
    across every configuration compared on a series.

sMAPE
    Symmetric mean absolute percentage error, reported because it is familiar,
    with the caveat that it is unstable when the series approaches zero -- it
    is never used as the primary criterion here.

nMAE
    MAE divided by the mean level of the evaluation subset. Easy to read as
    "average error as a percentage of typical traffic".

Relative reduction
    The headline quantity of the paper: (base - new) / base x 100. It is
    scale-free by construction, which is why the v1 claim about the Delta-series
    representation survives being restated across four datasets.

Every function takes an optional boolean ``mask`` so that a subset -- the
shock-only targets, or the targets untouched by interpolated measurement
artifacts -- can be scored with exactly the same code path as the full set.
"""
import numpy as np


def _sel(a, mask):
    a = np.asarray(a, float)
    return a if mask is None else a[np.asarray(mask, bool)]


def naive_denominator(x_train, m=1):
    """In-sample MAE of the m-step naive forecast (the MASE denominator).

    Estimated on the training LEVEL series only. Returns NaN when the series is
    too short for the lag, so that a MASE built on it is visibly missing rather
    than silently wrong.
    """
    x = np.asarray(x_train, float)
    if len(x) <= m:
        return float("nan")
    d = float(np.mean(np.abs(x[m:] - x[:-m])))
    return d if d > 0 else float("nan")


def mae(y, yhat, mask=None):
    y, yhat = _sel(y, mask), _sel(yhat, mask)
    return float(np.mean(np.abs(y - yhat))) if len(y) else float("nan")


def rmse(y, yhat, mask=None):
    y, yhat = _sel(y, mask), _sel(yhat, mask)
    return float(np.sqrt(np.mean((y - yhat) ** 2))) if len(y) else float("nan")


def mase(y, yhat, denom, mask=None):
    m = mae(y, yhat, mask)
    return float(m / denom) if denom and np.isfinite(denom) else float("nan")


def smape(y, yhat, mask=None):
    y, yhat = _sel(y, mask), _sel(yhat, mask)
    if not len(y):
        return float("nan")
    d = (np.abs(y) + np.abs(yhat)) / 2.0
    ok = d > 0
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(y[ok] - yhat[ok]) / d[ok]) * 100.0)


def nmae(y, yhat, mask=None):
    y, yhat = _sel(y, mask), _sel(yhat, mask)
    if not len(y):
        return float("nan")
    lvl = float(np.mean(np.abs(y)))
    return float(np.mean(np.abs(y - yhat)) / lvl * 100.0) if lvl > 0 else float("nan")


def rel_reduction(base, new):
    """Percentage reduction of `new` relative to `base`; positive = improvement."""
    if base is None or not np.isfinite(base) or base == 0:
        return float("nan")
    return float((base - new) / base * 100.0)


def all_metrics(y_true, y_pred, denom1=None, denom_s=None, mask=None,
                prefix=""):
    """The full metric block for one prediction on one evaluation subset."""
    n = int(len(_sel(y_true, mask)))
    out = {f"{prefix}N": n,
           f"{prefix}MAE": mae(y_true, y_pred, mask),
           f"{prefix}RMSE": rmse(y_true, y_pred, mask),
           f"{prefix}sMAPE": smape(y_true, y_pred, mask),
           f"{prefix}nMAE (%)": nmae(y_true, y_pred, mask)}
    if denom1 is not None:
        out[f"{prefix}MASE-1"] = mase(y_true, y_pred, denom1, mask)
    if denom_s is not None:
        out[f"{prefix}MASE-s"] = mase(y_true, y_pred, denom_s, mask)
    return out


def evaluate(y_true, y_pred, shock, valid=None, denom1=None, denom_s=None):
    """Global and shock-only metrics on the evaluable subset.

    ``valid`` marks the targets that may be scored at all -- targets whose own
    value or whose input window contains an interpolated measurement artifact
    are excluded, so a model is never credited or penalised for reproducing a
    number that was manufactured by interpolation.
    """
    shock = np.asarray(shock).astype(bool)
    valid = np.ones(len(shock), bool) if valid is None else np.asarray(valid, bool)
    out = all_metrics(y_true, y_pred, denom1, denom_s, mask=valid)
    out.update(all_metrics(y_true, y_pred, denom1, denom_s,
                           mask=valid & shock, prefix="Shock "))
    out["N excluded (artifact)"] = int((~valid).sum())
    return out
