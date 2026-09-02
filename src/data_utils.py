"""
Data preprocessing, Delta-series construction, and shock labeling.
Implements paper Section 3.1 (Problem Formulation) and 3.2 (Shock Labeling).
"""
import numpy as np
import pandas as pd


def load_series(csv_path, region="Jinju", traffic="Input", value_col="Maximum Value"):
    """Load a single aligned traffic series (Sec 4.1)."""
    df = pd.read_csv(csv_path)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    sub = df[(df["Region"] == region) & (df["Traffic"] == traffic)].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").reset_index(drop=True)
    sub = sub.dropna(subset=[value_col])
    x = sub[value_col].astype(float).values
    dates = sub["date"].values
    return x, dates


def make_delta(x):
    """Delta-series: dx_t = x_t - x_{t-1}  (Eq. 1). Returns dx and the base x."""
    dx = np.diff(x)          # length N-1
    x_base = x[:-1]          # x_{t} used to reconstruct x_{t+1} = x_t + dx_{t+1}
    return dx, x_base


def shock_labels(dx, tau=2.0, two_sided=True, fit_idx=None):
    """
    Binary shock indicator (Eq. 4):
        s_t = I( |dx_t - mu_delta| > tau * sigma_delta )

    IMPORTANT (no leakage): mu_delta and sigma_delta must be estimated from the
    TRAINING period only, then applied unchanged to the validation and test
    periods. Pass `fit_idx` with the training indices to enforce this. If
    `fit_idx` is None the statistics fall back to the whole series, which is
    only appropriate for purely descriptive analyses (e.g. the EDA appendix).
    """
    ref = dx if fit_idx is None else dx[fit_idx]
    mu, sd = ref.mean(), ref.std()
    if two_sided:
        s = (np.abs(dx - mu) > tau * sd).astype(int)
    else:
        s = (dx > mu + tau * sd).astype(int)
    return s, mu, sd


def windowize(seq, s, W):
    """
    Build sliding windows for forecasting dx_{t+1} from last W deltas (Eq. 2).
    Returns X (n, W), y (n,), s_y (n,) shock label of the target step.
    """
    X, y, sy = [], [], []
    for i in range(W, len(seq)):
        X.append(seq[i - W:i])
        y.append(seq[i])
        sy.append(s[i])
    return np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(sy, np.int64)


def windowize_h(seq, W, H=1):
    """Direct H-step-ahead windows over ``seq``.

    Returns the input windows, the targets, and ``idx`` -- the index of the
    LAST observation in each input window -- so a caller can align the base
    level, the true level, the shock label and the artifact flag of the target
    without re-deriving the offset.

    The gap matters. For a target at ``i + H`` the window ends at ``i``, so
    nothing between ``i + 1`` and ``i + H`` enters the input; a direct
    multi-step forecaster that reused the one-step windowing would be reading
    observations from inside its own forecast horizon. At H = 1 this reduces
    exactly to :func:`windowize` (shifted index, identical arrays), which is
    what keeps the one-step results of the multi-horizon code identical to the
    ones produced before it existed.
    """
    seq = np.asarray(seq)
    n = len(seq)
    if n <= W + H - 1:
        empty = np.zeros((0, W), np.float32)
        return empty, np.zeros(0, np.float32), np.zeros(0, np.int64)
    idx = np.arange(W - 1, n - H)
    X = np.stack([seq[i - W + 1:i + 1] for i in idx]).astype(np.float32)
    y = seq[idx + H].astype(np.float32)
    return X, y, idx


def chrono_split(n, ratio=0.8):
    """Chronological train/test split (Sec 4.2)."""
    k = int(n * ratio)
    return np.arange(k), np.arange(k, n)


def standardize(train, *others):
    """Standardize using train stats only (no leakage)."""
    mu, sd = train.mean(), train.std() + 1e-8
    out = [(train - mu) / sd] + [(o - mu) / sd for o in others]
    return (*out, mu, sd)
