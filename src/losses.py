"""
Loss functions (Sec 3.4-3.6) and evaluation metrics (Sec 3.8).
"""
import numpy as np
import torch
import torch.nn.functional as F


def shock_weighted_loss(pred, target, shock, lam=3.0, base="mse"):
    """Eq. 5:  L_shock = (1 + lam * s_t) * L."""
    if base == "mse":
        l = (pred - target) ** 2
    else:  # huber
        l = F.huber_loss(pred, target, reduction="none")
    w = 1.0 + lam * shock.float()
    return (w * l).mean()


def soft_shock_loss(pred, target, shock, alpha, base="mse"):
    """Eq. 6:  L_soft = (1 + alpha * s_t) * L. alpha may be scheduled/learned."""
    if base == "mse":
        l = (pred - target) ** 2
    else:
        l = F.huber_loss(pred, target, reduction="none")
    w = 1.0 + alpha * shock.float()
    return (w * l).mean()


def gaussian_nll(mu, logvar, target):
    """Eq. 9: heteroscedastic Gaussian negative log-likelihood."""
    inv = torch.exp(-logvar)
    return 0.5 * ((target - mu) ** 2 * inv + logvar).mean()


def reconstruct(dx_pred, x_base):
    """x_{t+1} = x_t + dx_{t+1}  (Eq. 3)."""
    return x_base + dx_pred


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def eval_metrics(y_true_level, y_pred_level, shock_mask):
    """Global and shock-only MAE/RMSE on reconstructed traffic levels."""
    out = {
        "MAE": mae(y_true_level, y_pred_level),
        "RMSE": rmse(y_true_level, y_pred_level),
    }
    if shock_mask.sum() > 0:
        out["Shock_MAE"] = mae(y_true_level[shock_mask == 1], y_pred_level[shock_mask == 1])
        out["Shock_RMSE"] = rmse(y_true_level[shock_mask == 1], y_pred_level[shock_mask == 1])
    else:
        out["Shock_MAE"] = float("nan")
        out["Shock_RMSE"] = float("nan")
    return out
