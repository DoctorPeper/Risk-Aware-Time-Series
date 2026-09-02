"""
Model architectures (paper Sec 3.3-3.6).
- RNNForecaster: LSTM/GRU point forecaster
- HeteroscedasticGRU: outputs (mu, log sigma^2)  (Eq. 8)
- ShockProbGRU: regression + auxiliary shock-probability head (Eq. 7)
- SimpleTransformer / SimpleInformer: attention baselines
- DLinear / NLinear: linear baselines (extension)
"""
import math
import torch
import torch.nn as nn


class RNNForecaster(nn.Module):
    def __init__(self, kind="gru", hidden=64, layers=1):
        super().__init__()
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(1, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (B, W)
        out, _ = self.rnn(x.unsqueeze(-1))     # (B, W, H)
        return self.head(out[:, -1]).squeeze(-1)


class HeteroscedasticGRU(nn.Module):
    """Outputs mean and log-variance (Eq. 8)."""
    def __init__(self, hidden=64, layers=1):
        super().__init__()
        self.rnn = nn.GRU(1, hidden, layers, batch_first=True)
        self.mu = nn.Linear(hidden, 1)
        self.logvar = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(-1))
        h = out[:, -1]
        mu = self.mu(h).squeeze(-1)
        logvar = self.logvar(h).squeeze(-1)
        logvar = torch.clamp(logvar, -10.0, 10.0)
        return mu, logvar


class ShockProbGRU(nn.Module):
    """Regression backbone + auxiliary shock-probability head (Sec 3.5)."""
    def __init__(self, hidden=64, layers=1):
        super().__init__()
        self.rnn = nn.GRU(1, hidden, layers, batch_first=True)
        self.reg = nn.Linear(hidden, 1)
        self.shock = nn.Linear(hidden, 1)      # logit

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(-1))
        h = out[:, -1]
        return self.reg(h).squeeze(-1), self.shock(h).squeeze(-1)


class ProposedGRU(nn.Module):
    """Unified proposed framework backbone (Sec 3.5 + 3.6).

    A single Delta-series GRU with three heads:
      - mu      : predicted mean of the Delta-series          (Eq. 8)
      - logvar  : input-dependent predictive log-variance      (Eq. 8)
      - shock   : auxiliary shock-probability logit            (Eq. 7)

    Training combines Gaussian NLL (Eq. 9), the adaptive soft shock-aware
    weighting (Eq. 6), and the auxiliary BCE term (Eq. 7). At inference time
    the predicted sigma drives risk-conditioned inference (Eq. 10-11).
    """
    def __init__(self, hidden=64, layers=1):
        super().__init__()
        self.rnn = nn.GRU(1, hidden, layers, batch_first=True)
        self.mu = nn.Linear(hidden, 1)
        self.logvar = nn.Linear(hidden, 1)
        self.shock = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(-1))
        h = out[:, -1]
        mu = self.mu(h).squeeze(-1)
        logvar = torch.clamp(self.logvar(h).squeeze(-1), -10.0, 10.0)
        shock_logit = self.shock(h).squeeze(-1)
        return mu, logvar, shock_logit


class _PosEnc(nn.Module):
    def __init__(self, d, maxlen=512):
        super().__init__()
        pe = torch.zeros(maxlen, d)
        pos = torch.arange(maxlen).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class SimpleTransformer(nn.Module):
    def __init__(self, d=64, heads=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(1, d)
        self.pos = _PosEnc(d)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.pos(self.proj(x.unsqueeze(-1)))
        h = self.enc(h)
        return self.head(h[:, -1]).squeeze(-1)


class SimpleInformer(nn.Module):
    """Lightweight Informer-style: attention encoder + distilling conv."""
    def __init__(self, d=64, heads=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(1, d)
        self.pos = _PosEnc(d)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.distil = nn.Conv1d(d, d, 3, padding=1)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.pos(self.proj(x.unsqueeze(-1)))
        h = self.enc(h)
        h = self.distil(h.transpose(1, 2)).transpose(1, 2)
        return self.head(h[:, -1]).squeeze(-1)


# ---------------------------------------------------------------- linear baselines
# Added for the extended study. Two reasons, and the second is the important one.
#
# 1. A 2026 forecasting paper that compares only recurrent and attention models
#    is incomplete: the linear family is the standard reference point.
#
# 2. NLinear is, structurally, the Delta-series idea. It subtracts the last
#    observed value from the input window, applies one linear layer, and adds
#    that value back -- which is exactly "predict the change, then reconstruct
#    the level". A reader is entitled to ask whether the framework's
#    representation does anything a single linear layer does not, and the only
#    honest way to answer is to put that layer in the table. If the
#    Delta-series GRU and NLinear-on-levels land in the same place on a series,
#    the gain belongs to the reformulation, not to the architecture -- which is
#    precisely what this study claims.


class _MovingAvg(nn.Module):
    """Moving-average trend extractor with replicated endpoints."""

    def __init__(self, kernel=25, stride=1):
        super().__init__()
        self.kernel = kernel
        self.avg = nn.AvgPool1d(kernel_size=kernel, stride=stride, padding=0)

    def forward(self, x):                       # x: (B, W, 1)
        pad = self.kernel - 1
        front = x[:, :1].repeat(1, pad // 2, 1)
        end = x[:, -1:].repeat(1, pad - pad // 2, 1)
        y = torch.cat([front, x, end], dim=1)
        return self.avg(y.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    """Zeng et al., 'Are Transformers Effective for Time Series Forecasting?'

    Decomposes the window into a moving-average trend and the seasonal
    remainder, maps each through its own linear layer, and sums. The kernel is
    clamped to an odd value no larger than the window, so the same class works
    at W = 1 (where it degenerates to a single linear map, correctly) and at
    W = 48.
    """

    def __init__(self, window, horizon=1, kernel=25):
        super().__init__()
        k = min(kernel, window if window % 2 == 1 else max(window - 1, 1))
        self.decomp = _MovingAvg(max(k, 1))
        self.lin_trend = nn.Linear(window, horizon)
        self.lin_season = nn.Linear(window, horizon)

    def forward(self, x):                       # x: (B, W)
        z = x.unsqueeze(-1)
        trend = self.decomp(z)
        season = z - trend
        out = (self.lin_trend(trend.squeeze(-1))
               + self.lin_season(season.squeeze(-1)))
        return out.squeeze(-1)


class NLinear(nn.Module):
    """Zeng et al.'s normalization baseline: subtract the last value, map, add back.

    On a level-valued window this predicts x_t + f(x - x_t), i.e. it forecasts
    a CHANGE and reconstructs the level -- the Delta-series reformulation with
    a single linear layer in place of the network. It is therefore the sharpest
    available control for the representation claim.
    """

    def __init__(self, window, horizon=1):
        super().__init__()
        self.lin = nn.Linear(window, horizon)

    def forward(self, x):                       # x: (B, W)
        last = x[:, -1:]
        out = self.lin(x - last) + last
        return out.squeeze(-1)
