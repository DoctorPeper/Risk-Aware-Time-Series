"""Shared training helpers."""
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


def set_seed(seed=42, deterministic=True):
    """Seed every stochastic component used in an experiment run.

    The DataLoader is constructed with shuffle=True, so Python's `random`
    module participates in mini-batch sampling; seeding only numpy/torch
    leaves run-to-run variability that the reproducibility section claims to
    have removed. cuDNN is additionally pinned to deterministic kernels.
    """
    import os
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """Return cuda if a real GPU kernel executes, else cpu.
    Blackwell (sm_120) needs a cu128 PyTorch build; if the installed build
    lacks a matching kernel, a tiny GPU op raises and we fall back to CPU."""
    if torch.cuda.is_available():
        try:
            _ = (torch.randn(8, 8, device="cuda") @ torch.randn(8, 8, device="cuda")).sum().item()
            print("GPU kernel check: OK ->", torch.cuda.get_device_name(0),
                  "sm", torch.cuda.get_device_capability(0))
            return torch.device("cuda")
        except Exception as e:
            print("GPU kernel check FAILED, falling back to CPU:", str(e).splitlines()[0])
    return torch.device("cpu")


def loader(X, y, s=None, bs=64, shuffle=True):
    ten = [torch.tensor(X), torch.tensor(y)]
    if s is not None:
        ten.append(torch.tensor(s))
    return DataLoader(TensorDataset(*ten), batch_size=bs, shuffle=shuffle)


def train_point(model, dl, device, epochs=60, lr=1e-3, patience=10,
                val=None):
    """MSE training with early stopping on VALIDATION loss.

    val: optional (X_val, y_val) numpy tuple. The slice is taken chronologically
    from the end of the development period and never from the test set. In the
    pipeline it is HELD OUT of fitting (src.pipeline.prep), so the monitored
    loss is out-of-sample and the patience rule below actually fires. If val is
    None the routine falls back to monitoring the training loss, which makes
    the rule formal rather than real -- every configuration the paper reports
    passes a validation slice.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = torch.nn.MSELoss()
    best, wait = 1e18, 0
    best_state = None
    model.to(device)

    Xv = yv = None
    if val is not None:
        Xv = torch.tensor(val[0]).to(device)
        yv = torch.tensor(val[1]).to(device)

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        tot /= len(dl.dataset)

        if Xv is not None:
            model.eval()
            with torch.no_grad():
                monitor = lossfn(model(Xv), yv).item()   # validation loss
        else:
            monitor = tot                                # fallback: train loss

        if monitor < best - 1e-6:
            best, wait = monitor, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    # Instrumentation, not behaviour: how many epochs were actually consumed,
    # so a caller can report whether the epoch cap ever binds. A cap that binds
    # on some stages and not others is the same protocol asymmetry that early
    # stopping was added to remove, so it has to be measurable rather than
    # assumed absent.
    model.stop_epoch = ep + 1
    return model


@torch.no_grad()
def predict_point(model, X, device):
    model.eval()
    xb = torch.tensor(X).to(device)
    return model(xb).cpu().numpy()
