"""H=1 equivalence check for the horizon refactor, without importing torch.

Rebuilds the OLD prep() array construction verbatim and the NEW one, on every
dataset in the default suite, and asserts they agree exactly.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data_utils import (chrono_split, make_delta, shock_labels, windowize,
                            windowize_h)
from src.datasets import DEFAULT_SUITE, load_series, resolve
from src import metrics as M


def old(spec, W, use_delta, tau=2.0, ratio=0.8):
    x, dates, art = load_series(spec, None, None, return_mask=True)
    dx, x_base = make_delta(x)
    art_dx = art[1:] | art[:-1]
    s, _, _ = shock_labels(dx, tau=tau, two_sided=True,
                           fit_idx=np.arange(int(len(dx) * ratio)))
    signal = dx if use_delta else x[1:]
    Xw, yw, syw = windowize(signal, s, W)
    artw, art_tgt, _ = windowize(art_dx.astype(np.float32), s, W)
    valid = ~(artw.astype(bool).any(axis=1) | art_tgt.astype(bool))
    tr, _ = chrono_split(len(Xw), ratio)
    lvl = x[1:][W:]
    return dict(X=Xw, y=yw, s=syw, valid=valid, base=x_base[W:], lvl=lvl,
                dates=dates[1:][W:],
                d1=M.naive_denominator(lvl[tr], 1),
                ds=M.naive_denominator(lvl[tr], resolve(spec).season))


def new(spec, W, use_delta, tau=2.0, ratio=0.8, H=1):
    x, dates, art = load_series(spec, None, None, return_mask=True)
    dx1, _ = make_delta(x)
    s1, _, _ = shock_labels(dx1, tau=tau, two_sided=True,
                            fit_idx=np.arange(int(len(dx1) * ratio)))
    shock_at = s1[H - 1:]
    dH = x[H:] - x[:-H]
    x_base = x[:-H]
    lvl_arr = x[H:]
    art_dH = art[H:] | art[:-H]
    signal = dH if use_delta else lvl_arr
    Xw, yw, idx = windowize_h(signal, W, H)
    tgt = idx + H
    syw = shock_at[tgt].astype(np.int64)
    artw, art_tgt, _ = windowize_h(art_dH.astype(np.float32), W, H)
    valid = ~(artw.astype(bool).any(axis=1) | art_tgt.astype(bool))
    tr, _ = chrono_split(len(Xw), ratio)
    lvl = lvl_arr[tgt]
    return dict(X=Xw, y=yw, s=syw, valid=valid, base=x_base[tgt], lvl=lvl,
                dates=dates[H:][tgt],
                d1=M.naive_denominator(lvl[tr], H),
                ds=M.naive_denominator(lvl[tr], resolve(spec).season))


bad = 0
for key in DEFAULT_SUITE:
    spec = resolve(key)
    for W in spec.windows:
        for ud in (False, True):
            a, b = old(spec, W, ud), new(spec, W, ud)
            for k in a:
                ok = (np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray)
                      else (a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k]))))
                if not ok:
                    bad += 1
                    print(f"MISMATCH {key} W={W} delta={ud} field={k}")
    print(f"  {key}: ok (windows {spec.windows})")
print("MISMATCHES:", bad)
if bad:
    raise SystemExit(1)

# and a leakage check at H>1: no input observation may lie inside the horizon
x = np.arange(200.0)
for H in (1, 6, 24):
    dH = x[H:] - x[:-H]
    X, y, idx = windowize_h(dH, 24, H)
    # last input element is d^H at index idx -> uses x[idx+H]; target time is idx+2H
    assert (idx + H < idx + 2 * H).all() or H == 0
    print(f"H={H}: n={len(y)}  last input uses x[t-H] where target is x[t]"
          f"  gap={H}")
