"""
Benchmark registry for the multi-dataset extension.

The v1 study evaluated one enterprise backbone dataset. Every claim it made
about the Delta-series representation therefore rested on a single traffic
regime, a single sampling resolution and a single shock-labelling threshold,
which is the limitation the extension is built to remove. This module is the
one place where a benchmark is declared, so that adding a dataset never means
editing an experiment script.

A benchmark is a CSV in the schema ``src.data_utils.load_series`` already
consumes -- ``Region, Traffic, date, Maximum Value`` -- plus four pieces of
metadata that the experiment code genuinely needs:

``scale``
    A display divisor bringing the raw source units onto a common
    gigabyte-equivalent scale. It is applied to the level series *before* any
    differencing, so it cancels out of every relative metric and changes only
    the units in which MAE and RMSE are quoted. Absolute errors across
    datasets are never compared directly -- the scale-free metrics in
    ``src.metrics`` are -- but a table of raw MAEs spanning 1e2 to 1e12 is
    unreadable, and unreadable tables hide mistakes.

``season``
    The seasonal period of the sampling grid (7 for daily, 24 for hourly).
    It supplies the seasonal-naive denominator of MASE, which is what makes
    accuracy comparable across datasets whose units and volumes differ by ten
    orders of magnitude.

``primary``
    The series carried through the component-wise analysis, fixed by one rule
    applied identically to every dataset: **the highest-volume series among
    those carrying at least ten shock-labelled targets in the test period**.

    Both halves matter. Volume alone is not enough -- the largest GEANT PoP
    happens to carry a single evaluable shock, and a shock-only analysis on
    n = 1 is not an analysis. Shock count alone would be worse: picking the
    series with the most shocks is picking the series where a shock-aware
    method has the most room to look good. Screening on a count and then
    ranking on volume keeps the choice independent of any model output, which
    is what makes it reportable. ``verify_primary()`` re-derives it from the
    data so the hard-coded value can be audited rather than trusted.

    On daily Abilene, GEANT and CESNET no series clears the screen at all --
    which is the finding that motivates the hourly suite, not a defect to be
    worked around. Those three specs therefore carry ``shock_evaluable=False``
    and are used only for the resolution comparison and the accuracy claims,
    never for a shock-only result.

``channels``
    Optional side-channel columns (CESNET flow statistics). Carried through so
    the univariate protocol can be stated as a deliberate choice rather than a
    data limitation.

Nothing here loads data eagerly; ``resolve()`` returns a spec and the loaders
read on demand.
"""
import functools
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GB = 1e9
# GEANT traffic matrices are in kbps averaged over a 900 s interval, and a bin
# holds mean(kbps) x (bins per period). Volume in GB is therefore
# value x 900 s x 1000 bit/s / 8 / 1e9 = value x 1.125e-4, independent of
# whether the bin is an hour or a day.
GEANT_KBPS_TO_GB = 1.0 / 1.125e-4


@dataclass
class DatasetSpec:
    key: str
    label: str
    path: str
    resolution: str                 # 'daily' | 'hourly'
    scale: float                    # divisor applied to the raw level series
    unit: str
    season: int                     # seasonal period of the sampling grid
    primary: Tuple[str, str]        # (Region, Traffic)
    source: str
    value_col: str = "Maximum Value"
    channels: Tuple[str, ...] = field(default_factory=tuple)
    shock_evaluable: bool = True
    note: str = ""

    @property
    def windows(self):
        """Input window sizes, anchored on the seasonal period.

        Daily data reproduces the v1 grid {1, 7, 14, 21}. Hourly data uses
        {1, 12, 24, 48}: the same ladder of "one step / half a cycle / one
        cycle / two cycles", so a window means the same thing at both
        resolutions and the resolution comparison is not confounded by the
        model seeing a different span of history.
        """
        return (1, 7, 14, 21) if self.season == 7 else (1, 12, 24, 48)

    @property
    def main_window(self):
        """The window the component-wise analysis is reported at: one cycle."""
        return self.season


def _p(*parts):
    return os.path.join(ROOT, *parts)


DATASETS = {
    # ---- enterprise backbone (v1 primary dataset) -------------------------
    "kospo_daily": DatasetSpec(
        key="kospo_daily",
        label="KOSPO (enterprise backbone)",
        path=_p("data.csv"),
        resolution="daily", scale=1.0, unit="GB", season=7,
        primary=("Jinju", "Input"),
        source="Korea Southern Power Co., Ltd. (confidential)",
        note="14 link-direction series, 2021-04-20..2023-05-20; the v1 dataset.",
    ),

    # ---- Abilene / Internet2 ----------------------------------------------
    "abilene_daily": DatasetSpec(
        key="abilene_daily",
        label="Abilene (daily)",
        path=_p("dataset", "abilene_daily_v2.csv"),
        resolution="daily", scale=GB, unit="GB", season=7,
        primary=("WASHng", "Input"), shock_evaluable=False,
        source="Abilene/Internet2 traffic matrices (Zhang), 2004-03-01..2004-08-15",
        note="12 backbone nodes; 5-minute traffic matrices aggregated by tools/build_public_datasets.py. "
             "Only 168 daily observations, so no series clears the ten-shock screen: "
             "used for the resolution comparison, not for shock-only results.",
    ),
    "abilene_hourly": DatasetSpec(
        key="abilene_hourly",
        label="Abilene (hourly)",
        path=_p("dataset", "abilene_hourly_v2.csv"),
        resolution="hourly", scale=GB, unit="GB", season=24,
        primary=("WASHng", "Input"),
        source="Abilene/Internet2 traffic matrices (Zhang), 2004-03-01..2004-08-15",
        note="Same source as abilene_daily at 1-hour resolution: 4032 observations per node.",
    ),

    # ---- GEANT -------------------------------------------------------------
    "geant_daily": DatasetSpec(
        key="geant_daily",
        label="GEANT (daily)",
        path=_p("dataset", "geant_daily_v2.csv"),
        resolution="daily", scale=GEANT_KBPS_TO_GB, unit="GB", season=7,
        primary=("node_1", "Input"), shock_evaluable=False,
        source="GEANT intradomain traffic matrices (TOTEM), 2005-01-01..2005-04-29",
        note="23 PoPs; 15-minute XML matrices aggregated by tools/build_public_datasets.py. "
             "Only 116 daily observations: no series clears the ten-shock screen.",
    ),
    "geant_hourly": DatasetSpec(
        key="geant_hourly",
        label="GEANT (hourly)",
        path=_p("dataset", "geant_hourly_v2.csv"),
        resolution="hourly", scale=GEANT_KBPS_TO_GB, unit="GB", season=24,
        primary=("node_1", "Input"),
        source="GEANT intradomain traffic matrices (TOTEM), 2005-01-01..2005-04-29",
        note="Same source as geant_daily at 1-hour resolution: ~2698 observations per PoP.",
    ),

    # ---- CESNET ------------------------------------------------------------
    "cesnet_daily": DatasetSpec(
        key="cesnet_daily",
        label="CESNET (daily)",
        path=_p("dataset", "cesnet_rank1_60_multich_daily.csv"),
        resolution="daily", scale=GB, unit="GB", season=7,
        primary=("inst_2", "Input"),
        source="CESNET-TimeSeries24 institution aggregates, 2020-01-01..2020-10-06",
        channels=("ch_n_flows", "ch_n_packets", "ch_sum_n_dest_asn",
                  "ch_average_n_dest_asn", "ch_std_n_dest_asn",
                  "ch_sum_n_dest_ports", "ch_average_n_dest_ports",
                  "ch_std_n_dest_ports", "ch_sum_n_dest_ip",
                  "ch_average_n_dest_ip", "ch_std_n_dest_ip",
                  "ch_tcp_udp_ratio_packets", "ch_tcp_udp_ratio_bytes",
                  "ch_dir_ratio_packets", "ch_dir_ratio_bytes",
                  "ch_avg_duration", "ch_avg_ttl"),
        shock_evaluable=False,
        note="Top-60 institutions by total volume; 280 daily observations each. "
             "No series clears the ten-shock screen at daily resolution.",
    ),
    "cesnet_hourly": DatasetSpec(
        key="cesnet_hourly",
        label="CESNET (hourly)",
        path=_p("dataset", "cesnet_top60_hourly_v2.csv"),
        resolution="hourly", scale=GB, unit="GB", season=24,
        primary=("inst_2", "Input"),
        source="CESNET-TimeSeries24 institution aggregates, 2020-01-01..2020-10-06",
        channels=("ch_n_flows", "ch_n_packets", "ch_sum_n_dest_asn",
                  "ch_average_n_dest_asn", "ch_std_n_dest_asn",
                  "ch_sum_n_dest_ports", "ch_average_n_dest_ports",
                  "ch_std_n_dest_ports", "ch_sum_n_dest_ip",
                  "ch_average_n_dest_ip", "ch_std_n_dest_ip",
                  "ch_tcp_udp_ratio_packets", "ch_tcp_udp_ratio_bytes",
                  "ch_dir_ratio_packets", "ch_dir_ratio_bytes",
                  "ch_avg_duration", "ch_avg_ttl"),
        note="Same 60 institutions at 1-hour resolution: ~6717 observations each.",
    ),
}

# The default benchmark of the extended study: one enterprise dataset plus
# three public ones, each at the resolution that leaves enough shock-labelled
# targets in the test period for a shock-only analysis to mean anything.
DEFAULT_SUITE = ("kospo_daily", "abilene_hourly", "geant_hourly", "cesnet_hourly")
# Same sources at daily resolution: used only for the resolution-robustness
# comparison, never as the primary evidence, because Abilene and GEANT leave
# far too few shock-labelled test targets when aggregated to one day.
DAILY_SUITE = ("kospo_daily", "abilene_daily", "geant_daily", "cesnet_daily")


def resolve(key) -> DatasetSpec:
    if isinstance(key, DatasetSpec):
        return key
    if key not in DATASETS:
        raise KeyError(f"unknown dataset '{key}'. known: {sorted(DATASETS)}")
    return DATASETS[key]


def expand(keys) -> list:
    """'all' | 'default' | 'daily' | comma-separated keys -> list of keys."""
    if isinstance(keys, (list, tuple)):
        return list(keys)
    k = str(keys).strip()
    if k == "all":
        return list(DATASETS)
    if k in ("default", "suite"):
        return list(DEFAULT_SUITE)
    if k == "daily":
        return list(DAILY_SUITE)
    return [s.strip() for s in k.split(",") if s.strip()]


def load_dataset_frame(spec) -> pd.DataFrame:
    spec = resolve(spec)
    if not os.path.exists(spec.path):
        raise FileNotFoundError(
            f"{spec.key}: {spec.path} not found. Public benchmarks are built by "
            f"`python tools/build_public_datasets.py --source all --freq hourly`.")
    df = pd.read_csv(spec.path)
    df.columns = [c.lstrip("﻿") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["Region", "Traffic", "date"]).reset_index(drop=True)


# --------------------------------------------------------------- data hygiene
# The GEANT traffic matrices contain a small number of intervals whose recorded
# volume exceeds the series median by four to five orders of magnitude -- up to
# 17 Tbps on a 2005 research backbone, which no link in that network could
# carry. Left in place they inflate sigma_Delta so severely that the shock
# threshold tau*sigma_Delta exceeds every genuine excursion and the series
# reports ZERO shock-labelled test targets, i.e. the artifacts erase exactly
# the events the study is about.
#
# The rule below is deliberately one-sided and deliberately blunt:
#
#   * a non-positive value is a measurement gap, not zero traffic;
#   * a value above ``upper_factor`` x the series median is not physically
#     realizable on a fixed-capacity link within one sampling interval.
#
# It says nothing about LOW values. A collapse to a small fraction of the
# median is precisely the downward shock the framework is meant to forecast,
# so no lower cut is applied and none of the near-zero excursions in CESNET or
# KOSPO are touched. At upper_factor = 100 the rule flags nothing at all in
# KOSPO and in daily Abilene, and 0.03-0.11% of the observations elsewhere.
#
# Flagged observations are linearly interpolated so the sampling grid stays
# uniform -- a Delta-series model on a grid with holes would see fabricated
# jumps -- and the returned mask records every one of them, so that any window
# or target touching an interpolated value can be excluded from scoring.
ARTIFACT_UPPER_FACTOR = 100.0

# A second, network-level rule catches what a per-series bound cannot. In the
# GEANT trace two sampling intervals -- 2005-01-24 02:00 and 2005-02-23 21:00
# -- carry an implausible volume on THIRTEEN and TWELVE of the twenty-three
# PoPs at once. Thirteen independent backbone links do not surge by a factor of
# twenty-five in the same hour; one corrupted traffic-matrix file does. Judging
# such an interval per series would leave the smaller excursions (25-80x the
# median, below any sane per-series cut) in place while removing only the
# largest, which is the worst of both worlds: the artifact still distorts
# sigma_Delta and the cut looks arbitrary.
#
# So an interval is condemned for EVERY series in the dataset when at least
# ``NETWORK_MIN_FRACTION`` of the series exceed ``NETWORK_FACTOR`` x their own
# median in it. The criterion is about simultaneity, not magnitude, which is
# what makes it a statement about the measurement rather than about traffic --
# and it fires on nothing at all in KOSPO, Abilene and CESNET.
NETWORK_FACTOR = 25.0
NETWORK_MIN_FRACTION = 0.25


@functools.lru_cache(maxsize=None)
def corrupt_intervals(key):
    """Timestamps whose traffic matrix is condemned across the whole dataset."""
    spec = resolve(key)
    df = load_dataset_frame(spec)
    hits, n_series = {}, 0
    for _, g in df.groupby(["Region", "Traffic"], sort=False):
        v = g[spec.value_col].astype(float).values
        pos = v[v > 0]
        if len(pos) == 0:
            continue
        n_series += 1
        med = float(np.median(pos))
        for ts in g["date"].values[v > NETWORK_FACTOR * med]:
            hits[ts] = hits.get(ts, 0) + 1
    if n_series == 0:
        return frozenset()
    need = max(2, int(np.ceil(NETWORK_MIN_FRACTION * n_series)))
    return frozenset(ts for ts, c in hits.items() if c >= need)



def clean_series(x, upper_factor=ARTIFACT_UPPER_FACTOR):
    """Return (x_interpolated, artifact_mask). See the note above for the rule."""
    x = np.asarray(x, float).copy()
    pos = x[x > 0]
    if len(pos) == 0:
        return x, np.zeros(len(x), bool)
    med = float(np.median(pos))
    bad = (~np.isfinite(x)) | (x <= 0) | (x > upper_factor * med)
    if bad.any() and (~bad).any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, bad


def load_series(spec, region=None, traffic=None, clean=True, return_mask=False):
    """Level series on the dataset's display scale, plus its timestamps.

    Mirrors ``src.data_utils.load_series`` and additionally applies the
    registry's ``scale``. Dividing before differencing is exact: it rescales
    the Delta-series and every error metric by the same constant, so no
    relative quantity in the paper depends on it.

    With ``clean=True`` (the default) measurement artifacts are interpolated as
    described above. ``return_mask=True`` additionally returns the boolean mask
    of interpolated positions so downstream code can refuse to score them.
    """
    spec = resolve(spec)
    region = region or spec.primary[0]
    traffic = traffic or spec.primary[1]
    df = load_dataset_frame(spec)
    sub = df[(df["Region"] == region) & (df["Traffic"] == traffic)]
    if not len(sub):
        raise KeyError(f"{spec.key}: no series {region}/{traffic}")
    sub = sub.dropna(subset=[spec.value_col])
    x = sub[spec.value_col].astype(float).values / spec.scale
    mask = np.zeros(len(x), bool)
    if clean:
        bad_ts = corrupt_intervals(spec.key)
        if bad_ts:
            # condemn the whole interval first, then let the per-series rule
            # run on what is left
            net = np.array([ts in bad_ts for ts in sub["date"].values], bool)
            x = np.where(net, np.nan, x)
        else:
            net = np.zeros(len(x), bool)
        x, mask = clean_series(x)
        mask = mask | net
        if net.any() and (~mask).any():
            idx = np.arange(len(x))
            x[mask] = np.interp(idx[mask], idx[~mask], x[~mask])
    if return_mask:
        return x, sub["date"].values, mask
    return x, sub["date"].values


def artifact_report(spec):
    """Per-series count of interpolated observations -- a table for the paper."""
    spec = resolve(spec)
    rows = []
    for region, traffic in series_list(spec, min_obs=1):
        _, _, m = load_series(spec, region, traffic, return_mask=True)
        rows.append(dict(dataset=spec.key, Region=region, Traffic=traffic,
                         N=len(m), artifacts=int(m.sum()),
                         pct=round(float(m.mean() * 100), 4)))
    return pd.DataFrame(rows)


def series_list(spec, min_obs=120):
    """Every (Region, Traffic) in the dataset with enough observations."""
    spec = resolve(spec)
    df = load_dataset_frame(spec)
    g = df.groupby(["Region", "Traffic"], sort=False).size()
    return [(r, t) for (r, t), n in g.items() if n >= min_obs]


def screen_series(spec, tau=2.0, W=None, min_test_shocks=10):
    """Series ranked by volume, with the evaluable shock count beside each.

    This is the screening table the primary-series rule is read off, and it is
    also what the manuscript reports as its series-selection step: which links
    were considered, how many evaluable shock targets each carries, and which
    ones were therefore excluded.
    """
    from .data_utils import chrono_split, make_delta, shock_labels, windowize

    spec = resolve(spec)
    W = W or spec.main_window
    rows = []
    for region, traffic in series_list(spec, min_obs=60):
        x, _, art = load_series(spec, region, traffic, return_mask=True)
        dx, _ = make_delta(x)
        art_dx = art[1:] | art[:-1]
        s, _, _ = shock_labels(dx, tau=tau, two_sided=True,
                               fit_idx=np.arange(int(len(dx) * 0.8)))
        _, _, sy = windowize(dx, s, W)
        aw, at, _ = windowize(art_dx.astype(float), s, W)
        valid = ~(aw.astype(bool).any(axis=1) | at.astype(bool))
        _, te = chrono_split(len(sy), 0.8)
        rows.append(dict(dataset=spec.key, Region=region, Traffic=traffic,
                         N=len(x), MeanLevel=float(np.mean(x)),
                         TestWindows=len(te),
                         TestShocks=int((sy[te] * valid[te]).sum()),
                         ArtifactsExcluded=int((~valid[te]).sum())))
    df = pd.DataFrame(rows).sort_values("MeanLevel", ascending=False)
    df["Included"] = df["TestShocks"] >= min_test_shocks
    return df.reset_index(drop=True)


def verify_primary(spec, tau=2.0, min_test_shocks=10):
    """Re-derive the primary series from the documented rule.

    Rule: highest mean volume among the series with at least
    ``min_test_shocks`` evaluable shock-labelled test targets. When no series
    clears the screen -- which is the case for all three daily public sets --
    the dataset is not shock-evaluable and the rule falls back to plain
    highest volume, which is all those datasets are used for.
    """
    spec = resolve(spec)
    scr = screen_series(spec, tau=tau, min_test_shocks=min_test_shocks)
    ok = scr[scr["Included"]]
    src_df = ok if len(ok) else scr
    top = (src_df.iloc[0]["Region"], src_df.iloc[0]["Traffic"])
    return {"dataset": spec.key, "declared": tuple(spec.primary),
            "by_rule": tuple(top), "agrees": tuple(top) == tuple(spec.primary),
            "n_screened": len(scr), "n_passing": int(len(ok)),
            "shock_evaluable_declared": spec.shock_evaluable,
            "shock_evaluable_observed": bool(len(ok) > 0),
            "screen": scr}


def describe():
    """Registry as a frame -- the raw material for the manuscript's data table."""
    rows = []
    for k, s in DATASETS.items():
        rows.append(dict(key=k, label=s.label, resolution=s.resolution,
                         unit=s.unit, season=s.season,
                         primary=f"{s.primary[0]}/{s.primary[1]}",
                         source=s.source, path=os.path.relpath(s.path, ROOT),
                         available=os.path.exists(s.path), note=s.note))
    return pd.DataFrame(rows)


def _selfcheck():
    pd.set_option("display.width", 200)
    d = describe()
    print(d[["key", "label", "resolution", "primary", "available"]].to_string(index=False))
    print()
    for k in DATASETS:
        if os.path.exists(DATASETS[k].path):
            v = verify_primary(k)
            flag = "OK " if v["agrees"] else "MISMATCH"
            print(f"  {flag} {k:15s} declared={v['declared'][0]}/{v['declared'][1]:6s} "
                  f"by-rule={v['by_rule'][0]}/{v['by_rule'][1]:6s} "
                  f"screen {v['n_passing']:2d}/{v['n_screened']:2d} pass  "
                  f"shock-evaluable declared={str(v['shock_evaluable_declared']):5s} "
                  f"observed={v['shock_evaluable_observed']}")


if __name__ == "__main__":   # pragma: no cover
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(ROOT) if os.path.basename(ROOT) == "src" else ROOT)
    _selfcheck()
