"""
Build the public benchmark series used by the extended study, in a schema that
is byte-for-byte compatible with the KOSPO ``data.csv`` consumed by
``src/data_utils.load_series``:

    Region, Traffic, date, Maximum Value

Three public sources are supported.

Abilene (Internet2 backbone, 2004-03-01 .. 2004-08-15, 5-minute traffic
    matrices).  ``AbileneTM-all.tar`` unpacks to 24 weekly files ``X01..X24``
    with 2016 rows (7 days x 288 five-minute bins) and 720 columns
    (144 origin-destination pairs x 5 estimator columns; column 0 is the
    measured flow).  Node ordering is the alphabetical order of the routing
    matrix ``A``.  A node's series is the total traffic it originates,
    i.e. the sum over destinations -- the same quantity as the daily CSV that
    ships with the repository, which this builder reproduces exactly.

GEANT (pan-European research backbone, 2005-01-01 .. 2005-04-29, 15-minute
    intradomain traffic matrices as one XML file per interval).  A node's
    series is the sum over destinations of ``<src id=..><dst id=..>`` in kbps.
    Intervals are missing at the very start of the trace, so a bin is the MEAN
    over the intervals actually present, rescaled by the nominal number of
    intervals in the bin.  That is the convention of the daily CSV shipped with
    the repository and it keeps a partially observed bin on the same scale as a
    fully observed one instead of silently reporting a smaller volume.

CESNET (Czech national research network, 2020, per-institution flow
    aggregates).  ``institutions/agg_1_hour/<id>.csv`` already carries hourly
    aggregates; ``n_bytes`` is the forecasting target and the remaining flow
    statistics are carried through as ``ch_*`` side channels.

Self-traffic (src == dst) is EXCLUDED by default from the Abilene and GEANT
node series: it never traverses a backbone link and so is not the quantity a
capacity planner forecasts. It is 3-29% of a node's total in Abilene, so the
convention matters; ``--include-self`` restores it and then reproduces the
daily CSVs originally shipped in ``dataset/`` bit-for-bit (verified with
``--verify``).

Every builder writes UTC-naive timestamps and never interpolates a missing
bin: a bin with no observation at all is dropped, so downstream shock
labelling never sees a fabricated value.

Usage
-----
    python tools/build_public_datasets.py --source all --freq hourly
    python tools/build_public_datasets.py --source abilene --freq both --verify
"""
import argparse
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATASET = os.path.join(ROOT, "dataset")

ABILENE_NODES = ["ATLA-M5", "ATLAng", "CHINng", "DNVRng", "HSTNng", "IPLSng",
                 "KSCYng", "LOSAng", "NYCMng", "SNVAng", "STTLng", "WASHng"]
ABILENE_START = pd.Timestamp("2004-03-01 00:00:00")
ABILENE_STEP_MIN = 5

GEANT_STEP_MIN = 15


# --------------------------------------------------------------------- Abilene
def _abilene_matrix():
    """(T, 12, 12) measured OD volumes at 5-minute resolution."""
    base = os.path.join(DATASET, "abilene_extract")
    plain = sorted(glob.glob(os.path.join(base, "X[0-9][0-9]")))
    gz = sorted(glob.glob(os.path.join(base, "X[0-9][0-9].gz")))
    # prefer the plain file when both exist, so a partially unpacked archive
    # still yields one entry per week rather than a duplicated week
    byweek = {os.path.basename(p)[:3]: p for p in gz}
    byweek.update({os.path.basename(p)[:3]: p for p in plain})
    files = [byweek[k] for k in sorted(byweek)]
    if not files:
        raise SystemExit("no abilene_extract/X?? files found; unpack AbileneTM-all.tar first")
    blocks = []
    for f in files:
        a = pd.read_csv(f, sep=r"\s+", header=None,
                        compression="gzip" if f.endswith(".gz") else None).values
        if a.shape[1] != 720:
            raise SystemExit(f"{f}: expected 720 columns, got {a.shape[1]}")
        blocks.append(a[:, 0::5].reshape(len(a), 12, 12))   # column 0 = measured
        print(f"  read {os.path.basename(f)}  {a.shape[0]} bins", flush=True)
    return np.concatenate(blocks, axis=0)


def build_abilene(freq, include_self=False):
    M = _abilene_matrix()                       # (T, src, dst)
    if not include_self:
        # traffic a node sends to ITSELF never traverses a backbone link, so it
        # is not part of the quantity a capacity planner forecasts. It is 3-29%
        # of a node's total in this trace, so the choice is not cosmetic and is
        # therefore made explicit rather than inherited.
        idx = np.arange(M.shape[1])
        M[:, idx, idx] = 0.0
    T = len(M)
    idx = ABILENE_START + pd.to_timedelta(np.arange(T) * ABILENE_STEP_MIN, unit="m")
    per_node = M.sum(axis=2)                    # (T, 12) traffic originated
    wide = pd.DataFrame(per_node, index=idx, columns=ABILENE_NODES)
    rule = {"hourly": "1h", "daily": "1D"}[freq]
    # a bin is the SUM of its 5-minute observations (all bins fully observed)
    agg = wide.resample(rule).sum()
    return _long(agg, "Input")


# ----------------------------------------------------------------------- GEANT
_GEANT_RE = re.compile(r"IntraTM-(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.xml$")


def build_geant(freq, include_self=False):
    files = sorted(glob.glob(os.path.join(DATASET, "geant_clean",
                                          "traffic-matrices", "IntraTM-*.xml")))
    if not files:
        raise SystemExit("no geant_clean/traffic-matrices/*.xml found")
    stamps, rows = [], []
    for i, f in enumerate(files):
        m = _GEANT_RE.search(os.path.basename(f))
        if not m:
            continue
        y, mo, d, h, mi = (int(v) for v in m.groups())
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError:
            print(f"  WARNING: unparseable, skipped: {os.path.basename(f)}")
            continue
        out = {}
        for src in root.iter("src"):
            s = int(src.get("id"))
            out[s] = out.get(s, 0.0) + sum(
                float(dst.text) for dst in src.iter("dst")
                if dst.text and (include_self or int(dst.get("id")) != s))
        stamps.append(pd.Timestamp(year=y, month=mo, day=d, hour=h, minute=mi))
        rows.append(out)
        if (i + 1) % 2000 == 0:
            print(f"  parsed {i + 1}/{len(files)} XML files", flush=True)
    wide = pd.DataFrame(rows, index=pd.DatetimeIndex(stamps)).sort_index()
    wide = wide.reindex(sorted(wide.columns), axis=1)
    # A node missing from an interval that WAS observed carries no recorded
    # flow, which is a zero rather than a gap; only a wholly absent interval is
    # a gap, and those are handled by the mean-over-present-intervals rescaling
    # below. Treating an absent node as a gap would silently inflate that
    # node's mean by the fraction of intervals in which it is absent.
    wide = wide.fillna(0.0)
    wide.columns = [f"node_{c}" for c in wide.columns]
    rule, nominal = {"hourly": ("1h", 60 // GEANT_STEP_MIN),
                     "daily": ("1D", 24 * 60 // GEANT_STEP_MIN)}[freq]
    # MEAN over the intervals present, rescaled to a full bin: a partially
    # observed bin keeps the same scale instead of reporting a smaller volume.
    agg = wide.resample(rule).mean() * nominal
    agg = agg.dropna(how="all")
    return _long(agg, "Input")


# ---------------------------------------------------------------------- CESNET
CESNET_CHANNELS = ["n_flows", "n_packets", "sum_n_dest_asn", "average_n_dest_asn",
                   "std_n_dest_asn", "sum_n_dest_ports", "average_n_dest_ports",
                   "std_n_dest_ports", "sum_n_dest_ip", "average_n_dest_ip",
                   "std_n_dest_ip", "tcp_udp_ratio_packets", "tcp_udp_ratio_bytes",
                   "dir_ratio_packets", "dir_ratio_bytes", "avg_duration", "avg_ttl"]
CESNET_ORIGIN = pd.Timestamp("2020-01-01 00:00:00")


def build_cesnet(freq, top=60, channels=True):
    base = os.path.join(DATASET, "cesnet_extract", "institutions")
    sub = {"hourly": "agg_1_hour", "daily": "agg_1_day"}[freq]
    step = {"hourly": "1h", "daily": "1D"}[freq]
    files = sorted(glob.glob(os.path.join(base, sub, "*.csv")),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    if not files:
        raise SystemExit(f"no {sub}/*.csv under cesnet_extract/institutions")

    # Rank institutions by total volume on the DAILY aggregates -- the ranking
    # is identical to the one the hourly files would give, but reading 283
    # daily files instead of 283 hourly files keeps the selection step cheap.
    rank_files = sorted(glob.glob(os.path.join(base, "agg_1_day", "*.csv")),
                        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    totals = {}
    for f in rank_files or files:
        iid = int(os.path.splitext(os.path.basename(f))[0])
        col = pd.read_csv(f, usecols=["n_bytes"])["n_bytes"]
        totals[iid] = float(col.sum())
    available = {int(os.path.splitext(os.path.basename(f))[0]): f for f in files}
    order = [i for i in sorted(totals, key=totals.get, reverse=True)
             if i in available][:top]
    print(f"  {len(totals)} institutions ranked; keeping top {len(order)} by volume")

    parts = []
    for rank, iid in enumerate(order, 1):
        df = pd.read_csv(available[iid])
        if "n_bytes" not in df.columns:
            continue
        ts = CESNET_ORIGIN + pd.to_timedelta(df["id_time"].astype(int),
                                             unit="h" if freq == "hourly" else "D")
        rec = pd.DataFrame({"Region": f"inst_{iid}", "Traffic": "Input",
                            "date": ts, "Maximum Value": df["n_bytes"].astype(float)})
        if channels:
            for c in CESNET_CHANNELS:
                if c in df.columns:
                    rec[f"ch_{c}"] = df[c].astype(float)
        parts.append(rec.dropna(subset=["Maximum Value"]))
    long = pd.concat(parts, ignore_index=True)
    sel = pd.DataFrame({"inst_id": order, "rank": range(1, len(order) + 1),
                        "total_bytes": [totals[i] for i in order]})
    return long, sel


# ------------------------------------------------------------------- utilities
def _long(wide, traffic):
    """Wide (time x series) -> the four-column long schema, NaN bins dropped."""
    long = (wide.stack(future_stack=True).rename("Maximum Value").reset_index()
            .rename(columns={"level_0": "date", "level_1": "Region"}))
    long["Traffic"] = traffic
    long = long.dropna(subset=["Maximum Value"])
    return long[["Region", "Traffic", "date", "Maximum Value"]]


def _write(df, name):
    path = os.path.join(DATASET, name)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False)
    n_series = out.groupby(["Region", "Traffic"]).ngroups
    print(f"  -> {name}: {len(out)} rows, {n_series} series")
    return path


def _verify_daily(built, reference, label):
    """Cross-check a rebuilt daily table against the CSV already in the repo."""
    ref_path = os.path.join(DATASET, reference)
    if not os.path.exists(ref_path):
        print(f"  [verify] {reference} absent, skipped")
        return
    ref = pd.read_csv(ref_path)
    ref.columns = [c.lstrip("﻿") for c in ref.columns]
    a = built.copy()
    a["date"] = pd.to_datetime(a["date"])
    ref["date"] = pd.to_datetime(ref["date"])
    m = a.merge(ref, on=["Region", "Traffic", "date"], suffixes=("_new", "_ref"))
    if not len(m):
        print(f"  [verify] {label}: no overlapping keys")
        return
    rel = np.abs(m["Maximum Value_new"] - m["Maximum Value_ref"]) / \
        np.maximum(np.abs(m["Maximum Value_ref"]), 1e-12)
    print(f"  [verify] {label}: {len(m)} matched rows, "
          f"max relative deviation {rel.max():.3e}, median {np.median(rel):.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all",
                    help="abilene|geant|cesnet|all (comma-separated)")
    ap.add_argument("--freq", default="hourly", help="hourly|daily|both")
    ap.add_argument("--cesnet-top", type=int, default=60)
    ap.add_argument("--include-self", action="store_true",
                    help="keep src==dst traffic (reproduces the daily CSVs "
                         "originally shipped in dataset/)")
    ap.add_argument("--verify", action="store_true",
                    help="rebuild the daily tables and compare with the CSVs in dataset/")
    args = ap.parse_args()

    sources = ["abilene", "geant", "cesnet"] if args.source == "all" \
        else [s.strip() for s in args.source.split(",")]
    freqs = ["hourly", "daily"] if args.freq == "both" else [args.freq]

    for src in sources:
        for freq in freqs:
            print(f"\n[{src} / {freq}]", flush=True)
            if src == "abilene":
                df = build_abilene(freq, include_self=args.include_self)
                _write(df, f"abilene_{freq}_v2.csv")
                if freq == "daily" and args.verify:
                    _verify_daily(df, "abilene_daily.csv", "abilene daily")
            elif src == "geant":
                df = build_geant(freq, include_self=args.include_self)
                _write(df, f"geant_{freq}_v2.csv")
                if freq == "daily" and args.verify:
                    _verify_daily(df, "geant_daily.csv", "geant daily")
            elif src == "cesnet":
                df, sel = build_cesnet(freq, top=args.cesnet_top)
                _write(df, f"cesnet_top{args.cesnet_top}_{freq}_v2.csv")
                sel.to_csv(os.path.join(
                    DATASET, f"cesnet_top{args.cesnet_top}_{freq}_selection.csv"),
                    index=False)
            else:
                raise SystemExit(f"unknown source: {src}")
    print("\nDone.")


if __name__ == "__main__":
    main()
