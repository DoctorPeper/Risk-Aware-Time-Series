#!/usr/bin/env python3
"""Export the release artifacts the paper's availability statement names.

Three things the manuscript promises were documented but never written to a
file, so a reader following the availability statement could not have found
them. This script produces them from the same code path the experiments use:

  results/ext_full/profile/contamination_mask.csv
      every timestamp removed by the contamination rule, with the rule that
      condemned it. Timestamps only -- no traffic values, so the file is safe
      to publish for the proprietary series as well.

  results/ext_full/profile/series_date_ranges.csv
      the identifier and observed date range of every series, which is what
      "series identifiers and date ranges" refers to.

  dataset/CHECKSUMS.sha256
      the hash of each rebuilt benchmark file and of data.csv, so a reader who
      rebuilds the public benchmarks can confirm they obtained the same bytes
      the reported results were computed from. Hashes disclose nothing.

Run from the repository root:  python tools/export_release_artifacts.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import datasets as D  # noqa: E402

PROFILE = Path("results/ext_full/profile")
CHECKSUMS = Path("dataset/CHECKSUMS.sha256")


def _keys() -> list[str]:
    return sorted(D.DATASETS)


def contamination_mask() -> pd.DataFrame:
    """Every flagged timestamp, labelled by the rule that condemned it."""
    rows = []
    for key in _keys():
        spec = D.resolve(key)
        try:
            network_ts = set(D.corrupt_intervals(key))
        except Exception as exc:                      # dataset not present
            print(f"  {key}: skipped ({exc})")
            continue
        for region, traffic in D.series_list(spec, min_obs=1):
            _, dates, mask = D.load_series(spec, region, traffic,
                                           return_mask=True)
            if not mask.any():
                continue
            for ts in np.asarray(dates)[mask]:
                rows.append(dict(
                    dataset=key, Region=region, Traffic=traffic,
                    date=pd.Timestamp(ts).isoformat(),
                    rule="network" if ts in network_ts else "series",
                ))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["dataset", "Region", "Traffic", "date"])
    return df


def series_date_ranges() -> pd.DataFrame:
    """Identifier and observed date range of every series."""
    rows = []
    for key in _keys():
        spec = D.resolve(key)
        try:
            series = D.series_list(spec, min_obs=1)
        except Exception as exc:
            print(f"  {key}: skipped ({exc})")
            continue
        for region, traffic in series:
            _, dates, mask = D.load_series(spec, region, traffic,
                                           return_mask=True)
            d = pd.to_datetime(np.asarray(dates))
            rows.append(dict(
                dataset=key, resolution=spec.freq if hasattr(spec, "freq") else "",
                Region=region, Traffic=traffic,
                first=d.min().isoformat(), last=d.max().isoformat(),
                n_observations=int(len(d)),
                n_flagged=int(mask.sum()),
            ))
    return pd.DataFrame(rows)


def checksums() -> str:
    """sha256 of every rebuilt benchmark file, and of data.csv if present."""
    out = []
    paths = sorted(Path("dataset").glob("*.csv"))
    if Path("data.csv").exists():
        paths.append(Path("data.csv"))
    for p in paths:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out.append(f"{h.hexdigest()}  {p.as_posix()}")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-checksums", action="store_true")
    args = ap.parse_args()

    PROFILE.mkdir(parents=True, exist_ok=True)

    print("contamination mask ...")
    mask = contamination_mask()
    p = PROFILE / "contamination_mask.csv"
    mask.to_csv(p, index=False)
    print(f"  {p}  ({len(mask)} flagged timestamps)")

    print("series date ranges ...")
    ranges = series_date_ranges()
    p = PROFILE / "series_date_ranges.csv"
    ranges.to_csv(p, index=False)
    print(f"  {p}  ({len(ranges)} series)")

    if not args.skip_checksums:
        print("checksums ...")
        CHECKSUMS.parent.mkdir(parents=True, exist_ok=True)
        text = checksums()
        CHECKSUMS.write_text(text, encoding="utf-8")
        print(f"  {CHECKSUMS}  ({len(text.strip().splitlines())} files)")

    # The mask file must never carry a traffic value: assert the schema.
    forbidden = {"Maximum Value", "value", "level", "y", "y_true",
                 "y_true_level", "base"}
    leaked = forbidden & set(mask.columns) | forbidden & set(ranges.columns)
    if leaked:
        raise SystemExit(f"refusing to write: value column(s) {sorted(leaked)}")
    print("schema check: no traffic-value column in either file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
