"""Build the GoldAI M15 dataset from raw M1 files.

Usage:
    python scripts/build_dataset.py --config configs/base.json
    python scripts/build_dataset.py --raw-dir data/raw --out data/processed/xauusd_m15.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl
from src.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--bar-minutes", type=int, default=None,
                    help="resample step in minutes; defaults to data.bar_minutes in the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    raw_dir = args.raw_dir or dcfg["raw_dir"]
    out = args.out or os.path.join(dcfg["processed_dir"], f"{dcfg['symbol'].lower()}_m15.csv")

    raw_paths = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not raw_paths:
        print(f"no CSV files in {raw_dir}")
        return 1
    print(f"reading {len(raw_paths)} raw file(s) from {raw_dir}")

    bar_minutes = int(args.bar_minutes or dcfg["bar_minutes"])
    if args.report is None:
        args.report = "reports/data_quality.json" if bar_minutes == 15 else f"reports/data_quality_m{bar_minutes}.json"
    bars, rep = dl.build_m15_dataset(
        raw_paths,
        out,
        bar_minutes=bar_minutes,
        source_tz_offset_hours=dcfg["source_tz_offset_hours"],
        report_path=args.report,
    )
    print("\n".join(rep.summary_lines()))
    print(f"\nwrote {len(bars):,} M{bar_minutes} bars -> {out}")
    print(f"quality report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
