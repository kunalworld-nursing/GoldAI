"""Feature parity check for the MQL5 side.

Two things are produced:

1. **Reference check (always).** ``src/mql5_reference.py`` re-implements the
   six features in the MQL5 style and is compared against the vectorised
   implementation on the whole dataset. This proves the two Python
   implementations agree.
2. **Terminal check (only when a dump exists).** If MetaTrader 5 has written
   ``goldai_features.csv`` with ``scripts``-side ``GoldAI_ParityDump.mq5``,
   that file is compared feature by feature against the Python values for the
   same timestamps. Without the dump this section reports ``not_run`` - the
   project does not pretend to have validated the MQL5 compiler.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl
from src import mql5_reference as mr
from src.config import load_config
from src.features import FEATURE_ORDER, build_features

TOLERANCE = 1e-6


def compare_dump(dump_path: str, bars: pd.DataFrame, tolerance: float = TOLERANCE) -> dict:
    dump = pd.read_csv(dump_path)
    if "time_utc" not in dump.columns:
        return {"status": "invalid", "reason": "dump has no time_utc column"}
    dump["time"] = pd.to_datetime(dump["time_utc"], utc=True, errors="coerce")
    dump = dump.dropna(subset=["time"])

    feats = build_features(bars)
    feats["time"] = pd.to_datetime(feats["time"], utc=True)
    merged = dump.merge(feats, on="time", how="inner", suffixes=("_mql5", ""))
    if merged.empty:
        return {"status": "no_overlap",
                "reason": "no timestamps in common - check the chart timezone and symbol"}

    per_feature = {}
    worst = 0.0
    for column in FEATURE_ORDER:
        mql_col = f"{column}_mql5"
        if mql_col not in merged.columns:
            continue
        a = pd.to_numeric(merged[mql_col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(merged[column], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() == 0:
            per_feature[column] = {"compared": 0}
            continue
        d = np.abs(a[mask] - b[mask])
        worst = max(worst, float(d.max()))
        per_feature[column] = {
            "compared": int(mask.sum()),
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "within_tolerance": bool(d.max() <= tolerance),
        }
    return {
        "status": "compared",
        "dump_rows": int(len(dump)),
        "matched_rows": int(len(merged)),
        "tolerance": tolerance,
        "max_abs_diff": worst,
        "passed": bool(worst <= tolerance),
        "features": per_feature,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--mql5-dump", default=None)
    ap.add_argument("--out", default="reports/mql5_parity.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))

    reference = mr.compare_with_vectorised(bars, tolerance=1e-9)
    terminal = (
        compare_dump(args.mql5_dump, bars)
        if args.mql5_dump and os.path.exists(args.mql5_dump)
        else {"status": "not_run",
              "reason": ("no MetaTrader 5 dump supplied; compile mql5/GoldAI_ParityDump.mq5, "
                         "run it on the broker feed and pass the CSV with --mql5-dump")}
    )

    payload = {
        "reference_vs_vectorised": reference,
        "mql5_terminal": terminal,
        "tolerance_note": ("The reference check uses 1e-9 (same arithmetic, different loop "
                           "order). The terminal check uses 1e-6 because MT5 prints 10 decimals "
                           "and its price feed may differ from HistData's."),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print("reference check:", "PASS" if reference["passed"] else "FAIL",
          "| max abs diff", reference["max_abs_diff"])
    print("mql5 terminal   :", terminal["status"])
    print("wrote", args.out)
    return 0 if reference["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
