"""Model v2: the six v1 features plus the market structure features.

The v1 model is untouched. This script builds a documented v2 schema, trains
the same logistic-regression pipeline on both feature sets with the same
walk-forward split, and writes the comparison. Nothing here writes to the ONNX
file the live strategy uses.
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
from src import features as ft
from src import labeling as lb
from src import market_structure as ms
from src import model as md
from src.config import load_config

CACHE = "/tmp/goldai_features_v2.csv"


def build(cfg) -> pd.DataFrame:
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    data, label_report = lb.build_supervised_dataset(
        bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"])
    print(f"labels frame {len(data):,} rows", flush=True)
    missing = [c for c in ft.FEATURE_ORDER if c not in data.columns]
    if missing:
        raise SystemExit(f"label frame is missing v1 features: {missing}")
    mcfg = ms.MSConfig()
    struct = ms.structure_features(bars, mcfg)
    struct = struct.dropna(subset=["dist_swing_high_atr", "dist_swing_low_atr"]).reset_index(drop=True)
    merged = data.merge(struct, on="time", how="inner")
    merged = merged.dropna().reset_index(drop=True)
    print(f"merged {len(merged):,} rows with {len(ms.FEATURE_SCHEMA_V2)} structure features",
          flush=True)
    merged.to_csv(CACHE, index=False)
    with open("reports/model_v2_schema.json", "w", encoding="utf-8") as fh:
        json.dump({"schema": ms.schema_v2_document(),
                   "v1_features": ft.FEATURE_ORDER,
                   "v2_features": ft.FEATURE_ORDER + [c[0] for c in ms.FEATURE_SCHEMA_V2],
                   "labels": {"horizon": cfg["labels"]["horizon"],
                              "atr_threshold": cfg["labels"]["atr_threshold"]},
                   "label_report_rows": label_report.get("rows") if isinstance(label_report, dict) else None,
                   "rows": int(len(merged))}, fh, indent=2)
    print("wrote reports/model_v2_schema.json")
    return merged


def train(merged: pd.DataFrame, cfg) -> dict:
    v1 = ft.FEATURE_ORDER
    v2 = v1 + [c[0] for c in ms.FEATURE_SCHEMA_V2]
    out = {}
    for name, cols in (("v1_six_features", v1), ("v2_with_structure", v2)):
        X = merged[cols].to_numpy(dtype=np.float64)
        y = merged["label"].to_numpy(dtype=int)
        split = md.chronological_split(len(merged), purge=cfg["labels"]["horizon"])
        model = md.make_pipeline(random_seed=cfg["model"]["random_seed"])
        model.fit(X[split.train], y[split.train])
        val = md.evaluate(y[split.val], md._proba_frame(model, X[split.val]),
                          cfg["model"]["probability_threshold"])
        test = md.evaluate(y[split.test], md._proba_frame(model, X[split.test]),
                           cfg["model"]["probability_threshold"])
        folds = md.walk_forward(merged, n_folds=5, purge=cfg["labels"]["horizon"],
                                random_seed=cfg["model"]["random_seed"],
                                threshold=cfg["model"]["probability_threshold"])
        out[name] = {"features": cols, "validation": val, "test": test, "walk_forward": folds}
        print(f"{name:20s} val bal-acc {val['balanced_accuracy']:.4f} "
              f"test bal-acc {test['balanced_accuracy']:.4f} "
              f"acted {test['acted_share']:.3f} "
              f"fold bal-acc {[round(f['balanced_accuracy'],3) for f in folds]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("build", "train"), required=True)
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="reports/model_v2.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.stage == "build":
        build(cfg)
        return 0
    merged = pd.read_csv(CACHE, parse_dates=["time"])
    res = train(merged, cfg)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"rows": int(len(merged)),
                   "note": ("v1 is the six-feature model already exported to ONNX and left "
                            "untouched; v2 adds the structure features and is not exported"),
                   "results": res}, fh, indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
