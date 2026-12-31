"""Fit the logistic-regression baseline, walk-forward, and write the report."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl
from src import labeling as lb
from src import model as md
from src.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="reports/stage3_baseline.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    path = os.path.join(cfg["data"]["processed_dir"], f"{cfg['data']['symbol'].lower()}_m15.csv")
    bars = dl.load_m15_csv(path)
    data, label_report = lb.build_supervised_dataset(
        bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"]
    )

    result = md.train_baseline(
        data,
        random_seed=cfg["model"]["random_seed"],
        threshold=cfg["model"]["probability_threshold"],
        purge=cfg["labels"]["horizon"],
    )
    folds = md.walk_forward(
        data,
        n_folds=5,
        purge=cfg["labels"]["horizon"],
        random_seed=cfg["model"]["random_seed"],
        threshold=cfg["model"]["probability_threshold"],
    )
    payload = {
        "labels": label_report,
        "split": result["split"],
        "validation": result["validation"],
        "test": result["test"],
        "calibrated": result.get("calibrated"),
        "baselines": result["baselines"],
        "coefficients": result["coefficients"],
        "walk_forward": folds,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    for name in ("validation", "test"):
        m = payload[name]
        print(f"{name:10s} acc {m['accuracy']:.4f} bal_acc {m['balanced_accuracy']:.4f} "
              f"macro_f1 {m['macro_f1']:.4f} logloss {m['log_loss']:.4f} "
              f"acted {m['acted_share']:.4f}")
    print("walk-forward balanced accuracy:",
          [f["balanced_accuracy"] for f in folds])
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
