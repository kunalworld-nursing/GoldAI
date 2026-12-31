"""Train the final model on everything before the test block, export ONNX, verify."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl
from src import labeling as lb
from src import model as md
from src import onnx_export as ox
from src.config import load_config


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="models/goldai_xauusd_m15.onnx")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    data, _ = lb.build_supervised_dataset(
        bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"]
    )
    split = md.chronological_split(len(data), purge=cfg["labels"]["horizon"])
    fit_idx = np.concatenate([split.train, split.val])       # everything before the test block
    X = data[md.FEATURE_ORDER].to_numpy(dtype=np.float64)
    y = data["label"].to_numpy(dtype=int)

    model = md.make_pipeline(random_seed=cfg["model"]["random_seed"])
    model.fit(X[fit_idx], y[fit_idx])

    os.makedirs("models", exist_ok=True)
    ox.export_to_onnx(model, args.out)
    graph = ox.inspect_onnx(args.out)
    print("graph:", json.dumps(graph, indent=2)[:800])

    verify_rows = X[split.test][:500]
    parity = ox.verify_parity(model, args.out, verify_rows)
    print("parity:", json.dumps(parity, indent=2))

    metadata_path = os.path.splitext(args.out)[0] + "_metadata.json"
    ox.save_metadata(
        metadata_path, args.out, graph, parity,
        threshold=cfg["model"]["probability_threshold"],
        training={
            "rows": int(len(fit_idx)),
            "from": str(data["time"].iloc[fit_idx[0]]),
            "to": str(data["time"].iloc[fit_idx[-1]]),
            "label_horizon": cfg["labels"]["horizon"],
            "atr_threshold": cfg["labels"]["atr_threshold"],
            "random_seed": cfg["model"]["random_seed"],
            "git_commit": _git_commit(),
            "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y[fit_idx], return_counts=True))},
        },
        extra={"warning": ("This model has no measured out-of-sample edge. It is exported so the "
                           "MQL5 path can be built and tested, not because it is ready to trade.")},
    )

    sk_proba = model.predict_proba(verify_rows.astype(np.float64))
    vectors_path = os.path.splitext(args.out)[0] + "_test_vectors.json"
    ox.save_test_vectors(vectors_path, verify_rows, sk_proba, n=20)

    print("wrote", args.out, metadata_path, vectors_path)
    return 0 if parity["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
