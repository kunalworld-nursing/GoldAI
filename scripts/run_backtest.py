"""Backtest the baseline model out of sample and write the trade records.

The model is fitted on the train block, calibrated on the validation block,
and every trade in the report comes from the untouched test block only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import backtester as bt
from src import data_loader as dl
from src import indicators as ind
from src import labeling as lb
from src import model as md
from src.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tag", default="stage4")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    data, _ = lb.build_supervised_dataset(
        bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"]
    )

    bcfg = dict(cfg.get("backtest", {}))
    if args.threshold is not None:
        bcfg["probability_threshold"] = args.threshold
    bcfg.setdefault("bar_minutes", cfg["data"]["bar_minutes"])
    config = bt.BacktestConfig(**bcfg)

    split = md.chronological_split(len(data), purge=cfg["labels"]["horizon"])
    X = data[md.FEATURE_ORDER].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)
    pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"])
    pipe.fit(X[split.train], y[split.train])

    test = data.iloc[split.test].reset_index(drop=True)
    proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(dtype=float))
    atr_series = ind.atr(bars["high"], bars["low"], bars["close"], 14)
    atr_map = pd.Series(atr_series.to_numpy(), index=pd.to_datetime(bars["time"], utc=True))
    atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()

    signals = bt.make_signals(test, proba, atr_test, threshold=config.probability_threshold)
    test_bars = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)

    result = bt.run_backtest(test_bars, signals, config)
    payload = {
        "config": result.config,
        "test_block": {
            "rows": int(len(test)),
            "first": str(test["time"].iloc[0]),
            "last": str(test["time"].iloc[-1]),
        },
        "signals": {
            "rows": int(len(signals)),
            "buy": int((signals["pred"] == 2).sum()),
            "sell": int((signals["pred"] == 0).sum()),
            "hold": int((signals["pred"] == 1).sum()),
            "mean_confidence": round(float(signals["proba"].mean()), 4),
        },
        "entries_skipped": result.entries_skipped,
        "metrics": result.metrics,
    }
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/{args.tag}_backtest.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    result.trades.to_csv(f"reports/{args.tag}_trades.csv", index=False)
    result.equity.to_csv(f"reports/{args.tag}_equity.csv", index=False)

    print(json.dumps(payload["signals"], indent=2))
    print(json.dumps(result.metrics, indent=2))
    print("skipped:", result.entries_skipped)
    print("wrote reports/%s_*" % args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
