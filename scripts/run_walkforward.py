"""Walk-forward and out-of-sample evaluation across the whole history.

Each fold trains on everything before it and trades only the block after it,
so every trade in the report comes from data the model has never seen. Equity
compounds from fold to fold, and the prop-firm risk rules run over the whole
concatenated curve.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import backtester as bt
from src import data_loader as dl
from src import indicators as ind
from src import labeling as lb
from src import metrics as mt
from src import model as md
from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--tag", default="stage6")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    data, _ = lb.build_supervised_dataset(
        bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"]
    )
    atr_map = pd.Series(
        ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(),
        index=pd.to_datetime(bars["time"], utc=True),
    )

    bcfg = dict(cfg.get("backtest", {}))
    bcfg["bar_minutes"] = cfg["data"]["bar_minutes"]
    bcfg["probability_threshold"] = args.threshold

    n = len(data)
    start = int(n * 0.4)
    fold_size = (n - start) // args.folds
    purge = cfg["labels"]["horizon"]

    X = data[md.FEATURE_ORDER].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)

    balance = float(cfg["backtest"]["initial_balance"])
    fold_rows = []
    equity_parts = []
    all_trades = []

    for k in range(args.folds):
        test_start = start + k * fold_size
        test_end = test_start + fold_size if k < args.folds - 1 else n
        train_end = test_start - purge
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)

        pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"])
        pipe.fit(X[train_idx], y[train_idx])
        test = data.iloc[test_idx].reset_index(drop=True)
        proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(dtype=float))
        atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()
        signals = bt.make_signals(test, proba, atr_test, threshold=args.threshold)
        fold_bars = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)

        config = bt.BacktestConfig(**{**bcfg, "initial_balance": balance})
        res = bt.run_backtest(fold_bars, signals, config)
        if len(res.equity):
            equity_parts.append(res.equity)
        if len(res.trades):
            all_trades.append(res.trades)
        balance = res.metrics["final_balance"]
        fold_rows.append(
            {
                "fold": k + 1,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_range": [str(data["time"].iloc[train_idx[0]]), str(data["time"].iloc[train_idx[-1]])],
                "test_range": [str(data["time"].iloc[test_idx[0]]), str(data["time"].iloc[test_idx[-1]])],
                "trades": res.metrics["trades"],
                "net_profit": res.metrics["net_profit"],
                "return_pct": res.metrics["net_return_pct"],
                "win_rate": res.metrics["win_rate"],
                "profit_factor": res.metrics["profit_factor"],
                "expectancy": res.metrics["expectancy_per_trade"],
                "max_drawdown_pct": res.metrics["max_drawdown_pct"],
                "start_balance": round(config.initial_balance, 2),
                "end_balance": res.metrics["final_balance"],
                "skipped_lot": res.entries_skipped["lot_too_small"],
            }
        )
        print(f"fold {k+1}: {fold_rows[-1]['test_range'][0][:10]}..{fold_rows[-1]['test_range'][1][:10]} "
              f"trades {fold_rows[-1]['trades']:5d} return {fold_rows[-1]['return_pct']:8.2f}% "
              f"balance {fold_rows[-1]['end_balance']:9.2f}")

    equity = pd.concat(equity_parts, ignore_index=True) if equity_parts else pd.DataFrame()
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    overall = mt.compute_metrics(equity, trades, cfg["backtest"]["initial_balance"],
                                 cfg["data"]["bar_minutes"])

    rcfg = dict(cfg["risk"])
    rcfg.setdefault("initial_balance", cfg["backtest"]["initial_balance"])
    risk = simulate_risk(equity, RiskConfig(**rcfg)) if len(equity) else {}

    payload = {
        "folds": fold_rows,
        "overall": overall,
        "risk": risk,
        "settings": {"folds": args.folds, "threshold": args.threshold,
                     "purge": purge, "train_frac_start": 0.4},
    }
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/{args.tag}_walkforward.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    if len(trades):
        trades.to_csv(f"reports/{args.tag}_trades.csv", index=False)
    if len(equity):
        equity.to_csv(f"reports/{args.tag}_equity.csv", index=False)

    print("\noverall:", json.dumps({k: overall[k] for k in (
        "initial_balance", "final_balance", "net_profit", "net_return_pct", "trades",
        "win_rate", "profit_factor", "max_drawdown_pct", "expectancy_per_trade")}, indent=2))
    print("risk:", json.dumps({k: risk.get(k) for k in (
        "days_locked", "first_locked_day", "overall_breach", "worst_daily_loss_pct",
        "worst_overall_dd_pct", "final_equity")}, indent=2))
    print("wrote reports/%s_*" % args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
