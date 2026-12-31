"""Build the full performance report from a backtest or walk-forward run."""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.report import build_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--equity", default="reports/stage6_equity.csv")
    ap.add_argument("--trades", default="reports/stage6_trades.csv")
    ap.add_argument("--risk", default="reports/stage6_walkforward.json")
    ap.add_argument("--out-dir", default="reports/stage7")
    ap.add_argument("--title", default="GoldAI walk-forward performance report")
    args = ap.parse_args()

    cfg = load_config(args.config)
    equity = pd.read_csv(args.equity)
    trades = pd.read_csv(args.trades) if os.path.exists(args.trades) else pd.DataFrame()
    risk = None
    if os.path.exists(args.risk):
        payload = json.load(open(args.risk, encoding="utf-8"))
        risk = payload.get("risk", payload)

    summary = build_report(
        equity, trades, float(cfg["backtest"]["initial_balance"]),
        out_dir=args.out_dir, risk_summary=risk,
        bar_minutes=cfg["data"]["bar_minutes"], title=args.title,
    )
    print(json.dumps({k: summary[k] for k in ("account", "risk_adjusted")}, indent=2))
    print("files:", json.dumps(summary["files"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
