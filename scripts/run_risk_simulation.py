"""Run the FundedNext risk simulation over a backtest equity curve."""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--equity", default="reports/stage4_any_signal_equity.csv")
    ap.add_argument("--out", default="reports/stage5_risk.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rcfg = dict(cfg["risk"])
    rcfg.setdefault("initial_balance", cfg["backtest"]["initial_balance"])
    config = RiskConfig(**rcfg)

    equity = pd.read_csv(args.equity)
    out = simulate_risk(equity, config)
    out["source_equity"] = args.equity
    out["note"] = ("Simulation inputs only. FundedNext's current Stellar Lite terms "
                   "must be checked against their own documents before trading.")

    os.makedirs("reports", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: out[k] for k in (
        "trading_days", "days_locked", "first_locked_day", "overall_breach",
        "worst_daily_loss_pct", "worst_overall_dd_pct", "breach_count",
        "final_equity", "cut_at_overall_lock")}, indent=2))
    print("first breaches:")
    for b in out["breaches"][:5]:
        print("  ", b)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
