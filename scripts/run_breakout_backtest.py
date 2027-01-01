"""Backtest the M5 break entries (BOS and CHoCH) with their filters."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import breakout as bo
from src import crt
from src import data_loader as dl
from src import market_structure as ms
from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk

CACHE = "/tmp/goldai_breakout_setups.pkl"
LONDON, NY = (7, 10), (12, 15)

DAILY_VARIANTS = [
    ("daily_nofilter", dict(trigger="DAILY_RECLAIM", use_h1=False, use_bias=False,
                            use_session=True)),
    ("daily_bias", dict(trigger="DAILY_RECLAIM", use_h1=False, use_bias=True,
                        use_session=True)),
    ("daily_h1", dict(trigger="DAILY_RECLAIM", use_h1=True, use_bias=False,
                      use_session=True)),
    ("daily_both", dict(trigger="DAILY_RECLAIM", use_h1=True, use_bias=True,
                        use_session=True)),
]

VARIANTS = [
    ("bos_only", dict(trigger="BOS", use_h1=True, use_bias=True, use_session=False)),
    ("choch_only", dict(trigger="CHoCH", use_h1=True, use_bias=True, use_session=False)),
    ("both", dict(trigger="both", use_h1=True, use_bias=True, use_session=False)),
    ("both_sessions", dict(trigger="both", use_h1=True, use_bias=True, use_session=True)),
    ("both_no_h1", dict(trigger="both", use_h1=False, use_bias=True, use_session=False)),
    ("both_no_bias", dict(trigger="both", use_h1=True, use_bias=False, use_session=False)),
]


def mirror(setups):
    out = []
    for s in setups:
        e = float(s["entry_price"])
        sd = abs(e - float(s["stop"]))
        td = abs(float(s["target"]) - e)
        d = "short" if s["direction"] == "long" else "long"
        s2 = dict(s)
        s2["direction"] = d
        s2["stop"] = e - sd if d == "long" else e + sd
        s2["target"] = e + td if d == "long" else e - td
        out.append(s2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("build", "run", "build_daily", "run_daily"),
                    required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default="reports/breakout_backtest.json")
    args = ap.parse_args()

    cfg = load_config("configs/base.json")
    if args.stage == "build_daily":
        bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m5.csv"))
        built = bo.build_daily_reclaim_setups(bars, ms.MSConfig(), sessions=(LONDON, NY))
        with open("/tmp/goldai_daily_reclaim.pkl", "wb") as fh:
            pickle.dump(built, fh)
        print("funnel:", json.dumps(built["funnel"], indent=1))
        print(f"{len(built['setups'])} daily reclaim setups")
        return 0

    if args.stage == "build":
        bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m5.csv"))
        built = bo.build_setups(bars, ms.MSConfig(), sessions=(LONDON, NY))
        with open(CACHE, "wb") as fh:
            pickle.dump(built, fh)
        print("funnel:", json.dumps(built["funnel"], indent=1))
        print(f"{len(built['setups'])} break entries written to {CACHE}")
        return 0

    daily = args.stage == "run_daily"
    with open("/tmp/goldai_daily_reclaim.pkl" if daily else CACHE, "rb") as fh:
        built = pickle.load(fh)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m5.csv"))
    base = dict(initial_balance=float(cfg["backtest"]["initial_balance"]),
                risk_per_trade=0.005,
                spread_usd=float(cfg["backtest"]["spread_usd"]),
                slippage_usd=float(cfg["backtest"]["slippage_usd"]),
                commission_per_lot_per_side=float(cfg["backtest"]["commission_per_lot_per_side"]),
                bar_minutes=5, max_bars_in_trade=None)
    risk_cfg = dict(cfg["risk"])
    risk_cfg.pop("initial_balance", None)

    table = DAILY_VARIANTS if daily else VARIANTS
    if daily:
        args.out = "reports/daily_reclaim_backtest.json"
    want = [w.strip() for w in args.only.split(",")] if args.only else [v[0] for v in table]
    results = []
    for name, kw in table:
        if name not in want:
            continue
        setups = bo.select(built["setups"], **kw)
        c = crt.CRTConfig(name=f"break_{name}", **base)
        res = crt.run_crt_backtest(bars, c, setups=setups)
        m = res.metrics
        inv = crt.run_crt_backtest(bars, c, setups=mirror(setups))
        trades = res.trades
        w = trades[trades["pnl"] > 0]["pnl"] if len(trades) else pd.Series(dtype=float)
        l = trades[trades["pnl"] <= 0]["pnl"] if len(trades) else pd.Series(dtype=float)
        aw = float(w.mean()) if len(w) else 0.0
        al = float(-l.mean()) if len(l) else 0.0
        r = pd.to_numeric(trades["r_multiple"], errors="coerce").dropna().to_numpy(float) if len(trades) else np.array([])
        mean = float(r.mean()) if len(r) else 0.0
        se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan")
        per_year = {}
        if len(trades):
            yy = pd.to_datetime(trades["exit_time"], utc=True).dt.year
            per_year = {int(k): round(float(v), 2) for k, v in trades.groupby(yy)["pnl"].sum().items()}
        risk = simulate_risk(res.equity, RiskConfig(**{**risk_cfg,
                                                       "initial_balance": base["initial_balance"]}))
        row = {
            "name": name, "filters": kw, "setups": len(setups), "trades": m.get("trades"),
            "return_pct": m.get("net_return_pct"), "win_rate": m.get("win_rate"),
            "payoff": round(aw / al, 2) if al and len(w) else None,
            "profit_factor": m.get("profit_factor"), "max_drawdown_pct": m.get("max_drawdown_pct"),
            "expectancy_r": round(mean, 4), "t_stat": round(mean / se, 2) if se == se else None,
            "avg_hold_hours": round(float(trades["bars_held"].mean()) * 5 / 60, 1) if len(trades) else None,
            "years_positive": f"{sum(1 for v in per_year.values() if v > 0)}/{len(per_year)}",
            "worst_year": min(per_year.items(), key=lambda kv: kv[1]) if per_year else None,
            "per_year": per_year,
            "inverted": {"trades": inv.metrics.get("trades"),
                         "return_pct": inv.metrics.get("net_return_pct"),
                         "expectancy_r": inv.metrics.get("avg_r_multiple")},
            "exit_reasons": m.get("exit_reasons"),
            "overall_breach": risk["overall_breach"],
        }
        results.append(row)
        print(f"{name:15s} setups {len(setups):6d} trades {row['trades']:5d} "
              f"ret {row['return_pct']:8.2f}% win {(row['win_rate'] or 0)*100:5.1f}% "
              f"payoff {row['payoff']} PF {row['profit_factor']} "
              f"DD {row['max_drawdown_pct']:7.2f}% R {row['expectancy_r']:7.3f} "
              f"t {row['t_stat']} yrs+ {row['years_positive']} "
              f"inv {row['inverted']['return_pct']:.2f}%", flush=True)
        trades.to_csv(f"reports/break_{name}_trades.csv", index=False)

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = {"funnel": built["funnel"], "variants": [],
                   "rule": {"stop": "0.25 ATR beyond the broken swing, far side of the trade",
                            "target": "2.5R", "entry": "open of the bar after the break",
                            "bias": "daily displacement", "structure": "H1 market structure engine",
                            "sessions": "London 07:00-10:00 UTC, New York 12:00-15:00 UTC"}}
    existing = {v["name"]: v for v in payload["variants"]}
    for row in results:
        existing[row["name"]] = row
    payload["variants"] = list(existing.values())
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
