"""Backtest the mechanical CRT variants and their controls."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import crt
from src import data_loader as dl
from src import metrics as mt
from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk


def buy_and_hold(bars: pd.DataFrame, initial_balance: float) -> dict:
    first, last = float(bars["close"].iloc[0]), float(bars["close"].iloc[-1])
    return {
        "name": "buy_and_hold_gold",
        "start_price": round(first, 2),
        "end_price": round(last, 2),
        "return_pct": round((last / first - 1) * 100, 2),
        "final_balance": round(initial_balance * last / first, 2),
    }


def coin_flip_control(bars, cfg: crt.CRTConfig, setups, seed: int = 7) -> dict:
    """Same entries and same stop/target distances, random direction.

    If CRT's direction carries information, it has to beat this.
    """
    rng = np.random.default_rng(seed)
    flipped = []
    for s in setups:
        s2 = dict(s)
        if rng.random() < 0.5:
            entry = s["entry_price"] if "entry_price" in s else None
            # mirror the trade around the entry price
            stop_dist = abs(s["stop"] - (entry if entry is not None else s["stop"]))
        flipped.append(s2)
    # simpler: rebuild by swapping direction and mirroring stop/target around entry
    mirrored = []
    for s in setups:
        s2 = dict(s)
        mid = (s["stop"] + s["target"]) / 2.0
        s2["direction"] = "long" if s["direction"] == "short" else "short"
        if s2["direction"] == "long":
            s2["stop"] = s["stop"] - abs(s["stop"] - s["target"]) if s["direction"] == "short" else s["stop"]
        mirrored.append(s2)
    return {"note": "not used"}


def run_variant(bars, cfg: crt.CRTConfig, risk_cfg: dict) -> dict:
    result = crt.run_crt_backtest(bars, cfg)
    metrics = result.metrics
    risk = simulate_risk(result.equity, RiskConfig(**{**risk_cfg, "initial_balance": cfg.initial_balance}))
    return {
        "name": cfg.name,
        "config": cfg.to_dict(),
        "trades": metrics.get("trades"),
        "return_pct": metrics.get("net_return_pct"),
        "final_balance": metrics.get("final_balance"),
        "win_rate": metrics.get("win_rate"),
        "profit_factor": metrics.get("profit_factor"),
        "max_drawdown_pct": metrics.get("max_drawdown_pct"),
        "expectancy_usd": metrics.get("expectancy_per_trade"),
        "expectancy_r": metrics.get("avg_r_multiple"),
        "avg_bars_held": metrics.get("avg_bars_held"),
        "long_trades": metrics.get("long_trades"),
        "short_trades": metrics.get("short_trades"),
        "long_pnl": metrics.get("long_pnl"),
        "short_pnl": metrics.get("short_pnl"),
        "total_costs": metrics.get("total_costs"),
        "exit_reasons": metrics.get("exit_reasons"),
        "setups_found": metrics.get("setups_found"),
        "skipped": metrics.get("skipped"),
        "risk": {
            "days_locked": risk["days_locked"],
            "first_locked_day": risk["first_locked_day"],
            "overall_breach": risk["overall_breach"],
            "final_equity": risk["final_equity"],
            "worst_daily_loss_pct": risk["worst_daily_loss_pct"],
        },
        "_trades": result.trades,
        "_equity": result.equity,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="reports/crt_backtest.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    risk_cfg = dict(cfg["risk"])
    risk_cfg.pop("initial_balance", None)

    base = dict(
        initial_balance=float(cfg["backtest"]["initial_balance"]),
        risk_per_trade=0.005,          # the notes' own simple plan: 0.5% per trade
        spread_usd=float(cfg["backtest"]["spread_usd"]),
        slippage_usd=float(cfg["backtest"]["slippage_usd"]),
        commission_per_lot_per_side=float(cfg["backtest"]["commission_per_lot_per_side"]),
    )

    variants = [
        crt.CRTConfig(name="crt_daily_3rd_mid", htf="D", entry_mode="next_candle", target="mid", **base),
        crt.CRTConfig(name="crt_daily_3rd_opposite", htf="D", entry_mode="next_candle", target="opposite", **base),
        crt.CRTConfig(name="crt_daily_3rd_retest_mid", htf="D", entry_mode="retest", target="mid", **base),
        crt.CRTConfig(name="crt_daily_3rd_retest_opposite", htf="D", entry_mode="retest",
                      target="opposite", **base),
        crt.CRTConfig(name="crt_daily_2nd_mid", htf="D", entry_mode="reclaim", target="mid", **base),
        crt.CRTConfig(name="crt_h4_3rd_mid", htf="4H", entry_mode="next_candle", target="mid",
                      max_bars_in_trade=16, **base),
        crt.CRTConfig(name="crt_daily_3rd_mid_ny_killzone", htf="D", entry_mode="next_candle", target="mid",
                      killzone_utc=(12, 15), **base),
        crt.CRTConfig(name="crt_daily_3rd_mid_key_level", htf="D", entry_mode="next_candle", target="mid",
                      require_key_level=True, **base),
        crt.CRTConfig(name="crt_daily_purge_no_reclaim", htf="D", entry_mode="reclaim",
                      require_reclaim=False, target="mid", **base),
    ]

    results = [run_variant(bars, v, risk_cfg) for v in variants]

    # controls on the flagship variant
    flagship = variants[0]
    setups = crt.find_setups(bars, flagship)

    # 1. coin-flip control: identical entries and identical stop/target distances,
    #    direction chosen at random. Same trade count, same geometry.
    rng = np.random.default_rng(7)
    coin = []
    for s in setups:
        entry = s.get("entry_price")
        entry_price = entry if entry is not None else (s["stop"] + s["target"]) / 2
        stop_dist = abs(entry_price - s["stop"])
        target_dist = abs(s["target"] - entry_price)
        direction = "long" if rng.random() < 0.5 else "short"
        s2 = dict(s)
        s2["direction"] = direction
        s2["stop"] = entry_price - stop_dist if direction == "long" else entry_price + stop_dist
        s2["target"] = entry_price + target_dist if direction == "long" else entry_price - target_dist
        coin.append(s2)
    coin_res = crt.run_crt_backtest(bars, flagship, setups=coin)

    # 2. inverted control: every setup taken the other way, geometry preserved
    inverted = []
    for s in setups:
        entry = s.get("entry_price")
        entry_price = entry if entry is not None else (s["stop"] + s["target"]) / 2
        stop_dist = abs(entry_price - s["stop"])
        target_dist = abs(s["target"] - entry_price)
        direction = "short" if s["direction"] == "long" else "long"
        s2 = dict(s)
        s2["direction"] = direction
        s2["stop"] = entry_price - stop_dist if direction == "long" else entry_price + stop_dist
        s2["target"] = entry_price + target_dist if direction == "long" else entry_price - target_dist
        inverted.append(s2)
    inv_res = crt.run_crt_backtest(bars, flagship, setups=inverted)

    control = {
        "coin_flip": {
            "note": "same entries, same stop/target distances, random direction (seed 7)",
            "trades": coin_res.metrics.get("trades"),
            "return_pct": coin_res.metrics.get("net_return_pct"),
            "win_rate": coin_res.metrics.get("win_rate"),
            "profit_factor": coin_res.metrics.get("profit_factor"),
            "expectancy_r": coin_res.metrics.get("avg_r_multiple"),
        },
        "inverted": {
            "note": "every flagship setup taken the other way, same geometry",
            "trades": inv_res.metrics.get("trades"),
            "return_pct": inv_res.metrics.get("net_return_pct"),
            "win_rate": inv_res.metrics.get("win_rate"),
            "profit_factor": inv_res.metrics.get("profit_factor"),
            "expectancy_r": inv_res.metrics.get("avg_r_multiple"),
        },
    }

    # 3. stop-buffer sensitivity on the flagship (the notes do not define a stop)
    sensitivity = []
    for buffer in (0.0, 0.25, 0.5, 1.0):
        v = crt.CRTConfig(**{**flagship.to_dict(), "name": f"stop_buffer_{buffer}",
                             "stop_buffer_atr": buffer})
        r = crt.run_crt_backtest(bars, v)
        sensitivity.append({
            "stop_buffer_atr": buffer,
            "trades": r.metrics.get("trades"),
            "return_pct": r.metrics.get("net_return_pct"),
            "win_rate": r.metrics.get("win_rate"),
            "profit_factor": r.metrics.get("profit_factor"),
            "expectancy_r": r.metrics.get("avg_r_multiple"),
        })

    payload = {
        "period": {"first": str(bars["time"].iloc[0]), "last": str(bars["time"].iloc[-1]),
                   "bars": int(len(bars))},
        "costs": {"spread_usd": base["spread_usd"], "slippage_usd": base["slippage_usd"],
                  "commission_per_lot_per_side": base["commission_per_lot_per_side"],
                  "risk_per_trade": base["risk_per_trade"]},
        "buy_and_hold": buy_and_hold(bars, base["initial_balance"]),
        "variants": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
        "control": control,
        "stop_buffer_sensitivity": sensitivity,
        "note": ("Rule-based: nothing is fitted, so the whole period is out of sample. "
                 "Benchmarks: buy-and-hold gold over the same bars, and always-HOLD (0% return, "
                 "no trades) which any strategy must beat to be worth running."),
    }
    os.makedirs("reports", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    for r in results:
        r["_trades"].to_csv(f"reports/crt_{r['name']}_trades.csv", index=False)
        r["_equity"].to_csv(f"reports/crt_{r['name']}_equity.csv", index=False)

    print(f"{'variant':34s} {'trades':>7s} {'ret%':>8s} {'win%':>6s} {'PF':>5s} {'maxDD%':>8s} {'R':>6s}")
    for r in results:
        print(f"{r['name']:34s} {r['trades']:7d} {r['return_pct']:8.2f} "
              f"{(r['win_rate'] or 0)*100:6.1f} {(r['profit_factor'] or 0):5.2f} "
              f"{r['max_drawdown_pct']:8.2f} {(r['expectancy_r'] or 0):6.3f}")
    print(f"{'buy_and_hold_gold':34s} {0:7d} {payload['buy_and_hold']['return_pct']:8.2f}")
    for key, c in control.items():
        print(f"{'control_' + key:34s} {c['trades']:7d} {c['return_pct']:8.2f} "
              f"{(c['win_rate'] or 0)*100:6.1f} {(c['profit_factor'] or 0):5.2f}")
    print("stop-buffer sensitivity (flagship):")
    for r in sensitivity:
        print(f"  buffer {r['stop_buffer_atr']:.2f} ATR -> trades {r['trades']:5d} "
              f"return {r['return_pct']:8.2f}% win {(r['win_rate'] or 0)*100:5.1f}% "
              f"PF {r['profit_factor'] or 0:5.2f} R {r['expectancy_r'] or 0:6.3f}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
