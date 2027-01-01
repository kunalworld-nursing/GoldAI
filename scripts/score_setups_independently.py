"""Score every setup on its own: a MEASUREMENT, not an account curve.

Each setup is simulated independently, with no one-position-at-a-time limit, so
trades overlap in time and the sum of their P&L is not a balance anyone could
have held. That is the point: it measures the setup's per-trade expectancy on
the full sample instead of the subset the overlap rule happens to allow.

Same stop, 2.5R target, no candle limit, same costs, and the same 0.5% risk per
trade taken from a fixed 5,000 USD notional so every trade is sized identically.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import breakout as bo
from src import data_loader as dl
from src.config import load_config

CACHE = "/tmp/goldai_daily_reclaim.pkl"


def simulate(setup, bars, cfg, arrs=None) -> dict:
    """One trade, on its own, from its own entry bar to its stop, target or the end.

    Vectorised over the slice from the entry bar: the first bar where any exit
    condition holds decides the trade, using the same precedence as the engine
    (gap first, then a same-bar stop and target, then stop, then target).
    """
    o, h, l, c, times = arrs if arrs is not None else (
        bars["open"].to_numpy(float), bars["high"].to_numpy(float),
        bars["low"].to_numpy(float), bars["close"].to_numpy(float),
        bars["time"].to_numpy())
    i0 = int(setup["entry_index"])
    long = setup["direction"] == "long"
    entry = o[i0] + cfg["spread_usd"] + cfg["slippage_usd"] if long else o[i0] - cfg["slippage_usd"]
    stop, target = float(setup["stop"]), float(setup["target"])
    stop_dist = abs(entry - stop)
    if stop_dist <= 0:
        return None
    risk_amount = cfg["initial_balance"] * cfg["risk_per_trade"]
    lots = round(risk_amount / (stop_dist * cfg["contract_size"]) / cfg["lot_step"]) * cfg["lot_step"]
    lots = max(cfg["min_lot"], min(cfg["max_lot"], round(lots, 2)))

    seg_o, seg_h, seg_l = o[i0:], h[i0:], l[i0:]
    if long:
        gap_stop, gap_tgt = seg_o <= stop, seg_o >= target
        hit_stop, hit_tgt = seg_l <= stop, seg_h >= target
    else:
        gap_stop, gap_tgt = seg_o >= stop, seg_o <= target
        hit_stop, hit_tgt = seg_h >= stop, seg_l <= target
    any_hit = gap_stop | gap_tgt | hit_stop | hit_tgt
    k = int(np.argmax(any_hit)) if any_hit.any() else -1
    if k < 0:
        exit_price, exit_reason, exit_i = float(c[-1]), "open_at_end", len(bars) - 1
    else:
        exit_i = i0 + k
        if gap_stop[k]:
            exit_price, exit_reason = float(seg_o[k]), "gap_stop"
        elif gap_tgt[k]:
            exit_price, exit_reason = float(seg_o[k]), "gap_target"
        elif hit_stop[k] and hit_tgt[k]:
            exit_price, exit_reason = stop, "stop_same_bar"
        elif hit_stop[k]:
            exit_price, exit_reason = stop, "stop"
        else:
            exit_price, exit_reason = target, "target"
    fill = exit_price if long else exit_price + cfg["spread_usd"]
    fill += -cfg["slippage_usd"] if long else cfg["slippage_usd"]
    gross = (fill - entry) * cfg["contract_size"] * lots
    if not long:
        gross = (entry - fill) * cfg["contract_size"] * lots
    commission = cfg["commission_per_lot_per_side"] * 2 * lots
    pnl = gross - commission
    return {"entry_time": str(times[i0]), "exit_time": str(times[exit_i]),
            "direction": setup["direction"], "lots": lots, "pnl": pnl,
            "r_multiple": pnl / risk_amount, "bars_held": int(exit_i - i0),
            "exit_reason": exit_reason, "stop_dist": stop_dist,
            "trigger": setup["trigger"], "h1_ok": setup["h1_ok"],
            "bias_ok": setup["bias_ok"]}


def summarise(trades: pd.DataFrame, label: str) -> dict:
    if not len(trades):
        return {"label": label, "trades": 0}
    w = trades[trades.pnl > 0].pnl
    l = trades[trades.pnl <= 0].pnl
    aw = float(w.mean()) if len(w) else 0.0
    al = float(-l.mean()) if len(l) else 0.0
    r = trades.r_multiple.to_numpy(float)
    mean = float(r.mean())
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan")
    t = pd.to_datetime(trades.exit_time, utc=True)
    per_year = {int(k): round(float(v), 2) for k, v in trades.groupby(t.dt.year)["pnl"].sum().items()}
    r_year = {int(k): round(float(v), 3) for k, v in trades.groupby(t.dt.year)["r_multiple"].mean().items()}
    return {
        "label": label, "trades": int(len(trades)),
        "win_rate": round(float((trades.pnl > 0).mean()) * 100, 1),
        "payoff": round(aw / al, 2) if al and len(w) else None,
        "expectancy_r": round(mean, 4), "se_r": round(se, 4),
        "t_stat": round(mean / se, 2) if se == se else None,
        "expectancy_usd_per_trade": round(float(trades.pnl.mean()), 2),
        "sum_pnl_usd_overlapping": round(float(trades.pnl.sum()), 2),
        "avg_hold_hours": round(float(trades.bars_held.mean()) * 5 / 60, 1),
        "years_positive_r": f"{sum(1 for v in r_year.values() if v > 0)}/{len(r_year)}",
        "years_positive_usd": f"{sum(1 for v in per_year.values() if v > 0)}/{len(per_year)}",
        "mean_r_by_year": r_year,
        "exit_reasons": trades.exit_reason.value_counts().to_dict(),
        "min_lot_share_pct": round(float((trades.lots <= 0.0100001).mean()) * 100, 1),
    }


def main() -> int:
    cfg_all = load_config("configs/base.json")
    bars = dl.load_m15_csv(os.path.join(cfg_all["data"]["processed_dir"], "xauusd_m5.csv"))
    cfg = dict(initial_balance=float(cfg_all["backtest"]["initial_balance"]),
               risk_per_trade=0.005,
               spread_usd=float(cfg_all["backtest"]["spread_usd"]),
               slippage_usd=float(cfg_all["backtest"]["slippage_usd"]),
               commission_per_lot_per_side=float(cfg_all["backtest"]["commission_per_lot_per_side"]),
               contract_size=100.0, lot_step=0.01, min_lot=0.01, max_lot=50.0)
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            built = pickle.load(fh)
    else:
        from src import market_structure as ms
        built = bo.build_daily_reclaim_setups(bars, ms.MSConfig(),
                                             sessions=((7, 10), (12, 15)))
        with open(CACHE, "wb") as fh:
            pickle.dump(built, fh)
    setups = built["setups"]
    print(f"scoring {len(setups)} setups independently", flush=True)
    arrs = (bars["open"].to_numpy(float), bars["high"].to_numpy(float),
            bars["low"].to_numpy(float), bars["close"].to_numpy(float),
            bars["time"].to_numpy())
    rows = [x for x in (simulate(s, bars, cfg, arrs) for s in setups) if x]
    df = pd.DataFrame(rows)
    df.to_csv("reports/daily_reclaim_independent_trades.csv", index=False)

    out = {
        "measurement_not_account_curve": True,
        "warning": ("each setup is simulated on its own with no one-position-at-a-time limit, "
                    "so trades overlap; the summed P&L is not a balance any account could hold. "
                    "Read the per-trade R and its t-statistic, not the dollar total."),
        "rule": built.get("funnel"),
        "sizing": "0.5% of a fixed 5,000 USD notional per trade, 0.01-lot minimum applied",
        "all_setups": summarise(df, "all daily reclaim setups"),
        "h1_filtered": summarise(df[df.h1_ok], "H1 engine structure agrees"),
        "bias_filtered": summarise(df[df.bias_ok], "daily bias agrees"),
        "both_filters": summarise(df[df.h1_ok & df.bias_ok], "both filters agree"),
        "inverted_all": {**summarise(df.assign(pnl=-df.pnl, r_multiple=-df.r_multiple),
                                     "inverted, all setups (sign flip of the same trades)"),
                         "note": ("this is a sign flip of the same trades, not an independent "
                                  "simulation: it only restates that the mean R is close to zero")},
    }
    with open("reports/daily_reclaim_independent.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    for k in ("all_setups", "h1_filtered", "bias_filtered", "both_filters", "inverted_all"):
        v = out[k]
        print(f"{v['label']:32s} n {v['trades']:5d} win {v['win_rate']:5.1f}% "
              f"payoff {v['payoff']} R {v['expectancy_r']:7.4f} se {v['se_r']:.4f} "
              f"t {v['t_stat']} yrs+ {v['years_positive_r']} hold {v['avg_hold_hours']}h")
    print("wrote reports/daily_reclaim_independent.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
