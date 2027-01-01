"""How many CRT setups survive each filter, per year.

Answers "the drop from 4,964 to 96" step by step on the M5 set with the H4
range, so the cost of each rule is visible rather than implied.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import crt
from src import data_loader as dl
from src.config import load_config

LONDON, NY = (7, 10), (12, 15)


def year_of(s):
    return int(str(s["entry_time"])[:4])


def main() -> int:
    cfg = load_config("configs/base.json")
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m5.csv"))
    c = crt.CRTConfig(name="base", htf="4H", entry_mode="next_candle", target="mid",
                      max_bars_in_trade=48, bar_minutes=5,
                      initial_balance=float(cfg["backtest"]["initial_balance"]),
                      risk_per_trade=0.005,
                      spread_usd=float(cfg["backtest"]["spread_usd"]),
                      slippage_usd=float(cfg["backtest"]["slippage_usd"]),
                      commission_per_lot_per_side=float(
                          cfg["backtest"]["commission_per_lot_per_side"]))
    base = crt.find_setups(bars, c)
    disp = crt.trend_state(bars, "displacement_daily")
    disp4 = crt.trend_state(bars, "displacement_4h")
    prior = crt.trend_state(bars, "prior_day")
    st15 = crt.structure_state(bars, "15M", 3)
    st1h = crt.structure_state(bars, "1H", 3)

    def step(setups, windows, bias=None, structure=None):
        out = [s for s in setups if crt.in_session(s, windows, "entry")]
        if bias is not None:
            out = [s for s in out if crt.agrees(s, bias)]
        if structure is not None:
            out = [s for s in out if crt.agrees(s, structure)]
        return out

    stages = {
        "raw": base,
        "sessions": step(base, (LONDON, NY)),
        "sessions+bias": step(base, (LONDON, NY), disp),
        "sessions+bias+M15": step(base, (LONDON, NY), disp, st15),
        "sessions+bias+H1": step(base, (LONDON, NY), disp, st1h),
        "NY+bias+H1(prior day)": step(base, (NY,), prior, st1h),
        "sessions+4Hbias": step(base, (LONDON, NY), disp4),
        "sessions+4Hbias+M15": step(base, (LONDON, NY), disp4, st15),
        "sessions+4Hbias+H1": step(base, (LONDON, NY), disp4, st1h),
    }
    # the daily-range ruleset: range = previous completed daily candle, purge and
    # reclaim inside the session on M5
    cd = crt.CRTConfig(name="daily", htf="D", entry_mode="reclaim", target="mid",
                       max_bars_in_trade=None, bar_minutes=5,
                       initial_balance=float(cfg["backtest"]["initial_balance"]),
                       risk_per_trade=0.005,
                       spread_usd=float(cfg["backtest"]["spread_usd"]),
                       slippage_usd=float(cfg["backtest"]["slippage_usd"]),
                       commission_per_lot_per_side=float(
                           cfg["backtest"]["commission_per_lot_per_side"]))
    dbase = crt.find_setups(bars, cd)
    d_sess = step(dbase, (LONDON, NY))
    d_bias = step(dbase, (LONDON, NY), disp)
    d_struct = step(dbase, (LONDON, NY), disp, st1h)
    d_rr = crt.apply_rr(d_struct, 2.5, inside_range=True)

    stages = {
        "daily reclaim, raw": dbase,
        "daily + sessions": d_sess,
        "daily + sessions + bias": d_bias,
        "daily + sessions + bias + H1": d_struct,
        "daily + ... + 2.5R inside range": d_rr,
        "daily + sessions + bias + M15": step(dbase, (LONDON, NY), disp, st15),
        "daily + sessions + bias + M15 + range": crt.apply_rr(
            step(dbase, (LONDON, NY), disp, st15), 2.5, inside_range=True),
        "daily + sessions only (no bias)": d_sess,
        "daily + sessions + 2.5R inside range (no bias)": crt.apply_rr(d_sess, 2.5, inside_range=True),
    }
    years = sorted({year_of(s) for s in base})
    table = {}
    for name, setups in stages.items():
        counts = {y: 0 for y in years}
        for s in setups:
            counts[year_of(s)] += 1
        table[name] = {"total": len(setups), "by_year": counts,
                       "per_year_mean": round(len(setups) / len(years), 1)}

    payload = {"bars": int(len(bars)), "years": years, "stages": table,
               "note": ("counts are setups after each filter, in order; a setup can be "
                        "removed by any stage, so the columns are not independent")}
    with open("reports/crt_m5_funnel.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    hdr = f"{'stage':26s}" + "".join(f"{y:>6d}" for y in years) + f"{'total':>8s}{'/yr':>7s}"
    print(hdr)
    for name, t in table.items():
        print(f"{name:26s}" + "".join(f"{t['by_year'][y]:6d}" for y in years)
              + f"{t['total']:8d}{t['per_year_mean']:7.1f}")
    print("wrote reports/crt_m5_funnel.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
