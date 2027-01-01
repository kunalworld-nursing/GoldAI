"""Sahil's M5 ruleset: London and New York sessions only, daily bias, H1 structure.

His words: "take trades in the London and New York sessions only; 5-minute
timeframe for entries; bias from the daily timeframe; bullish or bearish
structure from the hourly timeframe."

Everything here is layered on the same CRT engine, the same costs, the same
0.5% risk and the same stop/target logic as ``scripts/run_crt_backtest.py``.
Only the bar size, the session windows and the two filters are new.

Session windows (the notes' EST table, converted at the fixed UTC-5 the
HistData feed uses; the data carries no DST):

    London Open   02:00-05:00 EST -> 07:00-10:00 UTC
    New York Open 07:00-10:00 EST -> 12:00-15:00 UTC

H1 structure (plain reading, stated once and implemented literally): compare
the last ``lookback`` completed H1 candles. Strictly rising highs and strictly
rising lows is bullish; strictly falling highs and strictly falling lows is
bearish; anything else is neutral and blocks the trade. The in-progress H1
candle is never used.

The range (first candle) has to come from a higher timeframe than the entry.
A daily range can never satisfy "the entry bar is inside London or New York",
because the third candle of a daily CRT opens at 00:00 UTC, so the session
ruleset is run on the 4H range and the daily-range version is kept only as a
documented zero-trade check.

Usage:
    python scripts/run_crt_m5_ruleset.py --group core
    python scripts/run_crt_m5_ruleset.py --merge
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import crt
from src import data_loader as dl
from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk

LONDON_UTC = (7, 10)
NEWYORK_UTC = (12, 15)
BOTH = (LONDON_UTC, NEWYORK_UTC)

H1_LOOKBACK = 3   # completed H1 candles compared for the structure reading
H4_BARS = 48      # one 4H candle in M5 bars: the distribution must finish inside it
DAILY_BARS = 288  # one day in M5 bars


def spec(name, parent=None, htf="4H", entry_mode="next_candle", sessions=BOTH,
         session_on="entry", structure=False, bias=None, max_bars=None, inverted=True,
         target="mid", structure_tf="1H", rr=None, no_limit=False, rr_inside=False,
         structure_source="candle", engine_bias=False, engine_gate=False,
         drop_daily_bias=False):
    return dict(name=name, parent=parent, htf=htf, entry_mode=entry_mode,
                sessions=sessions, session_on=session_on, structure=structure,
                bias=bias, max_bars=max_bars, inverted=inverted, target=target,
                structure_tf=structure_tf, rr=rr, no_limit=no_limit, rr_inside=rr_inside,
                structure_source=structure_source, engine_bias=engine_bias,
                engine_gate=engine_gate, drop_daily_bias=drop_daily_bias)


GROUPS = {
    # H4 range, third-candle entry at the 4H open, sessions both windows
    "core": [
        spec("m5_h4_3rd_nosess", sessions=None),
        spec("m5_h4_3rd_sess", parent=None),
        spec("m5_h4_3rd_sess_h1", parent="m5_h4_3rd_sess", structure=True),
        spec("m5_h4_3rd_sess_bias", bias="prior_day"),
        spec("m5_h4_3rd_sess_h1_bias", parent="m5_h4_3rd_sess_bias", structure=True,
             bias="prior_day"),
    ],
    # one session at a time, plus the other daily-bias readings
    "sessions": [
        spec("m5_h4_3rd_london_h1_bias", sessions=(LONDON_UTC,), structure=True,
             bias="prior_day"),
        spec("m5_h4_3rd_ny_h1_bias", sessions=(NEWYORK_UTC,), structure=True,
             bias="prior_day"),
        spec("m5_h4_3rd_sess_h1_priorweek", structure=True, bias="prior_week"),
        spec("m5_h4_3rd_sess_h1_ema200", structure=True, bias="ema200_daily"),
    ],
    # retest entries on M5, which can land anywhere inside the session
    "retest": [
        spec("m5_h4_retest_sess", entry_mode="retest"),
        spec("m5_h4_retest_sess_h1_bias", entry_mode="retest", structure=True,
             bias="prior_day"),
    ],
    # Sahil's refined ruleset: displacement bias, M15 structure, sessions, M5 entries
    "refined": [
        spec("m5_h4_3rd_sess_disp", bias="displacement_daily"),
        spec("m5_h4_3rd_sess_m15", structure=True, structure_tf="15M"),
        spec("m5_h4_3rd_sess_m15_disp", structure=True, structure_tf="15M",
             bias="displacement_daily"),
        spec("m5_h4_3rd_sess_m15_prior", structure=True, structure_tf="15M", bias="prior_day"),
        spec("m5_h4_3rd_sess_h1_disp", structure=True, structure_tf="1H",
             bias="displacement_daily"),
    ],
    # fixed 1:2.5 risk-reward on the exit, same entries and stops
    "rr25": [
        spec("m5_h4_3rd_sess_rr25", rr=2.5),
        spec("m5_h4_3rd_sess_disp_rr25", bias="displacement_daily", rr=2.5),
        spec("m5_h4_3rd_sess_m15_disp_rr25", structure=True, structure_tf="15M",
             bias="displacement_daily", rr=2.5),
        spec("m5_h4_3rd_sess_h1_disp_rr25", structure=True, structure_tf="1H",
             bias="displacement_daily", rr=2.5),
        spec("m5_h4_3rd_ny_h1_bias_rr25", sessions=(NEWYORK_UTC,), structure=True,
             structure_tf="1H", bias="prior_day", rr=2.5),
    ],
    # no candle limit: trades run to stop or target however long that takes
    "nolimit": [
        spec("m5_h4_3rd_sess_rr25_nl", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_disp_rr25_nl", bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_m15_disp_rr25_nl", structure=True, structure_tf="15M",
             bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_m15_disp_nl", structure=True, structure_tf="15M",
             bias="displacement_daily", no_limit=True),
        spec("m5_h4_3rd_sess_h1_disp_rr25_nl", structure=True, structure_tf="1H",
             bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_h1_disp_nl", structure=True, structure_tf="1H",
             bias="displacement_daily", no_limit=True),
    ],
    # displacement bias read on H4 instead of the daily
    "bias4h": [
        spec("m5_h4_3rd_sess_4hb_m15_rr25_nl", structure=True, structure_tf="15M",
             bias="displacement_4h", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_4hb_h1_rr25_nl", structure=True, structure_tf="1H",
             bias="displacement_4h", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_4hb_rr25_nl", bias="displacement_4h", rr=2.5, no_limit=True),
    ],
    # daily range, M5 purge-and-reclaim inside the session, 2.5R target
    "dailyrange": [
        spec("m5_daily_reclaim_disp_h1_rr25_nl", htf="D", entry_mode="reclaim",
             structure=True, structure_tf="1H", bias="displacement_daily", rr=2.5,
             no_limit=True, rr_inside=True),
        spec("m5_daily_reclaim_disp_h1_rr25_nl_norng", htf="D", entry_mode="reclaim",
             structure=True, structure_tf="1H", bias="displacement_daily", rr=2.5,
             no_limit=True, rr_inside=False),
    ],
    # daily range with no structure filter at all
    "nostruct": [
        spec("m5_daily_reclaim_disp_rr25_nl", htf="D", entry_mode="reclaim",
             bias="displacement_daily", rr=2.5, no_limit=True, rr_inside=True),
        spec("m5_daily_reclaim_disp_rr25_nl_norng", htf="D", entry_mode="reclaim",
             bias="displacement_daily", rr=2.5, no_limit=True, rr_inside=False),
        spec("m5_daily_reclaim_rr25_nl_nobias", htf="D", entry_mode="reclaim",
             rr=2.5, no_limit=True, rr_inside=True),
        spec("m5_daily_reclaim_disp_m15_rr25_nl", htf="D", entry_mode="reclaim",
             structure=True, structure_tf="15M", bias="displacement_daily", rr=2.5,
             no_limit=True, rr_inside=True),
    ],
    # market structure engine (swings, BOS, CHoCH) instead of the three-candle reading
    "engine": [
        spec("m5_daily_reclaim_disp_ms_h1_rr25_nl", htf="D", entry_mode="reclaim",
             structure=True, structure_tf="1H", structure_source="engine",
             bias="displacement_daily", rr=2.5, no_limit=True, rr_inside=True),
        spec("m5_daily_reclaim_disp_ms_m15_rr25_nl", htf="D", entry_mode="reclaim",
             structure=True, structure_tf="15M", structure_source="engine",
             bias="displacement_daily", rr=2.5, no_limit=True, rr_inside=True),
    ],
    # the structure engine on the H4-range ruleset that produced +4.51%
    "engine_h4": [
        spec("m5_h4_3rd_sess_disp_msh1_rr25_nl", structure=True, structure_tf="1H",
             structure_source="engine", bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_disp_msm15_rr25_nl", structure=True, structure_tf="15M",
             structure_source="engine", bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_disp_msbias_rr25_nl", engine_bias=True,
             bias="displacement_daily", rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_msbias_only_rr25_nl", engine_bias=True, drop_daily_bias=True,
             rr=2.5, no_limit=True),
        spec("m5_h4_3rd_sess_disp_msh1_gate_rr25_nl", structure=True, structure_tf="1H",
             structure_source="engine", bias="displacement_daily", rr=2.5, no_limit=True,
             engine_gate=True),
    ],
    # the other reading of "in session": the purge happens in the window
    "purge_daily": [
        spec("m5_h4_3rd_purge_h1_bias", session_on="purge", structure=True, bias="prior_day"),
        spec("m5_daily_3rd_sess_entry", htf="D", max_bars=DAILY_BARS, inverted=False),
        spec("m5_daily_3rd_purge_h1_bias", htf="D", max_bars=DAILY_BARS, session_on="purge",
             structure=True, bias="prior_day"),
    ],
}


def r_stats(trades: pd.DataFrame) -> dict:
    if trades is None or len(trades) == 0 or "r_multiple" not in trades:
        return {"n": 0}
    r = pd.to_numeric(trades["r_multiple"], errors="coerce").dropna().to_numpy(float)
    if len(r) < 2:
        return {"n": int(len(r))}
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    se = sd / float(np.sqrt(len(r)))
    return {"n": int(len(r)), "mean_r": round(mean, 4), "se_r": round(se, 4),
            "t_stat": round(mean / se, 2) if se > 0 else None,
            "significant_at_5pct": bool(abs(mean / se) > 1.96) if se > 0 else False}


def per_year(trades: pd.DataFrame, initial_balance: float) -> list:
    if trades is None or len(trades) == 0:
        return []
    df = trades.copy()
    df["year"] = pd.to_datetime(df["exit_time"], utc=True).dt.year
    out = []
    for year, g in df.groupby("year"):
        out.append({"year": int(year), "trades": int(len(g)),
                    "pnl": round(float(g["pnl"].sum()), 2),
                    "wins": int((g["pnl"] > 0).sum())})
    return out


def summarize(result, risk_cfg, ib, name, setups_before, setups_after):
    m = result.metrics
    risk = simulate_risk(result.equity, RiskConfig(**{**risk_cfg, "initial_balance": ib}))
    return {
        "name": name,
        "trades": m.get("trades"),
        "return_pct": m.get("net_return_pct"),
        "final_balance": m.get("final_balance"),
        "win_rate": m.get("win_rate"),
        "profit_factor": m.get("profit_factor"),
        "max_drawdown_pct": m.get("max_drawdown_pct"),
        "expectancy_usd": m.get("expectancy_per_trade"),
        "expectancy_r": m.get("avg_r_multiple"),
        "r_stats": r_stats(result.trades),
        "long_trades": m.get("long_trades"),
        "short_trades": m.get("short_trades"),
        "exit_reasons": m.get("exit_reasons"),
        "setups_after_filters": int(setups_after),
        "setups_before_filters": int(setups_before),
        "per_year": per_year(result.trades, ib),
        "risk": {"overall_breach": risk["overall_breach"],
                 "worst_daily_loss_pct": risk["worst_daily_loss_pct"]},
        "_trades": result.trades,
        "_equity": result.equity,
    }


def mirror(setups):
    out = []
    for s in setups:
        entry = s.get("entry_price")
        if entry is None:
            entry = (s["stop"] + s["target"]) / 2.0
        sd = abs(entry - s["stop"])
        td = abs(s["target"] - entry)
        d = "short" if s["direction"] == "long" else "long"
        s2 = dict(s)
        s2["direction"] = d
        s2["stop"] = entry - sd if d == "long" else entry + sd
        s2["target"] = entry + td if d == "long" else entry - td
        out.append(s2)
    return out


def subset_return_control(parent_trades, n_draw, risk_pct, draws=2000, seed=11):
    if parent_trades is None or len(parent_trades) == 0 or n_draw == 0:
        return {"n_draw": int(n_draw), "available": 0}
    r = pd.to_numeric(parent_trades["r_multiple"], errors="coerce").dropna().to_numpy(float)
    if len(r) < n_draw:
        return {"n_draw": int(n_draw), "available": int(len(r))}
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((draws, len(r))), axis=1)[:, :n_draw]
    sampled = r[idx]
    returns = np.prod(1.0 + risk_pct * sampled, axis=1) - 1.0
    means = sampled.mean(axis=1)
    return {"n_draw": int(n_draw), "draws": draws,
            "return_pct_mean": round(float(returns.mean()) * 100, 2),
            "return_pct_p05": round(float(np.percentile(returns, 5)) * 100, 2),
            "return_pct_p95": round(float(np.percentile(returns, 95)) * 100, 2),
            "expectancy_r_mean": round(float(means.mean()), 4),
            "expectancy_r_p95": round(float(np.percentile(means, 95)), 4),
            "note": ("random subsets of the same variant without the H1 structure filter, "
                     "cut to this variant's trade count; lot rounding ignored")}


def run_group(group: str, bars, cfg, base_costs, risk_cfg, only=None, suffix="") -> dict:
    ib = base_costs["initial_balance"]
    setup_cache = {}
    trend_cache = {}
    struct_cache = {}
    results, out = {}, []
    specs = GROUPS[group]
    if only:
        want = [w.strip() for w in only.split(",") if w.strip()]
        unknown = [w for w in want if w not in {sp["name"] for sp in specs}]
        if unknown:
            raise SystemExit(f"unknown variant(s): {unknown}")
        specs = [sp for sp in specs if sp["name"] in want]

    def filtered(sp):
        key = (sp["htf"], sp["entry_mode"], sp["target"])
        if key not in setup_cache:
            c = crt.CRTConfig(name="base", htf=sp["htf"], entry_mode=sp["entry_mode"],
                              target=sp["target"],
                              max_bars_in_trade=(None if sp.get("no_limit") else
                                                 (sp["max_bars"] or (H4_BARS if sp["htf"] == "4H"
                                                                     else DAILY_BARS))),
                              bar_minutes=5, **base_costs)
            setup_cache[key] = (crt.find_setups(bars, c), c)
        base, c = setup_cache[key]
        kept = [s for s in base if crt.in_session(s, sp["sessions"], sp["session_on"])]
        after_session = len(kept)
        if sp.get("drop_daily_bias") and not sp.get("engine_bias"):
            raise SystemExit("drop_daily_bias only makes sense with engine_bias")
        if sp.get("engine_bias"):
            if "engine_bias" not in trend_cache:
                from src import market_structure as ms2
                trend_cache["engine_bias"] = ms2.bias_series(bars, ms2.MSConfig())
            kept = [s for s in kept if crt.agrees(s, trend_cache["engine_bias"])]
        if sp.get("engine_gate"):
            if "engine_gate" not in trend_cache:
                from src import market_structure as ms2
                g = ms2.gate_series(bars, ms2.MSConfig())
                trend_cache["engine_gate"] = g["tradable"].astype(float)
            kept = [s for s in kept if crt.agrees(s, trend_cache["engine_gate"])]
        if sp["bias"] and not sp.get("drop_daily_bias"):
            if sp["bias"] not in trend_cache:
                trend_cache[sp["bias"]] = crt.trend_state(bars, sp["bias"])
            kept = [s for s in kept if crt.agrees(s, trend_cache[sp["bias"]])]
        after_bias = len(kept)
        if sp["structure"]:
            key_tf = (sp["structure_tf"], sp.get("structure_source", "candle"))
            if key_tf not in struct_cache:
                if sp.get("structure_source") == "engine":
                    from src import market_structure as ms
                    struct_cache[key_tf] = ms.direction_series(
                        bars, sp["structure_tf"], ms.MSConfig())
                else:
                    struct_cache[key_tf] = crt.structure_state(
                        bars, sp["structure_tf"], H1_LOOKBACK)
            kept = [s for s in kept if crt.agrees(s, struct_cache[key_tf])]
        skipped_rr = 0
        if sp.get("rr"):
            before_rr = len(kept)
            kept = crt.apply_rr(kept, float(sp["rr"]), inside_range=bool(sp.get("rr_inside")))
            skipped_rr = before_rr - len(kept)
        return base, kept, (after_session, after_bias), skipped_rr

    for sp in specs:
        base, kept, (after_session, after_bias), skipped_rr = filtered(sp)
        c = crt.CRTConfig(name=sp["name"], htf=sp["htf"], entry_mode=sp["entry_mode"],
                          target=sp["target"],
                          max_bars_in_trade=(None if sp.get("no_limit") else
                                             (sp["max_bars"] or (H4_BARS if sp["htf"] == "4H"
                                                                 else DAILY_BARS))),
                          bar_minutes=5, **base_costs)
        res = crt.run_crt_backtest(bars, c, setups=kept)
        s = summarize(res, risk_cfg, ib, sp["name"], len(base), len(kept))
        s.update({"spec": {k: v for k, v in sp.items() if k != "parent"},
                  "structure_tf": sp["structure_tf"] if sp["structure"] else None,
                  "rr": sp.get("rr"),
                  "no_limit": bool(sp.get("no_limit")),
                  "rr_inside_range": bool(sp.get("rr_inside")),
                  "engine_bias": bool(sp.get("engine_bias")),
                  "engine_gate": bool(sp.get("engine_gate")),
                  "daily_bias_dropped": bool(sp.get("drop_daily_bias")),
                  "after_session": after_session, "after_bias": after_bias,
                  "after_structure": len(kept),
                  "skipped_outside_range": int(skipped_rr)})
        if sp["inverted"] and kept:
            inv = crt.run_crt_backtest(bars, c, setups=mirror(kept))
            s["control_inverted"] = {"trades": inv.metrics.get("trades"),
                                     "return_pct": inv.metrics.get("net_return_pct"),
                                     "win_rate": inv.metrics.get("win_rate"),
                                     "profit_factor": inv.metrics.get("profit_factor"),
                                     "expectancy_r": inv.metrics.get("avg_r_multiple")}
        if sp["parent"] and sp["parent"] in results:
            pt = results[sp["parent"]]["_trades"]
            s["control_random_subset"] = subset_return_control(pt, len(kept),
                                                              base_costs["risk_per_trade"])
            s["parent_variant"] = sp["parent"]
            s["parent_return_pct"] = results[sp["parent"]]["return_pct"]
            s["parent_trades"] = results[sp["parent"]]["trades"]
        results[sp["name"]] = s
        out.append(s)
        s["_trades"].to_csv(f"reports/crt_{sp['name']}_trades.csv", index=False)
        s["_equity"].to_csv(f"reports/crt_{sp['name']}_equity.csv", index=False)
        print(f"{sp['name']:34s} setups {len(base):5d} -> {len(kept):5d} "
              f"trades {s['trades']:5d} ret {s['return_pct']:9.2f}% "
              f"win {(s['win_rate'] or 0)*100:5.1f}% PF {s['profit_factor'] or 0:5.2f} "
              f"DD {s['max_drawdown_pct']:8.2f}% R {s['expectancy_r'] or 0:7.3f}", flush=True)
        if sp["parent"] and sp["parent"] in results:
            rs = s["control_random_subset"]
            print(f"    parent {sp['parent']}: {results[sp['parent']]['trades']} trades "
                  f"{results[sp['parent']]['return_pct']:.2f}% | random subset of that size: "
                  f"mean {rs.get('return_pct_mean')}% "
                  f"[{rs.get('return_pct_p05')}..{rs.get('return_pct_p95')}]", flush=True)
        if "control_inverted" in s:
            ci = s["control_inverted"]
            print(f"    inverted: {ci['trades']} trades {ci['return_pct']:.2f}% "
                  f"R {ci['expectancy_r']}", flush=True)

    payload = {
        "group": group,
        "bars": int(len(bars)),
        "period": {"first": str(bars["time"].iloc[0]), "last": str(bars["time"].iloc[-1])},
        "costs": base_costs,
        "sessions_utc": {"london": LONDON_UTC, "new_york": NEWYORK_UTC,
                         "source": "notes EST table: London Open 02:00-05:00 EST, New York Open "
                                   "07:00-10:00 EST, converted at the fixed UTC-5 of the feed"},
        "h1_structure_rule": "last 3 completed H1 candles: strictly rising highs and lows = "
                             "bullish, strictly falling = bearish, anything else blocks",
        "variants": [{k: v for k, v in s.items() if not k.startswith("_")} for s in out],
    }
    path = f"reports/crt_m5_{group}{suffix}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print("wrote", path, flush=True)
    return payload


PARENTS = {
    "m5_h4_3rd_sess_h1": "m5_h4_3rd_sess",
    "m5_h4_3rd_sess_bias": "m5_h4_3rd_sess",
    "m5_h4_3rd_sess_m15": "m5_h4_3rd_sess",
    "m5_h4_3rd_sess_disp": "m5_h4_3rd_sess",
    "m5_h4_3rd_sess_h1_bias": "m5_h4_3rd_sess_bias",
    "m5_h4_3rd_sess_h1_disp": "m5_h4_3rd_sess_h1",
    "m5_h4_3rd_sess_m15_disp": "m5_h4_3rd_sess_m15",
    "m5_h4_3rd_sess_m15_prior": "m5_h4_3rd_sess_m15",
}


def controls() -> int:
    """Fill the random-subset control for every variant from its parent's saved trades."""
    path = "reports/crt_m5_ruleset.json"
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    risk_pct = d["costs"]["risk_per_trade"]
    for v in d["variants"]:
        parent = PARENTS.get(v["name"])
        if not parent:
            continue
        ppath = f"reports/crt_{parent}_trades.csv"
        if not os.path.exists(ppath):
            print("missing parent trades:", ppath)
            continue
        pt = pd.read_csv(ppath)
        v["control_random_subset"] = subset_return_control(pt, v["trades"], risk_pct)
        v["parent_variant"] = parent
        pv = next((x for x in d["variants"] if x["name"] == parent), None)
        if pv:
            v["parent_return_pct"] = pv["return_pct"]
            v["parent_trades"] = pv["trades"]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2)
        fh.write("\n")

    print(f"{'variant':30s} {'trades':>6s} {'ret%':>9s} {'win%':>6s} {'PF':>5s} "
          f"{'maxDD%':>8s} {'R':>7s} {'t':>6s} {'yrs+':>5s} {'inv%':>9s} "
          f"{'randsub mean':>12s} {'p05..p95':>18s}")
    for v in d["variants"]:
        rs = v.get("r_stats") or {}
        ci = v.get("control_inverted") or {}
        rc = v.get("control_random_subset") or {}
        py = v.get("per_year") or []
        pos = sum(1 for y in py if y["pnl"] > 0)
        rng = (f"{rc.get('return_pct_p05')}..{rc.get('return_pct_p95')}"
               if rc.get("return_pct_mean") is not None else "-")
        print(f"{v['name']:30s} {v['trades']:6d} {v['return_pct']:9.2f} "
              f"{(v['win_rate'] or 0)*100:6.1f} {v['profit_factor'] or 0:5.2f} "
              f"{v['max_drawdown_pct']:8.2f} {v['expectancy_r'] or 0:7.3f} "
              f"{str(rs.get('t_stat')):>6s} {f'{pos}/{len(py)}':>5s} "
              f"{str(ci.get('return_pct', '-')):>9s} "
              f"{str(rc.get('return_pct_mean', '-')):>12s} {rng:>18s}")
    print("wrote", path)
    return 0


def merge() -> int:
    parts = sorted(glob.glob("reports/crt_m5_*.json"))
    parts = [p for p in parts if not p.endswith("crt_m5_ruleset.json")]
    if not parts:
        print("nothing to merge")
        return 1
    variants = []
    meta = {}
    for p in parts:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        if "variants" not in d:
            continue
        variants.extend(d["variants"])
        meta[d["group"]] = {k: d[k] for k in ("bars", "period", "sessions_utc",
                                              "h1_structure_rule")}
    payload = {"parts": [os.path.basename(p) for p in parts], "meta": meta,
               "costs": json.load(open(parts[0], encoding="utf-8"))["costs"],
               "variants": variants,
               "note": ("Rule-based, nothing fitted, so the whole period is out of sample. "
                        "Benchmarks unchanged: buy-and-hold gold +263.93%, always-HOLD 0.00%.")}
    with open("reports/crt_m5_ruleset.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print(f"{'variant':34s} {'setups':>6s} {'trades':>6s} {'ret%':>9s} {'win%':>6s} "
          f"{'PF':>5s} {'maxDD%':>8s} {'R':>7s} {'t':>6s}")
    for v in variants:
        rs = v.get("r_stats") or {}
        print(f"{v['name']:34s} {v['setups_after_filters']:6d} {v['trades']:6d} "
              f"{v['return_pct']:9.2f} {(v['win_rate'] or 0)*100:6.1f} "
              f"{v['profit_factor'] or 0:5.2f} {v['max_drawdown_pct']:8.2f} "
              f"{v['expectancy_r'] or 0:7.3f} {str(rs.get('t_stat')):>6s}")
    print(f"\n{'variant':34s} controls")
    for v in variants:
        ci = v.get("control_inverted") or {}
        rs = v.get("control_random_subset") or {}
        print(f"{v['name']:34s} inverted {str(ci.get('return_pct')):>9s}% "
              f"R {str(ci.get('expectancy_r')):>7s} | random subset "
              f"mean {str(rs.get('return_pct_mean')):>9s}% "
              f"[{rs.get('return_pct_p05')}..{rs.get('return_pct_p95')}]")

    # equity chart of the main variants (opt-in: it is the memory-heavy step)
    if not os.environ.get("CRT_CHART"):
        print("wrote reports/crt_m5_ruleset.json (chart skipped, set CRT_CHART=1 to draw it)")
        return 0
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        for v in variants:
            if not v["name"].startswith("m5_h4_3rd_sess"):
                continue
            path = f"reports/crt_{v['name']}_equity.csv"
            if not os.path.exists(path):
                continue
            eqt = pd.read_csv(path)
            ax.plot(pd.to_datetime(eqt["time"]), eqt["equity"], lw=0.8, label=v["name"])
        ax.axhline(5000.0, color="grey", ls="--", lw=0.7)
        ax.set_title("M5 entries inside London and New York sessions (H4 range)")
        ax.set_ylabel("equity (USD)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("reports/crt_m5_equity.png", dpi=130)
        print("wrote reports/crt_m5_equity.png")
    except Exception as exc:  # pragma: no cover
        print("chart skipped:", exc)
    print("wrote reports/crt_m5_ruleset.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--group", default=None, choices=sorted(GROUPS))
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated variant names in the group")
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    if args.controls:
        return controls()
    if args.merge:
        return merge()
    if not args.group:
        print("choose --group or --merge")
        return 1

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m5.csv"))
    print(f"loaded {len(bars):,} M5 bars", flush=True)
    risk_cfg = dict(cfg["risk"])
    risk_cfg.pop("initial_balance", None)
    base_costs = dict(
        initial_balance=float(cfg["backtest"]["initial_balance"]),
        risk_per_trade=0.005,
        spread_usd=float(cfg["backtest"]["spread_usd"]),
        slippage_usd=float(cfg["backtest"]["slippage_usd"]),
        commission_per_lot_per_side=float(cfg["backtest"]["commission_per_lot_per_side"]),
    )
    os.makedirs("reports", exist_ok=True)
    import time
    t0 = time.time()
    run_group(args.group, bars, cfg, base_costs, risk_cfg, args.only, args.out_suffix)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
