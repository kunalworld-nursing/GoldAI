"""CRT plus a higher-timeframe trend filter.

The notes say the best CRTs form in the direction of the higher-timeframe
bias, and name the previous day's and previous week's extremes as the levels
that matter. They never say how to measure the bias mechanically, so this
script tests three plain readings of it, separately, on top of the two
flagship mechanical variants:

    ema200_daily   daily close above/below the 200-period EMA of daily closes
    prior_week     last completed weekly candle was bullish/bearish
    prior_day      last completed daily candle was bullish/bearish

Only the CRT whose direction agrees with the trend is taken. Every other
setting is byte-identical to ``scripts/run_crt_backtest.py``: same bars, same
spread/slippage/commission, same 0.5% risk, same stop buffer, same targets.

Honesty controls, because "fewer trades" alone can look like improvement:

  * inverted      every kept setup taken the other way, geometry preserved
  * coin_flip     same entries and same stop/target distances, random direction
  * random subset the base variant's own trades, randomly cut down to the
                  filtered trade count (2000 draws). If the filter's result
                  sits inside this distribution, it is just trading less.
  * kept/excluded the excluded trades are backtested on their own, so their
                  expectancy can be compared with the kept ones directly.
"""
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
from src.config import load_config
from src.risk_manager import RiskConfig, simulate_risk

FILTERS = ("ema200_daily", "prior_week", "prior_day")

# the two flagship variants, defined exactly as in scripts/run_crt_backtest.py
BASE_VARIANTS = {
    "crt_daily_3rd_mid": dict(htf="D", entry_mode="next_candle", target="mid"),
    "crt_daily_3rd_mid_ny_killzone": dict(htf="D", entry_mode="next_candle", target="mid",
                                          killzone_utc=(12, 15)),
}


def mirror(setups, how, rng=None):
    """Flip a setup's direction while keeping its stop/target distances."""
    out = []
    for s in setups:
        entry = s.get("entry_price")
        if entry is None:
            entry = (s["stop"] + s["target"]) / 2.0
        stop_dist = abs(entry - s["stop"])
        target_dist = abs(s["target"] - entry)
        if how == "invert":
            direction = "short" if s["direction"] == "long" else "long"
        else:
            direction = "long" if rng.random() < 0.5 else "short"
        s2 = dict(s)
        s2["direction"] = direction
        s2["stop"] = entry - stop_dist if direction == "long" else entry + stop_dist
        s2["target"] = entry + target_dist if direction == "long" else entry - target_dist
        out.append(s2)
    return out


def r_stats(trades: pd.DataFrame) -> dict:
    """Mean R per trade with its standard error, so "is this edge real" is answerable."""
    if trades is None or len(trades) == 0 or "r_multiple" not in trades:
        return {"n": 0}
    r = pd.to_numeric(trades["r_multiple"], errors="coerce").dropna().to_numpy(float)
    if len(r) < 2:
        return {"n": int(len(r))}
    mean = float(r.mean())
    sd = float(r.std(ddof=1))
    se = sd / float(np.sqrt(len(r)))
    return {"n": int(len(r)), "mean_r": round(mean, 4), "sd_r": round(sd, 3),
            "se_r": round(se, 4),
            "t_stat": round(mean / se, 2) if se > 0 else None,
            "significant_at_5pct": bool(abs(mean / se) > 1.96) if se > 0 else False}


def summarize(result, risk_cfg, initial_balance, name):
    m = result.metrics
    risk = simulate_risk(result.equity, RiskConfig(**{**risk_cfg, "initial_balance": initial_balance}))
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
        "setups_found": m.get("setups_found"),
        "risk": {
            "overall_breach": risk["overall_breach"],
            "worst_daily_loss_pct": risk["worst_daily_loss_pct"],
            "final_equity": risk["final_equity"],
        },
        "_trades": result.trades,
        "_equity": result.equity,
    }


def subset_return_control(base_trades: pd.DataFrame, n_draw: int, risk_pct: float,
                          draws: int = 2000, seed: int = 11) -> dict:
    """Return distribution for a random subset of the base trades of size n_draw.

    The backtester sizes every trade at ``risk_pct`` of current balance and
    records its R multiple, so balance compounds as prod(1 + risk_pct * R).
    That makes the subset distribution exact up to lot-size rounding.
    """
    r = pd.to_numeric(base_trades["r_multiple"], errors="coerce").dropna().to_numpy(float)
    if len(r) < n_draw or n_draw == 0:
        return {"n_draw": int(n_draw), "available": int(len(r))}
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((draws, len(r))), axis=1)[:, :n_draw]
    sampled = r[idx]
    returns = np.prod(1.0 + risk_pct * sampled, axis=1) - 1.0
    means = sampled.mean(axis=1)
    return {
        "n_draw": int(n_draw),
        "draws": draws,
        "return_pct_mean": round(float(returns.mean()) * 100, 2),
        "return_pct_median": round(float(np.median(returns)) * 100, 2),
        "return_pct_p05": round(float(np.percentile(returns, 5)) * 100, 2),
        "return_pct_p95": round(float(np.percentile(returns, 95)) * 100, 2),
        "expectancy_r_mean": round(float(means.mean()), 4),
        "expectancy_r_p05": round(float(np.percentile(means, 5)), 4),
        "expectancy_r_p95": round(float(np.percentile(means, 95)), 4),
        "note": ("random subsets of the same base variant's trades, cut to the filtered "
                 "trade count; lot-size rounding ignored"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="reports/crt_trend_filter.json")
    ap.add_argument("--coin-seeds", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    risk_cfg = dict(cfg["risk"])
    risk_cfg.pop("initial_balance", None)

    base = dict(
        initial_balance=float(cfg["backtest"]["initial_balance"]),
        risk_per_trade=0.005,
        spread_usd=float(cfg["backtest"]["spread_usd"]),
        slippage_usd=float(cfg["backtest"]["slippage_usd"]),
        commission_per_lot_per_side=float(cfg["backtest"]["commission_per_lot_per_side"]),
    )
    ib = base["initial_balance"]

    # self-check: the unfiltered bases must reproduce the earlier CRT report
    prior = {}
    if os.path.exists("reports/crt_backtest.json"):
        with open("reports/crt_backtest.json", encoding="utf-8") as fh:
            prior = {v["name"]: v for v in json.load(fh)["variants"]}

    variants = []
    splits = []
    base_equity = {}
    filtered_trades = {}
    for base_name, kwargs in BASE_VARIANTS.items():
        cfg_base = crt.CRTConfig(name=base_name, **kwargs, **base)
        setups = crt.find_setups(bars, cfg_base)
        res_base = crt.run_crt_backtest(bars, cfg_base, setups=setups)
        s_base = summarize(res_base, risk_cfg, ib, base_name)
        check = None
        if base_name in prior:
            check = {
                "reported_trades": prior[base_name]["trades"],
                "recomputed_trades": s_base["trades"],
                "reported_return_pct": prior[base_name]["return_pct"],
                "recomputed_return_pct": s_base["return_pct"],
                "matches": (prior[base_name]["trades"] == s_base["trades"]
                            and abs(prior[base_name]["return_pct"] - s_base["return_pct"]) < 0.01),
            }
        variants.append({**{k: v for k, v in s_base.items() if not k.startswith("_")},
                         "trend_filter": None, "base": base_name, "reproduces_prior": check})
        base_equity[base_name] = s_base["_equity"]

        trend_cache = {}
        for filt in FILTERS:
            t = trend_cache.setdefault(filt, crt.trend_state(bars, filt))
            cfg_f = crt.CRTConfig(name=f"{base_name}__trend_{filt}",
                                  trend_filter=filt, **kwargs, **base)
            setups_f = crt.find_setups(bars, cfg_f)
            res_f = crt.run_crt_backtest(bars, cfg_f, setups=setups_f)
            s_f = summarize(res_f, risk_cfg, ib, cfg_f.name)
            filtered_trades[cfg_f.name] = s_f["_trades"]

            # kept vs excluded, straight from the base setup list
            kept, excluded = [], []
            for s in setups:
                state = float(t[int(s["entry_index"])])
                agrees = (s["direction"] == "long" and state > 0) or (
                    s["direction"] == "short" and state < 0)
                (kept if agrees else excluded).append(s)
            k_res = crt.run_crt_backtest(bars, cfg_base, setups=kept)
            e_res = crt.run_crt_backtest(bars, cfg_base, setups=excluded)

            inv = crt.run_crt_backtest(bars, cfg_f, setups=mirror(setups_f, "invert"))
            coins = []
            for seed in range(args.coin_seeds):
                rng = np.random.default_rng(100 + seed)
                c = crt.run_crt_backtest(bars, cfg_f, setups=mirror(setups_f, "coin", rng))
                coins.append({"return_pct": c.metrics.get("net_return_pct"),
                              "expectancy_r": c.metrics.get("avg_r_multiple")})

            variants.append({
                **{k: v for k, v in s_f.items() if not k.startswith("_")},
                "trend_filter": filt,
                "base": base_name,
                "removed_by_filter": len(setups) - len(setups_f),
                "kept_pct": round(100.0 * len(setups_f) / len(setups), 1) if setups else None,
                "control_inverted": {
                    "trades": inv.metrics.get("trades"),
                    "return_pct": inv.metrics.get("net_return_pct"),
                    "win_rate": inv.metrics.get("win_rate"),
                    "profit_factor": inv.metrics.get("profit_factor"),
                    "expectancy_r": inv.metrics.get("avg_r_multiple"),
                },
                "control_coin_flip": {
                    "seeds": args.coin_seeds,
                    "return_pct_mean": round(float(np.mean([c["return_pct"] for c in coins])), 2),
                    "return_pct_min": round(float(np.min([c["return_pct"] for c in coins])), 2),
                    "return_pct_max": round(float(np.max([c["return_pct"] for c in coins])), 2),
                    "expectancy_r_mean": round(float(np.mean([c["expectancy_r"] for c in coins])), 4),
                },
                "control_random_subset": subset_return_control(
                    res_base.trades, len(setups_f), base["risk_per_trade"]),
            })
            splits.append({
                "base": base_name,
                "trend_filter": filt,
                "kept": {"setups": len(kept), "trades": k_res.metrics.get("trades"),
                         "return_pct": k_res.metrics.get("net_return_pct"),
                         "win_rate": k_res.metrics.get("win_rate"),
                         "profit_factor": k_res.metrics.get("profit_factor"),
                         "expectancy_r": k_res.metrics.get("avg_r_multiple")},
                "excluded": {"setups": len(excluded), "trades": e_res.metrics.get("trades"),
                             "return_pct": e_res.metrics.get("net_return_pct"),
                             "win_rate": e_res.metrics.get("win_rate"),
                             "profit_factor": e_res.metrics.get("profit_factor"),
                             "expectancy_r": e_res.metrics.get("avg_r_multiple")},
                "_eq_kept": k_res.equity, "_eq_excl": e_res.equity,
            })

    payload = {
        "period": {"first": str(bars["time"].iloc[0]), "last": str(bars["time"].iloc[-1]),
                   "bars": int(len(bars))},
        "costs": {"spread_usd": base["spread_usd"], "slippage_usd": base["slippage_usd"],
                  "commission_per_lot_per_side": base["commission_per_lot_per_side"],
                  "risk_per_trade": base["risk_per_trade"]},
        "trend_definitions": {
            "ema200_daily": "daily close above/below the 200-EMA of daily closes, as of the last completed day; unknown for the first 199 days",
            "prior_week": "direction of the last completed weekly candle (close vs open), weeks start Monday UTC",
            "prior_day": "direction of the last completed daily candle (close vs open)",
        },
        "variants": variants,
        "kept_vs_excluded": [{k: v for k, v in s.items() if not k.startswith("_")}
                             for s in splits],
        "note": ("No parameter is fitted. The trend filter only removes setups; every other "
                 "setting matches reports/crt_backtest.json. A trend value of 0 (unknown) "
                 "counts as disagreement, so the EMA variant loses its first 199 days."),
    }
    os.makedirs("reports", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    for name, tr in filtered_trades.items():
        tr.to_csv(f"reports/crt_trend_{name}_trades.csv", index=False)

    hdr = (f"{'variant':46s} {'trades':>6s} {'ret%':>8s} {'win%':>6s} {'PF':>5s} "
           f"{'maxDD%':>7s} {'R':>7s}")
    print(hdr)
    for v in variants:
        print(f"{v['name']:46s} {v['trades']:6d} {v['return_pct']:8.2f} "
              f"{(v['win_rate'] or 0)*100:6.1f} {(v['profit_factor'] or 0):5.2f} "
              f"{v['max_drawdown_pct']:7.2f} {(v['expectancy_r'] or 0):7.3f}")
    print("\nkept vs excluded (base settings, only the trend filter's split):")
    for s in splits:
        print(f"{s['base']:30s} {s['trend_filter']:13s} "
              f"kept {s['kept']['trades']:4d} R {s['kept']['expectancy_r'] or 0:6.3f} "
              f"ret {s['kept']['return_pct']:8.2f}% | "
              f"excluded {s['excluded']['trades']:4d} R {s['excluded']['expectancy_r'] or 0:6.3f} "
              f"ret {s['excluded']['return_pct']:8.2f}%")
    print("\nmean R per trade with its standard error:")
    for v in variants:
        rs = v.get("r_stats") or {}
        print(f"{v['name']:46s} n {rs.get('n', 0):4d} mean {rs.get('mean_r', 0):7.4f} "
              f"se {rs.get('se_r', 0):6.4f} t {str(rs.get('t_stat')):>6s} "
              f"significant {rs.get('significant_at_5pct')}")
    print("\ncontrols per filtered variant:")
    for v in variants:
        if not v.get("trend_filter"):
            continue
        rs = v["control_random_subset"]
        print(f"{v['name']:46s} inverted {v['control_inverted']['return_pct']:8.2f}% "
              f"coin {v['control_coin_flip']['return_pct_mean']:8.2f}% "
              f"random-subset mean {rs.get('return_pct_mean')}% "
              f"p05..p95 {rs.get('return_pct_p05')}..{rs.get('return_pct_p95')}%")
    for v in variants:
        if v.get("reproduces_prior") is not None:
            print("reproduces prior report:", v["base"], v["reproduces_prior"]["matches"])

    # equity chart: the daily 3rd-candle base next to the trades each filter keeps
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        be = base_equity.get("crt_daily_3rd_mid")
        if be is not None:
            ax.plot(pd.to_datetime(be["time"]), be["equity"], lw=1.0, color="black",
                    label="no filter (698 trades)")
        for s in splits:
            if s["base"] != "crt_daily_3rd_mid":
                continue
            eq = s["_eq_kept"]
            ax.plot(pd.to_datetime(eq["time"]), eq["equity"], lw=0.8,
                    label=f"{s['trend_filter']}: {s['kept']['trades']} trades")
        ax.axhline(5000.0, color="grey", ls="--", lw=0.7)
        ax.set_title("CRT daily 3rd candle: trades kept by each higher-timeframe trend filter")
        ax.set_ylabel("equity (USD)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("reports/crt_trend_equity.png", dpi=130)
        print("wrote reports/crt_trend_equity.png")
    except Exception as exc:  # pragma: no cover
        print("chart skipped:", exc)

    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
