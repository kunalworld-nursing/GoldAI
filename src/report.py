"""Full performance report for a GoldAI backtest (master prompt section 8).

``build_report`` takes an equity curve and a trade list and writes everything
a reviewer needs into one folder: a metrics JSON, monthly and daily CSVs, the
trade history, three charts and a readable markdown summary.  Every figure is
computed from the run that was passed in - nothing is estimated or filled.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import metrics as mt


def _daily_table(equity: pd.DataFrame, initial_balance: float) -> pd.DataFrame:
    eq = equity.copy()
    eq["time"] = pd.to_datetime(eq["time"], utc=True)
    daily = eq.set_index("time")["equity"].resample("D").last().dropna()
    out = pd.DataFrame({"equity": daily})
    out["pnl"] = daily.diff().fillna(daily.iloc[0] - initial_balance)
    out["return_pct"] = (out["pnl"] / daily.shift(1).fillna(initial_balance) * 100).round(4)
    out["peak"] = daily.cummax()
    out["drawdown_pct"] = ((daily / out["peak"] - 1) * 100).round(4)
    return out.reset_index().rename(columns={"time": "date"})


def _monthly_table(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d["month"] = d["date"].dt.strftime("%Y-%m")
    grouped = d.groupby("month").agg(
        start_equity=("equity", "first"),
        end_equity=("equity", "last"),
        worst_drawdown_pct=("drawdown_pct", "min"),
        trading_days=("equity", "size"),
    )
    grouped["pnl"] = (grouped["end_equity"] - grouped["start_equity"]).round(2)
    grouped["return_pct"] = (
        (grouped["end_equity"] / grouped["start_equity"] - 1) * 100
    ).round(3)
    return grouped.reset_index()


def _trade_stats(trades: pd.DataFrame) -> Dict:
    if trades.empty:
        return {"total_trades": 0}
    pnl = trades["pnl"].astype(float)
    r = trades["r_multiple"].astype(float) if "r_multiple" in trades else pd.Series(dtype=float)
    return {
        "total_trades": int(len(trades)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": round(float((pnl > 0).mean()), 4),
        "profit_factor": None if (pnl < 0).sum() == 0 else round(float(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum()), 3),
        "avg_win": round(float(pnl[pnl > 0].mean()), 2) if (pnl > 0).any() else 0.0,
        "avg_loss": round(float(pnl[pnl < 0].mean()), 2) if (pnl < 0).any() else 0.0,
        "largest_win": round(float(pnl.max()), 2),
        "largest_loss": round(float(pnl.min()), 2),
        "expectancy": round(float(pnl.mean()), 2),
        "avg_r_multiple": None if r.empty else round(float(r.mean()), 3),
        "avg_bars_held": round(float(trades["bars_held"].mean()), 1) if "bars_held" in trades else None,
        "avg_hours_held": round(float(trades["bars_held"].mean()) * 0.25, 2) if "bars_held" in trades else None,
        "long_trades": int((trades["direction"] == "long").sum()),
        "short_trades": int((trades["direction"] == "short").sum()),
        "long_pnl": round(float(pnl[trades["direction"] == "long"].sum()), 2),
        "short_pnl": round(float(pnl[trades["direction"] == "short"].sum()), 2),
        "long_win_rate": round(float((pnl[trades["direction"] == "long"] > 0).mean()), 4) if (trades["direction"] == "long").any() else None,
        "short_win_rate": round(float((pnl[trades["direction"] == "short"] > 0).mean()), 4) if (trades["direction"] == "short").any() else None,
        "exit_reasons": trades["exit_reason"].value_counts().to_dict() if "exit_reason" in trades else {},
        "total_costs": round(float(trades.get("costs", pd.Series(dtype=float)).sum()), 2),
        "total_commission": round(float(trades.get("commission", pd.Series(dtype=float)).sum()), 2),
        "total_swap": round(float(trades.get("swap", pd.Series(dtype=float)).sum()), 2),
    }


def _charts(equity: pd.DataFrame, daily: pd.DataFrame, monthly: pd.DataFrame,
            trades: pd.DataFrame, out_dir: str) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    eq = equity.copy()
    eq["time"] = pd.to_datetime(eq["time"], utc=True)

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(eq["time"], eq["equity"], lw=0.9)
    ax[0].set_title("Equity curve")
    ax[0].set_ylabel("equity (USD)")
    dd = eq["equity"] / eq["equity"].cummax() - 1
    ax[1].fill_between(eq["time"], dd * 100, 0, color="red", alpha=0.4)
    ax[1].set_title("Drawdown")
    ax[1].set_ylabel("%")
    plt.tight_layout()
    path = os.path.join(out_dir, "equity_and_drawdown.png")
    plt.savefig(path, dpi=110)
    plt.close(fig)
    written.append(path)

    if len(monthly):
        fig, ax = plt.subplots(figsize=(12, 4))
        colours = ["green" if v >= 0 else "red" for v in monthly["return_pct"]]
        ax.bar(monthly["month"], monthly["return_pct"], color=colours)
        ax.set_title("Monthly return (%)")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        plt.tight_layout()
        path = os.path.join(out_dir, "monthly_returns.png")
        plt.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)

    if len(trades):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].hist(trades["pnl"].astype(float), bins=60, color="steelblue")
        ax[0].set_title("Trade PnL distribution (USD)")
        if "r_multiple" in trades:
            ax[1].hist(trades["r_multiple"].astype(float).clip(-3, 3), bins=60, color="darkorange")
            ax[1].set_title("R multiples (clipped at +/-3)")
        plt.tight_layout()
        path = os.path.join(out_dir, "trade_distribution.png")
        plt.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)
    return written


def build_report(
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_balance: float,
    out_dir: str = "reports/stage7",
    risk_summary: Optional[Dict] = None,
    bar_minutes: int = 15,
    title: str = "GoldAI performance report",
) -> Dict:
    """Write the whole report folder and return its metrics dictionary."""
    os.makedirs(out_dir, exist_ok=True)
    equity = equity.copy()
    trades = trades.copy() if trades is not None else pd.DataFrame()

    base = mt.compute_metrics(equity, trades, initial_balance, bar_minutes)
    daily = _daily_table(equity, initial_balance)
    monthly = _monthly_table(daily)
    trade_stats = _trade_stats(trades)

    net = base.get("net_profit", 0.0)
    max_dd = base.get("max_drawdown_pct") or 0.0
    calmar = round(net / initial_balance * 100 / abs(max_dd), 3) if max_dd else None

    summary = {
        "title": title,
        "account": {
            "initial_balance": round(float(initial_balance), 2),
            "final_balance": base.get("final_balance"),
            "net_profit": net,
            "net_return_pct": base.get("net_return_pct"),
        },
        "risk_adjusted": {
            "sharpe": base.get("sharpe"),
            "sortino": base.get("sortino"),
            "calmar": calmar,
            "max_drawdown_pct": base.get("max_drawdown_pct"),
            "max_drawdown_abs": base.get("max_drawdown_abs"),
            "annualisation_factor": base.get("bars_per_year_factor"),
        },
        "trades": trade_stats,
        "risk_rules": risk_summary,
        "coverage": {
            "bars": base.get("bars"),
            "first_bar": str(equity["time"].iloc[0]) if len(equity) else None,
            "last_bar": str(equity["time"].iloc[-1]) if len(equity) else None,
            "months": int(len(monthly)),
        },
    }

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
        fh.write("\n")
    equity.to_csv(os.path.join(out_dir, "equity_curve.csv"), index=False)
    daily.to_csv(os.path.join(out_dir, "daily.csv"), index=False)
    monthly.to_csv(os.path.join(out_dir, "monthly.csv"), index=False)
    if len(trades):
        trades.to_csv(os.path.join(out_dir, "trades.csv"), index=False)

    charts = _charts(equity, daily, monthly, trades, out_dir)
    summary["files"] = {
        "metrics": os.path.join(out_dir, "metrics.json"),
        "equity_curve": os.path.join(out_dir, "equity_curve.csv"),
        "daily": os.path.join(out_dir, "daily.csv"),
        "monthly": os.path.join(out_dir, "monthly.csv"),
        "trades": os.path.join(out_dir, "trades.csv") if len(trades) else None,
        "charts": charts,
    }

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(_markdown(summary, monthly))
    return summary


def _markdown(summary: Dict, monthly: pd.DataFrame) -> str:
    a, r, t = summary["account"], summary["risk_adjusted"], summary["trades"]
    lines = [
        f"# {summary['title']}",
        "",
        f"Run: {summary['coverage']['first_bar']} to {summary['coverage']['last_bar']} "
        f"({summary['coverage']['bars']:,} bars, {summary['coverage']['months']} months)",
        "",
        "## Account",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| initial balance | {a['initial_balance']:,.2f} |",
        f"| final balance | {a['final_balance']:,.2f} |",
        f"| net profit | {a['net_profit']:,.2f} |",
        f"| net return | {a['net_return_pct']:.2f}% |",
        "",
        "## Risk",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| max drawdown | {r['max_drawdown_pct']:.2f}% ({r['max_drawdown_abs']:,.2f} USD) |",
        f"| Sharpe (annualised, factor {r['annualisation_factor']}) | {r['sharpe']} |",
        f"| Sortino | {r['sortino']} |",
        f"| Calmar (return / max DD) | {r['calmar']} |",
        "",
        "## Trades",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for key in ("total_trades", "win_rate", "profit_factor", "avg_win", "avg_loss",
                "expectancy", "avg_r_multiple", "avg_hours_held", "long_trades",
                "long_pnl", "long_win_rate", "short_trades", "short_pnl",
                "short_win_rate", "total_costs", "total_commission"):
        if key in t:
            lines.append(f"| {key} | {t[key]} |")
    if "exit_reasons" in t:
        lines += ["", "Exit reasons: " + ", ".join(f"{k} {v}" for k, v in t["exit_reasons"].items())]
    if summary.get("risk_rules"):
        rr = summary["risk_rules"]
        lines += [
            "",
            "## Prop-firm risk simulation",
            "",
            f"* trading days: {rr.get('trading_days')}",
            f"* days locked: {rr.get('days_locked')} (first {rr.get('first_locked_day')})",
            f"* worst daily loss: {rr.get('worst_daily_loss_pct')}%",
            f"* worst overall drawdown: {rr.get('worst_overall_dd_pct')}%",
            f"* overall breach: {rr.get('overall_breach')}",
            f"* final equity under the rules: {rr.get('final_equity')}",
        ]
    if len(monthly):
        lines += ["", "## Monthly", "", "| month | return % | worst DD % | trading days |",
                  "| --- | --- | --- | --- |"]
        for _, row in monthly.iterrows():
            lines.append(f"| {row['month']} | {row['return_pct']:.2f} | "
                         f"{row['worst_drawdown_pct']:.2f} | {int(row['trading_days'])} |")
    lines += ["", "Every number above is computed from the run that produced this report. "
                  "Past performance on historical data is not a promise of future results.", ""]
    return "\n".join(lines)
