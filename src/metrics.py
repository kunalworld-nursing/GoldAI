"""Performance metrics for GoldAI backtests (master prompt section 8).

Every metric is computed from the equity curve and the trade list produced by
``backtester.run_backtest``.  Nothing here estimates, smooths or annualises
optimistically: Sharpe and Sortino use the bar-level equity returns actually
realised, and are reported with the annualisation factor stated alongside.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# 96 M15 bars per 24h day, but gold trades roughly 5 days a week, so a year of
# M15 bars is about 96 * 5 * 52 = 24,960.  The factor is stated in the output.
BARS_PER_YEAR = 24_960


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0


def compute_metrics(
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_balance: float,
    bar_minutes: int = 15,
) -> Dict:
    """Summary statistics for one backtest run."""
    if equity.empty:
        return {"trades": 0, "net_profit": 0.0, "note": "no equity curve"}

    eq = equity["equity"].astype(float)
    final = float(eq.iloc[-1])
    net = final - initial_balance
    ret = net / initial_balance if initial_balance else 0.0
    dd = drawdown_series(eq)
    max_dd = float(dd.min())

    bar_ret = eq.pct_change().dropna()
    bars_per_year = BARS_PER_YEAR * 15 / bar_minutes
    sharpe = sortino = None
    if len(bar_ret) > 1 and bar_ret.std(ddof=1) > 0:
        sharpe = float(bar_ret.mean() / bar_ret.std(ddof=1) * np.sqrt(bars_per_year))
        downside = bar_ret[bar_ret < 0]
        if len(downside) > 1 and downside.std(ddof=1) > 0:
            sortino = float(bar_ret.mean() / downside.std(ddof=1) * np.sqrt(bars_per_year))

    out: Dict = {
        "initial_balance": round(float(initial_balance), 2),
        "final_balance": round(final, 2),
        "net_profit": round(net, 2),
        "net_return_pct": round(ret * 100, 3),
        "bars": int(len(eq)),
        "bars_per_year_factor": int(bars_per_year),
        "sharpe": None if sharpe is None else round(sharpe, 3),
        "sortino": None if sortino is None else round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100, 3),
        "max_drawdown_abs": round(float((eq.cummax() - eq).max()), 2),
        "trades": int(len(trades)),
    }

    if trades.empty:
        out.update(
            {
                "win_rate": None, "profit_factor": None, "avg_win": None, "avg_loss": None,
                "expectancy_per_trade": None, "avg_bars_held": None,
                "long_trades": 0, "short_trades": 0, "long_pnl": 0.0, "short_pnl": 0.0,
                "max_consecutive_losses": 0, "total_costs": 0.0,
                "long_win_rate": None, "short_win_rate": None,
            }
        )
        return out

    pnl = trades["pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())

    out.update(
        {
            "win_rate": round(float(len(wins) / len(pnl)), 4),
            "profit_factor": None if gross_loss == 0 else round(gross_profit / gross_loss, 3),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "expectancy_per_trade": round(float(pnl.mean()), 2),
            "avg_bars_held": round(float(trades["bars_held"].mean()), 1) if "bars_held" in trades else None,
            "long_trades": int((trades["direction"] == "long").sum()),
            "short_trades": int((trades["direction"] == "short").sum()),
            "long_pnl": round(float(pnl[trades["direction"] == "long"].sum()), 2),
            "short_pnl": round(float(pnl[trades["direction"] == "short"].sum()), 2),
            "long_win_rate": _win_rate(pnl[trades["direction"] == "long"]),
            "short_win_rate": _win_rate(pnl[trades["direction"] == "short"]),
            "max_consecutive_losses": _max_consecutive_losses(pnl),
            "total_costs": round(float(trades.get("costs", pd.Series(dtype=float)).sum()), 2),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3) if "r_multiple" in trades else None,
            "exit_reasons": trades["exit_reason"].value_counts().to_dict() if "exit_reason" in trades else {},
        }
    )
    return out


def _win_rate(pnl: pd.Series) -> Optional[float]:
    if len(pnl) == 0:
        return None
    return round(float((pnl > 0).mean()), 4)


def _max_consecutive_losses(pnl: pd.Series) -> int:
    worst = run = 0
    for value in pnl:
        if value < 0:
            run += 1
            worst = max(worst, run)
        else:
            run = 0
    return int(worst)


def monthly_performance(equity: pd.DataFrame) -> pd.DataFrame:
    """Month-end equity and monthly return."""
    eq = equity.copy()
    eq["time"] = pd.to_datetime(eq["time"], utc=True)
    monthly = eq.set_index("time")["equity"].resample("ME").last()
    out = pd.DataFrame({"equity": monthly})
    out["return_pct"] = monthly.pct_change().fillna(monthly.iloc[0] / monthly.iloc[0] - 1).round(4) * 100
    return out.reset_index()
