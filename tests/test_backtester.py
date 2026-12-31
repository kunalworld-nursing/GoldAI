"""Tests for the backtester: sizing, SL/TP, costs, gaps, no look-ahead."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import backtester as bt  # noqa: E402
from src import metrics as mt  # noqa: E402


def make_bars(rows, start="2024-01-02 00:00:00"):
    """rows = [(open, high, low, close), ...] as bid prices."""
    return pd.DataFrame(
        {
            "time": pd.date_range(start, periods=len(rows), freq="15min", tz="UTC"),
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "tick_volume": 15,
        }
    )


def make_signals(bars, preds, proba=0.9, atr=10.0):
    return pd.DataFrame(
        {
            "time": bars["time"],
            "pred": preds,
            "proba": proba,
            "atr": atr,
        }
    )


def cfg(**kw):
    base = dict(
        initial_balance=100_000.0,   # large enough that lot sizing never binds
        risk_per_trade=0.01,
        spread_usd=0.0,
        slippage_usd=0.0,
        commission_per_lot_per_side=0.0,
        sl_atr=2.0,
        tp_atr=3.0,
        probability_threshold=0.0,
    )
    base.update(kw)
    return bt.BacktestConfig(**base)


# ------------------------------------------------------------------ sizing
def test_position_size_respects_risk():
    bars = make_bars([(2000, 2001, 1999, 2000)] * 3 + [(2000, 2005, 1999, 2004)])
    signals = make_signals(bars, [2, 1, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg(risk_per_trade=0.01, initial_balance=100_000))
    # risk 1,000 USD, stop 2*10 = 20 USD/oz, contract 100 oz -> 0.5 lots
    assert result.trades["lots"].iloc[0] == pytest.approx(0.5)


def test_lot_below_minimum_is_skipped_not_rounded_up():
    bars = make_bars([(2000, 2001, 1999, 2000)] * 3 + [(2000, 2005, 1999, 2004)])
    signals = make_signals(bars, [2, 1, 1, 1], atr=20.0)
    result = bt.run_backtest(bars, signals, cfg(initial_balance=5000, risk_per_trade=0.0025))
    assert result.trades.empty
    assert result.entries_skipped["lot_too_small"] >= 1


# ---------------------------------------------------------------- SL and TP
def test_stop_and_target_distances_and_pnl():
    bars = make_bars([
        (2000, 2001, 1999, 2000),      # signal bar
        (2000, 2002, 1999, 2001),      # entry at open 2000
        (2001, 2031, 2000, 2030),      # runs to target 2000+30
    ])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    t = result.trades.iloc[0]
    assert t["sl"] == pytest.approx(1980.0)
    assert t["tp"] == pytest.approx(2030.0)
    assert t["exit_reason"] == "target"
    assert t["exit_price"] == pytest.approx(2030.0)
    assert t["pnl"] == pytest.approx((2030 - 2000) * 100 * t["lots"])


def test_same_bar_stop_and_target_takes_the_stop():
    bars = make_bars([
        (2000, 2001, 1999, 2000),
        (2000, 2002, 1999, 2001),
        (2001, 2040, 1970, 2000),      # touches both target (2030) and stop (1980)
    ])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    t = result.trades.iloc[0]
    assert t["exit_reason"] == "stop_same_bar"
    assert t["exit_price"] == pytest.approx(1980.0)
    assert t["pnl"] < 0


def test_gap_through_stop_fills_at_the_open():
    bars = make_bars([
        (2000, 2001, 1999, 2000),
        (2000, 2002, 1999, 2001),
        (1950, 1955, 1940, 1945),      # opens below the 1980 stop
    ])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    t = result.trades.iloc[0]
    assert t["exit_reason"] == "gap_stop"
    assert t["exit_price"] == pytest.approx(1950.0)


def test_short_direction_is_mirrored():
    bars = make_bars([
        (2000, 2001, 1999, 2000),
        (2000, 2002, 1999, 1999),
        (1999, 2000, 1960, 1965),      # target 1970 for a short
    ])
    signals = make_signals(bars, [0, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    t = result.trades.iloc[0]
    assert t["direction"] == "short"
    assert t["sl"] == pytest.approx(2020.0)
    assert t["tp"] == pytest.approx(1970.0)
    assert t["exit_reason"] == "target"
    assert t["pnl"] > 0


# ------------------------------------------------------------------- costs
def test_spread_and_slippage_work_against_the_trader():
    bars = make_bars([
        (2000, 2001, 1999, 2000),
        (2000, 2002, 1999, 2001),
        (2001, 2031, 2000, 2030),
    ])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg(spread_usd=0.5, slippage_usd=0.1,
                                                commission_per_lot_per_side=3.5))
    t = result.trades.iloc[0]
    assert t["entry_price"] == pytest.approx(2000.6)          # open + spread + slippage
    assert t["tp"] == pytest.approx(2030.6)                   # 3 ATR above the fill
    assert t["exit_price"] == pytest.approx(2030.5)           # target level - slippage
    assert t["commission"] == pytest.approx(3.5 * 2 * t["lots"])
    assert t["costs"] > 0


def test_commission_is_charged_per_lot_per_side():
    bars = make_bars([(2000, 2001, 1999, 2000), (2000, 2002, 1999, 2001), (2001, 2031, 2000, 2030)])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg(commission_per_lot_per_side=7.0))
    t = result.trades.iloc[0]
    assert t["commission"] == pytest.approx(14.0 * t["lots"])


# ------------------------------------------------------------ look-ahead
def test_signal_fills_on_the_next_bar_only():
    bars = make_bars([
        (2000, 2001, 1999, 2000),      # signal produced here
        (2010, 2011, 2009, 2010),      # fill must be at this open
        (2010, 2011, 2009, 2010),
    ])
    signals = make_signals(bars, [2, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    t = result.trades.iloc[0]
    assert pd.Timestamp(t["entry_time"]) == bars["time"].iloc[1]
    assert t["entry_price"] == pytest.approx(2010.0)


def test_no_overlapping_positions():
    rows = [(2000, 2002, 1998, 2001)] * 40
    bars = make_bars(rows)
    signals = make_signals(bars, [2] * 40, atr=10.0)
    result = bt.run_backtest(bars, signals, cfg())
    trades = result.trades
    if len(trades) > 1:
        for i in range(1, len(trades)):
            assert pd.Timestamp(trades["entry_time"].iloc[i]) >= pd.Timestamp(trades["exit_time"].iloc[i - 1])


def test_threshold_filters_weak_signals():
    bars = make_bars([(2000, 2001, 1999, 2000), (2000, 2002, 1999, 2001), (2001, 2031, 2000, 2030)])
    signals = bt.make_signals(
        pd.DataFrame({"time": bars["time"]}),
        pd.DataFrame({"SELL": [0.2, 0.2, 0.2], "HOLD": [0.45, 0.45, 0.45], "BUY": [0.35, 0.35, 0.35]}),
        pd.Series([10.0, 10.0, 10.0]),
        threshold=0.60,
    )
    assert (signals["pred"] == 1).all()


def test_session_filter_blocks_entries():
    bars = make_bars([(2000, 2001, 1999, 2000)] * 3 + [(2000, 2031, 1999, 2030)],
                     start="2024-01-02 23:00:00")
    signals = make_signals(bars, [2, 1, 1, 1], atr=10.0)
    result = bt.run_backtest(bars, signals, cfg(session_start_hour_utc=0, session_end_hour_utc=22))
    assert result.trades.empty
    assert result.entries_skipped["outside_session"] >= 1


# ----------------------------------------------------------------- metrics
def test_metrics_from_a_known_equity_curve():
    equity = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC"),
            "equity": [5000.0, 5100.0, 5050.0, 5200.0],
        }
    )
    trades = pd.DataFrame(
        {
            "pnl": [100.0, -50.0, 150.0],
            "direction": ["long", "short", "long"],
            "bars_held": [4, 2, 6],
            "r_multiple": [2.0, -1.0, 3.0],
            "costs": [1.0, 1.0, 1.0],
            "exit_reason": ["target", "stop", "target"],
        }
    )
    m = mt.compute_metrics(equity, trades, 5000.0)
    assert m["net_profit"] == pytest.approx(200.0)
    assert m["win_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["profit_factor"] == pytest.approx(250 / 50, abs=1e-3)
    assert m["max_drawdown_pct"] < 0
    assert m["long_trades"] == 2 and m["short_trades"] == 1
    assert m["max_consecutive_losses"] == 1
