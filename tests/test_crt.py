"""Tests for the CRT engine: ranges, purges, targets, no look-ahead."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import crt  # noqa: E402


WARMUP_DAYS = 20


def bars_from_days(days, warmup=WARMUP_DAYS):
    """days = [(open, high, low, close), ...] -> four M15 bars per day.

    ``warmup`` quiet days are prepended so ATR14 has a value before the
    interesting days start; they stay inside a narrow band so they never purge.
    """
    rows = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    days = [(100.0, 101.0, 99.5, 100.5)] * warmup + list(days)
    for d, (o, h, l, c) in enumerate(days):
        t0 = start + pd.Timedelta(days=d)
        # simple 4-bar day: open, sweep to high, sweep to low, close
        rows.append((t0, o, o + 0.1, o - 0.1, o))
        rows.append((t0 + pd.Timedelta(minutes=15), o, h, o, (h + o) / 2))
        rows.append((t0 + pd.Timedelta(minutes=30), (h + o) / 2, (h + o) / 2, l, l))
        rows.append((t0 + pd.Timedelta(minutes=45), l, c, l, c))
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df["tick_volume"] = 4
    return df


def test_build_htf_daily():
    bars = bars_from_days([(100, 110, 95, 105), (105, 120, 100, 115)], warmup=0)
    htf = crt.build_htf(bars, "D")
    assert len(htf) == 2
    assert htf["high"].iloc[0] == 110 and htf["low"].iloc[0] == 95
    assert htf["open"].iloc[0] == 100 and htf["close"].iloc[0] == 105


def test_setup_detected_after_purge_and_reclaim():
    # day 1 range 95-110; day 2 purges above 110 and closes back inside -> short
    bars = bars_from_days([(100, 110, 95, 105), (105, 115, 104, 108), (108, 109, 96, 97)])
    cfg = crt.CRTConfig(entry_mode="reclaim", htf="D")
    setups = crt.find_setups(bars, cfg)
    shorts = [s for s in setups if s["direction"] == "short"]
    assert shorts, "expected a short setup after the purge of the high"
    s = shorts[0]
    assert s["range_high"] == pytest.approx(110)
    assert s["target"] == pytest.approx((110 + 95) / 2)   # 50% of the range
    assert s["stop"] > 110                                # beyond the purge


def test_no_setup_without_a_purge():
    bars = bars_from_days([(100, 110, 95, 105), (105, 109, 96, 108)])
    setups = crt.find_setups(bars, crt.CRTConfig(entry_mode="reclaim"))
    assert setups == []


def test_conformational_entry_waits_for_the_third_candle():
    bars = bars_from_days([(100, 110, 95, 105), (105, 115, 104, 108), (108, 109, 96, 97)])
    cfg = crt.CRTConfig(entry_mode="next_candle")
    setups = crt.find_setups(bars, cfg)
    assert setups
    s = setups[0]
    third_candle_start = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=WARMUP_DAYS + 2)
    assert pd.Timestamp(s["entry_time"]) >= third_candle_start


def test_backtest_respects_risk_and_records_trades():
    bars = bars_from_days([(100, 110, 95, 105), (105, 115, 104, 108), (108, 109, 90, 92)])
    cfg = crt.CRTConfig(entry_mode="next_candle", initial_balance=100_000,
                        risk_per_trade=0.01, spread_usd=0.0, slippage_usd=0.0,
                        commission_per_lot_per_side=0.0, min_lot=0.01)
    res = crt.run_crt_backtest(bars, cfg)
    assert len(res.trades) >= 1
    t = res.trades.iloc[0]
    assert t["direction"] in ("long", "short")
    assert t["lots"] > 0
    # risk on the trade must not exceed the configured fraction of the balance
    stop_distance = abs(t["entry_price"] - t["stop"])
    risk = stop_distance * cfg.contract_size * t["lots"]
    assert risk <= cfg.initial_balance * cfg.risk_per_trade + 1e-6


def test_setups_do_not_use_future_bars():
    days = [(100, 110, 95, 105), (105, 115, 104, 108), (108, 109, 96, 97),
            (97, 120, 96, 118), (118, 119, 100, 101)]
    full = bars_from_days(days)
    truncated = bars_from_days(days[:3])
    s_full = crt.find_setups(full, crt.CRTConfig(entry_mode="next_candle"))
    s_trunc = crt.find_setups(truncated, crt.CRTConfig(entry_mode="next_candle"))
    # every setup found on the short history must also appear on the long one
    for s in s_trunc:
        assert any(x["entry_time"] == s["entry_time"] and x["direction"] == s["direction"]
                   for x in s_full)


def test_killzone_filters_on_the_purge_time():
    bars = bars_from_days([(100, 110, 95, 105), (105, 115, 104, 108), (108, 109, 96, 97)])
    all_setups = crt.find_setups(bars, crt.CRTConfig(entry_mode="reclaim"))
    assert all_setups
    purge_hour = all_setups[0]["purge_hour"]
    inside = crt.find_setups(bars, crt.CRTConfig(entry_mode="reclaim",
                                                 killzone_utc=(purge_hour, purge_hour + 1)))
    outside = crt.find_setups(bars, crt.CRTConfig(entry_mode="reclaim",
                                                  killzone_utc=((purge_hour + 5) % 24,
                                                                (purge_hour + 6) % 24)))
    assert len(inside) >= 1
    assert len(outside) == 0
