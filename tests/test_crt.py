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


# --- higher-timeframe trend filter -------------------------------------------

def random_bars(days=60, seed=3):
    """Random daily candles expanded to four M15 bars each, for filter tests."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    price = 100.0
    for d in range(days):
        o = price
        c = o + rng.normal(0, 1.0)
        h = max(o, c) + abs(rng.normal(0, 0.6))
        l = min(o, c) - abs(rng.normal(0, 0.6))
        t0 = start + pd.Timedelta(days=d)
        rows.append((t0, o, o + 0.1, o - 0.1, o))
        rows.append((t0 + pd.Timedelta(minutes=15), o, h, o, (h + o) / 2))
        rows.append((t0 + pd.Timedelta(minutes=30), (h + o) / 2, (h + o) / 2, l, l))
        rows.append((t0 + pd.Timedelta(minutes=45), l, c, l, c))
        price = c
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df["tick_volume"] = 4
    return df


def test_trend_state_prior_day_is_the_last_completed_candle():
    # day 1 bullish (100 -> 105), day 2 bearish, day 3 unknown inside itself
    bars = bars_from_days([(100, 106, 99, 105), (105, 106, 99, 100), (100, 101, 99, 100.5)],
                          warmup=0)
    state = crt.trend_state(bars, "prior_day")
    assert len(state) == len(bars)
    assert (state[0:4] == 0).all(), "no completed day before day 1"
    assert (state[4:8] == 1).all(), "day 1 closed up, so day 2 is an up-trend"
    assert (state[8:12] == -1).all(), "day 2 closed down, so day 3 is a down-trend"


def test_trend_state_has_no_lookahead():
    """Changing a day's own close must not change the trend inside that day."""
    days = [(100, 110, 95, 105), (105, 112, 100, 108), (108, 111, 100, 104)]
    a = bars_from_days(days, warmup=0)
    b = bars_from_days(days[:-1] + [(108, 111, 100, 101.0)], warmup=0)  # same bars, weaker close
    for kind in ("prior_day", "prior_week", "ema200_daily"):
        sa, sb = crt.trend_state(a, kind), crt.trend_state(b, kind)
        assert (sa[:8] == sb[:8]).all(), f"{kind} changed its past when a later close moved"


def test_trend_state_ema_is_unknown_during_warmup():
    bars = random_bars(days=12)
    state = crt.trend_state(bars, "ema200_daily", ema_len=200)
    assert (state == 0).all(), "an EMA of 200 days cannot know anything after 12 days"
    state = crt.trend_state(bars, "ema200_daily", ema_len=5)
    assert (state[-4:] != 0).any(), "with a short EMA the state must be defined by the end"


def test_trend_filter_only_keeps_agreeing_setups():
    bars = random_bars(days=60, seed=5)
    plain = crt.CRTConfig(name="plain", htf="D", entry_mode="next_candle", target="mid")
    base = crt.find_setups(bars, plain)
    assert base, "the random series should produce setups"
    for kind in ("prior_day", "prior_week", "ema200_daily"):
        cfg = crt.CRTConfig(name="f", htf="D", entry_mode="next_candle", target="mid",
                            trend_filter=kind)
        kept = crt.find_setups(bars, cfg)
        keys_base = {(s["direction"], s["entry_index"]) for s in base}
        keys_kept = {(s["direction"], s["entry_index"]) for s in kept}
        assert keys_kept <= keys_base, f"{kind} invented a setup"
        trend = crt.trend_state(bars, kind)
        for s in kept:
            t = float(trend[s["entry_index"]])
            assert (s["direction"] == "long" and t > 0) or (s["direction"] == "short" and t < 0)
    # the filter has to bite somewhere, otherwise this test proves nothing
    assert len(kept) < len(base)


# --- session windows and H1 structure ---------------------------------------

def test_in_session_reads_entry_or_purge_hour():
    s = {"entry_hour": 13, "purge_hour": 8}
    assert crt.in_session(s, ((7, 10), (12, 15)), "entry")
    assert crt.in_session(s, ((7, 10),), "purge")
    assert not crt.in_session(s, ((7, 10),), "entry")
    assert crt.in_session(s, None, "entry"), "no windows means no filter"


def bars_from_hours(hours, bar_minutes=15):
    """hours = [(open, high, low, close), ...] -> that many hourly candles of bars."""
    rows = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    per = 60 // bar_minutes
    for h, (o, hi, lo, c) in enumerate(hours):
        t0 = start + pd.Timedelta(hours=h)
        rows.append((t0, o, o + 0.05, o - 0.05, o))
        rows.append((t0 + pd.Timedelta(minutes=bar_minutes), o, hi, o, (hi + o) / 2))
        rows.append((t0 + pd.Timedelta(minutes=2 * bar_minutes), (hi + o) / 2, (hi + o) / 2,
                     lo, lo))
        for k in range(3, per):
            rows.append((t0 + pd.Timedelta(minutes=k * bar_minutes), lo, lo + 0.05, lo,
                         c if k == per - 1 else lo))
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df["tick_volume"] = 4
    return df


def random_bars_full_day(days=40, seed=9, bar_minutes=15):
    """Random 24-hour days of bars, so every session window has data."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    price = 100.0
    per = 60 // bar_minutes
    for d in range(days):
        for h in range(24):
            for k in range(per):
                t = start + pd.Timedelta(days=d, hours=h, minutes=k * bar_minutes)
                o = price
                c = o + rng.normal(0, 0.15)
                hi = max(o, c) + abs(rng.normal(0, 0.08))
                lo = min(o, c) - abs(rng.normal(0, 0.08))
                rows.append((t, o, hi, lo, c))
                price = c
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df["tick_volume"] = 4
    return df


def test_h1_structure_is_higher_highs_and_lows():
    rising = [(100, 101, 99.5, 100.5), (100.5, 102, 100, 101.5), (101.5, 103, 101, 102.5)]
    falling = [(103, 103.5, 102, 102.5), (102.5, 102.5, 101, 101.5),
               (101.5, 101, 100, 100.5), (100.5, 100.5, 99, 99.5)]
    bars = bars_from_hours(rising + falling)
    state = crt.h1_structure_state(bars, lookback=3)
    assert len(state) == len(bars) == 28
    assert state[12:16].mean() > 0, "three rising H1 candles must read bullish"
    assert state[24:28].mean() < 0, "three falling H1 candles must read bearish"
    assert (state[0:8] == 0).all(), "fewer than three completed candles is unknown"


def test_h1_structure_uses_completed_candles_only():
    rising = [(100, 101, 99.5, 100.5), (100.5, 102, 100, 101.5), (101.5, 103, 101, 102.5)]
    a = bars_from_hours(rising + [(102.5, 104, 102, 103.5)])
    b = bars_from_hours(rising + [(102.5, 104, 102, 101.0)])   # same bars, weaker close
    sa, sb = crt.h1_structure_state(a, 3), crt.h1_structure_state(b, 3)
    assert (sa[:16] == sb[:16]).all(), "a later close must not change earlier structure"


def test_structure_and_session_filters_bite_in_find_setups():
    bars = random_bars_full_day(days=40, seed=9)
    plain = crt.CRTConfig(name="p", htf="4H", entry_mode="next_candle", target="mid",
                          max_bars_in_trade=48)
    base = crt.find_setups(bars, plain)
    assert base
    sess = crt.CRTConfig(name="s", htf="4H", entry_mode="next_candle", target="mid",
                         max_bars_in_trade=48, sessions_utc=((7, 10), (12, 15)))
    kept = crt.find_setups(bars, sess)
    assert 0 < len(kept) < len(base)
    assert all(7 <= s["entry_hour"] < 10 or 12 <= s["entry_hour"] < 15 for s in kept)
    both = crt.CRTConfig(name="b", htf="4H", entry_mode="next_candle", target="mid",
                         max_bars_in_trade=48, sessions_utc=((7, 10), (12, 15)),
                         h1_structure=True, h1_lookback=3)
    kept2 = crt.find_setups(bars, both)
    assert len(kept2) < len(kept), "the structure filter must remove setups too"
    st = crt.h1_structure_state(bars, 3)
    assert all(crt.agrees(s, st) for s in kept2)


# --- displacement daily bias -------------------------------------------------

@pytest.mark.parametrize("day2_close,expected", [
    (111.0, 1.0),    # above the previous candle's high (110) -> bullish
    (110.0, 0.0),    # exactly at the high is not above it -> no trade
    (105.0, 0.0),    # inside the range -> no trade
    (95.0, 0.0),     # exactly at the low is not below it -> no trade
    (94.0, -1.0),    # below the low -> bearish
])
def test_displacement_bias_uses_the_candle_before_the_last(day2_close, expected):
    # day 1 range 95-110, day 2 closes somewhere relative to it
    bars = bars_from_days([(100, 110, 95, 105), (105, 115, 94, day2_close),
                           (100, 101, 99, 100.5)], warmup=0)
    state = crt.trend_state(bars, "displacement_daily")
    assert state[0:4].mean() == 0, "no completed day before day 1"
    assert state[4:8].mean() == 0, "day 2's state needs day 1, which is fine, but must not " \
                                   "use day 2's own close"
    assert state[8:12].mean() == expected, f"day 3 should read {expected}"


def test_displacement_bias_blocks_both_directions_when_inside():
    bars = bars_from_days([(100, 110, 95, 105), (105, 109, 96, 105.5),
                           (105, 108, 97, 100), (100, 102, 98, 99)], warmup=0)
    state = crt.trend_state(bars, "displacement_daily")
    assert (state[8:12] == 0).all(), "an inside close must block the day"
    cfg = crt.CRTConfig(name="d", htf="4H", entry_mode="next_candle", target="mid",
                        max_bars_in_trade=48, trend_filter="displacement_daily")
    setups = crt.find_setups(bars, cfg)
    assert all(state[s["entry_index"]] != 0 for s in setups)


# --- trades still open when the data ends ------------------------------------

def test_open_position_is_closed_at_the_end_not_dropped():
    # day 2 purges above day 1's high and closes back inside -> short at day 3 open,
    # then the market drifts between the stop and the target to the end of the data
    bars = bars_from_days([(100, 110, 95, 105), (105, 112, 104, 107),
                           (107, 108, 104, 105), (105, 106, 103, 104)])
    cfg = crt.CRTConfig(name="nl", htf="D", entry_mode="next_candle", target="mid",
                        max_bars_in_trade=None)
    res = crt.run_crt_backtest(bars, cfg)
    assert len(res.trades) == 1, "the open trade must be recorded, not dropped"
    t = res.trades.iloc[0]
    assert t["exit_reason"] == "open_at_end"
    assert str(t["exit_time"]) == str(bars["time"].iloc[-1])
    assert t["bars_held"] == len(bars) - 1 - int(crt.find_setups(bars, cfg)[0]["entry_index"])
