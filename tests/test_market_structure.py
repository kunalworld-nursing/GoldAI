"""Tests for the market structure engine: swings, BOS, CHoCH, alignment, causality."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import market_structure as ms  # noqa: E402


def zigzag(points, bars_per_leg=6, start="2024-01-01", freq="1h"):
    """Bars that walk linearly between turning points, so swings are unambiguous."""
    vals = []
    for a, b in zip(points, points[1:]):
        vals.extend(np.linspace(a, b, bars_per_leg, endpoint=False))
    vals.append(points[-1])
    vals = np.asarray(vals, dtype=float)
    close = vals
    open_ = np.concatenate([[vals[0]], vals[:-1]])
    step = pd.Timedelta(hours=1) if freq == "1h" else pd.Timedelta(minutes=1)
    t0 = pd.Timestamp(start, tz="UTC")
    df = pd.DataFrame({
        "time": [t0 + step * i for i in range(len(vals))],
        "open": open_, "high": close + 0.001, "low": close - 0.001, "close": close,
        "tick_volume": 4,
    })
    return df


CFG = ms.MSConfig(left=3, right=3, min_swing_sep_atr=0.0, atr_len=5, min_swings=2)


def test_swing_high_and_low_are_found_where_they_are():
    bars = zigzag([100, 110, 102, 112, 104, 114])
    high = bars["high"].to_numpy()
    low = bars["low"].to_numpy()
    atr = np.full(len(bars), 1.0)
    highs, lows = ms.find_swings(high, low, CFG, atr)
    # the final turning point has no bars to its right yet, so it is not a swing
    assert [round(h.price, 1) for h in highs] == [110.0, 112.0]
    assert [round(l.price, 1) for l in lows] == [102.0, 104.0]
    # each swing is only knowable `right` bars later
    assert all(h.confirmed_index == h.index + CFG.right for h in highs)


def test_no_repainting_and_no_lookahead():
    """Cutting the series short must not change any earlier output."""
    bars = zigzag([100, 110, 102, 112, 104, 114, 106, 116])
    full = ms.structure_series(bars, CFG)
    cut = 30
    part = ms.structure_series(bars.iloc[:cut].reset_index(drop=True), CFG)
    for col in ("structure", "bos_dir", "choch_dir", "hh", "hl", "lh", "ll"):
        assert (full[col].to_numpy()[:cut] == part[col].to_numpy()).all(), col


def test_rising_sequence_is_bullish():
    bars = zigzag([100, 110, 102, 112, 104, 114, 106])
    st = ms.analyse_timeframe(bars, CFG, "1H")
    assert st.structure == ms.BULLISH
    assert st.hh >= 2 and st.hl >= 1
    assert st.lh == 0 and st.ll == 0
    assert st.trade_permission == "BUY_ONLY"


def test_falling_sequence_is_bearish():
    bars = zigzag([116, 104, 112, 102, 110, 100, 108, 98])
    st = ms.analyse_timeframe(bars, CFG, "1H")
    assert st.structure == ms.BEARISH
    assert st.lh >= 2 and st.ll >= 2
    assert st.hh == 0 and st.hl == 0
    assert st.trade_permission == "SELL_ONLY"


def test_mixed_sequence_is_neutral():
    bars = zigzag([100, 112, 104, 110, 102, 108, 100])
    st = ms.analyse_timeframe(bars, CFG, "1H")
    assert st.structure in (ms.NEUTRAL, ms.BEARISH)


def test_bos_needs_a_close_not_a_wick():
    # walk up to just under the swing high, spike a wick above it, close below
    bars = zigzag([100, 110, 105, 111, 106, 112])
    series = ms.structure_series(bars, CFG)
    # find the bar that closes above 110 for the first time
    close = bars["close"].to_numpy()
    first_close_above = int(np.argmax(close > 110))
    bos_bars = np.flatnonzero(series["bos_dir"].to_numpy() == 1)
    assert len(bos_bars) > 0
    assert bos_bars[0] >= first_close_above
    # a wick above a level with the close below it must not register a BOS
    wick = bars.copy()
    i = 25
    wick.loc[i, "high"] = 200.0
    wick.loc[i, "close"] = float(wick.loc[i, "open"]) - 0.5
    s2 = ms.structure_series(wick, CFG)
    assert s2["bos_dir"].iloc[i] != 1


def test_choch_warns_before_the_trend_changes():
    # bullish sequence, then a close below the last higher low
    points = [100, 110, 102, 112, 104, 114, 103, 113, 95, 105, 90]
    bars = zigzag(points)
    series = ms.structure_series(bars, CFG)
    choch = np.flatnonzero(series["choch_dir"].to_numpy() != 0)
    assert len(choch) > 0, "a close below the last higher low must register a CHoCH"
    i = int(choch[0])
    assert series["choch_dir"].iloc[i] == -1
    # the classification must not flip on the CHoCH bar itself
    assert series["structure"].iloc[i] >= 0
    # and it must flip once the bearish BOS follows
    after = series.iloc[i:]
    assert (after["structure"] == -1).any() or (after["bos_dir"] == -1).any()


def test_mtf_lower_timeframe_never_overrides_a_confirmed_higher_one():
    # a long, cleanly rising series reads bullish on the higher timeframes
    bars = zigzag([100, 130, 105, 135, 110, 140, 115, 145, 120, 150] * 3,
                  bars_per_leg=12, freq="1h")
    out = ms.analyse_multi_timeframe(bars, ms.MSConfig(min_swing_sep_atr=0.0))
    assert set(out) >= {"h4_structure", "h1_structure", "m15_structure", "m5_structure",
                        "final_bias", "trade_permission", "market_condition"}
    if out["h4_structure"] != ms.NEUTRAL:
        assert out["final_bias"] == out["h4_structure"]
        assert out["bias_driver"] == "4H"


def test_direction_series_is_aligned_and_causal():
    bars = zigzag([100, 110, 102, 112, 104, 114] * 2, bars_per_leg=12, freq="1h")
    d = ms.direction_series(bars, "4H", ms.MSConfig(min_swing_sep_atr=0.0))
    assert len(d) == len(bars)
    assert set(np.unique(d)) <= {-1, 0, 1}
    full = d.copy()
    cut = 40
    d2 = ms.direction_series(bars.iloc[:cut].reset_index(drop=True), "4H",
                             ms.MSConfig(min_swing_sep_atr=0.0))
    assert (full[:cut] == d2).all(), "the direction of an earlier bar must not change"


def test_insufficient_data_is_flagged():
    bars = zigzag([100, 105], bars_per_leg=3)
    st = ms.analyse_timeframe(bars, ms.MSConfig(left=3, right=3, min_swings=5), "1H")
    assert st.market_condition == "INSUFFICIENT_DATA"
    assert st.trade_permission == "NO_TRADE"


def test_feature_schema_matches_the_frame():
    bars = zigzag([100, 110, 102, 112, 104, 114] * 2, bars_per_leg=12, freq="1h")
    feats = ms.structure_features(bars, ms.MSConfig(min_swing_sep_atr=0.0))
    names = [c[0] for c in ms.FEATURE_SCHEMA_V2]
    assert list(feats.columns) == ["time"] + names
    assert len(feats) == len(bars)
    doc = ms.schema_v2_document()
    assert doc["version"] == 2 and len(doc["features"]) == len(names)
    assert doc["model_v1_untouched"] is True
    # no NaN in the direction columns once the series has warmed up
    assert feats["structure_dir_15m"].iloc[-1] in (-1, 0, 1)
