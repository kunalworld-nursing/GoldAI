"""Tests for GoldAI data import, cleaning and resampling (master prompt 14)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl  # noqa: E402


def make_m1(n=100, start="2024-01-02 00:00:00", price=2000.0, step_minutes=1):
    t = pd.date_range(start, periods=n, freq=f"{step_minutes}min")
    base = price + np.arange(n) * 0.1
    return pd.DataFrame(
        {
            "time": t,
            "open": base,
            "high": base + 0.5,
            "low": base - 0.5,
            "close": base + 0.2,
            "volume": 0,
        }
    )


def test_clean_bars_sorts_and_deduplicates():
    df = make_m1(10)
    shuffled = pd.concat([df.iloc[[5, 6, 7, 8, 9]], df.iloc[[0, 1, 2, 3, 4]]], ignore_index=True)
    cleaned, rep = dl.clean_bars(shuffled, bar_minutes=1, source_tz_offset_hours=None)
    assert rep.input_was_sorted is False
    assert cleaned["time"].is_monotonic_increasing
    assert rep.rows_kept == 10

    dup = pd.concat([df, df.iloc[[3]]], ignore_index=True)
    cleaned, rep = dl.clean_bars(dup, bar_minutes=1, source_tz_offset_hours=None)
    assert rep.duplicates_removed == 1
    assert len(cleaned) == 10


def test_clean_bars_rejects_invalid_ohlc():
    df = make_m1(5)
    df.loc[2, "high"] = df.loc[2, "low"] - 10
    df.loc[3, "open"] = -5.0
    df.loc[4, "close"] = np.nan
    cleaned, rep = dl.clean_bars(df, bar_minutes=1, source_tz_offset_hours=None)
    assert rep.invalid_ohlc_removed == 1
    assert rep.nonpositive_price_removed == 1
    assert rep.nan_removed == 1
    assert len(cleaned) == 2


def test_timezone_offset_applied():
    df = make_m1(3)
    cleaned, _ = dl.clean_bars(df, bar_minutes=1, source_tz_offset_hours=5)
    assert cleaned["time"].iloc[0] == pd.Timestamp("2024-01-02 05:00:00")


def test_resample_ohlc_is_correct():
    df = make_m1(15, price=2000.0)
    bars = dl.resample_ohlc(df, bar_minutes=15)
    assert len(bars) == 1
    row = bars.iloc[0]
    assert row["open"] == pytest.approx(df["open"].iloc[0])
    assert row["close"] == pytest.approx(df["close"].iloc[-1])
    assert row["high"] == pytest.approx(df["high"].max())
    assert row["low"] == pytest.approx(df["low"].min())
    assert row["tick_volume"] == 15
    assert list(bars.columns) == dl.CANON_COLS


def test_resample_drops_empty_buckets_and_keeps_order():
    df = make_m1(30)
    df = df.drop(index=range(15, 20))
    bars = dl.resample_ohlc(df, bar_minutes=15)
    assert bars["time"].is_monotonic_increasing
    assert bars["tick_volume"].iloc[1] == 10


def test_detect_gaps_classifies_breaks():
    t = pd.to_datetime(
        [
            "2024-01-02 00:00:00",
            "2024-01-02 00:15:00",
            "2024-01-02 01:00:00",   # 45 min hole -> intraday_missing (3 bars)
            "2024-01-02 02:30:00",   # 90 min hole -> session_break
            "2024-01-05 22:00:00",   # weekend
        ]
    )
    df = pd.DataFrame({"time": t})
    gaps = dl.detect_gaps(df, bar_minutes=15)
    assert gaps["gap_count"] == 3
    assert gaps["intraday_missing_gaps"] == 1
    assert gaps["session_break_gaps"] == 1
    assert gaps["weekend_or_holiday_gaps"] == 1
    expected_missing = 2 + 5 + int(round((t[4] - t[3]).total_seconds() / 60 / 15)) - 1
    assert gaps["missing_bars"] == expected_missing


def test_build_m15_dataset_roundtrip(tmp_path):
    raw = make_m1(60)
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    out = tmp_path / "m15.csv"
    rep_path = tmp_path / "rep.json"
    bars, rep = dl.build_m15_dataset(
        [str(raw_path)], str(out), bar_minutes=15, source_tz_offset_hours=None,
        report_path=str(rep_path),
    )
    assert os.path.exists(out) and os.path.exists(rep_path)
    assert len(bars) == 4
    reloaded = dl.load_m15_csv(str(out))
    assert len(reloaded) == 4
    dl.assert_no_lookahead(reloaded)


def test_load_m15_csv_rejects_unsorted(tmp_path):
    bars = pd.DataFrame(
        {
            "time": ["2024-01-02T00:15:00Z", "2024-01-02T00:00:00Z"],
            "open": [1, 1], "high": [2, 2], "low": [0.5, 0.5], "close": [1.5, 1.5],
            "tick_volume": [15, 15],
        }
    )
    path = tmp_path / "bad.csv"
    bars.to_csv(path, index=False)
    with pytest.raises(ValueError):
        dl.load_m15_csv(str(path))


def test_load_m15_csv_rejects_duplicates(tmp_path):
    bars = pd.DataFrame(
        {
            "time": ["2024-01-02T00:00:00Z", "2024-01-02T00:00:00Z"],
            "open": [1, 1], "high": [2, 2], "low": [0.5, 0.5], "close": [1.5, 1.5],
            "tick_volume": [15, 15],
        }
    )
    path = tmp_path / "dup.csv"
    bars.to_csv(path, index=False)
    with pytest.raises(ValueError):
        dl.load_m15_csv(str(path))


def test_assert_no_lookahead_flags_shuffle():
    df = make_m1(10)
    with pytest.raises(AssertionError):
        dl.assert_no_lookahead(df.sample(frac=1.0, random_state=0))
