"""Tests for indicators, features and labels (master prompt 14)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import features as ft  # noqa: E402
from src import indicators as ind  # noqa: E402
from src import labeling as lb  # noqa: E402


def bars_from_closes(closes, spread=0.5):
    closes = pd.Series(closes, dtype=float)
    n = len(closes)
    return pd.DataFrame(
        {
            "time": pd.date_range("2024-01-02", periods=n, freq="15min", tz="UTC"),
            "open": closes.shift(1).fillna(closes.iloc[0]).to_numpy(),
            "high": (closes + spread).to_numpy(),
            "low": (closes - spread).to_numpy(),
            "close": closes.to_numpy(),
            "tick_volume": 15,
        }
    )


# ---------------------------------------------------------------- indicators
def test_ema_matches_sma_seed_and_recursion():
    s = pd.Series([1, 2, 3, 4, 5, 6], dtype=float)
    e = ind.ema(s, 3)
    assert np.isnan(e.iloc[0]) and np.isnan(e.iloc[1])
    assert e.iloc[2] == pytest.approx(2.0)          # SMA(1,2,3)
    alpha = 2 / (3 + 1)
    assert e.iloc[3] == pytest.approx(alpha * 4 + (1 - alpha) * 2.0)
    assert e.iloc[4] == pytest.approx(alpha * 5 + (1 - alpha) * e.iloc[3])


def test_true_range_and_atr():
    high = pd.Series([10.0, 12.0, 11.0, 13.0])
    low = pd.Series([8.0, 9.0, 10.0, 11.0])
    close = pd.Series([9.0, 11.0, 10.5, 12.0])
    tr = ind.true_range(high, low, close)
    assert tr.iloc[0] == pytest.approx(2.0)                    # high - low
    assert tr.iloc[1] == pytest.approx(3.0)                    # |12 - 9|
    assert tr.iloc[2] == pytest.approx(1.0)                    # max(1, |11-11|, |10-11|)
    assert tr.iloc[3] == pytest.approx(2.5)                    # |13 - 10.5|
    a = ind.atr(high, low, close, period=2)
    assert a.iloc[1] == pytest.approx(2.5)                     # SMA(2.0, 3.0)
    assert a.iloc[2] == pytest.approx(0.5 * 1.0 + 0.5 * 2.5)   # Wilder alpha = 1/2


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 30), dtype=float)
    down = pd.Series(np.arange(30, 1, -1), dtype=float)
    flat = pd.Series([5.0] * 30)
    assert ind.rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    assert ind.rsi(flat, 14).iloc[-1] == pytest.approx(50.0)


# ------------------------------------------------------------------ features
def test_feature_order_is_exact():
    assert ft.FEATURE_ORDER == ["ret1", "ret3", "ema_gap", "rsi_centered", "atr_pct", "body_atr"]
    bars = bars_from_closes(np.linspace(2000, 2100, 120))
    f = ft.build_features(bars)
    assert list(f.columns) == ["time"] + ft.FEATURE_ORDER


def test_feature_values_are_correct():
    bars = bars_from_closes(np.linspace(2000, 2100, 120))
    f = ft.build_features(bars)
    row = 100
    close = bars["close"]
    atr = ind.atr(bars["high"], bars["low"], bars["close"], 14)
    ema20 = ind.ema(close, 20)
    ema50 = ind.ema(close, 50)
    rsi14 = ind.rsi(close, 14)
    assert f["ret1"].iloc[row] == pytest.approx(close.iloc[row] / close.iloc[row - 1] - 1)
    assert f["ret3"].iloc[row] == pytest.approx(close.iloc[row] / close.iloc[row - 3] - 1)
    assert f["ema_gap"].iloc[row] == pytest.approx((ema20.iloc[row] - ema50.iloc[row]) / atr.iloc[row])
    assert f["rsi_centered"].iloc[row] == pytest.approx((rsi14.iloc[row] - 50) / 50)
    assert f["atr_pct"].iloc[row] == pytest.approx(atr.iloc[row] / close.iloc[row])
    assert f["body_atr"].iloc[row] == pytest.approx(
        (close.iloc[row] - bars["open"].iloc[row]) / atr.iloc[row]
    )


def test_features_do_not_look_ahead():
    """Appending future bars must not change any past feature value."""
    closes = np.concatenate([np.linspace(2000, 2100, 200), np.linspace(2100, 1800, 60)])
    full = bars_from_closes(closes)
    truncated = full.iloc[:200].copy()

    f_full = ft.build_features(full).iloc[:200].reset_index(drop=True)
    f_trunc = ft.build_features(truncated).reset_index(drop=True)
    pd.testing.assert_frame_equal(f_full, f_trunc, check_dtype=False)


def test_drop_warmup_reports_count():
    bars = bars_from_closes(np.linspace(2000, 2100, 80))
    f = ft.build_features(bars)
    kept, dropped = ft.drop_warmup(f)
    assert dropped > 0
    assert kept[ft.FEATURE_ORDER].notna().all().all()
    assert len(kept) + dropped == len(f)


# -------------------------------------------------------------------- labels
def test_label_tail_is_unlabelled_and_never_filled():
    bars = bars_from_closes(np.linspace(2000, 2100, 60))
    labels = lb.make_labels(bars, horizon=3, atr_threshold=0.8)
    assert labels["label"].tail(3).isna().all()          # no future close exists
    assert labels["label"].iloc[:13].isna().all()        # ATR14 warm-up, no ATR yet
    assert labels["label"].iloc[13:-3].notna().all()     # everything else is labelled


def test_labels_follow_the_threshold_rule():
    # A clean up-move, a clean down-move, then noise.
    closes = [2000.0] * 30 + [2000 + 5 * i for i in range(1, 11)] + [2050 - 5 * i for i in range(1, 11)]
    bars = bars_from_closes(closes, spread=0.2)
    labels = lb.make_labels(bars, horizon=3, atr_threshold=0.8)
    body = labels.iloc[29:49]
    assert (body["label"] == lb.CLASS_BUY).sum() > 0
    assert (body["label"] == lb.CLASS_SELL).sum() > 0
    # Direction must agree with the sign of the movement.
    buys = labels[labels["label"] == lb.CLASS_BUY]
    sells = labels[labels["label"] == lb.CLASS_SELL]
    assert (buys["movement_atr"] > 0.8).all()
    assert (sells["movement_atr"] < -0.8).all()


def test_hold_labels_sit_inside_the_band():
    rng = np.random.default_rng(7)
    closes = 2000 + np.cumsum(rng.normal(0, 0.4, 300))
    bars = bars_from_closes(closes, spread=0.3)
    labels = lb.make_labels(bars, horizon=3, atr_threshold=1.0)
    holds = labels[labels["label"] == lb.CLASS_HOLD]
    assert (holds["movement_atr"].abs() <= 1.0).all()


def test_supervised_dataset_alignment_and_report():
    rng = np.random.default_rng(11)
    closes = 2000 + np.cumsum(rng.normal(0, 1.0, 400))
    bars = bars_from_closes(closes)
    data, rep = lb.build_supervised_dataset(bars, horizon=3, atr_threshold=0.8)
    assert list(data.columns) == ["time"] + ft.FEATURE_ORDER + ["label", "movement_atr", "future_return"]
    assert rep["rows_usable"] == len(data)
    assert rep["rows_in"] == len(bars)
    assert rep["dropped_unlabelled_tail"] == 3
    assert sum(rep["class_counts"].values()) == len(data)
    assert data["time"].is_monotonic_increasing
