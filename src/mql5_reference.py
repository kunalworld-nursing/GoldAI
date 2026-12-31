"""A second, deliberately MQL5-shaped implementation of the features.

``features.build_features`` is vectorised pandas. This module computes the
same six features with plain arrays and a forward loop, the way an MQL5
indicator does it:

* bars are processed oldest to newest,
* EMA / ATR / RSI are seeded with an SMA of the first ``period`` values and
  then smoothed recursively (the MQL5 iMA/iATR/iRSI behaviour),
* only *completed* bars are used: in MQL5 the current forming bar is index 0,
  so ``closed_bar_offset=1`` is the newest bar this code may read,
* every value at bar *i* depends only on bars ``<= i``.

Agreement between this file and the vectorised implementation is a real test
of the Python side. It does **not** prove the MQL5 compiler produces the same
numbers - that comparison needs a dump from a live MetaTrader 5 terminal, and
``scripts/check_mql5_parity.py`` is built to do exactly that when the dump
exists.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .features import FEATURE_ORDER


def _ema_array(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan)
    if n < period:
        return out
    seed = float(np.mean(values[:period]))
    out[period - 1] = seed
    alpha = 2.0 / (period + 1.0)
    for i in range(period, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _wilder_array(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan)
    if n < period:
        return out
    seed = float(np.mean(values[:period]))
    out[period - 1] = seed
    alpha = 1.0 / period
    for i in range(period, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _tr_array(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(close)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return tr


def _rsi_array(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    gain = np.zeros(n)
    loss = np.zeros(n)
    for i in range(1, n):
        delta = close[i] - close[i - 1]
        gain[i] = max(delta, 0.0)
        loss[i] = max(-delta, 0.0)
    avg_gain = _wilder_array(gain, period)
    avg_loss = _wilder_array(loss, period)
    out = np.full(n, np.nan)
    for i in range(n):
        if np.isnan(avg_gain[i]) or np.isnan(avg_loss[i]):
            continue
        if avg_loss[i] == 0.0:
            out[i] = 100.0 if avg_gain[i] > 0 else 50.0
        else:
            rs = avg_gain[i] / avg_loss[i]
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def build_features_mql5_style(
    bars: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
    closed_bar_offset: int = 1,
) -> pd.DataFrame:
    """Same six features, computed the way the MQL5 include does it.

    ``closed_bar_offset=1`` marks the newest bar that may be read as closed;
    the value is only used to document the convention (the returned frame is
    aligned to ``bars`` row by row, newest last).
    """
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    open_ = bars["open"].to_numpy(dtype=float)
    n = len(close)

    ema_f = _ema_array(close, ema_fast)
    ema_s = _ema_array(close, ema_slow)
    atr = _wilder_array(_tr_array(high, low, close), atr_period)
    rsi = _rsi_array(close, rsi_period)

    ret1 = np.full(n, np.nan)
    ret3 = np.full(n, np.nan)
    for i in range(n):
        if i >= 1 and close[i - 1] != 0:
            ret1[i] = close[i] / close[i - 1] - 1.0
        if i >= 3 and close[i - 3] != 0:
            ret3[i] = close[i] / close[i - 3] - 1.0

    with np.errstate(invalid="ignore", divide="ignore"):
        ema_gap = (ema_f - ema_s) / atr
        rsi_centered = (rsi - 50.0) / 50.0
        atr_pct = atr / close
        body_atr = (close - open_) / atr

    out = pd.DataFrame(
        {
            "time": bars["time"],
            "ret1": ret1,
            "ret3": ret3,
            "ema_gap": ema_gap,
            "rsi_centered": rsi_centered,
            "atr_pct": atr_pct,
            "body_atr": body_atr,
        }
    )
    return out[["time"] + FEATURE_ORDER]


def compare_with_vectorised(bars: pd.DataFrame, tolerance: float = 1e-9) -> Dict:
    """Compare this implementation against ``features.build_features``."""
    from .features import build_features

    a = build_features(bars)
    b = build_features_mql5_style(bars)
    diffs = {}
    worst = 0.0
    for column in FEATURE_ORDER:
        x = a[column].to_numpy(dtype=float)
        y = b[column].to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() == 0:
            diffs[column] = {"compared": 0, "max_abs_diff": None}
            continue
        d = float(np.max(np.abs(x[mask] - y[mask])))
        worst = max(worst, d)
        diffs[column] = {
            "compared": int(mask.sum()),
            "max_abs_diff": d,
            "first_index": int(np.argmax(mask)),
        }
    return {
        "rows": int(len(bars)),
        "features": diffs,
        "max_abs_diff": worst,
        "tolerance": tolerance,
        "passed": bool(worst <= tolerance),
    }
