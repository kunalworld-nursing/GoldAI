"""Indicator implementations written to match MetaTrader 5 / MQL5 semantics.

The whole point of this module is parity: when the same strategy is ported to
an MQL5 Expert Advisor, EMA, ATR and RSI must produce the same numbers on the
same completed candles.  MQL5 uses:

* EMA  - seed with the SMA of the first ``period`` values, then
         ``ema = alpha * x + (1 - alpha) * ema_prev`` with ``alpha = 2/(period+1)``
* ATR  - true range, then Wilder smoothing (``alpha = 1/period``) seeded with
         the SMA of the first ``period`` true ranges
* RSI  - Wilder smoothing of up and down moves, seeded the same way

pandas' ``ewm(adjust=False)`` seeds with the *first value* instead of an SMA,
which is why it is not used directly here: the first ~2*period bars differ.

Every function takes plain price columns and returns a Series aligned to the
input index.  No function looks forward in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _recursive_seeded(values: np.ndarray, period: int, alpha: float) -> np.ndarray:
    """SMA-seeded recursive average (EMA / Wilder RMA), NaN before the seed."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < period or period <= 0:
        return out
    seed = np.nanmean(values[:period])
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        x = values[i]
        if np.isnan(x):
            x = prev
        prev = alpha * x + (1.0 - alpha) * prev
        out[i] = prev
    return out


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average with an SMA seed (MQL5 iMA MODE_EMA)."""
    values = np.asarray(series, dtype=float)
    alpha = 2.0 / (period + 1.0)
    return pd.Series(_recursive_seeded(values, period, alpha), index=series.index, name=f"ema{period}")


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True range; the first bar uses high-low (MQL5 behaviour)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = float(high.iloc[0] - low.iloc[0])
    return tr.rename("tr")


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average true range with Wilder smoothing (MQL5 iATR)."""
    tr = true_range(high, low, close)
    return pd.Series(_recursive_seeded(np.asarray(tr, dtype=float), period, 1.0 / period),
                     index=close.index, name=f"atr{period}")


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative strength index with Wilder smoothing (MQL5 iRSI)."""
    close = close.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0).fillna(0.0)
    loss = (-delta).clip(lower=0.0).fillna(0.0)
    avg_gain = _recursive_seeded(np.asarray(gain, dtype=float), period, 1.0 / period)
    avg_loss = _recursive_seeded(np.asarray(loss, dtype=float), period, 1.0 / period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100.0 - (100.0 / (1.0 + rs))
    out = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, out)
    out = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, out)
    return pd.Series(out, index=close.index, name=f"rsi{period}")


def add_indicators(bars: pd.DataFrame, ema_fast: int = 20, ema_slow: int = 50,
                   atr_period: int = 14, rsi_period: int = 14) -> pd.DataFrame:
    """Attach the indicator columns GoldAI uses, without dropping any row."""
    out = bars.copy()
    out[f"ema{ema_fast}"] = ema(out["close"], ema_fast)
    out[f"ema{ema_slow}"] = ema(out["close"], ema_slow)
    out[f"atr{atr_period}"] = atr(out["high"], out["low"], out["close"], atr_period)
    out[f"rsi{rsi_period}"] = rsi(out["close"], rsi_period)
    return out
