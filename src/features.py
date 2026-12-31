"""The six GoldAI model features, in the exact order the strategy specifies.

1. ret1          one-candle return
2. ret3          three-candle return
3. ema_gap       (EMA20 - EMA50) / ATR14
4. rsi_centered  (RSI14 - 50) / 50
5. atr_pct       ATR14 / close
6. body_atr      (close - open) / ATR14

Every feature at bar *t* uses only bars up to and including *t*.  ``tests/
test_features.py`` enforces that by rebuilding the features on a truncated
history and comparing the overlapping rows.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from . import indicators as ind

FEATURE_ORDER: List[str] = ["ret1", "ret3", "ema_gap", "rsi_centered", "atr_pct", "body_atr"]

FEATURE_DESCRIPTIONS = {
    "ret1": "close[t]/close[t-1] - 1",
    "ret3": "close[t]/close[t-3] - 1",
    "ema_gap": "(EMA20 - EMA50) / ATR14",
    "rsi_centered": "(RSI14 - 50) / 50",
    "atr_pct": "ATR14 / close",
    "body_atr": "(close - open) / ATR14",
}


def build_features(
    bars: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Return a frame with ``time`` plus the six features in FEATURE_ORDER.

    Rows are kept in order and never shuffled.  Warm-up rows keep NaN values
    so the caller decides (and reports) how many to drop.
    """
    if bars["time"].duplicated().any():
        raise ValueError("duplicate timestamps before feature build")
    if not pd.to_datetime(bars["time"]).is_monotonic_increasing:
        raise ValueError("bars are not chronological before feature build")

    df = ind.add_indicators(
        bars, ema_fast=ema_fast, ema_slow=ema_slow, atr_period=atr_period, rsi_period=rsi_period
    )
    close, open_, atr_col = df["close"], df["open"], df[f"atr{atr_period}"]
    atr_safe = atr_col.replace(0.0, np.nan)

    out = pd.DataFrame({"time": df["time"]})
    out["ret1"] = close / close.shift(1) - 1.0
    out["ret3"] = close / close.shift(3) - 1.0
    out["ema_gap"] = (df[f"ema{ema_fast}"] - df[f"ema{ema_slow}"]) / atr_safe
    out["rsi_centered"] = (df[f"rsi{rsi_period}"] - 50.0) / 50.0
    out["atr_pct"] = atr_safe / close
    out["body_atr"] = (close - open_) / atr_safe
    return out[["time"] + FEATURE_ORDER]


def drop_warmup(features: pd.DataFrame, min_rows: int = 1) -> Tuple[pd.DataFrame, int]:
    """Drop rows that still contain NaN features; return (frame, dropped)."""
    mask = features[FEATURE_ORDER].notna().all(axis=1)
    dropped = int((~mask).sum())
    out = features.loc[mask].reset_index(drop=True)
    if len(out) < min_rows:
        raise ValueError(f"only {len(out)} usable feature rows")
    return out, dropped


def feature_matrix(features: pd.DataFrame) -> np.ndarray:
    """Dense float64 matrix in FEATURE_ORDER - the shape ONNX will expect."""
    return np.ascontiguousarray(features[FEATURE_ORDER].to_numpy(dtype=np.float64))
