"""Three-class labels for GoldAI: 0 = SELL, 1 = HOLD, 2 = BUY.

Rule (master prompt section 3, with the horizon and threshold configurable):

    movement_atr[t] = (close[t + horizon] - close[t]) / ATR14[t]
    label = 2 (BUY)  when movement_atr >  +atr_threshold
    label = 0 (SELL) when movement_atr <  -atr_threshold
    label = 1 (HOLD) otherwise

The last ``horizon`` bars have no future close, so they carry no label.  They
are dropped, never filled and never guessed.  This is the only place in the
project where future prices are read, and the future close never enters a
feature.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from . import indicators as ind
from .features import FEATURE_ORDER, build_features

CLASS_SELL = 0
CLASS_HOLD = 1
CLASS_BUY = 2
CLASS_NAMES = {CLASS_SELL: "SELL", CLASS_HOLD: "HOLD", CLASS_BUY: "BUY"}


def make_labels(
    bars: pd.DataFrame,
    horizon: int = 3,
    atr_threshold: float = 0.8,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Return ``time``, ``label``, ``movement_atr`` and ``future_return``."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 candle")
    if atr_threshold <= 0:
        raise ValueError("atr_threshold must be positive")

    df = bars.copy()
    atr = ind.atr(df["high"], df["low"], df["close"], atr_period).replace(0.0, np.nan)
    future_close = df["close"].shift(-horizon)
    movement_atr = (future_close - df["close"]) / atr
    future_return = future_close / df["close"] - 1.0

    label = pd.Series(CLASS_HOLD, index=df.index, dtype="float")
    label[movement_atr > atr_threshold] = CLASS_BUY
    label[movement_atr < -atr_threshold] = CLASS_SELL
    label[movement_atr.isna()] = np.nan  # unlabelled tail

    return pd.DataFrame(
        {
            "time": df["time"],
            "label": label,
            "movement_atr": movement_atr,
            "future_return": future_return,
        }
    )


def build_supervised_dataset(
    bars: pd.DataFrame,
    horizon: int = 3,
    atr_threshold: float = 0.8,
    ema_fast: int = 20,
    ema_slow: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
) -> Tuple[pd.DataFrame, dict]:
    """Join features and labels, drop warm-up and unlabelled rows, report both."""
    feats = build_features(bars, ema_fast=ema_fast, ema_slow=ema_slow,
                           atr_period=atr_period, rsi_period=rsi_period)
    labels = make_labels(bars, horizon=horizon, atr_threshold=atr_threshold, atr_period=atr_period)
    if len(feats) != len(labels) or not (feats["time"].values == labels["time"].values).all():
        raise ValueError("features and labels are not row-aligned")

    joined = feats.copy()
    joined["label"] = labels["label"]
    joined["movement_atr"] = labels["movement_atr"]
    joined["future_return"] = labels["future_return"]

    rows_in = len(joined)
    warmup_mask = joined[FEATURE_ORDER].notna().all(axis=1)
    label_mask = joined["label"].notna()
    usable = joined.loc[warmup_mask & label_mask].reset_index(drop=True)

    counts = usable["label"].astype(int).value_counts().to_dict()
    report = {
        "rows_in": rows_in,
        "rows_usable": len(usable),
        "dropped_warmup": int((~warmup_mask).sum()),
        "dropped_unlabelled_tail": int((warmup_mask & ~label_mask).sum()),
        "horizon": horizon,
        "atr_threshold": atr_threshold,
        "class_counts": {CLASS_NAMES[k]: int(counts.get(k, 0)) for k in (0, 1, 2)},
        "class_share": {
            CLASS_NAMES[k]: round(counts.get(k, 0) / max(len(usable), 1), 4) for k in (0, 1, 2)
        },
        "first_time": str(usable["time"].iloc[0]) if len(usable) else None,
        "last_time": str(usable["time"].iloc[-1]) if len(usable) else None,
    }
    return usable, report
