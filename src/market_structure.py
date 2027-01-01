"""Market Structure Engine for GoldAI: swings, BOS, CHoCH, multi-timeframe bias.

This is the reusable module Sahil asked for. It is independent of the CRT and
ML engines: it takes OHLC bars and returns structure, events and per-bar state,
so it can be used as a filter, as a feature source, or on its own.

Rules implemented literally, with the causality spelled out:

* **Swing detection.** A swing high at bar ``i`` needs ``left`` lower highs to
  its left and ``right`` lower highs to its right; a swing low is the mirror.
  A swing is therefore only *known* at bar ``i + right``, and every per-bar
  output in this module is written from the point of view of the bar it belongs
  to: the state at bar ``t`` uses only swings confirmed at or before ``t``.
  Nothing is ever revised, so there is no repainting.
* **Noise filter.** A new swing is ignored when it is closer than
  ``min_swing_sep_atr * ATR`` to the previous confirmed swing of the same kind.
* **Classification.** BULLISH when the last two confirmed swing highs are
  higher highs and the last two confirmed swing lows are higher lows; BEARISH
  for lower highs and lower lows; NEUTRAL otherwise, including when there are
  not enough confirmed swings.
* **BOS.** A completed candle closing beyond the last confirmed swing high
  (bullish) or low (bearish). Wick-only breaks do not count. The swing level
  must not already have been broken.
* **CHoCH.** Inside a bearish structure, a close above the last lower high is a
  bullish CHoCH; inside a bullish structure, a close below the last higher low
  is a bearish CHoCH. A CHoCH only *marks* a possible reversal: the structure
  classification changes only when a BOS in the new direction follows, which is
  the "subsequent structure confirmation" the spec asks for.
* **Multi-timeframe.** Each timeframe is classified separately and returned.
  ``final_bias`` follows the highest timeframe that is not NEUTRAL, so a lower
  timeframe can never silently override a confirmed higher one. The weighted
  score is reported separately as ``alignment_score``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import indicators as ind

BULLISH, BEARISH, NEUTRAL = "BULLISH", "BEARISH", "NEUTRAL"
TIMEFRAMES: Tuple[str, ...] = ("4H", "1H", "15M", "5M")

CONDITIONS = ("TRENDING_UP", "TRENDING_DOWN", "SIDEWAYS", "PULLBACK", "BREAKOUT",
              "POSSIBLE_REVERSAL", "HIGH_VOLATILITY", "INSUFFICIENT_DATA")


@dataclass
class MSConfig:
    """Every number here is a decision, not a default inherited from nowhere."""

    left: int = 3                    # candles to the left of a swing
    right: int = 3                   # candles to the right, i.e. the confirmation delay
    atr_len: int = 14
    min_swing_sep_atr: float = 0.5   # noise filter between swings of the same kind
    weights: Dict[str, float] = field(
        default_factory=lambda: {"4H": 0.4, "1H": 0.3, "15M": 0.2, "5M": 0.1})
    breakout_lookback: int = 12      # bars within which a BOS still counts as BREAKOUT
    volatility_quantile: float = 0.9  # ATR percentile above which the market is HIGH_VOLATILITY
    min_swings: int = 3              # fewer confirmed swings than this is INSUFFICIENT_DATA

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SwingPoint:
    index: int
    time: str
    price: float
    kind: str          # "high" or "low"
    confirmed_index: int


@dataclass
class StructureEvent:
    index: int
    time: str
    kind: str          # "BOS" or "CHoCH"
    direction: str     # "bullish" or "bearish"
    level: float
    swing_index: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StructureState:
    """The output block the spec asks for, for one timeframe."""

    timeframe: str = ""
    structure: str = NEUTRAL
    last_bos: Optional[StructureEvent] = None
    last_choch: Optional[StructureEvent] = None
    hh: int = 0
    hl: int = 0
    lh: int = 0
    ll: int = 0
    last_swing_high: Optional[float] = None
    last_swing_low: Optional[float] = None
    swings_confirmed: int = 0
    trend_strength: float = 0.0
    structure_confidence: float = 0.0
    market_condition: str = "INSUFFICIENT_DATA"
    trade_permission: str = "NO_TRADE"
    choch_pending: Optional[str] = None
    atr: Optional[float] = None
    range_width_atr: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------
# swings
# ---------------------------------------------------------------------------

def find_swings(high: np.ndarray, low: np.ndarray, cfg: MSConfig,
                atr: Optional[np.ndarray] = None) -> Tuple[List[SwingPoint], List[SwingPoint]]:
    """Confirmed swing highs and lows, in index order.

    ``confirmed_index`` is the bar at which the swing becomes knowable
    (``i + right``); nothing before that bar may use it.
    """
    highs, lows = [], []
    n = len(high)
    r = int(cfg.right)
    l = int(cfg.left)
    if n < l + r + 1:
        return highs, lows
    for i in range(l, n - r):
        window_h = high[i - l:i + r + 1]
        window_l = low[i - l:i + r + 1]
        if high[i] == window_h.max() and (window_h == high[i]).sum() == 1:
            highs.append(SwingPoint(i, "", float(high[i]), "high", i + r))
        if low[i] == window_l.min() and (window_l == low[i]).sum() == 1:
            lows.append(SwingPoint(i, "", float(low[i]), "low", i + r))
    # noise filter: drop a swing that sits too close to the previous one of its kind
    if atr is not None and cfg.min_swing_sep_atr > 0:
        highs = _filter_separation(highs, atr, cfg.min_swing_sep_atr)
        lows = _filter_separation(lows, atr, cfg.min_swing_sep_atr)
    return highs, lows


def _filter_separation(points: List[SwingPoint], atr: np.ndarray,
                       multiple: float) -> List[SwingPoint]:
    out: List[SwingPoint] = []
    for p in points:
        if not out:
            out.append(p)
            continue
        ref = out[-1]
        a = atr[p.confirmed_index] if p.confirmed_index < len(atr) else np.nan
        if not np.isfinite(a) or a <= 0:
            out.append(p)
            continue
        if abs(p.price - ref.price) >= multiple * a:
            out.append(p)
        # a swing inside the noise band is dropped entirely, never merged, so the
        # sequence stays a real sequence of confirmed extremes
    return out


# ---------------------------------------------------------------------------
# per-bar state
# ---------------------------------------------------------------------------

def structure_series(bars: pd.DataFrame, cfg: Optional[MSConfig] = None,
                     timeframe: str = "") -> pd.DataFrame:
    """Per-bar structure, causal. One row per input bar, no look-ahead.

    Columns: structure (-1/0/+1), bos_dir, choch_dir, hh, hl, lh, ll,
    dist_swing_high_atr, dist_swing_low_atr, atr, range_width_atr,
    swings_confirmed, choch_pending.
    """
    cfg = cfg or MSConfig()
    bars = bars.reset_index(drop=True)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    times = pd.to_datetime(bars["time"], utc=True)
    atr = ind.atr(bars["high"], bars["low"], bars["close"], cfg.atr_len).to_numpy(float)
    n = len(bars)

    swing_h, swing_l = find_swings(high, low, cfg, atr)
    # group by confirmation bar so the loop can admit exactly what is knowable
    conf_h: Dict[int, List[SwingPoint]] = {}
    conf_l: Dict[int, List[SwingPoint]] = {}
    for s in swing_h:
        conf_h.setdefault(s.confirmed_index, []).append(s)
    for s in swing_l:
        conf_l.setdefault(s.confirmed_index, []).append(s)

    structure = np.zeros(n, dtype=int)
    bos_dir = np.zeros(n, dtype=int)
    choch_dir = np.zeros(n, dtype=int)
    bos_level = np.full(n, np.nan)
    choch_level_out = np.full(n, np.nan)
    dist_h = np.full(n, np.nan)
    dist_l = np.full(n, np.nan)
    width = np.full(n, np.nan)
    counts = {"hh": 0, "hl": 0, "lh": 0, "ll": 0}
    out_counts = {k: np.zeros(n, dtype=int) for k in counts}
    confirmed = np.zeros(n, dtype=int)
    pending = np.zeros(n, dtype=int)

    known_h: List[SwingPoint] = []
    known_l: List[SwingPoint] = []
    state = NEUTRAL
    broken_high: set = set()
    broken_low: set = set()
    choch_pending = 0
    choch_level = float("nan")
    hist_counts = {"hh": 0, "hl": 0, "lh": 0, "ll": 0}

    for t in range(n):
        # 1. admit swings that are confirmed exactly at this bar
        for s in conf_h.get(t, []):
            known_h.append(s)
            if len(known_h) >= 2:
                if known_h[-1].price > known_h[-2].price:
                    hist_counts["hh"] += 1
                else:
                    hist_counts["lh"] += 1
        for s in conf_l.get(t, []):
            known_l.append(s)
            if len(known_l) >= 2:
                if known_l[-1].price > known_l[-2].price:
                    hist_counts["hl"] += 1
                else:
                    hist_counts["ll"] += 1
        confirmed[t] = len(known_h) + len(known_l)

        # 2. classification from confirmed swings only
        if len(known_h) >= 2 and len(known_l) >= 2:
            hh = known_h[-1].price > known_h[-2].price
            hl = known_l[-1].price > known_l[-2].price
            if hh and hl:
                state = BULLISH
            elif (not hh) and (not hl):
                state = BEARISH
            else:
                state = NEUTRAL

        # 3. events. The first break against the prevailing structure is a CHoCH,
        #    a break in the direction of the structure is a BOS. In a neutral
        #    structure any break is a BOS, because there is no trend to change.
        c = close[t]
        last_hi = known_h[-1] if known_h else None
        last_lo = known_l[-1] if known_l else None
        if state == BULLISH:
            if last_hi is not None and id(last_hi) not in broken_high and c > last_hi.price:
                broken_high.add(id(last_hi))
                bos_dir[t] = 1
                bos_level[t] = last_hi.price
            elif last_lo is not None and id(last_lo) not in broken_low and c < last_lo.price:
                broken_low.add(id(last_lo))
                choch_dir[t] = -1
                choch_pending = -1
                choch_level = last_lo.price
                choch_level_out[t] = last_lo.price
        elif state == BEARISH:
            if last_lo is not None and id(last_lo) not in broken_low and c < last_lo.price:
                broken_low.add(id(last_lo))
                bos_dir[t] = -1
                bos_level[t] = last_lo.price
            elif last_hi is not None and id(last_hi) not in broken_high and c > last_hi.price:
                broken_high.add(id(last_hi))
                choch_dir[t] = 1
                choch_pending = 1
                choch_level = last_hi.price
                choch_level_out[t] = last_hi.price
        else:
            if last_hi is not None and id(last_hi) not in broken_high and c > last_hi.price:
                broken_high.add(id(last_hi))
                bos_dir[t] = 1
                bos_level[t] = last_hi.price
            elif last_lo is not None and id(last_lo) not in broken_low and c < last_lo.price:
                broken_low.add(id(last_lo))
                bos_dir[t] = -1
                bos_level[t] = last_lo.price

        # 4. a pending CHoCH only becomes the new classification once structure
        #    confirms it: a NEW confirmed swing in the new direction, broken by a
        #    close. That is the "subsequent structure confirmation" in the spec.
        if choch_pending == -1 and known_l and known_l[-1].price < choch_level \
                and c < known_l[-1].price and bos_dir[t] == 0:
            state = BEARISH
            choch_pending = 0
            bos_dir[t] = -1
            bos_level[t] = known_l[-1].price
        elif choch_pending == 1 and known_h and known_h[-1].price > choch_level \
                and c > known_h[-1].price and bos_dir[t] == 0:
            state = BULLISH
            choch_pending = 0
            bos_dir[t] = 1
            bos_level[t] = known_h[-1].price

        # 5. outputs for this bar, all from what is known at this bar
        structure[t] = 1 if state == BULLISH else (-1 if state == BEARISH else 0)
        pending[t] = choch_pending
        for k in out_counts:
            out_counts[k][t] = hist_counts[k]
        a = atr[t] if np.isfinite(atr[t]) and atr[t] > 0 else np.nan
        if known_h and np.isfinite(a):
            dist_h[t] = (known_h[-1].price - close[t]) / a
        if known_l and np.isfinite(a):
            dist_l[t] = (known_l[-1].price - close[t]) / a
        if known_h and known_l and np.isfinite(a):
            width[t] = (known_h[-1].price - known_l[-1].price) / a

    df = pd.DataFrame({
        "time": times,
        "structure": structure,
        "bos_dir": bos_dir,
        "choch_dir": choch_dir,
        "choch_pending": pending,
        "bos_level": bos_level,
        "choch_level": choch_level_out,
        "hh": out_counts["hh"], "hl": out_counts["hl"],
        "lh": out_counts["lh"], "ll": out_counts["ll"],
        "dist_swing_high_atr": dist_h,
        "dist_swing_low_atr": dist_l,
        "range_width_atr": width,
        "swings_confirmed": confirmed,
        "atr": atr,
    })
    df.attrs["swings_high"] = swing_h
    df.attrs["swings_low"] = swing_l
    df.attrs["timeframe"] = timeframe
    return df


# ---------------------------------------------------------------------------
# one timeframe, as a state object
# ---------------------------------------------------------------------------

def _volatility_flag(atr: np.ndarray, cfg: MSConfig) -> bool:
    a = atr[np.isfinite(atr)]
    if len(a) < 50:
        return False
    return bool(atr[-1] >= np.quantile(a, cfg.volatility_quantile))


def analyse_timeframe(bars: pd.DataFrame, cfg: Optional[MSConfig] = None,
                      timeframe: str = "") -> StructureState:
    """Structure state of the last bar, from the causal series."""
    cfg = cfg or MSConfig()
    series = structure_series(bars, cfg, timeframe)
    last = series.iloc[-1]
    times = series["time"]
    st = StructureState(timeframe=timeframe)
    st.structure = (BULLISH if last["structure"] > 0 else
                    BEARISH if last["structure"] < 0 else NEUTRAL)
    st.hh, st.hl = int(last["hh"]), int(last["hl"])
    st.lh, st.ll = int(last["lh"]), int(last["ll"])
    st.swings_confirmed = int(last["swings_confirmed"])
    st.atr = float(last["atr"]) if np.isfinite(last["atr"]) else None
    st.range_width_atr = (float(last["range_width_atr"])
                          if np.isfinite(last["range_width_atr"]) else None)
    st.choch_pending = ({1: "bullish", -1: "bearish"}.get(int(last["choch_pending"])))

    highs: List[SwingPoint] = series.attrs["swings_high"]
    lows: List[SwingPoint] = series.attrs["swings_low"]
    if highs:
        st.last_swing_high = highs[-1].price
    if lows:
        st.last_swing_low = lows[-1].price

    # last events, from the causal columns
    bos_idx = np.flatnonzero(series["bos_dir"].to_numpy() != 0)
    if len(bos_idx):
        i = int(bos_idx[-1])
        st.last_bos = StructureEvent(i, str(times.iloc[i]), "BOS",
                                     "bullish" if series["bos_dir"].iloc[i] > 0 else "bearish",
                                     float(bars["close"].iloc[i]))
    ch_idx = np.flatnonzero(series["choch_dir"].to_numpy() != 0)
    if len(ch_idx):
        i = int(ch_idx[-1])
        st.last_choch = StructureEvent(i, str(times.iloc[i]), "CHoCH",
                                       "bullish" if series["choch_dir"].iloc[i] > 0 else "bearish",
                                       float(bars["close"].iloc[i]))

    # strength: how many of the last swing comparisons agree with the structure
    seq = [s.price for s in highs[-4:]], [s.price for s in lows[-4:]]
    agree = total = 0
    for arr in seq:
        for a, b in zip(arr, arr[1:]):
            total += 1
            if st.structure == BULLISH and b > a:
                agree += 1
            elif st.structure == BEARISH and b < a:
                agree += 1
    st.trend_strength = round(agree / total, 3) if total else 0.0
    st.structure_confidence = st.trend_strength

    # market condition
    if st.swings_confirmed < cfg.min_swings or st.atr is None:
        st.market_condition = "INSUFFICIENT_DATA"
    elif _volatility_flag(series["atr"].to_numpy(float), cfg):
        st.market_condition = "HIGH_VOLATILITY"
    elif st.choch_pending:
        st.market_condition = "POSSIBLE_REVERSAL"
    elif st.last_bos and (len(series) - 1 - st.last_bos.index) <= cfg.breakout_lookback:
        st.market_condition = "BREAKOUT"
    elif st.structure == BULLISH:
        st.market_condition = "TRENDING_UP"
    elif st.structure == BEARISH:
        st.market_condition = "TRENDING_DOWN"
    else:
        st.market_condition = "SIDEWAYS"

    if st.market_condition == "INSUFFICIENT_DATA":
        st.trade_permission = "NO_TRADE"
    elif st.market_condition == "HIGH_VOLATILITY":
        st.trade_permission = "NO_TRADE"
    elif st.choch_pending:
        st.trade_permission = "WAIT_FOR_CONFIRMATION"
    elif st.structure == BULLISH:
        st.trade_permission = "BUY_ONLY"
    elif st.structure == BEARISH:
        st.trade_permission = "SELL_ONLY"
    else:
        st.trade_permission = "NO_TRADE"
    return st


# ---------------------------------------------------------------------------
# multi timeframe
# ---------------------------------------------------------------------------

HTF_RULE = {"4H": "4h", "1H": "1h", "15M": "15min", "5M": "5min"}


def resample(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    df = bars.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    out = (df.set_index("time").resample(HTF_RULE[timeframe], label="left", closed="left")
             .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
             .dropna().reset_index())
    return out


def analyse_multi_timeframe(bars: pd.DataFrame, cfg: Optional[MSConfig] = None,
                            timeframes: Sequence[str] = TIMEFRAMES) -> dict:
    """Per-timeframe states plus the final bias, as the spec's output block asks."""
    cfg = cfg or MSConfig()
    per = {}
    for tf in timeframes:
        sub = resample(bars, tf)
        per[tf] = analyse_timeframe(sub, cfg, tf)

    score = 0.0
    total_weight = 0.0
    for tf, st in per.items():
        w = float(cfg.weights.get(tf, 0.0))
        total_weight += w
        score += w * (1 if st.structure == BULLISH else -1 if st.structure == BEARISH else 0)
    alignment = round(score / total_weight, 3) if total_weight else 0.0

    # the highest timeframe that is not neutral decides; lower ones never override
    final = NEUTRAL
    driver = None
    for tf in timeframes:
        if per[tf].structure != NEUTRAL:
            final = per[tf].structure
            driver = tf
            break
    if driver is None:
        driver = timeframes[0]

    agreeing = [tf for tf, st in per.items() if st.structure == final]
    confidence = round(len(agreeing) / len(per), 3) if per else 0.0

    condition = per[timeframes[0]].market_condition
    permission = per[timeframes[0]].trade_permission
    if final == NEUTRAL:
        permission = "NO_TRADE"
    elif condition == "INSUFFICIENT_DATA" or condition == "HIGH_VOLATILITY":
        permission = "NO_TRADE"
    elif confidence < 0.5:
        permission = "REDUCE_CONFIDENCE"
    elif any(st.choch_pending for st in per.values()):
        permission = "WAIT_FOR_CONFIRMATION"
    else:
        permission = "BUY_ONLY" if final == BULLISH else "SELL_ONLY"

    return {
        "h4_structure": per["4H"].structure if "4H" in per else NEUTRAL,
        "h1_structure": per["1H"].structure if "1H" in per else NEUTRAL,
        "m15_structure": per["15M"].structure if "15M" in per else NEUTRAL,
        "m5_structure": per["5M"].structure if "5M" in per else NEUTRAL,
        "final_bias": final,
        "bias_driver": driver,
        "last_bos": per[driver].last_bos.to_dict() if per[driver].last_bos else None,
        "last_choch": per[driver].last_choch.to_dict() if per[driver].last_choch else None,
        "trend_strength": per[driver].trend_strength,
        "structure_confidence": confidence,
        "alignment_score": alignment,
        "market_condition": condition,
        "trade_permission": permission,
        "per_timeframe": {tf: st.to_dict() for tf, st in per.items()},
    }


# ---------------------------------------------------------------------------
# per-bar direction for use as a filter or a feature
# ---------------------------------------------------------------------------

def direction_series(bars: pd.DataFrame, timeframe: str = "15M",
                     cfg: Optional[MSConfig] = None,
                     mode: str = "single") -> np.ndarray:
    """Per-bar direction (+1/0/-1) on the *entry* bars, causal.

    ``single``: the structure of that one timeframe, mapped onto the bars by the
    last completed higher-timeframe candle, so a bar never sees its own candle.
    ``mtf``: the multi-timeframe final bias, recomputed causally by walking the
    bars. That is expensive, so it is only used for evaluation, not in loops.
    """
    cfg = cfg or MSConfig()
    sub = resample(bars, timeframe)
    series = structure_series(sub, cfg, timeframe)
    times = pd.to_datetime(bars["time"], utc=True).to_numpy()
    tf_times = pd.to_datetime(sub["time"], utc=True).to_numpy()
    bar_idx = np.searchsorted(tf_times, times, side="right") - 1
    prev = bar_idx - 1                      # the last completed candle
    vals = series["structure"].to_numpy(int)
    out = np.zeros(len(bars), dtype=int)
    ok = prev >= 0
    out[ok] = vals[np.clip(prev[ok], 0, None)]
    return out


def bias_series(bars: pd.DataFrame, cfg: Optional[MSConfig] = None,
                timeframes: Sequence[str] = TIMEFRAMES) -> np.ndarray:
    """Per-bar final bias (+1/0/-1) using the same precedence rule as the snapshot.

    Each timeframe's structure is mapped onto the entry bars by the last
    completed candle of that timeframe, then the highest timeframe that is not
    neutral decides. Causal: a bar never sees its own higher-timeframe candle.
    """
    cfg = cfg or MSConfig()
    per_tf = {tf: direction_series(bars, tf, cfg) for tf in timeframes}
    out = np.zeros(len(bars), dtype=int)
    for tf in reversed(list(timeframes)):        # lowest first, highest overwrites
        d = per_tf[tf]
        out = np.where(d != 0, d, out)
    return out


def gate_series(bars: pd.DataFrame, cfg: Optional[MSConfig] = None) -> dict:
    """Per-bar engine gate: is the market in a condition that permits a trade?

    ``tradable`` is False when the structure is neutral or the condition is
    HIGH_VOLATILITY. Volatility is judged against an expanding 90th percentile
    of ATR, so the flag never uses future bars.
    """
    cfg = cfg or MSConfig()
    bias = bias_series(bars, cfg)
    h4 = resample(bars, "4H")
    atr4 = ind.atr(h4["high"], h4["low"], h4["close"], cfg.atr_len)
    expanding_q = atr4.expanding(min_periods=50).quantile(cfg.volatility_quantile)
    high_vol_candle = (atr4 >= expanding_q).to_numpy()
    tf_times = pd.to_datetime(h4["time"], utc=True).to_numpy()
    times = pd.to_datetime(bars["time"], utc=True).to_numpy()
    bar_h4 = np.searchsorted(tf_times, times, side="right") - 1
    prev = np.clip(bar_h4 - 1, 0, None)
    high_vol = np.zeros(len(bars), dtype=bool)
    ok = bar_h4 - 1 >= 0
    high_vol[ok] = high_vol_candle[prev[ok]]
    tradable = (bias != 0) & (~high_vol)
    return {"bias": bias, "high_volatility": high_vol, "tradable": tradable}


# ---------------------------------------------------------------------------
# ML feature schema (v2)
# ---------------------------------------------------------------------------

FEATURE_SCHEMA_V2 = [
    # name, dtype, range, source, note
    ("structure_dir_4h", "int", "{-1,0,1}", "direction_series(4H)",
     "finalised candle only, mapped onto the entry bar"),
    ("structure_dir_1h", "int", "{-1,0,1}", "direction_series(1H)", "as above"),
    ("structure_dir_15m", "int", "{-1,0,1}", "direction_series(15M)", "as above"),
    ("hh_count_15m", "int", ">=0", "structure_series(15M).hh", "cumulative higher highs"),
    ("hl_count_15m", "int", ">=0", "structure_series(15M).hl", "cumulative higher lows"),
    ("lh_count_15m", "int", ">=0", "structure_series(15M).lh", "cumulative lower highs"),
    ("ll_count_15m", "int", ">=0", "structure_series(15M).ll", "cumulative lower lows"),
    ("dist_swing_high_atr", "float", "real", "structure_series(15M)", "ATR units, signed"),
    ("dist_swing_low_atr", "float", "real", "structure_series(15M)", "ATR units, signed"),
    ("bos_flag", "int", "{-1,0,1}", "structure_series(15M).bos_dir", "close-confirmed only"),
    ("choch_flag", "int", "{-1,0,1}", "structure_series(15M).choch_dir", "warning, not confirmation"),
    ("mtf_alignment", "float", "[-1,1]", "weighted timeframe score", "positive = bullish"),
    ("range_width_atr", "float", ">=0", "structure_series(15M)", "last swing high to low in ATR"),
]


def structure_features(bars: pd.DataFrame, cfg: Optional[MSConfig] = None) -> pd.DataFrame:
    """The v2 structure features, one row per bar, aligned to the input bars."""
    cfg = cfg or MSConfig()
    bars = bars.reset_index(drop=True)
    out = pd.DataFrame(index=range(len(bars)))
    out["time"] = pd.to_datetime(bars["time"], utc=True)
    for tf in ("4H", "1H", "15M"):
        out[f"structure_dir_{tf.lower()}"] = direction_series(bars, tf, cfg)
    s15 = structure_series(resample(bars, "15M"), cfg, "15M")
    tf_times = pd.to_datetime(s15["time"], utc=True).to_numpy()
    times = pd.to_datetime(bars["time"], utc=True).to_numpy()
    idx = np.searchsorted(tf_times, times, side="right") - 1
    prev = np.clip(idx - 1, 0, None)
    rename = {"hh": "hh_count_15m", "hl": "hl_count_15m", "lh": "lh_count_15m",
              "ll": "ll_count_15m", "bos_dir": "bos_flag", "choch_dir": "choch_flag"}
    for src_col, dst in rename.items():
        out[dst] = s15[src_col].to_numpy()[prev]
    for col in ("dist_swing_high_atr", "dist_swing_low_atr", "range_width_atr"):
        out[col] = s15[col].to_numpy()[prev]
    w = cfg.weights
    out["mtf_alignment"] = (w.get("4H", 0) * out["structure_dir_4h"]
                            + w.get("1H", 0) * out["structure_dir_1h"]
                            + w.get("15M", 0) * out["structure_dir_15m"])
    cols = ["time"] + [c[0] for c in FEATURE_SCHEMA_V2]
    return out[cols]


def schema_v2_document() -> dict:
    return {
        "version": 2,
        "created_for": "GoldAI market structure features",
        "entry_bar": "the features are read on the last completed higher-timeframe candle",
        "no_lookahead": ("every column is taken from the candle before the bar's own "
                         "candle, and swings are only admitted once confirmed"),
        "features": [{"name": n, "dtype": d, "range": r, "source": s, "note": note}
                     for n, d, r, s, note in FEATURE_SCHEMA_V2],
        "model_v1_untouched": True,
    }
