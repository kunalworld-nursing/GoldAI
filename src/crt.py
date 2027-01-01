"""Candle Range Theory (CRT) - the mechanical slice of Sham's framework.

Source: "CRT - Sham CPI Notes" (ShamSpeculator / Torio Trades), chapter 21 and
the range-trading chapters. The rules that are actually testable on OHLC bars
are implemented here; everything that needs a human judgement call is listed in
``docs/crt_rules.md`` and is NOT implemented.

The notes' own terms, and what they map to in code:

* **First candle - the ranging candle.** Its high and low are the range.
  -> ``range_high``/``range_low`` of a completed higher-timeframe candle.
* **Second candle - the manipulation candle.** It purges the first candle's
  range, "often forming a turtle soup". A close back inside the range raises
  the odds of a reversal; a close outside lowers them.
  -> a wick beyond the range, followed by a close back inside it.
* **Third candle - the distribution candle.** First target 50% of the range,
  second target the opposing end.
  -> the trade is held at most one HTF candle and targets the mid or the far side.
* **Trade the 3rd candle (conformational CRT).** The notes call this the
  simpler, higher-probability version for a beginner: wait for confirmation.
  -> the default variant enters only after the reclaim close.
* **Key times.** Purges are expected at 1, 3, 6, 8, 9 and 11 AM EST; the
  London and New York killzones are the tradable windows.
  -> an optional UTC hour filter, with the EST->UTC conversion documented.
* **Key levels.** The best CRTs form at higher-timeframe key levels, with the
  previous day's and previous week's high/low named explicitly.
  -> an optional filter that requires the purge to happen at a prior
  day/week extreme.

What is deliberately NOT here: draw on liquidity, narrative, market profiling,
orderflow, SMT divergence, orderblock/kiss-of-death entries as the notes define
them, and any discretion about "which CRT is the right one". Those decide which
CRTs a human would take, and a backtest that guesses at them would be inventing
the strategy rather than testing it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import metrics as mt
from .backtester import BacktestResult, _round_lots
from . import indicators as ind


@dataclass
class CRTConfig:
    """One mechanical CRT variant. Every field is a decision, not a default."""

    name: str = "crt"
    htf: str = "D"                  # "D" (daily range) or "4H" (four-hour range)
    target: str = "mid"             # "mid" = 50% of the range, "opposite" = far end
    entry_mode: str = "next_candle"  # "next_candle" = trade the 3rd candle at its open;
                                     # "retest" = trade the 3rd candle on a retest of the boundary;
                                     # "reclaim" = trade the 2nd candle as soon as it reclaims
    require_reclaim: bool = True    # False = enter on the purge itself (turtle soup)
    stop_buffer_atr: float = 0.25   # stop sits beyond the purge extreme
    max_setups_per_candle: int = 1  # one attempt per side per HTF candle
    max_bars_in_trade: Optional[int] = 96   # distribution must happen inside the next candle
    killzone_utc: Optional[Tuple[int, int]] = None
    require_key_level: bool = False
    key_level_atr: float = 0.25
    trend_filter: Optional[str] = None   # None | "ema200_daily" | "prior_week" | "prior_day"
    trend_ema_len: int = 200
    sessions_utc: Optional[Tuple[Tuple[int, int], ...]] = None   # e.g. ((7, 10), (12, 15))
    session_on: str = "entry"        # "entry" = the entry bar must sit in the window,
                                     # "purge" = the manipulation bar must sit in it
    h1_structure: bool = False       # only trade when the structure timeframe agrees
    h1_lookback: int = 3             # completed candles compared for the structure
    structure_tf: str = "1H"         # "1H" or "15M": the timeframe the structure is read on
    structure_source: str = "candle"  # "candle" = the three-candle HH/HL reading,
                                      # "engine" = the market structure engine (swings, BOS, CHoCH)
    initial_balance: float = 5000.0
    risk_per_trade: float = 0.005   # the notes' own simple plan uses 0.5%
    spread_usd: float = 0.30
    slippage_usd: float = 0.05
    commission_per_lot_per_side: float = 3.5
    contract_size: float = 100.0
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 50.0
    bar_minutes: int = 15

    def to_dict(self) -> dict:
        return asdict(self)


def build_htf(bars: pd.DataFrame, htf: str = "D") -> pd.DataFrame:
    """Aggregate M15 bars into daily or 4-hour candles (UTC boundaries)."""
    rule = {"D": "1D", "4H": "4h", "1H": "1h", "15M": "15min", "15MIN": "15min"}.get(htf.upper())
    if rule is None:
        raise ValueError(f"unsupported htf: {htf}")
    df = bars.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    out = (
        df.set_index("time")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    return out


def _prior_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """Prior day and prior week highs/lows, mapped onto each M15 bar."""
    df = bars.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    day = df.set_index("time").resample("1D").agg({"high": "max", "low": "min"}).dropna()
    day_prev = day.shift(1)
    week = df.set_index("time").resample("W-MON", label="left", closed="left").agg(
        {"high": "max", "low": "min"}
    ).dropna()
    week_prev = week.shift(1)
    out = df[["time"]].copy()
    key = df["time"].dt.floor("D")
    out["pdh"] = key.map(day_prev["high"]).to_numpy()
    out["pdl"] = key.map(day_prev["low"]).to_numpy()
    wk = (df["time"].dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
          .dt.tz_localize("UTC"))
    out["pwh"] = wk.map(week_prev["high"]).to_numpy()
    out["pwl"] = wk.map(week_prev["low"]).to_numpy()
    return out


def trend_state(bars: pd.DataFrame, kind: Optional[str], ema_len: int = 200) -> np.ndarray:
    """Per-M15-bar trend direction (+1 up, -1 down, 0 unknown), strictly causal.

    Every definition uses only *completed* higher-timeframe candles, so a bar
    never sees the candle it belongs to. That matters for the daily-range CRT,
    whose entry sits at the open of a day: the trend it is allowed to trade must
    be the one known before that day started.

    ``ema200_daily``  daily close above/below the EMA of daily closes, as of the
                      last completed day. Trend is 0 for the first ``ema_len``
                      days, and 0 is treated as "no agreement" by the filter.
    ``prior_week``    direction of the last completed weekly candle
                      (close vs open), weeks starting Monday UTC.
    ``prior_day``     direction of the last completed daily candle (close vs open).
    ``displacement_4h``  the same displacement reading on completed H4 candles: the
                      previous H4 candle's close against the candle before it.
    ``displacement_daily``  the previous completed daily candle's close against the
                      candle before it: above that candle's high = +1, below its
                      low = -1, inside its range = 0 (no trade). A close exactly
                      at the high or the low is not above/below, so it counts as
                      inside and blocks the day.
    """
    n = len(bars)
    if kind is None:
        return np.zeros(n)
    times = pd.to_datetime(bars["time"], utc=True)
    idx = bars.set_index(times)
    daily = idx.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                    "close": "last"}).dropna()
    if daily.empty:
        return np.zeros(n)

    if kind == "ema200_daily":
        ema = daily["close"].ewm(span=ema_len, adjust=False).mean()
        state = np.where(daily["close"] > ema, 1.0,
                         np.where(daily["close"] < ema, -1.0, 0.0))
        state = np.where(np.arange(len(daily)) < ema_len - 1, 0.0, state)
        prev = pd.Series(state, index=daily.index).shift(1)
        return times.dt.floor("D").map(prev).fillna(0.0).to_numpy(float)

    if kind == "prior_day":
        state = np.where(daily["close"] > daily["open"], 1.0,
                         np.where(daily["close"] < daily["open"], -1.0, 0.0))
        prev = pd.Series(state, index=daily.index).shift(1)
        return times.dt.floor("D").map(prev).fillna(0.0).to_numpy(float)

    if kind == "displacement_4h":
        h4 = build_htf(bars, "4H")
        state = np.where(
            h4["close"] > h4["high"].shift(1), 1.0,
            np.where(h4["close"] < h4["low"].shift(1), -1.0, 0.0))
        prev = pd.Series(state, index=pd.to_datetime(h4["time"], utc=True)).shift(1)
        h4_times = pd.to_datetime(h4["time"], utc=True).to_numpy()
        bar_h4 = np.searchsorted(h4_times, times.to_numpy(), side="right") - 1
        out = np.zeros(n)
        ok = bar_h4 - 1 >= 0
        vals = prev.to_numpy(float)
        out[ok] = vals[np.clip(bar_h4[ok] - 1, 0, None)]
        return np.nan_to_num(out)

    if kind == "displacement_daily":
        state = np.where(
            daily["close"] > daily["high"].shift(1), 1.0,
            np.where(daily["close"] < daily["low"].shift(1), -1.0, 0.0))
        prev = pd.Series(state, index=daily.index).shift(1)
        return times.dt.floor("D").map(prev).fillna(0.0).to_numpy(float)

    if kind == "prior_week":
        week = idx.resample("W-MON", label="left", closed="left").agg(
            {"open": "first", "close": "last"}).dropna()
        if week.empty:
            return np.zeros(n)
        state = np.where(week["close"] > week["open"], 1.0,
                         np.where(week["close"] < week["open"], -1.0, 0.0))
        prev = pd.Series(state, index=week.index).shift(1)
        wk = (times.dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
              .dt.tz_localize("UTC"))
        return wk.map(prev).fillna(0.0).to_numpy(float)

    raise ValueError(f"unknown trend_filter: {kind}")


def agrees(setup: Dict, state: np.ndarray) -> bool:
    """True when the setup's direction matches a per-bar state (+1 up, -1 down)."""
    s = float(state[int(setup["entry_index"])])
    if setup["direction"] == "long":
        return s > 0
    return s < 0


def in_session(setup: Dict, windows: Optional[Tuple[Tuple[int, int], ...]],
               on: str = "entry") -> bool:
    """True when the entry (or the purge) happens inside one of the UTC windows."""
    if not windows:
        return True
    hour = int(setup["purge_hour"] if on == "purge" else setup["entry_hour"])
    return any(start <= hour < end for start, end in windows)


def structure_state(bars: pd.DataFrame, tf: str = "1H", lookback: int = 3) -> np.ndarray:
    """Per-bar structure on ``tf``: +1 higher highs and higher lows, -1 lower, 0 neither.

    Plain reading of "structure": compare the last ``lookback`` *completed*
    candles of ``tf``. Strictly rising highs and strictly rising lows is
    bullish; strictly falling highs and strictly falling lows is bearish;
    anything else (including equal highs or lows) is neutral and blocks the
    trade. The candle the bar belongs to is never used, so there is no
    look-ahead.
    """
    n = len(bars)
    h1 = build_htf(bars, tf)
    highs = h1["high"].to_numpy(float)
    lows = h1["low"].to_numpy(float)
    state = np.zeros(len(h1))
    for i in range(lookback - 1, len(h1)):
        hi = highs[i - lookback + 1:i + 1]
        lo = lows[i - lookback + 1:i + 1]
        if np.all(np.diff(hi) > 0) and np.all(np.diff(lo) > 0):
            state[i] = 1.0
        elif np.all(np.diff(hi) < 0) and np.all(np.diff(lo) < 0):
            state[i] = -1.0
    times = pd.to_datetime(bars["time"], utc=True)
    h1_times = pd.to_datetime(h1["time"], utc=True).to_numpy()
    bar_h1 = np.searchsorted(h1_times, times.to_numpy(), side="right") - 1
    prev = bar_h1 - 1                      # the last completed H1 candle
    out = np.zeros(n)
    ok = prev >= 0
    out[ok] = state[prev[ok]]
    return out


def h1_structure_state(bars: pd.DataFrame, lookback: int = 3) -> np.ndarray:
    """Backwards-compatible wrapper: structure read on completed H1 candles."""
    return structure_state(bars, "1H", lookback)


def find_setups(bars: pd.DataFrame, cfg: CRTConfig) -> List[Dict]:
    """Scan the M15 bars and return every mechanical CRT setup."""
    bars = bars.reset_index(drop=True)
    times = pd.to_datetime(bars["time"], utc=True)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    open_ = bars["open"].to_numpy(float)
    atr = ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(float)
    hours = times.dt.hour.to_numpy()

    levels = _prior_levels(bars)
    pdh = levels["pdh"].to_numpy(float)
    pdl = levels["pdl"].to_numpy(float)
    pwh = levels["pwh"].to_numpy(float)
    pwl = levels["pwl"].to_numpy(float)

    htf = build_htf(bars, cfg.htf)
    htf_times = pd.to_datetime(htf["time"], utc=True).to_numpy()
    htf_high = htf["high"].to_numpy(float)
    htf_low = htf["low"].to_numpy(float)

    # which M15 bars belong to which HTF candle window
    bar_htf = np.searchsorted(htf_times, times.to_numpy(), side="right") - 1
    n_htf = len(htf_times)

    setups: List[Dict] = []
    for j in range(n_htf - 1):
        rng_high, rng_low = htf_high[j], htf_low[j]
        if not np.isfinite(rng_high) or not np.isfinite(rng_low) or rng_high <= rng_low:
            continue
        mid = (rng_high + rng_low) / 2.0
        idx = np.where(bar_htf == j + 1)[0]
        if len(idx) == 0:
            continue

        purged_high = purged_low = False
        extreme_high = extreme_low = None
        extreme_high_idx = extreme_low_idx = None
        setups_high = setups_low = 0

        # --- conformational CRT: the manipulation candle is finished, so the
        # third candle is the one to trade. Enter at its first bar.
        if cfg.entry_mode == "next_candle" and j + 2 < n_htf:
            nxt = np.where(bar_htf == j + 2)[0]
            if len(nxt):
                entry_idx = int(nxt[0])
                candle_close = htf["close"].to_numpy(float)[j + 1]
                candle_high = htf_high[j + 1]
                candle_low = htf_low[j + 1]
                atr_ref = atr[entry_idx] if np.isfinite(atr[entry_idx]) else np.nan
                manip = np.where(bar_htf == j + 1)[0]
                hi_idx = int(manip[np.argmax(high[manip])]) if len(manip) else entry_idx
                lo_idx = int(manip[np.argmin(low[manip])]) if len(manip) else entry_idx
                if np.isfinite(atr_ref) and atr_ref > 0:
                    if candle_high > rng_high and candle_close < rng_high:
                        stop = candle_high + cfg.stop_buffer_atr * atr_ref
                        target = mid if cfg.target == "mid" else rng_low
                        if stop > open_[entry_idx] and target < open_[entry_idx]:
                            setups.append(self_dict(cfg, "short", entry_idx, entry_idx - 1, times,
                                                    open_[entry_idx], stop, target, rng_high, rng_low,
                                                    hours, pdh[entry_idx], pdl[entry_idx],
                                                    pwh[entry_idx], pwl[entry_idx], atr_ref, j,
                                                    purge_idx=hi_idx))
                    if candle_low < rng_low and candle_close > rng_low:
                        stop = candle_low - cfg.stop_buffer_atr * atr_ref
                        target = mid if cfg.target == "mid" else rng_high
                        if stop < open_[entry_idx] and target > open_[entry_idx]:
                            setups.append(self_dict(cfg, "long", entry_idx, entry_idx - 1, times,
                                                    open_[entry_idx], stop, target, rng_high, rng_low,
                                                    hours, pdh[entry_idx], pdl[entry_idx],
                                                    pwh[entry_idx], pwl[entry_idx], atr_ref, j,
                                                    purge_idx=lo_idx))

        # --- conformational CRT with a retest entry ("kiss of death" reading):
        # the manipulation candle has purged and closed back inside; during the
        # third candle price returns to the range boundary, and that retest is
        # where the trade is taken.
        if cfg.entry_mode == "retest" and j + 2 < n_htf:
            manip = np.where(bar_htf == j + 1)[0]
            nxt = np.where(bar_htf == j + 2)[0]
            if len(manip) and len(nxt):
                c_high = htf_high[j + 1]
                c_low = htf_low[j + 1]
                c_close = htf["close"].to_numpy(float)[j + 1]
                hi_i = int(manip[np.argmax(high[manip])])
                lo_i = int(manip[np.argmin(low[manip])])
                bearish = c_high > rng_high and c_close < rng_high
                bullish = c_low < rng_low and c_close > rng_low
                done_long = done_short = False
                for k in nxt:
                    if not np.isfinite(atr[k]) or atr[k] <= 0:
                        continue
                    entry_idx = k + 1
                    if entry_idx >= len(bars):
                        break
                    if bearish and not done_short and high[k] >= rng_high:
                        stop = c_high + cfg.stop_buffer_atr * atr[k]
                        target = mid if cfg.target == "mid" else rng_low
                        if stop > open_[entry_idx] and target < open_[entry_idx]:
                            setups.append(self_dict(cfg, "short", entry_idx, k, times,
                                                    open_[entry_idx], stop, target, rng_high, rng_low,
                                                    hours, pdh[k], pdl[k], pwh[k], pwl[k], atr[k], j,
                                                    purge_idx=hi_i))
                            done_short = True
                    if bullish and not done_long and low[k] <= rng_low:
                        stop = c_low - cfg.stop_buffer_atr * atr[k]
                        target = mid if cfg.target == "mid" else rng_high
                        if stop < open_[entry_idx] and target > open_[entry_idx]:
                            setups.append(self_dict(cfg, "long", entry_idx, k, times,
                                                    open_[entry_idx], stop, target, rng_high, rng_low,
                                                    hours, pdh[k], pdl[k], pwh[k], pwl[k], atr[k], j,
                                                    purge_idx=lo_i))
                            done_long = True

        if cfg.entry_mode != "next_candle":
          for i in idx:
              if not np.isfinite(atr[i]) or atr[i] <= 0:
                  continue
              if high[i] > rng_high:
                  purged_high = True
                  if extreme_high is None or high[i] > extreme_high:
                      extreme_high = high[i]
                      extreme_high_idx = i
              if low[i] < rng_low:
                  purged_low = True
                  if extreme_low is None or low[i] < extreme_low:
                      extreme_low = low[i]
                      extreme_low_idx = i

              # --- bearish: purge above the range, then close back inside
              if (purged_high and setups_high < cfg.max_setups_per_candle
                      and (not cfg.require_reclaim or close[i] < rng_high)):
                  entry_idx = i + 1
                  if entry_idx < len(bars):
                      stop = extreme_high + cfg.stop_buffer_atr * atr[i]
                      target = mid if cfg.target == "mid" else rng_low
                      if stop > open_[entry_idx] and target < open_[entry_idx]:
                          setups.append(self_dict(cfg, "short", entry_idx, i, times, open_[entry_idx],
                                                  stop, target, rng_high, rng_low, hours,
                                                  pdh[i], pdl[i], pwh[i], pwl[i], atr[i], j,
                              purge_idx=extreme_high_idx))
                          setups_high += 1

              # --- bullish: purge below the range, then close back inside
              if (purged_low and setups_low < cfg.max_setups_per_candle
                      and (not cfg.require_reclaim or close[i] > rng_low)):
                  entry_idx = i + 1
                  if entry_idx < len(bars):
                      stop = extreme_low - cfg.stop_buffer_atr * atr[i]
                      target = mid if cfg.target == "mid" else rng_high
                      if stop < open_[entry_idx] and target > open_[entry_idx]:
                          setups.append(self_dict(cfg, "long", entry_idx, i, times, open_[entry_idx],
                                                  stop, target, rng_high, rng_low, hours,
                                                  pdh[i], pdl[i], pwh[i], pwl[i], atr[i], j,
                              purge_idx=extreme_low_idx))
                          setups_low += 1

    # filters that need the whole record
    trend = trend_state(bars, cfg.trend_filter, cfg.trend_ema_len)
    if not cfg.h1_structure:
        structure = np.zeros(len(bars))
    elif cfg.structure_source == "engine":
        from . import market_structure as ms
        structure = ms.direction_series(bars, cfg.structure_tf, ms.MSConfig())
    else:
        structure = structure_state(bars, cfg.structure_tf, cfg.h1_lookback)
    filtered = []
    for s in setups:
        if cfg.trend_filter and not agrees(s, trend):
            continue
        if cfg.h1_structure and not agrees(s, structure):
            continue
        if not in_session(s, cfg.sessions_utc, cfg.session_on):
            continue
        if cfg.killzone_utc is not None:
            start, end = cfg.killzone_utc
            purge_hour = int(s.get("purge_hour", s["entry_hour"]))
            if not (start <= purge_hour < end):
                continue
        if cfg.require_key_level:
            tol = cfg.key_level_atr * s["atr"]
            if s["direction"] == "short":
                refs = [v for v in (s["pwh"], s["pdh"]) if v is not None]
                near = min((abs(s["range_high"] - v) for v in refs), default=float("inf"))
            else:
                refs = [v for v in (s["pwl"], s["pdl"]) if v is not None]
                near = min((abs(s["range_low"] - v) for v in refs), default=float("inf"))
            if not (near <= tol):
                continue
        filtered.append(s)
    return filtered


def self_dict(cfg, direction, entry_idx, signal_idx, times, entry_ref, stop, target,
              rng_high, rng_low, hours, pdh, pdl, pwh, pwl, atr, htf_index,
              purge_idx=None) -> Dict:
    purge_idx = signal_idx if purge_idx is None else purge_idx
    return {
        "direction": direction,
        "purge_time": str(times.iloc[purge_idx]),
        "purge_hour": int(hours[purge_idx]),
        "entry_index": int(entry_idx),
        "signal_index": int(signal_idx),
        "signal_time": str(times.iloc[signal_idx]),
        "entry_time": str(times.iloc[entry_idx]),
        "entry_hour": int(hours[entry_idx]),
        "entry_price": float(entry_ref),
        "stop": float(stop),
        "target": float(target),
        "range_high": float(rng_high),
        "range_low": float(rng_low),
        "atr": float(atr),
        "htf_index": int(htf_index),
        "pdh": float(pdh) if np.isfinite(pdh) else None,
        "pdl": float(pdl) if np.isfinite(pdl) else None,
        "pwh": float(pwh) if np.isfinite(pwh) else None,
        "pwl": float(pwl) if np.isfinite(pwl) else None,
    }


def apply_rr(setups: List[Dict], rr: float, inside_range: bool = False) -> List[Dict]:
    """Replace each setup's target with a fixed multiple of its own stop distance.

    Risk is entry to stop as the setup already defines it (stop beyond the
    manipulation candle's extreme plus the ATR buffer). The target becomes
    entry +/- rr * risk, replacing the mid-range or opposite-end target. The
    multiple is measured from the signal bar's open; the actual fill carries
    spread and slippage, so a realised win is slightly under rr and a loss
    slightly over 1R, which is what the R column will show.

    With ``inside_range`` the trade is only kept when that target still lies
    inside the CRT range (between the range low and the range high), which is
    the reading "the range limits how far the trade can run".
    """
    out = []
    for s in setups:
        entry = float(s["entry_price"])
        risk = abs(entry - float(s["stop"]))
        s2 = dict(s)
        s2["target"] = entry + rr * risk if s["direction"] == "long" else entry - rr * risk
        s2["rr"] = rr
        if inside_range:
            lo, hi = float(s["range_low"]), float(s["range_high"])
            if not (lo <= s2["target"] <= hi):
                continue
        out.append(s2)
    return out


def run_crt_backtest(bars: pd.DataFrame, cfg: CRTConfig,
                     setups: Optional[List[Dict]] = None) -> BacktestResult:
    """Event loop for the CRT setups, with the same cost model as the ML backtester."""
    bars = bars.reset_index(drop=True)
    setups = find_setups(bars, cfg) if setups is None else setups
    by_entry = {}
    for s in setups:
        by_entry.setdefault(s["entry_index"], []).append(s)

    open_ = bars["open"].to_numpy(float)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)

    balance = cfg.initial_balance
    pos = None
    trades = []
    eq_t, eq_v = [], []
    skipped = {"no_setup": 0, "already_open": 0, "lot_too_small": 0}

    for i in range(len(bars)):
        if pos is not None:
            exit_price = reason = None
            if pos["direction"] == "long":
                if open_[i] <= pos["stop"]:
                    exit_price, reason = open_[i], "gap_stop"
                elif open_[i] >= pos["target"]:
                    exit_price, reason = open_[i], "gap_target"
                elif low[i] <= pos["stop"] and high[i] >= pos["target"]:
                    exit_price, reason = pos["stop"], "stop_same_bar"
                elif low[i] <= pos["stop"]:
                    exit_price, reason = pos["stop"], "stop"
                elif high[i] >= pos["target"]:
                    exit_price, reason = pos["target"], "target"
            else:
                if open_[i] >= pos["stop"]:
                    exit_price, reason = open_[i], "gap_stop"
                elif open_[i] <= pos["target"]:
                    exit_price, reason = open_[i], "gap_target"
                elif high[i] >= pos["stop"] and low[i] <= pos["target"]:
                    exit_price, reason = pos["stop"], "stop_same_bar"
                elif high[i] >= pos["stop"]:
                    exit_price, reason = pos["stop"], "stop"
                elif low[i] <= pos["target"]:
                    exit_price, reason = pos["target"], "target"

            if exit_price is None and cfg.max_bars_in_trade is not None:
                if i - pos["entry_index"] >= cfg.max_bars_in_trade:
                    exit_price, reason = close[i], "time_exit"

            if exit_price is not None:
                fill = exit_price if pos["direction"] == "long" else exit_price + cfg.spread_usd
                fill += -cfg.slippage_usd if pos["direction"] == "long" else cfg.slippage_usd
                gross = (fill - pos["entry"]) * cfg.contract_size * pos["lots"]
                if pos["direction"] == "short":
                    gross = (pos["entry"] - fill) * cfg.contract_size * pos["lots"]
                commission = cfg.commission_per_lot_per_side * 2 * pos["lots"]
                pnl = gross - commission
                balance += pnl
                trades.append({
                    "entry_time": pos["entry_time"], "exit_time": bars["time"].iloc[i],
                    "direction": pos["direction"], "entry_price": round(pos["entry"], 5),
                    "exit_price": round(fill, 5), "stop": round(pos["stop"], 5),
                    "target": round(pos["target"], 5), "lots": pos["lots"],
                    "gross": round(gross, 2), "commission": round(commission, 2),
                    "swap": 0.0,
                    "costs": round(commission + cfg.spread_usd * cfg.contract_size * pos["lots"], 2),
                    "pnl": round(pnl, 2),
                    "r_multiple": round(pnl / pos["risk_amount"], 3) if pos["risk_amount"] else None,
                    "bars_held": int(i - pos["entry_index"]),
                    "exit_reason": reason,
                    "setup_time": pos["setup_time"],
                })
                pos = None

        if pos is None and i in by_entry:
            candidates = by_entry[i]
            s = candidates[0]
            stop_distance = abs(s["stop"] - open_[i])
            if stop_distance <= 0:
                skipped["no_setup"] += 1
            else:
                risk_amount = balance * cfg.risk_per_trade
                lots = _round_lots(risk_amount / (stop_distance * cfg.contract_size),
                                   cfg.lot_step, cfg.min_lot, cfg.max_lot)
                if lots <= 0:
                    skipped["lot_too_small"] += 1
                else:
                    if s["direction"] == "long":
                        entry = open_[i] + cfg.spread_usd + cfg.slippage_usd
                    else:
                        entry = open_[i] - cfg.slippage_usd
                    pos = {
                        "direction": s["direction"], "entry": entry, "stop": s["stop"],
                        "target": s["target"], "lots": lots, "entry_index": i,
                        "entry_time": bars["time"].iloc[i], "risk_amount": risk_amount,
                        "setup_time": s["signal_time"],
                    }
        elif pos is not None and i in by_entry:
            skipped["already_open"] += 1

        unreal = 0.0
        if pos is not None:
            mark = close[i] if pos["direction"] == "long" else close[i] + cfg.spread_usd
            unreal = (mark - pos["entry"]) * cfg.contract_size * pos["lots"]
            if pos["direction"] == "short":
                unreal = (pos["entry"] - mark) * cfg.contract_size * pos["lots"]
        eq_t.append(bars["time"].iloc[i])
        eq_v.append(balance + unreal)

    # anything still open when the data ends is closed at the last close and
    # reported as open-at-end, never silently dropped
    if pos is not None:
        exit_price = float(close[-1])
        fill = exit_price if pos["direction"] == "long" else exit_price + cfg.spread_usd
        fill += -cfg.slippage_usd if pos["direction"] == "long" else cfg.slippage_usd
        gross = (fill - pos["entry"]) * cfg.contract_size * pos["lots"]
        if pos["direction"] == "short":
            gross = (pos["entry"] - fill) * cfg.contract_size * pos["lots"]
        commission = cfg.commission_per_lot_per_side * 2 * pos["lots"]
        pnl = gross - commission
        balance += pnl
        trades.append({
            "entry_time": pos["entry_time"], "exit_time": bars["time"].iloc[-1],
            "direction": pos["direction"], "entry_price": round(pos["entry"], 5),
            "exit_price": round(fill, 5), "stop": round(pos["stop"], 5),
            "target": round(pos["target"], 5), "lots": pos["lots"],
            "gross": round(gross, 2), "commission": round(commission, 2), "swap": 0.0,
            "costs": round(commission + cfg.spread_usd * cfg.contract_size * pos["lots"], 2),
            "pnl": round(pnl, 2),
            "r_multiple": round(pnl / pos["risk_amount"], 3) if pos["risk_amount"] else None,
            "bars_held": int(len(bars) - 1 - pos["entry_index"]),
            "exit_reason": "open_at_end",
            "setup_time": pos["setup_time"],
        })
        eq_v[-1] = balance
        pos = None

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame({"time": eq_t, "equity": eq_v})
    stats = mt.compute_metrics(equity_df, trades_df, cfg.initial_balance, cfg.bar_minutes)
    stats["setups_found"] = len(setups)
    stats["skipped"] = skipped
    return BacktestResult(trades=trades_df, equity=equity_df, metrics=stats,
                          config=cfg.to_dict(), signals_used=len(setups),
                          entries_skipped=skipped)
