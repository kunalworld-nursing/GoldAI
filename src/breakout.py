"""M5 break entries: trade the BOS or the CHoCH itself, no CRT range needed.

Sahil's ruleset:

* bias: the daily displacement rule (previous completed daily close above the
  prior daily candle's high = buys only, below its low = sells only, inside = no
  trade);
* structure: H1 from the market structure engine (HH/HL/LH/LL with BOS/CHoCH);
* entry: an M5 BOS or CHoCH in the direction of the break, only when it agrees
  with the H1 structure and the daily bias;
* stop: beyond the swing that was broken, on the far side of the trade, plus a
  fixed 0.25 ATR buffer. A long that breaks a swing high stops 0.25 ATR below
  that swing high; a short that breaks a swing low stops 0.25 ATR above it.
  This is the literal reading of "beyond the swing that was broken" and it is
  the same buffer the CRT ruleset uses;
* target 2.5R, no candle limit, 0.5% risk, the same cost model as everything else.

Every entry is at the open of the bar *after* the break, because the break is
only known once its bar has closed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import crt
from . import market_structure as ms


def build_setups(bars: pd.DataFrame, ms_cfg: Optional[ms.MSConfig] = None,
                 buffer_atr: float = 0.25, rr: float = 2.5,
                 sessions: Optional[Sequence[Tuple[int, int]]] = None) -> Dict:
    """All M5 break entries, with the flags the filters need attached to each.

    Returns a dict with ``setups`` (already carrying ``trigger``, ``h1_ok``,
    ``bias_ok``, ``session_ok``) and ``funnel`` counts, so the runner can filter
    the same list several ways without recomputing the structure.
    """
    ms_cfg = ms_cfg or ms.MSConfig()
    bars = bars.reset_index(drop=True)
    series = ms.structure_series(bars, ms_cfg, "5M")
    h1_dir = ms.direction_series(bars, "1H", ms_cfg)
    bias = crt.trend_state(bars, "displacement_daily")
    atr = series["atr"].to_numpy(float)
    open_ = bars["open"].to_numpy(float)
    times = pd.to_datetime(bars["time"], utc=True)
    hours = times.dt.hour.to_numpy()

    bos_dir = series["bos_dir"].to_numpy(int)
    bos_lvl = series["bos_level"].to_numpy(float)
    ch_dir = series["choch_dir"].to_numpy(int)
    ch_lvl = series["choch_level"].to_numpy(float)

    setups: List[Dict] = []
    for t in range(len(bars) - 1):
        for kind, direction, level in (("BOS", bos_dir[t], bos_lvl[t]),
                                       ("CHoCH", ch_dir[t], ch_lvl[t])):
            if direction == 0 or not np.isfinite(level) or not np.isfinite(atr[t]) or atr[t] <= 0:
                continue
            entry_idx = t + 1
            entry = float(open_[entry_idx])
            buf = buffer_atr * float(atr[t])
            if direction > 0:
                stop = float(level) - buf
                if stop >= entry:
                    continue
                target = entry + rr * (entry - stop)
            else:
                stop = float(level) + buf
                if stop <= entry:
                    continue
                target = entry - rr * (stop - entry)
            setups.append({
                "direction": "long" if direction > 0 else "short",
                "trigger": kind,
                "signal_index": t,
                "signal_time": str(times.iloc[t]),
                "entry_index": entry_idx,
                "entry_time": str(times.iloc[entry_idx]),
                "entry_price": entry,
                "stop": stop,
                "target": target,
                "atr": float(atr[t]),
                "broken_level": float(level),
                "h1_ok": bool(h1_dir[t] == direction),
                "bias_ok": bool(bias[t] == direction),
                "entry_hour": int(hours[entry_idx]),
                "session_ok": bool(sessions is None or any(
                    a <= int(hours[entry_idx]) < b for a, b in sessions)),
                "range_high": float(level),
                "range_low": float(level),
                "purge_hour": int(hours[entry_idx]),
                "htf_index": 0,
            })
    funnel = {
        "raw": len(setups),
        "h1_agrees": sum(1 for s in setups if s["h1_ok"]),
        "bias_agrees": sum(1 for s in setups if s["bias_ok"]),
        "both_agree": sum(1 for s in setups if s["h1_ok"] and s["bias_ok"]),
        "both_agree_and_session": sum(1 for s in setups
                                      if s["h1_ok"] and s["bias_ok"] and s["session_ok"]),
        "bos": sum(1 for s in setups if s["trigger"] == "BOS"),
        "choch": sum(1 for s in setups if s["trigger"] == "CHoCH"),
    }
    return {"setups": setups, "funnel": funnel}


def build_daily_reclaim_setups(bars: pd.DataFrame, ms_cfg: Optional[ms.MSConfig] = None,
                               sessions: Optional[Sequence[Tuple[int, int]]] = None,
                               buffer_atr: float = 0.25, rr: float = 2.5) -> Dict:
    """The CRT setup read on completed daily candles, entered on M5 the next day.

    A setup exists on day D when that completed daily candle wicks beyond the
    previous completed daily candle's high or low and closes back inside that
    previous range. The setup is valid for the following calendar day only
    (day D+1), which is the earliest day the completed candle can be acted on;
    it does not carry into a second day. The entry is the first M5 bar of day
    D+1 whose hour falls inside a session window, at that bar's open.

    The stop sits 0.25 *daily* ATR beyond the purge candle's extreme, because
    the candle being traded is a daily one. The target is 2.5R.
    """
    ms_cfg = ms_cfg or ms.MSConfig()
    bars = bars.reset_index(drop=True)
    times = pd.to_datetime(bars["time"], utc=True)
    day = times.dt.floor("D")
    daily = (bars.assign(day=day).groupby("day")
             .agg(open=("open", "first"), high=("high", "max"),
                  low=("low", "min"), close=("close", "last")).reset_index())
    d_idx = daily["day"].to_numpy()
    hi = daily["high"].to_numpy(float)
    lo = daily["low"].to_numpy(float)
    cl = daily["close"].to_numpy(float)
    # daily ATR, computed causally from completed daily candles
    tr = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - cl[:-1]),
                                                np.abs(lo[1:] - cl[:-1])))
    atr = np.full(len(daily), np.nan)
    if len(tr) >= 14:
        atr[14] = tr[:14].mean()
        for i in range(15, len(daily)):
            atr[i] = (atr[i - 1] * 13 + tr[i - 1]) / 14.0

    h1_dir = ms.direction_series(bars, "1H", ms_cfg)
    bias = crt.trend_state(bars, "displacement_daily")
    open_ = bars["open"].to_numpy(float)
    hours = times.dt.hour.to_numpy()
    bar_day = day.to_numpy()
    # day -> bar indices, built once; scanning 770k bars per day would be quadratic
    from collections import defaultdict
    day_bars = defaultdict(list)
    for i, d0 in enumerate(bar_day):
        day_bars[d0].append(i)
    day_bars = {k: np.asarray(v, dtype=int) for k, v in day_bars.items()}

    setups: List[Dict] = []
    funnel = {"raw": 0, "with_entry_bar": 0, "bias_ok": 0, "h1_ok": 0, "both_ok": 0}
    for d in range(1, len(daily) - 1):
        prev_hi, prev_lo = hi[d - 1], lo[d - 1]
        bearish = hi[d] > prev_hi and cl[d] < prev_hi
        bullish = lo[d] < prev_lo and cl[d] > prev_lo
        if not (bearish or bullish):
            continue
        if not np.isfinite(atr[d]) or atr[d] <= 0:
            continue
        funnel["raw"] += 1
        direction = "short" if bearish else "long"
        next_day = d_idx[d + 1]
        idxs = day_bars.get(next_day)
        if idxs is None or not len(idxs):
            continue
        cand = np.array([i for i in idxs
                         if any(a <= hours[i] < b for a, b in (sessions or ((0, 24),)))],
                        dtype=int)
        if not len(cand):
            continue
        entry_idx = int(cand[0])
        entry = float(open_[entry_idx])
        buf = buffer_atr * float(atr[d])
        if direction == "short":
            stop = float(hi[d]) + buf
            if stop <= entry:
                continue
            target = entry - rr * (stop - entry)
        else:
            stop = float(lo[d]) - buf
            if stop >= entry:
                continue
            target = entry + rr * (entry - stop)
        funnel["with_entry_bar"] += 1
        d_sign = 1 if direction == "long" else -1
        bias_ok = bool(bias[entry_idx] == d_sign)
        h1_ok = bool(h1_dir[entry_idx] == d_sign)
        funnel["bias_ok"] += int(bias_ok)
        funnel["h1_ok"] += int(h1_ok)
        funnel["both_ok"] += int(bias_ok and h1_ok)
        setups.append({
            "direction": direction, "trigger": "DAILY_RECLAIM",
            "signal_index": int(day_bars[d_idx[d]][-1]) if d_idx[d] in day_bars else 0,
            "signal_time": str(d_idx[d]),
            "entry_index": entry_idx, "entry_time": str(times.iloc[entry_idx]),
            "entry_price": entry, "stop": stop, "target": target,
            "atr": float(atr[d]), "daily_atr": float(atr[d]),
            "broken_level": float(hi[d] if bearish else lo[d]),
            "h1_ok": h1_ok, "bias_ok": bias_ok,
            "entry_hour": int(hours[entry_idx]),
            "session_ok": True,
            "range_high": float(hi[d]), "range_low": float(lo[d]),
            "purge_hour": int(hours[entry_idx]), "htf_index": d,
        })
    return {"setups": setups, "funnel": funnel}


def select(setups: List[Dict], trigger: str = "both", use_h1: bool = True,
           use_bias: bool = True, use_session: bool = False) -> List[Dict]:
    out = []
    for s in setups:
        if trigger != "both" and s["trigger"] != trigger:
            continue
        if use_h1 and not s["h1_ok"]:
            continue
        if use_bias and not s["bias_ok"]:
            continue
        if use_session and not s["session_ok"]:
            continue
        out.append(s)
    return out
