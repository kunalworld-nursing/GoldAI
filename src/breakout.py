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
