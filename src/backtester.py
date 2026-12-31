"""Event-driven M15 backtester for GoldAI (master prompt section 5).

Execution model, stated up front because every number depends on it:

* **Bid prices.** HistData M15 bars are bid quotes. The ask is modelled as
  ``bid + spread``. A long enters at the ask and exits at the bid; a short
  enters at the bid and exits at the ask. That is the only place spread is
  applied, and it always works against the position.
* **Next-bar execution.** A signal is produced from a *completed* bar t and
  filled at the open of bar t+1. No decision ever uses the bar it is filled
  in, and no decision uses any later bar.
* **One position at a time**, by default.
* **Same-candle SL and TP.** If a bar's range touches both the stop and the
  target, the stop is assumed to have been hit first (the worse outcome).
  OHLC bars cannot tell us the real order; this is the conservative reading.
* **Gaps.** If a bar opens beyond the stop, the fill is at the open, not at
  the stop level.
* **Costs.** Spread, slippage (per side), commission (per lot per side) and
  optional overnight swap. Swap defaults to zero because the exact broker
  schedule is not known here; the report says so rather than inventing it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from . import metrics as mt
from .labeling import CLASS_BUY, CLASS_HOLD, CLASS_SELL


@dataclass
class BacktestConfig:
    initial_balance: float = 5000.0
    risk_per_trade: float = 0.0025
    sl_atr: float = 2.0
    tp_atr: float = 3.0
    spread_usd: float = 0.30
    max_spread_usd: float = 0.60
    commission_per_lot_per_side: float = 3.5
    slippage_usd: float = 0.05
    swap_per_lot_per_night: float = 0.0
    contract_size: float = 100.0
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 50.0
    max_positions: int = 1
    session_start_hour_utc: int = 0
    session_end_hour_utc: int = 24
    probability_threshold: float = 0.60
    close_at_session_end: bool = False
    close_open_at_end: bool = True
    bar_minutes: int = 15

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    metrics: Dict
    config: Dict
    signals_used: int = 0
    entries_skipped: Dict[str, int] = field(default_factory=dict)


def make_signals(data: pd.DataFrame, proba: pd.DataFrame, atr: pd.Series,
                 threshold: float = 0.60) -> pd.DataFrame:
    """Turn model probabilities into per-bar signals.

    ``pred`` is the most likely class, ``proba`` its probability and ``atr``
    the ATR at that bar (used for stop and target distance).  A row whose top
    probability is below ``threshold`` is flattened to HOLD so the backtester
    does not trade it.
    """
    proba = proba.reset_index(drop=True)
    pred = proba[["SELL", "HOLD", "BUY"]].to_numpy().argmax(axis=1)
    conf = proba[["SELL", "HOLD", "BUY"]].to_numpy().max(axis=1)
    pred = np.where(conf >= threshold, pred, CLASS_HOLD)
    return pd.DataFrame(
        {
            "time": pd.to_datetime(data["time"], utc=True).reset_index(drop=True),
            "pred": pred.astype(int),
            "proba": conf,
            "atr": np.asarray(atr, dtype=float),
        }
    )


def _round_lots(lots: float, step: float, min_lot: float, max_lot: float) -> float:
    if not np.isfinite(lots) or lots <= 0:
        return 0.0
    stepped = np.floor(lots / step) * step
    stepped = round(stepped, 8)
    if stepped < min_lot:
        return 0.0
    return float(min(stepped, max_lot))


def run_backtest(bars: pd.DataFrame, signals: pd.DataFrame, cfg: BacktestConfig) -> BacktestResult:
    """Run the event loop and return trades, the equity curve and metrics."""
    bars = bars.reset_index(drop=True)
    sig = signals.set_index("time")

    times = pd.to_datetime(bars["time"], utc=True).to_numpy()
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)

    sig_pred = sig["pred"].reindex(pd.to_datetime(bars["time"], utc=True)).to_numpy()
    sig_proba = sig["proba"].reindex(pd.to_datetime(bars["time"], utc=True)).to_numpy()
    sig_atr = sig["atr"].reindex(pd.to_datetime(bars["time"], utc=True)).to_numpy()

    balance = cfg.initial_balance
    pos = None
    trades = []
    equity_ts, equity_vals = [], []
    skipped = {"below_threshold": 0, "hold": 0, "no_atr": 0, "outside_session": 0,
               "spread_filter": 0, "lot_too_small": 0, "already_open": 0}

    hours = pd.to_datetime(bars["time"], utc=True).dt.hour.to_numpy()

    for i in range(len(bars)):
        # ---- manage an open position on this bar -------------------------
        if pos is not None:
            exit_price = None
            reason = None
            if pos["direction"] == "long":
                if o[i] <= pos["sl"]:
                    exit_price, reason = o[i], "gap_stop"
                elif o[i] >= pos["tp"]:
                    exit_price, reason = o[i], "gap_target"
                elif l[i] <= pos["sl"] and h[i] >= pos["tp"]:
                    exit_price, reason = pos["sl"], "stop_same_bar"
                elif l[i] <= pos["sl"]:
                    exit_price, reason = pos["sl"], "stop"
                elif h[i] >= pos["tp"]:
                    exit_price, reason = pos["tp"], "target"
            else:
                if o[i] >= pos["sl"]:
                    exit_price, reason = o[i], "gap_stop"
                elif o[i] <= pos["tp"]:
                    exit_price, reason = o[i], "gap_target"
                elif h[i] >= pos["sl"] and l[i] <= pos["tp"]:
                    exit_price, reason = pos["sl"], "stop_same_bar"
                elif h[i] >= pos["sl"]:
                    exit_price, reason = pos["sl"], "stop"
                elif l[i] <= pos["tp"]:
                    exit_price, reason = pos["tp"], "target"

            if cfg.close_at_session_end and exit_price is None:
                if not (cfg.session_start_hour_utc <= hours[i] < cfg.session_end_hour_utc):
                    exit_price, reason = c[i], "session_close"

            if exit_price is not None:
                # bid/ask: a long exits at the bid (no spread), a short pays the spread
                fill = exit_price if pos["direction"] == "long" else exit_price + cfg.spread_usd
                fill += -cfg.slippage_usd if pos["direction"] == "long" else cfg.slippage_usd
                gross = (fill - pos["entry"]) * cfg.contract_size * pos["lots"]
                if pos["direction"] == "short":
                    gross = (pos["entry"] - fill) * cfg.contract_size * pos["lots"]
                commission = cfg.commission_per_lot_per_side * 2 * pos["lots"]
                nights = max(0, int((bars["time"].iloc[i] - pos["entry_time"]).total_seconds() // 86400))
                swap = cfg.swap_per_lot_per_night * pos["lots"] * nights
                pnl = gross - commission + swap
                balance += pnl
                trades.append(
                    {
                        "entry_time": pos["entry_time"],
                        "exit_time": bars["time"].iloc[i],
                        "direction": pos["direction"],
                        "entry_price": round(pos["entry"], 5),
                        "exit_price": round(fill, 5),
                        "sl": round(pos["sl"], 5),
                        "tp": round(pos["tp"], 5),
                        "lots": pos["lots"],
                        "gross": round(gross, 2),
                        "commission": round(commission, 2),
                        "swap": round(swap, 2),
                        "costs": round(commission + cfg.spread_usd * cfg.contract_size * pos["lots"] + abs(swap), 2),
                        "pnl": round(pnl, 2),
                        "r_multiple": round(pnl / pos["risk_amount"], 3) if pos["risk_amount"] else None,
                        "bars_held": int(i - pos["entry_index"]),
                        "exit_reason": reason,
                        "signal_proba": pos["proba"],
                    }
                )
                pos = None

        # ---- look for an entry: signal from the previous completed bar ----
        if pos is None and i > 0:
            pred = sig_pred[i - 1]
            proba = sig_proba[i - 1]
            atr_val = sig_atr[i - 1]
            if pred == CLASS_HOLD or np.isnan(pred):
                skipped["hold"] += 1
            elif not np.isfinite(atr_val) or atr_val <= 0:
                skipped["no_atr"] += 1
            elif not (cfg.session_start_hour_utc <= hours[i] < cfg.session_end_hour_utc):
                skipped["outside_session"] += 1
            elif cfg.spread_usd > cfg.max_spread_usd:
                skipped["spread_filter"] += 1
            else:
                direction = "long" if pred == CLASS_BUY else "short"
                stop_distance = cfg.sl_atr * atr_val
                target_distance = cfg.tp_atr * atr_val
                risk_amount = balance * cfg.risk_per_trade
                lots = _round_lots(
                    risk_amount / (stop_distance * cfg.contract_size),
                    cfg.lot_step, cfg.min_lot, cfg.max_lot,
                )
                if lots <= 0:
                    skipped["lot_too_small"] += 1
                else:
                    if direction == "long":
                        entry = o[i] + cfg.spread_usd + cfg.slippage_usd
                        sl = entry - stop_distance
                        tp = entry + target_distance
                    else:
                        entry = o[i] - cfg.slippage_usd
                        sl = entry + stop_distance
                        tp = entry - target_distance
                    pos = {
                        "direction": direction,
                        "entry": entry,
                        "sl": sl,
                        "tp": tp,
                        "lots": lots,
                        "entry_time": bars["time"].iloc[i],
                        "entry_index": i,
                        "risk_amount": risk_amount,
                        "proba": float(proba),
                    }

        # ---- mark-to-market equity ---------------------------------------
        unrealised = 0.0
        if pos is not None:
            mark = c[i] if pos["direction"] == "long" else c[i] + cfg.spread_usd
            unrealised = (mark - pos["entry"]) * cfg.contract_size * pos["lots"]
            if pos["direction"] == "short":
                unrealised = (pos["entry"] - mark) * cfg.contract_size * pos["lots"]
        equity_ts.append(bars["time"].iloc[i])
        equity_vals.append(balance + unrealised)

    # Any position still open when the data ends is closed at the last close,
    # so its PnL is reported instead of silently disappearing.
    if pos is not None and cfg.close_open_at_end and len(bars):
        i = len(bars) - 1
        fill = c[i] if pos["direction"] == "long" else c[i] + cfg.spread_usd
        fill += -cfg.slippage_usd if pos["direction"] == "long" else cfg.slippage_usd
        gross = (fill - pos["entry"]) * cfg.contract_size * pos["lots"]
        if pos["direction"] == "short":
            gross = (pos["entry"] - fill) * cfg.contract_size * pos["lots"]
        commission = cfg.commission_per_lot_per_side * 2 * pos["lots"]
        nights = max(0, int((bars["time"].iloc[i] - pos["entry_time"]).total_seconds() // 86400))
        swap = cfg.swap_per_lot_per_night * pos["lots"] * nights
        pnl = gross - commission + swap
        balance += pnl
        trades.append(
            {
                "entry_time": pos["entry_time"], "exit_time": bars["time"].iloc[i],
                "direction": pos["direction"], "entry_price": round(pos["entry"], 5),
                "exit_price": round(fill, 5), "sl": round(pos["sl"], 5), "tp": round(pos["tp"], 5),
                "lots": pos["lots"], "gross": round(gross, 2), "commission": round(commission, 2),
                "swap": round(swap, 2),
                "costs": round(commission + cfg.spread_usd * cfg.contract_size * pos["lots"] + abs(swap), 2),
                "pnl": round(pnl, 2),
                "r_multiple": round(pnl / pos["risk_amount"], 3) if pos["risk_amount"] else None,
                "bars_held": int(i - pos["entry_index"]), "exit_reason": "end_of_data",
                "signal_proba": pos["proba"],
            }
        )
        equity_vals[-1] = balance
        pos = None

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame({"time": equity_ts, "equity": equity_vals})
    stats = mt.compute_metrics(equity_df, trades_df, cfg.initial_balance, cfg.bar_minutes)
    return BacktestResult(
        trades=trades_df,
        equity=equity_df,
        metrics=stats,
        config=cfg.to_dict(),
        signals_used=int(np.sum(~np.isnan(sig_pred))),
        entries_skipped=skipped,
    )
