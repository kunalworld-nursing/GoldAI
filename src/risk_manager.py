"""Prop-firm risk simulation for GoldAI (master prompt section 6).

These numbers are **simulation inputs**, not a statement of FundedNext's
current rules. The account terms must be checked against the firm's own
documents before anything is traded; this module exists so that a research
backtest can be stopped the way a real account would be.

The model, in one paragraph. A trading day starts at a configurable local
time in a configurable timezone. At that moment the day's starting equity is
recorded and the daily loss budget is recomputed from it. The daily loss
limit is a percentage of that starting equity; the overall loss limit is a
percentage of the *initial* balance and its baseline is never reset. Internal
stops are tighter limits this project imposes on itself so it stops well
before the firm's line. Both the official limits and the internal stops lock
trading; a lock is recorded in the breach log with the time, the equity and
the threshold that was crossed.

Floating P/L is included: the checks run on equity (balance + open P/L), not
on closed balance, because a prop firm measures drawdown on equity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class RiskConfig:
    initial_balance: float = 5000.0
    daily_loss_limit_pct: float = 0.04
    overall_loss_limit_pct: float = 0.08
    internal_daily_stop_pct: float = 0.01
    internal_overall_stop_pct: float = 0.04
    max_positions: int = 1
    min_risk_per_trade: float = 0.001
    max_risk_per_trade: float = 0.005
    reset_hour_local: int = 0
    reset_timezone: str = "UTC"
    max_daily_loss_abs: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RiskState:
    day_start_equity: float
    day_id: str
    daily_locked: bool = False
    overall_locked: bool = False
    lock_reason: Optional[str] = None
    breaches: List[Dict] = field(default_factory=list)
    days_traded: int = 0
    days_locked: int = 0
    worst_daily_loss_pct: float = 0.0
    worst_overall_dd_pct: float = 0.0


class RiskManager:
    """Day-by-day prop-firm risk state machine."""

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.initial_balance = cfg.initial_balance
        self.overall_floor = cfg.initial_balance * (1.0 - cfg.overall_loss_limit_pct)
        self.internal_overall_floor = cfg.initial_balance * (1.0 - cfg.internal_overall_stop_pct)
        self.state: Optional[RiskState] = None
        # Tracked across the whole run, not per day.
        self.worst_daily_loss_pct = 0.0
        self.worst_overall_dd_pct = 0.0

    # -- helpers -----------------------------------------------------------
    def day_id(self, ts: pd.Timestamp) -> str:
        """The trading day a timestamp belongs to, after the reset offset."""
        local = pd.Timestamp(ts)
        if local.tzinfo is None:
            local = local.tz_localize("UTC")
        local = local.tz_convert(self.cfg.reset_timezone)
        shifted = local - pd.Timedelta(hours=self.cfg.reset_hour_local)
        return shifted.strftime("%Y-%m-%d")

    def daily_limits(self, day_start_equity: float) -> Dict[str, float]:
        return {
            "daily_loss_limit_abs": day_start_equity * self.cfg.daily_loss_limit_pct,
            "internal_daily_stop_abs": day_start_equity * self.cfg.internal_daily_stop_pct,
            "overall_floor": self.overall_floor,
            "internal_overall_floor": self.internal_overall_floor,
        }

    # -- lifecycle ---------------------------------------------------------
    def start_day(self, ts: pd.Timestamp, equity: float) -> RiskState:
        did = self.day_id(ts)
        if self.state is not None and self.state.day_id == did:
            return self.state
        if self.state is not None:
            self.state.days_traded += 1
            if self.state.daily_locked:
                self.state.days_locked += 1
        self.state = RiskState(day_start_equity=float(equity), day_id=did)
        return self.state

    def update(self, ts: pd.Timestamp, equity: float, floating_pnl: float = 0.0) -> RiskState:
        """Advance the state machine to ``ts`` with the current equity."""
        state = self.start_day(ts, equity - floating_pnl)
        equity = float(equity)

        # Overall: baseline is the initial balance and is never reset.
        overall_dd = (equity - self.initial_balance) / self.initial_balance
        state.worst_overall_dd_pct = min(state.worst_overall_dd_pct, overall_dd)
        self.worst_overall_dd_pct = min(self.worst_overall_dd_pct, overall_dd)
        if not state.overall_locked:
            if self.cfg.overall_loss_limit_pct > 0 and equity <= self.overall_floor:
                state.overall_locked = True
                state.lock_reason = "overall_loss_limit"
                self._log(state, ts, "overall_loss_limit", equity, self.overall_floor)
            elif self.cfg.internal_overall_stop_pct > 0 and equity <= self.internal_overall_floor:
                state.overall_locked = True
                state.lock_reason = "internal_overall_stop"
                self._log(state, ts, "internal_overall_stop", equity, self.internal_overall_floor)

        # Daily: baseline is the day's starting equity.
        daily_dd = (equity - state.day_start_equity) / state.day_start_equity
        state.worst_daily_loss_pct = min(state.worst_daily_loss_pct, daily_dd)
        self.worst_daily_loss_pct = min(self.worst_daily_loss_pct, daily_dd)
        if not state.daily_locked:
            limits = self.daily_limits(state.day_start_equity)
            if (self.cfg.daily_loss_limit_pct > 0
                    and equity <= state.day_start_equity - limits["daily_loss_limit_abs"]):
                state.daily_locked = True
                self._log(state, ts, "daily_loss_limit", equity,
                          state.day_start_equity - limits["daily_loss_limit_abs"])
            elif (self.cfg.internal_daily_stop_pct > 0
                    and equity <= state.day_start_equity - limits["internal_daily_stop_abs"]):
                state.daily_locked = True
                self._log(state, ts, "internal_daily_stop", equity,
                          state.day_start_equity - limits["internal_daily_stop_abs"])
        return state

    def can_open(self, state: Optional[RiskState] = None, open_positions: int = 0) -> (bool, str):
        state = state or self.state
        if state is None:
            return True, "no_state"
        if state.overall_locked:
            return False, state.lock_reason or "overall_locked"
        if state.daily_locked:
            return False, "daily_locked"
        if open_positions >= self.cfg.max_positions:
            return False, "max_positions"
        return True, "ok"

    def _log(self, state: RiskState, ts: pd.Timestamp, kind: str, equity: float, threshold: float) -> None:
        state.breaches.append(
            {
                "time": str(pd.Timestamp(ts)),
                "day": state.day_id,
                "kind": kind,
                "equity": round(float(equity), 2),
                "threshold": round(float(threshold), 2),
                "day_start_equity": round(float(state.day_start_equity), 2),
            }
        )


def simulate_risk(equity: pd.DataFrame, cfg: RiskConfig) -> Dict:
    """Walk an equity curve through the risk manager and summarise the damage.

    ``equity`` needs ``time`` and ``equity`` columns (mark-to-market, so
    floating P/L is already included).
    """
    mgr = RiskManager(cfg)
    df = equity.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time")

    locked_days: List[str] = []
    first_overall_breach = None
    equity_after_lock = []

    last_equity = float(df["equity"].iloc[-1]) if len(df) else float(cfg.initial_balance)
    for ts, eq in zip(df["time"], df["equity"]):
        last_equity = float(eq)
        state = mgr.update(ts, float(eq))
        if state.overall_locked and first_overall_breach is None:
            first_overall_breach = {"time": str(ts), "equity": round(float(eq), 2),
                                    "kind": state.lock_reason}
        if state.daily_locked and state.day_id not in locked_days:
            locked_days.append(state.day_id)
        # A real account stops trading once locked, so the curve is cut there.
        if state.overall_locked:
            equity_after_lock.append(float(eq))
            break

    state = mgr.state
    total_days = len({mgr.day_id(t) for t in df["time"]}) if len(df) else 0
    summary = {
        "config": cfg.to_dict(),
        "initial_balance": cfg.initial_balance,
        "overall_floor": round(mgr.overall_floor, 2),
        "internal_overall_floor": round(mgr.internal_overall_floor, 2),
        "bars": int(len(df)),
        "trading_days": int(total_days),
        "days_locked": len(locked_days),
        "first_locked_day": locked_days[0] if locked_days else None,
        "locked_days_sample": locked_days[:10],
        "overall_breach": first_overall_breach,
        "worst_daily_loss_pct": round(mgr.worst_daily_loss_pct * 100, 3),
        "worst_overall_dd_pct": round(mgr.worst_overall_dd_pct * 100, 3),
        "breach_count": 0 if state is None else len(state.breaches),
        "breaches": [] if state is None else state.breaches[:50],
        "final_equity": round(last_equity, 2),
        "cut_at_overall_lock": first_overall_breach is not None,
    }
    return summary
