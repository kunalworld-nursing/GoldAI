"""Tests for the prop-firm risk simulation."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.risk_manager import RiskConfig, RiskManager, simulate_risk  # noqa: E402


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_day_id_respects_reset_hour_and_timezone():
    mgr = RiskManager(RiskConfig(reset_hour_local=22, reset_timezone="UTC"))
    # with a 22:00 UTC reset, 21:00 on Jan 2 still belongs to the day that
    # started at 22:00 on Jan 1
    assert mgr.day_id(ts("2024-01-02 21:00")) == "2024-01-01"
    assert mgr.day_id(ts("2024-01-02 22:30")) == "2024-01-02"
    # 22:00 New York is 03:00 UTC the next day
    ny = RiskManager(RiskConfig(reset_hour_local=22, reset_timezone="America/New_York"))
    assert ny.day_id(ts("2024-01-03 02:00")) == "2024-01-01"
    assert ny.day_id(ts("2024-01-03 04:00")) == "2024-01-02"


def test_internal_daily_stop_locks_before_the_firm_limit():
    cfg = RiskConfig(initial_balance=5000, daily_loss_limit_pct=0.04, internal_daily_stop_pct=0.01)
    mgr = RiskManager(cfg)
    mgr.update(ts("2024-01-02 00:00"), 5000)
    state = mgr.update(ts("2024-01-02 06:00"), 4945)   # -1.1%
    assert state.daily_locked
    assert state.breaches[-1]["kind"] == "internal_daily_stop"
    ok, reason = mgr.can_open()
    assert not ok and reason == "daily_locked"


def test_daily_limit_itself_is_logged_when_the_internal_stop_is_off():
    cfg = RiskConfig(initial_balance=5000, daily_loss_limit_pct=0.04, internal_daily_stop_pct=0.0,
                     internal_overall_stop_pct=0.0, overall_loss_limit_pct=0.5)
    mgr = RiskManager(cfg)
    mgr.update(ts("2024-01-02 00:00"), 5000)
    state = mgr.update(ts("2024-01-02 12:00"), 4795)   # -4.1%
    assert state.daily_locked
    assert state.breaches[-1]["kind"] == "daily_loss_limit"


def test_overall_floor_never_resets_across_days():
    cfg = RiskConfig(initial_balance=5000, overall_loss_limit_pct=0.08, internal_overall_stop_pct=0.0,
                     internal_daily_stop_pct=0.0, daily_loss_limit_pct=0.99)
    mgr = RiskManager(cfg)
    mgr.update(ts("2024-01-02 00:00"), 5000)
    mgr.update(ts("2024-01-02 23:00"), 4700)          # -6% overall, no lock yet
    state = mgr.update(ts("2024-01-03 00:30"), 4595)  # new day, -8.1% overall
    assert state.overall_locked
    assert state.breaches[-1]["kind"] == "overall_loss_limit"
    assert mgr.can_open()[0] is False


def test_floating_pnl_counts_towards_the_daily_budget():
    cfg = RiskConfig(initial_balance=5000, internal_daily_stop_pct=0.01, daily_loss_limit_pct=0.04)
    mgr = RiskManager(cfg)
    mgr.start_day(ts("2024-01-02 00:00"), 5000)
    # balance is flat but the open trade is 60 USD down -> equity 4940
    state = mgr.update(ts("2024-01-02 05:00"), equity=4940, floating_pnl=-60)
    assert state.daily_locked


def test_breach_log_records_time_and_threshold():
    cfg = RiskConfig(initial_balance=5000, internal_daily_stop_pct=0.01)
    mgr = RiskManager(cfg)
    mgr.update(ts("2024-01-02 00:00"), 5000)
    state = mgr.update(ts("2024-01-02 07:15"), 4940)
    entry = state.breaches[-1]
    assert entry["day"] == "2024-01-02"
    assert entry["threshold"] == pytest.approx(4950.0)
    assert entry["equity"] == pytest.approx(4940.0)


def test_simulate_risk_stops_at_the_overall_floor():
    eq = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC"),
            "equity": [5000 - 10 * i for i in range(200)],
        }
    )
    out = simulate_risk(eq, RiskConfig(initial_balance=5000))
    assert out["overall_breach"] is not None
    assert out["overall_breach"]["kind"] == "internal_overall_stop"
    assert out["final_equity"] > 4700        # the curve was cut before the firm's 8% line
    assert out["days_locked"] >= 1


def test_simulate_risk_on_a_flat_curve_has_no_breaches():
    eq = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=50, freq="1h", tz="UTC"),
            "equity": [5000.0] * 50,
        }
    )
    out = simulate_risk(eq, RiskConfig(initial_balance=5000))
    assert out["overall_breach"] is None
    assert out["breach_count"] == 0
