"""Tests for the performance report builder."""
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import report as rp  # noqa: E402


def make_inputs():
    times = pd.date_range("2024-01-01", periods=96 * 10, freq="15min", tz="UTC")
    equity = pd.DataFrame({"time": times, "equity": [5000 + i for i in range(len(times))]})
    trades = pd.DataFrame(
        {
            "entry_time": times[::40][:5],
            "exit_time": times[10::40][:5],
            "direction": ["long", "short", "long", "long", "short"],
            "pnl": [100.0, -50.0, 25.0, -30.0, 75.0],
            "r_multiple": [2.0, -1.0, 0.5, -0.6, 1.5],
            "bars_held": [4, 6, 2, 8, 3],
            "costs": [1.0, 1.0, 1.0, 1.0, 1.0],
            "commission": [0.5] * 5,
            "swap": [0.0] * 5,
            "exit_reason": ["target", "stop", "target", "stop", "target"],
        }
    )
    return equity, trades


def test_build_report_writes_every_file(tmp_path):
    equity, trades = make_inputs()
    out = tmp_path / "report"
    summary = rp.build_report(equity, trades, 5000.0, out_dir=str(out))
    for name in ("metrics.json", "equity_curve.csv", "daily.csv", "monthly.csv", "trades.csv", "report.md"):
        assert (out / name).exists(), name
    assert len(summary["files"]["charts"]) == 3
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["account"]["initial_balance"] == 5000.0


def test_trade_statistics_are_correct(tmp_path):
    equity, trades = make_inputs()
    summary = rp.build_report(equity, trades, 5000.0, out_dir=str(tmp_path / "r"))
    t = summary["trades"]
    assert t["total_trades"] == 5
    assert t["win_rate"] == pytest.approx(3 / 5)
    assert t["profit_factor"] == pytest.approx(200 / 80, abs=1e-3)
    assert t["long_trades"] == 3 and t["short_trades"] == 2
    assert t["long_pnl"] == pytest.approx(95.0)
    assert t["short_pnl"] == pytest.approx(25.0)
    assert t["total_commission"] == pytest.approx(2.5)


def test_daily_and_monthly_tables_are_consistent(tmp_path):
    equity, trades = make_inputs()
    summary = rp.build_report(equity, trades, 5000.0, out_dir=str(tmp_path / "r"))
    daily = pd.read_csv(summary["files"]["daily"])
    monthly = pd.read_csv(summary["files"]["monthly"])
    assert (daily["drawdown_pct"] <= 0).all()
    assert monthly["end_equity"].iloc[-1] == pytest.approx(equity["equity"].iloc[-1])
    assert monthly["trading_days"].sum() == len(daily)


def test_empty_trades_still_produce_a_report(tmp_path):
    equity, _ = make_inputs()
    summary = rp.build_report(equity, pd.DataFrame(), 5000.0, out_dir=str(tmp_path / "r"))
    assert summary["trades"]["total_trades"] == 0
    assert os.path.exists(os.path.join(str(tmp_path / "r"), "metrics.json"))


def test_risk_summary_is_embedded(tmp_path):
    equity, trades = make_inputs()
    risk = {"trading_days": 10, "days_locked": 1, "first_locked_day": "2024-01-02",
            "worst_daily_loss_pct": -1.2, "worst_overall_dd_pct": -4.1,
            "overall_breach": {"time": "2024-01-02", "kind": "internal_overall_stop"},
            "final_equity": 4799.0}
    summary = rp.build_report(equity, trades, 5000.0, out_dir=str(tmp_path / "r"), risk_summary=risk)
    assert summary["risk_rules"]["days_locked"] == 1
    text = (tmp_path / "r" / "report.md").read_text()
    assert "Prop-firm risk simulation" in text
