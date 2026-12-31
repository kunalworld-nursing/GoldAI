"""Tests for the MQL5-shaped reference implementation and the parity checker."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import mql5_reference as mr  # noqa: E402
from src.features import FEATURE_ORDER, build_features  # noqa: E402


def bars(n=400, seed=2):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.8, n)
    closes = 2000 + np.cumsum(steps)
    return pd.DataFrame(
        {
            "time": pd.date_range("2022-01-03", periods=n, freq="15min", tz="UTC"),
            "open": closes - steps / 2,
            "high": closes + np.abs(steps) + 0.1,
            "low": closes - np.abs(steps) - 0.1,
            "close": closes,
            "tick_volume": 15,
        }
    )


def test_reference_matches_vectorised_exactly():
    b = bars()
    result = mr.compare_with_vectorised(b, tolerance=1e-12)
    assert result["passed"], result
    for column in FEATURE_ORDER:
        assert result["features"][column]["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)


def test_reference_has_the_same_columns_and_nans():
    b = bars()
    a = build_features(b)
    r = mr.build_features_mql5_style(b)
    assert list(r.columns) == list(a.columns)
    # the same rows are warm-up in both
    assert a[FEATURE_ORDER].isna().equals(r[FEATURE_ORDER].isna())


def test_reference_does_not_look_ahead():
    b = bars()
    full = mr.build_features_mql5_style(b)
    part = mr.build_features_mql5_style(b.iloc[:300].copy())
    pd.testing.assert_frame_equal(
        full.iloc[:300].reset_index(drop=True), part.reset_index(drop=True), check_dtype=False
    )


def test_ema_and_wilder_helpers_are_seeded():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    e = mr._ema_array(values, 3)
    assert np.isnan(e[0]) and np.isnan(e[1])
    assert e[2] == pytest.approx(2.0)
    w = mr._wilder_array(values, 3)
    assert w[2] == pytest.approx(2.0)
    assert w[3] == pytest.approx((1 / 3) * 4 + (2 / 3) * 2.0)


def test_parity_report_structure(tmp_path):
    from scripts.check_mql5_parity import compare_dump  # noqa: E402

    b = bars()
    feats = build_features(b).dropna()
    dump = pd.DataFrame(
        {
            "time_utc": feats["time"].dt.strftime("%Y.%m.%d %H:%M:%S"),
            **{c: feats[c].to_numpy() for c in FEATURE_ORDER},
        }
    )
    path = tmp_path / "dump.csv"
    dump.to_csv(path, index=False)
    out = compare_dump(str(path), b)
    assert out["status"] == "compared"
    assert out["matched_rows"] > 0
    assert out["passed"], out


def test_parity_reports_no_overlap(tmp_path):
    from scripts.check_mql5_parity import compare_dump  # noqa: E402

    b = bars()
    dump = pd.DataFrame({"time_utc": ["1999.01.01 00:00:00"], **{c: [1.0] for c in FEATURE_ORDER}})
    path = tmp_path / "dump.csv"
    dump.to_csv(path, index=False)
    out = compare_dump(str(path), b)
    assert out["status"] == "no_overlap"
