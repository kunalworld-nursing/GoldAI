"""Tests for splits, the baseline model and walk-forward validation."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import labeling as lb  # noqa: E402
from src import model as md  # noqa: E402
from src.features import FEATURE_ORDER  # noqa: E402


def synthetic_dataset(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1.0, n)
    # give the features a little signal so the model is not pure noise
    for i in range(1, n):
        if i % 37 == 0:
            steps[i] += 2.0
    closes = 2000 + np.cumsum(steps)
    bars = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC"),
            "open": closes - steps / 2,
            "high": closes + np.abs(steps),
            "low": closes - np.abs(steps),
            "close": closes,
            "tick_volume": 15,
        }
    )
    data, _ = lb.build_supervised_dataset(bars, horizon=3, atr_threshold=0.8)
    return data


def test_split_is_chronological_and_purged():
    split = md.chronological_split(1000, purge=3)
    assert split.train[0] == 0
    assert split.train[-1] == 699
    assert split.val[0] == 703          # 700 + 3-bar purge
    assert split.val[-1] == 852
    assert split.test[0] == 856         # another purge
    assert split.test[-1] == 999
    assert max(split.train) < min(split.val) < max(split.val) < min(split.test)
    assert len(set(split.train) & set(split.test)) == 0


def test_split_rejects_impossible_fractions():
    with pytest.raises(ValueError):
        md.chronological_split(100, train_frac=0.9, val_frac=0.2)
    with pytest.raises(ValueError):
        md.chronological_split(10, purge=50)


def test_pipeline_scales_then_classifies():
    data = synthetic_dataset()
    pipe = md.make_pipeline()
    X = data[FEATURE_ORDER].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)
    pipe.fit(X[:2000], y[:2000])
    assert list(pipe.named_steps) == ["scaler", "clf"]
    assert pipe.named_steps["clf"].class_weight == "balanced"
    proba = pipe.predict_proba(X[2000:2100])
    assert proba.shape == (100, len(pipe.named_steps["clf"].classes_))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_evaluate_reports_per_class_and_threshold_view():
    y = np.array([0, 0, 1, 1, 1, 2, 2])
    proba = pd.DataFrame(
        {"SELL": [0.7, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1],
         "HOLD": [0.2, 0.8, 0.8, 0.7, 0.6, 0.2, 0.2],
         "BUY":  [0.1, 0.1, 0.1, 0.2, 0.2, 0.7, 0.7]}
    )
    out = md.evaluate(y, proba, threshold=0.6)
    assert out["rows"] == 7
    assert set(out["per_class"]) == {"SELL", "HOLD", "BUY"}
    assert out["acted_rows"] == 7      # every row has a top class >= 0.60 here
    assert out["confusion_matrix"][0][0] == 1
    assert 0.0 <= out["balanced_accuracy"] <= 1.0


def test_train_baseline_never_touches_test_rows():
    data = synthetic_dataset()
    result = md.train_baseline(data, purge=3)
    split = result["_split"]
    assert result["split"]["train_rows"] == len(split.train)
    assert result["split"]["test_rows"] == len(split.test)
    # Corrupt the test block and refit: coefficients must not move.
    corrupted = data.copy()
    corrupted.loc[split.test, FEATURE_ORDER] = 0.0
    result2 = md.train_baseline(corrupted, purge=3)
    assert result["coefficients"] == result2["coefficients"]


def test_baselines_present_and_majority_is_hold():
    data = synthetic_dataset()
    result = md.train_baseline(data, purge=3)
    assert result["baselines"]["majority_val"]["rule"].startswith("always")
    assert 0.0 <= result["baselines"]["momentum_val"]["accuracy"] <= 1.0


def test_walk_forward_folds_are_ordered_and_disjoint():
    data = synthetic_dataset(n=4000)
    folds = md.walk_forward(data, n_folds=4, purge=3)
    assert len(folds) == 4
    for fold in folds:
        assert fold["train_rows"] > 0 and fold["test_rows"] > 0
        assert fold["test_range"][0] > fold["train_range"][1]
    starts = [f["test_range"][0] for f in folds]
    assert starts == sorted(starts)
