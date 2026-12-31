"""Tests for ONNX export, inspection and parity (master prompt section 10)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import labeling as lb  # noqa: E402
from src import model as md  # noqa: E402
from src import onnx_export as ox  # noqa: E402
from src.features import FEATURE_ORDER  # noqa: E402

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")


def dataset(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1.0, n)
    for i in range(1, n):
        if i % 29 == 0:
            steps[i] += 1.5
    closes = 2000 + np.cumsum(steps)
    bars = pd.DataFrame(
        {
            "time": pd.date_range("2021-01-01", periods=n, freq="15min", tz="UTC"),
            "open": closes - steps / 2,
            "high": closes + np.abs(steps),
            "low": closes - np.abs(steps),
            "close": closes,
            "tick_volume": 15,
        }
    )
    data, _ = lb.build_supervised_dataset(bars, horizon=3, atr_threshold=0.8)
    X = data[FEATURE_ORDER].to_numpy(dtype=np.float64)
    y = data["label"].to_numpy(dtype=int)
    model = md.make_pipeline()
    model.fit(X[: int(len(X) * 0.8)], y[: int(len(X) * 0.8)])
    return model, X[int(len(X) * 0.8):], y[int(len(X) * 0.8):]


def test_export_produces_a_valid_graph(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    graph = ox.inspect_onnx(path)
    assert graph["inputs"][0]["name"] == "features"
    assert graph["inputs"][0]["elem_type"] == "FLOAT"
    assert graph["inputs"][0]["shape"][1] == 6
    prob = [o for o in graph["outputs"] if o["name"] == "probabilities"][0]
    assert prob["elem_type"] == "FLOAT" and prob["shape"][1] == 3


def test_single_row_input_shape_one_by_six(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    out = ox.predict_onnx(path, X[:1])
    probs = ox._probabilities(out)
    assert probs.shape == (1, 3)
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_probabilities_sum_to_one(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    probs = ox._probabilities(ox.predict_onnx(path, X[:100]))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_parity_with_sklearn(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    parity = ox.verify_parity(model, path, X[:300])
    assert parity["passed"], parity
    assert parity["max_abs_diff"] < 1e-5
    assert parity["sklearn_classes"] == ["SELL", "HOLD", "BUY"]


def test_metadata_documents_the_contract(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    graph = ox.inspect_onnx(path)
    parity = ox.verify_parity(model, path, X[:50])
    meta_path = str(tmp_path / "m_metadata.json")
    ox.save_metadata(meta_path, path, graph, parity, threshold=0.6)
    meta = json.load(open(meta_path))
    assert meta["input"]["feature_order"] == FEATURE_ORDER
    assert meta["class_order"] == ["SELL", "HOLD", "BUY"]
    assert meta["probability_threshold"] == 0.6
    assert meta["outputs"]
    assert meta["parity"]["passed"] is True


def test_test_vectors_are_written(tmp_path):
    model, X, _ = dataset()
    path = str(tmp_path / "m.onnx")
    ox.export_to_onnx(model, path)
    expected = model.predict_proba(X[:20])
    vec_path = str(tmp_path / "vectors.json")
    ox.save_test_vectors(vec_path, X, expected, n=10)
    payload = json.load(open(vec_path))
    assert len(payload["vectors"]) == 10
    assert len(payload["vectors"][0]["features"]) == 6
    assert len(payload["vectors"][0]["expected_proba"]) == 3
    assert payload["class_order"] == ["SELL", "HOLD", "BUY"]
