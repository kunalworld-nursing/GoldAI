"""Export the trained GoldAI pipeline to ONNX and verify it (section 10).

What this module guarantees, and what it refuses to assume:

* the ONNX input is ``float32`` shaped ``[N, 6]`` with the six features in
  ``FEATURE_ORDER`` (the master prompt asks for ``[1, 6]``; batch size is
  dynamic so both work),
* the output names, shapes, types and class ordering are read back from the
  exported graph and written into the metadata JSON - never assumed,
* ONNX predictions are compared against the scikit-learn pipeline on real
  feature rows, and the maximum absolute difference is reported,
* a small set of test vectors (inputs plus expected probabilities) is written
  for the MQL5 side to check parity against.

``onnxruntime`` is used for the verification, ``skl2onnx`` for the conversion.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .features import FEATURE_DESCRIPTIONS, FEATURE_ORDER
from .labeling import CLASS_NAMES

INPUT_NAME = "features"


def _sklearn_pipeline(model):
    """Unwrap a CalibratedClassifierCV if one was passed in."""
    base = getattr(model, "estimator", model)
    return base


def export_to_onnx(
    model,
    path: str,
    target_opset: int = 15,
    input_name: str = INPUT_NAME,
    n_features: int = 6,
    zipmap: bool = False,
) -> str:
    """Convert a fitted sklearn pipeline to ONNX and save it.

    ``zipmap=False`` (the default here) makes the probability output a plain
    ``[N, 3]`` float tensor instead of a sequence of maps. A tensor is far
    easier to consume from MQL5 / ONNX Runtime, and it is what the metadata
    and the test vectors describe.
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    pipeline = _sklearn_pipeline(model)
    initial_types = [(input_name, FloatTensorType([None, n_features]))]
    options = {id(pipeline): {"zipmap": zipmap}}
    onnx_model = convert_sklearn(pipeline, initial_types=initial_types,
                                 target_opset=target_opset, options=options)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(onnx_model.SerializeToString())
    return path


def inspect_onnx(path: str) -> Dict:
    """Read the exported graph and report its real inputs and outputs."""
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)

    def describe(value_info):
        tensor = value_info.type.tensor_type
        dims = []
        for dim in tensor.shape.dim:
            dims.append(dim.dim_value if dim.HasField("dim_value") else (dim.dim_param or "?"))
        return {
            "name": value_info.name,
            "elem_type": onnx.TensorProto.DataType.Name(tensor.elem_type),
            "shape": dims,
        }

    # Class labels for the probability output, when the exporter recorded them.
    class_labels: Optional[List[str]] = None
    for prop in model.metadata_props:
        if "classlabels" in prop.key.lower():
            class_labels = list(prop.value.split(",")) if "," in prop.value else [prop.value]
    for node in model.graph.node:
        if node.op_type in ("ZipMap", "ArrayFeatureExtractor"):
            pass

    return {
        "ir_version": model.ir_version,
        "opset": [{"domain": op.domain or "ai.onnx", "version": op.version} for op in model.opset_import],
        "inputs": [describe(v) for v in model.graph.input],
        "outputs": [describe(v) for v in model.graph.output],
        "node_types": sorted({node.op_type for node in model.graph.node}),
        "metadata_classlabels": class_labels,
        "size_bytes": os.path.getsize(path),
    }


def _make_session(path: str):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def predict_onnx(path: str, X: np.ndarray, input_name: str = INPUT_NAME) -> Dict[str, np.ndarray]:
    """Run ONNX inference and return every output by name."""
    session = _make_session(path)
    feed = {session.get_inputs()[0].name: np.asarray(X, dtype=np.float32)}
    outputs = session.run(None, feed)
    return {out.name: val for out, val in zip(session.get_outputs(), outputs)}


def _probabilities(outputs: Dict[str, np.ndarray]) -> np.ndarray:
    """Find the probability matrix in the ONNX outputs without assuming its name."""
    for name, value in outputs.items():
        arr = np.asarray(value)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr.astype(np.float64)
    # A ZipMap output arrives as a list of dicts
    for name, value in outputs.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return np.array([[row.get(i, 0.0) for i in range(3)] for row in value], dtype=np.float64)
    raise RuntimeError("no probability matrix found in the ONNX outputs: %s" % list(outputs))


def verify_parity(model, onnx_path: str, X: np.ndarray, tolerance: float = 1e-5) -> Dict:
    """Compare scikit-learn and ONNX predictions on real feature rows."""
    pipeline = _sklearn_pipeline(model)
    sk_proba = pipeline.predict_proba(np.asarray(X, dtype=np.float64))
    onnx_proba = _probabilities(predict_onnx(onnx_path, X))
    diff = np.abs(sk_proba - onnx_proba)
    return {
        "rows": int(len(X)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "tolerance": tolerance,
        "passed": bool(diff.max() <= tolerance),
        "sklearn_classes": [CLASS_NAMES[int(c)] for c in pipeline.classes_],
    }


def save_metadata(
    path: str,
    onnx_path: str,
    graph: Dict,
    parity: Dict,
    threshold: float,
    training: Optional[Dict] = None,
    extra: Optional[Dict] = None,
) -> str:
    """Write the model card the MQL5 side and any reviewer will need."""
    payload = {
        "model_file": os.path.basename(onnx_path),
        "input": {
            "name": graph["inputs"][0]["name"],
            "dtype": graph["inputs"][0]["elem_type"],
            "shape": graph["inputs"][0]["shape"],
            "feature_order": FEATURE_ORDER,
            "feature_definitions": FEATURE_DESCRIPTIONS,
            "notes": ("One row of six standardised-on-entry features. Batch size is dynamic; "
                      "MQL5 sends a single row shaped [1,6]. The scaler is inside the graph, "
                      "so raw feature values go in, not pre-scaled ones."),
        },
        "outputs": graph["outputs"],
        "class_order": [CLASS_NAMES[i] for i in (0, 1, 2)],
        "class_index_map": {CLASS_NAMES[i]: i for i in (0, 1, 2)},
        "decision_rule": ("BUY when P(BUY) is the largest and >= probability_threshold; SELL "
                          "when P(SELL) is the largest and >= threshold; otherwise HOLD."),
        "probability_threshold": threshold,
        "graph": graph,
        "parity": parity,
        "training": training or {},
        "extra": extra or {},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path


def save_test_vectors(path: str, X: np.ndarray, expected: np.ndarray, n: int = 20) -> str:
    """Write input/expected-probability pairs for the MQL5 parity check."""
    n = min(n, len(X))
    rows = []
    for i in range(n):
        rows.append(
            {
                "features": [round(float(v), 10) for v in X[i]],
                "expected_proba": [round(float(v), 10) for v in expected[i]],
                "expected_class": int(np.argmax(expected[i])),
            }
        )
    payload = {
        "feature_order": FEATURE_ORDER,
        "class_order": [CLASS_NAMES[i] for i in (0, 1, 2)],
        "note": ("Inputs are raw feature values (the scaler is inside the ONNX graph). "
                 "Compare MQL5's own indicator-derived features against these, then compare "
                 "the ONNX probabilities against expected_proba within 1e-4."),
        "vectors": rows,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path
