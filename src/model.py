"""Baseline classifier, chronological splits and walk-forward validation.

Rules this module enforces (master prompt sections 7 and 16):

* Time order is never broken. No shuffle, ever. ``chronological_split`` cuts
  the series into past/middle/future blocks and drops a purge gap of at least
  the label horizon at every boundary, because a label at bar *t* reads the
  close at *t + horizon*.
* The test block is untouched: nothing here fits, calibrates or tunes on it.
* Class imbalance is handled with balanced class weights, not by resampling
  the series (resampling would duplicate neighbouring bars across the split).
* Accuracy is never the deciding metric. Per-class precision/recall, balanced
  accuracy, log loss and a non-ML baseline are all reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_ORDER
from .labeling import CLASS_BUY, CLASS_HOLD, CLASS_NAMES, CLASS_SELL


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    purge: int
    boundaries: Dict[str, int] = field(default_factory=dict)


def chronological_split(
    n_rows: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge: int = 3,
) -> Split:
    """Past / middle / future split with a purge gap at each boundary."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must leave room for a test block")
    if purge < 0:
        raise ValueError("purge must be >= 0")

    n_train = int(round(n_rows * train_frac))
    n_val = int(round(n_rows * val_frac))
    train_end = n_train
    val_start = train_end + purge
    val_end = val_start + n_val
    test_start = val_end + purge
    if test_start >= n_rows:
        raise ValueError("not enough rows for train/val/test with this purge")

    return Split(
        train=np.arange(0, train_end),
        val=np.arange(val_start, val_end),
        test=np.arange(test_start, n_rows),
        purge=purge,
        boundaries={"train_end": train_end, "val_start": val_start,
                    "val_end": val_end, "test_start": test_start},
    )


def make_pipeline(random_seed: int = 42, C: float = 1.0) -> Pipeline:
    """StandardScaler -> multinomial logistic regression, balanced classes."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    C=C,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def _proba_frame(model, X: np.ndarray) -> pd.DataFrame:
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    out = pd.DataFrame(proba, columns=[CLASS_NAMES[int(c)] for c in classes])
    for name in (CLASS_NAMES[CLASS_SELL], CLASS_NAMES[CLASS_HOLD], CLASS_NAMES[CLASS_BUY]):
        if name not in out.columns:
            out[name] = 0.0
    return out[[CLASS_NAMES[CLASS_SELL], CLASS_NAMES[CLASS_HOLD], CLASS_NAMES[CLASS_BUY]]]


def evaluate(y_true: np.ndarray, proba: pd.DataFrame, threshold: float = 0.60) -> Dict:
    """Per-class metrics plus the trade-filtered view at ``threshold``."""
    y_true = np.asarray(y_true, dtype=int)
    labels = [CLASS_SELL, CLASS_HOLD, CLASS_BUY]
    names = [CLASS_NAMES[i] for i in labels]
    proba_arr = proba[names].to_numpy()
    y_pred = proba_arr.argmax(axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Trade-filtered view: only act when the top class clears the threshold.
    conf = proba_arr.max(axis=1)
    acted = conf >= threshold
    acted_precision = float((y_pred[acted] == y_true[acted]).mean()) if acted.any() else None

    return {
        "rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, proba_arr, labels=labels)), 4),
        "per_class": {
            names[i]: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i in range(len(labels))
        },
        "confusion_matrix": cm.tolist(),
        "threshold": threshold,
        "acted_rows": int(acted.sum()),
        "acted_share": round(float(acted.mean()), 4) if len(acted) else 0.0,
        "acted_accuracy": None if acted_precision is None else round(acted_precision, 4),
        "class_share_pred": {
            names[i]: round(float((y_pred == labels[i]).mean()), 4) for i in range(len(labels))
        },
    }


def majority_baseline(y_train: np.ndarray, y_eval: np.ndarray) -> Dict:
    """The 'always HOLD' baseline every model has to beat."""
    majority = int(pd.Series(y_train).mode().iloc[0])
    pred = np.full(len(y_eval), majority, dtype=int)
    return {
        "rule": f"always {CLASS_NAMES[majority]}",
        "accuracy": round(float(accuracy_score(y_eval, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_eval, pred)), 4),
    }


def momentum_baseline(data: pd.DataFrame, y_eval: np.ndarray, band: float = 0.5) -> Dict:
    """Simple non-ML rule: follow the 3-bar return, flat inside a small band.

    ``band`` is in ATR units, matching how the labels are built.
    """
    move = (data["ret3"] / data["atr_pct"].replace(0, np.nan)).fillna(0.0)
    pred = np.full(len(data), CLASS_HOLD, dtype=int)
    pred[move > band] = CLASS_BUY
    pred[move < -band] = CLASS_SELL
    return {
        "rule": f"sign of ret3/atr_pct beyond +/-{band}",
        "accuracy": round(float(accuracy_score(y_eval, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_eval, pred)), 4),
    }


def train_baseline(
    data: pd.DataFrame,
    random_seed: int = 42,
    threshold: float = 0.60,
    purge: int = 3,
    calibrate: bool = True,
) -> Dict:
    """Fit on the train block, calibrate on validation, report both blocks.

    The test block is fitted on nothing and reported once.
    """
    split = chronological_split(len(data), purge=purge)
    X = data[FEATURE_ORDER].to_numpy(dtype=np.float64)
    y = data["label"].to_numpy(dtype=int)

    model = make_pipeline(random_seed=random_seed)
    model.fit(X[split.train], y[split.train])

    result: Dict = {
        "split": {
            "train_rows": int(len(split.train)),
            "val_rows": int(len(split.val)),
            "test_rows": int(len(split.test)),
            "purge_bars": purge,
            **split.boundaries,
            "train_range": [str(data["time"].iloc[split.train[0]]), str(data["time"].iloc[split.train[-1]])],
            "val_range": [str(data["time"].iloc[split.val[0]]), str(data["time"].iloc[split.val[-1]])],
            "test_range": [str(data["time"].iloc[split.test[0]]), str(data["time"].iloc[split.test[-1]])],
        },
        "validation": evaluate(y[split.val], _proba_frame(model, X[split.val]), threshold),
        "test": evaluate(y[split.test], _proba_frame(model, X[split.test]), threshold),
        "baselines": {
            "majority_val": majority_baseline(y[split.train], y[split.val]),
            "momentum_val": momentum_baseline(data.iloc[split.val], y[split.val]),
            "majority_test": majority_baseline(y[split.train], y[split.test]),
            "momentum_test": momentum_baseline(data.iloc[split.test], y[split.test]),
        },
        "coefficients": {
            name: [round(float(v), 4) for v in coef]
            for name, coef in zip(FEATURE_ORDER, model.named_steps["clf"].coef_)
        },
    }

    if calibrate:
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv="prefit")
        calibrated.fit(X[split.val], y[split.val])
        result["calibrated"] = {
            "validation": evaluate(y[split.val], _proba_frame(calibrated, X[split.val]), threshold),
            "test": evaluate(y[split.test], _proba_frame(calibrated, X[split.test]), threshold),
        }
        result["_calibrated_model"] = calibrated

    result["_model"] = model
    result["_split"] = split
    return result


def walk_forward(
    data: pd.DataFrame,
    n_folds: int = 5,
    purge: int = 3,
    min_train_frac: float = 0.4,
    random_seed: int = 42,
    threshold: float = 0.60,
) -> List[Dict]:
    """Expanding-window walk-forward: always train on the past, test on the next block."""
    n = len(data)
    start = int(n * min_train_frac)
    if start <= 0 or n - start < n_folds:
        raise ValueError("series too short for the requested folds")
    fold_size = (n - start) // n_folds
    if fold_size <= purge:
        raise ValueError("fold size smaller than the purge gap")

    X = data[FEATURE_ORDER].to_numpy(dtype=np.float64)
    y = data["label"].to_numpy(dtype=int)
    folds = []
    for k in range(n_folds):
        test_start = start + k * fold_size
        test_end = test_start + fold_size if k < n_folds - 1 else n
        train_end = test_start - purge
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        model = make_pipeline(random_seed=random_seed)
        model.fit(X[train_idx], y[train_idx])
        metrics = evaluate(y[test_idx], _proba_frame(model, X[test_idx]), threshold)
        folds.append(
            {
                "fold": k + 1,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_range": [str(data["time"].iloc[train_idx[0]]), str(data["time"].iloc[train_idx[-1]])],
                "test_range": [str(data["time"].iloc[test_idx[0]]), str(data["time"].iloc[test_idx[-1]])],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "log_loss": metrics["log_loss"],
                "acted_share": metrics["acted_share"],
                "acted_accuracy": metrics["acted_accuracy"],
                "per_class_f1": {k2: v["f1"] for k2, v in metrics["per_class"].items()},
            }
        )
    return folds
