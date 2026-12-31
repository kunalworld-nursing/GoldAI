"""Configuration loading and defaults for GoldAI.

Every stage reads its parameters from a JSON config so that runs are
reproducible.  Nothing in this module downloads data or trains models.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    "data": {
        "symbol": "XAUUSD",
        "timeframe": "M15",
        "bar_minutes": 15,
        # HistData CSV timestamps are Eastern Standard Time with no daylight
        # saving adjustment, i.e. a fixed UTC-5 offset.
        "source_tz_offset_hours": 5,
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "years": [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    },
    "labels": {"horizon": 3, "atr_threshold": 0.8},
    "model": {"probability_threshold": 0.60, "random_seed": 42},
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | None = None) -> Dict[str, Any]:
    """Load a JSON config, merged over the built-in defaults."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = deep_merge(cfg, json.load(fh))
    return cfg


def save_config(cfg: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True)
        fh.write("\n")
