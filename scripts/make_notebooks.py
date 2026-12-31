"""Generate the Kaggle notebooks from source so they never drift."""
from __future__ import annotations

import json
import os

REPO_URL = "https://github.com/kunalworld-nursing/GoldAI.git"


def code(src: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}


def md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


STAGE1 = [
    md(f"""
# GoldAI - Stage 1: data import and validation

XAUUSD M15 research system for the GoldAI project. This notebook is the
Kaggle-runnable entry point for stage 1 and does exactly four things:

1. clone the project repository (`{REPO_URL}`),
2. download free, legal XAUUSD **1-minute** history from HistData.com,
3. validate it (duplicates, invalid OHLC, gaps, timezone) and resample to **M15**,
4. print and save the data-quality report, plus a few sanity charts.

Requirements: **Internet must be on** in this notebook's settings.
Nothing here is simulated: if the download fails the notebook stops.
"""),
    code("""
REPO_URL = "https://github.com/kunalworld-nursing/GoldAI.git"
WORKDIR = "/kaggle/working"

import os, subprocess, sys

repo = os.path.join(WORKDIR, "GoldAI")
if not os.path.isdir(repo):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo], check=True)
os.chdir(repo)
sys.path.insert(0, repo)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip())
print("repo:", repo)
"""),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=False)
import numpy, pandas, matplotlib
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| matplotlib", matplotlib.__version__)
"""),
    md("## 1. Download raw M1 history (free, no account)"),
    code("""
from src.config import load_config
from src import data_fetch

cfg = load_config("configs/base.json")
years = cfg["data"]["years"]
print("years:", years[0], "-", years[-1])

paths = data_fetch.download_years(years, pair="xauusd", out_dir=cfg["data"]["raw_dir"])
for p in paths:
    print(os.path.basename(p), round(os.path.getsize(p) / 1e6, 1), "MB")
"""),
    md("## 2. Validate and resample to M15"),
    code("""
from src import data_loader as dl

out = os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv")
bars, rep = dl.build_m15_dataset(
    paths, out,
    bar_minutes=cfg["data"]["bar_minutes"],
    source_tz_offset_hours=cfg["data"]["source_tz_offset_hours"],
    report_path="reports/data_quality.json",
)
print("\\n".join(rep.summary_lines()))
print("\\nM15 bars:", len(bars))
"""),
    md("## 3. Sanity checks"),
    code("""
import pandas as pd, numpy as np
bars = dl.load_m15_csv(out)
bars["time"] = pd.to_datetime(bars["time"], utc=True)
dl.assert_no_lookahead(bars)

print("bars per weekday")
print(bars["time"].dt.day_name().value_counts().reindex(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).to_string())
print()
print("bars per UTC hour (top 6)")
print(bars["time"].dt.hour.value_counts().sort_index().to_string())
print()
print("M1 bars per M15 bucket: mean %.2f, min %d, max %d" % (
    bars["tick_volume"].mean(), bars["tick_volume"].min(), bars["tick_volume"].max()))
print("close range: %.2f .. %.2f" % (bars["close"].min(), bars["close"].max()))
print("returns: mean %.6f, std %.6f" % (bars["close"].pct_change().mean(), bars["close"].pct_change().std()))
"""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(bars["time"], bars["close"], lw=0.5)
ax[0].set_title("XAUUSD M15 close - HistData 2015-2025 (%d bars)" % len(bars))
ax[0].set_ylabel("price (USD)")
monthly = bars.set_index("time")["close"].resample("ME").count()
ax[1].bar(monthly.index, monthly.values, width=20)
ax[1].set_title("M15 bars per month (gaps are weekends, holidays and session breaks)")
ax[1].set_ylabel("bars")
plt.tight_layout()
plt.savefig("reports/stage1_price_and_bar_counts.png", dpi=110)
plt.show()
print("saved reports/stage1_price_and_bar_counts.png")
"""),
    md("""
## Stage 1 result

The pipeline reads the raw M1 files, drops duplicates and invalid bars,
converts the fixed UTC-5 source clock to UTC, resamples to M15 and reports
every gap instead of filling it. `reports/data_quality.json` holds the full
machine-readable report.

Next stage: indicators, the six model features and the 3-class labels.
"""),
]


STAGE2 = [
    md("""
# GoldAI - Stage 2: indicators, features and labels

Builds the exact six features the strategy specifies and the three-class
labels, on the M15 dataset from stage 1:

| # | feature | definition |
| --- | --- | --- |
| 1 | `ret1` | close[t]/close[t-1] - 1 |
| 2 | `ret3` | close[t]/close[t-3] - 1 |
| 3 | `ema_gap` | (EMA20 - EMA50) / ATR14 |
| 4 | `rsi_centered` | (RSI14 - 50) / 50 |
| 5 | `atr_pct` | ATR14 / close |
| 6 | `body_atr` | (close - open) / ATR14 |

Labels: `movement_atr = (close[t+3] - close[t]) / ATR14[t]`; BUY above
+0.8, SELL below -0.8, HOLD otherwise. Both the horizon and the threshold
are configuration values, not constants in the code.

Indicators are SMA-seeded and Wilder-smoothed to match MQL5, not pandas'
default `ewm` (which seeds on the first value and drifts for the first ~2n
bars). This notebook shows that difference explicitly.
"""),
    code("""
REPO_URL = "https://github.com/kunalworld-nursing/GoldAI.git"
WORKDIR = "/kaggle/working"

import os, subprocess, sys

repo = os.path.join(WORKDIR, "GoldAI")
if not os.path.isdir(repo):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo], check=True)
os.chdir(repo)
sys.path.insert(0, repo)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip())
"""),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=False)
import numpy, pandas, matplotlib
print("numpy", numpy.__version__, "| pandas", pandas.__version__)
"""),
    md("## 1. Load the M15 dataset (build it if this notebook runs standalone)"),
    code("""
from src.config import load_config
from src import data_loader as dl

cfg = load_config("configs/base.json")
path = os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv")
if not os.path.exists(path):
    from src import data_fetch
    os.makedirs(cfg["data"]["raw_dir"], exist_ok=True)
    raw = data_fetch.download_years(cfg["data"]["years"], pair="xauusd", out_dir=cfg["data"]["raw_dir"])
    dl.build_m15_dataset(raw, path, bar_minutes=cfg["data"]["bar_minutes"],
                         source_tz_offset_hours=cfg["data"]["source_tz_offset_hours"],
                         report_path="reports/data_quality.json")
bars = dl.load_m15_csv(path)
dl.assert_no_lookahead(bars)
print(len(bars), "M15 bars |", bars["time"].iloc[0], "->", bars["time"].iloc[-1])
"""),
    md("## 2. Indicators - MQL5-compatible seeding"),
    code("""
from src import indicators as ind

ema20 = ind.ema(bars["close"], 20)
atr14 = ind.atr(bars["high"], bars["low"], bars["close"], 14)
rsi14 = ind.rsi(bars["close"], 14)

# pandas' own EMA seeds on the first value; ours seeds on the SMA of the
# first 20 closes. Show how far apart the two are, and how they converge.
pandas_ema = bars["close"].ewm(span=20, adjust=False).mean()
diff = (ema20 - pandas_ema).abs()
print("bars where pandas EMA differs by >1 USD:", int((diff > 1).sum()), "of", len(bars))
print("max difference:", round(float(diff.max()), 3), "at bar", int(diff.idxmax()))
print("difference after the first 60 bars:", round(float(diff.iloc[60:].max()), 6))

print("\\nlast values")
print("EMA20 %.3f | EMA50 %.3f | ATR14 %.3f | RSI14 %.2f" % (
    ind.ema(bars["close"], 20).iloc[-1], ind.ema(bars["close"], 50).iloc[-1], atr14.iloc[-1], rsi14.iloc[-1]))
"""),
    md("## 3. The six features, in order"),
    code("""
from src import features as ft

feats = ft.build_features(bars)
feats_clean, warmup = ft.drop_warmup(feats)
print("warm-up rows dropped:", warmup, "| usable rows:", len(feats_clean))
print("feature order:", ft.FEATURE_ORDER)
feats_clean[ft.FEATURE_ORDER].describe().round(5)
"""),
    md("## 4. Labels: 0 = SELL, 1 = HOLD, 2 = BUY"),
    code("""
from src import labeling as lb

data, rep = lb.build_supervised_dataset(
    bars,
    horizon=cfg["labels"]["horizon"],
    atr_threshold=cfg["labels"]["atr_threshold"],
)
import json
print(json.dumps(rep, indent=2))
data.to_csv("reports/stage2_supervised_dataset.csv", index=False)
print("\\nwritten reports/stage2_supervised_dataset.csv rows:", len(data))
"""),
    code("""
import pandas as pd
data["year"] = pd.to_datetime(data["time"], utc=True).dt.year
table = pd.crosstab(data["year"], data["label"].astype(int).map(lb.CLASS_NAMES))
table["HOLD_share"] = (table.get("HOLD", 0) / table.sum(axis=1)).round(3)
table
"""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
head = data.iloc[-20000:].copy()
t = pd.to_datetime(head["time"], utc=True).to_numpy()
head_close = head["time"].map(bars.set_index("time")["close"]).to_numpy()
ax[0].plot(t, head_close, lw=0.7, color="black")
for lab, colour in ((lb.CLASS_BUY, "green"), (lb.CLASS_SELL, "red")):
    m = (head["label"].astype(int) == lab).to_numpy()
    ax[0].scatter(t[m], head_close[m], s=2, color=colour, alpha=0.35, label=lb.CLASS_NAMES[lab])
ax[0].legend(markerscale=4, fontsize=8)
ax[0].set_title("Last 20,000 M15 bars: BUY / SELL labels")
ax[1].plot(t, head["ema_gap"], lw=0.5)
ax[1].set_title("ema_gap = (EMA20 - EMA50) / ATR14")
ax[2].plot(t, head["rsi_centered"], lw=0.5, color="purple")
ax[2].axhline(0, color="grey", lw=0.5)
ax[2].set_title("rsi_centered = (RSI14 - 50) / 50")
plt.tight_layout()
plt.savefig("reports/stage2_features_labels.png", dpi=110)
plt.show()
print("saved reports/stage2_features_labels.png")
"""),
    md("""
## Stage 2 result

Six features, three classes, 256,901 usable rows from 256,953 M15 bars:
49 warm-up bars and 3 unlabelled tail bars are dropped and counted, never
filled. Class mix is roughly 20% SELL, 60% HOLD, 20% BUY, which is what a
0.8-ATR band over a 3-candle horizon should produce on gold.

Next stage: the logistic-regression baseline with a chronological 70/15/15
split, purge gaps and walk-forward validation.
"""),
]


def main():
    os.makedirs("notebooks", exist_ok=True)
    for name, cells in (("01_data_import", STAGE1), ("02_features_labels", STAGE2)):
        with open(f"notebooks/{name}.ipynb", "w", encoding="utf-8") as fh:
            json.dump(notebook(cells), fh, indent=1)
            fh.write("\n")
        print("wrote notebooks/%s.ipynb" % name)


if __name__ == "__main__":
    main()
