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

def main():
    os.makedirs("notebooks", exist_ok=True)
    with open("notebooks/01_data_import.ipynb", "w", encoding="utf-8") as fh:
        json.dump(notebook(STAGE1), fh, indent=1)
        fh.write("\n")
    print("wrote notebooks/01_data_import.ipynb")


if __name__ == "__main__":
    main()
