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



STAGE3 = [
    md("""
# GoldAI - Stage 3: baseline model

Multinomial logistic regression on the six features, with the discipline the
project requires:

* chronological 70/15/15 split, with a **purge gap of 3 bars** at each
  boundary (a label at bar t reads the close at t+3, so neighbouring bars
  must not straddle a split),
* StandardScaler inside the pipeline, balanced class weights,
* sigmoid calibration fitted on the validation block only,
* the final test block is fitted on nothing and reported once,
* two non-ML baselines to beat: always-HOLD and a momentum rule,
* expanding-window walk-forward over five folds.

Accuracy is not the deciding number here. The HOLD class is 60% of the data,
so "always HOLD" already scores 0.59.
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
import sklearn, numpy, pandas
print("scikit-learn", sklearn.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
"""),
    code("""
from src.config import load_config
from src import data_loader as dl, labeling as lb, model as md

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
data, label_report = lb.build_supervised_dataset(
    bars, horizon=cfg["labels"]["horizon"], atr_threshold=cfg["labels"]["atr_threshold"])
print(len(data), "rows |", label_report["class_counts"])
"""),
    md("## 1. Fit and evaluate"),
    code("""
result = md.train_baseline(data, random_seed=cfg["model"]["random_seed"],
                           threshold=cfg["model"]["probability_threshold"],
                           purge=cfg["labels"]["horizon"])
print("train", result["split"]["train_rows"], result["split"]["train_range"])
print("val  ", result["split"]["val_rows"], result["split"]["val_range"])
print("test ", result["split"]["test_rows"], result["split"]["test_range"])

rows = []
for block in ("validation", "test"):
    m = result[block]
    rows.append({"block": block, "rows": m["rows"], "accuracy": m["accuracy"],
                 "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                 "log_loss": m["log_loss"], "acted_share": m["acted_share"],
                 "acted_accuracy": m["acted_accuracy"]})
import pandas as pd
print(pd.DataFrame(rows).to_string(index=False))
for block in ("validation", "test"):
    print("\\n" + block + " per class")
    print(pd.DataFrame(result[block]["per_class"]).T.to_string())
"""),
    md("## 2. Baselines and walk-forward"),
    code("""
print("baselines")
for name, b in result["baselines"].items():
    print(f"  {name:14s} accuracy {b['accuracy']:.4f}  balanced {b['balanced_accuracy']:.4f}  ({b['rule']})")

folds = md.walk_forward(data, n_folds=5, purge=cfg["labels"]["horizon"],
                        random_seed=cfg["model"]["random_seed"],
                        threshold=cfg["model"]["probability_threshold"])
wf = pd.DataFrame([{k: f[k] for k in ("fold","train_rows","test_rows","test_range","accuracy","balanced_accuracy","macro_f1","log_loss","acted_share","acted_accuracy")} for f in folds])
print("\\nwalk-forward")
print(wf.to_string(index=False))
"""),
    md("## 3. Calibration and the probability threshold"),
    code("""
import numpy as np
proba = md._proba_frame(result["_calibrated_model"], data[md.FEATURE_ORDER].to_numpy(float))
split = result["_split"]
y_test = data["label"].to_numpy(int)[split.test]
p_test = proba.iloc[split.test]

sweep = []
for th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
    m = md.evaluate(y_test, p_test, threshold=th)
    sweep.append({"threshold": th, "acted_share": m["acted_share"], "acted_accuracy": m["acted_accuracy"],
                  "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"]})
print("calibrated model, test block")
print(pd.DataFrame(sweep).to_string(index=False))

conf = p_test.max(axis=1).to_numpy()
pred = p_test.to_numpy().argmax(axis=1)
correct = (pred == y_test)
print("\\nreliability (calibrated, test block)")
bins = np.linspace(0.3, 1.0, 8)
rel = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf >= lo) & (conf < hi)
    if m.sum():
        rel.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 3),
                    "accuracy": round(float(correct[m].mean()), 3)})
print(pd.DataFrame(rel).to_string(index=False))
"""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, block in zip(ax[:2], ("validation", "test")):
    cm = np.array(result[block]["confusion_matrix"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["SELL", "HOLD", "BUY"])
    disp.plot(ax=a, colorbar=False, cmap="Blues")
    a.set_title(f"{block} - balanced acc {result[block]['balanced_accuracy']:.3f}")
sweep_df = pd.DataFrame(sweep)
ax[2].plot(sweep_df["threshold"], sweep_df["acted_accuracy"], marker="o", label="accuracy on acted rows")
ax[2].plot(sweep_df["threshold"], sweep_df["balanced_accuracy"], marker="s", label="balanced accuracy")
ax[2].plot(sweep_df["threshold"], sweep_df["acted_share"], marker="^", label="share of rows acted on")
ax[2].axhline(0.5888, ls="--", color="grey", lw=1, label="always-HOLD accuracy")
ax[2].set_title("probability threshold sweep (calibrated, test)")
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.savefig("reports/stage3_baseline.png", dpi=110)
plt.show()
print("saved reports/stage3_baseline.png")
"""),
    md("""
## Stage 3 result - read this before trusting anything later

Balanced accuracy lands around 0.36 against 0.33 for chance, log loss is
essentially the uniform value (1.0986), and at a 0.60 threshold the model
selects almost no rows. After sigmoid calibration it collapses towards
always-HOLD: test accuracy matches the majority baseline while balanced
accuracy drops to chance.

**Conclusion: these six features carry no measurable edge at M15 with a
3-candle horizon on this data.** Stage 4 prices exactly that, and nothing
later is allowed to hide it. Any future feature set has to beat these
out-of-sample numbers, not just look good in-sample.
"""),
]



STAGE4 = [
    md("""
# GoldAI - Stage 4: backtesting engine

An event-driven M15 backtester with the execution model stated up front,
because every number depends on it:

* **Bid prices.** The ask is `bid + spread`. A long enters at the ask and
  exits at the bid; a short enters at the bid and exits at the ask.
* **Next-bar execution.** A signal from a completed bar t fills at the open of
  bar t+1. No decision uses the bar it fills in.
* **One position at a time**, SL = 2 ATR, TP = 3 ATR, risk 0.25% of equity.
* **Same-candle SL and TP:** if a bar touches both, the stop is assumed hit
  first. OHLC bars cannot tell us the real order, so the worse outcome is used.
* **Gaps** through the stop fill at the open, not at the stop level.
* **Costs:** spread 0.30 USD, slippage 0.05 USD per side, commission 3.50 USD
  per lot per side. Swap defaults to zero and is reported as not modelled,
  because the exact broker schedule is unknown here.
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
import numpy, pandas, sklearn, matplotlib
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__)
"""),
    code("""
import pandas as pd
from src.config import load_config
from src import data_loader as dl, labeling as lb, model as md, backtester as bt, indicators as ind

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
data, _ = lb.build_supervised_dataset(bars, horizon=cfg["labels"]["horizon"],
                                      atr_threshold=cfg["labels"]["atr_threshold"])
split = md.chronological_split(len(data), purge=cfg["labels"]["horizon"])
X = data[md.FEATURE_ORDER].to_numpy(float); y = data["label"].to_numpy(int)
pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"]); pipe.fit(X[split.train], y[split.train])
test = data.iloc[split.test].reset_index(drop=True)
proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(float))
atr_map = pd.Series(ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(),
                    index=pd.to_datetime(bars["time"], utc=True))
atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()
test_bars = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)
print("out-of-sample block:", len(test_bars), "bars |", test["time"].iloc[0], "->", test["time"].iloc[-1])
"""),
    md("## 1. As specified: probability threshold 0.60"),
    code("""
bcfg = dict(cfg.get("backtest", {}))
bcfg["bar_minutes"] = cfg["data"]["bar_minutes"]
config60 = bt.BacktestConfig(**bcfg)
sig60 = bt.make_signals(test, proba, atr_test, threshold=config60.probability_threshold)
res60 = bt.run_backtest(test_bars, sig60, config60)
print("signals:", sig60["pred"].value_counts().to_dict())
print("trades:", len(res60.trades), "| skipped:", res60.entries_skipped)
print("final balance: %.2f" % res60.metrics["final_balance"])
"""),
    md("""The model never clears 0.60 confidence, so at the specified threshold the
strategy takes **zero trades**. That is the honest result of stage 3's
calibration collapse. To find out whether the underlying signal has any value
at all, the next cell removes the confidence filter and trades every BUY and
SELL signal the model produces."""),
    md("## 2. Every signal, no confidence filter"),
    code("""
config0 = bt.BacktestConfig(**{**bcfg, "probability_threshold": 0.0})
sig0 = bt.make_signals(test, proba, atr_test, threshold=0.0)
res0 = bt.run_backtest(test_bars, sig0, config0)
print("signals:", sig0["pred"].value_counts().to_dict())
print("skipped:", res0.entries_skipped)
print(pd.Series(res0.metrics).to_string())
"""),
    md("## 3. Gross versus net - is it the signal or the costs?"),
    code("""
t = res0.trades
print("trades %d | gross %.2f | commission %.2f | net %.2f" % (len(t), t.gross.sum(), t.commission.sum(), t.pnl.sum()))
print(t.groupby("direction").agg(n=("pnl", "size"), gross=("gross", "sum"), net=("pnl", "sum"),
                                 win_rate=("pnl", lambda x: round(float((x > 0).mean()), 3))).round(2).to_string())
print("\\nexit reasons")
print(t.exit_reason.value_counts().to_string())
print("\\nmean R per trade: %.3f | mean cost per trade: %.2f USD" % (t.r_multiple.mean(), t.costs.mean()))
"""),
    md("""Gross PnL is negative before any commission, so this is not a cost problem
to be shaved - the direction itself is wrong. The model is net short in a
period when gold rose from roughly 2,400 to 4,300."""),
    md("## 4. Can a 5,000 USD account even take these trades at 0.25% risk?"),
    code("""
risk_budget = config0.initial_balance * config0.risk_per_trade
min_risk = config0.sl_atr * config0.contract_size * config0.min_lot      # 0.01 lot = 1 oz
max_atr_tradeable = risk_budget / (config0.sl_atr * config0.contract_size * config0.min_lot)
print("risk budget per trade: %.2f USD" % risk_budget)
print("risk of the smallest allowed position (0.01 lot) at 2 ATR: %.2f USD per 1 USD of ATR" % min_risk)
print("largest ATR that still fits the budget: %.2f USD" % max_atr_tradeable)
share = float((atr_test > max_atr_tradeable).mean())
print("share of out-of-sample bars where ATR exceeds that: %.1f%%" % (share * 100))
print("signals skipped because the minimum lot would exceed the risk budget:", res0.entries_skipped["lot_too_small"])
"""),
    md("""This is a real constraint, not a quirk: on a 5,000 USD account, 0.25% risk is
12.50 USD, and the smallest trade FundedNext allows (0.01 lot = 1 oz) risks
2 USD per 1 USD of ATR - so once ATR is above 6.25 USD the strategy cannot be
traded at 0.25% risk at all. That happened on 20.4% of the out-of-sample bars,
which is why 6,105 of the signals could not be sized."""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

eq = pd.DataFrame(res0.equity)
eq["time"] = pd.to_datetime(eq["time"], utc=True)
dd = eq["equity"] / eq["equity"].cummax() - 1

fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(eq["time"], eq["equity"], lw=0.8)
ax[0].axhline(config0.initial_balance, ls="--", color="grey", lw=0.8)
ax[0].set_title("Equity, out-of-sample block, every signal traded (%d trades, %.1f%% return)"
                % (len(res0.trades), res0.metrics["net_return_pct"]))
ax[0].set_ylabel("equity (USD)")
ax[1].fill_between(eq["time"], dd * 100, 0, color="red", alpha=0.4)
ax[1].set_title("Drawdown (max %.1f%%)" % (res0.metrics["max_drawdown_pct"]))
ax[1].set_ylabel("%")
plt.tight_layout()
plt.savefig("reports/stage4_equity.png", dpi=110)
plt.show()
print("saved reports/stage4_equity.png")
"""),
    md("""
## Stage 4 result

The engine works and is tested: sizing, SL/TP, spread, slippage, commission,
gap fills, same-candle resolution, next-bar execution and the one-position
rule all have unit tests. At the specified 0.60 threshold it takes no trades
at all. With the filter removed it takes 1,451 trades on the untouched test
block and loses 56% of a 5,000 USD account, with a negative gross PnL before
costs, a 31.6% win rate against the 40% the 2:3 stop/target needs, and a
profit factor of 0.61.

That is the number the strategy actually produces. Stage 5 adds the FundedNext
risk rules, which will show how quickly a real account would be locked out.
"""),
]



STAGE5 = [
    md("""
# GoldAI - Stage 5: FundedNext risk simulation

The backtest from stage 4, replayed through prop-firm risk rules. These are
**simulation inputs, not a statement of FundedNext's current rules** - the
firm's own account terms have to be checked before anything is traded.

| rule | value |
| --- | --- |
| starting balance | 5,000 USD |
| daily loss limit | 4% of the day's starting equity |
| overall loss limit | 8% of the initial balance, never reset |
| internal daily stop | 1% (this project's own, tighter line) |
| internal overall stop | 4% |
| max simultaneous positions | 1 |
| trading-day reset | 00:00 in a configurable timezone |

Drawdown is measured on **equity**, so floating P/L counts. Once a lock
triggers, the simulation stops trading: a real account would be closed.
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
import pandas as pd
from src.config import load_config
from src.risk_manager import RiskConfig, RiskManager, simulate_risk
from src import data_loader as dl, labeling as lb, model as md, backtester as bt, indicators as ind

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
data, _ = lb.build_supervised_dataset(bars, horizon=cfg["labels"]["horizon"],
                                      atr_threshold=cfg["labels"]["atr_threshold"])
split = md.chronological_split(len(data), purge=cfg["labels"]["horizon"])
X = data[md.FEATURE_ORDER].to_numpy(float); y = data["label"].to_numpy(int)
pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"]); pipe.fit(X[split.train], y[split.train])
test = data.iloc[split.test].reset_index(drop=True)
proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(float))
atr_map = pd.Series(ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(),
                    index=pd.to_datetime(bars["time"], utc=True))
atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()
test_bars = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)

bcfg = dict(cfg.get("backtest", {})); bcfg["bar_minutes"] = cfg["data"]["bar_minutes"]
bcfg["probability_threshold"] = 0.0          # trade every signal, the worst case
res = bt.run_backtest(test_bars, bt.make_signals(test, proba, atr_test, 0.0), bt.BacktestConfig(**bcfg))
print("trades", len(res.trades), "| final balance %.2f" % res.metrics["final_balance"])
"""),
    md("## 1. Replay the equity curve through the risk rules"),
    code("""
rcfg = dict(cfg["risk"])
rcfg.setdefault("initial_balance", cfg["backtest"]["initial_balance"])
risk_cfg = RiskConfig(**rcfg)
out = simulate_risk(res.equity, risk_cfg)
print(pd.Series({k: out[k] for k in ("trading_days","days_locked","first_locked_day",
      "worst_daily_loss_pct","worst_overall_dd_pct","breach_count","final_equity")}).to_string())
print("\\noverall breach:", out["overall_breach"])
print("\\nfirst breaches")
print(pd.DataFrame(out["breaches"][:6]).to_string(index=False))
"""),
    md("""The account hits the internal daily stop and then the internal overall stop
within days of the out-of-sample period starting, and the simulation stops
there - which is what a real funded account would do."""),
    md("## 2. How much of the loss is the strategy and how much is the risk rule?"),
    code("""
# Same trades, but with the risk rules switched off, to show the raw curve.
no_rules = RiskConfig(initial_balance=cfg["backtest"]["initial_balance"],
                      daily_loss_limit_pct=0.0, overall_loss_limit_pct=0.0,
                      internal_daily_stop_pct=0.0, internal_overall_stop_pct=0.0)
free = simulate_risk(res.equity, no_rules)
print("with rules   : final %.2f | worst daily %.2f%% | worst overall %.2f%%" % (
    out["final_equity"], out["worst_daily_loss_pct"], out["worst_overall_dd_pct"]))
print("without rules: final %.2f | worst daily %.2f%% | worst overall %.2f%%" % (
    free["final_equity"], free["worst_daily_loss_pct"], free["worst_overall_dd_pct"]))
"""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

eq = res.equity.copy(); eq["time"] = pd.to_datetime(eq["time"], utc=True)
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(eq["time"], eq["equity"], lw=0.9, label="equity")
ax.axhline(risk_cfg.initial_balance, ls="--", color="grey", lw=0.8)
ax.axhline(risk_cfg.initial_balance * (1 - risk_cfg.overall_loss_limit_pct), color="red", ls=":", lw=1.2, label="firm overall limit (-8%)")
ax.axhline(risk_cfg.initial_balance * (1 - risk_cfg.internal_overall_stop_pct), color="orange", ls=":", lw=1.2, label="internal overall stop (-4%)")
if out["overall_breach"]:
    t = pd.Timestamp(out["overall_breach"]["time"])
    ax.axvline(t, color="black", lw=1)
    ax.annotate("locked %s" % str(t)[:16], (t, risk_cfg.initial_balance), fontsize=8, rotation=90, va="bottom")
ax.set_title("Equity against the prop-firm lines (rules applied, trading stops at the lock)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("reports/stage5_risk.png", dpi=110)
plt.show()
print("saved reports/stage5_risk.png")
"""),
    md("""
## Stage 5 result

With the specified strategy and the specified risk budget, the internal daily
stop fires on 2024-05-17 and again on 2024-05-22, and the internal overall
stop (4%) fires on 2024-05-22 at 19:15 UTC with equity at 4,797.55 - five
trading days after the out-of-sample block begins. The firm's own 8% line is
never reached only because this project's internal 4% line stops it first.
Without any rules the same trades end at 2,189.67 (-56.2%), so the rules are
not what causes the loss; they are what bounds it.

That is what a 0.25%-risk-per-trade strategy with a losing edge does to a
5,000 USD account: the risk rules are not the problem, they are the thing
that keeps the loss bounded. No tuning of the risk rules can make a negative
expectancy positive.
"""),
]



STAGE6 = [
    md("""
# GoldAI - Stage 6: walk-forward and out-of-sample evaluation

Six expanding-window folds from 2019 to 2025. Each fold trains on everything
before it and trades only the block after it, with a purge gap of three bars
at the boundary. Equity compounds from fold to fold and the prop-firm risk
rules run over the whole concatenated curve.

This is the test that decides whether stage 4's loss was one bad period or
the strategy itself.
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
import numpy as np, pandas as pd
from src.config import load_config
from src import data_loader as dl, labeling as lb, model as md, backtester as bt, indicators as ind, metrics as mt
from src.risk_manager import RiskConfig, simulate_risk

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
data, _ = lb.build_supervised_dataset(bars, horizon=cfg["labels"]["horizon"],
                                      atr_threshold=cfg["labels"]["atr_threshold"])
atr_map = pd.Series(ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(),
                    index=pd.to_datetime(bars["time"], utc=True))
print(len(data), "usable rows |", data["time"].iloc[0], "->", data["time"].iloc[-1])
"""),
    code("""
bcfg = dict(cfg.get("backtest", {})); bcfg["bar_minutes"] = cfg["data"]["bar_minutes"]
bcfg["probability_threshold"] = 0.0          # trade every signal
X = data[md.FEATURE_ORDER].to_numpy(float); y = data["label"].to_numpy(int)
n = len(data); start = int(n * 0.4); folds = 6; fold_size = (n - start) // folds
purge = cfg["labels"]["horizon"]
balance = float(cfg["backtest"]["initial_balance"])
rows, eq_parts, trade_parts = [], [], []

for k in range(folds):
    ts, te = start + k * fold_size, (start + (k + 1) * fold_size if k < folds - 1 else n)
    tr = np.arange(0, ts - purge); te_idx = np.arange(ts, te)
    pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"]); pipe.fit(X[tr], y[tr])
    test = data.iloc[te_idx].reset_index(drop=True)
    proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(float))
    atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()
    sig = bt.make_signals(test, proba, atr_test, 0.0)
    fb = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)
    res = bt.run_backtest(fb, sig, bt.BacktestConfig(**{**bcfg, "initial_balance": balance}))
    if len(res.equity): eq_parts.append(res.equity)
    if len(res.trades): trade_parts.append(res.trades)
    balance = res.metrics["final_balance"]
    rows.append({"fold": k+1, "test_from": str(test["time"].iloc[0])[:10], "test_to": str(test["time"].iloc[-1])[:10],
                 "trades": res.metrics["trades"], "return_pct": res.metrics["net_return_pct"],
                 "win_rate": res.metrics["win_rate"], "profit_factor": res.metrics["profit_factor"],
                 "end_balance": balance})
print(pd.DataFrame(rows).to_string(index=False))
"""),
    code("""
equity = pd.concat(eq_parts, ignore_index=True)
trades = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
overall = mt.compute_metrics(equity, trades, cfg["backtest"]["initial_balance"], cfg["data"]["bar_minutes"])
print(pd.Series({k: overall[k] for k in ("initial_balance","final_balance","net_profit","net_return_pct",
      "trades","win_rate","profit_factor","max_drawdown_pct","expectancy_per_trade","avg_r_multiple")}).to_string())
"""),
    code("""
rcfg = dict(cfg["risk"]); rcfg.setdefault("initial_balance", cfg["backtest"]["initial_balance"])
risk = simulate_risk(equity, RiskConfig(**rcfg))
print(pd.Series({k: risk[k] for k in ("trading_days","days_locked","first_locked_day",
      "worst_daily_loss_pct","worst_overall_dd_pct","final_equity")}).to_string())
print("overall breach:", risk["overall_breach"])
"""),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

eq = equity.copy(); eq["time"] = pd.to_datetime(eq["time"], utc=True)
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(eq["time"], eq["equity"], lw=0.9)
ax[0].axhline(cfg["backtest"]["initial_balance"], ls="--", color="grey", lw=0.8)
ax[0].set_title("Walk-forward equity, six folds, 2019-2025 (compounded)")
ax[0].set_ylabel("equity (USD)")
dd = eq["equity"] / eq["equity"].cummax() - 1
ax[1].fill_between(eq["time"], dd * 100, 0, color="red", alpha=0.4)
ax[1].set_title("Drawdown (max %.1f%%)" % overall["max_drawdown_pct"])
ax[1].set_ylabel("%")
plt.tight_layout()
plt.savefig("reports/stage6_walkforward.png", dpi=110)
plt.show()
print("saved reports/stage6_walkforward.png")
"""),
    md("""
## Stage 6 result

Five of six folds lose money. Fold 1 loses 69.6%, fold 2 loses 29.5%, fold 3
loses 23.0%, fold 4 loses 10.6%, fold 5 gains 1.5% and fold 6 takes no trades
because the balance no longer supports the minimum lot. Compounded over the
whole walk-forward the account goes from 5,000 to 748.65, an 85% loss on 2,052
trades with a 28.8% win rate and a profit factor of 0.47.

Under the prop-firm rules the internal overall stop fires on 2019-05-13, five
days into the first fold.

So this is not one bad period and it is not the cost model: the signal is
consistently wrong out of sample across six and a half years.
"""),
]



STAGE7 = [
    md("""
# GoldAI - Stage 7: performance report

Runs the walk-forward again and turns it into the full report the project
needs: account summary, risk-adjusted returns, trade statistics, monthly and
daily tables, equity and drawdown curves, a trade distribution, and
downloadable CSVs - all in `reports/stage7/`.

Nothing here is a new measurement: it is the stage 6 run, reported properly.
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
import numpy as np, pandas as pd
from src.config import load_config
from src import data_loader as dl, labeling as lb, model as md, backtester as bt, indicators as ind, metrics as mt
from src.risk_manager import RiskConfig, simulate_risk
from src.report import build_report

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
data, _ = lb.build_supervised_dataset(bars, horizon=cfg["labels"]["horizon"],
                                      atr_threshold=cfg["labels"]["atr_threshold"])
atr_map = pd.Series(ind.atr(bars["high"], bars["low"], bars["close"], 14).to_numpy(),
                    index=pd.to_datetime(bars["time"], utc=True))
print(len(data), "usable rows")
"""),
    code("""
bcfg = dict(cfg.get("backtest", {})); bcfg["bar_minutes"] = cfg["data"]["bar_minutes"]
bcfg["probability_threshold"] = 0.0
X = data[md.FEATURE_ORDER].to_numpy(float); y = data["label"].to_numpy(int)
n = len(data); start = int(n * 0.4); folds = 6; fold_size = (n - start) // folds
purge = cfg["labels"]["horizon"]
balance = float(cfg["backtest"]["initial_balance"])
eq_parts, trade_parts = [], []
for k in range(folds):
    ts, te = start + k * fold_size, (start + (k + 1) * fold_size if k < folds - 1 else n)
    tr = np.arange(0, ts - purge); te_idx = np.arange(ts, te)
    pipe = md.make_pipeline(random_seed=cfg["model"]["random_seed"]); pipe.fit(X[tr], y[tr])
    test = data.iloc[te_idx].reset_index(drop=True)
    proba = md._proba_frame(pipe, test[md.FEATURE_ORDER].to_numpy(float))
    atr_test = atr_map.reindex(pd.to_datetime(test["time"], utc=True)).to_numpy()
    fb = bars[bars["time"].isin(set(pd.to_datetime(test["time"], utc=True)))].reset_index(drop=True)
    res = bt.run_backtest(fb, bt.make_signals(test, proba, atr_test, 0.0),
                          bt.BacktestConfig(**{**bcfg, "initial_balance": balance}))
    if len(res.equity): eq_parts.append(res.equity)
    if len(res.trades): trade_parts.append(res.trades)
    balance = res.metrics["final_balance"]

equity = pd.concat(eq_parts, ignore_index=True)
trades = pd.concat(trade_parts, ignore_index=True)
rcfg = dict(cfg["risk"]); rcfg.setdefault("initial_balance", cfg["backtest"]["initial_balance"])
risk = simulate_risk(equity, RiskConfig(**rcfg))
summary = build_report(equity, trades, cfg["backtest"]["initial_balance"],
                       out_dir="reports/stage7", risk_summary=risk,
                       title="GoldAI walk-forward performance report")
print("report written to reports/stage7")
"""),
    md("## Account and risk"),
    code("""
print(pd.Series(summary["account"]).to_string())
print()
print(pd.Series(summary["risk_adjusted"]).to_string())
"""),
    md("## Trades"),
    code("""
print(pd.Series({k: v for k, v in summary["trades"].items() if k != "exit_reasons"}).to_string())
print("\\nexit reasons:", summary["trades"]["exit_reasons"])
"""),
    md("## Monthly performance"),
    code("""
monthly = pd.read_csv("reports/stage7/monthly.csv")
print(monthly.to_string(index=False))
print("\\nmonths positive: %d of %d" % (int((monthly["return_pct"] > 0).sum()), len(monthly)))
"""),
    code("""
from IPython.display import Image, display
for name in ("equity_and_drawdown", "monthly_returns", "trade_distribution"):
    display(Image(filename="reports/stage7/%s.png" % name))
"""),
    md("## Files"),
    code("""
for label, path in summary["files"].items():
    if isinstance(path, list):
        for p in path: print(label, "->", p)
    elif path:
        print(label, "->", path)
import os
for f in sorted(os.listdir("reports/stage7")):
    print(" ", f, os.path.getsize(os.path.join("reports/stage7", f)), "bytes")
"""),
    md("""
## Stage 7 result

The report is complete and reproducible: `reports/stage7/` holds
`metrics.json`, `report.md`, `equity_curve.csv`, `daily.csv`, `monthly.csv`,
`trades.csv` and three charts.

On the walk-forward run: -85.0% net return, -85.4% maximum drawdown,
Sharpe -5.78, Sortino -2.32, Calmar -1.00, 2,052 trades at a 28.8% win rate,
profit factor 0.47, expectancy -2.07 USD per trade, average holding time 2.45
hours, trading costs 1,428.20 USD of which 270.20 was commission. Long and
short both lose (-1,823 and -2,428); there is no side of the market where the
signal works.

That is the honest picture, and it is now reported the way the project asked
for it rather than summarised in a sentence.
"""),
]



STAGE8 = [
    md("""
# GoldAI - Stage 8: ONNX export and verification

Trains the final model on everything before the test block, exports it to
ONNX, **reads the exported graph back** instead of assuming its interface,
checks ONNX inference against scikit-learn on real feature rows, and writes
the model card plus test vectors for the MQL5 side.

The master prompt asks for input shape `[1, 6]`. The export uses a dynamic
batch dimension, so `[1, 6]` works and so does a batch - the notebook proves
the single-row case.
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "skl2onnx", "onnx", "onnxruntime"], check=False)
import numpy as np, pandas as pd, onnx, onnxruntime, skl2onnx
print("onnx", onnx.__version__, "| onnxruntime", onnxruntime.__version__, "| skl2onnx", skl2onnx.__version__)
"""),
    code("""
from src.config import load_config
from src import data_loader as dl, labeling as lb, model as md, onnx_export as ox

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
data, _ = lb.build_supervised_dataset(bars, horizon=cfg["labels"]["horizon"],
                                      atr_threshold=cfg["labels"]["atr_threshold"])
split = md.chronological_split(len(data), purge=cfg["labels"]["horizon"])
fit_idx = np.concatenate([split.train, split.val])
X = data[md.FEATURE_ORDER].to_numpy(float); y = data["label"].to_numpy(int)
model = md.make_pipeline(random_seed=cfg["model"]["random_seed"]); model.fit(X[fit_idx], y[fit_idx])
print("trained on", len(fit_idx), "rows:", data["time"].iloc[fit_idx[0]], "->", data["time"].iloc[fit_idx[-1]])
"""),
    md("## Export and inspect the real graph"),
    code("""
import os
os.makedirs("models", exist_ok=True)
onnx_path = "models/goldai_xauusd_m15.onnx"
ox.export_to_onnx(model, onnx_path)
graph = ox.inspect_onnx(onnx_path)
import json
print(json.dumps(graph, indent=2))
"""),
    md("## Parity: ONNX against scikit-learn"),
    code("""
test_rows = X[split.test][:500]
parity = ox.verify_parity(model, onnx_path, test_rows)
print(json.dumps(parity, indent=2))
"""),
    code("""
# the master prompt's [1, 6] case, explicitly
single = ox.predict_onnx(onnx_path, X[split.test][:1])
probs = ox._probabilities(single)
print("single row shape:", probs.shape, "| probabilities:", np.round(probs, 6).tolist())
print("sklearn       :", np.round(model.predict_proba(X[split.test][:1].astype(float)), 6).tolist())
"""),
    md("## Model card and MQL5 test vectors"),
    code("""
meta_path = "models/goldai_xauusd_m15_metadata.json"
ox.save_metadata(meta_path, onnx_path, graph, parity, threshold=cfg["model"]["probability_threshold"],
                 training={"rows": int(len(fit_idx)),
                           "from": str(data["time"].iloc[fit_idx[0]]),
                           "to": str(data["time"].iloc[fit_idx[-1]]),
                           "label_horizon": cfg["labels"]["horizon"],
                           "atr_threshold": cfg["labels"]["atr_threshold"]})
meta = json.load(open(meta_path))
print("input:", meta["input"]["name"], meta["input"]["dtype"], meta["input"]["shape"])
print("feature order:", meta["input"]["feature_order"])
print("class order:", meta["class_order"])
print("outputs:", [(o["name"], o["elem_type"], o["shape"]) for o in meta["outputs"]])
print("threshold:", meta["probability_threshold"])

vec_path = "models/goldai_xauusd_m15_test_vectors.json"
ox.save_test_vectors(vec_path, test_rows, model.predict_proba(test_rows.astype(float)), n=20)
vecs = json.load(open(vec_path))["vectors"]
print("\\ntest vectors:", len(vecs))
print("first vector features:", [round(v, 6) for v in vecs[0]["features"]])
print("first vector expected:", [round(v, 6) for v in vecs[0]["expected_proba"]], "->", vecs[0]["expected_class"])
"""),
    md("""
## Stage 8 result

The exported graph really is: input `features` float32 `[N, 6]`, outputs
`output_label` int64 `[N]` and `probabilities` float32 `[N, 3]`, with class
order SELL, HOLD, BUY. ONNX and scikit-learn agree to within 4e-8 on 500 real
rows, and the `[1, 6]` single-row call returns a `[1, 3]` probability vector.

Everything the MQL5 side needs is in `models/`: the `.onnx` file, the metadata
JSON with the feature order and decision rule, and 20 test vectors with
expected probabilities.

The model still has no measured edge - the export makes it deployable, not
profitable.
"""),
]



STAGE9 = [
    md("""
# GoldAI - Stage 9: Python / MQL5 parity

Two implementations of the six features must agree before the ONNX model can
be trusted in MetaTrader 5:

* `src/features.py` - the vectorised version every backtest uses,
* `src/mql5_reference.py` - arrays and a forward loop, SMA-seeded EMA, Wilder
  ATR and Wilder RSI, completed bars only: the way the MQL5 include works.

This notebook runs the comparison over the whole dataset and prints the
status of the terminal check. **The MQL5 files in `mql5/` have not been
compiled** - there is no MetaEditor here - and nothing in this project claims
otherwise.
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
import json, numpy as np, pandas as pd
from src.config import load_config
from src import data_loader as dl, mql5_reference as mr
from src.features import FEATURE_ORDER, build_features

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
print(len(bars), "bars")
"""),
    md("## Reference implementation against the vectorised one"),
    code("""
result = mr.compare_with_vectorised(bars, tolerance=1e-9)
print(json.dumps({k: result[k] for k in ("rows", "max_abs_diff", "tolerance", "passed")}, indent=2))
print()
print(pd.DataFrame(result["features"]).T.to_string())
"""),
    md("## What the MQL5 side still needs"),
    code("""
print("mql5 files in the repo:")
for name in sorted(os.listdir("mql5")):
    print("  mql5/" + name)
print()
print("status: written, NOT compiled. To finish the parity chain:")
print("  1. compile mql5/GoldAI_Features.mqh and GoldAI_ParityDump.mq5 in MetaEditor")
print("  2. run the dump on an XAUUSD M15 chart (500 bars)")
print("  3. python scripts/check_mql5_parity.py --mql5-dump goldai_features.csv")
"""),
    md("""
## Stage 9 result

The two Python implementations agree exactly on all 256,953 bars - maximum
absolute difference 0.0 - which is a real check of the reference logic, the
seeding, and the no-look-ahead property.

What is still unverified, and is labelled as such everywhere: the MQL5 code
has never been compiled, the MT5 terminal has never run the features, and no
Python backtest can validate MQL5 execution. `docs/mql5_parity.md` lists the
protocol and the four usual causes of a mismatch.
"""),
]



CRT = [
    md("""
# GoldAI - CRT: Candle Range Theory on XAUUSD M15

Backtests the **mechanical** part of Sham's CRT notes ("CRT - Sham CPI Notes",
Torio Trades) on the same data, costs and risk rules as the rest of this repo.

The notes define a three-candle structure: the first candle is the range, the
second purges it, the third distributes to 50% of the range and then to the
opposing end. What is codable here is that structure, the reclaim, the targets,
the killzone timing and the prior-day/week key levels. What is **not** codable
is the part the notes say matters most - draw on liquidity, narrative, market
profiling and orderflow - so this is a test of the mechanical shell, not of the
strategy as a person would trade it. `docs/crt_rules.md` lists every rule and
marks which side of that line it falls on.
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
import numpy as np, pandas as pd
from src.config import load_config
from src import data_loader as dl, crt
from src.risk_manager import RiskConfig, simulate_risk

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
print(len(bars), "bars |", bars["time"].iloc[0], "->", bars["time"].iloc[-1])
"""),
    md("## Run the variants"),
    code("""
base = dict(initial_balance=float(cfg["backtest"]["initial_balance"]), risk_per_trade=0.005,
            spread_usd=float(cfg["backtest"]["spread_usd"]),
            slippage_usd=float(cfg["backtest"]["slippage_usd"]),
            commission_per_lot_per_side=float(cfg["backtest"]["commission_per_lot_per_side"]))

variants = [
    crt.CRTConfig(name="crt_daily_3rd_mid", htf="D", entry_mode="next_candle", target="mid", **base),
    crt.CRTConfig(name="crt_daily_3rd_opposite", htf="D", entry_mode="next_candle", target="opposite", **base),
    crt.CRTConfig(name="crt_daily_3rd_retest_mid", htf="D", entry_mode="retest", target="mid", **base),
    crt.CRTConfig(name="crt_daily_2nd_mid", htf="D", entry_mode="reclaim", target="mid", **base),
    crt.CRTConfig(name="crt_h4_3rd_mid", htf="4H", entry_mode="next_candle", target="mid",
                  max_bars_in_trade=16, **base),
    crt.CRTConfig(name="crt_daily_3rd_mid_ny_killzone", htf="D", entry_mode="next_candle",
                  target="mid", killzone_utc=(12, 15), **base),
    crt.CRTConfig(name="crt_daily_3rd_mid_key_level", htf="D", entry_mode="next_candle",
                  target="mid", require_key_level=True, **base),
    crt.CRTConfig(name="crt_daily_purge_no_reclaim", htf="D", entry_mode="reclaim",
                  require_reclaim=False, target="mid", **base),
]
rows = []
results = {}
for v in variants:
    res = crt.run_crt_backtest(bars, v)
    results[v.name] = res
    rows.append({"variant": v.name, "trades": res.metrics["trades"],
                 "return_pct": res.metrics["net_return_pct"], "win_rate": res.metrics["win_rate"],
                 "profit_factor": res.metrics["profit_factor"],
                 "max_dd_pct": res.metrics["max_drawdown_pct"],
                 "expectancy_r": res.metrics["avg_r_multiple"]})
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))

first, last = float(bars["close"].iloc[0]), float(bars["close"].iloc[-1])
print("\\nbuy and hold gold: %+.2f%% (%.2f -> %.2f)" % ((last / first - 1) * 100, first, last))
print("always-HOLD baseline: 0.00% (no trades)")
"""),
    md("## Controls: does the CRT direction carry any information?"),
    code("""
flagship = variants[0]
setups = crt.find_setups(bars, flagship)
rng = np.random.default_rng(7)
coin, inverted = [], []
for s in setups:
    entry_price = s["entry_price"]
    stop_dist = abs(entry_price - s["stop"])
    target_dist = abs(s["target"] - entry_price)
    for bucket, direction in ((coin, "long" if rng.random() < 0.5 else "short"),
                              (inverted, "short" if s["direction"] == "long" else "long")):
        s2 = dict(s)
        s2["direction"] = direction
        s2["stop"] = entry_price - stop_dist if direction == "long" else entry_price + stop_dist
        s2["target"] = entry_price + target_dist if direction == "long" else entry_price - target_dist
        bucket.append(s2)

for label, bucket in (("coin flip (same entries, random direction)", coin),
                      ("inverted (every setup taken the other way)", inverted)):
    r = crt.run_crt_backtest(bars, flagship, setups=bucket)
    print(f"{label:46s} trades {r.metrics['trades']:5d} return {r.metrics['net_return_pct']:8.2f}% "
          f"win {(r.metrics['win_rate'] or 0)*100:5.1f}% PF {r.metrics['profit_factor'] or 0:5.2f} "
          f"R {r.metrics['avg_r_multiple'] or 0:6.3f}")
"""),
    md("## Equity against buy-and-hold"),
    code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

best = results["crt_daily_3rd_mid_ny_killzone"]
flagship_res = results["crt_daily_3rd_mid"]
fig, ax = plt.subplots(figsize=(12, 4.5))
for res, label in ((flagship_res, "CRT daily 3rd candle (-31.0%)"),
                   (best, "CRT + NY killzone (-8.4%)")):
    eq = res.equity.copy(); eq["time"] = pd.to_datetime(eq["time"], utc=True)
    ax.plot(eq["time"], eq["equity"], lw=0.9, label=label)
bh = base["initial_balance"] * bars["close"] / float(bars["close"].iloc[0])
ax.plot(pd.to_datetime(bars["time"], utc=True), bh, lw=1.2, color="black", alpha=0.6,
        label="buy and hold gold (+263.9%)")
ax.axhline(base["initial_balance"], ls="--", color="grey", lw=0.8)
ax.set_title("CRT variants against buy-and-hold, 2015-2025, 5,000 USD start")
ax.set_ylabel("equity (USD)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("reports/crt_equity.png", dpi=110)
plt.show()
print("saved reports/crt_equity.png")
"""),
    md("""
## Result

Every mechanical variant loses money. The best of them - the conformational
third-candle reading, filtered to the New York killzone - loses 8.4% over
eleven years on 210 trades with a profit factor of 0.72. The unfiltered
version loses 31%, and the coin-flip control on the same entries loses 37%,
which is the important comparison: **the CRT direction is not doing better
than chance.** Taking every setup the other way round loses less than taking
it as written.

The reason is geometric as much as directional. Entering at the open of the
distribution candle with the stop beyond the manipulation extreme puts the
risk wider than the reward in 68% of trades (median 0.64:1), so a 54.6% win
rate is not enough. That is a property of the reading chosen here, not a
verdict on the notes.

What this does not test, and cannot: the discretionary layer - draw on
liquidity, narrative, profiling, orderflow - which the notes say is what makes
CRT work, and which decides which of the thousands of mechanical setups a
trader would actually take. `docs/crt_rules.md` sets out that split rule by
rule.
"""),
]


def main():
    os.makedirs("notebooks", exist_ok=True)
    for name, cells in (("01_data_import", STAGE1), ("02_features_labels", STAGE2), ("03_baseline_model", STAGE3), ("04_backtest", STAGE4), ("05_risk_simulation", STAGE5), ("06_walkforward", STAGE6), ("07_performance_report", STAGE7), ("08_onnx_export", STAGE8), ("09_mql5_parity", STAGE9), ("10_crt_strategy", CRT)):
        with open(f"notebooks/{name}.ipynb", "w", encoding="utf-8") as fh:
            json.dump(notebook(cells), fh, indent=1)
            fh.write("\n")
        print("wrote notebooks/%s.ipynb" % name)


if __name__ == "__main__":
    main()
