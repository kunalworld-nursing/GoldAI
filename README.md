# GoldAI - XAUUSD M15 machine-learning research system

A reproducible, free research stack for an AI/ML-driven XAUUSD M15 strategy:
data import and validation, indicators and features, labels, a supervised
classifier, a realistic backtester with prop-firm risk rules, walk-forward
validation, reporting, ONNX export and an MQL5 parity path.

**Status:** all ten stages are built and documented. See `docs/progress.md`
for the numbers each stage produced and `docs/limitations.md` for what the
system cannot tell you.

**Headline result:** on 2015-2025 XAUUSD M15 data the specified strategy has
no measurable edge. Walk-forward, six folds: 5,000 USD becomes 748.65, an 85%
loss, and the prop-firm internal stop fires five days into the first fold.
The engineering is done; the strategy is not profitable, and this repository
says so instead of tuning until it looks otherwise.

> This is research software. It does not trade, it is not connected to any
> broker, and it makes no claim of profitability. Every number it prints comes
> from a real run on real data, and every run records the data source, the
> configuration and the git commit used.

## Quick start (Kaggle notebook, no local PC needed)

1. Open `notebooks/01_data_import.ipynb` in Kaggle (File -> Import Notebook),
   or open the live copy:
   https://www.kaggle.com/code/ksahil07/goldai-stage-1-xauusd-m15-data-import
2. Turn **Internet on** in the notebook settings (needed to download data).
3. Run all cells. The notebook downloads free XAUUSD M1 history, validates
   it, resamples to M15 and prints the data-quality report.

## Quick start (any machine with Python)

```bash
git clone <this repo> && cd GoldAI
pip install -r requirements.txt
python -m pytest tests -q                      # unit tests
python scripts/build_dataset.py                # download-free build from data/raw
```

## Layout

```
GoldAI/
  configs/      JSON run configurations (reproducibility)
  data/         raw/ and processed/ - gitignored, rebuilt from source
  docs/         data sources, limitations, progress log
  notebooks/    Kaggle-ready notebooks, one per stage
  src/          data_loader.py, data_fetch.py, config.py, ... (later stages)
  scripts/      command-line entry points
  tests/        pytest suite
  reports/      generated quality reports, metrics, charts
  models/       exported models (ONNX + metadata)
  dashboard/    browser dashboard (stage 7)
  mql5/         MQL5 EA and parity fixtures (stage 9)
```

## Beyond the ML baseline: CRT

`docs/crt_rules.md` and `src/crt.py` implement the mechanical half of Sham's
Candle Range Theory notes and backtest eight variants of it on the same data
and costs. Every variant loses; the notebook is `notebooks/10_crt_strategy.ipynb`.
`scripts/run_crt_trend_filter.py` adds a higher-timeframe trend filter (daily
200-EMA, prior week, prior day) on top of the two flagship variants: the loss
shrinks to -1.90% in the best case, which is still below doing nothing.
`scripts/run_crt_m5_ruleset.py` runs the M5 ruleset (London and New York
sessions, daily bias, H1 structure) on a 770,268-bar M5 set built from the same
M1 files: the best combination is +0.68% over eleven years on 56 trades, which
is noise, and the retest entry blows the account up on position sizing. The
refined version (displacement bias plus M15 structure) is in the same script:
96 trades, -3.06%.

## Market structure engine

`src/market_structure.py` is a standalone engine: confirmed swings, HH/HL/LH/LL,
close-confirmed BOS, CHoCH with confirmation, H4/H1/M15/M5 classification, a
weighted bias, market conditions and a trade permission. It is tested for
causality (no repainting, no look-ahead) and can be used as a filter or a
feature source. As a CRT filter and as a model v2 feature set it adds no
measurable edge; see `docs/crt_rules.md`. On the H4-range ruleset its larger
samples (246 and 295 trades) say the edge is about zero, which is a more
reliable answer than the 46-trade cell that looked positive.

## M5 break entries

`src/breakout.py` and `scripts/run_breakout_backtest.py` test the BOS/CHoCH entry
with no CRT range: it wipes the account in every variant, because a 0.25 ATR
stop on M5 is smaller than the round-trip cost.

## Daily purge and reclaim

`scripts/run_breakout_backtest.py --stage run_daily` reads the CRT setup on
completed daily candles and enters on M5 the next day: 379 trades, +14.92% over
eleven years, profit factor 1.12, inverted -28.47%. Not statistically
significant (t 1.13), and the independent-setup measurement on all 1,181 setups
shows it is flat (R -0.021, t -0.35): the account result came from the overlap
rule's selection, not from an edge.

## Data

Free, legal XAUUSD M1 history comes from HistData.com and is resampled to
M15. Details, quirks (fixed UTC-5 timestamps, zero volume, bid-only quotes)
and alternatives are in `docs/data_sources.md`.

## Staged plan

| Stage | Scope | Status |
| --- | --- | --- |
| 1 | Kaggle notebook, data import and validation | done |
| 2 | Indicators, features, labels | done |
| 3 | Baseline ML model | done (no measurable edge - see docs/progress.md) |
| 4 | Backtesting engine | done |
| 5 | Costs and prop-firm risk controls | done |
| 6 | Walk-forward and out-of-sample tests | done |
| 7 | Performance reports and charts | done |
| 8 | ONNX export and verification | done |
| 9 | MQL5 integration and parity tests | done (MQL5 side uncompiled - see docs/mql5_parity.md) |
| 10 | Documentation and final validation | done |
