# GoldAI - XAUUSD M15 machine-learning research system

A reproducible, free research stack for an AI/ML-driven XAUUSD M15 strategy:
data import and validation, indicators and features, labels, a supervised
classifier, a realistic backtester with prop-firm risk rules, walk-forward
validation, reporting, ONNX export and an MQL5 parity path.

**Status:** built in stages. See `docs/progress.md` for what is done and what
is pending. No stage is marked complete without its tests passing and its
outputs saved.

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
| 4 | Backtesting engine | pending |
| 5 | Costs and prop-firm risk controls | pending |
| 6 | Walk-forward and out-of-sample tests | pending |
| 7 | Performance reports and charts | pending |
| 8 | ONNX export and verification | pending |
| 9 | MQL5 integration and parity tests | pending |
| 10 | Documentation and final validation | pending |
