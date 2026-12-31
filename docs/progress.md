# Progress log

## Stage 3 - baseline model (code and numbers done, notebook pending)

Built:
* `src/model.py` - chronological 70/15/15 split with a purge gap of at least
  the label horizon at each boundary, StandardScaler + balanced multinomial
  logistic regression, sigmoid calibration on the validation block, per-class
  metrics, a threshold view, a majority baseline and a momentum baseline, and
  expanding-window walk-forward validation.
* `scripts/train_baseline.py` - writes `reports/stage3_baseline.json`.
* `tests/test_model.py` - 7 tests, including one that corrupts the test block
  and proves the fitted coefficients do not move (the test set is never
  fitted on) and one that checks every walk-forward fold is ordered and
  disjoint.

Result on real data (256,901 rows, purge 3, threshold 0.60):

| block | rows | accuracy | balanced acc | macro F1 | log loss | acted | acted acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | 38,535 | 0.3397 | 0.3554 | 0.3230 | 1.0982 | 0.00% | - |
| test | 38,529 | 0.4279 | 0.3600 | 0.3570 | 1.0837 | 0.01% | 0.50 |

Baselines on the test block: always-HOLD accuracy 0.5888 (balanced accuracy
0.3333); momentum rule accuracy 0.3776 (balanced accuracy 0.3484).
Walk-forward balanced accuracy across 5 folds: 0.3616, 0.3748, 0.3594,
0.3586, 0.3579.

**Honest reading: there is no measurable edge yet.** Balanced accuracy is
0.36 against 0.33 for chance, log loss is essentially the uniform value
(1.0986), and at a 0.60 confidence threshold the model selects almost
nothing. After sigmoid calibration the model collapses towards always-HOLD:
test accuracy 0.5888 equals the majority baseline and balanced accuracy falls
to 0.3333. These six features, at M15 with a 3-bar horizon, do not separate
the three classes. That is a finding, not a failure to be papered over: the
backtester in stage 4 will price it, and any later improvement has to beat
these numbers out of sample.

Tests: 28 passed (`python -m pytest tests -q`).

## Stage 2 - indicators, features and labels (complete)

Built:
* `src/indicators.py` - SMA-seeded EMA, Wilder ATR and Wilder RSI, written to
  match MQL5 (`iMA MODE_EMA`, `iATR`, `iRSI`) rather than pandas' `ewm`.
* `src/features.py` - the six features in the specified order: ret1, ret3,
  ema_gap, rsi_centered, atr_pct, body_atr; plus `drop_warmup` (counts what it
  drops) and `feature_matrix` (dense float64, the ONNX input shape).
* `src/labeling.py` - movement_atr labels with configurable horizon and ATR
  threshold; unlabelled tail dropped, never filled.
* `tests/test_indicators_features_labels.py` - 11 tests, including a
  look-ahead test that rebuilds the features on a truncated history and
  requires byte-identical values for the overlapping rows.
* `notebooks/02_features_labels.ipynb` - Kaggle notebook for this stage.

Result on real data (256,953 M15 bars):
* 256,901 usable rows; 49 warm-up bars and 3 unlabelled tail bars dropped.
* Class mix: SELL 50,248 (19.6%), HOLD 154,026 (60.0%), BUY 52,627 (20.5%).
* MQL5-style EMA vs pandas `ewm` EMA: max difference 0.14 USD at bar 19,
  0.0023 USD after bar 60 - small on gold, but it is exactly the kind of
  drift that breaks Python/MQL5 parity, so the seeded version is used.

Tests: 21 passed (`python -m pytest tests -q`).

## Stage 1 - data import and validation (complete)

Built:
* `src/config.py` - JSON configuration with defaults, merge and save.
* `src/data_loader.py` - HistData and generic CSV readers, OHLC validation,
  duplicate and gap detection, UTC conversion, M1 -> M15 resampling,
  strict loader for downstream stages, look-ahead guard.
* `src/data_fetch.py` - free HistData.com downloader (no key, no account).
* `scripts/build_dataset.py` - command-line build.
* `tests/test_data_loader.py` - 10 unit tests, all passing.
* `notebooks/01_data_import.ipynb` - Kaggle notebook running the same steps.

Result on real data (HistData XAUUSD M1, 2015-2025):
* 3,844,387 M1 bars read, 420 duplicates removed, 0 invalid OHLC bars.
* 256,953 M15 bars written, 2015-01-01T23:00Z to 2025-12-31T21:45Z.
* 128,675 missing bars, all explained as weekend/holiday (581 gaps) or
  session breaks (2,817 gaps); 13 intraday holes.
* Price range 1046.38 - 4549.72.
* Coverage check: 5 months below 85% of the median bars-per-day, all inside
  March-July 2023 (see `docs/data_sources.md`).

Kaggle run: notebook `notebooks/01_data_import.ipynb` imported into
https://www.kaggle.com/code/ksahil07/goldai-stage-1-xauusd-m15-data-import and executed with
"Save & Run All (Commit)": 122.9 s, successful, 64 output files, identical
numbers to the local run (3,844,807 rows read, 256,953 M15 bars).

Tests: 10 passed (`python -m pytest tests -q`).
