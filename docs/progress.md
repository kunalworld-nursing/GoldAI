# Progress log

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
