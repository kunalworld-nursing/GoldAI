# XAUUSD M15 data sources

GoldAI needs real, legal XAUUSD M15 history. Nothing in this repository
synthesises prices: if the data is not available, the pipeline says so and
stops.

## Primary source used by this project: HistData.com (free)

* URL: https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/2024
* Cost: free, no account, no API key.
* Granularity: 1-minute bars (M1), one zip per calendar year.
* Columns: `YYYYMMDD HHMMSS;open;high;low;close;volume` (semicolon separated, no header).
* `src/data_fetch.py` downloads the years listed in `configs/base.json`,
  and `src/data_loader.py` resamples M1 -> M15.

### Known quirks (documented, not hidden)

1. **Timezone.** Timestamps are Eastern Standard Time with *no* daylight
   saving adjustment, i.e. a fixed UTC-5. The loader adds 5 hours to reach
   UTC (`data.source_tz_offset_hours = 5`).
2. **Volume is zero.** HistData M1 files carry `0` in the volume column.
   GoldAI therefore sets `tick_volume` to the number of M1 bars inside each
   M15 bucket. That is an activity proxy, not exchange volume, and it is
   never reported as real volume.
3. **Bid prices.** HistData quotes are bid-side only. The backtester adds a
   configurable spread instead of assuming mid prices.
4. **Weekend and holiday gaps.** These are real market closures and are
   reported in `reports/data_quality.json`, never forward filled.

### Coverage used here

2015-01-01 to 2025-12-31: 3,844,387 M1 bars in, 256,953 M15 bars out.
See `reports/data_quality.json` for the full quality report, which now also
carries a month-by-month table (`monthly_bars`).

### Known data gap: March-July 2023

The report flags five months whose bars-per-day falls below 85% of the
dataset median: 2023-03 (77%), 2023-04 (83%), 2023-05 (82%), 2023-06 (82%)
and 2023-07 (80%). The missing bars are concentrated in the London/New York
hours (10:00-21:00 UTC), where those months hold roughly 780 bars per hour
against ~1,030 in every other year. HistData's 2023 file is therefore
incomplete in the most liquid session.

This is reported, not repaired: no bar is interpolated. Later stages either
exclude 2023 from the research window or weight it accordingly, and any
walk-forward window that lands inside 2023 has to be read with that in mind.

## Alternatives if HistData is unavailable

| Source | What you get | Notes |
| --- | --- | --- |
| Kaggle datasets (search "XAUUSD") | Community CSVs, M1 to H1 | Free; check each dataset's licence and that it is genuine broker data. `orkadd/xauusd-15m-ohlcv-metals-historical-data` is already M15. |
| Dukascopy tick data | Free tick data, `datafeed.dukascopy.com` | Build M15 from ticks yourself; heavy download. |
| Your broker (MetaTrader 5) | Exact broker feed | Best for parity with live trading. Export bars from MT5 to CSV. This is the recommended source before going live, because spreads, session times and price feed differ per broker. |
| FundedNext / broker tick history | Exact traded feed | Use if the prop firm provides history exports. |

## Legal note

HistData's free data is offered for personal research use; redistribution is
restricted, which is why this repository never commits the raw files
(`data/raw/` is gitignored). Kaggle notebooks download the data at run time
instead of republishing it.

## What this data can and cannot prove

* OHLC bars do not show the path price took inside a candle. When a stop and
  a target sit inside the same M15 candle, the backtester must assume the
  worse outcome (or use tick data). See `docs/limitations.md`.
* Bid-only M1 bars understate spread widening during news, which matters for
  a 0.25% risk-per-trade gold strategy.
