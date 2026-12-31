# Limitations of this system

Written down because a backtest that hides its assumptions is worse than no
backtest. Every item here has already shaped a number in the reports.

## OHLC bars are not ticks

An M15 candle says open, high, low and close. It does not say in which order
the high and the low happened. When a bar touches both the stop and the
target, the backtester assumes the **stop** was hit first. That is the
conservative reading, and it is why some trades in the reports exit at a loss
that a tick-accurate simulation might have closed at the target instead.

Consequences: the number of stops is overstated relative to a tick backtest,
the profit factor is understated, and the maximum drawdown is slightly
pessimistic. The alternative - assuming the target - would flatter the
strategy, which is exactly what this project refuses to do.

## Bid prices and a fixed spread

The HistData feed is bid-only. The backtester adds a constant 0.30 USD spread
and 0.05 USD slippage per side. Real spreads on gold widen around news, roll
over and thin liquidity; a constant spread understates cost in exactly the
moments a stop is most likely to be hit.

Swap is implemented but defaults to zero, because the broker's overnight
schedule is not known here. If the EA is ever run live, set
`backtest.swap_per_lot_per_night` and re-run: a negative swap makes the
long-run picture worse, not better.

## The data has holes

March-July 2023 in the HistData source is thin during London/New York hours
(see `docs/data_sources.md`). Missing bars are reported, never filled. The
practical effect is fewer opportunities in that window, and any walk-forward
fold that lands there inherits the gap.

## 0.25% risk is below the minimum lot at times

On a 5,000 USD account, 0.25% risk is 12.50 USD. The smallest position a
retail gold account can take (0.01 lot = 1 oz) risks 2 USD per 1 USD of ATR,
so once ATR exceeds 6.25 USD the trade does not fit the risk budget and is
skipped. That happened on 20.4% of the out-of-sample bars. The backtester
skips those signals instead of silently taking a bigger risk than specified.

## Prop-firm rules are inputs, not facts

The 4% daily / 8% overall limits, the reset time and the internal stops are
**simulation inputs**. FundedNext's current Stellar Lite terms have to be read
from the firm's own documents; they can change, and the exact daily reset time
and the treatment of floating P/L on the daily limit matter enormously. The
risk manager is written so those values are one config edit away.

## The model has no edge

The measured result of the specified strategy on 2015-2025 XAUUSD M15 data is
a loss: walk-forward return -85.0%, profit factor 0.47, and the prop-firm
internal stop fires five days into the first fold. Nothing in the code is
broken - the specification produces these numbers. A different feature set,
horizon or label rule is a research question, not a bug fix.

## What has not been validated at all

* The MQL5 files have never been compiled; there is no MetaEditor here.
* The MT5 terminal has never run the features, so the terminal parity check
  reports `not_run`.
* No live or demo execution has been attempted, and none should be until a
  positive out-of-sample edge exists.
* The ONNX graph is verified against scikit-learn (4e-8) but has never been
  loaded inside MetaTrader 5.

## Reproducibility

Every report records the data source, the configuration, the git commit and
the exact numbers it used. The random seed is fixed in `configs/base.json`.
Re-running `scripts/*.py` on the same data reproduces every figure in this
repository.
