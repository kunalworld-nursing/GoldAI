# Progress log

## CRT - Candle Range Theory backtest (separate assignment, complete)

Sahil asked for Sham's CRT notes (90-page scanned PDF, OCR'd) to be turned into
a backtest on gold. The rules were extracted and split into mechanical and
discretionary in `docs/crt_rules.md`; the mechanical half was implemented as
eight variants in `src/crt.py` and run through `scripts/run_crt_backtest.py`.

Result: every variant loses. Best is the conformational third-candle reading
filtered to the New York killzone (210 trades, -8.35%, PF 0.72). The flagship
loses 30.96% and is no better than a coin flip on the same entries (-37.06%);
inverting every setup does better (-18.91%). Buy-and-hold gold over the same
period: +263.93%.

The notes never define a stop; the one used here (beyond the manipulation
candle's extreme plus 0.25 ATR) was checked with a 0-1 ATR sensitivity that
moves the result only between -31% and -35%. What the backtest cannot
represent is the discretionary core the notes call essential: draw on
liquidity, narrative, profiling, orderflow.

### Trend filter on top (same assignment, follow-up)

`scripts/run_crt_trend_filter.py` adds a higher-timeframe trend filter to the
two flagship variants: only take the CRT when its direction agrees with the
trend. Three readings tested separately: daily close vs its 200 EMA, prior
week's candle direction, prior day's candle direction. Every variant still
loses; best is prior day + NY killzone at -1.90% over 70 trades, still below
always-HOLD. The filter mostly just trades less: per-trade expectancy stays
negative, and only `prior_day` beats a random subset of the same size. Its
mean R of -0.037 (t = -0.93) is indistinguishable from zero.

### M5 ruleset: sessions, daily bias, H1 structure

`scripts/run_crt_m5_ruleset.py`, on a new M5 set (770,268 bars, verified to
rebuild the M15 spine exactly). London 07:00-10:00 UTC and New York 12:00-15:00
UTC from the notes' EST table. The H1 structure filter is the one piece that
clearly earns its place: -83.03% on 1411 session-only trades becomes -6.09% on
183, better than any random subset of the same size. Adding the prior-day bias
takes it to -1.40% on 92 trades, about 8 a year. Nothing in the table is
statistically distinguishable from zero and the best cell is +0.68%, so the
ruleset as specified does not produce an edge. Retest entries on M5 are
unsizable: 1.28 USD average stops push a third of the trades onto the 0.01-lot
minimum and the account is wiped.

Refined version: displacement bias (previous daily close above the candle
before it's high / below its low, else no trade) plus M15 structure. Displacement
beats the previous-day-direction reading per trade in every pairing, and the
M15 structure reading is weaker than H1 in every pairing. Full refined ruleset:
96 trades, -3.06%, R -0.064. Best cell remains New York only with H1 structure
and prior day at +0.68% on 56 trades, which is noise.

Fixed 1:2.5 risk-reward: better than the mid-range target in four of five
cases. The refined ruleset reaches +0.68% (96 trades) and the H1 version
+0.74% (46 trades), the only positive cells in the whole project, and both are
statistically zero (t 0.1 and 0.2). The realised payoff is 1.3-1.45, not 2.5,
because a third to a half of trades time out before the target, so the real
break-even win rate is about 42%, not 28.6%, and they clear it by a hair. The
New York cell that was the best before goes negative with the 2.5 target.

Removing the candle limit fixes the payoff on the 1:2.5 variants (1.30-1.39 to
1.77-2.14) and drops the break-even win rate to 32-36%. Best cell becomes +4.51%
on 46 trades (H1 + displacement, 1:2.5, t 0.85), refined ruleset +2.92% on 95
trades. The mid-range target gains nothing: payoff 0.42-0.52 needs a 70% win
rate and delivers 63-65%. Still noise, still no edge.

H4 bias instead of daily: worse in every pairing. 255 setups survive (23 a
year against 42 for the daily bias), the best cell is -0.61% on 41 trades, and
the inverted control turns positive on both structure versions, so the
direction it picks is the wrong one. The 4H version is roughly twice as
restrictive and less informative.

Daily range with M5 purge-and-reclaim inside the session: the daily range does
produce trades now (2952 raw, 830 in session), so the earlier zero was purely
the 00:00 UTC entry. But with the H1 structure filter only 8 setups survive
(137 -> 8, 94%), because a same-day reclaim entry fires right after the purge,
when H1 structure still points the other way. Six trades in eleven years with
the inside-range 2.5R test. Not a backtest, an anecdote.

With the structure filter removed the sample becomes testable: 106 trades,
-20.19%, R -0.419 (t -2.66), 4 of 11 years positive, worst year 2018 at -600
USD. Without the inside-range test 137 trades, -17.75%, R -0.279. Without the
bias 618 trades, -67.73%, R -0.359 (t -5.30). Winners average +2.08R and losers
-1.31R, so the realised payoff is 1.54, not 2.5, and 26.4% winners cannot cover
a 39.4% break-even. Measured negative edge, not noise.

Structure timeframe comparison on that entry: none 106 trades, M15 7 setups (3
trades), H1 8 setups (6 trades). M15 is the most restrictive because its
45-minute window almost always contains the purge bar, and the purge is what
creates the structure that blocks the trade. The conflict is structural, not a
timeframe choice; fixing it needs a rule change (read structure as of the
session open, or exclude the purge candle).

## Stage 10 - documentation and final validation (complete)

* `docs/limitations.md` - OHLC resolution, bid-only prices, constant spread,
  the 2023 data gap, the minimum-lot problem, prop-firm rules as inputs, the
  absent edge, and the list of things never validated.
* `README.md` - status, layout, how to run on Kaggle or locally, and the
  headline result stated up front instead of buried.
* Final test run: 66 tests passing. Final push records the commit for every
  artefact in the repository.

## Stage 9 - MQL5 integration and parity (complete, MQL5 side uncompiled)

Built:
* `src/mql5_reference.py` - the six features re-implemented MQL5-style (arrays,
  forward loop, SMA-seeded EMA, Wilder ATR, Wilder RSI, completed bars only).
* `mql5/GoldAI_Features.mqh` - the same logic in MQL5.
* `mql5/GoldAI_ParityDump.mq5` - dumps the last N completed bars' features to CSV.
* `mql5/GoldAI_OnnxEA.mq5` - ONNX inference and order skeleton, trading
  disabled by default, with the model contract in the header comment.
* `scripts/check_mql5_parity.py` -> `reports/mql5_parity.json`.
* `docs/mql5_parity.md` - the protocol, the indexing convention, and the four
  usual causes of a mismatch.
* `tests/test_mql5_reference.py` - 6 tests.

Result: the two Python implementations agree **exactly** on all 256,953 bars
(max absolute difference 0.0). The terminal check reports `not_run`: the MQL5
files have never been compiled and no MT5 dump exists. Nothing in this project
claims the EA compiles or that a Python backtest validates MQL5 execution.

## Stage 8 - ONNX export and verification (complete)

Built:
* `src/onnx_export.py` - export with ZipMap off so probabilities are a plain
  `[N,3]` tensor, graph inspection that reads the real input/output names,
  dtypes and shapes, onnxruntime parity against scikit-learn, a metadata JSON
  model card, and MQL5 test vectors.
* `scripts/export_onnx.py` -> `models/goldai_xauusd_m15.onnx`,
  `..._metadata.json`, `..._test_vectors.json`.
* `tests/test_onnx_export.py` - 6 tests.

Result: input `features` float32 `[?,6]`, outputs `label` int64 `[?]` and
`probabilities` float32 `[?,3]`, class order SELL, HOLD, BUY. Parity against
scikit-learn on 500 real rows: maximum absolute difference 4e-8. The `[1,6]`
single-row call returns `[1,3]`.

## Stage 7 - performance report (complete)

Built:
* `src/report.py` - `metrics.json`, `report.md`, equity/daily/monthly/trades
  CSVs and three charts from any equity curve and trade list; account summary,
  Sharpe, Sortino, Calmar, trade statistics, long/short split, costs, exit
  reasons, embedded risk summary.
* `scripts/make_report.py`, `tests/test_report.py` (5 tests),
  `notebooks/07_performance_report.ipynb`.

Result on the walk-forward run: -85.0% return, -85.4% max drawdown, Sharpe
-5.78, Sortino -2.32, Calmar -1.00, 2,052 trades, win rate 28.8%, profit
factor 0.47, expectancy -2.07 USD, average holding time 2.45 hours, costs
1,428.20 USD (commission 270.20), long -1,823.28 / short -2,428.02, 4 positive
months out of 80.

## Stage 6 - walk-forward and out-of-sample (complete)

Built:
* `scripts/run_walkforward.py` - six expanding-window folds from 2019 to 2025,
  purge of three bars at each boundary, equity compounding fold to fold, the
  prop-firm risk rules run over the concatenated curve.
* `reports/stage6_walkforward.json` (+ trades and equity CSVs).
* `notebooks/06_walkforward.ipynb`.

Result (every signal traded, no confidence filter):

| fold | test window | trades | return | win rate | profit factor | balance |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2019-05-08 .. 2020-06-09 | 1,319 | -69.6% | 0.290 | 0.46 | 1,521.34 |
| 2 | 2020-06-09 .. 2021-07-13 | 417 | -29.5% | 0.297 | 0.54 | 1,072.13 |
| 3 | 2021-07-13 .. 2022-08-12 | 209 | -23.0% | 0.244 | 0.39 | 825.25 |
| 4 | 2022-08-12 .. 2023-10-27 | 97 | -10.6% | 0.268 | 0.43 | 737.93 |
| 5 | 2023-10-27 .. 2024-11-27 | 10 | +1.5% | 0.700 | 2.65 | 748.65 |
| 6 | 2024-11-27 .. 2025-12-31 | 0 | 0.0% | - | - | 748.65 |

Compounded: 5,000 -> 748.65 (-85.0%) on 2,052 trades, win rate 28.8%,
profit factor 0.47, max drawdown 85.4%, expectancy -2.07 USD per trade,
average -0.37 R. Under the risk rules the internal overall stop fires on
2019-05-13, five days into the first fold.

Five of six folds lose. This is not one bad period and not the cost model:
the signal is consistently wrong out of sample across six and a half years.

## Stage 5 - FundedNext risk simulation (complete)

Built:
* `src/risk_manager.py` - configurable trading-day reset (hour + IANA
  timezone), daily and overall loss locks measured on equity so floating P/L
  counts, internal stops tighter than the firm's, a breach log with time,
  equity and threshold, and `simulate_risk()` which stops the curve at the
  lock the way a real account would.
* `configs/base.json` risk block: 5,000 USD, 4% daily, 8% overall, 1% and 4%
  internal stops, reset 00:00 UTC. These are simulation inputs, not a claim
  about FundedNext's current terms.
* `scripts/run_risk_simulation.py` -> `reports/stage5_risk.json`.
* `tests/test_risk_manager.py` - 8 tests.
* `notebooks/05_risk_simulation.ipynb`.

Result on the stage-4 out-of-sample equity curve:
* internal daily stop: 2024-05-17, then again 2024-05-22 12:30 UTC (equity 4,821.27)
* internal overall stop (4%): 2024-05-22 19:15 UTC, equity 4,797.55
* worst daily loss 1.82%, worst overall drawdown 4.05%, 2 breaches
* the firm's 8% line is never reached because the 4% internal line stops first
* same trades with no rules at all: 2,189.67 (-56.2%), worst daily 2.18%

So the strategy would be shut down within five trading days of the
out-of-sample block starting. The risk rules bound the loss; they cannot turn
a negative expectancy positive.

## Stage 4 - backtesting engine (complete)

Built:
* `src/backtester.py` - event-driven M15 loop: next-bar execution on completed
  candles, bid/ask spread, per-side slippage, per-lot commission, optional
  swap (defaults to zero and says so), 0.25% risk sizing with lot rounding,
  one position, SL 2 ATR / TP 3 ATR, conservative same-candle resolution
  (stop assumed first), gap fills at the open, session and spread filters,
  mark-to-market equity, end-of-data close.
* `src/metrics.py` - net profit, return, win rate, profit factor, Sharpe,
  Sortino, max drawdown, expectancy, R multiples, per-direction split,
  consecutive losses, cost totals.
* `scripts/run_backtest.py` -> `reports/stage4_*` (json, trades, equity).
* `tests/test_backtester.py` - 13 tests.
* `notebooks/04_backtest.ipynb`.

Result on the untouched out-of-sample block (2024-05-15 to 2025-12-31, 38,529 bars):
* at the specified 0.60 threshold: **0 trades** (the model never clears it)
* trading every signal: 1,451 trades, 2,189.67 final balance (-56.2%), win rate
  31.6%, profit factor 0.61, expectancy -1.94 USD/trade, average -0.23 R,
  max drawdown 56.5%, 18 consecutive losses at worst
* gross PnL is **-2,685.86 before commission**, so the direction is wrong, not
  just the costs; shorts lost 2,008 in a market that rallied from ~2,400 to ~4,300
* 6,105 signals could not be sized: on a 5,000 USD account, 0.25% risk is
  12.50 USD and the 0.01-lot minimum risks 2 USD per 1 USD of ATR, so once ATR
  is above 6.25 USD the trade does not fit the risk budget (20.4% of bars)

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

## Market structure engine (new module)

`src/market_structure.py` built to Sahil's spec: swings (left/right 3, completed
candles only), HH/HL/LH/LL classification, close-confirmed BOS, CHoCH as a
warning that needs a confirmed swing and close to change the trend,
per-timeframe structure for H4/H1/M15/M5, weighted alignment, market conditions,
trade permission. 11 tests cover the swing confirmation delay, no repainting, no
look-ahead, the HH/HL/LH/LL counts, BOS needing a close, CHoCH warning before
the flip, the higher timeframe winning over lower ones, and the feature schema.

Integrated two ways, both reported honestly: as the CRT structure filter it
gives 42 trades (-4.67%) on H1 and 13 (+0.56%) on M15, far less restrictive than
the three-candle rule but still not an edge; as model v2 features it changes
nothing measurable (test balanced accuracy 0.3600 to 0.3636, folds identical,
still no trades at the 0.60 threshold, feature-label correlations within
+/-0.014). The v1 ONNX model was not touched. MQL5 side not written or compiled.

## Structure engine on the H4-range ruleset

Ran the engine as the filter on the cell that produced +4.51%. Engine H1: 246
trades, -6.80%, R -0.051, t -0.48, inverted -28.05%. Engine final bias with the
daily bias kept: 295 trades, +2.40%, R +0.023, t 0.24, 8 of 11 years positive,
inverted -26.26%. Engine final bias alone (daily bias dropped): 734 trades,
-30.05%. Engine gate variant: 99 trades, -6.34%.

Reading: the engine does not beat the three-candle reading on return, but its
larger samples say the true edge is about zero, so the +4.51% cell was a
46-trade artefact. The engine's direction carries more signal than the
three-candle one (inverting costs 28% against 8.5%). The engine's own gate adds
nothing, and the daily displacement bias cannot be replaced by the engine's
multi-timeframe bias.

## M5 break entries (BOS/CHoCH)

New entry tried: M5 BOS or CHoCH in the direction of the break, H1 engine
structure and daily displacement bias as filters, stop 0.25 ATR beyond the
broken swing, 2.5R target, no limit. Every variant wipes the account (-99% on
497 to 775 trades, t -6 to -16), and so does every inversion. Cause: the stop is
a median of 0.53-0.65 USD on M5 while the round-trip cost is 0.74-2.22 USD, i.e.
0.57-0.70R of cost before the market moves, so break-even needs a 47% win rate
against a realised 24-29%. Far worse than the reclaim entry. Sample is more than
big enough to judge.

## Daily purge+reclaim, M5 entry in session

CRT read on completed daily candles, entry on M5 the next day inside London or
New York, stop 0.25 daily ATR beyond the purge extreme, 2.5R, no limit.
Best cell is the plain version: 379 trades, +14.92%, PF 1.12, R +0.078, t 1.13,
7 of 11 years positive, inverted -28.47%. H1 engine filter: 185 trades, +10.32%,
R +0.110, 8/11 years. Bias hurts; both together flat. First ruleset in the
project with a positive return, but t 1.13 is not significant. Sample blockers:
614 setups skipped because a position was open, 188 for the 0.01-lot minimum.
Average hold 84-96 hours, so it is a swing rule.

## Independent-setup measurement on the daily reclaim rule

Scored all 1,181 setups on their own with no overlap limit: mean R -0.0214,
t -0.35, win 28.7%, payoff 2.42. The +14.92% account curve does NOT survive:
it came from the 379 setups the one-position rule allowed, and that selection
was luck. Filtered versions: H1 +0.039R (t 0.33), daily bias +0.132R (t 1.08),
both +0.117R (t 0.63), all inside noise. Average hold 129-207 hours.
