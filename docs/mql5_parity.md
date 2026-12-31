# Python / MQL5 parity

The strategy has to produce the same numbers in two places: Python (research)
and MQL5 (execution). This document says exactly what is checked, what is
not, and how to close the gap.

## What exists

| piece | file | status |
| --- | --- | --- |
| vectorised Python features | `src/features.py`, `src/indicators.py` | tested, used by every backtest |
| MQL5-shaped Python features | `src/mql5_reference.py` | tested against the vectorised version |
| MQL5 feature include | `mql5/GoldAI_Features.mqh` | **written, not compiled** |
| MQL5 dump script | `mql5/GoldAI_ParityDump.mq5` | **written, not compiled** |
| ONNX EA skeleton | `mql5/GoldAI_OnnxEA.mq5` | **written, not compiled** |
| parity checker | `scripts/check_mql5_parity.py` | runs, reference check passes |

## What is verified today

1. `src/mql5_reference.py` recomputes all six features with plain arrays and a
   forward loop, the way an MQL5 indicator does: SMA-seeded EMA, Wilder ATR,
   Wilder RSI, oldest-to-newest processing. On the full 2015-2025 dataset
   (256,953 bars) it agrees with the vectorised implementation **exactly**
   (max absolute difference 0.0). That is a real check of the Python side.
2. The ONNX model is verified against scikit-learn: 500 real feature rows,
   maximum absolute difference 4e-8, well inside the 1e-5 tolerance
   (`models/goldai_xauusd_m15_metadata.json`).

## What is NOT verified

* **The MQL5 code has never been compiled.** No MetaEditor was available in
  this environment. Nothing in this repository claims otherwise.
* **The MT5 terminal has never run the features.** There is no MT5 dump in
  this repo, so `reports/mql5_parity.json` reports `mql5_terminal: not_run`.
* **A Python backtest does not validate MQL5 execution.** Order fills, spread
  behaviour, slippage, swap, stop level enforcement and broker-side session
  times all differ between the two worlds. The backtest is a research filter,
  not a simulation of the broker.

## How to close the gap

1. Compile `mql5/GoldAI_Features.mqh` and `mql5/GoldAI_ParityDump.mq5` in
   MetaEditor (F7). Fix whatever the compiler objects to - the file was
   written without a compiler to check it.
2. Open an XAUUSD M15 chart on the same broker account the EA would trade, and
   run `GoldAI_ParityDump` with `InpBars = 500`. It writes `goldai_features.csv`
   into the terminal's `MQL5/Files` folder.
3. Run:

   ```bash
   python scripts/check_mql5_parity.py --mql5-dump /path/to/goldai_features.csv
   ```

   The checker matches rows on the timestamp, compares each feature and writes
   `reports/mql5_parity.json`. Tolerance is 1e-6, because MT5 prints ten
   decimals and the broker feed differs slightly from HistData's.
4. Investigate any feature that fails. The usual causes, in order of
   likelihood: a different bar timezone on the chart, a broker with different
   session hours, the ATR seed period, and the forming-bar offset.

## Indexing convention

MQL5 counts bars from the present backwards: index 0 is the forming bar, index
1 is the newest completed bar. The Python side stores bars oldest first and
uses the row at position *i* for a decision made on bar *i*. The mapping used
everywhere in this project is:

```
MQL5 bar shift = 1   <->   newest completed bar   <->   Python row -1
MQL5 bar shift = k   <->   Python row -k
```

No decision anywhere in the project reads the forming bar. In the backtester a
signal from bar *i* is filled at the open of bar *i+1*, which is the same
"one bar late" discipline MT5 gives you for free when you act on a new bar.
