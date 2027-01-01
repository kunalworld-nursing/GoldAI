# CRT - rules extracted from the notes, and what could be tested

Source: "CRT - Sham CPI Notes" (ShamSpeculator / Torio Trades), 90 pages, read
from an OCR of the scan. Rules are listed in the notes' own terms, then split
into what a program can see on an OHLC chart and what needs a human.

## The rules, numbered

**The candle range itself (chapter 21)**

1. A CRT is three candles: the first candle is the ranging candle, the second
   is the manipulation candle, the third is the distribution candle.
2. The first candle's whole high-to-low is the range framework. It "doesn't
   imply consolidation".
3. The second candle manipulates the first candle's range, "often forming a
   turtle soup".
4. If the second candle closes **inside** the range, the likelihood of a
   reversal towards the opposite end increases, "giving strong conviction".
5. If the second candle closes **outside** the range, "the probability of
   reversal drops. While the range remains intact, caution is required".
6. The third candle handles the distribution. First target = 50% of the range,
   second target = the opposing end of the range.
7. Two ways to trade it: the 2nd candle through an **orderblock entry** (after
   the purge and a displacement in the opposite direction), or the 3rd candle
   through a **kiss of death entry** (the last turtle soup entry before price
   reaches the opposing draw).
8. Three-candle CRT is "the best and most reliable" type. "Inside CRT" (one
   candle as the range, several for manipulation) is the other type.
9. CRT "should never be used purely as a pattern" and must sit inside a
   logical ICT framework.
10. Conformational CRT: "only trade the 3rd candle", trade after confirmation,
    ignore the 1st and 2nd candles; the notes say a beginner focusing only on
    this will see accuracy "skyrocket".
11. Advanced CRT: trade before confirmation, on both the 2nd and 3rd candle,
    and it "requires more skill and intuition".

**Where a CRT is worth taking (chapters 2, 3, 18, 21)**

12. CRT is found at range highs and lows, at rejection of highs and lows, at
    higher-timeframe key levels, at major turtle soups or purges, at the
    manipulation phase, and at key times.
13. Key levels: orderblocks, fair value gaps, breaker blocks, rejection blocks,
    highs, lows and swing points. Previous day and previous week high/low are
    named explicitly as high-probability turtle soup locations.
14. Draw on liquidity (directional bias) comes first: "the most important
    aspect of your analysis". Without it "you're simply pattern trading".
15. Market profiling (range, manipulation, expansion, retracement, reversal)
    and orderflow (bullish = rejecting lows and breaking highs) filter which
    CRTs are valid.
16. Timeframe alignment for intraday: Daily/4H for the draw, key levels and
    CRT; 1H for orderflow; 15M for entries.

**Time (chapters 17, 21)**

17. "Time > Price. Priority will always be time and then price."
18. CRT should be *formed* at key times and *purged* at key times: the notes
    list purges at 1, 3, 6, 8, 9 and 11 AM EST.
19. Forex killzones (EST): Asian 20:00-00:00, London open 02:00-05:00, London
    lunch 05:00-07:00, New York open 07:00-10:00, London close 10:00-12:00.
20. Weekly, monthly and quarterly time filters (weekly profiles, AMD, power of
    three, seasonal tendencies, quarterly shifts) decide which days and weeks
    matter.

**Risk (chapter 19 and the simple plan)**

21. The "Simple ICT + CRT Trading Plan" ends with "Use 0.5% risk per trade".

## What is mechanical, and what is not

| # | Rule | Testable? | Why |
| --- | --- | --- | --- |
| 1-3 | three candles, range, purge | **yes** | pure OHLC |
| 4-5 | close inside vs outside the range | **yes** | a close comparison |
| 6 | targets: 50% of the range, then the opposing end | **yes** | arithmetic on the range |
| 8 | 3-candle CRT vs inside CRT | **yes** | structure of the candles |
| 10 | conformational: trade the 3rd candle | **yes** | a fixed entry rule |
| 12 | CRT at range extremes / at a purge | partly | "range" needs defining; the purge is testable |
| 13 | prior day / prior week high and low | **yes** | arithmetic |
| 17-19 | purge at key times, killzones | **yes** | clock arithmetic, with a timezone assumption |
| 21 | 0.5% risk per trade | **yes** | arithmetic |
| 7 | orderblock entry, kiss of death | partly | "orderblock" and "last turtle soup" are not defined precisely enough to code without inventing them |
| 9, 14 | draw on liquidity, narrative, bias | **no** | a judgement about where price "wants" to go |
| 15 | market profiling, orderflow | **no** | requires reading structure the notes do not formalise |
| 16 | timeframe alignment | partly | the timeframes are named, but "which 1H orderflow" is judgement |
| 20 | weekly/monthly/quarterly filters | **no** | discretionary narrative, not a formula |

**So roughly half of the framework is codable, and the half that the notes say
matters most - draw on liquidity, narrative, profiling - is not.** The backtest
below is therefore a test of the mechanical shell, not of the strategy as a
human would trade it.

## Defaults chosen for the mechanical version, and why

The notes define the range, the purge, the targets and the entry timing, but
they never define a stop loss. Everything below is a stated assumption.

| Decision | Default | Why |
| --- | --- | --- |
| Range | the previous completed daily candle (variant: 4H) | chapter 21's timeframe alignment uses Daily/4H for the CRT |
| Purge | a wick beyond the range high or low | rules 3 and 12 |
| Reclaim | close back inside the range | rule 4 |
| Entry (flagship) | open of the first bar of the next candle | rule 10, conformational CRT: trade the 3rd candle |
| Entry (retest variant) | a return to the range boundary during the 3rd candle | rule 7's "kiss of death" reading |
| Entry (2nd-candle variant) | the bar after the reclaim close | rule 7's advanced reading |
| Stop | beyond the manipulation candle's extreme, plus 0.25 ATR | the notes give no stop; a turtle-soup stop sits beyond the sweep. Sensitivity 0-1 ATR is in the report |
| Target | 50% of the range (variant: the opposing end) | rule 6 |
| Time in trade | at most one candle (96 M15 bars) | the distribution happens in the 3rd candle |
| Risk | 0.5% per trade | rule 21 |
| Costs | 0.30 spread, 0.05 slippage, 3.50/lot/side | same as the ML rig |
| Timezone | daily candles on UTC midnight; EST key times mapped to UTC | the notes use EST; the data is UTC |

## What the backtest does not represent

* The discretionary filter: which CRTs a trader would actually take, based on
  draw on liquidity, narrative, profiling and orderflow. This is the notes'
  core claim and it is entirely absent.
* Orderblock and kiss-of-death entries as the notes define them (a defined
  orderblock requires displacement, which the notes do not formalise).
* Multi-timeframe confluence beyond the two ranges tested.
* Weekly, monthly and quarterly time filters.
* Partial exits, scaling, break-even moves and trade management: the notes
  describe targets but not management, so each trade runs to one target or the
  stop.
* News avoidance, spread widening around releases, and broker-side execution
  differences.
