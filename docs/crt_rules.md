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

## Higher-timeframe trend filter (added later, tested separately)

The notes say a CRT is strongest when it agrees with the higher-timeframe bias,
and name the previous day's and previous week's extremes as the levels that
matter (rules 3, 4 and 12). They never say how to measure the bias, so three
plain readings were tested separately, never blended:

| Filter | Definition (strictly causal: only completed candles) |
| --- | --- |
| `ema200_daily` | daily close above/below the 200-period EMA of daily closes, as of the last completed day; unknown for the first 199 days |
| `prior_week` | last completed weekly candle bullish (close > open), weeks starting Monday UTC |
| `prior_day` | last completed daily candle bullish (close > open) |

A CRT is only taken when its direction agrees with the trend; an unknown trend
counts as disagreement, which costs the EMA reading its first 199 days. Every
other setting is identical to the unfiltered run, and the unfiltered runs
reproduce `reports/crt_backtest.json` exactly (698 trades / -30.96% and 210
trades / -8.35%).

Result (`reports/crt_trend_filter.json`):

| Variant | Trades | Return | Win% | PF | Max DD | R/trade |
| --- | --- | --- | --- | --- | --- | --- |
| daily 3rd, no filter | 698 | -30.96% | 54.6 | 0.72 | -32.19% | -0.104 |
| + ema200_daily | 324 | -23.30% | 53.4 | 0.57 | -24.53% | -0.162 |
| + prior_week | 359 | -12.48% | 56.3 | 0.79 | -17.77% | -0.072 |
| + prior_day | 268 | -4.94% | 63.8 | 0.85 | -6.48% | -0.037 |
| NY killzone, no filter | 210 | -8.35% | 59.5 | 0.72 | -8.62% | -0.082 |
| + ema200_daily | 92 | -6.85% | 57.6 | 0.49 | -8.01% | -0.154 |
| + prior_week | 109 | -3.87% | 59.6 | 0.77 | -4.27% | -0.071 |
| + prior_day | 70 | -1.90% | 65.7 | 0.71 | -3.02% | -0.054 |

Every filtered variant still loses money. The filter's only real effect is to
remove trades: per-trade expectancy stays negative everywhere, so cutting the
trade count cuts the loss arithmetically. Three checks decide whether anything
more is happening:

* **Excluded trades.** Under `prior_day` the 456 rejected trades earn -0.142R
  against -0.037R for the 268 kept ones, so that reading does separate better
  from worse setups. Under `ema200_daily` it is the reverse: the 412 rejected
  trades (-0.073R) beat the 324 kept ones (-0.162R), so the EMA reading removes
  the better half.
* **Random subset.** Cutting the base trades down to the same trade count at
  random returns -14.51% on average (5th-95th percentile -22.54% to -6.56%) for
  the 268-trade case. `prior_day`'s -4.94% beats that whole range, so its gain
  is not just fewer trades; `ema200_daily`'s -23.30% is worse than random
  trimming.
* **Significance.** Mean R per trade for `prior_day` is -0.037 with a standard
  error of 0.040 (t = -0.93): indistinguishable from zero. The unfiltered
  variant's -0.104 (t = -3.18) and `ema200_daily`'s -0.162 (t = -3.88) are
  both significantly negative. So the daily-direction filter removes a real
  negative edge and leaves about zero, before costs eat the rest.

Inverted and coin-flip controls on the same filtered entries stay negative but
usually smaller than the filtered variant itself (for example `prior_week`:
filtered -12.48%, inverted -8.09%, coin flip -17.79%), which is the same
message as before: the entry direction carries no usable edge.


## M5 ruleset: London and New York sessions, daily bias, H1 structure

Sahil's ruleset, added as its own layer: take trades in the London and New York
sessions only, enter on the 5-minute timeframe, take bias from the daily
timeframe, and require hourly structure to agree. Everything else is unchanged
(same costs, 0.5% risk, stop beyond the purge, mid-range target, one candle to
distribute).

**Sessions.** The notes' EST table gives London Open 02:00-05:00 EST and New
York Open 07:00-10:00 EST. The feed is fixed UTC-5 and carries no DST, so those
are **07:00-10:00 UTC** and **12:00-15:00 UTC**. Two readings are tested and
kept separate: the entry bar inside the window, and the purge bar inside it.

**H1 structure.** Compare the last three completed H1 candles. Strictly rising
highs and strictly rising lows is bullish; strictly falling highs and strictly
falling lows is bearish; anything else (including an equal high or low) is
neutral and blocks the trade. The in-progress H1 candle is never used.

**Which range.** A daily range cannot satisfy "entry inside a session": the
third candle of a daily CRT opens at 00:00 UTC, so the daily version produces
zero trades once the entry has to be in London or New York (measured: 0 of 817
setups survive). The ruleset therefore runs on the 4H range, and the daily row
is kept in the results as that documented check.

Data: `data/processed/xauusd_m5.csv`, 770,268 M5 bars built from the same M1
files with the same cleaning. Resampling the M5 set back to M15 reproduces the
256,953-bar M15 spine exactly: same timestamps, and open/high/low/close match
on 100.00% of bars (`reports/m5_vs_m15.json`).

Results (`reports/crt_m5_ruleset.json`), 2015-2025, 5,000 USD, 0.5% risk:

| Variant | Setups | Trades | Return | Win% | PF | Max DD | R/trade | t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H4 3rd, no session filter | 4964 | 2172 | -95.54% | 44.3 | 0.46 | -95.64% | -0.284 | -13.2 |
| + sessions (entry) | 1739 | 1411 | -83.03% | 49.7 | 0.46 | -83.26% | -0.249 | -10.5 |
| + sessions + H1 structure | 186 | 183 | -6.09% | 57.9 | 0.69 | -7.57% | -0.068 | -1.7 |
| + sessions + prior-day bias | 917 | 873 | -61.54% | 52.7 | 0.50 | -63.56% | -0.217 | -7.3 |
| **+ sessions + H1 + prior-day bias** | 94 | 92 | **-1.40%** | 59.8 | 0.84 | -3.97% | -0.030 | -0.5 |
| London only, H1 + prior day | 37 | 36 | -2.08% | 58.3 | 0.53 | -3.34% | -0.116 | -1.3 |
| New York only, H1 + prior day | 57 | 56 | +0.68% | 60.7 | 1.15 | -2.26% | +0.025 | 0.4 |
| H1 + prior week | 89 | 88 | -1.09% | 61.4 | 0.88 | -2.21% | -0.024 | -0.4 |
| H1 + 200-EMA bias | 90 | 89 | +0.88% | 69.7 | 1.11 | -2.15% | +0.020 | 0.4 |
| purge inside the window | 86 | 85 | -2.71% | 56.5 | 0.69 | -4.19% | -0.064 | -1.1 |
| retest entry, sessions | 7155 | 977 | -100.13% | 35.5 | 0.40 | -100.12% | -1.372 | -3.8 |
| retest entry, H1 + prior day | 267 | 248 | -38.76% | 45.2 | 0.56 | -44.10% | -0.385 | -3.1 |
| daily range, entry in session | 0 | 0 | 0.00% | - | - | - | - | - |

**Does the H1 structure filter add anything beyond trading less?** On its own
parent, yes:

* structure on versus off with the same session filter: -6.09% on 183 trades
  against -83.03% on 1411. A random subset of the parent's own trades, cut to
  183 trades, returns -20.66% on average (5th-95th -27.59% to -13.37%), so the
  structure filter's result beats the whole random range. Its own inversion
  returns -9.73%, also worse.
* with the prior-day bias added: -1.40% against a random-subset mean of -9.68%
  (-15.47% to -3.59%), inversion -4.16%.

So the filter is selecting better trades, not merely fewer. But it selects very
few: 94 setups out of 4964 survive all three layers, about 8 trades a year, and
5 of the 11 years are positive. The best per-trade expectancy in the table is
+0.025R with a t-statistic of 0.4, which is indistinguishable from zero, and
+0.68% over eleven years is below always-HOLD.

**Retest entries on M5 are not tradable as specified.** With the retest entry
the average stop distance is 1.28 USD, and a third of those trades fall under
the 0.01-lot minimum: the broker's smallest position then risks far more than
0.5% of the account, 56% of trades lose more than 1R, and the account is wiped.
That is a finding about the position size at this granularity, not a bug in the
stop logic.


### Refined bias and M15 structure (Sahil's second version)

His definition, implemented literally:

* **Displacement bias.** Compare the previous completed daily candle's close
  with the candle before it. Close **above that candle's high** = bullish, buys
  only. Close **below that candle's low** = bearish, sells only. Close
  **inside** that range = no trade that day. A close exactly at the high or the
  low is neither above nor below, so it counts as inside and blocks the day.
* **M15 structure.** The same higher-highs/higher-lows rule, read on completed
  M15 candles instead of H1: the last three completed M15 candles with strictly
  rising highs and lows are bullish, strictly falling are bearish, anything
  else blocks.
* Sessions, M5 entries, H4 range, costs, risk, stop and target all unchanged.

| Variant | Trades | Return | Win% | PF | Max DD | R/trade | t | Years + |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sessions only | 1411 | -83.03% | 49.7 | 0.46 | -83.26% | -0.249 | -10.5 | 0/11 |
| + displacement bias | 459 | -30.21% | 54.9 | 0.63 | -32.21% | -0.155 | -3.8 | 0/11 |
| + M15 structure | 320 | -22.81% | 58.8 | 0.50 | -23.15% | -0.161 | -4.2 | 2/11 |
| + M15 structure + displacement | 96 | -3.06% | 63.5 | 0.74 | -4.08% | -0.064 | -1.1 | 5/11 |
| + M15 structure + prior day | 174 | -9.52% | 63.8 | 0.61 | -10.67% | -0.114 | -2.3 | 1/11 |
| + H1 structure + displacement | 46 | -0.68% | 60.9 | 0.81 | -2.10% | -0.029 | -0.4 | 6/11 |
| + H1 structure + prior day | 92 | -1.40% | 59.8 | 0.84 | -3.97% | -0.030 | -0.5 | 5/11 |

Controls: inversions -39.57% (displacement only), -6.86% (M15 + disp), -0.62%
(H1 + disp); random subsets of the same variant without the last filter, cut to
the same trade count: -43.65% (-50.61 to -36.08) for displacement alone,
-7.48% (-11.51 to -3.31) for M15 + disp, -1.50% (-4.02 to +0.94) for H1 + disp.

**Displacement bias versus the previous-day-direction reading.** Better per
trade every time it was compared under the same structure filter: -0.029R
against -0.030R with H1 structure, -0.064R against -0.114R with M15 structure,
-0.155R against -0.217R with no structure. It also removes far more trades
(459 against 873 with no structure). With H1 structure the two end up almost
identical (-0.68% on 46 trades against -1.40% on 92), which is the same edge
spread over half the trades. Neither reaches a positive expectancy.

**M15 structure versus H1 structure.** The finer reading is weaker in every
pairing: alone -22.81% on 320 trades against -6.09% on 183, with displacement
-3.06% on 96 against -0.68% on 46, with the prior-day bias -9.52% on 174
against -1.40% on 92. It lets through roughly twice as many trades and each one
is worse on average. Nothing about the M15 version is better except that it
trades more often.

The daily-range reading is still zero for the same structural reason: all 817
daily setups enter at 00:00 UTC, and the session filter is applied before the
bias, so no bias can rescue them.


### Fixed 1:2.5 risk-reward

Same entries, same stops (beyond the manipulation candle's extreme plus 0.25
ATR), same sessions, bias and structure rules. Only the target changes: it
becomes 2.5 times the stop distance instead of the 50% range level. The
multiple is measured from the signal bar's open, so the fill carries spread and
slippage and the realised payoff lands under 2.5.

| Variant | Trades | Return | Win% | PF | Max DD | R/trade | t | Years + | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sessions only | 1485 | -77.78% | 34.8 | 0.69 | -80.49% | -0.198 | -6.0 | 1/11 | -77.06% |
| + displacement bias | 460 | -21.83% | 38.3 | 0.83 | -30.08% | -0.102 | -1.6 | 3/11 | -44.81% |
| + M15 structure + displacement | 96 | +0.68% | 43.8 | 1.03 | -7.01% | +0.018 | 0.1 | 5/11 | -9.27% |
| + H1 structure + displacement | 46 | +0.74% | 43.5 | 1.07 | -4.56% | +0.036 | 0.2 | 5/11 | -7.25% |
| NY only, H1 + prior day | 56 | -1.98% | 37.5 | 0.87 | -5.49% | -0.068 | -0.4 | 6/11 | -8.59% |

**The 28.6% break-even is not the break-even that applies.** On paper a 2.5:1
target needs 28.6% winners. In the data the realised payoff ratio is 1.30 to
1.45, because a quarter to nearly half of the trades exit on the one-candle time
limit before the target is reached, and because costs make the average loss
slightly larger than 1R while the average win is slightly under 2.5R. The
break-even win rate that actually applies is 41.9% to 43.5%, which is exactly
where the two filtered variants land. They clear 28.6% comfortably and clear
their real break-even by a hair, which is why they end at +0.68% and +0.74%
rather than at a profit.

Against the mid-range target, 1:2.5 is better in four of five cases
(-83.03% to -77.78%, -30.21% to -21.83%, -3.06% to +0.68%, -0.68% to +0.74%)
and worse in one: the New York cell that was +0.68% with the mid-range target
becomes -1.98% here, on 56 trades. With samples this small, that single flip is
as much a warning about the size of the samples as it is about the exits.

**Setup funnel per year** (`reports/crt_m5_funnel.json`), the drop from 4,964
to 96 step by step:

| Stage | Total | Per year |
| --- | --- | --- |
| raw H4 CRT setups | 4964 | 451.3 |
| inside London or New York | 1739 | 158.1 |
| + displacement bias | 468 | 42.5 |
| + M15 structure | 96 | 8.7 |
| + H1 structure (same bias) | 47 | 4.3 |
| NY only, H1 + prior day | 57 | 5.2 |

The session filter removes about two thirds, the bias another three quarters of
what is left, and the structure filter most of the remainder. The per-year
columns are in the JSON and are steady, so the filters are not concentrated in
one regime.


### No candle limit: trades run to stop or target

The one-candle limit is removed, so a trade stays open until its stop or its
target is hit, however many candles that takes. A trade still open when the
data ends is closed at the last close and labelled `open_at_end`, never
dropped. Everything else is unchanged.

| Variant | Limit | Trades | Return | Win% | Payoff | Real break-even | PF | Max DD | R/trade | t | Years + | Avg hold | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sessions only, 1:2.5 | yes | 1485 | -77.78% | 34.7 | 1.30 | 43.5% | 0.69 | -80.49% | -0.198 | -6.0 | 1/11 | 1.9h | -77.06% |
| sessions only, 1:2.5 | no | 1455 | -71.14% | 30.2 | 1.77 | 36.1% | 0.77 | -76.02% | -0.165 | -4.3 | 1/11 | 3.7h | -75.51% |
| + displacement, 1:2.5 | yes | 460 | -21.83% | 38.3 | 1.34 | 42.7% | 0.83 | -30.08% | -0.102 | -1.6 | 3/11 | 2.1h | -44.81% |
| + displacement, 1:2.5 | no | 459 | -11.93% | 34.2 | 1.79 | 35.9% | 0.93 | -25.36% | -0.049 | -0.6 | 4/11 | 3.9h | -43.22% |
| refined, 1:2.5 | yes | 96 | +0.68% | 43.8 | 1.32 | 43.1% | 1.03 | -7.01% | +0.018 | 0.1 | 5/11 | 2.7h | -9.27% |
| refined, 1:2.5 | no | 95 | +2.92% | 33.7 | 2.14 | 31.9% | 1.08 | -8.15% | +0.068 | 0.4 | 7/11 | 6.0h | -11.85% |
| refined, mid-range | yes | 96 | -3.06% | 63.5 | 0.43 | 70.1% | 0.74 | -4.08% | -0.064 | -1.1 | 5/11 | 0.9h | -6.86% |
| refined, mid-range | no | 96 | -2.98% | 64.6 | 0.42 | 70.4% | 0.77 | -4.92% | -0.062 | -0.9 | 6/11 | 1.2h | -7.88% |
| H1 + displacement, 1:2.5 | yes | 46 | +0.74% | 43.5 | 1.39 | 41.9% | 1.07 | -4.56% | +0.036 | 0.2 | 5/11 | 2.9h | -7.25% |
| H1 + displacement, 1:2.5 | no | 46 | +4.51% | 39.1 | 2.02 | 33.2% | 1.30 | -4.79% | +0.198 | 0.9 | 7/10 | 6.4h | -8.53% |
| H1 + displacement, mid-range | yes | 46 | -0.68% | 60.9 | 0.52 | 65.8% | 0.81 | -2.10% | -0.029 | -0.4 | 6/11 | 0.7h | -0.62% |
| H1 + displacement, mid-range | no | 46 | -0.37% | 63.0 | 0.52 | 65.7% | 0.89 | -2.09% | -0.016 | -0.2 | 7/11 | 0.8h | -0.79% |

**Removing the limit is what fixes the payoff, and only for the 2.5 target.**
The realised payoff ratio on the 1:2.5 variants goes from 1.30-1.39 to
1.77-2.14, which drops the break-even win rate from 42-44% to 32-36%. The win
rate falls at the same time (34.7% to 30.2% on the session baseline), so on the
unfiltered variants the two effects nearly cancel and the loss only improves
from -77.78% to -71.14%. On the filtered variants the higher payoff wins: the
refined ruleset goes from +0.68% to +2.92% and the H1 version from +0.74% to
+4.51%, with profit factors of 1.08 and 1.30.

The mid-range target gains nothing, because its problem is the opposite one: a
high win rate with a payoff of 0.42-0.52, which needs a 70% win rate to break
even and delivers 63-65%. Removing the limit moves that payoff by 0.01.

Average holding time rises from 1.9-2.9 hours to 3.7-6.4 hours, so the limit was
cutting about half of every winning run short. No trade in any of these twelve
runs was still open at the end of the data, so `open_at_end` never fired here;
the code path is covered by a test.

Still not an edge: the best cell is +4.51% over eleven years on 46 trades with a
t-statistic of 0.85, and every other cell is a loss or statistically zero.


### Bias read on H4 instead of the daily

Same displacement definition, read on completed H4 candles: the previous H4
candle's close against the candle before it, above its high bullish, below its
low bearish, inside its range no trade for that H4 window. Everything else as
the current best settings: no candle limit, 1:2.5 target, London and New York
sessions, M5 entries.

| Bias | Structure | Trades | Return | Win% | Payoff | Real break-even | PF | Max DD | R/trade | t | Years + | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H4 | none | 250 | -22.35% | 30.4 | 1.70 | 37.1% | 0.74 | -33.50% | -0.196 | -1.9 | 2/11 | -20.68% |
| H4 | M15 | 41 | -0.61% | 26.8 | 2.62 | 27.6% | 0.96 | -9.01% | -0.020 | -0.1 | 5/11 | +2.06% |
| H4 | H1 | 17 | -4.29% | 17.6 | 1.86 | 35.0% | 0.40 | -6.60% | -0.512 | -1.8 | 2/11 | +2.30% |
| daily | none | 459 | -11.93% | 34.2 | 1.79 | 35.9% | 0.93 | -25.36% | -0.049 | -0.6 | 4/11 | -43.22% |
| daily | M15 | 95 | +2.92% | 33.7 | 2.14 | 31.9% | 1.08 | -8.15% | +0.068 | 0.4 | 7/11 | -11.85% |
| daily | H1 | 46 | +4.51% | 39.1 | 2.02 | 33.2% | 1.30 | -4.79% | +0.198 | 0.9 | 7/10 | -8.53% |

The H4 bias is worse than the daily bias in every pairing: fewer trades, worse
expectancy, and the inverted control turns positive for both structure versions
(+2.06% and +2.30%), which means the direction it selects is the wrong one on
that sample. Two of the three H4 cells are also too small to mean anything: 41
and 17 trades in eleven years.

**Setup funnel with the 4H bias**, against the daily bias:

| Stage | Total | Per year |
| --- | --- | --- |
| raw H4 CRT setups | 4964 | 451.3 |
| inside London or New York | 1739 | 158.1 |
| + daily displacement bias | 468 | 42.5 |
| + 4H displacement bias | 255 | 23.2 |
| + M15 structure (daily bias) | 96 | 8.7 |
| + M15 structure (4H bias) | 41 | 3.7 |
| + H1 structure (daily bias) | 47 | 4.3 |
| + H1 structure (4H bias) | 17 | 1.5 |

The 4H bias removes about twice as many setups as the daily bias at every
stage. Because an H4 candle is small, its close clears the previous candle far
less often than a daily close clears a daily candle, so the filter blocks more
windows and the structure filter then has almost nothing left to choose from.


### Daily range, M5 purge-and-reclaim inside the session, 1:2.5

The range is now the **previous completed daily candle's** high and low, with
the purge, the reclaim and the entry all happening on M5 inside London or New
York. That is the existing `reclaim` entry mode: the range candle is yesterday,
the manipulation happens today, and the entry is the M5 bar after the reclaim.

**The daily range does produce trades this time.** The earlier zero came from
the `next_candle` entry, which opens the trade at the day's first M5 bar, 00:00
UTC, outside both sessions. With the reclaim entry the purge and the entry sit
inside the session, and 2,952 daily-range setups exist, 830 of them inside a
session. The zero was an artefact of the entry timing, not of the daily range.

| Variant | Trades | Return | Win% | Payoff | PF | Max DD | R/trade | t | Years + | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.5R target required inside the daily range | 6 | +0.09% | 33.3 | 2.08 | 1.04 | -1.85% | +0.036 | 0.1 | 2/6 | -3.03% |
| same, without the inside-range test | 8 | -0.89% | 25.0 | 2.15 | 0.72 | -2.29% | -0.219 | -0.4 | 2/8 | -3.95% |

The inside-range test costs two trades (8 down to 6), so it is not what makes
this ruleset tiny. The structure filter is: 137 setups survive the bias, and
only 8 of those agree with H1 structure, a 94% cut against the 80% cut it made
on the H4 range. The reason is structural rather than statistical: a reclaim
entry fires on the bar right after price swept the previous day's high or low,
and at that moment the last three completed H1 candles are usually still
pointing the way the purge went, which is the opposite of the trade. The CRT
signal and the structure filter fight each other when the entry is on the same
day as the purge.

All six trades, for transparency: 2015-03-27 long -24.83, 2016-06-23 short
+53.34, 2018-09-07 long -27.86, 2020-05-05 long +59.68, 2022-03-18 long -27.01,
2024-12-27 long -28.93. The two extra in the unrestricted version are
2021-06-01 long -27.35 and 2023-11-20 short -21.69.

**Setup funnel, per year:**

| Stage | Total | Per year |
| --- | --- | --- |
| daily reclaim, raw | 2952 | 268.4 |
| + inside London or New York | 830 | 75.5 |
| + daily displacement bias | 137 | 12.5 |
| + H1 structure | 8 | 0.7 |
| + 2.5R target inside the daily range | 6 | 0.5 |

Six trades in eleven years is not a backtest, it is an anecdote. Nothing in
this table says the ruleset works or fails; it says the rules as written
together select about one trade every two years, and that the binding
constraint is the H1 structure filter applied to a same-day reclaim entry.


### Daily range, no structure filter

The H1 structure filter is removed. What is left: range = previous completed
daily candle, purge and reclaim on M5, daily displacement bias, London and New
York sessions, M5 entry, no candle limit, 1:2.5 target with the inside-daily-
range test, 0.5% risk, same costs.

| Variant | Trades | Return | Win% | Payoff | Real break-even | PF | Max DD | R/trade | t | Years + | Avg hold | Worst year | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bias, inside-range test | 106 | -20.19% | 26.4 | 1.54 | 39.4% | 0.55 | -26.19% | -0.419 | -2.7 | 4/11 | 2.5h | -600.15 (2018) | -16.97% |
| bias, no inside-range test | 137 | -17.75% | 29.2 | 1.63 | 38.0% | 0.67 | -23.54% | -0.279 | -2.0 | 4/11 | 5.0h | -605.39 (2018) | -14.88% |
| no bias (sessions only) | 618 | -67.73% | 29.9 | 1.40 | 41.7% | 0.60 | -68.97% | -0.359 | -5.3 | 1/11 | 2.7h | -662.17 (2018) | -62.26% |

**This version has enough trades to judge, and the verdict is a loss.** 106
trades with a t-statistic of -2.7 is a measured negative edge, not noise, and
the 618-trade version is negative at -5.3. The 2.5R target is reached: winners
average +2.08R against -1.31R for losers, because the fixed spread, slippage and
commission cost more R on a tight stop than on a wide one. That makes the
realised payoff 1.54 instead of 2.5, which needs a 39.4% win rate to break
even. The strategy delivers 26.4%.

What each remaining rule removes, per year:

| Stage | Total | Per year |
| --- | --- | --- |
| daily reclaim, raw | 2952 | 268.4 |
| + inside London or New York | 830 | 75.5 |
| + daily displacement bias | 137 | 12.5 |
| + 2.5R target inside the daily range | 106 | 9.6 |
| sessions only, no bias, inside-range test | 642 | 58.4 |

The session filter removes 72% of the raw setups, the bias removes 83% of what
is left, and the inside-range test removes 23% (188 setups when there is no
bias filter in front of it). Year by year the bias version is 4 of 11 positive,
with 2018 the worst at -600 USD and 2023 the best at +191 USD.


### Which timeframe should the structure reading sit on?

Three readings of the same higher-highs/higher-lows rule on the daily-range
reclaim entry (range = previous completed daily candle, purge and reclaim on
M5, daily displacement bias, sessions, no candle limit, 1:2.5, inside-range
test):

| Structure | Trades | Return | Win% | Payoff | PF | Max DD | R/trade | t | Years + | Avg hold | Inverted | Setups after bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 106 | -20.19% | 26.4 | 1.54 | 0.55 | -26.19% | -0.419 | -2.7 | 4/11 | 2.5h | -16.97% | 137 |
| M15 | 3 | -1.79% | 0.0 | n/a | 0.00 | -1.95% | -1.203 | -2.9 | 0/3 | 2.5h | +0.82% | 7 |
| H1 | 6 | +0.09% | 33.3 | 2.08 | 1.04 | -1.85% | +0.036 | 0.1 | 2/6 | 4.3h | -3.03% | 8 |

**M15 has the same problem as H1, and it is worse.** Of the 137 setups that
survive the bias, 7 agree with M15 structure (a 95% cut) and 8 agree with H1
(94%). M15 is slightly worse because its three-candle window is only 45
minutes long, so the purge bar is almost always inside the window being read.
The purge is what creates the extreme, so the structure reading is dominated by
the very move the trade is fading. H1 covers three hours, so the purge
sometimes falls outside it; that is the only reason it cuts slightly less.

The conflict is structural, not a matter of picking the right timeframe. Any
rule of the form "the last N completed candles agree" will see the purge when
the entry is on the same day as the purge. Fixing it means changing his rule,
for example reading structure as of the session open before the purge, or
excluding the purge candle from the window. I have not run either, because both
are new rules rather than implementations of his.

With the structure filter on, the sample is 3 or 6 trades in eleven years, so
neither reading can be judged. The only testable version of this ruleset is the
one without the structure filter, and it loses (-20.19%, R -0.419, t -2.7 on 106
trades).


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

## Market Structure Engine (separate module)

`src/market_structure.py` implements the engine Sahil specified: confirmed
swings with configurable left/right lookback, HH/HL/LH/LL classification,
close-confirmed BOS, CHoCH as a warning that needs confirmation, per-timeframe
classification (H4/H1/M15/M5), a weighted alignment score, market conditions and
a trade permission. It is independent of the CRT and ML code and can be used as
a filter, a feature source or on its own.

Design decisions, all visible in the code:

* A swing is only *known* at `index + right`. Every per-bar output is written
  from that bar's point of view, so nothing is revised and no output uses a
  candle that had not closed.
* The first break against the prevailing structure is a CHoCH; a break in the
  direction of the structure is a BOS. In a neutral structure any break is a BOS.
* A CHoCH does not change the classification. It changes when a new confirmed
  swing forms in the new direction and a close breaks it, which is the
  "subsequent structure confirmation" the spec asks for.
* `final_bias` follows the highest timeframe that is not neutral, so a lower
  timeframe can never silently override a confirmed higher one. The weighted
  score is reported separately as `alignment_score`.

Output on the last bar of the data (`reports/structure_engine.json`): H4 BEARISH,
H1 BULLISH, M15 BEARISH, M5 BEARISH, final bias BEARISH driven by H4, trend
strength 0.5, confidence 0.75, alignment -0.4, HIGH_VOLATILITY, NO_TRADE, last
BOS bullish on 2025-12-26 12:00 at 4546.245, last CHoCH bearish on 2025-12-29
08:00 at 4446.325. Annotated chart: `reports/structure_engine.png`.

### As a CRT filter

The engine replaces the three-candle reading inside the daily-range reclaim
ruleset (daily displacement bias, sessions, M5 entries, no candle limit, 1:2.5,
inside-range test):

| Structure reading | Trades | Return | Win% | PF | Max DD | R/trade | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| three-candle H1 | 6 | +0.09% | 33.3 | 1.04 | -1.85% | +0.036 | -3.03% |
| three-candle M15 | 3 | -1.79% | 0.0 | 0.00 | -1.95% | -1.203 | +0.82% |
| engine H1 | 42 | -4.67% | 35.7 | 0.76 | -10.14% | -0.218 | -2.60% |
| engine M15 | 13 | +0.56% | 38.5 | 1.12 | -2.23% | +0.093 | -1.20% |

The engine is far less restrictive than the three-candle rule (42 and 13 trades
against 6 and 3), because a swing-based reading persists across many bars while
a strict three-candle monotone requirement is broken by almost any pullback.
That also removes the conflict the three-candle rule had with the purge: the
engine does not flip on the purge bar alone. None of the four cells is
conclusive: the largest sample, 42 trades, loses 4.67%, and the only positive
cell is 13 trades.

### Model v2

`scripts/train_structure_model.py` builds a documented v2 schema
(`reports/model_v2_schema.json`, 13 structure features plus the original six)
and trains the same logistic-regression pipeline on both feature sets with the
same walk-forward split. The v1 six-feature model and its ONNX file are
untouched.

| Features | Val balanced acc | Test balanced acc | Acted share | Fold balanced acc |
| --- | --- | --- | --- | --- |
| v1, six features | 0.3554 | 0.3600 | 0.000 | 0.362, 0.375, 0.359, 0.359, 0.358 |
| v2, plus structure | 0.3536 | 0.3636 | 0.000 | 0.362, 0.375, 0.359, 0.359, 0.358 |

The structure features carry no measurable information about the three-candle
forward label: their correlation with it is between -0.014 and +0.014, and the
walk-forward folds are identical to three decimals. The 0.60 probability
threshold still selects no trades, exactly as in v1.

The MQL5 side of the engine has not been written or compiled. MetaEditor is not
available in this environment, so the Python implementation is the reference and
the MQL5 parity check stays `not_run` until an MT5 dump exists.

### Structure engine as the filter on the H4-range ruleset

The cell that produced +4.51% (H4 range, daily displacement bias, three-candle
H1 structure, 1:2.5, no candle limit) against the engine's readings on the same
entries:

| Filter | Trades | Return | Win% | Payoff | PF | Max DD | R/trade | t | Years + | Avg hold | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| three-candle H1 (reference) | 46 | +4.51% | 39.1 | 2.02 | 1.30 | -4.79% | +0.198 | 0.85 | 7/10 | 6.4h | -8.53% |
| engine H1 | 246 | -6.80% | 33.7 | 1.82 | 0.93 | -16.98% | -0.051 | -0.48 | 6/11 | 3.8h | -28.05% |
| engine M15 | 33 | -6.19% | 24.2 | 1.76 | 0.56 | -6.90% | -0.382 | -1.54 | 4/10 | 3.2h | -1.44% |
| engine final bias (plus the daily bias) | 295 | +2.40% | 35.6 | 1.85 | 1.02 | -16.24% | +0.023 | 0.24 | 8/11 | 4.2h | -26.26% |
| engine final bias only (daily bias dropped) | 734 | -30.05% | 31.9 | 1.86 | 0.87 | -39.77% | -0.091 | -1.55 | 3/11 | 4.3h | -55.04% |
| engine H1 plus the engine's own gate | 99 | -6.34% | 33.3 | 1.68 | 0.84 | -12.09% | -0.126 | -0.76 | 3/11 | 3.5h | -14.06% |

**Does the engine beat the three-candle reading?** On the level, no: +4.51%
against -6.80%. On what the numbers can support, the engine's version is the
more trustworthy of the two. Its 246 trades say the underlying edge is about
zero to slightly negative, while the three-candle +4.51% rests on 46 trades with
a t-statistic of 0.85, which is noise. The engine is more informative about
direction, not less: inverting it costs 28.05% against 8.53% for the
three-candle reading, so the direction it picks carries more signal even though
the level is negative.

**Does any cell have enough trades to mean anything?** Three do. Engine H1 (246),
engine final bias (295) and engine final bias only (734). All three say the same
thing: expectancy per trade is between -0.09R and +0.02R, the t-statistics are
between -1.6 and +0.2, and the only positive cell earns 2.40% over eleven years
with a profit factor of 1.02. The other cells (33, 46, 99 trades) cannot support
a conclusion either way.

The engine's own gate made things slightly worse: -6.34% on 99 trades against
-6.80% on 246, so excluding HIGH_VOLATILITY periods and neutral structure cut
the trade count by 60% without improving the per-trade result (-0.126R against
-0.051R). The gate is not adding value here.

Dropping the daily bias and letting the engine's final bias alone decide costs a
great deal (-30.05% on 734 trades against +2.40% on 295), which says the daily
displacement rule is doing real work and the multi-timeframe bias cannot replace
it.

## M5 break entries (BOS and CHoCH), no CRT range

The entry changes completely: instead of waiting for a range purge and reclaim,
the trade is taken on an M5 BOS or CHoCH in the direction of the break, filtered
by the H1 engine structure and the daily displacement bias.

Rules as implemented (`src/breakout.py`):

* Entry at the open of the bar after the break, because the break is only known
  once its bar has closed.
* Stop 0.25 ATR beyond the swing that was broken, on the far side of the trade:
  a long that breaks a swing high stops 0.25 ATR below that swing high, a short
  that breaks a swing low stops 0.25 ATR above it. Same buffer as the CRT ruleset.
* Target 2.5R, no candle limit, 0.5% risk, the same cost model.

| Variant | Setups | Trades | Return | Win% | Payoff | PF | Max DD | R/trade | t | Years + | Avg hold | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BOS only | 5703 | 749 | -99.69% | 26.0 | 0.77 | 0.27 | -99.70% | -1.524 | -15.7 | 0/6 | 1.5h | -99.69% |
| CHoCH only | 2076 | 529 | -99.54% | 27.2 | 0.35 | 0.13 | -99.55% | -1.782 | -6.0 | 0/8 | 1.4h | -99.45% |
| both | 7779 | 497 | -99.73% | 24.3 | 0.69 | 0.22 | -99.73% | -2.102 | -6.5 | 0/6 | 1.4h | -99.74% |
| both, London and New York only | 2345 | 775 | -99.13% | 29.3 | 0.89 | 0.37 | -99.17% | -1.207 | -15.0 | 0/9 | 1.6h | -99.22% |
| both, no H1 filter | 13925 | 548 | -99.86% | 25.4 | 0.77 | 0.26 | -99.86% | -2.121 | -6.6 | 0/4 | 1.4h | -99.84% |
| both, no daily bias | 18049 | 581 | -99.91% | 28.7 | 0.77 | 0.31 | -99.91% | -2.082 | -6.2 | 0/5 | 1.4h | -99.92% |

Every cell wipes the account, and so does every inverted control, which means no
direction of this entry is profitable at this cost.

**Why.** The stop is 0.25 ATR beyond the broken swing, which on M5 is a median of
0.53 to 0.65 USD. The round-trip cost (0.30 spread plus 0.05 slippage each way,
3.50 per lot per side) is a median of 0.74 to 2.22 USD, which is **0.57 to 0.70R
of pure cost before the market moves at all**. A 2.5R gross target with 0.65R of
cost needs about a 47% win rate to break even; the entry delivers 24 to 29%.
Thirty to forty percent of the trades are also sized at the 0.01-lot minimum,
because the risk per trade at a 0.5% target is smaller than one minimum lot at
that stop distance, and 121 to 157 of every 500 to 750 trades exit on a gap
through the stop.

The sample is more than big enough to judge: 497 to 775 trades per variant, with
t-statistics between -6 and -16. This entry is far worse than the reclaim entry
it replaces, which lost 20% on 106 trades rather than 99% on 500.

Entry funnel: 57,487 raw M5 breaks, 18,049 agree with the H1 structure (31%),
13,925 with the daily bias, 7,779 with both, 2,345 of those inside London or New
York. The filters remove most of the raw signal but cannot fix the cost-to-stop
ratio, which is the binding constraint.

## Daily-level purge and reclaim, M5 entry

The CRT setup is now read on completed daily candles only: a completed daily
candle wicks beyond the previous completed daily candle's high or low and closes
back inside that previous range. The entry is on M5, in the direction of the
reclaim, at the first M5 bar inside a session window on the **following
calendar day**, which is the earliest day the completed candle can be acted on.
The setup is valid for that one day and does not carry into a second one. Stop
0.25 *daily* ATR beyond the purge candle's extreme, target 2.5R, no candle
limit, 0.5% risk, same costs.

| Variant | Setups | Trades | Return | Win% | Payoff | PF | Max DD | R/trade | t | Years + | Avg hold | Inverted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no structure filter | 1181 | 379 | +14.92% | 33.0 | 2.28 | 1.12 | -11.97% | +0.078 | 1.13 | 7/11 | 91.9h | -28.47% |
| + daily bias | 408 | 181 | +1.55% | 32.0 | 2.18 | 1.03 | -9.20% | +0.021 | 0.22 | 6/11 | 88.4h | -11.77% |
| + H1 engine structure | 426 | 185 | +10.32% | 34.6 | 2.26 | 1.19 | -7.59% | +0.110 | 1.16 | 8/11 | 96.0h | -13.03% |
| + both | 228 | 108 | -0.42% | 30.6 | 2.24 | 0.99 | -7.97% | -0.004 | -0.03 | 5/11 | 84.1h | -9.73% |

This is the first ruleset where the plain version makes money: +14.92% over
eleven years on 379 trades, 7 of 11 years positive, profit factor 1.12, and the
inversion loses 28.47%, so the direction carries real information. The H1 engine
filter improves the per-trade expectancy (+0.110R against +0.078R) and the
drawdown (-7.59% against -11.97%) while halving the trades. The daily bias hurts
on its own, and the two together turn it flat.

Funnel: 1,429 raw daily purge-and-reclaim setups, 1,181 of them with an entry
bar the next day, 408 pass the daily bias, 426 pass the H1 structure, 228 pass
both.

**Can the sample be judged?** Partly. 379 trades is a real sample, but a
t-statistic of 1.13 is not significant, and at this effect size it would take
about 1,190 trades to reach t = 2. Two things stop the rule producing more, and
neither is a flaw in his rule:

* 614 of the 1,181 setups were skipped only because another position was open.
  The one-position-at-a-time limit is the engine's risk rule, not part of his
  setup rule. Testing each setup independently, or allowing one position per
  direction, would recover most of them.
* 188 more were skipped because the position fell below the 0.01-lot minimum: a
  median 15 USD stop on a 5,000 USD account at 0.5% risk is about 0.016 lots, and
  after a losing streak it is below the broker's smallest size. A larger account
  or a wider risk allowance recovers those.

The average holding time is 84 to 96 hours, so this is a swing rule rather than
an intraday one, which is worth knowing before it goes anywhere near execution.

### Independent-setup measurement (overlapping trades, not an account curve)

The account run above only trades 379 of the 1,181 setups, because the engine
holds one position at a time. Scoring every setup on its own removes that
selection and answers whether the setup itself has an edge. This is a
measurement: trades overlap in time, so the summed P&L is not a balance anyone
could have held. Read the per-trade R and its t-statistic.

| Sample | Trades | Win% | Payoff | R/trade | Std error | t | Years + (R) | Avg hold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all daily reclaim setups | 1181 | 28.7 | 2.42 | -0.0214 | 0.0607 | -0.35 | 5/11 | 129.2h |
| H1 engine structure agrees | 426 | 29.8 | 2.46 | +0.0387 | 0.1165 | 0.33 | 7/11 | 172.2h |
| daily bias agrees | 408 | 30.9 | 2.58 | +0.1319 | 0.1222 | 1.08 | 6/11 | 194.9h |
| both filters agree | 228 | 29.8 | 2.64 | +0.1166 | 0.1853 | 0.63 | 6/11 | 207.2h |

**The edge does not survive the larger sample.** Scored on its own, the setup
earns -0.021R per trade with a t-statistic of -0.35, which is zero. The +14.92%
account curve came from the 379 setups the one-position rule happened to allow,
and that selection was luck rather than information: the same setup taken on all
1,181 occasions is flat.

The filtered versions are positive but still inside noise: +0.039R (t 0.33) with
H1 structure, +0.132R (t 1.08) with the daily bias. At those effect sizes
reaching t = 2 would need roughly four times the trades, and the rule does not
produce them in eleven years. The inverted row in the JSON is a sign flip of the
same trades, so it carries no independent information; it is there only to show
that the mean R sits at zero.

Average holding time in this sample is 129 to 207 hours, five to nine days,
which is the other reason the overlap rule bites: these are slow swing trades.
