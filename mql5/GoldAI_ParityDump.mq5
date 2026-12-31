//+------------------------------------------------------------------+
//|                                        GoldAI_ParityDump.mq5     |
//|  Writes the six features for the last N completed M15 bars to a   |
//|  CSV so Python can compare them bar by bar.                       |
//|                                                                  |
//|  Run it in MetaTrader 5 on the same broker feed, with the chart   |
//|  set to M15 XAUUSD, then:                                         |
//|    python scripts/check_mql5_parity.py --mql5-dump <path>         |
//|                                                                  |
//|  NOT COMPILED BY THE PROJECT - compile it yourself in MetaEditor. |
//+------------------------------------------------------------------+
#property strict
#property script_show_inputs

#include "GoldAI_Features.mqh"

input string InpSymbol   = "XAUUSD";
input int    InpBars     = 500;
input string InpFileName = "goldai_features.csv";

void OnStart()
  {
   CGoldAIFeatures feats(20, 50, 14, 14);
   int handle = FileOpen(InpFileName, FILE_WRITE | FILE_CSV | FILE_ANSI, ',');
   if(handle == INVALID_HANDLE) { Print("cannot open ", InpFileName); return; }
   FileWrite(handle, "time_utc", "ret1", "ret3", "ema_gap", "rsi_centered", "atr_pct", "body_atr");

   double f[];
   int written = 0;
   for(int shift = 1; shift <= InpBars && !IsStopped(); shift++)
     {
      if(!feats.Compute(InpSymbol, PERIOD_M15, f, shift)) continue;
      datetime bar = iTime(InpSymbol, PERIOD_M15, shift);
      FileWrite(handle,
                TimeToString(bar, TIME_DATE | TIME_SECONDS),
                DoubleToString(f[0], 10), DoubleToString(f[1], 10), DoubleToString(f[2], 10),
                DoubleToString(f[3], 10), DoubleToString(f[4], 10), DoubleToString(f[5], 10));
      written++;
     }
   FileClose(handle);
   PrintFormat("GoldAI parity dump: %d bars -> %s", written, InpFileName);
  }
//+------------------------------------------------------------------+
