//+------------------------------------------------------------------+
//|                                            GoldAI_OnnxEA.mq5     |
//|  GoldAI - ONNX inference + order skeleton for XAUUSD M15.         |
//|                                                                  |
//|  STATUS: NOT COMPILED, NOT TESTED, NOT FOR A LIVE OR FUNDED       |
//|  ACCOUNT. This file exists so the MQL5 side of the project is     |
//|  written down and can be compiled and tested by hand. The research |
//|  behind it (stages 1-8) found no out-of-sample edge, so this EA    |
//|  should not be run on any account until it does.                  |
//|                                                                  |
//|  Model contract (models/goldai_xauusd_m15_metadata.json):         |
//|    input  "features"      float32 [1, 6]                          |
//|    output "output_label"  int64   [1]                             |
//|    output "probabilities" float32 [1, 3]  = SELL, HOLD, BUY       |
//+------------------------------------------------------------------+
#property strict
#property version   "0.10"
#property description "GoldAI research EA - ONNX inference skeleton, uncompiled"

#include <Trade/Trade.mqh>
#include "GoldAI_Features.mqh"

input string InpModelFile      = "goldai_xauusd_m15.onnx";
input double InpRiskPercent    = 0.25;     // risk per trade, percent of equity
input double InpSlAtr          = 2.0;
input double InpTpAtr          = 3.0;
input double InpProbThreshold  = 0.60;
input long   InpMagic          = 20270101;
input bool   InpAllowTrading   = false;    // safety: off by default

CGoldAIFeatures  g_feats(20, 50, 14, 14);
CTrade           g_trade;
long             g_onnx = INVALID_HANDLE;
datetime         g_last_bar = 0;

int OnInit()
  {
   g_onnx = OnnxCreate(InpModelFile, ONNX_NO_CONVERSION);
   if(g_onnx == INVALID_HANDLE)
     {
      Print("GoldAI: cannot load ", InpModelFile, " error ", GetLastError());
      return INIT_FAILED;
     }
   const long input_shape[]  = {1, 6};
   const long output_shape[] = {1, 3};
   if(!OnnxSetInputShape(g_onnx, 0, input_shape))
     { Print("GoldAI: input shape rejected"); return INIT_FAILED; }
   if(!OnnxSetOutputShape(g_onnx, 0, output_shape))
     { Print("GoldAI: output shape rejected"); return INIT_FAILED; }
   g_trade.SetExpertMagicNumber(InpMagic);
   Print("GoldAI: model loaded. Trading is ", (InpAllowTrading ? "ENABLED" : "DISABLED"), ".");
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   if(g_onnx != INVALID_HANDLE) OnnxRelease(g_onnx);
  }

void OnTick()
  {
   // one decision per completed M15 bar
   datetime bar_time = iTime(_Symbol, PERIOD_M15, 0);
   if(bar_time == g_last_bar) return;
   g_last_bar = bar_time;

   double f[];
   if(!g_feats.Compute(_Symbol, PERIOD_M15, f, 1))
     { Print("GoldAI: features not ready"); return; }

   float input[6];
   for(int i = 0; i < 6; i++) input[i] = (float)f[i];
   float probs[3] = {0.0f, 0.0f, 0.0f};
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION, input, probs))
     { Print("GoldAI: OnnxRun failed, error ", GetLastError()); return; }

   int best = 0;
   for(int i = 1; i < 3; i++) if(probs[i] > probs[best]) best = i;
   double confidence = probs[best];

   if(!InpAllowTrading) return;
   if(PositionsTotal() > 0) return;
   if(confidence < InpProbThreshold) return;
   if(best == 1) return;                       // HOLD

   double atr = f[4] * iClose(_Symbol, PERIOD_M15, 1);   // atr_pct * close
   if(atr <= 0.0) return;
   double sl_distance = InpSlAtr * atr;
   double tp_distance = InpTpAtr * atr;
   double risk_money  = AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPercent / 100.0;
   double lots        = risk_money / (sl_distance * SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE));
   lots = NormalizeDouble(MathFloor(lots / 0.01) * 0.01, 2);
   if(lots < 0.01) return;                     // risk budget below the minimum lot

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(best == 2)
     {
      double sl = ask - sl_distance, tp = ask + tp_distance;
      g_trade.Buy(lots, _Symbol, ask, sl, tp, "GoldAI");
     }
   else if(best == 0)
     {
      double sl = bid + sl_distance, tp = bid - tp_distance;
      g_trade.Sell(lots, _Symbol, bid, sl, tp, "GoldAI");
     }
  }
//+------------------------------------------------------------------+
