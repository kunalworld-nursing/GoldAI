//+------------------------------------------------------------------+
//|                                            GoldAI_Features.mqh   |
//|  GoldAI - the six model features, computed the MQL5 way.          |
//|                                                                  |
//|  Rules this file follows:                                        |
//|   * only COMPLETED bars are read (never the forming bar 0),       |
//|   * EMA is SMA-seeded then smoothed with 2/(period+1),            |
//|   * ATR and RSI use Wilder smoothing (1/period) with an SMA seed, |
//|   * true range at the oldest bar is high-low,                     |
//|   * feature order is exactly: ret1, ret3, ema_gap,                 |
//|     rsi_centered, atr_pct, body_atr.                              |
//|                                                                  |
//|  NOT COMPILED BY THE PROJECT. This file was written without a     |
//|  MetaEditor available; the Python side is tested, this side is    |
//|  not. Compile it and run GoldAI_ParityDump.mq5 before trusting    |
//|  any number that comes out of it.                                 |
//+------------------------------------------------------------------+
#property strict

#define GOLDAI_FEATURES 6

class CGoldAIFeatures
  {
private:
   int               m_ema_fast, m_ema_slow, m_atr_period, m_rsi_period;
   int               m_needed;          // bars required before a feature row is valid

   //--- SMA seed then recursive smoothing, oldest bar first
   void              Ema(const double &src[], const int n, const int period, const double alpha, double &out[])
     {
      ArrayResize(out, n);
      ArrayInitialize(out, EMPTY_VALUE);
      if(n < period) return;
      double seed = 0.0;
      for(int i = 0; i < period; i++) seed += src[i];
      seed /= period;
      out[period - 1] = seed;
      for(int i = period; i < n; i++)
         out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1];
     }

   void              TrueRange(const double &high[], const double &low[], const double &close[],
                               const int n, double &tr[])
     {
      ArrayResize(tr, n);
      if(n <= 0) return;
      tr[0] = high[0] - low[0];
      for(int i = 1; i < n; i++)
        {
         double a = high[i] - low[i];
         double b = MathAbs(high[i] - close[i - 1]);
         double c = MathAbs(low[i] - close[i - 1]);
         tr[i] = MathMax(a, MathMax(b, c));
        }
     }

public:
                     CGoldAIFeatures(const int ema_fast = 20, const int ema_slow = 50,
                                     const int atr_period = 14, const int rsi_period = 14)
     {
      m_ema_fast   = ema_fast;
      m_ema_slow   = ema_slow;
      m_atr_period = atr_period;
      m_rsi_period = rsi_period;
      m_needed     = MathMax(m_ema_slow, MathMax(m_atr_period, m_rsi_period)) + 1;
     }

   int               BarsNeeded() const { return m_needed; }

   //--- features[6] for the newest COMPLETED bar (shift = 1 by default)
   bool              Compute(const string symbol, const ENUM_TIMEFRAMES tf,
                             double &features[], const int shift = 1)
     {
      ArrayResize(features, GOLDAI_FEATURES);
      ArrayInitialize(features, EMPTY_VALUE);

      int bars = m_needed + 4;                     // one spare bar for the forming candle
      MqlRates rates[];
      int copied = CopyRates(symbol, tf, 0, bars, rates);
      if(copied < m_needed) return false;

      // CopyRates returns newest first; flip to oldest first and drop bar 0
      // (the forming candle) so only completed bars are used.
      int n = copied - shift;
      if(n < m_needed) return false;

      double high[], low[], close[], open[];
      ArrayResize(high, n); ArrayResize(low, n);
      ArrayResize(close, n); ArrayResize(open, n);
      for(int i = 0; i < n; i++)
        {
         int src = copied - 1 - i - (shift - 1);   // oldest -> newest completed bar
         high[i]  = rates[src].high;
         low[i]   = rates[src].low;
         close[i] = rates[src].close;
         open[i]  = rates[src].open;
        }

      double ema_f[], ema_s[], tr[], atr[], gain[], loss[], avg_gain[], avg_loss[], rsi[];
      Ema(close, n, m_ema_fast, 2.0 / (m_ema_fast + 1.0), ema_f);
      Ema(close, n, m_ema_slow, 2.0 / (m_ema_slow + 1.0), ema_s);
      TrueRange(high, low, close, n, tr);
      Ema(tr, n, m_atr_period, 1.0 / m_atr_period, atr);

      ArrayResize(gain, n); ArrayResize(loss, n);
      gain[0] = 0.0; loss[0] = 0.0;
      for(int i = 1; i < n; i++)
        {
         double d = close[i] - close[i - 1];
         gain[i] = MathMax(d, 0.0);
         loss[i] = MathMax(-d, 0.0);
        }
      Ema(gain, n, m_rsi_period, 1.0 / m_rsi_period, avg_gain);
      Ema(loss, n, m_rsi_period, 1.0 / m_rsi_period, avg_loss);

      ArrayResize(rsi, n);
      for(int i = 0; i < n; i++)
        {
         if(avg_gain[i] == EMPTY_VALUE || avg_loss[i] == EMPTY_VALUE) { rsi[i] = EMPTY_VALUE; continue; }
         if(avg_loss[i] == 0.0) rsi[i] = (avg_gain[i] > 0.0) ? 100.0 : 50.0;
         else
           {
            double rs = avg_gain[i] / avg_loss[i];
            rsi[i] = 100.0 - 100.0 / (1.0 + rs);
           }
        }

      int last = n - 1;
      if(ema_f[last] == EMPTY_VALUE || ema_s[last] == EMPTY_VALUE ||
         atr[last] == EMPTY_VALUE || rsi[last] == EMPTY_VALUE ||
         atr[last] <= 0.0 || close[last] <= 0.0)
         return false;

      features[0] = close[last] / close[last - 1] - 1.0;                       // ret1
      features[1] = (n > 3) ? close[last] / close[last - 3] - 1.0 : EMPTY_VALUE; // ret3
      features[2] = (ema_f[last] - ema_s[last]) / atr[last];                   // ema_gap
      features[3] = (rsi[last] - 50.0) / 50.0;                                 // rsi_centered
      features[4] = atr[last] / close[last];                                   // atr_pct
      features[5] = (close[last] - open[last]) / atr[last];                    // body_atr
      return true;
     }
  };
//+------------------------------------------------------------------+
