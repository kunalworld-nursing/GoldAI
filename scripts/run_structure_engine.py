"""Run the market structure engine on real XAUUSD data: output block and chart."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader as dl
from src import market_structure as ms
from src.config import load_config


def main() -> int:
    cfg = load_config("configs/base.json")
    bars = dl.load_m15_csv(os.path.join(cfg["data"]["processed_dir"], "xauusd_m15.csv"))
    mcfg = ms.MSConfig()
    out = ms.analyse_multi_timeframe(bars, mcfg)
    payload = {"as_of": str(bars["time"].iloc[-1]), "bars": int(len(bars)),
               "config": mcfg.to_dict(), "output": out}
    with open("reports/structure_engine.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
        fh.write("\n")

    print("market structure, as of", payload["as_of"])
    for k in ("h4_structure", "h1_structure", "m15_structure", "m5_structure", "final_bias",
              "bias_driver", "trend_strength", "structure_confidence", "alignment_score",
              "market_condition", "trade_permission"):
        print(f"  {k:22s} {out[k]}")
    print("  last_bos              ", out["last_bos"])
    print("  last_choch            ", out["last_choch"])

    # annotated chart on the last stretch of M15
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 320
    sub = bars.iloc[-n:].reset_index(drop=True)
    series = ms.structure_series(sub, mcfg, "15M")
    highs, lows = series.attrs["swings_high"], series.attrs["swings_low"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(sub))
    ax.plot(x, sub["close"], lw=0.8, color="black", label="M15 close")
    for s in highs:
        ax.scatter(s.index, s.price, marker="v", color="red", s=28, zorder=3)
        ax.annotate("SH", (s.index, s.price), textcoords="offset points", xytext=(0, 6),
                    fontsize=7, color="red")
    for s in lows:
        ax.scatter(s.index, s.price, marker="^", color="green", s=28, zorder=3)
        ax.annotate("SL", (s.index, s.price), textcoords="offset points", xytext=(0, -12),
                    fontsize=7, color="green")
    for i, row in series.iterrows():
        if row["bos_dir"] != 0:
            ax.axvline(i, color="blue", alpha=0.35, lw=0.8)
            ax.annotate("BOS", (i, sub["high"].iloc[i]), fontsize=7, color="blue",
                        rotation=90, va="bottom")
        if row["choch_dir"] != 0:
            ax.axvline(i, color="purple", alpha=0.5, lw=1.0)
            ax.annotate("CHoCH", (i, sub["low"].iloc[i]), fontsize=7, color="purple",
                        rotation=90, va="top")
    st = ms.analyse_timeframe(sub, mcfg, "15M")
    ax.set_title(f"M15 structure: {st.structure}, {st.market_condition}, "
                 f"permission {st.trade_permission}  (SH = swing high, SL = swing low)")
    ax.set_ylabel("XAUUSD")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("reports/structure_engine.png", dpi=130)
    print("wrote reports/structure_engine.png and reports/structure_engine.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
