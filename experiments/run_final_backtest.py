"""Replays 2026 with the shipped program (EnergyMarket), exactly as in real life.

Writes the hourly predictions, the scores and the share of each group of variables used by
the report (reports/build_report.py).

    python -u experiments/run_final_backtest.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

import pandas as pd

from src.market.market import EnergyMarket
from src.models import price

START, END = "2026-01-01", "2026-12-25"
OUT = ROOT / "experiments" / "results"


def main():
    market = EnergyMarket()
    market.initialize(END)
    d = market.backtest(START, END, plot=False)
    d["day_before"] = market.features["price_lag_1d"].reindex(d.index)
    d.to_parquet(OUT / "final_backtest_2026.parquet")
    scores = pd.DataFrame({c: price.scores(d["actual"], d[c]) for c in ("predicted", "day_before")}).T
    scores.round(3).to_csv(OUT / "final_backtest_2026.csv")
    print(scores.round(3).to_string())
    market.learn()
    share = market.model.importance()
    share.round(4).rename("share").to_csv(OUT / "variable_groups.csv")
    print(share.round(3).to_string())


if __name__ == "__main__":
    main()
