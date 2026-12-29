"""Do the wind, sun and load of the neighbouring countries improve the French price forecast?

    python -u experiments/run_neighbours.py output    # error of the wind / solar / load models
    python -u experiments/run_neighbours.py select    # choice of variables, Jul 2024 - Dec 2025
    python -u experiments/run_neighbours.py final X   # variant X against the current model, 2026

Retrained every 4 weeks for the selection, every week for the final score.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

import numpy as np
import pandas as pd

from src.data import neighbours as nb
from src.models import neighbours, price

END = "2026-12-25"
SELECT, TEST = ("2024-07-01", "2025-12-31"), ("2026-01-01", END)
OUT = ROOT / "experiments" / "results"
C = nb.COUNTRIES
BASE = [c for b, cols in price.FEATURES.items() if b != "Neighbours" for c in cols]  # without neighbours
VARIANTS = {
    "today": [],
    "wind_solar": [f"{k}_{c}" for c in C for k in ("wind", "solar")],
    "net": [f"net_{c}" for c in C],
    "net_d1": [f"net_{c}_d1" for c in C],
    "net+d1": [f"net_{c}{s}" for c in C for s in ("", "_d1")],
    "sum+d1": ["net_all", "net_all_d1"],
    "net+d1+sum": [f"net_{c}{s}" for c in ("all", *C) for s in ("", "_d1")],
}


def features() -> pd.DataFrame:
    net = neighbours.load_net(END)
    net["net_all"] = net[[f"net_{c}" for c in C]].sum(axis=1, min_count=len(C))
    before = net["net_all"].reindex(net.index - pd.Timedelta(days=1)).set_axis(net.index)
    net["net_all_d1"] = net["net_all"] - before
    f = price.add_features(price.load_series(END))
    return f.join(net[[c for c in net if c not in f]])


def gain(real, base, new) -> str:
    """Change in mean error, with a 95% interval (weekly blocks)."""
    diff = ((new - real).abs() - (base - real).abs()).dropna()
    weeks = [g.to_numpy() for _, g in diff.groupby(pd.Grouper(freq="7D")) if len(g)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def output():
    rows = []
    for c in C:
        e = neighbours.estimate(c, END)
        a = nb.load_actual(c, "2015-01-01", END).set_index("time").reindex(e.index)
        if "load_estimate" not in e:
            e["load_estimate"] = nb.load_load_forecast(c, "2017-10-01", END).set_index("time")["load_forecast"].reindex(e.index)
        for period, (lo, hi) in {"2018-2023": ("2018-01-01", "2023-12-31"), "2024-07..2025-12": SELECT, "2026": TEST}.items():
            for k in ("wind", "solar", "load"):
                p, y = e[f"{k}_estimate"].loc[lo:hi], a[f"{k}_actual"].loc[lo:hi]
                rows.append({"country": c, "source": k, "period": period, "mean_mw": round(y.mean()),
                             "error_pct": round(100 * (p - y).abs().mean() / y.mean(), 1),
                             "bias_pct": round(100 * (p - y).mean() / y.mean(), 1),
                             "missing_h": int(p.isna().sum())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "neighbours_output.csv", index=False)
    print(t.to_string(index=False))


def compare(f, period, names, every, path):
    rows, preds = [], {}
    y = f["price"].loc[slice(*period)]
    for n in names:
        preds[n] = price.walk_forward(f, *period, every, BASE + VARIANTS[n])
        s = price.scores(y, preds[n])
        rows.append({"variant": n, "variables": len(BASE) + len(VARIANTS[n]),
                     **{k: round(s[k], 3) for k in ("MAE", "RMSE", "R2", "day_rank", "MAE_neg_price")},
                     "vs_today": gain(y, preds["today"], preds[n])})
        print(rows[-1])
        pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(preds).to_parquet(path.with_suffix(".parquet"))


if __name__ == "__main__":
    if sys.argv[1] == "output":
        output()
    elif sys.argv[1] == "select":
        compare(features(), SELECT, VARIANTS, "28D", OUT / "neighbours_select.csv")
    else:
        compare(features(), TEST, ["today", *sys.argv[2:]], "7D", OUT / "neighbours_2026.csv")
