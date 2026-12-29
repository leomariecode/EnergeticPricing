"""How to forecast the price of each quarter-hour?

    python -u experiments/run_quarter.py select    # choice of the method, Jan - Jun 2026
    python -u experiments/run_quarter.py final X   # method X, Jul - Dec 2026

Prices every 15 minutes only exist since 1 October 2025: three months to start learning, six to
choose, six to score. Everything is retrained every 4 weeks (select) or every week (final).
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
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import neighbours as nb
from src.models import price, quarter as qt

END = "2026-12-25"
SELECT, TEST = ("2026-01-01", "2026-06-30"), ("2026-07-01", END)
OUT = ROOT / "experiments" / "results"
DAY = pd.Timedelta(days=1)
NO_NEIGHBOURS = qt.COLUMNS
ALL = qt.COLUMNS + [f"{k}_{c}" for c in nb.COUNTRIES for k in ("slope", "gap")]
PAST_SLOPE = ["slope_price_1d", "slope_price_7d"]
PRICE_SLOPE = ["slope_forecast", "next_forecast", "prev_forecast", "forecast"]
SMALL = ["quarter", "hour", "gap_1d", "gap_7d", "gap_mean7", "gap_mean28", "load_gap", "net_gap", "net_slope"]


class Ridge:
    """One linear model per quarter-hour and per hour would be too many: products with the position."""

    def _x(self, d, cols):
        x = d[[c for c in cols if c not in ("quarter", "hour", "day_of_week", "day_of_year")]].copy()
        position = (d["quarter"] - 1.5) / 4
        for c in x.columns:
            if "gap" not in c or c == "gap_size_1d":
                x[c] = x[c] * position
        return x.fillna(0.0)

    def fit(self, d, y, cols):
        self.cols = cols
        self.m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 11))).fit(self._x(d, cols), y)
        return self

    def predict(self, d):
        return self.m.predict(self._x(d, self.cols))


class Trees:
    def __init__(self, *models):
        self.models = models

    def fit(self, d, y, cols):
        self.cols = cols
        for m in self.models:
            m.fit(d[cols], y)
        return self

    def predict(self, d):
        return np.mean([m.predict(d[self.cols]) for m in self.models], axis=0)


class Average:
    def __init__(self, *parts):
        self.parts = parts

    def fit(self, d, y, cols):
        for p in self.parts:
            p.fit(d, y, cols)
        return self

    def predict(self, d):
        return np.mean([p.predict(d) for p in self.parts], axis=0)


GAP_MODELS = {
    "ridge": (Ridge, ALL),
    "lgbm_small": (lambda: Trees(qt.make()), SMALL),
    "lgbm": (lambda: Trees(qt.make()), ALL),
    "lgbm_no_neighbours": (lambda: Trees(qt.make()), NO_NEIGHBOURS),
    "lgbm_l1": (lambda: Trees(qt.make("regression_l1")), ALL),
    "lgbm_2": (lambda: Trees(qt.make(), qt.make("regression_l1")), ALL),
    "lgbm_big": (lambda: Trees(qt.make(leaves=63, trees=800)), ALL),
    "lgbm_2_no_neighbours": (lambda: Trees(qt.make(), qt.make("regression_l1")), NO_NEIGHBOURS),  # shipped: qt.GapModel
    "lgbm_2_past_slope": (lambda: Trees(qt.make(), qt.make("regression_l1")), NO_NEIGHBOURS + PAST_SLOPE),
    "lgbm_2_price_slope": (lambda: Trees(qt.make(), qt.make("regression_l1")), NO_NEIGHBOURS + PAST_SLOPE + PRICE_SLOPE),
    "lgbm_2+ridge": (lambda: Average(Trees(qt.make(), qt.make("regression_l1")), Ridge()), ALL),
}


def add_neighbours(t, hourly):
    """Slope and quarter-hour gap of the residual load of each neighbour (GB load is hourly)."""
    for c in nb.COUNTRIES:
        net, position = hourly[f"net_{c}"].asfreq("h"), (t["quarter"] - 1.5) / 4
        t[f"slope_{c}"] = qt.spread(qt.slope(net), t.index)
        if c == "GB":
            t[f"gap_{c}"] = position * t[f"slope_{c}"]
            continue
        load = nb.load_load_forecast(c, "2025-09-15", END, "15min").set_index("time")["load_forecast"].reindex(t.index)
        h = load.groupby(load.index.floor("h")).mean()
        renewables = qt.spread(qt.slope(h), t.index) - t[f"slope_{c}"]
        t[f"gap_{c}"] = qt.gap(load) - position * renewables


def price_slopes(t, real, forecast):
    """Change per hour of the hourly price: the day before, a week before, and as forecast."""
    hour = t.index.floor("h")
    real, forecast = (s.reindex(pd.date_range(s.index[0], s.index[-1], freq="h")) for s in (real, forecast))
    for n in (1, 7):
        t[f"slope_price_{n}d"] = qt.slope(real).reindex(hour - n * DAY).to_numpy()
    t["next_forecast"] = qt.spread(qt.step_next(forecast), t.index)
    t["prev_forecast"] = qt.spread(forecast - forecast.shift(1), t.index)
    t["slope_forecast"] = t[["next_forecast", "prev_forecast"]].mean(axis=1)
    t["forecast"] = forecast.reindex(hour).to_numpy()


def steps(period, every):
    stop = pd.Timestamp(period[1]) + DAY
    starts = pd.date_range(*period, freq=every)
    return zip(starts, [*starts[1:], stop])


def gap_forecast(t, period, every, name) -> pd.Series:
    make, cols = GAP_MODELS[name]
    parts = []
    for m0, m1 in steps(period, every):
        tr = t[(t.index >= pd.Timestamp(qt.QUARTER_START) + DAY) & (t.index < m0) & t["gap"].notna()]
        te = t[(t.index >= m0) & (t.index < m1)]
        parts.append(pd.Series(make().fit(tr, tr["gap"], cols).predict(te), te.index))
    return qt.gap(pd.concat(parts))  # the four gaps of an hour add up to zero


def direct_forecast(t, hourly, period, every, since) -> pd.Series:
    """A single price model at 15 minutes: variables of the hourly model + those of the gap model."""
    extra = [c for c in ALL if c not in price.COLUMNS]
    h = hourly[price.COLUMNS]
    recent = h.reindex(t.index.floor("h")).set_axis(t.index).join(t[extra + ["price"]])
    old = hourly.loc[since:pd.Timestamp(qt.QUARTER_START) - pd.Timedelta(hours=1), price.COLUMNS + ["price"]]
    parts = []
    for m0, m1 in steps(period, every):
        tr = recent[(recent.index >= qt.QUARTER_START) & (recent.index < m0) & recent["price"].notna()]
        if len(old):  # one hourly price counts as four quarter-hours
            tr = pd.concat([old[old["price"].notna()], tr])
        w = np.where(tr.index < qt.QUARTER_START, 4.0, 1.0)
        te = recent[(recent.index >= m0) & (recent.index < m1)]
        cols = price.COLUMNS + extra
        parts.append(pd.Series(np.mean([price.make(n).fit(tr[cols], tr["price"], sample_weight=w).predict(te[cols])
                                        for n in price.PriceModel.NAMES], axis=0), te.index))
    return pd.concat(parts)


def interval(diff) -> str:
    """Mean difference with a 95% interval (weekly blocks)."""
    weeks = [g.to_numpy() for _, g in diff.dropna().groupby(pd.Grouper(freq="7D")) if len(g)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean() for _ in range(2000)]
    return f"{diff.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"


def score(name, y, p, flat) -> dict:
    d = pd.DataFrame({"y": y, "p": p, "flat": flat}).dropna()
    gap_y, gap_p = qt.gap(d["y"]), qt.gap(d["p"])
    rank = d.groupby(d.index.normalize()).apply(lambda g: g.y.corr(g.p, method="spearman")).mean()
    return {"method": name, "MAE": (d.p - d.y).abs().mean(), "RMSE": ((d.p - d.y) ** 2).mean() ** 0.5,
            "gap_MAE": (gap_p - gap_y).abs().mean(), "gap_R2": 1 - ((gap_p - gap_y) ** 2).sum() / (gap_y ** 2).sum(),
            "day_rank": rank, "vs_flat": interval((d.p - d.y).abs() - (d.flat - d.y).abs()), "n": len(d)}


def main():
    hourly = price.add_features(price.load_series(END))
    t = qt.add_features(qt.load_quarters(END), hourly)
    # Hourly forecasts already made out of sample by the shipped model.
    hp = pd.read_parquet(OUT / "final_backtest_2026.parquet")["predicted"]
    add_neighbours(t, hourly)
    # Hourly forecasts for the last three months of 2025: training needs them.
    before = pd.read_parquet(OUT / "neighbours_select.parquet")["net+d1"].loc["2025-10-01":]
    price_slopes(t, hourly["price"], pd.concat([before, hp]))
    period, every, names = (SELECT, "28D", sys.argv[2:] or list(GAP_MODELS)) if sys.argv[1] == "select" else (TEST, "7D", sys.argv[2:])
    y = t["price"].loc[slice(*period)]
    flat = hp.reindex(y.index.floor("h")).set_axis(y.index)
    preds = {"flat": flat, "yesterday": t["price"].reindex(y.index - DAY).set_axis(y.index),
             "gap of the day before": flat + t["gap_1d"].reindex(y.index).fillna(0),
             "mean gap over 28 days": flat + t["gap_mean28"].reindex(y.index).fillna(0)}
    rows = [score(n, y, p, flat) for n, p in preds.items()]
    path = OUT / f"quarter_{'select' if sys.argv[1] == 'select' else '2026'}.csv"
    if sys.argv[1] == "select" and len(sys.argv) > 2:  # partial run: keep the full table
        path = path.with_stem("quarter_select_part")

    def add(n, p):
        preds[n] = p
        rows.append(score(n, y, p, flat))
        pd.DataFrame(rows).round(3).to_csv(path, index=False)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()})

    print(pd.DataFrame(rows).round(3).to_string())
    for n in names:
        if n in GAP_MODELS:
            add(n, flat + gap_forecast(t, period, every, n))
    if len(sys.argv) == 2 or "direct" in names:
        add("direct since Oct 2025", direct_forecast(t, hourly, period, every, qt.QUARTER_START))
        add("direct since 2017", direct_forecast(t, hourly, period, every, price.GAS_START))
    pd.DataFrame(preds).to_parquet(path.with_suffix(".parquet"))


if __name__ == "__main__":
    main()
