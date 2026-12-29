"""Model 3: price of each quarter-hour, from the hourly price of price.py.

The market has only been priced every 15 minutes since 1 October 2025: too short to learn price
levels again. The hourly model keeps its history since 2017, and this one only learns the gap
between each quarter-hour and the mean of its hour:

    quarter-hour price = predicted hourly price + predicted gap

The four gaps of an hour add up to zero, so the hourly forecast is unchanged.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import loader

QUARTER_START = "2025-10-01"  # first day priced every 15 minutes
FIRST_DAY = pd.Timestamp("2025-11-01")  # one month to learn from
DAY, QUARTER = pd.Timedelta(days=1), pd.Timedelta(minutes=15)

FEATURES = {
    "Calendar": ["quarter", "hour", "day_of_week", "day_of_year", "is_weekend"],
    "Past gaps": ["gap_1d", "gap_2d", "gap_7d", "gap_mean7", "gap_mean28", "gap_size_1d"],
    "Within the hour": ["load_gap", "load_next", "load_prev"],
    "Hour to hour": ["solar_slope", "wind_slope", "net_slope", "net_next", "net_prev", "net_gap"],
    "Level": ["net_load_estimate", "solar_estimate", "gas_price"],
}
COLUMNS = [c for block in FEATURES.values() for c in block]


def gap(s: pd.Series) -> pd.Series:
    """Difference with the mean of the hour."""
    return s - s.groupby(s.index.floor("h")).transform("mean")


def spread(hourly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Hourly value, repeated for each quarter-hour of `index`."""
    return hourly.reindex(index.floor("h")).set_axis(index)


def step_next(s: pd.Series) -> pd.Series:
    """Change to the next value of the same day. Unknown at the end of the day: at the auction,
    the load forecast stops at midnight."""
    return (s.shift(-1) - s).where(s.index.normalize() == (s.index + (s.index[1] - s.index[0])).normalize())


def slope(hourly: pd.Series) -> pd.Series:
    """Change per hour, centred on the hour (one-sided at the end of the day)."""
    return pd.concat([step_next(hourly), hourly - hourly.shift(1)], axis=1).mean(axis=1)


# ----------------------------------------------------------------------
# Variables
# ----------------------------------------------------------------------
def load_quarters(end: str) -> pd.DataFrame:
    """'price' (if known) and 'load_forecast' every 15 minutes, up to `end` included."""
    first = f"{pd.Timestamp(QUARTER_START) - DAY:%Y-%m-%d}"
    index = pd.date_range(first, pd.Timestamp(end) + DAY, freq=QUARTER, inclusive="left").as_unit("ns")
    return pd.DataFrame({
        "price": loader.load_entsoe_data(QUARTER_START, end, "15min").set_index("time")["price"],
        "load_forecast": loader.load_entsoe_forecasts(first, end, "15min").set_index("time")["load_forecast"],
    }).reindex(index)


def add_features(q: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Variables of the gap model. q: load_quarters(); hourly: price.add_features()."""
    idx, days = q.index, q.index.normalize()
    h = hourly.reindex(pd.date_range(idx[0], idx[-1], freq="h"))
    t = pd.DataFrame({"price": q["price"], "gap": gap(q["price"])}, index=idx)
    t["quarter"], t["hour"] = idx.minute // 15, idx.hour
    t["day_of_week"], t["day_of_year"] = idx.day_of_week, idx.day_of_year
    t["is_weekend"] = spread(h["is_weekend"], idx)

    # Same quarter-hour of the days before: these prices are known at the auction.
    past = pd.concat({n: t["gap"].reindex(idx - n * DAY).set_axis(idx) for n in range(1, 29)}, axis=1)
    for n in (1, 2, 7):
        t[f"gap_{n}d"] = past[n]
    t["gap_mean7"], t["gap_mean28"] = past[list(range(1, 8))].mean(axis=1), past.mean(axis=1)
    t["gap_size_1d"] = t["gap"].abs().groupby(days).mean().reindex(days - DAY).to_numpy()

    load, net = q["load_forecast"], h["net_load_estimate"]
    t["load_gap"] = gap(load)
    t["load_next"], t["load_prev"] = step_next(load), load - load.shift(1)
    for name, s in (("solar", h["solar_estimate"]), ("wind", h["wind_estimate"]), ("net", net)):
        t[f"{name}_slope"] = spread(slope(s), idx)
    t["net_next"], t["net_prev"] = spread(step_next(net), idx), spread(net - net.shift(1), idx)
    # Load is forecast every 15 minutes; estimated wind and solar follow a line through the hour.
    position = (t["quarter"] - 1.5) / 4
    t["net_gap"] = t["load_gap"] - position * (t["solar_slope"] + t["wind_slope"])
    for c in FEATURES["Level"]:
        t[c] = spread(h[c], idx)
    return t


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def make(objective: str = "regression", leaves: int = 15, trees: int = 300) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=trees, learning_rate=0.03, num_leaves=leaves, min_child_samples=80, colsample_bytree=0.7,
        subsample=0.8, subsample_freq=1, reg_lambda=5.0, objective=objective, random_state=42, n_jobs=-1, verbose=-1)


class GapModel:
    """Average of two small LightGBM (squared and absolute error). Only uses days before `before`."""

    def fit(self, features: pd.DataFrame, before) -> "GapModel":
        # The first day has no past gap.
        d = features[(features.index >= pd.Timestamp(QUARTER_START) + DAY) & (features.index < pd.Timestamp(before))
                     & features["gap"].notna()]
        self.models = [make(o).fit(d[COLUMNS], d["gap"]) for o in ("regression", "regression_l1")]
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        p = np.mean([m.predict(features[COLUMNS]) for m in self.models], axis=0)
        return gap(pd.Series(p, features.index))  # the four gaps of an hour add up to zero


def walk_forward(features: pd.DataFrame, start, end, every: str = "7D", model=GapModel) -> pd.Series:
    """Predicted gaps from start to end, retrained every `every` on the past only."""
    stop = pd.Timestamp(end) + DAY
    starts = pd.date_range(start, end, freq=every)
    preds = []
    for m0, m1 in zip(starts, [*starts[1:], stop]):
        week = features[(features.index >= m0) & (features.index < m1)]
        preds.append(model().fit(features, before=m0).predict(week))
    return pd.concat(preds)
