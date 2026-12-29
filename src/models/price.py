"""Model 2: estimated output + load + neighbours + gas + past prices -> day-ahead price (EUR/MWh).

Average of three models trained on the same 45 variables: LightGBM (squared error),
LightGBM (absolute error) and XGBoost. Everything that goes in is known before the auction
at noon the day before.
"""
from __future__ import annotations

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data import loader
from src.data.neighbours import COUNTRIES
from src.models import neighbours
from src.models.renewables import estimate_output

GAS_START = "2017-10-23"  # first available gas price: start of training
DAY = pd.Timedelta(days=1)
_FR_HOLIDAYS = holidays.country_holidays("FR")

FEATURES = {
    "Supply and demand": ["load_forecast", "wind_estimate", "solar_estimate", "net_load_estimate"],
    "Hour to hour": ["load_grad", "wind_grad", "solar_grad", "net_load_grad"],
    "Since the day before": ["load_d1", "wind_d1", "solar_d1", "net_load_d1"],
    "Past prices": ["price_lag_1d", "price_lag_2d", "price_lag_7d", "price_mean7",
                    "p1_mean", "p1_min", "p1_max", "p1_last"],
    "Gas": ["gas_price", "gas_d1", "gas_d7", "gas_d28"],
    "Nuclear": ["nuclear_gen_d2", "nuclear_gen_d2_trend"],
    "Installed capacity": ["solar_capacity_total", "wind_capacity_total"],
    "Calendar": ["hour", "day_of_week", "month", "day_of_year", "is_weekend",
                   "hour_sin", "hour_cos", "month_sin", "month_cos"],
    # Residual load (load - wind - solar) of Germany, Great Britain, Spain and Italy.
    "Neighbours": [f"net_{c}{s}" for c in COUNTRIES for s in ("", "_d1")],
}
COLUMNS = [c for block in FEATURES.values() for c in block]


# ----------------------------------------------------------------------
# Variables
# ----------------------------------------------------------------------
def load_series(end: str) -> pd.DataFrame:
    """National series, one row per hour up to `end` included (no price if not published yet)."""
    # 13 spare days: the first hour needs the prices of the week before.
    first = f"{pd.Timestamp(GAS_START) - 13 * DAY:%Y-%m-%d}"
    d = estimate_output(end).loc[first:]
    for s in (loader.load_entsoe_data(first, end), loader.load_entsoe_forecasts(first, end),
              loader.load_gas_price(first, end), loader.load_nuclear_features(GAS_START, end, outages=False)):
        d = d.join(s.set_index("time"))
    return d.join(neighbours.load_net(end)[[f"net_{c}" for c in COUNTRIES]])


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Adds all the variables of COLUMNS to load_series()."""
    t = d.copy()
    idx, day = t.index, t.index.normalize()

    def ago(col, days):
        # Same hour, `days` days earlier (joined on the date: robust to gaps).
        return t[col].reindex(idx - days * DAY).set_axis(idx)

    # What dispatchable plants have to supply.
    t["net_load_estimate"] = t["load_forecast"] - t["wind_estimate"] - t["solar_estimate"]
    consecutive = idx.to_series().diff() <= pd.Timedelta(hours=1)
    for name, col in (("load", "load_forecast"), ("wind", "wind_estimate"),
                      ("solar", "solar_estimate"), ("net_load", "net_load_estimate")):
        t[f"{name}_grad"] = t[col].diff().where(consecutive)
        # The day-before price already contains the rest: only the change is new.
        t[f"{name}_d1"] = t[col] - ago(col, 1)
    for c in COUNTRIES:
        t[f"net_{c}_d1"] = t[f"net_{c}"] - ago(f"net_{c}", 1)
    for n in (1, 7, 28):
        t[f"gas_d{n}"] = t["gas_price"] - ago("gas_price", n)

    # Prices of the day before: published on D-2, hence known at the auction.
    for n in (1, 2, 7):
        t[f"price_lag_{n}d"] = ago("price", n)
    t["price_mean7"] = sum(ago("price", n) for n in range(1, 8)) / 7
    daily = t["price"].groupby(day).agg(["mean", "min", "max", "last"])
    daily.index += DAY
    for c in daily:
        t[f"p1_{c}"] = daily[c].reindex(day).to_numpy()

    t["hour"], t["day_of_week"] = idx.hour, idx.day_of_week
    t["month"], t["day_of_year"] = idx.month, idx.day_of_year
    off = {x: x.day_of_week >= 5 or x.date() in _FR_HOLIDAYS for x in day.unique()}
    t["is_weekend"] = day.map(off).astype(int)
    t["hour_sin"], t["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    t["month_sin"], t["month_cos"] = np.sin(2 * np.pi * idx.month / 12), np.cos(2 * np.pi * idx.month / 12)
    return t


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def make(name: str):
    if name in ("LightGBM", "LightGBM_L1"):
        return lgb.LGBMRegressor(
            n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=50, colsample_bytree=0.8,
            subsample=0.8, subsample_freq=1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
            objective="regression_l1" if name == "LightGBM_L1" else "regression")
    if name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=7, min_child_weight=20, colsample_bytree=0.8,
            subsample=0.8, reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=-1)
    raise ValueError(name)


class PriceModel:
    """Average of the three models. fit() only uses hours earlier than `before`."""

    NAMES = ("LightGBM", "LightGBM_L1", "XGBoost")

    def __init__(self, columns=None):
        self.columns = list(columns or COLUMNS)

    def fit(self, features: pd.DataFrame, before) -> "PriceModel":
        self.before = pd.Timestamp(before)
        d = features[(features.index >= GAS_START) & (features.index < self.before) & features["price"].notna()]
        if d.empty:
            raise ValueError(f"No known price before {self.before:%Y-%m-%d}.")
        self.models = {n: make(n).fit(d[self.columns], d["price"]) for n in self.NAMES}
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        p = [m.predict(features[self.columns]) for m in self.models.values()]
        return pd.Series(np.mean(p, axis=0), index=features.index, name="predicted")

    def importance(self) -> pd.Series:
        """Share of each group of variables in the gain of the two LightGBM models (sums to 1)."""
        gain = 0
        for n in ("LightGBM", "LightGBM_L1"):
            g = self.models[n].booster_.feature_importance("gain")
            gain = gain + pd.Series(g / g.sum(), index=self.columns) / 2
        return pd.Series({b: gain[c].sum() for b, c in FEATURES.items()}).sort_values(ascending=False)


def walk_forward(features: pd.DataFrame, start, end, every: str = "7D", columns=None) -> pd.Series:
    """Predicted prices from start to end, retrained every `every` on the past only."""
    stop = pd.Timestamp(end) + DAY
    starts = pd.date_range(start, end, freq=every)
    preds = []
    for m0, m1 in zip(starts, [*starts[1:], stop]):
        week = features[(features.index >= m0) & (features.index < m1)]
        if len(week):
            preds.append(PriceModel(columns).fit(features, before=m0).predict(week))
    return pd.concat(preds)


def scores(real: pd.Series, pred: pd.Series) -> dict:
    j = pd.DataFrame({"y": real, "p": pred}).dropna()
    e = j.p - j.y
    # Does the forecast rank the hours of a day correctly? (matters for a battery)
    rank = j.groupby(j.index.normalize()).apply(lambda g: g.y.corr(g.p, method="spearman"))
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "bias": e.mean(),
            "R2": 1 - (e ** 2).sum() / ((j.y - j.y.mean()) ** 2).sum(),
            "day_rank": rank.mean(), "MAE_neg_price": e[j.y <= 0].abs().mean(), "n": len(j)}
