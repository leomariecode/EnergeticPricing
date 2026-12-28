"""Which variables, how much history and which model for the PRICE?

Each month is predicted by a model trained on the past only, with wind and solar output
estimated by model 1 (also trained on the past only). Choices are made on VALID (Jul 2024 -
Dec 2025); TEST (2026) only gives the final score.

A configuration reads MODEL:history:target:blocks:retraining, for example
    LightGBM:2017:price:base+gas2+nuclear:M
- history: first training year; suffix x = without the crisis (Sep 2021 - Dec 2022)
- target: price, or diff (price minus the price of the day before at the same hour)
- blocks: see BLOCKS
- retraining: M (every month) or W (every week)

    python -u experiments/run_price_models.py CONFIG [CONFIG ...]           # choice
    python -u experiments/run_price_models.py --final CONFIG [CONFIG ...]   # 2026 score
"""
from __future__ import annotations

import argparse
import time

import run_output_models as rom  # also sets the working directory and encoding
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.data import loader
from src.models import price
from src.models.price import DAY, FEATURES as F

END = rom.END
CACHE = loader.CACHE_DIR
CRISIS = ("2021-09-01", "2022-12-31")
METEO = loader.METEO_VARS

BLOCKS = {
    "base": F["Supply and demand"] + F["Hour to hour"] + ["gas_price", "price_lag_1d", "price_lag_7d"] + F["Calendar"],
    "oldwind": [],  # like base, but wind output estimated from the old wind (10 m, prefectures)
    "weatherFR": METEO,
    "weatherReg": None,  # 5 variables x 13 regions
    "weatherDep": None,  # 5 variables x 96 départements
    "capacity": F["Installed capacity"],
    "nuclear": F["Nuclear"],
    # Planned outages: their extensions leak a little (see loader).
    "outages": ["nuclear_planned_unavail", "nuclear_unavail_delta_1d", "thermal_residual"],
    "gas2": ["gas_d1", "gas_d7", "gas_d28"],
    "d1": F["Since the day before"],
    "prices2": ["p1_mean", "p1_min", "p1_max", "p1_last", "price_lag_2d", "price_mean7"],
    "neg": ["renewable_share", "is_bridge", "solar_x_offday", "neg_hours_d1", "neg_hours_d7", "p1_min"],
}


def weather() -> pd.DataFrame:
    """Forecast weather (observed before 2024): France (population-weighted), regions, départements."""
    path = CACHE / f"price_weather_{END}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    parts = []
    for y in range(2017, 2027):
        lo, hi = max(f"{y}-01-01", "2017-10-01"), min(f"{y}-12-31", END)
        d = loader.load_meteo_known(lo, hi)
        wide = d.pivot(index="time", columns="code", values=METEO).astype("float32")
        meta = d.drop_duplicates("code").set_index("code")
        out = {}
        for v in METEO:
            w = meta["population"].reindex(wide[v].columns).astype(float)
            out[v] = (wide[v] * w).sum(axis=1) / w.sum()
            for reg, codes in meta["region"].groupby(meta["region"]):
                out[f"{v}__R{reg}"] = wide[v][codes.index].mean(axis=1)
            for code in wide[v].columns:
                out[f"{v}__{code}"] = wide[v][code]
        parts.append(pd.DataFrame(out).astype("float32"))
    out = pd.concat(parts)
    out.to_parquet(path)
    return out


def old_wind(index) -> pd.Series:
    """Wind output estimated from 10 m wind at prefectures (previous model)."""
    x, x_obs = rom.inputs_since_2015(), rom.inputs_since_2015("observed")
    y = loader.load_renewable_generation(rom.START, END).set_index("time")["wind_actual"].reindex(x.index)
    # Before March 2024 there is no archived forecast: no rescaling possible.
    return pd.concat([rom.walk_forward(x, x_obs, y, "wind", "LightGBM", 2016, prep, w, 30.0)
                      for w, prep in ((("2017-10-01", "2024-02-29"), "r"), (("2024-03-01", END), "mr"))]).reindex(index)


def table(wind10m: bool = False, outages: bool = False) -> pd.DataFrame:
    """One row per hour: the variables of the final model, and all those tested."""
    s = price.load_series(END)
    if wind10m:
        s["wind_estimate"] = old_wind(s.index)
    t = price.add_features(s)
    day, ago = t.index.normalize(), lambda c, n: t[c].reindex(t.index - n * DAY).set_axis(t.index)

    # "neg" block: signs of negative prices.
    t["renewable_share"] = (t["wind_estimate"] + t["solar_estimate"]) / t["load_forecast"]
    holiday = lambda d: d.date() in price._FR_HOLIDAYS
    bridge = {d: not holiday(d) and ((d.day_of_week == 4 and holiday(d - DAY)) or (d.day_of_week == 0 and holiday(d + DAY)))
              for d in day.unique()}
    t["is_bridge"] = day.map(bridge).astype(int)
    t["solar_x_offday"] = t["solar_estimate"] * ((t["is_weekend"] == 1) | (t["is_bridge"] == 1))
    neg = (t["price"] <= 0).where(t["price"].notna()).astype(float).groupby(day).sum(min_count=1)
    for n in (1, 7):
        t[f"neg_hours_d{n}"] = neg.reindex(day - n * DAY).to_numpy()

    if outages:
        u = loader.load_nuclear_features(price.GAS_START, END).set_index("time")["nuclear_planned_unavail"]
        t["nuclear_planned_unavail"] = u.reindex(t.index)
        t["nuclear_unavail_delta_1d"] = t["nuclear_planned_unavail"] - ago("nuclear_planned_unavail", 1)
        available = t["nuclear_gen_d2"] - (t["nuclear_planned_unavail"] - ago("nuclear_planned_unavail", 2))
        t["thermal_residual"] = t["net_load_estimate"] - available
    return t.join(weather()).loc[price.GAS_START:]


def columns(t: pd.DataFrame, blocks: str) -> list[str]:
    cols = []
    for b in blocks.split("+"):
        if b == "weatherReg":
            cols += [c for c in t if "__R" in c]
        elif b == "weatherDep":
            cols += [c for c in t if "__" in c and "__R" not in c]
        else:
            cols += BLOCKS[b]
    missing = [c for c in cols if c not in t]
    if missing:
        raise ValueError(f"missing variables: {missing}")
    return list(dict.fromkeys(cols))


def make(name: str, cols: list[str]):
    if name in ("LightGBM_small", "LightGBM_large"):  # effect of model size
        n, leaves = {"LightGBM_small": (500, 31), "LightGBM_large": (1500, 63)}[name]
        return price.make("LightGBM").set_params(n_estimators=n, num_leaves=leaves)
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.5, max_samples=0.5, random_state=42, n_jobs=-1))
    if name == "Ridge":
        return rom.make("Ridge", cols)
    return price.make(name)


def walk_forward(t: pd.DataFrame, spec: str, window) -> pd.Series:
    # "A&B&C:..." = average forecast of several models, same settings.
    names, rest = spec.split(":", 1)
    if "&" in names:
        return sum(walk_forward(t, f"{n}:{rest}", window) for n in names.split("&")) / len(names.split("&"))
    name, since, target, blocks, freq = spec.split(":")
    cols = columns(t, blocks)
    ref = t["price_lag_1d"] if target == "diff" else pd.Series(0.0, index=t.index)
    y = t["price"] - ref
    usable = y.notna() & (t.index >= f"{since.rstrip('x')}-01-01")
    if since.endswith("x"):
        usable &= (t.index < CRISIS[0]) | (t.index >= pd.Timestamp(CRISIS[1]) + pd.Timedelta(days=1))
    end = pd.Timestamp(window[1]) + pd.Timedelta(days=1)
    starts = pd.date_range(window[0], window[1], freq={"M": "MS", "W": "7D"}[freq])
    preds = []
    for m0, m1 in zip(starts, [*starts[1:], end]):
        tr, te = usable & (t.index < m0), (t.index >= m0) & (t.index < m1) & ref.notna()
        model = make(name, cols).fit(t.loc[tr, cols], y[tr])
        preds.append(pd.Series(model.predict(t.loc[te, cols]) + ref[te], index=t.index[te]))
    return pd.concat(preds)


def score(y: pd.Series, p: pd.Series, best: pd.Series | None = None) -> dict:
    out = price.scores(y, p)
    if best is not None:
        # MAE gap with the reference and its uncertainty (one-week blocks).
        d = ((p - y).abs() - (best - y).abs()).dropna()
        weekly = d.groupby(d.index.to_period("W")).mean()
        out |= {"MAE_gap": d.mean(), "uncertainty": weekly.std() / np.sqrt(len(weekly))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    t = table(outages=any("outages" in c for c in a.configs))
    t_old = None
    window, out = (rom.TEST, "price_models_test2026") if a.final else (rom.VALID, "price_models_valid")
    csv, pq = rom.OUT / f"{out}.csv", rom.OUT / f"{out}.parquet"
    preds = pd.read_parquet(pq) if pq.exists() else pd.DataFrame({
        "actual": t["price"], "day_before": t["price_lag_1d"], "week_before": t["price_lag_7d"]}).loc[window[0]:window[1]]
    y = preds["actual"]
    ref = "LightGBM:2017:price:base:M"
    for spec in a.configs:
        if spec not in preds:
            t0, src = time.time(), t
            if "oldwind" in spec:
                t_old = src = table(wind10m=True) if t_old is None else t_old
            preds[spec] = walk_forward(src, spec, window)
            preds.to_parquet(pq)
            secs = time.time() - t0
        else:
            secs = float("nan")
        r = score(y, preds[spec], preds.get(ref))
        print(f"{spec:62s} MAE {r['MAE']:.2f}  RMSE {r['RMSE']:.1f}  rank {r['day_rank']:.3f}  neg {r['MAE_neg_price']:.1f}"
              f"  vs base {r.get('MAE_gap', np.nan):+.2f} ± {r.get('uncertainty', np.nan):.2f}  ({secs:.0f}s)")
    rows = [{"config": c, **score(y, preds[c], preds.get(ref))} for c in preds if c != "actual"]
    pd.DataFrame(rows).sort_values("MAE").round(3).to_csv(csv, index=False)
    print(pd.DataFrame(rows[:2]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
