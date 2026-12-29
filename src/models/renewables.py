"""Model 1: weather forecast + installed capacity -> solar and wind output (MW).

Two LightGBM models, one per source. Each predicts a ratio rather than MW:

    actual output / (installed capacity x yield over the last 365 days)

because capacity grows every month and decision trees cannot extrapolate a level they have
never seen. The yield compares output with weather, which absorbs slow drifts.

Every month is estimated by models that have only seen the past (see walk_forward), so the
price model learns from estimates that are as imperfect as the live ones.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import loader, wind_sites as ws

HISTORY_START = "2015-01-05"  # first output published by ENTSO-E
TRAIN_START = "2016-01-01"    # 2015 warms up the recent yield
FIRST_MONTH = "2017-10-01"    # first estimated month: gas, hence the price model, starts there
EMBARGO = pd.Timedelta(days=2)  # actual output is published afterwards
KINDS = ("solar", "wind")

# Observed weather provides the history, then the observed / forecast ratio over the common
# period. It adds nothing after these dates: no need to download it.
OBS_END_SOLAR = "2026-11-30"
OBS_END_WIND = "2025-06-30"

# Weight of an hour with forecast weather (since Feb 2024) against one with observed weather:
# only the former looks like live conditions. Chosen on Jul 2024 - Dec 2025.
FORECAST_WEIGHT = {"solar": 1.0, "wind": 30.0}

INPUT_CACHE = loader.CACHE_DIR / "inputs"
ESTIMATE_CACHE = loader.CACHE_DIR / "estimates"
FINAL_AFTER = pd.Timedelta(days=8)  # weather and output are no longer revised after that
DAY = pd.Timedelta(days=1)

WIND_VARS = ["wind_speed_100m", "wind_speed_10m", "wind_gusts_10m", "wind_u", "wind_v", "temperature_2m"]
WIND_SPEEDS = WIND_VARS[:3]


def lgbm() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40, colsample_bytree=0.7,
        subsample=0.8, subsample_freq=1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1)


# ----------------------------------------------------------------------
# Inputs: weather per département, weighted by installed capacity
# ----------------------------------------------------------------------
def renewable_inputs(meteo: pd.DataFrame) -> pd.DataFrame:
    """Rows (hour, département) -> one row per hour: averages for France and per region."""
    d = meteo[["time", "region", "solar_capacity", "wind_capacity"]].copy()
    v = meteo["wind_speed_10m"]
    d["solar_rad"] = meteo["solar_capacity"] * meteo["shortwave_radiation"]
    d["solar_temp"] = meteo["solar_capacity"] * meteo["temperature_2m"]
    d["solar_cloud"] = meteo["solar_capacity"] * meteo["cloud_cover"]
    d["wind_v"] = meteo["wind_capacity"] * v
    d["wind_v3"] = meteo["wind_capacity"] * v ** 3

    nat = d.drop(columns="region").groupby("time").sum()
    out = nat[["solar_capacity", "wind_capacity"]].copy()
    for c in ("solar_rad", "solar_temp", "solar_cloud"):
        out[c] = nat[c] / nat["solar_capacity"]
    for c in ("wind_v", "wind_v3"):
        out[c] = nat[c] / nat["wind_capacity"]

    reg = d.groupby(["time", "region"])[["solar_rad", "solar_capacity", "wind_v", "wind_capacity"]].sum()
    solar = (reg["solar_rad"] / reg["solar_capacity"].where(reg["solar_capacity"] > 0)).unstack()
    wind = (reg["wind_v"] / reg["wind_capacity"].where(reg["wind_capacity"] > 0)).unstack()
    out = out.join(solar.add_prefix("solar_rad_r")).join(wind.add_prefix("wind_v_r"))

    out["wind_v_prev"], out["wind_v_next"] = out["wind_v"].shift(1), out["wind_v"].shift(-1)
    out["hour"], out["day_of_year"] = out.index.hour, out.index.day_of_year
    return out


def weather_inputs(source: str, end: str) -> pd.DataFrame:
    """Inputs since 2015. source: "known" (forecast from Feb 2024, observed before) or "observed".

    Built year by year (10 million rows in total); a completed year is cached.
    """
    load = {"known": loader.load_meteo_known, "observed": loader.load_meteo_all}[source]
    first, last = pd.Timestamp(HISTORY_START), pd.Timestamp(end)
    parts = []
    for y in range(first.year, last.year + 1):
        lo, hi = max(pd.Timestamp(y, 1, 1), first), pd.Timestamp(y, 12, 31)
        path = INPUT_CACHE / f"{source}_{y}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path))
            continue
        # One spare day on each side: some variables look at the neighbouring hour.
        a, b = max(lo - DAY, first), min(hi + DAY, last)
        x = renewable_inputs(loader._attach_installed_capacity(load(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}")))
        x = x[(x.index >= lo) & (x.index < hi + DAY)]
        if last > hi and pd.Timestamp.now() > hi + FINAL_AFTER:
            path.parent.mkdir(parents=True, exist_ok=True)
            x.to_parquet(path)
        parts.append(x)
    return pd.concat(parts).loc[:last + DAY - pd.Timedelta(hours=1)]


def columns(inputs: pd.DataFrame, kind: str) -> list[str]:
    own = [c for c in inputs if c.startswith(f"{kind}_") and c != f"{kind}_capacity"]
    return own + ["hour", "day_of_year"]


# ----------------------------------------------------------------------
# Target and rescaling, computed for month m0 from the past only
# ----------------------------------------------------------------------
def recent_yield(actual: pd.Series, ref: pd.Series, m0: pd.Timestamp) -> pd.Series:
    """Yield over the last 365 days: output / reference. Absorbs slow drifts."""
    past = ref.index < m0 - EMBARGO
    ok = actual.notna() & past & ref.notna()
    num, den = (s.where(ok).rolling("365D", min_periods=24 * 300).sum() for s in (actual, ref))
    # Shifted by the embargo; after the known past, keep the last value.
    return (num / den).where(past).shift(int(EMBARGO / pd.Timedelta(hours=1))).ffill()


def rescale_observed(x: pd.DataFrame, x_obs: pd.DataFrame, kind: str, m0: pd.Timestamp) -> pd.DataFrame:
    """Brings old (observed) weather to the level of forecasts (forecast wind is ~11% weaker)."""
    cols = [c for c in x if c.startswith((f"{kind}_v", f"{kind}_rad", f"{kind}_cloud"))]
    both = (x.index < m0 - EMBARGO) & (x.index >= loader.METEO_FC_START)
    if not both.any():  # no archived forecast yet: nothing to rescale
        return x
    ratio = x.loc[both, cols].mean() / x_obs.reindex(x.index).loc[both, cols].mean()
    x = x.copy()
    old = x.index < loader.METEO_FC_START
    x.loc[old, cols] = x.loc[old, cols] * ratio
    return x


def solar_month(x: pd.DataFrame, x_obs: pd.DataFrame, actual: pd.Series, m0: pd.Timestamp):
    """Variables and reference output (MW) of the solar model."""
    x = rescale_observed(x, x_obs, "solar", m0)
    cap = x["solar_capacity"]
    return x[columns(x, "solar")], cap * recent_yield(actual, cap * x["solar_rad"], m0) * 1000.0


def wind_cube(source: str, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Wind at the 41 points near wind farms: one hour x point table per variable."""
    if source == "forecast":
        d = ws.load_wind_sites(ws.WIND_FC_START, f"{index.max():%Y-%m-%d}", source)
    else:
        d = ws.load_wind_sites(HISTORY_START, OBS_END_WIND, source)
    order = ws.sites()["site"]
    return {v: d.pivot(index="time", columns="site", values=v).reindex(index=index, columns=order) for v in WIND_VARS}


def site_capacity(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Installed capacity (MW) around each point, hour by hour."""
    c, days = ws.site_capacity(), index.normalize()
    return c.reindex(c.index.union(days.unique())).ffill().reindex(days).fillna(0.0).set_axis(index)


def power_curve(v_kmh):
    # Typical wind farm: starts at 3 m/s, full power at 12 m/s, stops around 25 m/s.
    v = v_kmh / 3.6
    return ((v ** 3 - 27) / (12 ** 3 - 27)).clip(0, 1).where(v < 25, 0.0)


def wind_features(obs: dict, fc: dict, cap: pd.DataFrame, m0: pd.Timestamp) -> pd.DataFrame:
    """Wind variables, with observed -> forecast rescaling point by point."""
    idx = cap.index
    is_fc = idx >= ws.WIND_FC_START
    both = is_fc & (idx < m0 - EMBARGO) & obs[WIND_VARS[0]].notna().all(axis=1).to_numpy()
    x = {}
    for v in WIND_VARS:
        o = obs[v]
        if v in WIND_SPEEDS and both.any():
            # No common hour for a variable: leave it as it is.
            o = o * (fc[v][both].mean() / o[both].mean()).fillna(1.0)
        x[v] = fc[v].where(np.repeat(is_fc[:, None], o.shape[1], 1), o)
    share = cap.div(cap.sum(axis=1), axis=0)
    sea = [c for c in cap if c.startswith("M")]
    pc = power_curve(x["wind_speed_100m"])
    out = pd.DataFrame({
        "pc": (pc * share).sum(axis=1, min_count=1),
        "v100": (x["wind_speed_100m"] * share).sum(axis=1, min_count=1),
        "v10": (x["wind_speed_10m"] * share).sum(axis=1, min_count=1),
        "gust": (x["wind_gusts_10m"] * share).sum(axis=1, min_count=1),
        "u": (x["wind_u"] * share).sum(axis=1, min_count=1), "v": (x["wind_v"] * share).sum(axis=1, min_count=1),
        "temp": (x["temperature_2m"] * share).sum(axis=1, min_count=1),
        "pc_sea": (pc[sea] * share[sea]).sum(axis=1), "share_sea": share[sea].sum(axis=1),
        "pc_std": pc.std(axis=1),
    }, index=idx)
    # Neighbouring hours: forecasts mostly miss the timing of fronts.
    for h in (1, 3):
        out[f"pc_m{h}"], out[f"pc_p{h}"] = out["pc"].shift(h), out["pc"].shift(-h)
    out["pc_7h"] = out["pc"].rolling(7, center=True, min_periods=1).mean()
    out["hour"], out["doy"] = idx.hour, idx.day_of_year
    return out.join(x["wind_speed_100m"].add_prefix("v100_"))


def wind_month(features: pd.DataFrame, total: pd.Series, actual: pd.Series, m0: pd.Timestamp):
    """Variables and reference output (MW) of the wind model."""
    ref = total * features["pc"]
    return features, total * recent_yield(actual, ref, m0)


# ----------------------------------------------------------------------
# Month-by-month estimation
# ----------------------------------------------------------------------
def fit_predict(x, base, actual, capacity, m0, m1, fc_start, weight, model=None) -> pd.Series:
    """Learns from the past of m0, estimates [m0, m1[ in MW."""
    target = (actual / base).replace([np.inf, -np.inf], np.nan)
    tr = (x.index >= TRAIN_START) & (x.index < m0 - EMBARGO) & target.notna().to_numpy()
    te = (x.index >= m0) & (x.index < m1)
    w = np.where(x.index[tr] >= fc_start, weight, 1.0)
    model = (model or lgbm()).fit(x[tr], target[tr], sample_weight=w)
    return pd.Series(np.clip(np.clip(model.predict(x[te]), 0, None) * base[te], 0, capacity[te]), index=x.index[te])


def walk_forward(data: dict, months) -> pd.DataFrame:
    """'solar_estimate', 'wind_estimate' (MW) for each requested month, without seeing the future."""
    x, idx, actual, parts = data["x"], data["x"].index, data["actual"], []
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        xs, bs = solar_month(x, data["x_obs"], actual["solar_actual"], m0)
        xw, bw = wind_month(wind_features(data["wind_obs"], data["wind_fc"], data["site_capacity"], m0),
                            x["wind_capacity"], actual["wind_actual"], m0)
        parts.append(pd.DataFrame({
            "solar_estimate": fit_predict(xs, bs, actual["solar_actual"], x["solar_capacity"], m0, m1,
                                          loader.METEO_FC_START, FORECAST_WEIGHT["solar"]),
            "wind_estimate": fit_predict(xw, bw, actual["wind_actual"], x["wind_capacity"], m0, m1,
                                         ws.WIND_FC_START, FORECAST_WEIGHT["wind"]),
        }, index=idx[(idx >= m0) & (idx < m1)]))
    return pd.concat(parts)


def load_inputs(end: str) -> dict:
    # One more day than requested: wind in the following hours is used too.
    x = weather_inputs("known", f"{pd.Timestamp(end) + DAY:%Y-%m-%d}")
    actual_end = min(pd.Timestamp(end), pd.Timestamp.now().normalize() - DAY)
    actual = loader.load_renewable_generation(HISTORY_START, f"{actual_end:%Y-%m-%d}").set_index("time")
    return {"x": x, "x_obs": weather_inputs("observed", OBS_END_SOLAR), "actual": actual.reindex(x.index),
            "wind_obs": wind_cube("observed", x.index), "wind_fc": wind_cube("forecast", x.index),
            "site_capacity": site_capacity(x.index)}


def estimate_output(end: str) -> pd.DataFrame:
    """Estimated output from Oct 2017 to `end` included, and installed capacity (MW).

    Completed months are cached in data/cache/estimates; only the current one is redone.
    """
    last = pd.Timestamp(end)
    months = pd.date_range(FIRST_MONTH, last, freq="MS")
    path = {m: ESTIMATE_CACHE / f"{m:%Y-%m}.parquet" for m in months}
    todo = [m for m in months if not path[m].exists()]
    done = {m: pd.read_parquet(path[m]) for m in months if path[m].exists()}
    if todo:
        print(f"[output] estimating {len(todo)} month(s) ({todo[0]:%Y-%m} -> {todo[-1]:%Y-%m})", flush=True)
        data = load_inputs(end)
        cap = data["x"][["solar_capacity", "wind_capacity"]].add_suffix("_total")
        for m in todo:
            done[m] = walk_forward(data, [m]).join(cap)
            m1 = m + pd.offsets.MonthBegin(1)
            if last + DAY >= m1 and pd.Timestamp.now() > m1 + FINAL_AFTER:  # complete and final month
                ESTIMATE_CACHE.mkdir(parents=True, exist_ok=True)
                done[m].to_parquet(path[m])
    return pd.concat([done[m] for m in months]).loc[:last + DAY - pd.Timedelta(hours=1)]
