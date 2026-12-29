"""Solar and wind output, and load, of the neighbouring countries: same method as renewables.py.

Everything is estimated month by month on the past only. For the price model, what matters is
what remains to be supplied by the other plants of each country:

    net load = load forecast - estimated wind - estimated solar
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src.data import neighbours as nb, wind_sites as ws
from src.models import renewables as rn

DAY = pd.Timedelta(days=1)
ESTIMATE_CACHE = nb.CACHE / "estimates"
# The models predict a ratio to a reference; it must not get close to zero while output does not:
# Spanish solar thermal plants run after sunset, and some farms always get a little wind.
MIN_RADIATION = 50.0  # W/m2
MIN_POWER_CURVE = 0.05
SITE_VARS = rn.WIND_VARS + ["shortwave_radiation", "cloud_cover"]


def site_capacity(country: str, kind: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Capacity (MW) around each point: year-end values, interpolated in between."""
    c = pd.read_csv(nb.CAPACITY_PATH).query("country == @country and kind == @kind")
    c = c.pivot(index="year", columns="site", values="mw").fillna(0.0)
    c.index = pd.to_datetime(c.index.astype(str) + "-12-31").as_unit("ns")
    order = nb.sites(country)["site"]
    days = index.normalize()
    c = c.reindex(columns=order, fill_value=0.0)
    c = c.reindex(c.index.union(days.unique())).interpolate("time").ffill().bfill()
    return c.reindex(days).set_axis(index).rename(columns=lambda s: s.split("_")[1])


def load_inputs(country: str, end: str) -> dict:
    index = pd.date_range(nb.HISTORY_START, pd.Timestamp(end) + 2 * DAY, freq="h", inclusive="left").as_unit("ns")
    last = f"{index[-1]:%Y-%m-%d}"
    order = [s.split("_")[1] for s in nb.sites(country)["site"]]
    cube = {}
    for source, a, b in (("observed", nb.HISTORY_START, nb.OBS_END), ("forecast", ws.WIND_FC_START, last)):
        d = nb.load_weather(country, a, b, source)
        cube[source] = {v: d.pivot(index="time", columns="site", values=v).reindex(index=index, columns=order)
                        for v in SITE_VARS}
    known = min(pd.Timestamp(end), pd.Timestamp.now().normalize() - DAY)
    actual = nb.load_actual(country, "2015-01-01", f"{known:%Y-%m-%d}").set_index("time")
    return {"index": index, "obs": cube["observed"], "fc": cube["forecast"], "actual": actual,
            "wind_cap": site_capacity(country, "wind", index), "solar_cap": site_capacity(country, "solar", index)}


def merge_weather(obs: pd.DataFrame, fc: pd.DataFrame, m0: pd.Timestamp, rescale: bool) -> pd.DataFrame:
    """Observed weather, then forecasts; the former is brought to the level of the latter."""
    is_fc = fc.index >= ws.WIND_FC_START
    both = is_fc & (fc.index < m0 - rn.EMBARGO) & obs.notna().all(axis=1).to_numpy()
    if rescale and both.any():
        obs = obs * (fc[both].mean() / obs[both].mean()).fillna(1.0)
    return fc.where(np.repeat(is_fc[:, None], fc.shape[1], 1), obs)


def solar_features(data: dict, m0: pd.Timestamp) -> pd.DataFrame:
    share = data["solar_cap"].div(data["solar_cap"].sum(axis=1), axis=0)
    x = {v: merge_weather(data["obs"][v], data["fc"][v], m0, v != "temperature_2m")
         for v in ("shortwave_radiation", "cloud_cover", "temperature_2m")}
    out = pd.DataFrame({k: (x[v] * share).sum(axis=1, min_count=1) for k, v in (
        ("rad", "shortwave_radiation"), ("cloud", "cloud_cover"), ("temp", "temperature_2m"))})
    out["hour"], out["doy"] = out.index.hour, out.index.day_of_year
    return out.join(x["shortwave_radiation"].add_prefix("rad_"))


def load_features(data: dict, country: str) -> pd.DataFrame:
    """Load of the country from the weather, the calendar and the load of D-2 and D-7."""
    idx = data["index"]
    y = data["actual"]["load_actual"].reindex(idx)
    x = {v: merge_weather(data["obs"][v], data["fc"][v], idx[-1], False).mean(axis=1)
         for v in ("temperature_2m", "wind_speed_10m", "shortwave_radiation")}
    out = pd.DataFrame(x)
    out["temp_24h"] = out["temperature_2m"].rolling(24, min_periods=1).mean()
    days = idx.normalize()
    off = holidays.country_holidays(country, subdiv="ENG" if country == "GB" else None)
    out["holiday"] = days.map({d: d.date() in off for d in days.unique()}).astype(int)
    out["hour"], out["dow"], out["doy"] = idx.hour, idx.day_of_week, idx.day_of_year
    for n in (2, 7):
        out[f"load_d{n}"] = y.reindex(idx - n * DAY).to_numpy()
    daily = y.groupby(days).mean()
    out["load_d2_mean"] = daily.reindex(days - 2 * DAY).to_numpy()
    out["load_d7_mean"] = daily.reindex(days - 7 * DAY).to_numpy()
    out["dow_d2"] = (idx - 2 * DAY).day_of_week
    return out


def estimate_month(data: dict, country: str, m0: pd.Timestamp) -> pd.DataFrame:
    """'wind_estimate', 'solar_estimate' and, for GB, 'load_estimate' (MW) for the month m0."""
    m1, actual = m0 + pd.offsets.MonthBegin(1), data["actual"].reindex(data["index"])
    no_cap = pd.Series(np.inf, index=data["index"])
    xw = rn.wind_features(data["obs"], data["fc"], data["wind_cap"], m0)
    wind_cap, solar_cap = data["wind_cap"].sum(axis=1), data["solar_cap"].sum(axis=1)
    xs = solar_features(data, m0)
    # Model inputs, reference used for the yield, level that the predicted ratio multiplies.
    refs = {"wind": (xw, wind_cap * xw["pc"].clip(lower=MIN_POWER_CURVE), wind_cap),
            "solar": (xs, solar_cap * xs["rad"], solar_cap * xs["rad"].clip(lower=MIN_RADIATION))}
    out = {}
    for kind, (x, ref, level) in refs.items():
        y = actual[f"{kind}_actual"]
        out[f"{kind}_estimate"] = rn.fit_predict(x, level * rn.recent_yield(y, ref, m0), y, no_cap, m0, m1,
                                                 ws.WIND_FC_START, rn.FORECAST_WEIGHT[kind])
    if country == "GB":
        x, y = load_features(data, country), actual["load_actual"]
        # Two or more days ahead, the load of D-2 is not known yet.
        base = x["load_d2_mean"].fillna(x.pop("load_d7_mean")).fillna(y.mean())
        out["load_estimate"] = rn.fit_predict(x, base, y, no_cap, m0, m1, ws.WIND_FC_START, 1.0)
    return pd.DataFrame(out)


def estimate(country: str, end: str) -> pd.DataFrame:
    """Estimated output (and load) since Oct 2017. Completed months are cached."""
    last = pd.Timestamp(end)
    months = pd.date_range(rn.FIRST_MONTH, last, freq="MS")
    path = {m: ESTIMATE_CACHE / f"{country}_{m:%Y-%m}.parquet" for m in months}
    done = {m: pd.read_parquet(path[m]) for m in months if path[m].exists()}
    todo = [m for m in months if m not in done]
    if todo:
        print(f"[neighbours] {country}: estimating {len(todo)} month(s)", flush=True)
        data = load_inputs(country, end)
        for m in todo:
            done[m] = estimate_month(data, country, m)
            m1 = m + pd.offsets.MonthBegin(1)
            if last + DAY >= m1 and pd.Timestamp.now() > m1 + rn.FINAL_AFTER:
                ESTIMATE_CACHE.mkdir(parents=True, exist_ok=True)
                done[m].to_parquet(path[m])
    return pd.concat([done[m] for m in months]).loc[:last + DAY - pd.Timedelta(hours=1)]


def fill_load(load: pd.Series, country: str) -> pd.Series:
    """From today on, a load forecast not published yet is replaced by that of the week before."""
    missing = load.isna() & (load.index >= pd.Timestamp.now().normalize())
    if missing.any():
        days = ", ".join(f"{d:%Y-%m-%d}" for d in load.index[missing].normalize().unique())
        print(f"[neighbours] WARNING: {country} load forecast not published yet ({days}), replaced "
              "by that of the week before.", flush=True)
        load = load.where(~missing, load.reindex(load.index - 7 * DAY).set_axis(load.index))
    return load


def load_net(end: str) -> pd.DataFrame:
    """One row per hour; for each country XX: wind_XX, solar_XX, load_XX, net_XX (MW)."""
    parts = []
    for c in nb.COUNTRIES:
        e = estimate(c, end)
        if "load_estimate" in e:
            load = e.pop("load_estimate")
        else:
            load = nb.load_load_forecast(c, rn.FIRST_MONTH, end).set_index("time")["load_forecast"].reindex(e.index)
        d = pd.DataFrame({"wind": e["wind_estimate"], "solar": e["solar_estimate"], "load": fill_load(load, c)})
        d["net"] = d["load"] - d["wind"] - d["solar"]
        parts.append(d.add_suffix(f"_{c}"))
    return pd.concat(parts, axis=1)
