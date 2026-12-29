"""Neighbouring countries: weather near their wind and solar farms, installed capacity, output, load.

Same conventions as loader.py: 'time' is Paris local time without a timezone, one row per hour,
and weather forecasts are issued 48 h ahead. The weather points and capacities come from
experiments/build_neighbour_sites.py.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from src.data import loader, wind_sites as ws
from src.data.cache import cached_series, to_paris_naive

COUNTRIES = ("DE", "GB", "ES", "IT")
CACHE = loader.CACHE_DIR / "neighbours"
SITES_PATH = loader.DATA_DIR / "Geographie" / "neighbour_sites.csv"
CAPACITY_PATH = loader.DATA_DIR / "Geographie" / "neighbour_capacity.csv"
# Seven variables: a single request serves both the wind and the solar model.
VARS = ws.WIND_VARS + ["shortwave_radiation", "cloud_cover"]
HISTORY_START = "2016-01-01"
OBS_END = "2025-06-30"  # observed weather: history, then observed / forecast ratio


def sites(country: str) -> pd.DataFrame:
    s = pd.read_csv(SITES_PATH)
    return s[s["country"] == country].reset_index(drop=True)


def load_weather(country: str, start: str, end: str, source: str) -> pd.DataFrame:
    """One row per (hour, point). source: "observed" (ERA5 history) or "forecast"."""
    if source == "observed":
        d = load_history()
        d = d[(d["country"] == country) & (d["time"] >= start) & (d["time"] < pd.Timestamp(end) + pd.Timedelta(days=1))]
        return d.drop(columns="country").reset_index(drop=True)
    parts = []
    for r in sites(country).itertuples():
        d = ws.load_site(r.site, r.lat, r.lon, start, end, source, VARS, CACHE / f"weather_{source}")
        # A variable missing everywhere comes back as text: make it an empty number.
        d = d.astype({c: float for c in d if c != "time"})
        parts.append(d.assign(site=r.site.split("_")[1]))
    return pd.concat(parts, ignore_index=True)


ERA5 = "openmeteo/data/copernicus_era5"
ERA5_VARS = {"temperature_2m": 1.0, "cloud_cover": 1.0, "shortwave_radiation": 1.0, "wind_gusts_10m": 3.6,
             "wind_u_component_10m": 3.6, "wind_v_component_10m": 3.6,
             "wind_u_component_100m": 3.6, "wind_v_component_100m": 3.6}  # wind: m/s -> km/h


def _era5_file(name: str, s: pd.DataFrame) -> np.ndarray:
    # One file covers the whole world: only the blocks around our points are read.
    import fsspec
    from omfiles import OmFileReader
    fs = fsspec.filesystem("s3", anon=True)
    iy = ((s["lat"] + 90) * 4).round().astype(int)
    ix = ((s["lon"] + 180) * 4).round().astype(int)
    for i in range(1, 6):
        try:
            r = OmFileReader.from_fsspec(fs, f"{ERA5}/{name}")
            return np.stack([r[a, b, :] for a, b in zip(iy, ix)], axis=1)
        except Exception as exc:  # network errors of several libraries
            if i == 5:
                raise
            print(f"[era5] {name}: {type(exc).__name__}, try {i}/5", flush=True)
            time.sleep(10 * i)


def load_history() -> pd.DataFrame:
    """Observed weather (ERA5) at every point since 2016, from Open-Meteo's open archive on AWS.

    No daily quota there, unlike the API: about 25 minutes instead of several days.
    """
    path = CACHE / "history_era5.parquet"
    if path.exists():
        return pd.read_parquet(path)
    s = pd.read_csv(SITES_PATH)
    lo, hi = pd.Timestamp(HISTORY_START) - pd.Timedelta(days=1), pd.Timestamp(OBS_END) + pd.Timedelta(days=2)

    def era5_files(v):
        # Yearly files for the past (last year depends on the variable), then 504-hour files
        # numbered since 1970.
        import fsspec
        names = [f.split("/")[-1][:-3].split("_") for f in fsspec.filesystem("s3", anon=True).ls(f"{ERA5}/{v}")]
        start = {f"{k}_{n}.om": pd.Timestamp(int(n), 1, 1) if k == "year" else
                 pd.Timestamp(0) + int(n) * pd.Timedelta(hours=504) for k, n in names if k in ("year", "chunk")}
        return sorted(((f, t) for f, t in start.items() if t <= hi and (
            t.year >= lo.year)), key=lambda x: (x[0].startswith("chunk"), x[1]))

    cube = {}
    with ThreadPoolExecutor(12) as pool:
        for v, k in ERA5_VARS.items():
            files = era5_files(v)
            blocks = list(pool.map(lambda f: _era5_file(f"{v}/{f[0]}", s), files))
            d = pd.concat([pd.DataFrame(b * k, index=pd.date_range(t0, periods=len(b), freq="h"), columns=s.index)
                           for b, (_, t0) in zip(blocks, files)])
            cube[v] = d[~d.index.duplicated(keep="last")].loc[lo:hi].asfreq("h")
            print(f"[era5] {v}: done", flush=True)
    for v in ("shortwave_radiation", "wind_gusts_10m"):  # stamped at the end of the hour
        cube[v] = cube[v].shift(-1)
    speed = {h: np.hypot(cube[f"wind_u_component_{h}"], cube[f"wind_v_component_{h}"]) for h in ("10m", "100m")}
    cube["wind_speed_10m"], cube["wind_speed_100m"] = speed["10m"], speed["100m"]
    # Unit vector of the direction the wind comes FROM, as in wind_sites.py.
    cube["wind_u"] = -cube["wind_u_component_100m"] / speed["100m"]
    cube["wind_v"] = -cube["wind_v_component_100m"] / speed["100m"]
    parts = []
    for i, r in s.iterrows():
        d = pd.DataFrame({v: x[i] for v, x in cube.items() if "component" not in v})
        d = to_paris_naive(d.tz_localize("UTC").rename_axis("time").reset_index())
        d = loader._clip_days(d, HISTORY_START, OBS_END)
        parts.append(d.assign(site=r["site"].split("_")[1], country=r["country"]))
    out = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


OUTAGE_PAUSE = pd.Timedelta(hours=3)  # a source that did not answer is left alone for this long


def _outages() -> dict:
    # Kept on disk, so that restarting Python does not wait for the same outage again.
    path = CACHE / "outages.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _is_down(source: str) -> bool:
    since = _outages().get(source)
    return since is not None and pd.Timestamp.now() - pd.Timestamp(since) < OUTAGE_PAUSE


def _mark_down(source: str) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "outages.json").write_text(json.dumps({**_outages(), source: pd.Timestamp.now().isoformat()}))


def _get(url: str, tries: int = 4, **params) -> requests.Response:
    for i in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=90 if tries > 1 else 30)
            if r.status_code == 404:  # nothing over this range
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            if i == tries:
                raise
            print(f"[neighbours] {type(exc).__name__} - try {i}/{tries}, waiting {15 * i}s", flush=True)
            time.sleep(15 * i)


def _hourly(d: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    # UTC index -> hourly means, Paris time.
    d = d.resample("1h").mean()
    return loader._clip_days(to_paris_naive(d.rename_axis("time").reset_index()), start, end)


def _energy_charts(country: str, start: str, end: str, tries: int = 4) -> pd.DataFrame:
    """Actual output and load (ENTSO-E data served in large blocks by Fraunhofer ISE)."""
    lo, hi = pd.Timestamp(start) - pd.Timedelta(days=1), pd.Timestamp(end) + pd.Timedelta(days=1)
    r = _get("https://api.energy-charts.info/public_power", tries, country=country.lower(),
             start=f"{lo:%Y-%m-%d}", end=f"{hi:%Y-%m-%d}")
    if r.status_code == 404:
        return pd.DataFrame()
    j = r.json()
    p = {x["name"]: pd.Series(x["data"], dtype=float) for x in j["production_types"]}
    d = pd.DataFrame({"wind_actual": p["Wind onshore"], "solar_actual": p["Solar"], "load_actual": p["Load"]})
    if "Wind offshore" in p:
        d["wind_actual"] += p["Wind offshore"].fillna(0)
    d.index = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
    time.sleep(2)
    print(f"[neighbours] {country} output: {start} -> {end}", flush=True)
    return _hourly(d, start, end).dropna(how="all", subset=["wind_actual", "solar_actual"])


def _great_britain(start: str, end: str, tries: int = 4) -> pd.DataFrame:
    """Actual output and load of Great Britain (one file since 2009, UTC)."""
    url = _get("https://api.neso.energy/api/3/action/package_show", tries,
               id="historic-generation-mix").json()["result"]["resources"][0]["url"]
    d = pd.read_csv(url, usecols=["DATETIME", "WIND", "WIND_EMB", "SOLAR", "GENERATION"])
    d.index = pd.to_datetime(d["DATETIME"], utc=True)
    print(f"[neighbours] GB output: {start} -> {end}", flush=True)
    # GENERATION includes imports and small local plants: close to total consumption.
    return _hourly(pd.DataFrame({"wind_actual": d["WIND"] + d["WIND_EMB"], "solar_actual": d["SOLAR"],
                                 "load_actual": d["GENERATION"]}), start, end)


# Over these periods energy-charts keeps the first quarter-hour of each hour instead of the mean
# (checked against ENTSO-E): the series runs 22 minutes late.
FIRST_QUARTER = {"IT": ("2025-01-01", "2025-12-31"), "ES": ("2022-05-25", "2022-12-31")}


def _fix_first_quarter(d: pd.DataFrame, country: str) -> pd.DataFrame:
    if country not in FIRST_QUARTER:
        return d
    lo, hi = FIRST_QUARTER[country]
    cols = [c for c in d if c != "time"]
    late = d["time"].between(lo, pd.Timestamp(hi) + pd.Timedelta(hours=23))
    # Mean over the hour, from the values 7.5 minutes after its start and after the next one.
    mean = 0.625 * d[cols] + 0.375 * d[cols].shift(-1)
    return d.assign(**{c: d[c].where(~late | mean[c].isna(), mean[c]) for c in cols})


def load_actual(country: str, start: str, end: str) -> pd.DataFrame:
    """'time, wind_actual, solar_actual, load_actual' (MW). Targets only: unknown before the auction."""
    if country == "GB":
        fetch, chunk = _great_britain, None
    else:
        fetch, chunk = (lambda s, e, tries: _energy_charts(country, s, e, tries)), 180
    source = "NESO" if country == "GB" else "energy-charts"
    stored = (CACHE / "actual" / f"{country}.parquet").exists()

    def fetch_or_stored(s, e):
        try:
            if stored and _is_down(source):
                raise requests.ConnectionError
            return fetch(s, e, 1 if stored else 4)  # one short try when stored data can do
        except OSError as exc:  # requests and pandas (GB file) network errors
            if not stored:
                raise
            if not _is_down(source):
                _mark_down(source)
            # Only used for training: a few missing recent days do not matter.
            print(f"[neighbours] WARNING: {country} output unavailable ({type(exc).__name__}), using stored data "
                  f"(some days from {s} may be missing).", flush=True)
            return pd.DataFrame()

    d = cached_series(CACHE / "actual", country, start, end, fetch_or_stored, settle_days=5, chunk_days=chunk,
                      ttl=loader.METEO_TTL)
    return _fix_first_quarter(d, country)


def load_load_forecast(country: str, start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    """Day-ahead load forecast of the grid operator, 'time, load_forecast' (MW). Not for GB: its
    archive keeps updates made after the auction. freq="15min": real quarter-hours since 2025."""
    def fetch(s, e):
        lo, hi = loader._bounds(s, e)
        x = loader._entsoe_query("query_load_forecast", country, start=lo, end=hi)
        print(f"[entsoe] load forecast {country}: {s} -> {e}", flush=True)
        if x is None:
            return pd.DataFrame()
        x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
        return loader._entsoe_frame(x.rename("load_forecast"), freq, s, e).dropna()

    return cached_series(CACHE / "load_forecast", country if freq == "1h" else f"{country}_{freq}", start, end, fetch, loader.ENTSOE_SETTLE_DAYS,
                         ttl=loader.ENTSOE_TTL, chunk_days=loader.ENTSOE_CHUNK_DAYS, needs_tomorrow=True)


def download(end: str) -> None:
    """Everything the models of the neighbouring countries need."""
    load_history()
    for c in COUNTRIES:
        load_weather(c, ws.WIND_FC_START, end, "forecast")
        load_actual(c, "2015-01-01", end)
        if c != "GB":
            load_load_forecast(c, "2017-10-01", end)
