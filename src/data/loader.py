"""Data loading: weather, ENTSO-E, gas, installed capacity, nuclear.

Convention: every 'time' column is Paris local time without a timezone, one row per
local hour (see cache.to_paris_naive).
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from src.data.cache import cached_series, to_paris_naive

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
METEO_CACHE_DIR = CACHE_DIR / "meteo"
ENTSOE_CACHE_DIR = CACHE_DIR / "entsoe"
GAS_CACHE_DIR = CACHE_DIR / "gas"

# National registry of generation sites (solar/wind capacity per municipality), aggregated
# by département so that weather can be weighted by installed capacity.
REGISTRY_PATH = (
    DATA_DIR / "ernergy_production"
    / "registre-national-installation-production-stockage-electricite-agrege.csv"
)

DEP_CODES = [str(i).zfill(2) for i in range(1, 96) if i != 20] + ["2A", "2B"]
METEO_VARS = ["temperature_2m", "wind_speed_10m", "shortwave_radiation",
              "cloud_cover", "precipitation"]
PRECEDING_HOUR_VARS = ["shortwave_radiation", "precipitation"]

ARCHIVE_LAG_DAYS = 6       # safety margin over the ~5-day delay of the Open-Meteo archive
ENTSOE_SETTLE_DAYS = 2     # after that, ENTSO-E prices and forecasts no longer change
ENTSOE_CHUNK_DAYS = 120    # downloads in 4-month chunks
METEO_EMPTY_TRIES = 6     # tries when Open-Meteo answers with an empty variable (about 4 min)
# Never published there 48 h ahead (Shetland, point GB_T05): not a failure.
METEO_NEVER_PUBLISHED = {(60.26, -1.32): ("wind_gusts_10m",)}
METEO_TTL = pd.Timedelta(hours=3)  # lifetime of a cached weather forecast
ENTSOE_TTL = pd.Timedelta(hours=1)  # lifetime of recent ENTSO-E and gas data

# ENTSO-E API key (Transparency Platform): read from the environment, or from a .env file at
# the repository root (not versioned, see .env.example).
load_dotenv()


def _entsoe_client() -> EntsoePandasClient:
    token = os.environ.get("ENTSOE_API_KEY")
    if not token:
        raise RuntimeError(
            "Missing ENTSO-E key: copy .env.example to .env and fill in ENTSOE_API_KEY."
        )
    return EntsoePandasClient(api_key=token, timeout=90)


def _entsoe_query(method: str, *args, attempts: int = 8, **kwargs):
    # ENTSO-E call with a timeout and retries: the API has outages.
    # Returns None if nothing is published over the range.
    for i in range(1, attempts + 1):
        try:
            return getattr(_entsoe_client(), method)(*args, **kwargs)
        except NoMatchingDataError:
            return None
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            # 400: wrongly returned by the API during its outages, so retry a few times.
            fatal = status is not None and status < 500 and status not in (400, 429)
            if fatal or i == attempts or (status == 400 and i >= 4):
                raise
            wait = min(30 * i, 180)
            print(f"[entsoe] {type(exc).__name__} - try {i}/{attempts}, waiting {wait}s", flush=True)
            time.sleep(wait)


def _bounds(start: str, end: str):
    return (pd.Timestamp(start, tz="Europe/Paris"),
            pd.Timestamp(end, tz="Europe/Paris") + pd.DateOffset(days=1))


def _time_index(start: str, end: str, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1),
                         freq=freq, inclusive="left").as_unit("ns")


def _clip_days(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    keep = ((df["time"] >= pd.Timestamp(start))
            & (df["time"] < pd.Timestamp(end) + pd.Timedelta(days=1)))
    return df.loc[keep].reset_index(drop=True)


# ----------------------------------------------------------------------
# Weather (Open-Meteo)
# ----------------------------------------------------------------------
def load_meteo_all(start: str, end: str, source: str = "observed") -> pd.DataFrame:
    # Hourly weather at the prefecture of each département, with its population (weight of the
    # national average) and region.
    # source="observed": actual weather (ERA5); "forecast": issued 48 h before the target hour,
    # hence always known before the auction (since METEO_FC_START).
    load_dep = {"observed": load_meteo_dep, "forecast": load_meteo_forecast_dep}[source]
    geo = DATA_DIR / "Geographie"
    pop = pd.read_csv(geo / "donnees_departements.csv", sep=";", dtype={"DEP": str})
    region = pop.set_index("DEP")["REG"].astype(str)
    pop = pop.set_index("DEP")["PMUN"].astype(float)
    pref = pd.read_csv(geo / "prefectures_france.csv", dtype={"code_dept": str}).set_index("code_dept")

    parts = []
    for i, code in enumerate(DEP_CODES, start=1):
        d = load_dep(code, pref.at[code, "latitude"], pref.at[code, "longitude"], start, end)
        parts.append(d.assign(code=code, population=pop[code], region=region[code]))
        if i % 16 == 0:
            print(f"[weather] {i}/{len(DEP_CODES)} départements")
    return pd.concat(parts, ignore_index=True)


def load_meteo_known(start: str, end: str) -> pd.DataFrame:
    # Weather forecast 48 h ahead, completed by observed weather before METEO_FC_START (no
    # forecast archive). Same source for training, backtests and live use.
    parts = []
    if pd.Timestamp(start) < pd.Timestamp(METEO_FC_START):
        last_obs = min(pd.Timestamp(end), pd.Timestamp(METEO_FC_START) - pd.Timedelta(days=1))
        parts.append(load_meteo_all(start, f"{last_obs:%Y-%m-%d}"))
    if pd.Timestamp(end) >= pd.Timestamp(METEO_FC_START):
        first_fc = max(pd.Timestamp(start), pd.Timestamp(METEO_FC_START))
        parts.append(load_meteo_all(f"{first_fc:%Y-%m-%d}", end, source="forecast"))
    return pd.concat(parts, ignore_index=True)


def load_meteo_dep(code: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    def fetch(s: str, e: str) -> pd.DataFrame:
        # ERA5 archive up to D-6, forecast API afterwards. UTC is requested because with
        # timezone=Europe/Paris Open-Meteo applies a FIXED offset to the whole period (one hour
        # off half of the year). One spare day on each side, for the conversion to Paris time
        # and the shift below.
        lo, hi = pd.Timestamp(s) - pd.Timedelta(days=1), pd.Timestamp(e) + pd.Timedelta(days=1)
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=ARCHIVE_LAG_DAYS)
        chunks = []
        if lo <= cutoff:
            chunks.append(_fetch_meteo("https://archive-api.open-meteo.com/v1/archive",
                                       lat, lon, lo, min(hi, cutoff)))
        if hi > cutoff:
            chunks.append(_fetch_meteo("https://api.open-meteo.com/v1/forecast", lat, lon,
                                       max(lo, cutoff + pd.Timedelta(days=1)), hi))
        print(f"[weather] dep {code}: {s} -> {e} downloaded")
        return _finalize_meteo(pd.concat(chunks), s, e)

    return cached_series(METEO_CACHE_DIR, f"dep_{code}", start, end, fetch,
                         settle_days=ARCHIVE_LAG_DAYS + 1, ttl=METEO_TTL)


def _finalize_meteo(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    df = df.set_index("time").sort_index().asfreq("h")
    # Radiation and rain are stamped at the END of the hour (mean / total of the previous
    # hour), prices at the START: shift by one hour.
    df[PRECEDING_HOUR_VARS] = df[PRECEDING_HOUR_VARS].shift(-1)
    df = df.reset_index().dropna(how="all", subset=METEO_VARS)
    return _clip_days(to_paris_naive(df), start, end)


# Archive of past Open-Meteo forecasts: complete from February 2024.
METEO_FC_START = "2024-02-01"
# Recent and future days come from the live API, which serves the same forecasts: the archive
# has a small daily quota, which would block tomorrow's forecast.
METEO_FC_RECENT_DAYS = 30


def load_meteo_forecast_dep(code: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    # Forecast issued ~48 h before each hour. For day D it dates from the evening of D-2 at the
    # latest: known before the D-1 noon auction. (A 24 h-ahead forecast would only be known for
    # the first hours of D.)
    def fetch(s, e):
        lo, hi = pd.Timestamp(s) - pd.Timedelta(days=1), pd.Timestamp(e) + pd.Timedelta(days=1)
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=METEO_FC_RECENT_DAYS)
        chunks = []
        if lo <= cutoff:
            chunks.append(_fetch_meteo("https://previous-runs-api.open-meteo.com/v1/forecast",
                                       lat, lon, lo, min(hi, cutoff), suffix="_previous_day2"))
        if hi > cutoff:
            chunks.append(_fetch_meteo("https://api.open-meteo.com/v1/forecast", lat, lon,
                                       max(lo, cutoff + pd.Timedelta(days=1)), hi,
                                       suffix="_previous_day2"))
        print(f"[weather forecast] dep {code}: {s} -> {e} downloaded")
        return _finalize_meteo(pd.concat(chunks), s, e)

    return cached_series(CACHE_DIR / "meteo_forecast", f"dep_{code}", start, end, fetch,
                         settle_days=3, ttl=METEO_TTL)


def _fetch_meteo(url, lat, lon, start: pd.Timestamp, end: pd.Timestamp,
                 suffix: str = "", max_retries: int = 60, variables=METEO_VARS) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}",
        "hourly": ",".join(v + suffix for v in variables), "timezone": "GMT",
    }
    empty_answers = 0
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, timeout=120)
        except requests.RequestException as exc:
            wait, why = min(15 * attempt, 120), type(exc).__name__
        else:
            if r.status_code == 200:
                df = pd.DataFrame(r.json()["hourly"])
                df["time"] = pd.to_datetime(df["time"], utc=True)
                df = df.rename(columns={v + suffix: v for v in variables})
                known = METEO_NEVER_PUBLISHED.get((round(lat, 2), round(lon, 2)), ())
                empty = [v for v in variables if df[v].isna().all() and v not in known]
                # Old dates may really lack a variable: keep it as missing. For recent ones it is a
                # failure of the API: storing it would replace good values.
                if not empty or end < pd.Timestamp.now().normalize() - pd.Timedelta(days=30):
                    return df.astype({v: float for v in variables})
                empty_answers += 1
                wait, why = 15 * empty_answers, f"empty answer for {', '.join(empty)}"
                if empty_answers == METEO_EMPTY_TRIES:
                    raise RuntimeError(f"[weather] {why} ({lat}, {lon}, {start:%Y-%m-%d} -> {end:%Y-%m-%d}). Run again later.")
            elif r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"[weather] HTTP {r.status_code}: {r.text}")
            else:
                # Free quotas per minute / hour / day: the message says which one.
                wait = 65 if "inutely" in r.text else 1800 if "aily" in r.text else 300
                why = f"HTTP {r.status_code} {r.text[:120]}"
        print(f"[weather] {why} - try {attempt}/{max_retries}, waiting {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"[weather] failed after {max_retries} tries. Run again: the cache resumes.")


# ----------------------------------------------------------------------
# ENTSO-E: prices and load forecast
# ----------------------------------------------------------------------
def _entsoe_frame(s: pd.Series | pd.DataFrame, freq: str, start: str, end: str) -> pd.DataFrame:
    # ENTSO-E series (timezone-aware index) -> DataFrame 'time, ...' at step freq.
    # Hourly source and freq="15min": the hourly value holds for the 4 quarter-hours.
    df = s.to_frame() if isinstance(s, pd.Series) else s
    df = df.resample(freq).mean()
    if freq == "15min":
        # Within the hour only: a missing day must not start with the last price of the day before.
        df = df.groupby(df.index.tz_convert("UTC").floor("h")).ffill()
    return _clip_days(to_paris_naive(df.rename_axis("time").reset_index()), start, end)


def _query_day_ahead(zone: str, col: str, freq: str, start: str, end: str) -> pd.DataFrame:
    print(f"[entsoe] day-ahead price {zone}: {start} -> {end}")
    lo, hi = _bounds(start, end)
    s = _entsoe_query("query_day_ahead_prices", zone, start=lo, end=hi)
    if s is None:
        print(f"[entsoe] {zone}: nothing published over this range")
        return pd.DataFrame()
    return _entsoe_frame(s.rename(col), freq, start, end).dropna()


def load_entsoe_data(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # French day-ahead price ('time, price'). Native 15 min since Oct 2025 (averaged when
    # freq="1h"), hourly before.
    df = cached_series(
        ENTSOE_CACHE_DIR, f"prices_{freq}", start, end,
        lambda s, e: _query_day_ahead("FR", "price", freq, s, e), ENTSOE_SETTLE_DAYS,
        ttl=ENTSOE_TTL, chunk_days=ENTSOE_CHUNK_DAYS, needs_tomorrow=True,
    )
    return df if "price" in df else df.assign(price=pd.Series(dtype=float))


def load_entsoe_forecasts(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # Day-ahead French load forecast: 'time, load_forecast' (MW), published before the auction.
    # ENTSO-E wind/solar forecasts are deliberately NOT used: they may be published as late as
    # 18:00 (Regulation EU 543/2013, art. 14), after the noon auction. We estimate them ourselves.
    def fetch(s, e):
        print(f"[entsoe] load forecast: {s} -> {e}")
        lo, hi = _bounds(s, e)
        x = _entsoe_query("query_load_forecast", "FR", start=lo, end=hi)
        if x is None:
            return pd.DataFrame()
        x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
        return _entsoe_frame(x.rename("load_forecast"), freq, s, e).dropna()

    df = cached_series(ENTSOE_CACHE_DIR, f"load_{freq}", start, end, fetch, ENTSOE_SETTLE_DAYS,
                       ttl=ENTSOE_TTL, chunk_days=ENTSOE_CHUNK_DAYS, needs_tomorrow=True)
    return df if "load_forecast" in df else df.assign(load_forecast=pd.Series(dtype=float))


# ENTSO-E codes of the variable renewable sources.
RENEWABLE_PSR = {"solar": ("B16",), "wind": ("B18", "B19")}  # B18 = offshore wind
GENERATION_FIRST_DAY = {"B18": "2023-06-01"}  # first published data

# Days when ENTSO-E publishes French output one hour LATE (solar and wind). Found by comparing
# the centre of the solar day with that of radiation (1.0 h apart instead of 0.0), and
# confirmed on wind with éCO2mix (RTE).
GENERATION_LATE_DAYS = [
    ("2023-05-31", "2023-06-01"), ("2023-07-19", "2023-07-24"), ("2023-07-27", "2023-07-27"),
    ("2023-08-25", "2023-08-25"), ("2023-08-29", "2023-08-31"), ("2023-09-04", "2023-09-06"),
    ("2023-09-09", "2023-09-12"), ("2023-09-15", "2024-04-01"),
]


def _fix_late_days(df: pd.DataFrame) -> pd.DataFrame:
    # Puts the days of GENERATION_LATE_DAYS back on time (hourly df, 'time' column).
    day = df["time"].dt.normalize()
    late = pd.Series(False, index=df.index)
    for first, last in GENERATION_LATE_DAYS:
        late |= day.between(first, last)
    cols = [c for c in df if c != "time"]
    out = df.copy()
    out[cols] = df[cols].where(~late, df[cols].shift(-1))
    return out


def _query_generation(psr: str, start: str, end: str) -> pd.Series | None:
    # Actual output of one source. Depending on the date, the API adds an "Actual Consumption"
    # column or not, and entsoe-py fails to join months of different formats. 28-day windows
    # avoid its monthly split (done in UTC).
    lo, hi = _bounds(start, end)
    cuts = [*pd.date_range(lo, hi, freq="28D", inclusive="left"), hi]
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        g = _entsoe_query("query_generation", "FR", start=a, end=b, psr_type=psr)
        if g is None:
            continue
        if isinstance(g, pd.DataFrame):
            produced = [c for c in g.columns if "Consumption" not in str(c)]
            if not produced:
                continue
            g = g[produced[0]]
        parts.append(g[(g.index >= a) & (g.index < b)])
    return pd.concat(parts).sort_index() if parts else None


def load_renewable_generation(start: str, end: str) -> pd.DataFrame:
    # ACTUAL output ('time, solar_actual, wind_actual', MW, hourly). Target of the output model,
    # never a feature: unknown before the auction.
    out = pd.DataFrame({"time": _time_index(start, end, "1h")})
    for kind, codes in RENEWABLE_PSR.items():
        total = None
        for psr in codes:
            def fetch(s, e):
                print(f"[entsoe] {kind} output {psr}: {s} -> {e}")
                g = _query_generation(psr, s, e)
                if g is None:
                    return pd.DataFrame()
                return _entsoe_frame(g.rename("mw"), "1h", s, e).dropna()

            # Nothing is published earlier: do not request it again every time.
            first = max(start, GENERATION_FIRST_DAY.get(psr, start))
            if first > end:
                continue
            df = cached_series(ENTSOE_CACHE_DIR, f"generation_{psr}", first, end, fetch,
                               ENTSOE_SETTLE_DAYS, ttl=ENTSOE_TTL, chunk_days=ENTSOE_CHUNK_DAYS)
            if "mw" not in df:
                continue
            mw = out[["time"]].merge(df, on="time", how="left")["mw"]
            # Offshore wind only exists since 2022: missing = 0, if onshore is published.
            total = mw if total is None else total.add(mw, fill_value=0.0)
        out[f"{kind}_actual"] = total if total is not None else float("nan")
    return _fix_late_days(out)


# ----------------------------------------------------------------------
# TTF gas (Yahoo Finance)
# ----------------------------------------------------------------------
# Gas sets the marginal price as soon as a gas-fired plant is at the margin.
GAS_TICKER = "TTF=F"
# The auction for day D takes place on D-1 at noon, before the TTF close of D-1: the last known
# close is that of D-2.
GAS_PUBLICATION_LAG_DAYS = 2


def _yahoo_session():
    # On Windows, the curl used by yfinance cannot read its certificates when their path contains
    # an accent: give it a copy through a relative path.
    import certifi
    from curl_cffi import requests as curl_requests
    if certifi.where().isascii():
        return None
    ca = CACHE_DIR / "cacert.pem"
    ca.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(certifi.where(), ca)
    return curl_requests.Session(impersonate="chrome", verify=ca.as_posix())


def load_gas_price(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # 'time, gas_price': for day D, last close known at D-2 or before.
    def fetch(s, e):
        import yfinance as yf
        print(f"[gas] Yahoo Finance {GAS_TICKER}: {s} -> {e}")
        hist = yf.Ticker(GAS_TICKER, session=_yahoo_session()).history(start=s, end=f"{pd.Timestamp(e) + pd.Timedelta(days=1):%Y-%m-%d}")
        if hist.empty:
            return pd.DataFrame()
        days = pd.DatetimeIndex(hist.index).tz_localize(None).normalize().astype("datetime64[ns]")
        df = pd.DataFrame({"time": days, "gas_price": hist["Close"].values})
        return df.dropna().drop_duplicates("time", keep="last")

    # 10 spare days: weekends and holidays without quotes.
    first = f"{pd.Timestamp(start) - pd.Timedelta(days=10 + GAS_PUBLICATION_LAG_DAYS):%Y-%m-%d}"
    closes = cached_series(GAS_CACHE_DIR, "ttf_daily", first, end, fetch, settle_days=2, ttl=ENTSOE_TTL)
    out = pd.DataFrame({"time": _time_index(start, end, freq)})
    if closes.empty:
        print("[gas] no data received")
        return out.assign(gas_price=float("nan"))
    closes = closes.assign(time=closes["time"] + pd.Timedelta(days=GAS_PUBLICATION_LAG_DAYS))
    return pd.merge_asof(out, closes, on="time")


# ----------------------------------------------------------------------
# Nuclear
# ----------------------------------------------------------------------
# Two ENTSO-E sources, with different guarantees about look-ahead:
#  - actual nuclear output: that of D-2 is published before the D-1 noon auction -> no
#    look-ahead. The fleet moves slowly (outages last weeks), so D-2 is a good proxy for D.
#  - unavailability messages (REMIT): the API only serves the LAST revision of each message,
#    and the archive was republished (created_doc_time ≈ Oct 2025 even for 2023), so what was
#    known the day before cannot be rebuilt. Only PLANNED outages are kept (announced weeks
#    ahead); only their extensions leak. Forced outages are excluded. Tested, not retained
#    in the final model.
NUCLEAR_CACHE_DIR = CACHE_DIR / "nuclear"


def load_nuclear_features(start: str, end: str, freq: str = "1h", outages: bool = True) -> pd.DataFrame:
    # Returns 'time, nuclear_gen_d2, nuclear_gen_d2_trend, nuclear_planned_unavail' at step freq.
    # Missing columns (API unavailable) are simply absent.
    step = "15min" if freq == "15min" else "1h"
    full_idx = pd.date_range(
        start, pd.Timestamp(end) + pd.Timedelta(days=1), freq=step, inclusive="left"
    )
    out = pd.DataFrame({"time": full_idx})

    gen = _nuclear_generation_daily(start, end)
    if gen is not None:
        # Daily mean of D-2 and its change over one week (D-2 vs D-9).
        feats = pd.DataFrame({
            "date": gen.index + pd.Timedelta(days=2),
            "nuclear_gen_d2": gen.values,
            "nuclear_gen_d2_trend": (gen - gen.shift(7, freq="D").reindex(gen.index)).values,
        })
        out["date"] = out["time"].dt.normalize()
        out = out.merge(feats, on="date", how="left").drop(columns="date")

    unavail = _nuclear_planned_unavailability(start, end) if outages else None
    if unavail is not None:
        hourly = unavail.reindex(pd.date_range(full_idx.min().floor("h"),
                                               full_idx.max().floor("h"), freq="1h"),
                                 fill_value=0.0)
        out["nuclear_planned_unavail"] = hourly.reindex(out["time"].dt.floor("h")).values
    return out


def _nuclear_generation_daily(start: str, end: str) -> pd.Series | None:
    # French nuclear output (MW), daily mean. 10 spare days so that D-2 and D-9 exist from the
    # first day.
    def fetch(s, e):
        print(f"[nuclear] output: {s} -> {e}")
        g = _query_generation("B14", s, e)
        if g is None:
            return pd.DataFrame()
        return _entsoe_frame(g.rename("nuclear_gen"), "1h", s, e).dropna()

    first = f"{pd.Timestamp(start) - pd.Timedelta(days=10):%Y-%m-%d}"
    df = cached_series(NUCLEAR_CACHE_DIR, "generation", first, end, fetch, ENTSOE_SETTLE_DAYS,
                       ttl=ENTSOE_TTL, chunk_days=ENTSOE_CHUNK_DAYS)
    return None if df.empty else df.set_index("time")["nuclear_gen"].resample("D").mean()


def _nuclear_planned_unavailability(start: str, end: str) -> pd.Series | None:
    # Nuclear MW in planned outage, per hour. One reactor may appear in several overlapping
    # messages: take the max per reactor and hour, then sum over the fleet.
    msgs = _fetch_nuclear_unavailability_messages(start, end)
    if msgs is None:
        return None

    msgs = msgs[(msgs["businesstype"] == "Planned maintenance")
                & (msgs["docstatus"].fillna("") != "Cancelled")]
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) + pd.Timedelta(days=1)
    rows = []
    for m in msgs.itertuples(index=False):
        s, e = max(m.start, lo), min(m.end, hi)
        if s >= e:
            continue
        hours = pd.date_range(s.floor("h"), e, freq="1h", inclusive="left")
        mw = float(m.nominal_power) - float(m.avail_qty)
        rows.append(pd.DataFrame({"unit": m.production_resource_name, "time": hours, "mw": mw}))
    if not rows:
        return pd.Series(dtype=float)
    per_unit = pd.concat(rows).groupby(["unit", "time"])["mw"].max()
    total = per_unit.groupby("time").sum().clip(lower=0.0)
    print(f"[nuclear] planned outages: {len(msgs)} messages, "
          f"{total.mean():.0f} MW unavailable on average")
    return total


def _fetch_nuclear_unavailability_messages(start: str, end: str) -> pd.DataFrame | None:
    # Month by month (the API caps the number of documents per call and answers slowly); each
    # month is cached so that the download can resume.
    month_dir = NUCLEAR_CACHE_DIR / "unavail_months"
    month_dir.mkdir(parents=True, exist_ok=True)
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    parts = []
    for m0 in months:
        month_path = month_dir / f"{m0:%Y-%m}.pkl"
        if month_path.exists():
            parts.append(pd.read_pickle(month_path))
            continue
        m1 = m0 + pd.offsets.MonthBegin(1)
        print(f"[nuclear] outages {m0:%Y-%m}")
        try:
            u = _entsoe_query(
                "query_unavailability_of_generation_units", "FR", start=pd.Timestamp(m0, tz="Europe/Paris"),
                end=pd.Timestamp(m1, tz="Europe/Paris"), docstatus=None,
            )
        except Exception as exc:
            # A missing month would read as "no outage": drop the feature.
            print(f"[nuclear] {m0:%Y-%m} failed ({exc}) -> planned outages ignored, run again")
            return None
        if u is None:
            continue
        nuclear = u[u["plant_type"] == "Nuclear"].reset_index()
        if m1 <= pd.Timestamp.today().normalize():  # current month: not cached (incomplete)
            nuclear.to_pickle(month_path)
        parts.append(nuclear)
    if not parts:
        return None
    msgs = pd.concat(parts, ignore_index=True)
    # A message spanning several months is returned several times: keep its latest revision.
    msgs = msgs.sort_values("revision").drop_duplicates("mrid", keep="last")
    for col in ("start", "end"):
        msgs[col] = pd.to_datetime(msgs[col], utc=True).dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    msgs["avail_qty"] = pd.to_numeric(msgs["avail_qty"], errors="coerce").fillna(0.0)
    msgs["nominal_power"] = pd.to_numeric(msgs["nominal_power"], errors="coerce")
    keep = ["mrid", "revision", "businesstype", "docstatus", "production_resource_name",
            "nominal_power", "avail_qty", "start", "end"]
    return msgs[keep].dropna(subset=["nominal_power"]).reset_index(drop=True)


# Registry sources kept, and name of the resulting capacity column.
CAPACITY_FILIERES = {"Solaire": "solar_capacity", "Eolien": "wind_capacity"}


def load_installed_capacity() -> pd.DataFrame:
    # Reads the national registry and returns the CUMULATIVE installed solar and wind capacity
    # (MW), by département and commissioning date. Each row is a step: the capacity of a
    # département at time t comes from a merge_asof (sum of commissionings <= t), so that future
    # capacity never enters a past prediction.
    if not REGISTRY_PATH.exists():
        print(f"[capacity] registry missing ({REGISTRY_PATH}): capacities ignored.")
        return pd.DataFrame(columns=["code", "date", "solar_capacity", "wind_capacity"])

    # Two export formats coexist (data.gouv in camelCase, ODRE in lower case): columns are
    # matched on their normalised name.
    aliases = {
        "codedepartement": "code",
        "filiere": "filiere",
        "puismaxinstallee": "puisMaxInstallee",
        "datemiseenservice (format date)": "date",
        "datemiseenservice_date": "date",
    }
    header = pd.read_csv(REGISTRY_PATH, sep=";", encoding="utf-8-sig", nrows=0).columns
    rename = {c: aliases[c.lower()] for c in header if c.lower() in aliases}
    reg = pd.read_csv(
        REGISTRY_PATH, sep=";", encoding="utf-8-sig", usecols=list(rename),
        dtype=str, low_memory=False,
    )
    reg = reg.rename(columns=rename)
    reg = reg[reg["filiere"].isin(CAPACITY_FILIERES)].copy()
    reg["date"] = pd.to_datetime(reg["date"], errors="coerce")
    reg["puisMaxInstallee"] = pd.to_numeric(reg["puisMaxInstallee"], errors="coerce")
    reg = reg.dropna(subset=["code", "date", "puisMaxInstallee"])
    # puisMaxInstallee is in kW in the registry -> MW (like ENTSO-E).
    reg["mw"] = reg["puisMaxInstallee"] / 1000.0
    reg["kind"] = reg["filiere"].map(CAPACITY_FILIERES)

    # One step per (département, date): change in solar / wind capacity on that day.
    events = (
        reg.pivot_table(index=["code", "date"], columns="kind", values="mw", aggfunc="sum")
        .reset_index()
        .sort_values(["code", "date"])
    )
    for col in CAPACITY_FILIERES.values():
        if col not in events.columns:
            events[col] = 0.0
        # Cumulative sum within the département; nothing commissioned that day = +0. (A global
        # ffill would make a département inherit the previous one's total.)
        events[col] = events[col].fillna(0.0).groupby(events["code"]).cumsum()

    print(
        f"[capacity] {len(events)} steps, "
        f"solar {events.groupby('code')['solar_capacity'].last().sum():.0f} MW, "
        f"wind {events.groupby('code')['wind_capacity'].last().sum():.0f} MW (current capacity)"
    )
    return events[["code", "date", "solar_capacity", "wind_capacity"]]


OFFICIAL_CAPACITY_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "parc-regional-annuel-prod-eolien-solaire/exports/json"
)


def load_official_capacity() -> pd.DataFrame:
    # Official RTE capacity per region on 31 December ('annee, region, solar_capacity,
    # wind_capacity', MW). Cached; refreshed once a month.
    path = CACHE_DIR / "official_capacity.parquet"
    fresh = path.exists() and time.time() - path.stat().st_mtime < 30 * 86400
    if not fresh:
        try:
            r = requests.get(OFFICIAL_CAPACITY_URL, timeout=60)
            r.raise_for_status()
            d = pd.DataFrame(r.json()).rename(columns={
                "code_insee_region": "code_region", "parc_installe_solaire": "solar_capacity",
                "parc_installe_eolien": "wind_capacity"})
            d = d[["annee", "code_region", "solar_capacity", "wind_capacity"]]
            d = d.rename(columns={"code_region": "region"})
            d["annee"], d["region"] = d["annee"].astype(int), d["region"].astype(str)
            path.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(path, index=False)
        except requests.RequestException as exc:
            if not path.exists():
                raise RuntimeError("Official RTE capacity (ODRE) unavailable: try again later.") from exc
            print(f"[capacity] ODRE unavailable ({type(exc).__name__}): using the cached version")
    return pd.read_parquet(path)


def _capacity_correction(cap: pd.DataFrame, region: pd.Series, official: pd.DataFrame) -> pd.DataFrame:
    # 'Official / registry' ratio per region, on each 1 January. The registry dates all rooftops
    # < 36 kW of a municipality to the first of them: it overstates solar by 90% in early 2015
    # (2% in early 2026).
    dates = pd.to_datetime(official["annee"].add(1).astype(str) + "-01-01").unique()
    kinds = ["solar_capacity", "wind_capacity"]
    c = cap.assign(region=cap["code"].map(region))
    rows = []
    for d in sorted(dates):
        last = c[c["date"] < d].groupby("code")[kinds + ["region"]].last()
        rows.append(last.groupby("region")[kinds].sum().assign(time=d))
    reg = pd.concat(rows).reset_index().set_index(["region", "time"])
    off = official.assign(time=pd.to_datetime(official["annee"].add(1).astype(str) + "-01-01"))
    off = off.set_index(["region", "time"])[kinds]
    f = (off / reg.where(reg > 0)).dropna(how="all")
    return f.replace(float("inf"), float("nan")).reset_index()


def _attach_installed_capacity(df_meteo: pd.DataFrame) -> pd.DataFrame:
    # Adds to df_meteo (rows (time, code)) the columns 'solar_capacity' and 'wind_capacity' =
    # capacity installed in the département at that date (backward merge_asof).
    cap = load_installed_capacity()
    if cap.empty:
        return df_meteo

    df_meteo = df_meteo.copy()
    df_meteo["time"] = pd.to_datetime(df_meteo["time"]).astype("datetime64[ns]")
    left = df_meteo.sort_values("time").reset_index(drop=True)
    cap = cap.astype({"date": "datetime64[ns]"}).sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(
        left, cap,
        left_on="time", right_on="date",
        by="code", direction="backward",
    )
    # Before the first known commissioning of a département -> zero capacity.
    merged["solar_capacity"] = merged["solar_capacity"].fillna(0.0)
    merged["wind_capacity"] = merged["wind_capacity"].fillna(0.0)
    merged = merged.drop(columns=["date"])
    if "region" not in merged:
        return merged

    # Registry (detail per département and day) scaled to the official level: ratio interpolated
    # between two 1 Januaries, constant after the last known one.
    region = merged.drop_duplicates("code").set_index("code")["region"]
    factors = _capacity_correction(cap, region, load_official_capacity())
    days = merged["time"].dt.normalize()
    x = days.to_numpy("datetime64[ns]").astype("int64")
    for reg, f in factors.groupby("region"):
        rows = (merged["region"] == reg).to_numpy()
        for kind in ("solar_capacity", "wind_capacity"):
            k = f.dropna(subset=[kind]).sort_values("time")
            if len(k):
                xp = k["time"].to_numpy("datetime64[ns]").astype("int64")
                merged.loc[rows, kind] *= np.interp(x[rows], xp, k[kind])
    return merged
