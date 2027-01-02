import pandas as pd
import pytest

from src.data import loader
from src.data.cache import cached_series, to_paris_naive

NOW = pd.Timestamp("2026-06-15 10:00")


class Source:
    """Fake API: serves hourly data up to `available`, and records the calls."""

    def __init__(self, available):
        self.available, self.calls, self.value = pd.Timestamp(available), [], 1.0

    def __call__(self, s, e):
        self.calls.append((s, e))
        t = pd.date_range(s, pd.Timestamp(e) + pd.Timedelta(hours=23), freq="h").as_unit("ns")
        return pd.DataFrame({"time": t[t <= self.available], "x": self.value})


def test_cache_partial_day_is_refetched(tmp_path):
    src = Source("2026-06-15 23:00")
    get = lambda: cached_series(tmp_path, "k", "2026-06-01", "2026-06-16", src, 2, now=NOW)
    assert get()["time"].max() == pd.Timestamp("2026-06-15 23:00")
    src.available = pd.Timestamp("2026-06-16 23:00")  # tomorrow's price is published
    assert get()["time"].max() == pd.Timestamp("2026-06-16 23:00")
    assert src.calls[1] == ("2026-06-14", "2026-06-16")  # only the end is requested again


def test_cache_settled_range_is_not_refetched(tmp_path):
    src = Source("2030-01-01")
    cached_series(tmp_path, "k", "2026-01-01", "2026-06-10", src, 2, now=NOW)
    out = cached_series(tmp_path, "k", "2026-02-01", "2026-03-01", src, 2, now=NOW)
    assert len(src.calls) == 1 and len(out) == 29 * 24


def test_cache_extends_both_ways_without_gap(tmp_path):
    src = Source("2030-01-01")
    cached_series(tmp_path, "k", "2026-03-01", "2026-03-31", src, 2, now=NOW)
    out = cached_series(tmp_path, "k", "2026-02-01", "2026-05-31", src, 2, now=NOW)
    assert (out["time"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert out["time"].iloc[0] == pd.Timestamp("2026-02-01")


def test_cache_ttl_and_failed_fetch(tmp_path):
    src = Source("2030-01-01")
    ttl = pd.Timedelta(hours=3)
    args = (tmp_path, "k", "2026-06-10", "2026-06-17")
    cached_series(*args, src, 7, ttl, now=NOW)
    cached_series(*args, src, 7, ttl, now=NOW + pd.Timedelta(hours=1))
    assert len(src.calls) == 1
    src.value = 2.0
    out = cached_series(*args, src, 7, ttl, now=NOW + pd.Timedelta(hours=4))
    assert (out["x"] == 2.0).all()
    out = cached_series(*args, lambda s, e: pd.DataFrame(), 7, ttl, now=NOW + pd.Timedelta(days=1))
    assert len(out) == 8 * 24  # an empty API erases nothing


def test_cache_waits_for_tomorrow(tmp_path):
    src = Source("2026-06-15 23:00")
    get = lambda hours: cached_series(tmp_path, "k", "2026-06-01", "2026-06-18", src, 2, pd.Timedelta(hours=1),
                                      now=NOW + pd.Timedelta(hours=hours), needs_tomorrow=True)
    get(0), get(0.1)
    assert len(src.calls) == 2  # tomorrow is missing: asked again at once
    src.available = pd.Timestamp("2026-06-16 23:00")
    get(0.2), get(0.3)
    assert len(src.calls) == 3  # tomorrow is there: reused
    get(2)
    assert len(src.calls) == 4


def test_missing_day_is_not_filled_with_the_day_before():
    t = pd.date_range("2026-11-19 22:00", "2026-11-19 23:45", freq="15min", tz="Europe/Paris")
    later = pd.date_range("2026-11-21", periods=3, freq="h", tz="Europe/Paris")  # hourly source
    s = pd.Series(1.0, t.append(later)).rename("price")
    out = loader._entsoe_frame(s, "15min", "2026-11-19", "2026-11-21").dropna()
    assert not (out["time"].dt.normalize() == "2026-11-20").any()
    assert out["time"].between("2026-11-21", "2026-11-21 01:45").sum() == 8


def test_paris_time_handles_dst():
    utc = pd.DataFrame({"time": pd.to_datetime(
        ["2024-01-15 12:00", "2024-07-15 12:00", "2024-10-27 00:00", "2024-10-27 01:00"], utc=True),
        "x": [1.0, 2.0, 10.0, 20.0]})
    out = to_paris_naive(utc).set_index("time")["x"]
    assert out[pd.Timestamp("2024-01-15 13:00")] == 1.0
    assert out[pd.Timestamp("2024-07-15 14:00")] == 2.0
    assert out[pd.Timestamp("2024-10-27 02:00")] == 15.0  # doubled hour: averaged


def test_capacity_does_not_leak_between_departments(tmp_path, monkeypatch):
    csv = tmp_path / "reg.csv"
    csv.write_text(
        "codedepartement;filiere;puismaxinstallee;datemiseenservice_date\n"
        "05;Eolien;100000;2010-01-01\n05;Eolien;50000;2015-01-01\n"
        "06;Solaire;2000;2011-01-01\n06;Solaire;3000;2016-01-01\n", encoding="utf-8")
    monkeypatch.setattr(loader, "REGISTRY_PATH", csv)
    cap = loader.load_installed_capacity()
    last = cap.groupby("code").last()
    assert last.loc["05", "wind_capacity"] == 150 and last.loc["05", "solar_capacity"] == 0
    assert last.loc["06", "wind_capacity"] == 0 and last.loc["06", "solar_capacity"] == 5


def test_radiation_is_labelled_by_hour_start(tmp_path, monkeypatch):
    def fake(url, lat, lon, start, end):
        t = pd.date_range(start, end + pd.Timedelta(hours=23), freq="h", tz="UTC")
        df = pd.DataFrame({c: 0.0 for c in loader.METEO_VARS}, index=range(len(t)))
        df["shortwave_radiation"] = (t.hour == 12).astype(float)  # mean over 11:00-12:00 UTC
        df["temperature_2m"] = (t.hour == 12).astype(float)       # instantaneous at 12:00 UTC
        return df.assign(time=t)

    monkeypatch.setattr(loader, "METEO_CACHE_DIR", tmp_path)
    monkeypatch.setattr(loader, "_fetch_meteo", fake)
    d = loader.load_meteo_dep("01", 0, 0, "2024-07-10", "2024-07-10").set_index("time")
    assert len(d) == 24
    assert d["shortwave_radiation"].idxmax() == pd.Timestamp("2024-07-10 13:00")
    assert d["temperature_2m"].idxmax() == pd.Timestamp("2024-07-10 14:00")


def test_missing_key_is_explicit(monkeypatch):
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ENTSO-E"):
        loader._entsoe_client()


def test_cache_chunks_leave_no_gap(tmp_path):
    src = Source("2030-01-01")
    kw = dict(now=NOW, chunk_days=10)
    cached_series(tmp_path, "k", "2026-03-01", "2026-03-31", src, 2, **kw)
    out = cached_series(tmp_path, "k", "2026-01-01", "2026-05-31", src, 2, **kw)
    assert (out["time"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert out["time"].iloc[0] == pd.Timestamp("2026-01-01")
    n = len(src.calls)
    cached_series(tmp_path, "k", "2026-01-01", "2026-05-31", src, 2, **kw)
    assert len(src.calls) == n


def test_generation_handles_changing_monthly_format(monkeypatch):
    def fake(method, zone, start, end, psr_type):
        assert end <= start + pd.Timedelta(days=28, hours=1)  # otherwise entsoe-py splits again
        t = pd.date_range(start, end, freq="h", inclusive="left")
        if start.month == 2:  # that month, two columns, consumption first
            return pd.DataFrame({("Wind", "Actual Consumption"): 1.0,
                                 ("Wind", "Actual Aggregated"): 5.0}, index=t)
        return pd.DataFrame({"Wind": 5.0}, index=t)

    monkeypatch.setattr(loader, "_entsoe_query", fake)
    g = loader._query_generation("B18", "2024-01-15", "2024-04-10")
    assert (g == 5.0).all() and g.index.is_unique
    assert g.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()


@pytest.mark.parametrize("status, calls", [(400, 4), (401, 1), (503, 8)])
def test_entsoe_retries_spurious_errors_only(monkeypatch, status, calls):
    seen = []

    class Client:
        def query(self):
            seen.append(1)
            r = loader.requests.Response()
            r.status_code = status
            raise loader.requests.HTTPError(response=r)

    monkeypatch.setattr(loader, "_entsoe_client", Client)
    monkeypatch.setattr(loader.time, "sleep", lambda s: None)
    with pytest.raises(loader.requests.HTTPError):
        loader._entsoe_query("query")
    assert len(seen) == calls


def test_capacity_is_scaled_to_the_official_level(monkeypatch):
    cap = pd.DataFrame({"code": ["05", "05", "06"], "date": pd.to_datetime(["2010-01-01", "2024-07-01", "2010-01-01"]),
                        "solar_capacity": [100.0, 200.0, 100.0], "wind_capacity": [10.0, 10.0, 0.0]})
    official = pd.DataFrame({"annee": [2022, 2023], "region": "93",
                             "solar_capacity": [100.0, 150.0], "wind_capacity": [10.0, 10.0]})
    monkeypatch.setattr(loader, "load_installed_capacity", lambda: cap)
    monkeypatch.setattr(loader, "load_official_capacity", lambda: official)
    t = pd.to_datetime(["2023-01-01", "2023-07-02", "2024-01-01", "2024-12-01"])
    m = pd.concat([pd.DataFrame({"time": t, "code": c, "region": "93"}) for c in ("05", "06")])
    out = loader._attach_installed_capacity(m)
    total = out.groupby("time")["solar_capacity"].sum()
    assert total.iloc[0] == 100 and abs(total.iloc[1] - 125) < 0.5 and total.iloc[2] == 150
    assert total.iloc[3] == 300 * 0.75  # after the last official level: constant ratio


class Answer:
    status_code = 200

    def __init__(self, direction):
        self.direction = direction

    def json(self):
        return {"hourly": {"time": ["2026-01-01T00:00", "2026-01-01T01:00"],
                           "speed_previous_day2": [1.0, None], "direction_previous_day2": self.direction}}


def weather(monkeypatch, answers, days_ago):
    calls = iter(answers)
    monkeypatch.setattr(loader.requests, "get", lambda *a, **k: Answer(next(calls)))
    monkeypatch.setattr(loader.time, "sleep", lambda s: None)
    day = pd.Timestamp.now().normalize() - pd.Timedelta(days=days_ago)
    return loader._fetch_meteo("url", 48.0, 2.0, day, day, "_previous_day2", variables=["speed", "direction"])


def test_empty_recent_weather_is_asked_again(monkeypatch):
    d = weather(monkeypatch, [[None, None], [None, None], [90.0, 180.0]], days_ago=1)
    assert list(d["direction"]) == [90.0, 180.0]


def test_empty_recent_weather_is_never_returned(monkeypatch):
    with pytest.raises(RuntimeError, match="empty answer for direction"):
        weather(monkeypatch, [[None, None]] * loader.METEO_EMPTY_TRIES, days_ago=1)


def test_variable_missing_in_old_weather_is_kept_as_numbers(monkeypatch):
    d = weather(monkeypatch, [[None, None]], days_ago=400)
    assert d["direction"].dtype == float and d["direction"].isna().all()
