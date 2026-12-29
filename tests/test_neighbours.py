import numpy as np
import pandas as pd
import pytest

from src.data import neighbours as nb
from src.models import neighbours as nm


@pytest.fixture(scope="module")
def data():
    """Two years of made-up weather and output, forecasts from Feb 2024."""
    idx = pd.date_range("2023-01-01", "2025-01-02", freq="h", inclusive="left").as_unit("ns")
    rng = np.random.default_rng(0)
    sites = ["T01", "T02", "M01"]
    t = np.arange(len(idx))
    sun = np.clip(np.sin((idx.hour + 0.5 - 6) / 12 * np.pi), 0, None) * 600
    wind = 25 + 12 * np.sin(t / 37) + rng.normal(0, 2, len(idx))
    cube = {v: pd.DataFrame({s: base + rng.normal(0, 0.5, len(idx)) for s in sites}, index=idx).clip(lower=0)
            for v, base in {"wind_speed_100m": wind, "wind_speed_10m": wind * 0.7, "wind_gusts_10m": wind * 1.4,
                            "wind_u": wind * 0 + 0.5, "wind_v": wind * 0 + 0.5, "temperature_2m": wind * 0 + 12,
                            "shortwave_radiation": sun, "cloud_cover": wind * 0 + 50}.items()}
    cap = pd.DataFrame(1000.0, index=idx, columns=sites)
    power = nm.rn.power_curve(pd.Series(wind, idx))
    actual = pd.DataFrame({"wind_actual": 3000 * power, "solar_actual": 3 * sun * 0.8,
                           "load_actual": 30000 + 5000 * np.sin(idx.hour / 24 * 2 * np.pi)}, index=idx)
    return {"index": idx, "obs": cube, "fc": cube, "actual": actual, "wind_cap": cap, "solar_cap": cap}


def test_no_future_information(data):
    m0 = pd.Timestamp("2024-11-01")
    before = nm.estimate_month(data, "GB", m0)
    # Wrong output from two days before the month onwards must not reach the wind and solar models.
    changed = {**data, "actual": data["actual"].copy()}
    changed["actual"].loc[m0 - pd.Timedelta(days=2):, ["wind_actual", "solar_actual"]] *= 7
    pd.testing.assert_frame_equal(before, nm.estimate_month(changed, "GB", m0))


def test_load_of_day_before_is_not_used(data):
    x = nm.load_features(data, "GB")
    changed = {**data, "actual": data["actual"].copy()}
    day = pd.Timestamp("2024-11-10")
    changed["actual"].loc[day - pd.Timedelta(days=1):, "load_actual"] = 0.0
    y = nm.load_features(changed, "GB")
    pd.testing.assert_frame_equal(x.loc[[day + pd.Timedelta(hours=h) for h in range(24)]],
                                  y.loc[[day + pd.Timedelta(hours=h) for h in range(24)]])


def test_estimates_are_close(data):
    e = nm.estimate_month(data, "DE", pd.Timestamp("2024-11-01"))
    a = data["actual"].reindex(e.index)
    assert (e["wind_estimate"] - a["wind_actual"]).abs().mean() < 0.15 * a["wind_actual"].mean()
    assert (e["solar_estimate"] - a["solar_actual"]).abs().mean() < 0.10 * a["solar_actual"].mean()


def test_missing_variable_does_not_erase_history(data):
    fc = {**data["fc"], "wind_gusts_10m": data["fc"]["wind_gusts_10m"] * np.nan}
    x = nm.rn.wind_features(data["obs"], fc, data["wind_cap"], pd.Timestamp("2024-11-01"))
    assert x.loc[:"2024-01-31", "gust"].notna().all()


def test_first_quarter_correction():
    d = pd.DataFrame({"time": pd.to_datetime(["2025-06-12 07:00", "2025-06-12 08:00", "2026-06-12 07:00", "2026-06-12 08:00"]),
                      "solar_actual": [520.0, 2806.0, 520.0, 2806.0]})
    out = nb._fix_first_quarter(d, "IT")["solar_actual"]
    assert out[0] == pytest.approx(0.625 * 520 + 0.375 * 2806)
    assert out[2] == 520.0 and nb._fix_first_quarter(d, "DE").equals(d)


@pytest.mark.parametrize("country", nb.COUNTRIES)
def test_sites_and_capacity(country):
    s = nb.sites(country)
    assert s["site"].is_unique and s["lat"].between(35, 62).all()
    idx = pd.date_range("2017-01-01", "2026-12-31", freq="D").as_unit("ns")
    for kind in ("wind", "solar"):
        c = nm.site_capacity(country, kind, idx)
        assert c.shape == (len(idx), len(s)) and c.notna().all().all() and (c >= 0).all().all()
        assert c.sum(axis=1).iloc[-1] > c.sum(axis=1).iloc[0]


def test_load_not_published_yet_is_replaced(capsys):
    today = pd.Timestamp.now().normalize()
    t = pd.date_range(today - pd.Timedelta(days=20), today + pd.Timedelta(days=1, hours=23), freq="h")
    load = pd.Series(np.arange(len(t), dtype=float), index=t)
    tomorrow, old = today + pd.Timedelta(days=1), today - pd.Timedelta(days=10)
    load[tomorrow:] = np.nan
    load[old] = np.nan  # a gap in the past stays a gap
    out = nm.fill_load(load, "DE")
    assert out[tomorrow] == load[tomorrow - pd.Timedelta(days=7)] and np.isnan(out[old])
    assert "not published yet" in capsys.readouterr().out


def test_source_down_uses_stored_output(monkeypatch, tmp_path, capsys):
    def down(*a):
        raise nb.requests.ConnectionError
    monkeypatch.setattr(nb, "CACHE", tmp_path)
    monkeypatch.setattr(nb, "_energy_charts", down)
    with pytest.raises(nb.requests.ConnectionError):  # nothing stored: a real error
        nb.load_actual("DE", "2026-01-01", "2026-01-05")
    t = pd.date_range("2026-01-01", "2026-01-05 23:00", freq="h")
    monkeypatch.setattr(nb, "_energy_charts", lambda *a: pd.DataFrame({"time": t, "wind_actual": 1.0}))
    nb.load_actual("DE", "2026-01-01", "2026-01-05")
    calls = []
    monkeypatch.setattr(nb, "_energy_charts", lambda *a: calls.append(a) or down())
    assert len(nb.load_actual("DE", "2026-01-01", "2026-01-08")) == len(t)
    assert "using stored data" in capsys.readouterr().out
    assert len(nb.load_actual("DE", "2026-01-01", "2026-01-08")) == len(t)
    assert len(calls) == 1 and calls[0][-1] == 1  # one try, then left alone, even in a new session
