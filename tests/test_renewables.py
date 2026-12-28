import numpy as np
import pandas as pd

from src.models import renewables as rn


def make_weather(days=900, start="2023-01-01"):
    rng = np.random.default_rng(0)
    t = pd.date_range(start, periods=24 * days, freq="h").as_unit("ns")
    frames = []
    for code, reg in (("01", "84"), ("75", "11")):
        frames.append(pd.DataFrame({
            "time": t, "code": code, "region": reg,
            "solar_capacity": np.linspace(1000, 2000, len(t)), "wind_capacity": 1000.0,
            "shortwave_radiation": np.clip(np.sin((t.hour - 6) * np.pi / 12), 0, 1) * rng.uniform(200, 900, len(t)),
            "wind_speed_10m": rng.uniform(0, 40, len(t)), "temperature_2m": 10.0, "cloud_cover": 50.0}))
    return pd.concat(frames, ignore_index=True)


def make_data():
    x = rn.renewable_inputs(make_weather())
    idx, sites = x.index, ["T01", "T02", "M1"]
    rng = np.random.default_rng(1)
    v = pd.DataFrame(rng.uniform(5, 60, (len(idx), 3)), index=idx, columns=sites)
    cube = {k: v.copy() if k in rn.WIND_SPEEDS else v * 0.0 for k in rn.WIND_VARS}
    cap = pd.DataFrame([[1000.0, 800.0, 200.0]] * len(idx), index=idx, columns=sites)
    power = (rn.power_curve(v) * cap).sum(axis=1)
    # Forecasts are 20% weaker than observations; output follows the real wind.
    fc = {}
    for k, c in cube.items():
        fc[k] = c * 0.8 if k in rn.WIND_SPEEDS else c.copy()
        fc[k].loc[:pd.Timestamp(rn.ws.WIND_FC_START) - pd.Timedelta(hours=1)] = np.nan
    actual = pd.DataFrame({"solar_actual": 0.8 * x.solar_rad / 1000 * x.solar_capacity, "wind_actual": 0.9 * power})
    return {"x": x, "x_obs": x.copy(), "actual": actual, "wind_obs": cube, "wind_fc": fc, "site_capacity": cap}


def test_walk_forward_learns_and_ignores_the_future():
    data, months = make_data(), pd.to_datetime(["2025-03-01", "2025-05-01"])
    p = rn.walk_forward(data, months)
    ref = data["actual"].loc[p.index]
    assert p.index.is_unique and set(p.index.month) == {3, 5}
    assert np.corrcoef(p.solar_estimate, ref.solar_actual)[0, 1] > 0.97
    assert np.corrcoef(p.wind_estimate, ref.wind_actual)[0, 1] > 0.95
    assert abs(p.wind_estimate.mean() / ref.wind_actual.mean() - 1) < 0.05  # forecast wind rescaling

    # Tampering with everything from March onwards does not change March, but changes May.
    fake = {**data, "actual": data["actual"].copy()}
    fake["actual"].loc["2025-02-27":] = 0.0
    q = rn.walk_forward(fake, months)
    pd.testing.assert_frame_equal(p.loc["2025-03"], q.loc["2025-03"])
    assert not np.allclose(p.loc["2025-05"], q.loc["2025-05"])


def test_solar_reference_does_not_vanish_at_night():
    # The solar target must stay a load factor: dividing by radiation explodes at dawn and dusk.
    data = make_data()
    _, base = rn.solar_month(data["x"], data["x_obs"], data["actual"]["solar_actual"], pd.Timestamp("2025-05-01"))
    month = base.loc["2025-05"]
    assert month.min() > 0.5 * month.max()


def test_only_complete_months_are_cached(tmp_path, monkeypatch):
    data = make_data()
    monkeypatch.setattr(rn, "ESTIMATE_CACHE", tmp_path)
    monkeypatch.setattr(rn, "FIRST_MONTH", "2025-02-01")
    monkeypatch.setattr(rn, "load_inputs", lambda end: data)
    e = rn.estimate_output("2025-04-15")
    assert e.index.max() == pd.Timestamp("2025-04-15 23:00") and e.notna().all().all()
    assert sorted(f.stem for f in tmp_path.glob("*.parquet")) == ["2025-02", "2025-03"]
