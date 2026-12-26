import numpy as np
import pandas as pd

from src.models.renewables import renewable_inputs, walk_forward_renewables


def make(days=200):
    rng = np.random.default_rng(0)
    t = pd.date_range("2024-01-01", periods=24 * days, freq="h").as_unit("ns")
    frames = []
    for code, reg in (("01", "84"), ("75", "11")):
        frames.append(pd.DataFrame({
            "time": t, "code": code, "region": reg,
            "solar_capacity": np.linspace(1000, 2000, len(t)), "wind_capacity": 1000.0,
            "shortwave_radiation": np.clip(np.sin((t.hour - 6) * np.pi / 12), 0, 1) * rng.uniform(200, 900, len(t)),
            "wind_speed_10m": rng.uniform(0, 40, len(t)), "temperature_2m": 10.0, "cloud_cover": 50.0}))
    m = pd.concat(frames, ignore_index=True)
    x = renewable_inputs(m)
    y = pd.DataFrame({"solar_actual": x.solar_rad / 1000 * x.solar_capacity,
                      "wind_actual": (x.wind_v / 40) ** 2 * x.wind_capacity})
    return x, y


def test_walk_forward_learns_and_ignores_the_future():
    x, y = make()
    p = walk_forward_renewables(x, y, burn_in_days=60)
    ref = y.loc[p.index]
    assert p.index.min() == pd.Timestamp("2024-03-01") and p.index.is_unique
    assert np.corrcoef(p.solar_estimate, ref.solar_actual)[0, 1] > 0.97
    assert np.corrcoef(p.wind_estimate, ref.wind_actual)[0, 1] > 0.97

    # Falsifier la production à partir du 1er mai ne doit rien changer avant juin... ni en mai.
    fake = y.copy()
    fake.loc["2024-05-01":] = 0.0
    q = walk_forward_renewables(x, fake, burn_in_days=60)
    pd.testing.assert_frame_equal(p.loc[:"2024-05-31"], q.loc[:"2024-05-31"])
    assert not np.allclose(p.loc["2024-06"], q.loc["2024-06"])
