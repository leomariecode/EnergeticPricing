import pandas as pd

from src.data import loader


def test_late_days_are_moved_one_hour_earlier():
    t = pd.date_range("2024-03-31", "2024-04-03 23:00", freq="h")
    raw = pd.DataFrame({"time": t, "solar_actual": range(len(t)), "wind_actual": range(len(t))}).astype(
        {"solar_actual": float, "wind_actual": float})
    out = loader._fix_late_days(raw)
    late = out["time"] < "2024-04-02"
    for c in ("solar_actual", "wind_actual"):
        assert (out.loc[late, c] == raw.loc[late, c] + 1).all()
        assert (out.loc[~late, c] == raw.loc[~late, c]).all()
