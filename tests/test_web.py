import pandas as pd

from src.web import update as web

DAY = pd.Timedelta(days=1)


def quarters(start, days, value=50.0):
    return pd.Series(value, pd.date_range(start, periods=96 * days, freq="15min"))


def at(time):
    return lambda: pd.Timestamp(time)


class Market:
    """Fake market: prices known up to `last_priced_day`."""

    load_replaced = []

    def __init__(self, last_priced_day):
        self.last_priced_day = pd.Timestamp(last_priced_day)
        self.quarters = pd.DataFrame({"price": quarters("2026-06-01", 30)[:self.last_priced_day + DAY - pd.Timedelta("1s")]})

    def backtest(self, start, end, plot):
        return pd.DataFrame({"predicted": quarters(start, (end - start).days + 1, 1.0)})

    def predict(self, day, plot):
        return pd.DataFrame({"predicted": quarters(day, 1, 2.0)})


def start():
    days = {}
    web.add_forecast(days, quarters("2026-06-10", 1))
    return days


def test_forecast_before_and_after_the_auction():
    days = start()
    web.update(Market("2026-06-13"), days, at("2026-06-13 10:00"))
    assert max(days) == "2026-06-14"
    assert days["2026-06-12"]["issued"] is None and days["2026-06-12"]["predicted"][0] == 1.0
    assert days["2026-06-14"]["issued"] == "2026-06-13T10:00" and days["2026-06-14"]["actual"] is None
    # The price is published: it is added, and the forecast does not move.
    web.update(Market("2026-06-14"), days, at("2026-06-13 14:00"))
    assert days["2026-06-14"]["predicted"][0] == 2.0 and days["2026-06-14"]["actual"][0] == 50.0
    assert days["2026-06-14"]["issued"] == "2026-06-13T10:00"


def test_forecast_after_the_auction_is_not_shown_as_made_in_advance():
    days = start()
    web.update(Market("2026-06-10"), days, at("2026-06-10 12:30"))
    assert days["2026-06-11"]["issued"] is None


def test_days_are_saved_and_read_back(tmp_path):
    days = start() | {"2025-12-31": {"issued": None, "predicted": None, "actual": [1.0] * 96}}
    web.write_days(tmp_path, days, pd.Timestamp("2026-06-10 14:00"))
    assert web.read_days(tmp_path) == days and len(list(tmp_path.glob("prices_*.json"))) == 2


def test_unpublished_day_and_clock_change():
    s = quarters("2026-06-10", 1)
    assert web.day_values(s[:3], pd.Timestamp("2026-06-10")) is None
    s.iloc[8:12] = float("nan")
    assert web.day_values(s, pd.Timestamp("2026-06-10"))[8] is None


def test_forecast_waits_for_the_load_forecast_but_not_beyond_the_last_call():
    market, days = Market("2026-06-11"), start()
    market.load_replaced = [pd.Timestamp("2026-06-12")]
    web.update(market, days, at("2026-06-11 09:12"))
    assert max(days) == "2026-06-11"
    web.update(market, days, at("2026-06-11 10:52"))
    assert days["2026-06-12"]["issued"] == "2026-06-11T10:52"


def test_a_forecast_finished_after_noon_is_not_in_advance():
    days, times = start(), iter(["2026-06-10 11:55", "2026-06-10 12:03"])
    web.update(Market("2026-06-10"), days, lambda: pd.Timestamp(next(times)))
    assert days["2026-06-11"]["issued"] is None
