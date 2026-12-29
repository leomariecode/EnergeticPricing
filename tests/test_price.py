import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src.market.market import EnergyMarket
from src.models import price


def make_series(end_offset=3, days=420):
    # Price driven by residual load and gas; unknown after today.
    rng = np.random.default_rng(0)
    today = pd.Timestamp.now().normalize()
    t = pd.date_range(today - pd.Timedelta(days=days), today + pd.Timedelta(days=end_offset, hours=23), freq="h")
    load = 50000 + 8000 * np.sin(2 * np.pi * t.hour / 24) + rng.normal(0, 1000, len(t))
    wind, solar = rng.uniform(1000, 12000, len(t)), 8000.0 * t.hour.isin(range(9, 18))
    s = pd.DataFrame({
        "wind_estimate": wind, "solar_estimate": solar, "solar_capacity_total": 30000.0, "wind_capacity_total": 25000.0,
        "price": (load - wind - solar) / 500 - 30 + rng.normal(0, 2, len(t)), "load_forecast": load,
        "gas_price": 30.0, "nuclear_gen_d2": 40000.0, "nuclear_gen_d2_trend": 0.0,
        **{f"net_{c}": load - wind for c in price.COUNTRIES}}, index=t)
    s.loc[s.index >= today + pd.Timedelta(days=1), "price"] = np.nan
    return s, today


@pytest.fixture(autouse=True)
def _small_models(monkeypatch):
    big = price.make
    monkeypatch.setattr(price, "make", lambda n: big(n).set_params(n_estimators=60, learning_rate=0.1))


@pytest.fixture
def market(monkeypatch):
    s, today = make_series()
    monkeypatch.setattr(price, "load_series", lambda end: s.loc[:pd.Timestamp(end) + pd.Timedelta(hours=23)])
    m = EnergyMarket()
    m.initialize()
    return m, s, today


def test_features_only_use_what_is_known_before_the_auction():
    s, today = make_series()
    f = price.add_features(s)
    assert set(price.COLUMNS) <= set(f) and len(price.COLUMNS) == 45 == len(set(price.COLUMNS))
    # Changing the prices of day D must not change the variables of day D.
    day = today - pd.Timedelta(days=10)
    fake = s.copy()
    fake.loc[day:day + pd.Timedelta(hours=23), "price"] += 500
    g = price.add_features(fake)
    d = slice(day, day + pd.Timedelta(hours=23))
    pd.testing.assert_frame_equal(f.loc[d, price.COLUMNS], g.loc[d, price.COLUMNS])
    after = day + pd.Timedelta(days=1)
    assert (g.loc[after, "p1_mean"] - f.loc[after, "p1_mean"]) == pytest.approx(500)
    assert f.loc[after, "price_lag_1d"] == s.loc[day, "price"]


def test_model_ignores_prices_after_the_cutoff():
    s, today = make_series()
    cut = today - pd.Timedelta(days=30)
    week = slice(cut, cut + pd.Timedelta(hours=23))
    fake = s.copy()
    fake.loc[cut:, "price"] = 999.0
    f, g = price.add_features(s), price.add_features(fake)
    a, b = price.PriceModel().fit(f, cut), price.PriceModel().fit(g, cut)
    assert np.allclose(a.predict(f.loc[week]), b.predict(f.loc[week]))
    assert price.scores(s["price"].loc[week], a.predict(f.loc[week]))["MAE"] < 6
    assert a.importance().sum() == pytest.approx(1)


def test_market_past_future_and_backtest(market):
    m, s, today = market
    assert m.last_priced_day == today
    past = m.predict(today - pd.Timedelta(days=3))
    assert len(past) == 24 and past["actual"].notna().all() and past["predicted"].notna().all()
    tomorrow = m.predict(today + pd.Timedelta(days=1))
    assert tomorrow["predicted"].notna().all() and tomorrow["actual"].isna().all()
    later = m.predict(today + pd.Timedelta(days=3))  # reloads, then chains D+1, D+2, D+3
    assert len(later) == 24 and later["predicted"].notna().all()
    assert m.series.loc[tomorrow.index, "price"].isna().all()  # predicted prices do not pollute the data
    bt = m.backtest(today - pd.Timedelta(days=13), today)
    assert len(bt) == 14 * 24 and bt["predicted"].notna().all()
    with pytest.raises(ValueError, match="out of range"):
        m.predict(today + pd.Timedelta(days=9))


def test_missing_load_forecast_is_replaced_and_announced(monkeypatch, capsys):
    s, today = make_series(end_offset=2)
    d2 = today + pd.Timedelta(days=2)
    s.loc[d2:, "load_forecast"] = np.nan
    monkeypatch.setattr(price, "load_series", lambda end: s)
    m = EnergyMarket()
    m.initialize()
    assert "not published yet" in capsys.readouterr().out
    assert m.series.loc[d2, "load_forecast"] == s.loc[d2 - pd.Timedelta(days=7), "load_forecast"]
