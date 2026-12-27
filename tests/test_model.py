import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import src.models.pricing_from_meteo as pm
from src.market.market import EnergyMarket


def make_data(days=120, start="2024-01-01", seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=24 * days, freq="h").as_unit("ns")
    load = 50000 + 8000 * np.sin(2 * np.pi * t.hour / 24) + rng.normal(0, 1000, len(t))
    wind, solar = rng.uniform(1000, 12000, len(t)), 8000.0 * t.hour.isin(range(9, 18))
    nat = pd.DataFrame({
        "time": t, "price": (load - wind - solar) / 500 - 30 + rng.normal(0, 2, len(t)),
        "load_forecast": load, "gas_price": 30.0,
    })
    deps = [nat.assign(code=c, population=1e5, solar_capacity=10.0, wind_capacity=5.0,
                       **{v: rng.normal(5, 1, len(t)) for v in pm.METEO_FEATURES})
            for c in ("01", "75")]
    return pd.concat(deps, ignore_index=True)


@pytest.fixture(autouse=True)
def _tmp_models(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "MODEL_DIR", tmp_path)


@pytest.mark.parametrize("kind", ["LightGBM", "LightGBM_hurdle", "Simple"])
def test_learn_end_to_end(kind):
    data = make_data()
    b = pm.model_learn(data, kind, n_splits=3)
    assert b["scores"]["test"]["r2"] > 0.5
    # Chaque prédiction du backtest est unique et hors échantillon.
    assert b["oof_pred"]["time"].is_unique
    assert not set(pm.NEG_FEATURES) & set(b["feature_cols"])


def test_final_model_uses_recent_data():
    X = np.arange(1000.0)[:, None]
    y = np.where(X[:, 0] >= 900, 100.0, 0.0)  # nouveau régime sur les 10 % les plus récents
    assert pm._fit_model("LightGBM", X, y).predict([[950.0]])[0] > 0


def test_cache_key_depends_on_features_and_data():
    data = make_data(60)
    a = pm.model_learn(data, "Simple", n_splits=2)
    b = pm.model_learn(data, "Simple", n_splits=2, neg_features=True)
    c = pm.model_learn(data.assign(price=data["price"] + 1), "Simple", n_splits=2)
    assert len(list(pm.MODEL_DIR.glob("*.pkl"))) == 3
    assert len(b["feature_cols"]) > len(a["feature_cols"]) and c is not a


def test_imputer_ignores_test_set():
    X, y = np.array([[1.0], [3.0], [np.nan]]), np.array([1.0, 3.0, 2.0])
    m = pm._fit_model("Simple", X, y)
    assert m.named_steps["imputer"].statistics_[0] == 2.0


@pytest.mark.parametrize("freq", ["1h", "15min"])
def test_market_past_and_multi_day_forecast(freq):
    today = pd.Timestamp.now().normalize()
    data = make_data(200, start=str((today - pd.Timedelta(days=197)).date())).assign(region="11")
    hourly = data.drop_duplicates("time").set_index("time")
    actual = pd.DataFrame({"solar_actual": 10 * hourly["shortwave_radiation"] / 10,
                           "wind_actual": 5 * hourly["wind_speed_10m"] / 10})
    if freq == "15min":
        data = pd.concat([data.assign(time=data["time"] + pd.Timedelta(minutes=m)) for m in (0, 15, 30, 45)],
                         ignore_index=True)
    known = today  # prix connus jusqu'à aujourd'hui inclus
    data.loc[data["time"] >= known + pd.Timedelta(days=1), "price"] = np.nan
    mk = EnergyMarket(start=str(data["time"].min().date()), end=str(known.date()), freq=freq)
    mk.data = data[data["time"] < known + pd.Timedelta(days=1)].copy()
    mk._load = lambda s, e: data[(data["time"] >= s) & (data["time"] < pd.Timestamp(e) + pd.Timedelta(days=1))]
    # La production n'est connue que jusqu'à la veille : le modèle doit s'en passer après.
    mk._load_actual_output = lambda s, e: actual[actual.index < today]
    mk.learn("LightGBM")
    assert mk.model["ml_renewables"] and "wind_potential" not in mk.model["feature_cols"]
    # Pas d'apprentissage pendant l'amorçage du modèle 1.
    assert mk.model["start"] >= f"{data['time'].min() + pd.Timedelta(days=90):%Y%m%d}"
    n = 24 if freq == "1h" else 96

    past, real = mk.predict_from_meteo(today - pd.Timedelta(days=5))
    oof = mk.model["oof_pred"].set_index("time")["y_pred"]
    assert np.allclose(past, oof.loc[past.index]) and len(real) == n
    with pytest.raises(ValueError, match="hors échantillon"):
        mk.predict_from_meteo(data["time"].min())

    future, real = mk.predict_from_meteo(today + pd.Timedelta(days=2))
    assert len(future) == n and future.notna().all() and real is None
    assert mk.renewables.index.is_unique and mk.renewables.notna().all().all()
    assert mk.renewables.index.max() == mk.data["time"].max()
    with pytest.raises(ValueError, match="même source"):
        pm.predict_price_from_data(mk.model, mk.data)


def test_renewables_are_estimated_from_weather_only():
    t = pd.to_datetime(["2024-06-01 12:00", "2024-06-01 13:00"])
    d = pd.DataFrame({"time": t, "code": "75", "solar_capacity": 1000.0, "wind_capacity": 1000.0,
                      "shortwave_radiation": [1000.0, 0.0], "wind_speed_10m": [5.0, 40.0]})
    out = pm._renewable_potential(d)
    assert out["solar_estimate"].tolist() == [850.0, 0.0]
    assert out["wind_estimate"].tolist() == [0.0, 1000.0]
    feats = pm._prepare_features(make_data(3))
    assert {"net_load_estimate", "wind_grad"} <= set(feats) and "wind_forecast" not in feats
