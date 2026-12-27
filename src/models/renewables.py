"""Modèle 1 : météo + capacités installées -> production solaire et éolienne (MW).

La cible est le facteur de charge (production / capacité installée), pas les MW : le
parc grandit chaque mois et des arbres ne savent pas extrapoler un niveau jamais vu.
La production estimée alimente ensuite le modèle de prix (modèle 2).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

KINDS = ("solar", "wind")
EMBARGO = pd.Timedelta(days=2)  # la production réalisée est publiée après coup


def renewable_inputs(meteo: pd.DataFrame) -> pd.DataFrame:
    """Lignes (heure, département) -> une ligne par heure.

    Météo moyenne pondérée par la capacité installée, au national et par région.
    """
    d = meteo[["time", "region", "solar_capacity", "wind_capacity"]].copy()
    v = meteo["wind_speed_10m"]
    d["solar_rad"] = meteo["solar_capacity"] * meteo["shortwave_radiation"]
    d["solar_temp"] = meteo["solar_capacity"] * meteo["temperature_2m"]
    d["solar_cloud"] = meteo["solar_capacity"] * meteo["cloud_cover"]
    d["wind_v"] = meteo["wind_capacity"] * v
    d["wind_v3"] = meteo["wind_capacity"] * v ** 3

    nat = d.drop(columns="region").groupby("time").sum()
    out = nat[["solar_capacity", "wind_capacity"]].copy()
    for c in ("solar_rad", "solar_temp", "solar_cloud"):
        out[c] = nat[c] / nat["solar_capacity"]
    for c in ("wind_v", "wind_v3"):
        out[c] = nat[c] / nat["wind_capacity"]

    reg = d.groupby(["time", "region"])[["solar_rad", "solar_capacity", "wind_v", "wind_capacity"]].sum()
    solar = (reg["solar_rad"] / reg["solar_capacity"].where(reg["solar_capacity"] > 0)).unstack()
    wind = (reg["wind_v"] / reg["wind_capacity"].where(reg["wind_capacity"] > 0)).unstack()
    out = out.join(solar.add_prefix("solar_rad_r")).join(wind.add_prefix("wind_v_r"))

    # Vent des heures voisines : lisse les erreurs de calage horaire des fronts.
    out["wind_v_prev"], out["wind_v_next"] = out["wind_v"].shift(1), out["wind_v"].shift(-1)
    out["hour"], out["day_of_year"] = out.index.hour, out.index.day_of_year
    return out


def _columns(inputs: pd.DataFrame, kind: str) -> list[str]:
    own = [c for c in inputs if c.startswith(f"{kind}_") and c != f"{kind}_capacity"]
    return own + ["hour", "day_of_year"]


def fit_renewables(inputs: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """actual : 'solar_actual', 'wind_actual' (MW) indexés par time."""
    models = {}
    for kind in KINDS:
        cols = _columns(inputs, kind)
        y = (actual[f"{kind}_actual"].reindex(inputs.index) / inputs[f"{kind}_capacity"])
        ok = y.notna() & np.isfinite(y)
        models[kind] = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbose=-1,
        ).fit(inputs.loc[ok, cols], y[ok])
    return models


def predict_renewables(models: dict, inputs: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=inputs.index)
    for kind in KINDS:
        lf = models[kind].predict(inputs[_columns(inputs, kind)])
        out[f"{kind}_estimate"] = np.clip(lf, 0.0, 1.0) * inputs[f"{kind}_capacity"]
    return out


def walk_forward_renewables(inputs: pd.DataFrame, actual: pd.DataFrame,
                            burn_in_days: int = 90) -> pd.DataFrame:
    """Production estimée de chaque mois par un modèle qui n'a vu que le passé.

    Indispensable pour le modèle 2 : s'il apprenait sur des estimations faites en
    connaissant la réponse, il leur ferait trop confiance en réel. Les burn_in_days
    premiers jours n'ont pas d'estimation.
    """
    first = inputs.index.min() + pd.Timedelta(days=burn_in_days)
    starts = pd.date_range(first.normalize(), inputs.index.max(), freq="MS")
    starts = starts.union([first.normalize()])
    parts = []
    for i, m0 in enumerate(starts):
        m1 = starts[i + 1] if i + 1 < len(starts) else inputs.index.max() + pd.Timedelta(hours=1)
        train = inputs.index < m0 - EMBARGO
        block = inputs[(inputs.index >= m0) & (inputs.index < m1)]
        parts.append(predict_renewables(fit_renewables(inputs[train], actual), block))
    return pd.concat(parts)


def to_quarter_hours(estimates: pd.DataFrame) -> pd.DataFrame:
    """Estimations horaires -> pas de 15 min, par interpolation linéaire (dans l'heure seulement)."""
    idx = pd.date_range(estimates.index.min(), estimates.index.max() + pd.Timedelta(minutes=45),
                        freq="15min")
    return estimates.reindex(idx).interpolate("linear", limit=3)
