"""Backtest réaliste des deux modèles consécutifs, mois par mois.

    modèle 1 : météo + capacités               -> production solaire / éolienne
    modèle 2 : production estimée + conso + ... -> prix

Chaque mois de test est prédit par des modèles entraînés sur le passé seulement, avec
la météo PRÉVUE 48 h avant. Avant fév. 2024 (pas d'archive de prévisions), seul
l'entraînement utilise la météo observée.

    python -u experiments/run_two_stage.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

import numpy as np
import pandas as pd

import src.models.pricing_from_meteo as pm
from src.data import loader
from src.models.renewables import renewable_inputs, walk_forward_renewables

START, END = "2023-01-01", "2026-12-25"
TEST_START = "2024-07-01"  # >= 15 mois d'entraînement, météo prévue disponible
OUT = ROOT / "experiments" / "results"
EST = ["wind_estimate", "solar_estimate", "net_load_estimate", "net_load_grad", "solar_grad", "wind_grad"]


def weather(kind: str) -> pd.DataFrame:
    obs = loader.load_meteo_all(START, END)
    if kind == "forecast":
        fc = loader.load_meteo_all(loader.METEO_FC_START, END, source="forecast")
        obs = pd.concat([obs[obs["time"] < loader.METEO_FC_START], fc], ignore_index=True)
    return loader._attach_installed_capacity(obs)


def price_table(meteo: pd.DataFrame, estimates: pd.DataFrame | None) -> pd.DataFrame:
    df = meteo
    for nat in (loader.load_entsoe_data(START, END), loader.load_entsoe_forecasts(START, END),
                loader.load_gas_price(START, END)):
        df = df.merge(nat, on="time", how="left", validate="many_to_one")
    return pm._prepare_features(df, meteo_mode="department", renewables=estimates)


def regional(table: pd.DataFrame, region: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    # Météo moyenne par région (13 x 5 colonnes au lieu de 96 x 5).
    out = {}
    for var in pm.METEO_FEATURES:
        for reg, codes in region.groupby(region):
            out[f"{var}__R{reg}"] = table[[f"{var}__{c}" for c in codes.index]].mean(axis=1)
    out = pd.DataFrame(out)
    return pd.concat([table, out], axis=1), list(out)


def walk_forward(table: pd.DataFrame, cols: list[str]) -> pd.Series:
    known = table[table["price"].notna()]
    preds = []
    for m0 in pd.date_range(TEST_START, END, freq="MS"):
        tr = known[known["time"] < m0]
        te = known[(known["time"] >= m0) & (known["time"] < m0 + pd.offsets.MonthBegin(1))]
        if te.empty:
            continue
        model = pm._fit_model("LightGBM", tr[cols].to_numpy(float), tr["price"].to_numpy())
        preds.append(pd.Series(model.predict(te[cols].to_numpy(float)), index=te["time"]))
    return pd.concat(preds)


def scores(y: pd.Series, p: pd.Series) -> dict:
    e = p - y
    day = y.index.normalize()
    # Utile pour une batterie : la prévision classe-t-elle bien les heures d'un jour ?
    rank = pd.DataFrame({"y": y, "p": p}).groupby(day).apply(lambda g: g["y"].corr(g["p"], method="spearman"))
    neg = y <= 0
    return dict(MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()), R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                rang_jour=rank.mean(), biais_prix_neg=e[neg].mean(), n=len(y))


def main():
    actual = loader.load_renewable_generation(START, END).set_index("time")
    region = None
    tables, est = {}, {}
    for kind in ("forecast", "observed"):
        w = weather(kind)
        region = w.drop_duplicates("code").set_index("code")["region"]
        est[kind] = walk_forward_renewables(renewable_inputs(w), actual)
        tables[kind] = price_table(w, est[kind])
        if kind == "forecast":
            tables["formula"] = price_table(w, None)

    print("\n=== Modèle 1 : production (test depuis", TEST_START, ")")
    rows = []
    formula = tables["formula"].set_index("time")
    for name, src in (("ML, météo prévue", est["forecast"]), ("ML, météo observée", est["observed"]),
                      ("formule, météo prévue", formula)):
        for k in ("solar", "wind"):
            j = pd.DataFrame({"y": actual[f"{k}_actual"], "p": src[f"{k}_estimate"]}).loc[TEST_START:].dropna()
            rows.append(dict(source=name, filiere=k, reel_moy=j.y.mean(), prevu_moy=j.p.mean(),
                             MAE_MW=(j.p - j.y).abs().mean(),
                             nMAE_pct=100 * (j.p - j.y).abs().mean() / j.y.mean(), corr=j.y.corr(j.p)))
    m1 = pd.DataFrame(rows).round(3)
    print(m1.to_string(index=False))
    m1.to_csv(OUT / "two_stage_model1.csv", index=False)

    # Mêmes lignes d'entraînement pour toutes les variantes (après la période d'amorçage).
    first = est["forecast"].index.min()
    tables = {k: t[t["time"] >= first].reset_index(drop=True) for k, t in tables.items()}
    fc, reg_cols = regional(tables["forecast"], region)
    dept = pm._meteo_cols_of(tables["forecast"])
    base = ["load_forecast", "load_grad"] + pm.GAS_FEATURES + pm.LAG_FEATURES + pm.TEMPORAL_FEATURES
    cap = ["solar_capacity_total", "wind_capacity_total"]
    variants = {
        "A. météo brute, sans production": (tables["forecast"], dept + base + cap),
        "B. + production par formule": (tables["formula"], dept + base + cap + EST),
        "C. + production par ML (2 modèles)": (tables["forecast"], dept + base + cap + EST),
        "D. comme C, météo par région": (fc, reg_cols + base + cap + EST),
        "E. comme C, sans météo brute": (tables["forecast"], base + cap + EST),
        "F. comme C, météo OBSERVÉE (triche)": (tables["observed"], dept + base + cap + EST),
    }
    y = tables["forecast"].set_index("time")["price"].loc[TEST_START:].dropna()
    res = [dict(modele="Naïf : prix de la veille",
                **scores(*_common(y, tables["forecast"].set_index("time")["price_lag_1d"])))]
    preds = {"y": y}
    for name, (t, cols) in variants.items():
        t0 = time.time()
        p = walk_forward(t, cols)
        preds[name[0]] = p
        res.append(dict(modele=name, **scores(*_common(y, p)), n_var=len(cols), secs=time.time() - t0))
        print(f"{name} : MAE {res[-1]['MAE']:.2f} ({res[-1]['secs']:.0f}s)")
        pd.DataFrame(res).round(3).to_csv(OUT / "two_stage_model2.csv", index=False)
    pd.DataFrame(preds).to_parquet(OUT / "two_stage_predictions.parquet")
    print("\n=== Modèle 2 : prix (€/MWh)")
    print(pd.DataFrame(res).round(2).to_string(index=False))


def _common(y, p):
    j = pd.DataFrame({"y": y, "p": p}).dropna()
    return j["y"], j["p"]


if __name__ == "__main__":
    main()
