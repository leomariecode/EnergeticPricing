"""Étape 1 : quel modèle, et quel historique, pour la production solaire et éolienne ?

Chaque mois est prédit par un modèle entraîné sur le passé seulement (embargo de 2 jours),
avec la météo PRÉVUE 48 h avant. Le choix se fait sur VALID ; TEST (2026) ne sert qu'à
noter le modèle retenu, une seule fois.

Deux corrections sont testées, calculées à chaque mois sur le passé seulement :
- météo recalée : le vent prévu est ~11 % plus faible que l'observé (ERA5). Or on apprend
  sur l'observé avant fév. 2024. On ramène l'ancien au niveau du prévu (période commune).
- rendement récent : absorbe les dérives restantes (écrêtement, erreurs de capacité). On
  divise la production par capacité x météo x rendement des 365 derniers jours.

    python -u experiments/run_output_models.py                     # comparatif (VALID)
    python -u experiments/run_output_models.py --final solar=LightGBM:2016:mr wind=XGBoost:2018:mr
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import loader
from src.models.renewables import EMBARGO, KINDS, _columns, renewable_inputs

START, END = "2015-01-05", "2026-12-25"
VALID = ("2024-07-01", "2025-12-31")
TEST = ("2026-01-01", END)
STARTS = (2016, 2018, 2021, 2023)  # 2015 sert à amorcer le rendement récent
PREPS = ("", "m", "r", "mr")  # m = météo recalée, r = rendement récent
OUT = ROOT / "experiments" / "results"


def inputs_since_2015(source: str = "known") -> pd.DataFrame:
    # source : "known" (prévue dès fév. 2024, observée avant) ou "observed".
    # Année par année : 10 millions de lignes ne tiennent pas confortablement en mémoire.
    path = ROOT / "data" / "cache" / f"output_inputs_{source}_{START}_{END}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    parts, day = [], pd.Timedelta(days=1)
    load = {"known": loader.load_meteo_known, "observed": loader.load_meteo_all}[source]
    for y in range(2015, 2027):
        lo, hi = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(START)), min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(END))
        # Un jour de marge de chaque côté : certaines variables regardent l'heure voisine.
        a, b = max(lo - day, pd.Timestamp(START)), min(hi + day, pd.Timestamp(END))
        meteo = loader._attach_installed_capacity(load(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"))
        x = renewable_inputs(meteo)
        parts.append(x[(x.index >= lo) & (x.index < hi + day)])
    out = pd.concat(parts)
    out.to_parquet(path)
    return out


def make(name: str, cols: list[str]):
    if name == "Ridge":
        num = [c for c in cols if c != "hour"]
        prep = ColumnTransformer([("num", make_pipeline(SimpleImputer(), StandardScaler()), num),
                                  ("h", OneHotEncoder(handle_unknown="ignore"), ["hour"])])
        return make_pipeline(prep, Ridge(alpha=10.0))
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, max_features=0.5, max_samples=0.5, random_state=42, n_jobs=-1))
    if name == "LightGBM":  # réglages actuels de src/models/renewables.py
        return lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40, colsample_bytree=0.7,
            subsample=0.8, subsample_freq=1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1)
    if name == "XGBoost":  # mêmes ordres de grandeur, pour comparer à armes égales
        return xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.04, max_depth=6, min_child_weight=20, colsample_bytree=0.7,
            subsample=0.8, reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=-1)
    raise ValueError(name)


def prepare(x, x_obs, actual, kind, prep, m0):
    """Entrées et dénominateur (MW) du mois m0. Rien de postérieur à m0 - EMBARGO n'est utilisé."""
    past = x.index < m0 - EMBARGO
    if "m" in prep:
        both = past & (x.index >= loader.METEO_FC_START)
        cols = [c for c in x if c.startswith((f"{kind}_v", f"{kind}_rad", f"{kind}_cloud"))]
        ratio = x.loc[both, cols].mean() / x_obs.loc[both, cols].mean()
        x = x.copy()
        old = x.index < loader.METEO_FC_START
        x.loc[old, cols] = x.loc[old, cols] * ratio
    cap = x[f"{kind}_capacity"]
    if "r" not in prep:
        return x, cap
    weather = cap * (x["solar_rad"] if kind == "solar" else x["wind_v"] ** 2)
    ok = actual.notna() & past
    # Décalé de l'embargo ; au-delà du passé connu, on garde la dernière valeur.
    num, den = (s.where(ok).rolling("365D", min_periods=24 * 300).sum() for s in (actual, weather))
    k = (num / den).where(past).shift(int(EMBARGO / pd.Timedelta(hours=1))).ffill()
    return x, cap * k * 1000.0


MODELS = ("Ridge", "RandomForest", "LightGBM", "XGBoost")


def walk_forward(x0, x_obs, actual, kind, name, since: int, prep: str, window, weight: float = 1.0) -> pd.Series:
    # weight : poids des heures à météo prévue (dès fév. 2024), seules représentatives du réel.
    cols, preds = _columns(x0, kind), []
    for m0 in pd.date_range(*window, freq="MS"):
        x, base = prepare(x0, x_obs, actual, kind, prep, m0)
        lf = (actual / base).replace([np.inf, -np.inf], np.nan)
        tr = (x.index >= f"{since}-01-01") & (x.index < m0 - EMBARGO) & lf.notna().to_numpy()
        te = (x.index >= m0) & (x.index < min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(window[1]) + pd.Timedelta(days=1)))
        model = make(name, cols)
        w = np.where(x.index[tr] >= loader.METEO_FC_START, weight, 1.0)
        fit = {f"{model.steps[-1][0]}__sample_weight": w} if hasattr(model, "steps") else {"sample_weight": w}
        model.fit(x.loc[tr, cols], lf[tr], **(fit if weight != 1 else {}))
        p = np.clip(np.clip(model.predict(x.loc[te, cols]), 0, None) * base[te], 0, x.loc[te, f"{kind}_capacity"])
        preds.append(pd.Series(p, index=x.index[te]))
    return pd.concat(preds)


def score(y: pd.Series, p: pd.Series) -> dict:
    j = pd.DataFrame({"y": y, "p": p}).dropna()
    e, m = j.p - j.y, j.y.mean()
    return {"MAE_MW": e.abs().mean(), "nMAE_pct": 100 * e.abs().mean() / m,
            "RMSE_MW": np.sqrt((e ** 2).mean()), "biais_pct": 100 * e.mean() / m, "corr": j.y.corr(j.p), "n": len(j)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", nargs="+", metavar="filiere=MODELE:annee")
    ap.add_argument("--weights", action="store_true", help="poids des heures à météo prévue")
    a = ap.parse_args()
    x, x_obs = inputs_since_2015(), inputs_since_2015("observed")
    actual = loader.load_renewable_generation(START, END).set_index("time").reindex(x.index)
    lf = {k: (actual[f"{k}_actual"] / x[f"{k}_capacity"]).replace([np.inf, -np.inf], np.nan) for k in KINDS}

    if a.weights:
        rows = []
        for kind, names in (("wind", ("LightGBM", "XGBoost")), ("solar", ("RandomForest", "LightGBM"))):
            for name in names:
                for since in STARTS:
                    for w in (1, 3, 10, 30):
                        p = walk_forward(x, x_obs, actual[f"{kind}_actual"], kind, name, since, "mr", VALID, w)
                        rows.append({"filiere": kind, "modele": name, "depuis": since, "poids": w, **score(actual[f"{kind}_actual"], p)})
                        print("{filiere:5s} {modele:12s} {depuis} poids {poids:2d} nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  biais {biais_pct:+.1f}%".format(**rows[-1]))
        pd.DataFrame(rows).round(3).to_csv(OUT / "output_models_weights.csv", index=False)
        return

    if a.final:
        rows = []
        for spec in a.final:
            kind, cfg = spec.split("=")
            parts = [c.split(":") for c in cfg.split("+")]  # "A+B" = moyenne des deux
            p = sum(walk_forward(x, x_obs, actual[f"{kind}_actual"], kind, n, int(s), pr, TEST, float(*w) if w else 1.0)
                    for n, s, pr, *w in parts) / len(parts)
            rows.append({"filiere": kind, "modele": cfg, **score(actual[f"{kind}_actual"], p)})
        res = pd.DataFrame(rows).round(3)
        print(res.to_string(index=False))
        res.to_csv(OUT / "output_models_test2026.csv", index=False)
        return

    print("Production / capacité du registre, par année")
    print(pd.DataFrame(lf).groupby(x.index.year).agg(["mean", "max", "count"]).round(3).to_string())
    rows, preds = [], {}
    for kind in KINDS:
        y = actual[f"{kind}_actual"]
        preds[f"{kind}|reel"] = y.loc[VALID[0]:VALID[1]]
        # 1) quelles corrections, avec LightGBM ; 2) quel modèle, avec les meilleures.
        best = None
        for step in ("corrections", "modeles"):
            if step == "corrections":
                grid = [("LightGBM", s, p) for p in PREPS for s in STARTS]
            else:
                done = pd.DataFrame(rows).query("filiere == @kind")
                best = done.groupby("prep")["MAE_MW"].min().idxmin()
                grid = [(m, s, best) for m in MODELS if m != "LightGBM" for s in STARTS]
            for name, since, prep in grid:
                t0 = time.time()
                p = preds[f"{kind}|{name}:{since}:{prep}"] = walk_forward(x, x_obs, y, kind, name, since, prep, VALID)
                rows.append({"filiere": kind, "modele": name, "depuis": since, "prep": prep, **score(y, p), "secs": time.time() - t0})
                print("{filiere:5s} {modele:12s} {depuis} [{prep:2s}] nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  biais {biais_pct:+.1f}%  ({secs:.0f}s)".format(**rows[-1]))
                pd.DataFrame(rows).round(3).to_csv(OUT / "output_models_valid.csv", index=False)
    pd.DataFrame(preds).to_parquet(OUT / "output_models_valid.parquet")


if __name__ == "__main__":
    main()
