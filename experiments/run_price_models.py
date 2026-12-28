"""Étape 3 : quelles variables, quel historique et quel modèle pour le PRIX ?

Chaque mois est prédit par un modèle entraîné sur le passé seulement, avec la production
éolienne et solaire estimée par le modèle 1 (lui aussi entraîné sur le passé seulement).
Choix sur VALID (juil. 2024 - déc. 2025) ; TEST (2026) ne sert qu'à la note finale.

Une configuration s'écrit MODELE:historique:cible:blocs:réentraînement, par exemple
    LightGBM:2017:prix:base+gaz2+nuc:M
- historique : première année d'entraînement ; suffixe x = sans la crise (sept. 2021 - déc. 2022)
- cible      : prix, ou ecart (prix moins prix de la veille à la même heure)
- blocs      : cf. BLOCKS
- réentraînement : M (chaque mois) ou W (chaque semaine)

    python -u experiments/run_price_models.py CONFIG [CONFIG ...]           # choix
    python -u experiments/run_price_models.py --final CONFIG [CONFIG ...]   # note 2026
"""
from __future__ import annotations

import argparse
import time

import run_output_models as rom  # règle aussi le dossier de travail et l'encodage
import run_wind_sites as rws
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import src.models.pricing_from_meteo as pm
from src.data import loader, wind_sites as ws

GAS_START = "2017-10-23"  # premier cours du gaz disponible
END = rom.END
CACHE = rom.ROOT / "data" / "cache"
CRISIS = ("2021-09-01", "2022-12-31")

BLOCKS = {
    "base": ["load_forecast", "wind_estimate", "solar_estimate", "net_load_estimate",
             *pm.GRADIENT_FEATURES, *pm.GAS_FEATURES, *pm.LAG_FEATURES, *pm.TEMPORAL_FEATURES],
    "vieuxvent": [],  # comme base, mais éolien estimé avec l'ancien vent (10 m)
    "meteoFR": pm.METEO_FEATURES,
    "meteoReg": None,  # 5 variables x 13 régions
    "meteoDep": None,  # 5 variables x 96 départements
    "parc": ["solar_capacity_total", "wind_capacity_total"],
    "nuc": ["nuclear_gen_d2", "nuclear_gen_d2_trend"],
    # Arrêts planifiés : leurs prolongations fuitent un peu (cf. loader).
    "arrets": ["nuclear_planned_unavail", "nuclear_unavail_delta_1d", "thermal_residual"],
    "gaz2": ["gas_d1", "gas_d7", "gas_d28"],
    "hier": ["load_d1", "wind_d1", "solar_d1", "net_load_d1"],
    "prix2": ["p1_mean", "p1_min", "p1_max", "p1_last", "price_lag_2d", "price_mean7"],
    "neg": pm.NEG_FEATURES,
}


def estimates() -> pd.DataFrame:
    """Production estimée mois par mois depuis oct. 2017 (modèle 1 retenu à l'étape 1)."""
    path = CACHE / f"walk_forward_output_{END}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    x, x_obs = rom.inputs_since_2015(), rom.inputs_since_2015("observed")
    idx, total = x.index, x["wind_capacity"]
    actual = loader.load_renewable_generation(rom.START, END).set_index("time").reindex(idx)
    # Avant mars 2024, aucune prévision archivée : pas de recalage possible.
    windows = ((("2017-10-01", "2024-02-29"), "r"), (("2024-03-01", END), "mr"))

    def old_style(kind, weight):
        return pd.concat([rom.walk_forward(x, x_obs, actual[f"{kind}_actual"], kind, "LightGBM", 2016, prep, w, weight)
                          for w, prep in windows])

    c = ws.site_capacity()
    cap = c.reindex(c.index.union(idx.normalize().unique())).ffill().reindex(idx.normalize()).fillna(0.0).set_axis(idx)
    data = (x, x_obs, rws.cube("observed", idx), rws.cube("forecast", idx), cap, total, actual["wind_actual"])
    out = pd.DataFrame({
        "solar_estimate": old_style("solar", 1.0),
        "wind_estimate": rws.walk_forward("sites", "LightGBM", 30.0, data, ("2017-10-01", END)),
        "wind_estimate_old": old_style("wind", 30.0),
    })
    out.to_parquet(path)
    return out


def weather() -> pd.DataFrame:
    """Météo prévue (observée avant 2024) : France (pondérée population), régions, départements."""
    path = CACHE / f"price_weather_{END}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    parts = []
    for y in range(2017, 2027):
        lo, hi = max(f"{y}-01-01", "2017-10-01"), min(f"{y}-12-31", END)
        d = loader.load_meteo_known(lo, hi)
        wide = d.pivot(index="time", columns="code", values=pm.METEO_FEATURES).astype("float32")
        meta = d.drop_duplicates("code").set_index("code")
        out = {}
        for v in pm.METEO_FEATURES:
            w = meta["population"].reindex(wide[v].columns).astype(float)
            out[v] = (wide[v] * w).sum(axis=1) / w.sum()
            for reg, codes in meta["region"].groupby(meta["region"]):
                out[f"{v}__R{reg}"] = wide[v][codes.index].mean(axis=1)
            for code in wide[v].columns:
                out[f"{v}__{code}"] = wide[v][code]
        parts.append(pd.DataFrame(out).astype("float32"))
    out = pd.concat(parts)
    out.to_parquet(path)
    return out


def table(old_wind: bool = False, nuclear: bool = True, outages: bool = True) -> pd.DataFrame:
    """Une ligne par heure, toutes les variables candidates."""
    first = f"{pd.Timestamp(GAS_START) - pd.Timedelta(days=13):%Y-%m-%d}"
    est, met = estimates(), weather()
    x = rom.inputs_since_2015()[["solar_capacity", "wind_capacity"]]
    nat = met[pm.METEO_FEATURES].join(x).loc[first:].rename_axis("time").reset_index()
    sources = [loader.load_entsoe_data(first, END), loader.load_entsoe_forecasts(first, END),
               loader.load_gas_price(first, END)]
    if nuclear:
        sources.append(loader.load_nuclear_features(GAS_START, END, outages=outages))
    for d in sources:
        nat = nat.merge(d, on="time", how="left", validate="one_to_one")
    e = est[["solar_estimate"]].assign(wind_estimate=est["wind_estimate_old" if old_wind else "wind_estimate"])
    t = pm._prepare_features(nat, meteo_mode="national", renewables=e).set_index("time")

    def ago(s, days):
        return s.reindex(t.index - pd.Timedelta(days=days)).set_axis(t.index)

    # Ce qui change par rapport à la veille : le prix de la veille contient déjà le reste.
    for n in (1, 7, 28):
        t[f"gas_d{n}"] = t["gas_price"] - ago(t["gas_price"], n)
    for new, col in (("load_d1", "load_forecast"), ("wind_d1", "wind_estimate"),
                     ("solar_d1", "solar_estimate"), ("net_load_d1", "net_load_estimate")):
        t[new] = t[col] - ago(t[col], 1)
    # Prix de la veille (publiés à J-2) : niveau, extrêmes et dernière heure.
    day = t.index.normalize()
    g = t["price"].groupby(day).agg(["mean", "min", "max", "last"])
    g.index += pd.Timedelta(days=1)
    for c in g:
        t[f"p1_{c}"] = g[c].reindex(day).to_numpy()
    t["price_lag_2d"] = ago(t["price"], 2)
    t["price_mean7"] = sum(ago(t["price"], n) for n in range(1, 8)) / 7
    return t.join(met[[c for c in met if "__" in c]]).loc[GAS_START:]


def columns(t: pd.DataFrame, blocks: str) -> list[str]:
    cols = []
    for b in blocks.split("+"):
        if b == "meteoReg":
            cols += [c for c in t if "__R" in c]
        elif b == "meteoDep":
            cols += [c for c in t if "__" in c and "__R" not in c]
        else:
            cols += BLOCKS[b]
    missing = [c for c in cols if c not in t]
    if missing:
        raise ValueError(f"variables absentes : {missing}")
    return list(dict.fromkeys(cols))


def make(name: str, cols: list[str]):
    # Tailles comparables ; "LightGBM_petit" et "_grand" mesurent l'effet du réglage.
    trees = {"LightGBM": (800, 63), "LightGBM_petit": (500, 31), "LightGBM_grand": (1500, 63)}
    if name in trees or name == "LightGBM_L1":
        n, leaves = trees.get(name, (800, 63))
        return lgb.LGBMRegressor(
            n_estimators=n, learning_rate=0.03, num_leaves=leaves, min_child_samples=50, colsample_bytree=0.8,
            subsample=0.8, subsample_freq=1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
            objective="regression_l1" if name == "LightGBM_L1" else "regression")
    if name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=7, min_child_weight=20, colsample_bytree=0.8,
            subsample=0.8, reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=-1)
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.5, max_samples=0.5, random_state=42, n_jobs=-1))
    if name == "Ridge":
        return rom.make("Ridge", cols)
    raise ValueError(name)


def walk_forward(t: pd.DataFrame, spec: str, window) -> pd.Series:
    # "A&B&C:..." = moyenne des prévisions de plusieurs modèles, mêmes réglages.
    names, rest = spec.split(":", 1)
    if "&" in names:
        return sum(walk_forward(t, f"{n}:{rest}", window) for n in names.split("&")) / len(names.split("&"))
    name, since, target, blocks, freq = spec.split(":")
    cols = columns(t, blocks)
    ref = t["price_lag_1d"] if target == "ecart" else pd.Series(0.0, index=t.index)
    y = t["price"] - ref
    usable = y.notna() & (t.index >= f"{since.rstrip('x')}-01-01")
    if since.endswith("x"):
        usable &= (t.index < CRISIS[0]) | (t.index >= pd.Timestamp(CRISIS[1]) + pd.Timedelta(days=1))
    end = pd.Timestamp(window[1]) + pd.Timedelta(days=1)
    starts = pd.date_range(window[0], window[1], freq={"M": "MS", "W": "7D"}[freq])
    preds = []
    for m0, m1 in zip(starts, [*starts[1:], end]):
        tr, te = usable & (t.index < m0), (t.index >= m0) & (t.index < m1) & ref.notna()
        model = make(name, cols).fit(t.loc[tr, cols], y[tr])
        preds.append(pd.Series(model.predict(t.loc[te, cols]) + ref[te], index=t.index[te]))
    return pd.concat(preds)


def score(y: pd.Series, p: pd.Series, best: pd.Series | None = None) -> dict:
    j = pd.DataFrame({"y": y, "p": p}).dropna()
    e = j.p - j.y
    day = j.index.normalize()
    # La prévision classe-t-elle bien les heures d'une journée ? (utile pour une batterie)
    rank = j.groupby(day).apply(lambda g: g.y.corr(g.p, method="spearman"))
    out = dict(MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()), biais=e.mean(),
               R2=1 - (e ** 2).sum() / ((j.y - j.y.mean()) ** 2).sum(),
               rang_jour=rank.mean(), MAE_prix_neg=e[j.y <= 0].abs().mean(), n=len(j))
    if best is not None:
        # Écart de MAE avec la référence et son incertitude (blocs d'une semaine).
        d = (e.abs() - (best - y).abs().reindex(j.index)).dropna()
        weekly = d.groupby(d.index.to_period("W")).mean()
        out |= {"ecart_MAE": d.mean(), "incertitude": weekly.std() / np.sqrt(len(weekly))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    nuclear = any("nuc" in c or "arrets" in c for c in a.configs)
    t = table(nuclear=nuclear, outages=any("arrets" in c for c in a.configs))
    t_old = None
    window, out = (rom.TEST, "price_models_test2026") if a.final else (rom.VALID, "price_models_valid")
    csv, pq = rom.OUT / f"{out}.csv", rom.OUT / f"{out}.parquet"
    preds = pd.read_parquet(pq) if pq.exists() else pd.DataFrame({
        "reel": t["price"], "veille": t["price_lag_1d"], "semaine": t["price_lag_7d"]}).loc[window[0]:window[1]]
    y = preds["reel"]
    ref = "LightGBM:2017:prix:base:M"
    for spec in a.configs:
        if spec not in preds:
            t0, src = time.time(), t
            if "vieuxvent" in spec:
                t_old = src = table(old_wind=True, nuclear=False) if t_old is None else t_old
            preds[spec] = walk_forward(src, spec, window)
            preds.to_parquet(pq)
            secs = time.time() - t0
        else:
            secs = float("nan")
        r = score(y, preds[spec], preds.get(ref))
        print(f"{spec:62s} MAE {r['MAE']:.2f}  RMSE {r['RMSE']:.1f}  rang {r['rang_jour']:.3f}  neg {r['MAE_prix_neg']:.1f}"
              f"  vs base {r.get('ecart_MAE', np.nan):+.2f} ± {r.get('incertitude', np.nan):.2f}  ({secs:.0f}s)")
    rows = [{"config": c, **score(y, preds[c], preds.get(ref))} for c in preds if c != "reel"]
    pd.DataFrame(rows).sort_values("MAE").round(3).to_csv(csv, index=False)
    print(pd.DataFrame(rows[:2]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
