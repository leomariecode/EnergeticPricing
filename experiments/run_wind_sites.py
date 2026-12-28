"""Le vent à 100 m près des vrais parcs améliore-t-il la prévision éolienne ?

Même protocole que run_output_models.py : réentraînement mensuel sur le passé seulement,
météo prévue 48 h avant, choix sur juil. 2024 - déc. 2025, note finale sur 2026.

    python -u experiments/run_wind_sites.py [--final VARIANTE:MODELE:POIDS ...]
"""
from __future__ import annotations

import argparse

import run_output_models as rom  # règle aussi le dossier de travail et l'encodage
import numpy as np
import pandas as pd

from src.data import loader, wind_sites as ws
from src.models.renewables import EMBARGO, _columns

SINCE = "2016-01-01"
VARS = ["wind_speed_100m", "wind_speed_10m", "wind_gusts_10m", "wind_u", "wind_v", "temperature_2m"]
SPEEDS = VARS[:3]


def cube(source: str, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    # Une table heure x site par variable.
    end = rom.END if source == "forecast" else "2025-06-30"
    d = ws.load_wind_sites(ws.WIND_FC_START if source == "forecast" else rom.START, end, source)
    order = ws.sites()["site"]
    return {v: d.pivot(index="time", columns="site", values=v).reindex(index=index, columns=order) for v in VARS}


def power_curve(v_kmh):
    # Rendement type d'un parc : démarrage 3 m/s, pleine puissance 12 m/s, arrêt vers 25 m/s.
    v = v_kmh / 3.6
    return ((v ** 3 - 27) / (12 ** 3 - 27)).clip(0, 1).where(v < 25, 0.0)


def features(obs, fc, cap, m0) -> pd.DataFrame:
    """Variables éoliennes du mois m0. Recalage observé -> prévu par site, sur le passé."""
    idx = cap.index
    is_fc = idx >= ws.WIND_FC_START
    both = is_fc & (idx < m0 - EMBARGO) & obs[VARS[0]].notna().all(axis=1).to_numpy()
    x = {}
    for v in VARS:
        o = obs[v]
        if v in SPEEDS:
            # Avant toute prévision archivée, pas de recalage possible (ni nécessaire).
            o = o * (fc[v][both].mean() / o[both].mean()).fillna(1.0)
        x[v] = fc[v].where(np.repeat(is_fc[:, None], o.shape[1], 1), o)
    share = cap.div(cap.sum(axis=1), axis=0)
    sea = [c for c in cap if c.startswith("M")]
    pc = power_curve(x["wind_speed_100m"])
    out = pd.DataFrame({
        "pc": (pc * share).sum(axis=1, min_count=1),
        "v100": (x["wind_speed_100m"] * share).sum(axis=1, min_count=1),
        "v10": (x["wind_speed_10m"] * share).sum(axis=1, min_count=1),
        "gust": (x["wind_gusts_10m"] * share).sum(axis=1, min_count=1),
        "u": (x["wind_u"] * share).sum(axis=1, min_count=1), "v": (x["wind_v"] * share).sum(axis=1, min_count=1),
        "temp": (x["temperature_2m"] * share).sum(axis=1, min_count=1),
        "pc_sea": (pc[sea] * share[sea]).sum(axis=1), "share_sea": share[sea].sum(axis=1),
        "pc_std": pc.std(axis=1),
    }, index=idx)
    # Lissage autour de l'heure : une prévision se trompe surtout sur l'horaire des fronts.
    for h in (1, 3):
        out[f"pc_m{h}"], out[f"pc_p{h}"] = out["pc"].shift(h), out["pc"].shift(-h)
    out["pc_7h"] = out["pc"].rolling(7, center=True, min_periods=1).mean()
    out["hour"], out["doy"] = idx.hour, idx.day_of_year
    return out.join(x["wind_speed_100m"].add_prefix("v100_"))


def walk_forward(variant, name, weight, data, window) -> pd.Series:
    old, old_obs, obs, fc, cap, total, y = data
    preds = []
    for m0 in pd.date_range(*window, freq="MS"):
        past = old.index < m0 - EMBARGO
        x_old, base_old = rom.prepare(old, old_obs, y, "wind", "mr", m0)
        cols_old = _columns(old, "wind")
        if variant == "ancien":
            x, base = x_old[cols_old], base_old
        else:
            x = features(obs, fc, cap, m0)
            if variant == "national":
                x = x[[c for c in x if not c.startswith("v100_")]]
            elif variant == "tout":
                x = x.join(x_old[[c for c in cols_old if c not in ("hour", "day_of_year")]])
            ref = total * x["pc"]
            ok = past & y.notna().to_numpy() & ref.notna().to_numpy()
            num, den = (s.where(ok).rolling("365D", min_periods=24 * 300).sum() for s in (y, ref))
            base = total * (num / den).where(past).shift(int(EMBARGO / pd.Timedelta(hours=1))).ffill()
        lf = (y / base).replace([np.inf, -np.inf], np.nan)
        tr = (x.index >= SINCE) & past & lf.notna().to_numpy()
        te = (x.index >= m0) & (x.index < min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(window[1]) + pd.Timedelta(days=1)))
        w = np.where(x.index[tr] >= ws.WIND_FC_START, weight, 1.0)
        model = rom.make(name, list(x.columns)).fit(x[tr], lf[tr], sample_weight=w)
        preds.append(pd.Series(np.clip(model.predict(x[te]) * base[te], 0, total[te]), index=x.index[te]))
    return pd.concat(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", nargs="+")
    a = ap.parse_args()
    old, old_obs = rom.inputs_since_2015(), rom.inputs_since_2015("observed")
    idx, total = old.index, old["wind_capacity"]
    y = loader.load_renewable_generation(rom.START, rom.END).set_index("time")["wind_actual"].reindex(idx)
    c = ws.site_capacity()
    cap = c.reindex(c.index.union(idx.normalize().unique())).ffill().reindex(idx.normalize()).fillna(0.0).set_axis(idx)
    data = (old, old_obs, cube("observed", idx), cube("forecast", idx), cap, total, y)

    if a.final:
        todo, window, out = [(v, m, float(w)) for v, m, w in (s.split(":") for s in a.final)], rom.TEST, "wind_sites_test2026"
    else:
        todo = [(v, "LightGBM", w) for v in ("ancien", "national", "sites", "tout") for w in (3.0, 30.0)]
        todo += [("sites", "XGBoost", 30.0), ("tout", "XGBoost", 30.0)]
        window, out = rom.VALID, "wind_sites_valid"
    rows, preds = [], {"reel": y.loc[window[0]:window[1]]}
    for v, m, w in todo:
        p = preds[f"{v}:{m}:{w:g}"] = walk_forward(v, m, w, data, window)
        rows.append({"variante": v, "modele": m, "poids": w, **rom.score(y, p)})
        print("{variante:9s} {modele:9s} poids {poids:3.0f} nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  biais {biais_pct:+.1f}%  corr {corr:.3f}".format(**rows[-1]))
        pd.DataFrame(rows).round(3).to_csv(rom.OUT / f"{out}.csv", index=False)
    pd.DataFrame(preds).to_parquet(rom.OUT / f"{out}.parquet")


if __name__ == "__main__":
    main()
