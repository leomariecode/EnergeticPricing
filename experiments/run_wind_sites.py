"""Does 100 m wind near the real wind farms improve the wind output forecast?

Same protocol as run_output_models.py: monthly retraining on the past only, weather forecast
48 h ahead, choice on Jul 2024 - Dec 2025, final score on 2026.

    python -u experiments/run_wind_sites.py [--final VARIANT:MODEL:WEIGHT ...]
"""
from __future__ import annotations

import argparse

import run_output_models as rom  # also sets the working directory and encoding
import numpy as np
import pandas as pd

from src.data import loader, wind_sites as ws
from src.models.renewables import EMBARGO, columns, site_capacity, wind_cube, wind_features, wind_month

SINCE = "2016-01-01"


def walk_forward(variant, name, weight, data, window) -> pd.Series:
    old, old_obs, obs, fc, cap, total, y = data
    preds = []
    for m0 in pd.date_range(*window, freq="MS"):
        past = old.index < m0 - EMBARGO
        x_old, base_old = rom.prepare(old, old_obs, y, "wind", "mr", m0)
        cols_old = columns(old, "wind")
        if variant == "old":
            x, base = x_old[cols_old], base_old
        else:
            x = wind_features(obs, fc, cap, m0)
            if variant == "national":
                x = x[[c for c in x if not c.startswith("v100_")]]
            elif variant == "all":
                x = x.join(x_old[[c for c in cols_old if c not in ("hour", "day_of_year")]])
            base = wind_month(x, total, y, m0)[1]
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
    data = (old, old_obs, wind_cube("observed", idx), wind_cube("forecast", idx), site_capacity(idx), total, y)

    if a.final:
        todo, window, out = [(v, m, float(w)) for v, m, w in (s.split(":") for s in a.final)], rom.TEST, "wind_sites_test2026"
    else:
        todo = [(v, "LightGBM", w) for v in ("old", "national", "sites", "all") for w in (3.0, 30.0)]
        todo += [("sites", "XGBoost", 30.0), ("all", "XGBoost", 30.0)]
        window, out = rom.VALID, "wind_sites_valid"
    rows, preds = [], {"actual": y.loc[window[0]:window[1]]}
    for v, m, w in todo:
        p = preds[f"{v}:{m}:{w:g}"] = walk_forward(v, m, w, data, window)
        rows.append({"variant": v, "model": m, "weight": w, **rom.score(y, p)})
        print("{variant:9s} {model:9s} weight {weight:3.0f} nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  bias {bias_pct:+.1f}%  corr {corr:.3f}".format(**rows[-1]))
        pd.DataFrame(rows).round(3).to_csv(rom.OUT / f"{out}.csv", index=False)
    pd.DataFrame(preds).to_parquet(rom.OUT / f"{out}.parquet")


if __name__ == "__main__":
    main()
