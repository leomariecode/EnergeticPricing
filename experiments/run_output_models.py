"""Which model, and how much history, for solar and wind output?

Each month is predicted by a model trained on the past only (2-day embargo), with weather
FORECAST 48 h ahead. Choices are made on VALID; TEST (2026) only scores the chosen model, once.

Two corrections are tested, computed for each month from the past only:
- m, rescaled weather: forecast wind is ~11% weaker than observed (ERA5), and training uses
  observed weather before Feb 2024. Old weather is brought to the forecast level.
- r, recent yield: absorbs the remaining drifts (curtailment, capacity errors). Output is
  divided by capacity x yield over the last 365 days.

    python -u experiments/run_output_models.py                     # comparison (VALID)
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
from src.models.renewables import EMBARGO, KINDS, columns, lgbm, weather_inputs

START, END = "2015-01-05", "2026-12-25"
VALID = ("2024-07-01", "2025-12-31")
TEST = ("2026-01-01", END)
STARTS = (2016, 2018, 2021, 2023)  # 2015 warms up the recent yield
PREPS = ("", "m", "r", "mr")  # m = rescaled weather, r = recent yield
OUT = ROOT / "experiments" / "results"


def inputs_since_2015(source: str = "known") -> pd.DataFrame:
    return weather_inputs(source, END)


def make(name: str, cols: list[str]):
    if name == "Ridge":
        num = [c for c in cols if c != "hour"]
        prep = ColumnTransformer([("num", make_pipeline(SimpleImputer(), StandardScaler()), num),
                                  ("h", OneHotEncoder(handle_unknown="ignore"), ["hour"])])
        return make_pipeline(prep, Ridge(alpha=10.0))
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, max_features=0.5, max_samples=0.5, random_state=42, n_jobs=-1))
    if name == "LightGBM":
        return lgbm()
    if name == "XGBoost":  # similar sizes, for a fair comparison
        return xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.04, max_depth=6, min_child_weight=20, colsample_bytree=0.7,
            subsample=0.8, reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=-1)
    raise ValueError(name)


def prepare(x, x_obs, actual, kind, prep, m0):
    """Inputs and denominator (MW) for month m0. Nothing after m0 - EMBARGO is used."""
    past = x.index < m0 - EMBARGO
    if "m" in prep:  # see renewables.rescale_observed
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
    # see renewables.recent_yield
    num, den = (s.where(ok).rolling("365D", min_periods=24 * 300).sum() for s in (actual, weather))
    k = (num / den).where(past).shift(int(EMBARGO / pd.Timedelta(hours=1))).ffill()
    return x, cap * k * 1000.0


MODELS = ("Ridge", "RandomForest", "LightGBM", "XGBoost")


def walk_forward(x0, x_obs, actual, kind, name, since: int, prep: str, window, weight: float = 1.0) -> pd.Series:
    # weight: weight of hours with forecast weather (from Feb 2024), the only realistic ones.
    cols, preds = columns(x0, kind), []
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
            "RMSE_MW": np.sqrt((e ** 2).mean()), "bias_pct": 100 * e.mean() / m, "corr": j.y.corr(j.p), "n": len(j)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", nargs="+", metavar="source=MODEL:year")
    ap.add_argument("--weights", action="store_true", help="weight of hours with forecast weather")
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
                        rows.append({"source": kind, "model": name, "since": since, "weight": w, **score(actual[f"{kind}_actual"], p)})
                        print("{source:5s} {model:12s} {since} weight {weight:2d} nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  bias {bias_pct:+.1f}%".format(**rows[-1]))
        pd.DataFrame(rows).round(3).to_csv(OUT / "output_models_weights.csv", index=False)
        return

    if a.final:
        rows = []
        for spec in a.final:
            kind, cfg = spec.split("=")
            parts = [c.split(":") for c in cfg.split("+")]  # "A+B" = average of both
            p = sum(walk_forward(x, x_obs, actual[f"{kind}_actual"], kind, n, int(s), pr, TEST, float(*w) if w else 1.0)
                    for n, s, pr, *w in parts) / len(parts)
            rows.append({"source": kind, "model": cfg, **score(actual[f"{kind}_actual"], p)})
        res = pd.DataFrame(rows).round(3)
        print(res.to_string(index=False))
        res.to_csv(OUT / "output_models_test2026.csv", index=False)
        return

    print("Output / registry capacity, per year")
    print(pd.DataFrame(lf).groupby(x.index.year).agg(["mean", "max", "count"]).round(3).to_string())
    rows, preds = [], {}
    for kind in KINDS:
        y = actual[f"{kind}_actual"]
        preds[f"{kind}|actual"] = y.loc[VALID[0]:VALID[1]]
        # 1) which corrections, with LightGBM; 2) which model, with the best ones.
        best = None
        for step in ("corrections", "models"):
            if step == "corrections":
                grid = [("LightGBM", s, p) for p in PREPS for s in STARTS]
            else:
                done = pd.DataFrame(rows).query("source == @kind")
                best = done.groupby("prep")["MAE_MW"].min().idxmin()
                grid = [(m, s, best) for m in MODELS if m != "LightGBM" for s in STARTS]
            for name, since, prep in grid:
                t0 = time.time()
                p = preds[f"{kind}|{name}:{since}:{prep}"] = walk_forward(x, x_obs, y, kind, name, since, prep, VALID)
                rows.append({"source": kind, "model": name, "since": since, "prep": prep, **score(y, p), "secs": time.time() - t0})
                print("{source:5s} {model:12s} {since} [{prep:2s}] nMAE {nMAE_pct:.2f}%  RMSE {RMSE_MW:.0f}  bias {bias_pct:+.1f}%  ({secs:.0f}s)".format(**rows[-1]))
                pd.DataFrame(rows).round(3).to_csv(OUT / "output_models_valid.csv", index=False)
    pd.DataFrame(preds).to_parquet(OUT / "output_models_valid.parquet")


if __name__ == "__main__":
    main()
