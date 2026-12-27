import hashlib
import json
from pathlib import Path

import holidays
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


_FR_HOLIDAYS = holidays.country_holidays("FR")


def _infer_freq_tag(time_series) -> str:
    # Détecte si le pas de temps des données est horaire ou 15-min, à partir
    # du pas médian observé. Sert à la fois pour le cache modèle et pour les logs.
    t = pd.to_datetime(time_series).drop_duplicates().sort_values()
    if len(t) < 2:
        return "1h"
    median_step = t.diff().dropna().median()
    return "15min" if median_step <= pd.Timedelta("16min") else "1h"


METEO_FEATURES = [
    "temperature_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

# Équilibre offre/demande anticipé, driver principal du prix. Seule la conso vient
# d'ENTSO-E ; la production renouvelable est estimée par nos soins (météo x capacité
# installée, cf. _renewable_potential) pour ne pas dépendre de prévisions officielles
# publiées après l'enchère.
SUPPLY_DEMAND_FEATURES = [
    "load_forecast",
    "wind_estimate",
    "solar_estimate",
    "net_load_estimate",  # load - (wind + solar), proxy de la demande résiduelle
]

TEMPORAL_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

# Prix day-ahead des pays voisins (couplage de marché). ATTENTION : le DA de tous
# les pays couplés est fixé simultanément par l'algorithme EUPHEMIA -> en usage
# "prévision pure" du lendemain, le prix voisin n'est pas connu à l'avance non plus.
# Réservé à la reconstruction a posteriori.
NEIGHBOUR_PRICE_FEATURES = [
    "price_DE",
    "price_BE",
    "price_ES",
    "price_IT",
    "price_CH",
]

# Prix du gaz TTF (référence européenne, EUR/MWh). Dès qu'une centrale CCGT est
# en marge, le gaz fixe le prix marginal de l'électricité : c'est un driver direct
# du prix day-ahead. Clôture de J-2, la dernière connue à l'enchère -> pas de fuite.
# Optionnel (cf. _select_available).
GAS_FEATURES = [
    "gas_price",
]

# Parc nucléaire (cf. loader.load_nuclear_features) : production moyenne de J-2
# et sa tendance hebdo (aucune fuite), MW en arrêt planifié à l'heure h (fuite
# faible : seules les prolongations d'arrêts déjà annoncés sont connues ex post).
NUCLEAR_FEATURES = [
    "nuclear_gen_d2",
    "nuclear_gen_d2_trend",
    "nuclear_planned_unavail",
]

# Dérivées du nucléaire : ce que le prix de la veille ne peut pas contenir.
#   nuclear_unavail_delta_1d : variation des arrêts planifiés J vs J-1 (même heure)
#   thermal_residual         : demande résiduelle - nucléaire disponible estimé
#                              (= production J-2 corrigée des arrêts planifiés
#                              intervenus depuis J-2) -> ce qui reste au gaz/charbon.
NUCLEAR_DERIVED_FEATURES = [
    "nuclear_unavail_delta_1d",
    "thermal_residual",
]

# Features ciblées sur les prix négatifs (10h-16h, week-ends et ponts, avril-juin) :
#   renewable_share  : (éolien + solaire estimés) / conso prévue -> excès de fatal
#   is_bridge        : jour de pont (entre un férié et un week-end)
#   solar_x_offday   : solaire estimé un jour non travaillé (week-end, férié, pont)
#   neg_hours_d1/_d7 : nb d'heures à prix <= 0 à J-1 / J-7 (épisodes en vagues)
#   price_min_d1     : prix minimum de J-1 (profondeur du dernier épisode)
# Les prix de J-1 sont publiés à J-2 midi : connus avant l'enchère de J.
NEG_FEATURES = [
    "renewable_share",
    "is_bridge",
    "solar_x_offday",
    "neg_hours_d1",
    "neg_hours_d7",
    "price_min_d1",
]

# Capacité installée renouvelable (registre national, agrégée par département) et
# "potentiel" de production = somme sur les départements de capacité × ressource
# météo locale. Le potentiel estime directement la production solaire/éolienne
# attendue -> driver majeur du prix (un fort potentiel écrase le prix, parfois
# jusqu'au négatif). Bien plus prédictif que la météo brute, et sans surcoût de
# téléchargement (la capacité commune est agrégée au département déjà chargé).
CAPACITY_FEATURES = [
    "solar_potential",
    "wind_potential",
    "solar_capacity_total",
    "wind_capacity_total",
]

# Activé automatiquement quand le pas de temps est sub-horaire (cf. _prepare_features).
SUBHOURLY_TEMPORAL_FEATURES = [
    "quarter_of_hour",
    "minute_of_day_sin",
    "minute_of_day_cos",
]

# Gradients (variations pas-à-pas) de l'offre et de la demande. Ce sont les *rampes*
# (montée solaire le matin, chute le soir, rampe de conso) qui causent les pics
# de prix, surtout au pas 15-min -> features les plus utiles pour les spikes.
GRADIENT_FEATURES = [
    "net_load_grad",
    "load_grad",
    "solar_grad",
    "wind_grad",
]

# Lags du prix : prix d'il y a 1 jour et 1 semaine au même créneau. Pas de fuite
# tant que l'horizon de prédiction est >= 24 h (cas prévision J+1). Très informatif
# car le prix est fortement auto-corrélé jour-à-jour et semaine-à-semaine.
LAG_FEATURES = [
    "price_lag_1d",
    "price_lag_7d",
]

# Définition d'un "pic" : prix hors de l'intervalle [q05, q95] du jeu d'entraînement
# (hausses de scarcité OU prix négatifs). Un classifieur dédié apprend à les détecter,
# car un régresseur MSE seul lisse systématiquement les extrêmes.
SPIKE_LOW_Q = 0.05
SPIKE_HIGH_Q = 0.95

MODEL_DIR = Path("results/models")
# À incrémenter si l'algorithme d'entraînement change : invalide les modèles en cache.
MODEL_VERSION = 3
LGBM_TYPES = ("LightGBM", "LightGBM_hurdle")


def model_learn(
    data: pd.DataFrame,
    model_type: str,
    n_splits: int = 5,
    meteo_mode: str = "department",
    use_neighbour_prices: bool = False,
    neg_features: bool = False,
    nuclear_derived: bool = True,
    objective: str | None = None,
    renewables: pd.DataFrame | None = None,
):
    """Valide (rolling-origin) puis entraîne un modèle ; renvoie un bundle (dict).

    use_neighbour_prices : prix DA voisins, fixés en même temps que le prix FR ->
        reconstruction a posteriori seulement, jamais une prévision.
    neg_features : ajoute NEG_FEATURES (hors du modèle principal).
    nuclear_derived : ajoute NUCLEAR_DERIVED_FEATURES si le nucléaire est chargé.
    objective : perte LightGBM (L2 par défaut).
    renewables : production estimée par le modèle 1, HORS ÉCHANTILLON (cf.
        renewables.walk_forward_renewables). Sinon, estimation par formule.
    """
    df = _prepare_features(data, drop_missing_price=True, meteo_mode=meteo_mode,
                           renewables=renewables)
    capacity = CAPACITY_FEATURES
    if renewables is not None:
        # Période d'amorçage du modèle 1 : pas d'estimation, donc pas d'apprentissage.
        df = df[df["wind_estimate"].notna() & df["solar_estimate"].notna()].reset_index(drop=True)
        # Les potentiels (formule) font double emploi avec le modèle 1.
        capacity = [c for c in CAPACITY_FEATURES if not c.endswith("_potential")]
    if df.empty:
        raise ValueError("Aucune heure avec prix réel : impossible d'entraîner.")
    freq_tag = _infer_freq_tag(df["time"])

    # Une feature optionnelle n'est gardée que si elle couvre >= 60% du jeu.
    feature_cols = _meteo_cols_of(df) + _select_available(
        df,
        SUPPLY_DEMAND_FEATURES
        + (NEIGHBOUR_PRICE_FEATURES if use_neighbour_prices else [])
        + GAS_FEATURES + NUCLEAR_FEATURES
        + (NUCLEAR_DERIVED_FEATURES if nuclear_derived else [])
        + capacity + GRADIENT_FEATURES + LAG_FEATURES
        + (NEG_FEATURES if neg_features else [])
        + TEMPORAL_FEATURES + SUBHOURLY_TEMPORAL_FEATURES,
    )
    X, y = _build_feature_matrix(df, feature_cols), df["price"].values
    n_splits = min(n_splits, max(2, len(df) // 24))  # garde-fou pour petits jeux

    # Cache : le nom contient une empreinte des données, features et réglages.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    key = _fingerprint(df["time"], X, y, feature_cols, model_type, n_splits, objective)
    cache_path = MODEL_DIR / f"{model_type}_{freq_tag}_{key}.pkl"
    if cache_path.exists():
        print(f"[model_learn] Modèle identique déjà entraîné : {cache_path}")
        bundle = joblib.load(cache_path)
        _print_scores(bundle)
        return bundle

    print(f"[model_learn] {model_type} : {len(df)} pas de temps, {len(feature_cols)} features")
    cv_scores = {"train": [], "test": []}
    spike_cv, fold_details, oof = [], [], []
    for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
        model = _fit_model(model_type, X[tr], y[tr], objective)
        fold_scores = _compute_fold_scores(model, X[tr], y[tr], X[te], y[te])
        for split in ("train", "test"):
            cv_scores[split].append(fold_scores[split])
        times = df["time"].iloc[te]
        fold_details.append({
            **fold_scores["test"],
            "test_start": times.iloc[0].isoformat(), "test_end": times.iloc[-1].isoformat(),
        })
        oof.append(pd.DataFrame({
            "time": times.values, "y_true": y[te], "y_pred": model.predict(X[te]), "fold": fold,
        }))

        # Classifieur de pic : seuils calculés sur le train du pli uniquement.
        s_tr, lo, hi = _spike_labels(y[tr])
        if len(np.unique(s_tr)) > 1:
            clf = _build_spike_classifier().fit(X[tr], s_tr)
            s_te = ((y[te] < lo) | (y[te] > hi)).astype(int)
            spike_cv.append(_spike_metrics(s_te, clf.predict(X[te])))
        print(
            f"[model_learn] Pli {fold}/{n_splits} : train n={len(tr)} | test n={len(te)} "
            f"R²={fold_scores['test']['r2']:.3f} MAE={fold_scores['test']['mae']:.2f} €/MWh"
        )

    scores = _aggregate_cv_scores(cv_scores)
    scores["folds"] = fold_details
    if spike_cv:
        scores["spike"] = _aggregate_spike_scores(spike_cv)
    scores["time_test_start"] = fold_details[-1]["test_start"]
    scores["time_test_end"] = fold_details[-1]["test_end"]

    print("[model_learn] Entraînement final sur tout le jeu de données")
    is_spike, q_lo, q_hi = _spike_labels(y)
    oof = pd.concat(oof, ignore_index=True)
    bundle = {
        "model": _fit_model(model_type, X, y, objective),
        "model_type": model_type,
        "feature_cols": feature_cols,
        "meteo_mode": meteo_mode,
        "ml_renewables": renewables is not None,
        "start": df["time"].min().strftime("%Y%m%d"),
        "end": df["time"].max().strftime("%Y%m%d"),
        "freq": freq_tag,
        "n_total": len(X),
        "n_splits": n_splits,
        "scores": scores,
        "spike_model": (_build_spike_classifier().fit(X, is_spike)
                        if len(np.unique(is_spike)) > 1 else None),
        "spike_thresholds": {"low": q_lo, "high": q_hi},
        # Prédictions hors échantillon de chaque pli : seule base honnête pour
        # comparer prédit et réel sur une date passée.
        "oof_pred": oof,
        "last_fold_pred": oof[oof["fold"] == n_splits].drop(columns="fold").reset_index(drop=True),
    }
    _print_scores(bundle)
    joblib.dump(bundle, cache_path)
    print(f"[model_learn] Modèle sauvegardé : {cache_path}")
    return bundle


def _fingerprint(times, X, y, feature_cols, model_type, n_splits, objective) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(times, dtype="datetime64[ns]").tobytes())
    h.update(np.ascontiguousarray(X, dtype=float).tobytes())
    h.update(np.ascontiguousarray(y, dtype=float).tobytes())
    h.update(json.dumps([MODEL_VERSION, model_type, n_splits, objective, feature_cols]).encode())
    if model_type != "LightGBM_hurdle":
        h.update(repr(_build_model(model_type)).encode())  # hyper-paramètres
    return h.hexdigest()[:12]


def _spike_labels(y):
    # Pic = prix hors [q05, q95] de y. Renvoie (labels, seuil bas, seuil haut).
    lo, hi = float(np.quantile(y, SPIKE_LOW_Q)), float(np.quantile(y, SPIKE_HIGH_Q))
    return ((y < lo) | (y > hi)).astype(int), lo, hi


def _select_available(df: pd.DataFrame, candidates: list[str], min_cov: float = 0.6) -> list[str]:
    # Garde les colonnes présentes ET couvertes à >= min_cov (fraction de non-NaN).
    return [
        c for c in candidates
        if c in df.columns and df[c].notna().mean() >= min_cov
    ]


def _build_spike_classifier():
    # LightGBM en classification binaire, class_weight='balanced' car les pics
    # ne représentent qu'~10 % des pas de temps.
    return lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=30,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _spike_metrics(y_true, y_pred) -> dict:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_spikes": int(np.sum(y_true)),
    }


def _aggregate_spike_scores(rows: list[dict]) -> dict:
    out = {}
    for metric in ("precision", "recall", "f1"):
        vals = [r[metric] for r in rows]
        out[metric] = float(np.mean(vals))
        out[f"{metric}_std"] = float(np.std(vals))
    out["n_spikes"] = int(np.mean([r["n_spikes"] for r in rows]))
    return out


def _compute_fold_scores(model, X_train, y_train, X_test, y_test) -> dict:
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    return {
        "train": {
            "r2": float(r2_score(y_train, y_train_pred)),
            "mae": float(mean_absolute_error(y_train, y_train_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            "n": int(len(y_train)),
        },
        "test": {
            "r2": float(r2_score(y_test, y_test_pred)),
            "mae": float(mean_absolute_error(y_test, y_test_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            "n": int(len(y_test)),
            **_negative_regime_scores(y_test, y_test_pred),
        },
    }


def _negative_regime_scores(y_true, y_pred) -> dict:
    # Erreur sur les heures à prix <= 0 (biais > 0 = le modèle les surestime) et
    # sur les autres heures, pour vérifier qu'on ne dégrade pas le régime normal.
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    neg = y_true <= NEG_THRESHOLD
    out = {"n_neg": int(neg.sum())}
    if neg.any():
        out["mae_neg"] = float(np.mean(np.abs(y_pred[neg] - y_true[neg])))
        out["bias_neg"] = float(np.mean(y_pred[neg] - y_true[neg]))
    if (~neg).any():
        out["mae_pos"] = float(np.mean(np.abs(y_pred[~neg] - y_true[~neg])))
    return out


def _aggregate_cv_scores(cv_scores: dict) -> dict:
    def agg(rows, metric):
        vals = [r[metric] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    out = {}
    for split in ("train", "test"):
        rows = cv_scores[split]
        r2_m, r2_s = agg(rows, "r2")
        mae_m, mae_s = agg(rows, "mae")
        rmse_m, rmse_s = agg(rows, "rmse")
        out[split] = {
            "r2": r2_m,
            "r2_std": r2_s,
            "mae": mae_m,
            "mae_std": mae_s,
            "rmse": rmse_m,
            "rmse_std": rmse_s,
            "n": int(np.mean([r["n"] for r in rows])),
        }
    return out


def _fmt(mean: float, std: float | None, fmt: str = ".3f", unit: str = "") -> str:
    if std is None or np.isnan(std):
        return f"{mean:{fmt}}{unit}"
    return f"{mean:{fmt}} ± {std:{fmt}}{unit}"


def _print_scores(bundle: dict) -> None:
    s = bundle.get("scores") or {}
    train = s.get("train", {})
    test = s.get("test", {})
    n_splits = bundle.get("n_splits")
    print("=" * 72)
    print(f"[model_score] Modèle '{bundle.get('model_type')}' — caractéristiques :")
    print(f"  - Plage entraînement   : {bundle.get('start')} -> {bundle.get('end')}")
    feats = bundle.get("feature_cols") or []
    n_meteo = sum("__" in c for c in feats)
    others = [c for c in feats if "__" not in c]
    print(f"  - Features ({len(feats)}) : {n_meteo} météo par département + {others}")
    if "time_test_start" in s:
        print(f"  - Dernier pli test     : {s.get('time_test_start')} -> {s.get('time_test_end')}")
    print(f"  - Heures totales       : {bundle.get('n_total')}")
    if n_splits:
        print(f"  - Validation           : TimeSeriesSplit, {n_splits} plis (rolling-origin)")
    if train:
        print(
            f"  - Train  R²={_fmt(train['r2'], train.get('r2_std'))}  "
            f"MAE={_fmt(train['mae'], train.get('mae_std'), '.2f', ' €/MWh')}  "
            f"RMSE={_fmt(train['rmse'], train.get('rmse_std'), '.2f', ' €/MWh')}  "
            f"(n moy ≈ {train.get('n')})"
        )
    if test:
        print(
            f"  - Test   R²={_fmt(test['r2'], test.get('r2_std'))}  "
            f"MAE={_fmt(test['mae'], test.get('mae_std'), '.2f', ' €/MWh')}  "
            f"RMSE={_fmt(test['rmse'], test.get('rmse_std'), '.2f', ' €/MWh')}  "
            f"(n moy ≈ {test.get('n')})"
        )
    spike = s.get("spike")
    if spike:
        thr = bundle.get("spike_thresholds") or {}
        seuils = ""
        if "low" in thr:
            seuils = f" (seuils {thr['low']:.0f}/{thr['high']:.0f} €/MWh)"
        print(
            f"  - Pics   Précision={_fmt(spike['precision'], spike.get('precision_std'))}  "
            f"Rappel={_fmt(spike['recall'], spike.get('recall_std'))}  "
            f"F1={_fmt(spike['f1'], spike.get('f1_std'))}{seuils}"
        )
    print("=" * 72)


def model_score(bundle: dict) -> dict:
    # Rappelle les scores hors échantillon calculés à l'entraînement. (Re-scorer le
    # modèle final sur ses propres données d'entraînement n'aurait pas de sens.)
    _print_scores(bundle)
    return bundle["scores"]


def _prepare_for_predict(model_bundle: dict, data: pd.DataFrame, renewables=None):
    # (times, X) au format attendu par le bundle ; feature absente -> NaN.
    if model_bundle.get("ml_renewables", False) != (renewables is not None):
        raise ValueError("Production estimée : même source exigée à l'entraînement et en prévision.")
    df = _prepare_features(data, meteo_mode=model_bundle["meteo_mode"], renewables=renewables)
    X = _build_feature_matrix(df.reindex(columns=model_bundle["feature_cols"]),
                              model_bundle["feature_cols"])
    return pd.DatetimeIndex(df["time"], name="time"), X


def predict_price_from_data(model_bundle: dict, data: pd.DataFrame, renewables=None) -> pd.Series:
    # Prédit à partir de données au format load_data. Il faut fournir au moins les
    # 7 jours précédant la période voulue, sinon les lags de prix sont manquants.
    times, X = _prepare_for_predict(model_bundle, data, renewables)
    return pd.Series(model_bundle["model"].predict(X), index=times, name="predicted_price")


def predict_spike_proba(model_bundle: dict, data: pd.DataFrame, renewables=None) -> pd.Series:
    # Probabilité qu'un pas de temps soit un pic (prix extrême). Série vide si le
    # bundle n'a pas de classifieur.
    if model_bundle.get("spike_model") is None:
        return pd.Series(dtype=float, name="spike_proba")
    times, X = _prepare_for_predict(model_bundle, data, renewables)
    return pd.Series(model_bundle["spike_model"].predict_proba(X)[:, 1], index=times,
                     name="spike_proba")


def _aggregate_meteo(data: pd.DataFrame, meteo_mode: str):
    # Renvoie (df indexé par 'time' avec les colonnes météo, liste de ces colonnes).
    # - meteo_mode="national"   : 1 valeur par variable (moyenne pondérée population).
    # - meteo_mode="department" : 1 colonne par (variable, département) -> pivot large.
    meteo_present = [c for c in METEO_FEATURES if c in data.columns]
    data = data.copy()
    data["time"] = pd.to_datetime(data["time"])

    if meteo_mode == "national":
        has_pop = "population" in data.columns and data["population"].notna().any()
        if has_pop:
            # Moyenne pondérée : sum(x*w)/sum(w) par heure (robuste aux poids NaN).
            w = data["population"].astype(float)
            weighted = data[meteo_present].multiply(w, axis=0)
            weighted["time"] = data["time"].values
            weighted["__w"] = w.values
            num = weighted.groupby("time", as_index=False)[meteo_present + ["__w"]].sum()
            dfm = num[meteo_present].div(num["__w"], axis=0)
            dfm["time"] = num["time"]
            return dfm[["time"] + meteo_present], meteo_present
        dfm = data.groupby("time", as_index=False)[meteo_present].mean()
        return dfm, meteo_present

    if meteo_mode == "department":
        if "code" not in data.columns:
            raise ValueError("meteo_mode='department' requiert la colonne 'code' (département).")
        # Pivot : chaque (variable, département) devient une colonne 'variable__code'.
        wide = data.pivot_table(index="time", columns="code", values=meteo_present, aggfunc="mean")
        wide.columns = [f"{var}__{code}" for var, code in wide.columns]
        wide = wide.reset_index()
        cols = sorted(c for c in wide.columns if c != "time")
        return wide, cols

    raise ValueError(f"meteo_mode inconnu : {meteo_mode!r} (attendu 'national' ou 'department')")


def _meteo_cols_of(df: pd.DataFrame) -> list[str]:
    # Retrouve les colonnes météo d'un df déjà préparé : soit les colonnes pivotées
    # 'variable__code', soit les variables nationales brutes.
    dept = sorted(
        c for c in df.columns
        if "__" in c and c.split("__")[0] in METEO_FEATURES
    )
    if dept:
        return dept
    return [c for c in METEO_FEATURES if c in df.columns]


# Plafond (km/h, unité Open-Meteo) appliqué à la vitesse de vent avant de la cuber dans wind_potential.
# Réglé très haut (≈ aucun écrêtage) : config 'cap_declip' retenue. On laisse
# LightGBM apprendre lui-même la saturation de la courbe de puissance plutôt que
# de l'imposer — ça préserve mieux les creux de prix par vent fort.
_WIND_RATED_SPEED = 100.0


def _renewable_potential(data: pd.DataFrame) -> pd.DataFrame | None:
    # Construit les features "potentiel" renouvelable à partir des lignes brutes
    # (time, code, météo, capacité par département). Pour chaque pas de temps :
    #   solar_potential = Σ_dép  capacité_solaire_dép × rayonnement_dép
    #   wind_potential  = Σ_dép  capacité_éolien_dép  × vitesse_vent_dép³ (écrêtée)
    # Le cube approxime la courbe de puissance éolienne (P ∝ v³ sous le nominal).
    # Renvoie aussi la capacité installée totale (solaire / éolien). None si la
    # capacité n'est pas disponible (données chargées par un loader antérieur).
    if not {"solar_capacity", "wind_capacity"}.issubset(data.columns):
        return None

    d = data.copy()
    d["time"] = pd.to_datetime(d["time"])
    d["solar_capacity"] = d["solar_capacity"].fillna(0.0)
    d["wind_capacity"] = d["wind_capacity"].fillna(0.0)

    out = d.groupby("time", as_index=False).agg(
        solar_capacity_total=("solar_capacity", "sum"),
        wind_capacity_total=("wind_capacity", "sum"),
    )
    if "shortwave_radiation" in d.columns:
        d["_solar"] = d["solar_capacity"] * d["shortwave_radiation"].fillna(0.0)
        sp = d.groupby("time", as_index=False)["_solar"].sum()
        out = out.merge(sp.rename(columns={"_solar": "solar_potential"}), on="time", how="left")
    if "wind_speed_10m" in d.columns:
        ws = d["wind_speed_10m"].clip(lower=0.0, upper=_WIND_RATED_SPEED)
        d["_wind"] = d["wind_capacity"] * ws ** 3
        wp = d.groupby("time", as_index=False)["_wind"].sum()
        out = out.merge(wp.rename(columns={"_wind": "wind_potential"}), on="time", how="left")
    # Mêmes grandeurs converties en MW, pour pouvoir les soustraire de la conso.
    # Solaire : 1000 W/m² = puissance nominale, pertes de 15 %. Éolien : vent à 10 m
    # porté à 100 m (loi puissance 1/7), puis courbe standard (démarrage 3 m/s,
    # nominal 12 m/s, arrêt 25 m/s). Constantes physiques usuelles, non ajustées.
    if "solar_potential" in out:
        out["solar_estimate"] = 0.85 * out["solar_potential"] / 1000.0
    if "wind_speed_10m" in d.columns:
        hub = d["wind_speed_10m"] / 3.6 * 10 ** (1 / 7)
        load_factor = ((hub ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3)).clip(0.0, 1.0).mask(hub >= 25, 0.0)
        d["_wind_mw"] = d["wind_capacity"] * load_factor
        wm = d.groupby("time", as_index=False)["_wind_mw"].sum()
        out = out.merge(wm.rename(columns={"_wind_mw": "wind_estimate"}), on="time", how="left")
    return out


def _prepare_features(
    data: pd.DataFrame,
    drop_missing_price: bool = False,
    meteo_mode: str = "department",
    renewables: pd.DataFrame | None = None,
) -> pd.DataFrame:
    # renewables : 'solar_estimate', 'wind_estimate' (MW) indexés par time, issus du
    # modèle de production (cf. renewables.py). Sinon, estimation par formule.
    # Agrégation par pas de temps. La météo est traitée selon meteo_mode (cf. _aggregate_meteo) :
    # 'department' garde la valeur par département (96x5 colonnes), 'national' agrège en
    # une moyenne pondérée population. Le prix et les prévisions ENTSO-E (nationaux,
    # dupliqués sur les 96 dep) sont ramenés par moyenne simple = identité.
    available_fc = [c for c in ("load_forecast",) if c in data.columns]
    available_nb = [c for c in NEIGHBOUR_PRICE_FEATURES if c in data.columns]
    available_gas = [c for c in GAS_FEATURES if c in data.columns]
    available_nuc = [c for c in NUCLEAR_FEATURES if c in data.columns]
    national_cols = (
        available_fc + available_nb + available_gas + available_nuc
        + (["price"] if "price" in data.columns else [])
    )

    df, meteo_cols = _aggregate_meteo(data, meteo_mode)
    if national_cols:
        df_nat = data.groupby("time", as_index=False)[national_cols].mean()
        df = df.merge(df_nat, on="time", how="left")

    # Potentiel renouvelable = capacité installée par département × ressource météo
    # locale, sommé nationalement (cf. _renewable_potential). Calculé sur les lignes
    # brutes avant agrégation, donc indépendant de meteo_mode.
    potential = _renewable_potential(data)
    if potential is not None:
        df = df.merge(potential, on="time", how="left")
    if renewables is not None:
        df = df.drop(columns=list(renewables.columns), errors="ignore")
        df = df.merge(renewables.rename_axis("time").reset_index(), on="time", how="left")

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.day_of_week
    df["month"] = df["time"].dt.month
    df["day_of_year"] = df["time"].dt.day_of_year
    # is_weekend = samedi/dimanche OU jour férié français : la consommation et le prix
    # se comportent comme un week-end les jours fériés, on fusionne les deux signaux.
    is_holiday = df["time"].dt.date.map(lambda d: d in _FR_HOLIDAYS)
    df["is_weekend"] = ((df["day_of_week"] >= 5) | is_holiday).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Sub-horaire : si on a au moins une timestamp dont la minute n'est pas 0, on est
    # au pas 15-min (ou plus fin). On ajoute alors le quart d'heure dans la journée
    # (entier + sin/cos) pour que le modèle puisse capter la variation intra-heure.
    minute = df["time"].dt.minute
    if (minute != 0).any():
        df["quarter_of_hour"] = (minute // 15).astype(int)
        minute_of_day = df["time"].dt.hour * 60 + minute
        df["minute_of_day_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
        df["minute_of_day_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)

    # Demande résiduelle prévue = load - (wind+solar). C'est ce qui fixe la techno marginale
    # (gaz, charbon, etc.) donc l'un des prédicteurs les plus directs du prix.
    if {"load_forecast", "wind_estimate", "solar_estimate"}.issubset(df.columns):
        df["net_load_estimate"] = (
            df["load_forecast"]
            - df["wind_estimate"]
            - df["solar_estimate"]
        )

    # Gradients pas-à-pas : la *rampe* d'une grandeur, pas son niveau. df est trié
    # par time, donc .diff() = variation sur un pas (1 h ou 15 min selon le jeu).
    grad_src = {
        "net_load_grad": "net_load_estimate",
        "load_grad": "load_forecast",
        "solar_grad": "solar_estimate",
        "wind_grad": "wind_estimate",
    }
    for grad_col, src_col in grad_src.items():
        if src_col in df.columns:
            df[grad_col] = df[src_col].diff().where(df["time"].diff() <= pd.Timedelta("1h"))

    # Lags de prix : jointure sur timestamp décalé (robuste aux trous, contrairement
    # à un .shift() par nombre de lignes). price_lag_1d = prix au même créneau J-1.
    if "price" in df.columns:
        for lag_col, delta in (
            ("price_lag_1d", pd.Timedelta(days=1)),
            ("price_lag_7d", pd.Timedelta(days=7)),
        ):
            shifted = df[["time", "price"]].rename(columns={"price": lag_col}).copy()
            shifted["time"] = shifted["time"] + delta
            df = df.merge(shifted, on="time", how="left")

    df = _add_negative_price_features(df)

    if "nuclear_planned_unavail" in df.columns:
        u = df[["time", "nuclear_planned_unavail"]]
        for col, delta in (("_u_1d", pd.Timedelta(days=1)), ("_u_2d", pd.Timedelta(days=2))):
            shifted = u.rename(columns={"nuclear_planned_unavail": col}).copy()
            shifted["time"] = shifted["time"] + delta
            df = df.merge(shifted, on="time", how="left")
        df["nuclear_unavail_delta_1d"] = df["nuclear_planned_unavail"] - df["_u_1d"]
        if {"net_load_estimate", "nuclear_gen_d2"}.issubset(df.columns):
            nuclear_avail = df["nuclear_gen_d2"] - (df["nuclear_planned_unavail"] - df["_u_2d"])
            df["thermal_residual"] = df["net_load_estimate"] - nuclear_avail
        df = df.drop(columns=["_u_1d", "_u_2d"])

    df = df.replace([np.inf, -np.inf], np.nan)
    # On droppe les pas de temps entièrement vides côté météo (how='all' : en mode
    # 'department', un seul département manquant ne doit pas tuer l'heure entière —
    # LightGBM gère les NaN, les autres modèles imputent par moyenne de colonne).
    if meteo_cols:
        df = df.dropna(subset=meteo_cols, how="all")
    df = df.dropna(subset=TEMPORAL_FEATURES)
    if drop_missing_price and "price" in df.columns:
        df = df.dropna(subset=["price"])
    return df.reset_index(drop=True)


def _imputer():
    # Moyenne apprise sur le train seulement. LightGBM gère les NaN nativement.
    return SimpleImputer(strategy="mean", keep_empty_features=True)


def _build_model(model_type: str):
    if model_type == "Simple":
        return Pipeline([("imputer", _imputer()), ("scaler", StandardScaler()),
                         ("reg", Ridge(alpha=1.0))])
    if model_type == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return Pipeline([("imputer", _imputer()),
                         ("reg", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])
    if model_type == "GradientBoosting":
        from sklearn.ensemble import GradientBoostingRegressor
        return Pipeline([("imputer", _imputer()),
                         ("reg", GradientBoostingRegressor(n_estimators=200, random_state=42))])
    if model_type == "LightGBM":
        # Tuning prudent : régularisation modérée, learning rate fixe, early stopping
        # géré au moment du fit (cf. _fit_model).
        return lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            min_data_in_leaf=50,
            feature_fraction=0.9,
            bagging_fraction=0.9,
            bagging_freq=5,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    if model_type == "LightGBM_hurdle":
        return HurdleLGBM()
    raise ValueError(f"model_type inconnu : {model_type}")


def _build_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return df[feature_cols].to_numpy(dtype=float)


def _early_stopping():
    return [lgb.early_stopping(stopping_rounds=50, verbose=False)]


def _refit(model, X, y):
    # Ré-entraîne sur tout le jeu avec le nombre d'arbres trouvé par early stopping.
    n_trees = max(1, model.best_iteration_ or model.n_estimators)
    return clone(model).set_params(n_estimators=n_trees).fit(X, y)


def _fit_model(model_type: str, X, y, objective: str | None = None):
    # LightGBM : 1) nombre d'arbres choisi par early stopping sur les 10 % les plus
    # récents du train ; 2) ré-entraînement sur 100 % du train, pour ne pas ignorer
    # les mois les plus récents.
    model = _build_model(model_type)
    if model_type not in LGBM_TYPES:
        return model.fit(X, y)
    n_es = max(24, int(len(y) * 0.1))
    X_fit, y_fit, X_val, y_val = X[:-n_es], y[:-n_es], X[-n_es:], y[-n_es:]
    if model_type == "LightGBM_hurdle":
        return model.fit(X_fit, y_fit, X_val, y_val)
    if objective:
        model.set_params(objective=objective)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="rmse",
              callbacks=_early_stopping())
    return _refit(model, X, y)


# ----------------------------------------------------------------------
# Prix négatifs : features et modèle à deux étages
# ----------------------------------------------------------------------
NEG_THRESHOLD = 0.0  # régime "négatif" = prix <= 0 €/MWh


def _add_negative_price_features(df: pd.DataFrame) -> pd.DataFrame:
    # Cf. NEG_FEATURES. df est trié par time, une ligne par pas de temps.
    if {"wind_estimate", "solar_estimate", "load_forecast"}.issubset(df.columns):
        df["renewable_share"] = (df["wind_estimate"] + df["solar_estimate"]) / df["load_forecast"]

    dates = df["time"].dt.normalize()
    day = pd.Series(pd.to_datetime(dates.unique()))
    is_holiday = day.dt.date.map(lambda d: d in _FR_HOLIDAYS)
    prev_hol = (day - pd.Timedelta(days=1)).dt.date.map(lambda d: d in _FR_HOLIDAYS)
    next_hol = (day + pd.Timedelta(days=1)).dt.date.map(lambda d: d in _FR_HOLIDAYS)
    # Pont : vendredi après un jeudi férié, ou lundi avant un mardi férié.
    bridge = ((day.dt.day_of_week == 4) & prev_hol) | ((day.dt.day_of_week == 0) & next_hol)
    bridge &= ~is_holiday
    df["is_bridge"] = dates.map(dict(zip(day, bridge.astype(int)))).astype(int)

    if "solar_estimate" in df.columns:
        offday = (df["is_weekend"] == 1) | (df["is_bridge"] == 1)
        df["solar_x_offday"] = df["solar_estimate"] * offday

    if "price" in df.columns:
        daily = df.groupby(dates)["price"].agg(
            neg_hours=lambda p: float((p <= NEG_THRESHOLD).sum()) if p.notna().any() else np.nan,
            price_min="min",
        )
        for lag in (1, 7):
            shifted = daily["neg_hours"].copy()
            shifted.index = shifted.index + pd.Timedelta(days=lag)
            df[f"neg_hours_d{lag}"] = dates.map(shifted).values
        shifted = daily["price_min"].copy()
        shifted.index = shifted.index + pd.Timedelta(days=1)
        df["price_min_d1"] = dates.map(shifted).values
    return df


class HurdleLGBM:
    """Modèle à deux régimes pour les prix négatifs.

    Un régresseur L2 fait la moyenne entre régimes : il place vers +10 € des heures
    qui finissent à 0 ou en dessous. On sépare donc :
      - un classifieur p(x) = P(prix <= 0 | x) ;
      - un régresseur sur le régime normal (prix > 0) ;
      - un régresseur sur le régime négatif (petit modèle, peu d'exemples).
    Prévision = p · E[prix | négatif] + (1 - p) · E[prix | normal] : l'espérance,
    qui minimise l'erreur quadratique comme le modèle d'origine.
    """

    def __init__(self, threshold: float = NEG_THRESHOLD, min_neg: int = 150):
        self.threshold = threshold
        self.min_neg = min_neg

    @staticmethod
    def _es(X_val, y_val):
        if X_val is None or len(X_val) == 0 or len(np.unique(y_val)) < 2:
            return {}
        return dict(eval_set=[(X_val, y_val)],
                    callbacks=_early_stopping())

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y)
        neg = y <= self.threshold
        has_val = X_val is not None and len(X_val) > 0
        if has_val:
            y_val = np.asarray(y_val)
            neg_val = y_val <= self.threshold

        # Probabilités non rééquilibrées (pas de class_weight) : p doit être calibré,
        # puisqu'il pondère l'espérance.
        self.clf_ = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
            feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=5,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        es_clf = self._es(X_val, neg_val.astype(int)) if has_val else {}
        self.clf_.fit(X, neg.astype(int), **es_clf)

        self.pos_ = lgb.LGBMRegressor(
            n_estimators=2000, learning_rate=0.03, num_leaves=63, min_data_in_leaf=50,
            feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=5, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        es_pos = self._es(X_val[~neg_val], y_val[~neg_val]) if has_val else {}
        self.pos_.fit(X[~neg], y[~neg], **es_pos)

        # Arbres choisis : on ré-entraîne en incluant la période de validation.
        if has_val:
            X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
            neg = y <= self.threshold
            self.clf_ = _refit(self.clf_, X, neg.astype(int))
            self.pos_ = _refit(self.pos_, X[~neg], y[~neg])

        self.neg_ = None
        self.neg_value_ = float(np.median(y[neg])) if neg.any() else 0.0
        if neg.sum() >= self.min_neg:
            self.neg_ = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
                random_state=42, n_jobs=-1, verbose=-1,
            )
            self.neg_.fit(X[neg], y[neg])
        return self

    def predict_proba_neg(self, X) -> np.ndarray:
        return self.clf_.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        p = self.predict_proba_neg(X)
        neg = self.neg_.predict(X) if self.neg_ is not None else self.neg_value_
        return p * neg + (1.0 - p) * self.pos_.predict(X)
