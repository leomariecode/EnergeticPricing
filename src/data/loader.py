"""Chargement des données : météo, ENTSO-E, gaz, capacités installées, nucléaire.

Convention : toutes les colonnes 'time' sont en heure locale de Paris, sans fuseau,
avec une ligne par heure locale (cf. cache.to_paris_naive).
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from src.data.cache import cached_series, to_paris_naive

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
METEO_CACHE_DIR = CACHE_DIR / "meteo"
ENTSOE_CACHE_DIR = CACHE_DIR / "entsoe"
GAS_CACHE_DIR = CACHE_DIR / "gas"

# Registre national des installations de production (capacité solaire/éolien
# par commune). On l'agrège au département pour pondérer la météo par la
# puissance installée — bien plus prédictif qu'une météo brute.
REGISTRY_PATH = (
    DATA_DIR / "ernergy_production"
    / "registre-national-installation-production-stockage-electricite-agrege.csv"
)

SUPPORTED_FREQS = ("1h", "15min")
DEP_CODES = [str(i).zfill(2) for i in range(1, 96) if i != 20] + ["2A", "2B"]
METEO_VARS = ["temperature_2m", "wind_speed_10m", "shortwave_radiation",
              "cloud_cover", "precipitation"]
PRECEDING_HOUR_VARS = ["shortwave_radiation", "precipitation"]

ARCHIVE_LAG_DAYS = 6       # marge de sécurité sur le délai ~5j d'Open-Meteo archive
ENTSOE_SETTLE_DAYS = 2     # au-delà, prix et prévisions ENTSO-E ne bougent plus
ENTSOE_CHUNK_DAYS = 120    # téléchargement par tranches de 4 mois
METEO_TTL = pd.Timedelta(hours=3)  # durée de vie d'une prévision météo en cache

# Clé API ENTSO-E (Transparency Platform) : lue dans l'environnement, ou dans un
# fichier .env à la racine (non versionné, cf. .env.example).
load_dotenv()


def _entsoe_client() -> EntsoePandasClient:
    token = os.environ.get("ENTSOE_API_KEY")
    if not token:
        raise RuntimeError(
            "Clé ENTSO-E absente : copier .env.example en .env et renseigner ENTSOE_API_KEY."
        )
    return EntsoePandasClient(api_key=token, timeout=90)


def _entsoe_query(method: str, *args, attempts: int = 8, **kwargs):
    # Appel ENTSO-E avec délai maximal et nouvelles tentatives : l'API a des pannes.
    # Renvoie None si rien n'est publié sur la plage.
    for i in range(1, attempts + 1):
        try:
            return getattr(_entsoe_client(), method)(*args, **kwargs)
        except NoMatchingDataError:
            return None
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            # 400 : l'API en renvoie à tort pendant ses pannes, on insiste un peu.
            fatal = status is not None and status < 500 and status not in (400, 429)
            if fatal or i == attempts or (status == 400 and i >= 4):
                raise
            wait = min(30 * i, 180)
            print(f"[entsoe] {type(exc).__name__} — essai {i}/{attempts}, attente {wait}s", flush=True)
            time.sleep(wait)


def _bounds(start: str, end: str):
    return (pd.Timestamp(start, tz="Europe/Paris"),
            pd.Timestamp(end, tz="Europe/Paris") + pd.DateOffset(days=1))


def _time_index(start: str, end: str, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1),
                         freq=freq, inclusive="left").as_unit("ns")


def _clip_days(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    keep = ((df["time"] >= pd.Timestamp(start))
            & (df["time"] < pd.Timestamp(end) + pd.Timedelta(days=1)))
    return df.loc[keep].reset_index(drop=True)


def load_data(
    start: str, end: str, freq: str = "1h",
    nuclear: bool = False, neighbours: bool = False, meteo: str = "observed",
) -> pd.DataFrame:
    # Une ligne par (heure, département) ; les séries nationales sont répétées.
    # start / end : "YYYY-MM-DD" inclus. freq : "1h" ou "15min" (météo interpolée).
    # nuclear / neighbours : blocs optionnels, absents du modèle principal.
    # meteo : "observed" (réalisée) ou "forecast" (connue avant l'enchère, cf.
    # load_meteo_known) ; seule la seconde donne des scores honnêtes.
    if freq not in SUPPORTED_FREQS:
        raise ValueError(f"freq doit être dans {SUPPORTED_FREQS}, reçu '{freq}'")
    print(f"[load_data] {start} -> {end} (freq={freq})")

    national = [
        load_entsoe_data(start, end, freq),
        load_entsoe_forecasts(start, end, freq),
        load_gas_price(start, end, freq),
    ]
    if neighbours:
        national.append(load_entsoe_neighbour_prices(start, end, freq))
    if nuclear:
        national.append(load_nuclear_features(start, end, freq))

    load_meteo = {"observed": load_meteo_all, "forecast": load_meteo_known}[meteo]
    df = _attach_installed_capacity(load_meteo(start, end))
    if freq == "15min":
        df = _upsample_meteo_to_15min(df)

    # Left-merge depuis la météo : le prix peut manquer (heures à prédire).
    for nat in national:
        df = df.merge(nat, on="time", how="left", validate="many_to_one")
    n_price = df.loc[df["price"].notna(), "time"].nunique()
    print(f"[load_data] Terminé : {df['time'].nunique()} pas de temps, {n_price} avec prix réel")
    return df


# ----------------------------------------------------------------------
# Météo (Open-Meteo)
# ----------------------------------------------------------------------
def load_meteo_all(start: str, end: str, source: str = "observed") -> pd.DataFrame:
    # Météo horaire à la préfecture de chaque département, avec sa population
    # (poids de la moyenne nationale) et sa région.
    # source="observed" : météo réalisée (ERA5) ; "forecast" : prévue 48 h avant
    # l'heure visée, donc toujours connue avant l'enchère (depuis METEO_FC_START).
    load_dep = {"observed": load_meteo_dep, "forecast": load_meteo_forecast_dep}[source]
    geo = DATA_DIR / "Geographie"
    pop = pd.read_csv(geo / "donnees_departements.csv", sep=";", dtype={"DEP": str})
    region = pop.set_index("DEP")["REG"].astype(str)
    pop = pop.set_index("DEP")["PMUN"].astype(float)
    pref = pd.read_csv(geo / "prefectures_france.csv", dtype={"code_dept": str}).set_index("code_dept")

    parts = []
    for i, code in enumerate(DEP_CODES, start=1):
        d = load_dep(code, pref.at[code, "latitude"], pref.at[code, "longitude"], start, end)
        parts.append(d.assign(code=code, population=pop[code], region=region[code]))
        if i % 16 == 0:
            print(f"[meteo] {i}/{len(DEP_CODES)} départements")
    return pd.concat(parts, ignore_index=True)


def load_meteo_known(start: str, end: str) -> pd.DataFrame:
    # Météo prévue 48 h avant, complétée par l'observée avant METEO_FC_START (pas
    # d'archive de prévisions). Même source à l'entraînement, au backtest et en direct.
    parts = []
    if pd.Timestamp(start) < pd.Timestamp(METEO_FC_START):
        last_obs = min(pd.Timestamp(end), pd.Timestamp(METEO_FC_START) - pd.Timedelta(days=1))
        parts.append(load_meteo_all(start, f"{last_obs:%Y-%m-%d}"))
    if pd.Timestamp(end) >= pd.Timestamp(METEO_FC_START):
        first_fc = max(pd.Timestamp(start), pd.Timestamp(METEO_FC_START))
        parts.append(load_meteo_all(f"{first_fc:%Y-%m-%d}", end, source="forecast"))
    return pd.concat(parts, ignore_index=True)


def load_meteo_dep(code: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    def fetch(s: str, e: str) -> pd.DataFrame:
        # Archive ERA5 jusqu'à J-6, API forecast ensuite. On demande de l'UTC : avec
        # timezone=Europe/Paris, Open-Meteo applique un décalage FIXE à toute la
        # période (faux d'une heure la moitié de l'année). Un jour de marge de chaque
        # côté, pour la conversion en heure de Paris et le décalage ci-dessous.
        lo, hi = pd.Timestamp(s) - pd.Timedelta(days=1), pd.Timestamp(e) + pd.Timedelta(days=1)
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=ARCHIVE_LAG_DAYS)
        chunks = []
        if lo <= cutoff:
            chunks.append(_fetch_meteo("https://archive-api.open-meteo.com/v1/archive",
                                       lat, lon, lo, min(hi, cutoff)))
        if hi > cutoff:
            chunks.append(_fetch_meteo("https://api.open-meteo.com/v1/forecast", lat, lon,
                                       max(lo, cutoff + pd.Timedelta(days=1)), hi))
        print(f"[meteo] dep {code} : {s} -> {e} téléchargé")
        return _finalize_meteo(pd.concat(chunks), s, e)

    return cached_series(METEO_CACHE_DIR, f"dep_{code}", start, end, fetch,
                         settle_days=ARCHIVE_LAG_DAYS + 1, ttl=METEO_TTL)


def _finalize_meteo(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    df = df.set_index("time").sort_index().asfreq("h")
    # Rayonnement et pluie sont datés de la FIN de l'heure (moyenne / cumul de l'heure
    # précédente), les prix du DÉBUT : on recale d'une heure.
    df[PRECEDING_HOUR_VARS] = df[PRECEDING_HOUR_VARS].shift(-1)
    df = df.reset_index().dropna(how="all", subset=METEO_VARS)
    return _clip_days(to_paris_naive(df), start, end)


# Archive des prévisions passées d'Open-Meteo : complète à partir de février 2024.
METEO_FC_START = "2024-02-01"
# Les jours récents et à venir viennent de l'API courante, qui sert les mêmes prévisions :
# l'archive a un quota journalier vite épuisé, qui bloquerait la prévision de demain.
METEO_FC_RECENT_DAYS = 30


def load_meteo_forecast_dep(code: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    # Prévision émise ~48 h avant chaque heure. Pour le jour J, elle date au plus tard
    # de J-2 au soir : connue avant l'enchère de J-1 midi. (La prévision à 24 h ne le
    # serait que pour les premières heures de J.)
    def fetch(s, e):
        lo, hi = pd.Timestamp(s) - pd.Timedelta(days=1), pd.Timestamp(e) + pd.Timedelta(days=1)
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=METEO_FC_RECENT_DAYS)
        chunks = []
        if lo <= cutoff:
            chunks.append(_fetch_meteo("https://previous-runs-api.open-meteo.com/v1/forecast",
                                       lat, lon, lo, min(hi, cutoff), suffix="_previous_day2"))
        if hi > cutoff:
            chunks.append(_fetch_meteo("https://api.open-meteo.com/v1/forecast", lat, lon,
                                       max(lo, cutoff + pd.Timedelta(days=1)), hi,
                                       suffix="_previous_day2"))
        print(f"[meteo prévue] dep {code} : {s} -> {e} téléchargé")
        return _finalize_meteo(pd.concat(chunks), s, e)

    return cached_series(CACHE_DIR / "meteo_forecast", f"dep_{code}", start, end, fetch,
                         settle_days=3, ttl=METEO_TTL)


def _fetch_meteo(url, lat, lon, start: pd.Timestamp, end: pd.Timestamp,
                 suffix: str = "", max_retries: int = 60, variables=METEO_VARS) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}",
        "hourly": ",".join(v + suffix for v in variables), "timezone": "GMT",
    }
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, timeout=120)
        except requests.RequestException as exc:
            wait, why = min(15 * attempt, 120), type(exc).__name__
        else:
            if r.status_code == 200:
                df = pd.DataFrame(r.json()["hourly"])
                df["time"] = pd.to_datetime(df["time"], utc=True)
                return df.rename(columns={v + suffix: v for v in variables})
            if r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"[meteo] HTTP {r.status_code} : {r.text}")
            # Quotas gratuits par minute / heure / jour : le message dit lequel.
            wait = 65 if "inutely" in r.text else 1800 if "aily" in r.text else 300
            why = f"HTTP {r.status_code} {r.text[:120]}"
        print(f"[meteo] {why} — essai {attempt}/{max_retries}, attente {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"[meteo] échec après {max_retries} essais. Relancer : le cache reprend.")


def _upsample_meteo_to_15min(df: pd.DataFrame) -> pd.DataFrame:
    # Météo interpolée linéairement ; population et capacités constantes dans l'heure.
    parts = []
    for code, g in df.groupby("code", sort=False):
        g = g.set_index("time").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max() + pd.Timedelta(minutes=45), freq="15min")
        g = g.reindex(idx)
        g[METEO_VARS] = g[METEO_VARS].astype(float).interpolate("linear", limit=4)
        static = [c for c in ("population", "region", "solar_capacity", "wind_capacity") if c in g]
        g[static] = g[static].ffill()
        g["code"] = code
        parts.append(g.rename_axis("time").reset_index())
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------
# ENTSO-E : prix et prévision de consommation
# ----------------------------------------------------------------------
def _entsoe_frame(s: pd.Series | pd.DataFrame, freq: str, start: str, end: str) -> pd.DataFrame:
    # Série ENTSO-E (index avec fuseau) -> DataFrame 'time, ...' au pas freq.
    # Source horaire et freq="15min" : la valeur horaire vaut pour les 4 quarts d'heure.
    df = s.to_frame() if isinstance(s, pd.Series) else s
    df = df.resample(freq).mean()
    if freq == "15min":
        df = df.ffill(limit=3)
    return _clip_days(to_paris_naive(df.rename_axis("time").reset_index()), start, end)


def _query_day_ahead(zone: str, col: str, freq: str, start: str, end: str) -> pd.DataFrame:
    print(f"[entsoe] prix day-ahead {zone} : {start} -> {end}")
    lo, hi = _bounds(start, end)
    s = _entsoe_query("query_day_ahead_prices", zone, start=lo, end=hi)
    if s is None:
        print(f"[entsoe] {zone} : aucune donnée publiée sur cette plage")
        return pd.DataFrame()
    return _entsoe_frame(s.rename(col), freq, start, end).dropna()


def load_entsoe_data(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # Prix day-ahead FR ('time, price'). 15 min natif depuis oct. 2025, horaire avant.
    df = cached_series(
        ENTSOE_CACHE_DIR, f"prices_{freq}", start, end,
        lambda s, e: _query_day_ahead("FR", "price", freq, s, e), ENTSOE_SETTLE_DAYS,
        chunk_days=ENTSOE_CHUNK_DAYS,
    )
    return df if "price" in df else df.assign(price=pd.Series(dtype=float))


# Zones frontalières couplées au day-ahead français (libellé ENTSO-E -> suffixe).
# GB absente : plus de prix day-ahead publié sur ENTSO-E depuis le Brexit.
NEIGHBOUR_ZONES = {"DE_LU": "DE", "BE": "BE", "ES": "ES", "IT_NORD": "IT", "CH": "CH"}


def load_entsoe_neighbour_prices(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    out = pd.DataFrame({"time": _time_index(start, end, freq)})
    for zone, suffix in NEIGHBOUR_ZONES.items():
        col = f"price_{suffix}"
        df = cached_series(
            ENTSOE_CACHE_DIR, f"prices_{suffix}_{freq}", start, end,
            lambda s, e: _query_day_ahead(zone, col, freq, s, e), ENTSOE_SETTLE_DAYS,
            chunk_days=ENTSOE_CHUNK_DAYS,
        )
        if col in df:
            out = out.merge(df, on="time", how="left")
    return out


def load_entsoe_forecasts(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # Prévision J-1 de la consommation FR : 'time, load_forecast' (MW), publiée avant
    # l'enchère. Les prévisions éolien/solaire d'ENTSO-E ne sont volontairement PAS
    # utilisées : elles peuvent paraître jusqu'à 18 h (règlement UE 543/2013, art. 14),
    # après l'enchère de midi. Le modèle les estime lui-même (météo x capacités).
    def fetch(s, e):
        print(f"[entsoe] prévision de consommation : {s} -> {e}")
        lo, hi = _bounds(s, e)
        x = _entsoe_query("query_load_forecast", "FR", start=lo, end=hi)
        if x is None:
            return pd.DataFrame()
        x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
        return _entsoe_frame(x.rename("load_forecast"), freq, s, e).dropna()

    df = cached_series(ENTSOE_CACHE_DIR, f"load_{freq}", start, end, fetch, ENTSOE_SETTLE_DAYS,
                       chunk_days=ENTSOE_CHUNK_DAYS)
    return df if "load_forecast" in df else df.assign(load_forecast=pd.Series(dtype=float))


# Codes ENTSO-E des filières renouvelables variables.
RENEWABLE_PSR = {"solar": ("B16",), "wind": ("B18", "B19")}  # B18 = éolien en mer

# Jours où ENTSO-E publie la production FR avec une heure de RETARD (solaire et éolien).
# Repérés en comparant le centre de la journée solaire à celui du rayonnement (écart
# de 1,0 h au lieu de 0,0), et confirmés sur l'éolien avec éCO2mix (RTE).
GENERATION_LATE_DAYS = [
    ("2023-05-31", "2023-06-01"), ("2023-07-19", "2023-07-24"), ("2023-07-27", "2023-07-27"),
    ("2023-08-25", "2023-08-25"), ("2023-08-29", "2023-08-31"), ("2023-09-04", "2023-09-06"),
    ("2023-09-09", "2023-09-12"), ("2023-09-15", "2024-04-01"),
]


def _fix_late_days(df: pd.DataFrame) -> pd.DataFrame:
    # Remet à l'heure les jours de GENERATION_LATE_DAYS (df horaire, colonne 'time').
    day = df["time"].dt.normalize()
    late = pd.Series(False, index=df.index)
    for first, last in GENERATION_LATE_DAYS:
        late |= day.between(first, last)
    cols = [c for c in df if c != "time"]
    out = df.copy()
    out[cols] = df[cols].where(~late, df[cols].shift(-1))
    return out


def _query_generation(psr: str, start: str, end: str) -> pd.Series | None:
    # Production réalisée d'une filière. Selon la date, l'API ajoute ou non une colonne
    # "Actual Consumption", et entsoe-py échoue à assembler des mois de formats
    # différents. Des fenêtres de 28 jours évitent son découpage mensuel (fait en UTC).
    lo, hi = _bounds(start, end)
    cuts = [*pd.date_range(lo, hi, freq="28D", inclusive="left"), hi]
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        g = _entsoe_query("query_generation", "FR", start=a, end=b, psr_type=psr)
        if g is None:
            continue
        if isinstance(g, pd.DataFrame):
            produced = [c for c in g.columns if "Consumption" not in str(c)]
            if not produced:
                continue
            g = g[produced[0]]
        parts.append(g[(g.index >= a) & (g.index < b)])
    return pd.concat(parts).sort_index() if parts else None


def load_renewable_generation(start: str, end: str) -> pd.DataFrame:
    # Production RÉALISÉE ('time, solar_actual, wind_actual', MW, horaire). Sert de cible
    # au modèle de production, jamais de feature : inconnue avant l'enchère.
    out = pd.DataFrame({"time": _time_index(start, end, "1h")})
    for kind, codes in RENEWABLE_PSR.items():
        total = None
        for psr in codes:
            def fetch(s, e):
                print(f"[entsoe] production {kind} {psr} : {s} -> {e}")
                g = _query_generation(psr, s, e)
                if g is None:
                    return pd.DataFrame()
                return _entsoe_frame(g.rename("mw"), "1h", s, e).dropna()

            df = cached_series(ENTSOE_CACHE_DIR, f"generation_{psr}", start, end, fetch,
                               ENTSOE_SETTLE_DAYS, chunk_days=ENTSOE_CHUNK_DAYS)
            if "mw" not in df:
                continue
            mw = out[["time"]].merge(df, on="time", how="left")["mw"]
            # L'éolien en mer n'existe que depuis 2022 : absent = 0, si l'autre est publié.
            total = mw if total is None else total.add(mw, fill_value=0.0)
        out[f"{kind}_actual"] = total if total is not None else float("nan")
    return _fix_late_days(out)


# ----------------------------------------------------------------------
# Gaz TTF (Yahoo Finance)
# ----------------------------------------------------------------------
# Le gaz fixe le prix marginal dès qu'une centrale CCGT est en marge.
GAS_TICKER = "TTF=F"
# L'enchère du jour J a lieu à J-1 midi, avant la clôture TTF de J-1 : la dernière
# clôture connue est celle de J-2.
GAS_PUBLICATION_LAG_DAYS = 2


def _yahoo_session():
    # Sous Windows, le curl utilisé par yfinance ne sait pas lire ses certificats si
    # leur chemin contient un accent (ex. C:\\Users\\Léo) : on lui en donne une copie
    # par chemin relatif.
    import certifi
    from curl_cffi import requests as curl_requests
    if certifi.where().isascii():
        return None
    ca = CACHE_DIR / "cacert.pem"
    ca.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(certifi.where(), ca)
    return curl_requests.Session(impersonate="chrome", verify=ca.as_posix())


def load_gas_price(start: str, end: str, freq: str = "1h") -> pd.DataFrame:
    # 'time, gas_price' : pour le jour J, dernière clôture connue à J-2 ou avant.
    def fetch(s, e):
        import yfinance as yf
        print(f"[gaz] Yahoo Finance {GAS_TICKER} : {s} -> {e}")
        hist = yf.Ticker(GAS_TICKER, session=_yahoo_session()).history(start=s, end=f"{pd.Timestamp(e) + pd.Timedelta(days=1):%Y-%m-%d}")
        if hist.empty:
            return pd.DataFrame()
        days = pd.DatetimeIndex(hist.index).tz_localize(None).normalize().astype("datetime64[ns]")
        df = pd.DataFrame({"time": days, "gas_price": hist["Close"].values})
        return df.dropna().drop_duplicates("time", keep="last")

    # 10 jours de marge : week-ends et jours fériés sans cotation.
    first = f"{pd.Timestamp(start) - pd.Timedelta(days=10 + GAS_PUBLICATION_LAG_DAYS):%Y-%m-%d}"
    closes = cached_series(GAS_CACHE_DIR, "ttf_daily", first, end, fetch, settle_days=2)
    out = pd.DataFrame({"time": _time_index(start, end, freq)})
    if closes.empty:
        print("[gaz] aucune donnée reçue")
        return out.assign(gas_price=float("nan"))
    closes = closes.assign(time=closes["time"] + pd.Timedelta(days=GAS_PUBLICATION_LAG_DAYS))
    return pd.merge_asof(out, closes, on="time")


# ----------------------------------------------------------------------
# Nucléaire (optionnel)
# ----------------------------------------------------------------------
# Deux sources ENTSO-E, avec des garanties différentes sur la fuite d'information :
#  - la production nucléaire réalisée : celle de J-2 est publiée avant l'enchère
#    de J-1 midi -> aucune fuite. Le parc bouge lentement (arrêts de plusieurs
#    semaines), donc J-2 est un bon proxy de la disponibilité à J.
#  - les messages d'indisponibilité (REMIT) : l'API ne sert que la DERNIÈRE révision
#    de chaque message, et le stock a été republié (created_doc_time ≈ oct. 2025
#    même pour 2023) -> impossible de reconstituer ce qui était connu la veille.
#    On ne garde donc que les arrêts PLANIFIÉS (annoncés des semaines à l'avance) ;
#    seules leurs prolongations fuitent. Les arrêts fortuits sont exclus.
NUCLEAR_CACHE_DIR = CACHE_DIR / "nuclear"


def load_nuclear_features(start: str, end: str, freq: str = "1h", outages: bool = True) -> pd.DataFrame:
    # Renvoie 'time, nuclear_gen_d2, nuclear_gen_d2_trend, nuclear_planned_unavail'
    # au pas freq. Les colonnes manquantes (API indisponible) sont simplement absentes.
    step = "15min" if freq == "15min" else "1h"
    full_idx = pd.date_range(
        start, pd.Timestamp(end) + pd.Timedelta(days=1), freq=step, inclusive="left"
    )
    out = pd.DataFrame({"time": full_idx})

    gen = _nuclear_generation_daily(start, end)
    if gen is not None:
        # Moyenne journalière de J-2 et sa variation sur une semaine (J-2 vs J-9).
        feats = pd.DataFrame({
            "date": gen.index + pd.Timedelta(days=2),
            "nuclear_gen_d2": gen.values,
            "nuclear_gen_d2_trend": (gen - gen.shift(7, freq="D").reindex(gen.index)).values,
        })
        out["date"] = out["time"].dt.normalize()
        out = out.merge(feats, on="date", how="left").drop(columns="date")

    unavail = _nuclear_planned_unavailability(start, end) if outages else None
    if unavail is not None:
        hourly = unavail.reindex(pd.date_range(full_idx.min().floor("h"),
                                               full_idx.max().floor("h"), freq="1h"),
                                 fill_value=0.0)
        out["nuclear_planned_unavail"] = hourly.reindex(out["time"].dt.floor("h")).values
    return out


def _nuclear_generation_daily(start: str, end: str) -> pd.Series | None:
    # Production nucléaire FR (MW), moyenne par jour. 10 jours de marge pour disposer
    # de J-2 et J-9 dès le premier jour.
    def fetch(s, e):
        print(f"[nucleaire] production : {s} -> {e}")
        g = _query_generation("B14", s, e)
        if g is None:
            return pd.DataFrame()
        return _entsoe_frame(g.rename("nuclear_gen"), "1h", s, e).dropna()

    first = f"{pd.Timestamp(start) - pd.Timedelta(days=10):%Y-%m-%d}"
    df = cached_series(NUCLEAR_CACHE_DIR, "generation", first, end, fetch, ENTSOE_SETTLE_DAYS,
                       chunk_days=ENTSOE_CHUNK_DAYS)
    return None if df.empty else df.set_index("time")["nuclear_gen"].resample("D").mean()


def _nuclear_planned_unavailability(start: str, end: str) -> pd.Series | None:
    # MW nucléaires en arrêt planifié, par heure. Un même réacteur peut apparaître
    # dans plusieurs messages qui se chevauchent : on prend le max par réacteur et
    # par heure, puis on somme sur le parc.
    msgs = _fetch_nuclear_unavailability_messages(start, end)
    if msgs is None:
        return None

    msgs = msgs[(msgs["businesstype"] == "Planned maintenance")
                & (msgs["docstatus"].fillna("") != "Cancelled")]
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) + pd.Timedelta(days=1)
    rows = []
    for m in msgs.itertuples(index=False):
        s, e = max(m.start, lo), min(m.end, hi)
        if s >= e:
            continue
        hours = pd.date_range(s.floor("h"), e, freq="1h", inclusive="left")
        mw = float(m.nominal_power) - float(m.avail_qty)
        rows.append(pd.DataFrame({"unit": m.production_resource_name, "time": hours, "mw": mw}))
    if not rows:
        return pd.Series(dtype=float)
    per_unit = pd.concat(rows).groupby(["unit", "time"])["mw"].max()
    total = per_unit.groupby("time").sum().clip(lower=0.0)
    print(f"[load_nuclear] Arrêts planifiés : {len(msgs)} messages, "
          f"moyenne {total.mean():.0f} MW indisponibles")
    return total


def _fetch_nuclear_unavailability_messages(start: str, end: str) -> pd.DataFrame | None:
    # Requêtes mois par mois (l'API plafonne le nombre de documents par appel et
    # répond lentement) ; chaque mois est mis en cache pour pouvoir reprendre.
    month_dir = NUCLEAR_CACHE_DIR / "unavail_months"
    month_dir.mkdir(parents=True, exist_ok=True)
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    parts = []
    for m0 in months:
        month_path = month_dir / f"{m0:%Y-%m}.pkl"
        if month_path.exists():
            parts.append(pd.read_pickle(month_path))
            continue
        m1 = m0 + pd.offsets.MonthBegin(1)
        print(f"[load_nuclear] Indisponibilités {m0:%Y-%m}")
        try:
            u = _entsoe_query(
                "query_unavailability_of_generation_units", "FR", start=pd.Timestamp(m0, tz="Europe/Paris"),
                end=pd.Timestamp(m1, tz="Europe/Paris"), docstatus=None,
            )
        except Exception as exc:
            # Un mois manquant se lirait "aucun arrêt" : on renonce à la feature.
            print(f"[load_nuclear] {m0:%Y-%m} en échec ({exc}) -> arrêts planifiés ignorés, relancer")
            return None
        if u is None:
            continue
        nuclear = u[u["plant_type"] == "Nuclear"].reset_index()
        if m1 <= pd.Timestamp.today().normalize():  # mois en cours : pas de cache (incomplet)
            nuclear.to_pickle(month_path)
        parts.append(nuclear)
    if not parts:
        return None
    msgs = pd.concat(parts, ignore_index=True)
    # Un message chevauchant plusieurs mois est renvoyé plusieurs fois : on garde
    # sa révision la plus récente.
    msgs = msgs.sort_values("revision").drop_duplicates("mrid", keep="last")
    for col in ("start", "end"):
        msgs[col] = pd.to_datetime(msgs[col], utc=True).dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    msgs["avail_qty"] = pd.to_numeric(msgs["avail_qty"], errors="coerce").fillna(0.0)
    msgs["nominal_power"] = pd.to_numeric(msgs["nominal_power"], errors="coerce")
    keep = ["mrid", "revision", "businesstype", "docstatus", "production_resource_name",
            "nominal_power", "avail_qty", "start", "end"]
    return msgs[keep].dropna(subset=["nominal_power"]).reset_index(drop=True)


# Filières du registre national retenues, et nom de la colonne de capacité produite.
CAPACITY_FILIERES = {"Solaire": "solar_capacity", "Eolien": "wind_capacity"}


def load_installed_capacity() -> pd.DataFrame:
    # Lit le registre national des installations et renvoie la capacité installée
    # CUMULÉE (en MW) solaire et éolien, par département et par date de mise en
    # service. Chaque ligne = un palier : la capacité d'un département à un instant t
    # s'obtient par merge_asof (somme des mises en service <= t), ce qui évite
    # d'injecter la capacité future dans une prédiction passée.
    if not REGISTRY_PATH.exists():
        print(f"[load_installed_capacity] registre absent ({REGISTRY_PATH}); capacités ignorées.")
        return pd.DataFrame(columns=["code", "date", "solar_capacity", "wind_capacity"])

    # Deux formats d'export coexistent (data.gouv en camelCase, ODRE en minuscules) :
    # on repère les colonnes utiles par leur nom normalisé.
    aliases = {
        "codedepartement": "code",
        "filiere": "filiere",
        "puismaxinstallee": "puisMaxInstallee",
        "datemiseenservice (format date)": "date",
        "datemiseenservice_date": "date",
    }
    header = pd.read_csv(REGISTRY_PATH, sep=";", encoding="utf-8-sig", nrows=0).columns
    rename = {c: aliases[c.lower()] for c in header if c.lower() in aliases}
    reg = pd.read_csv(
        REGISTRY_PATH, sep=";", encoding="utf-8-sig", usecols=list(rename),
        dtype=str, low_memory=False,
    )
    reg = reg.rename(columns=rename)
    reg = reg[reg["filiere"].isin(CAPACITY_FILIERES)].copy()
    reg["date"] = pd.to_datetime(reg["date"], errors="coerce")
    reg["puisMaxInstallee"] = pd.to_numeric(reg["puisMaxInstallee"], errors="coerce")
    reg = reg.dropna(subset=["code", "date", "puisMaxInstallee"])
    # puisMaxInstallee est en kW dans le registre -> MW (homogène aux forecasts ENTSO-E).
    reg["mw"] = reg["puisMaxInstallee"] / 1000.0
    reg["kind"] = reg["filiere"].map(CAPACITY_FILIERES)

    # Un palier par (département, date) : delta de capacité solaire / éolien ce jour.
    events = (
        reg.pivot_table(index=["code", "date"], columns="kind", values="mw", aggfunc="sum")
        .reset_index()
        .sort_values(["code", "date"])
    )
    for col in CAPACITY_FILIERES.values():
        if col not in events.columns:
            events[col] = 0.0
        # Cumul au sein du département ; pas de mise en service ce jour-là = +0. (Un
        # ffill global ferait hériter un département du cumul du précédent.)
        events[col] = events[col].fillna(0.0).groupby(events["code"]).cumsum()

    print(
        f"[load_installed_capacity] {len(events)} paliers — "
        f"solaire {events.groupby('code')['solar_capacity'].last().sum():.0f} MW, "
        f"éolien {events.groupby('code')['wind_capacity'].last().sum():.0f} MW (capacité actuelle)"
    )
    return events[["code", "date", "solar_capacity", "wind_capacity"]]


OFFICIAL_CAPACITY_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "parc-regional-annuel-prod-eolien-solaire/exports/json"
)


def load_official_capacity() -> pd.DataFrame:
    # Parc officiel RTE par région au 31 décembre ('annee, region, solar_capacity,
    # wind_capacity', MW). Mis en cache ; rafraîchi une fois par mois.
    path = CACHE_DIR / "official_capacity.parquet"
    fresh = path.exists() and time.time() - path.stat().st_mtime < 30 * 86400
    if not fresh:
        try:
            r = requests.get(OFFICIAL_CAPACITY_URL, timeout=60)
            r.raise_for_status()
            d = pd.DataFrame(r.json()).rename(columns={
                "code_insee_region": "code_region", "parc_installe_solaire": "solar_capacity",
                "parc_installe_eolien": "wind_capacity"})
            d = d[["annee", "code_region", "solar_capacity", "wind_capacity"]]
            d = d.rename(columns={"code_region": "region"})
            d["annee"], d["region"] = d["annee"].astype(int), d["region"].astype(str)
            path.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(path, index=False)
        except requests.RequestException as exc:
            if not path.exists():
                raise RuntimeError("Parc officiel RTE (ODRE) indisponible : réessayer plus tard.") from exc
            print(f"[capacité] ODRE indisponible ({type(exc).__name__}) : dernière version en cache")
    return pd.read_parquet(path)


def _capacity_correction(cap: pd.DataFrame, region: pd.Series, official: pd.DataFrame) -> pd.DataFrame:
    # Facteur 'parc officiel / registre' par région, à chaque 1er janvier. Le registre
    # date toutes les toitures < 36 kW d'une commune de la première d'entre elles : il
    # surestime le solaire de 90 % début 2015 (2 % début 2026).
    dates = pd.to_datetime(official["annee"].add(1).astype(str) + "-01-01").unique()
    kinds = ["solar_capacity", "wind_capacity"]
    c = cap.assign(region=cap["code"].map(region))
    rows = []
    for d in sorted(dates):
        last = c[c["date"] < d].groupby("code")[kinds + ["region"]].last()
        rows.append(last.groupby("region")[kinds].sum().assign(time=d))
    reg = pd.concat(rows).reset_index().set_index(["region", "time"])
    off = official.assign(time=pd.to_datetime(official["annee"].add(1).astype(str) + "-01-01"))
    off = off.set_index(["region", "time"])[kinds]
    f = (off / reg.where(reg > 0)).dropna(how="all")
    return f.replace(float("inf"), float("nan")).reset_index()


def _attach_installed_capacity(df_meteo: pd.DataFrame) -> pd.DataFrame:
    # Ajoute à df_meteo (lignes (time, code)) les colonnes 'solar_capacity' et
    # 'wind_capacity' = capacité installée du département à cette date, via un
    # merge_asof backward sur la date de mise en service.
    cap = load_installed_capacity()
    if cap.empty:
        return df_meteo

    df_meteo = df_meteo.copy()
    df_meteo["time"] = pd.to_datetime(df_meteo["time"]).astype("datetime64[ns]")
    left = df_meteo.sort_values("time").reset_index(drop=True)
    cap = cap.astype({"date": "datetime64[ns]"}).sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(
        left, cap,
        left_on="time", right_on="date",
        by="code", direction="backward",
    )
    # Avant la 1re mise en service connue d'un département -> capacité nulle.
    merged["solar_capacity"] = merged["solar_capacity"].fillna(0.0)
    merged["wind_capacity"] = merged["wind_capacity"].fillna(0.0)
    merged = merged.drop(columns=["date"])
    if "region" not in merged:
        return merged

    # Registre (détail par département et par jour) calé sur le parc officiel (niveau) :
    # facteur interpolé entre deux 1ers janvier, constant au-delà du dernier connu.
    region = merged.drop_duplicates("code").set_index("code")["region"]
    factors = _capacity_correction(cap, region, load_official_capacity())
    days = merged["time"].dt.normalize()
    x = days.to_numpy("datetime64[ns]").astype("int64")
    for reg, f in factors.groupby("region"):
        rows = (merged["region"] == reg).to_numpy()
        for kind in ("solar_capacity", "wind_capacity"):
            k = f.dropna(subset=[kind]).sort_values("time")
            if len(k):
                xp = k["time"].to_numpy("datetime64[ns]").astype("int64")
                merged.loc[rows, kind] *= np.interp(x[rows], xp, k[kind])
    return merged
