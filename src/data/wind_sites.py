"""Vent à hauteur d'éolienne (100 m), relevé près des vrais parcs plutôt qu'aux préfectures.

Une quarantaine de points : les parcs terrestres du registre regroupés par proximité
(k-means pondéré par la puissance) et chaque parc en mer à sa position réelle.

    python -m src.data.wind_sites            # télécharge tout (reprend si interrompu)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import requests

from src.data import loader
from src.data.cache import cached_series, to_paris_naive

SITES_PATH = loader.DATA_DIR / "Geographie" / "wind_sites.csv"
COMMUNES_PATH = loader.CACHE_DIR / "communes.parquet"
WIND_VARS = ["wind_speed_100m", "wind_direction_100m", "wind_gusts_10m", "wind_speed_10m", "temperature_2m"]
WIND_FC_START = "2024-02-18"  # début des prévisions archivées à 100 m
N_ONSHORE = 36

# Parcs en mer : le registre donne la commune de raccordement, pas l'emplacement.
OFFSHORE = {  # code commune : (nom, latitude, longitude), positions approchées
    "44184": ("Guérande", 47.16, -2.60), "76259": ("Fécamp", 49.89, 0.23),
    "22054": ("Saint-Brieuc", 48.85, -2.53), "85012": ("Yeu-Noirmoutier", 46.90, -2.48),
    "76618": ("Dieppe-Le Tréport", 50.14, 1.12),
}


def _communes() -> pd.DataFrame:
    if not COMMUNES_PATH.exists():
        r = requests.get("https://geo.api.gouv.fr/communes",
                         params={"fields": "code,centre", "format": "json"}, timeout=120)
        r.raise_for_status()
        rows = [(c["code"], c["centre"]["coordinates"][1], c["centre"]["coordinates"][0])
                for c in r.json() if c.get("centre")]
        COMMUNES_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["commune", "lat", "lon"]).to_parquet(COMMUNES_PATH, index=False)
    return pd.read_parquet(COMMUNES_PATH)


def wind_farms() -> pd.DataFrame:
    """Un parc par ligne : 'mw, date, lat, lon, offshore'."""
    d = pd.read_csv(loader.REGISTRY_PATH, sep=";", low_memory=False, dtype={"codeinseecommune": str},
                    usecols=["filiere", "puismaxinstallee", "codeinseecommune", "codetechnologie",
                             "datemiseenservice_date"])
    d = d[d["filiere"] == "Eolien"]
    out = pd.DataFrame({
        "commune": d["codeinseecommune"].str.zfill(5), "mw": d["puismaxinstallee"] / 1000.0,
        "date": pd.to_datetime(d["datemiseenservice_date"], errors="coerce").astype("datetime64[ns]"),
        "offshore": d["codetechnologie"].astype(str).str.startswith("M."),
    }).merge(_communes(), on="commune", how="inner")
    for code, (_, lat, lon) in OFFSHORE.items():
        out.loc[out["offshore"] & (out["commune"] == code), ["lat", "lon"]] = lat, lon
    # Outre-mer et Corse : hors du réseau métropolitain, donc hors du prix français.
    out = out[~out["commune"].str.startswith(("97", "98", "2A", "2B"))]
    # Sans date (400 MW, surtout anciens) : considérés en service depuis le début.
    out["date"] = out["date"].fillna(pd.Timestamp("2000-01-01"))
    return out[out["mw"] > 0].reset_index(drop=True)


def _xy(lat, lon) -> np.ndarray:
    return np.column_stack([np.asarray(lat) * 111.0, np.asarray(lon) * 111.0 * np.cos(np.radians(46.5))])


def sites() -> pd.DataFrame:
    """Points de vent, 'site, lat, lon, offshore'. Figés dans un fichier : ne bougent plus."""
    if not SITES_PATH.exists():
        from sklearn.cluster import KMeans
        f = wind_farms()
        on = f[~f["offshore"]]
        km = KMeans(N_ONSHORE, n_init=20, random_state=42).fit(_xy(on["lat"], on["lon"]), sample_weight=on["mw"])
        c = km.cluster_centers_
        s = pd.DataFrame({"lat": c[:, 0] / 111.0, "lon": c[:, 1] / 111.0 / np.cos(np.radians(46.5)), "offshore": 0})
        s = s.sort_values(["lat", "lon"], ascending=[False, True])
        s.insert(0, "site", [f"T{i:02d}" for i in range(1, len(s) + 1)])
        sea = pd.DataFrame([(f"M{i}", lat, lon, 1) for i, (_, lat, lon) in enumerate(OFFSHORE.values(), 1)],
                           columns=s.columns)
        pd.concat([s, sea]).round(4).to_csv(SITES_PATH, index=False)
    return pd.read_csv(SITES_PATH)


def site_capacity() -> pd.DataFrame:
    """Puissance cumulée (MW, registre) par site : index = date de mise en service."""
    f, s = wind_farms(), sites()
    d2 = ((_xy(f["lat"], f["lon"])[:, None, :] - _xy(s["lat"], s["lon"])[None]) ** 2).sum(axis=2)
    # Un parc en mer va à un point en mer, un parc à terre à un point à terre.
    fixed = f["offshore"].to_numpy() & f["commune"].isin(OFFSHORE).to_numpy()
    d2 = np.where(fixed[:, None] == (s["offshore"].to_numpy() == 1)[None], d2, np.inf)
    f["site"] = s["site"].to_numpy()[d2.argmin(axis=1)]
    return f.pivot_table(index="date", columns="site", values="mw", aggfunc="sum").reindex(columns=s["site"]).fillna(0.0).cumsum()


def load_site(site: str, lat: float, lon: float, start: str, end: str, source: str) -> pd.DataFrame:
    day = pd.Timedelta(days=1)

    def fetch(s, e):
        lo, hi = pd.Timestamp(s) - day, pd.Timestamp(e) + day
        today = pd.Timestamp.now().normalize()
        if source == "observed":
            old, suffix = "https://archive-api.open-meteo.com/v1/archive", ""
            cutoff = today - loader.ARCHIVE_LAG_DAYS * day
        else:
            old, suffix = "https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day2"
            cutoff = today - loader.METEO_FC_RECENT_DAYS * day
        chunks = []
        if lo <= cutoff:
            chunks.append(loader._fetch_meteo(old, lat, lon, lo, min(hi, cutoff), suffix, variables=WIND_VARS))
        if hi > cutoff:
            chunks.append(loader._fetch_meteo("https://api.open-meteo.com/v1/forecast", lat, lon,
                                              max(lo, cutoff + day), hi, suffix, variables=WIND_VARS))
        print(f"[vent {source}] {site} : {s} -> {e} téléchargé", flush=True)
        df = pd.concat(chunks).set_index("time").sort_index().asfreq("h")
        df["wind_gusts_10m"] = df["wind_gusts_10m"].shift(-1)  # rafale max de l'heure PRÉCÉDENTE
        # Direction -> composantes, sinon la moyenne au changement d'heure n'a pas de sens.
        rad = np.radians(df.pop("wind_direction_100m"))
        df["wind_u"], df["wind_v"] = np.sin(rad), np.cos(rad)
        return loader._clip_days(to_paris_naive(df.dropna(how="all").reset_index()), s, e)

    return cached_series(loader.CACHE_DIR / f"wind_sites_{source}", site, start, end, fetch,
                         settle_days=loader.ARCHIVE_LAG_DAYS + 1, ttl=loader.METEO_TTL)


def load_wind_sites(start: str, end: str, source: str) -> pd.DataFrame:
    """Une ligne par (heure, site)."""
    return pd.concat([load_site(r.site, r.lat, r.lon, start, end, source).assign(site=r.site)
                      for r in sites().itertuples()], ignore_index=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    yesterday = f"{pd.Timestamp.now() - pd.Timedelta(days=1):%Y-%m-%d}"
    load_wind_sites(WIND_FC_START, yesterday, "forecast")
    # L'observé sert à l'historique et au recalage : inutile au-delà d'un an de période commune.
    load_wind_sites("2015-01-05", "2025-06-30", "observed")
    print("Terminé.")
