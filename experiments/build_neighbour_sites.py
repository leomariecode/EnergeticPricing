"""Builds the weather points and installed capacity of the neighbouring countries.

Output, versioned:
    data/Geographie/neighbour_sites.csv      country, site, lat, lon, offshore
    data/Geographie/neighbour_capacity.csv   country, kind, year, site, mw (end of year)

Sources: MaStR (Germany, via Zenodo 14843222), REPD (Great Britain), Terna (Italy, by province),
WRI plant positions + REE output by region (Spain). Only needs to be run again to refresh them:

    pip install pyproj openpyxl
    python experiments/build_neighbour_sites.py
"""
import io
import json
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
warnings.filterwarnings("ignore", message="Workbook contains no default style")

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans

RAW = ROOT / "data" / "neighbours" / "raw"
GEO = ROOT / "data" / "Geographie"
YEARS = range(2014, 2027)
POINTS = {"DE": (15, 3), "GB": (9, 5), "ES": (13, 0), "IT": (12, 0)}  # onshore, offshore
MASTR = "https://zenodo.org/records/14843222/files/bnetza_mastr_{}_raw.csv.zip?download=1"
REPD = "https://assets.publishing.service.gov.uk/media/6af42ff0a4004bdbe54e54a5/REPD_Publication_Q3_2026.csv"
WRI = ("https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database/"
       "global_power_plant_database.csv")
TERNA = ("https://dati.terna.it/api/sitecore/dati/downloadcenter/records?f=xlsx&filterDataset=CapacityRenewableSources"
         "&filterYear={}&filterMonth=12&orderByColumn=Anno&orderByDir=desc&db=dati&pageSize=5000")
REE = ("https://apidatos.ree.es/es/datos/generacion/estructura-generacion?start_date={0}-01-01T00:00"
       "&end_date={0}-12-31T23:59&time_trunc=year&geo_trunc=electric_system&geo_limit=ccaa&geo_ids={1}")
# Mainland Spanish regions: REE code, approximate centre.
CCAA = {"Andalucía": (4, 37.4, -4.8), "Aragón": (5, 41.4, -0.8), "Cantabria": (6, 43.2, -4.0),
        "Castilla-La Mancha": (7, 39.3, -2.9), "Castilla y León": (8, 41.8, -4.7), "Cataluña": (9, 41.6, 1.1),
        "País Vasco": (10, 43.0, -2.6), "Asturias": (11, 43.3, -6.0), "Madrid": (13, 40.4, -3.7),
        "Navarra": (14, 42.6, -1.7), "C. Valenciana": (15, 39.5, -0.7), "Extremadura": (16, 39.0, -6.1),
        "Galicia": (17, 42.9, -8.0), "La Rioja": (20, 42.3, -2.4), "Murcia": (21, 37.9, -1.4)}

# Italian provinces whose name differs from their main town in GeoNames.
PROVINCES = {
    "Barletta-Andria-Trani": (41.23, 16.29), "Bolzano/Bozen": (46.50, 11.35), "Carbonia Iglesias": (39.17, 8.52),
    "Firenze": (43.77, 11.25), "Forlì-Cesena": (44.18, 12.13), "Genova": (44.41, 8.93), "Mantova": (45.16, 10.79),
    "Massa-Carrara": (44.04, 10.14), "Medio Campidano": (39.56, 8.90), "Milano": (45.46, 9.19),
    "Monza e della Brianza": (45.58, 9.27), "Napoli": (40.85, 14.27), "Ogliastra": (39.93, 9.66),
    "Olbia-Tempio": (40.92, 9.50), "Olbia0tempio": (40.92, 9.50), "Padova": (45.41, 11.88),
    "Pesaro E Urbino": (43.91, 12.91), "Reggio Di Calabria": (38.11, 15.65), "Reggio Nell'Emilia": (44.70, 10.63),
    "Roma": (41.89, 12.48), "Sud Sardegna": (39.40, 8.80), "Torino": (45.07, 7.69), "Venezia": (45.44, 12.33),
    "Verbano-Cusio-Ossola": (45.92, 8.55), "Verbano0cusio0ossola": (45.92, 8.55)}


def get(url: str, name: str) -> Path:
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", name)
        for i in range(1, 9):
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException as exc:
                if i == 8:
                    raise
                print(f"  {type(exc).__name__}, waiting {20 * i}s")
                time.sleep(20 * i)
        path.write_bytes(r.content)
        time.sleep(1)
    return path


def by_year(d: pd.DataFrame) -> pd.DataFrame:
    """Farms with start / stop years -> capacity in service at the end of each year."""
    rows = [d[(d["start"] <= y) & ~(d["stop"] <= y)].assign(year=y) for y in YEARS]
    return pd.concat(rows)[["kind", "year", "lat", "lon", "offshore", "mw"]]


def mastr(kind: str) -> pd.DataFrame:
    """Aggregated registry: wind unit by unit, solar per 2-digit postcode and year (5 million units)."""
    path = RAW / f"de_{kind}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    cols = ["Bruttoleistung", "Inbetriebnahmedatum", "DatumEndgueltigeStilllegung", "Laengengrad",
            "Breitengrad", "Postleitzahl", "Lage"]
    z = zipfile.ZipFile(get(MASTR.format(kind), f"de_{kind}.zip"))
    name = next(n for n in z.namelist() if n.endswith(".csv"))
    parts = []
    for c in pd.read_csv(z.open(name), usecols=lambda x: x in cols, chunksize=400_000, dtype={"Postleitzahl": str}):
        if kind == "solar":
            c = c[c["DatumEndgueltigeStilllegung"].isna()]
            kw = c["Bruttoleistung"]
            c = c.assign(plz2=c["Postleitzahl"].str.replace(".0", "", regex=False).str.zfill(5).str[:2],
                         y=pd.to_datetime(c["Inbetriebnahmedatum"], errors="coerce").dt.year,
                         wlat=c["Breitengrad"] * kw, wlon=c["Laengengrad"] * kw, wmw=kw.where(c["Breitengrad"].notna()))
            c = c.groupby(["plz2", "y"])[["Bruttoleistung", "wlat", "wlon", "wmw"]].sum()
        parts.append(c)
    d = pd.concat(parts, ignore_index=True)
    d = d.groupby(level=[0, 1]).sum() if kind == "solar" else d
    d.to_parquet(path)
    return d


def germany() -> pd.DataFrame:
    w = mastr("wind")
    start = pd.to_datetime(w["Inbetriebnahmedatum"], errors="coerce").dt.year
    w = pd.DataFrame({"kind": "wind", "lat": w["Breitengrad"], "lon": w["Laengengrad"], "mw": w["Bruttoleistung"] / 1000,
                      "offshore": (w["Lage"] == "Windkraft auf See").astype(int), "start": start,
                      "stop": pd.to_datetime(w["DatumEndgueltigeStilllegung"], errors="coerce").dt.year})
    s = mastr("solar").reset_index()
    # Small panels have no coordinates: centre of the larger ones with the same postcode area.
    c = s.groupby("plz2")[["wlat", "wlon", "wmw"]].sum()
    s = s.assign(lat=s["plz2"].map(c["wlat"] / c["wmw"]), lon=s["plz2"].map(c["wlon"] / c["wmw"]))
    s = pd.DataFrame({"kind": "solar", "lat": s["lat"], "lon": s["lon"], "mw": s["Bruttoleistung"] / 1000,
                      "offshore": 0, "start": s["y"], "stop": np.nan})
    return by_year(pd.concat([w, s]).dropna(subset=["lat", "lon", "start"]))


def great_britain() -> pd.DataFrame:
    from pyproj import Transformer
    d = pd.read_csv(get(REPD, "repd.csv"), encoding="cp1252", low_memory=False)
    kinds = {"Wind Onshore": "wind", "Wind Offshore": "wind", "Solar Photovoltaics": "solar"}
    # Northern Ireland belongs to the Irish market.
    d = d[d["Technology Type"].isin(kinds) & (d["Development Status (short)"] == "Operational")
          & (d["Country"] != "Northern Ireland")]
    num = lambda c: pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(num("X-coordinate"), num("Y-coordinate"))
    out = pd.DataFrame({"kind": d["Technology Type"].map(kinds), "lat": lat, "lon": lon,
                        "mw": num("Installed Capacity (MWelec)"),
                        "offshore": (d["Technology Type"] == "Wind Offshore").astype(int),
                        "start": pd.to_datetime(d["Operational"], dayfirst=True, errors="coerce").dt.year, "stop": np.nan})
    return by_year(out[np.isfinite(out["lat"])].dropna(subset=["mw", "start"]))


def _province_centres() -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(get("https://download.geonames.org/export/dump/IT.zip", "geonames_IT.zip").read_bytes()))
    g = pd.read_csv(z.open("IT.txt"), sep="\t", header=None, low_memory=False, usecols=[1, 4, 5, 7, 11, 14],
                    names=["name", "lat", "lon", "code", "prov", "pop"], keep_default_na=False)
    g = g[g["code"].isin(["PPLA", "PPLA2", "PPLC"])]
    return g.sort_values("pop", ascending=False).drop_duplicates("name").set_index("name")[["lat", "lon"]]


def italy() -> pd.DataFrame:
    extra = pd.DataFrame(PROVINCES, index=["lat", "lon"]).T
    centre = _province_centres()
    centre = pd.concat([extra, centre[~centre.index.isin(extra.index)]])
    parts = []
    for y in YEARS:
        d = pd.read_excel(get(TERNA.format(y), f"terna_{y}.xlsx"))
        d.columns = ["year", "type", "region", "province", "source", "mw"]
        d = d[(d["type"] == "Netta") & d["source"].isin(["Eolico", "Fotovoltaico"]) & d["mw"].notna()]
        if d.empty:
            print(f"  Terna: nothing for {y}")
            continue
        name = d["province"]
        missing = sorted(set(name) - set(centre.index))
        if missing:
            print("  provinces without position:", missing, f"{d.loc[name.isin(missing), 'mw'].sum():.0f} MW")
        parts.append(pd.DataFrame({
            "kind": d["source"].map({"Eolico": "wind", "Fotovoltaico": "solar"}), "year": y,
            "lat": name.map(centre["lat"]), "lon": name.map(centre["lon"]), "offshore": 0, "mw": d["mw"]}).dropna())
    return pd.concat(parts)


def spain() -> pd.DataFrame:
    farms = pd.read_csv(get(WRI, "wri.csv"), low_memory=False)
    farms = farms[(farms["country"] == "ESP") & farms["primary_fuel"].isin(["Wind", "Solar"]) & (farms["latitude"] > 35.8)
                  & (farms["longitude"].between(-9.5, 3.4))]
    centres = pd.DataFrame(CCAA, index=["code", "lat", "lon"]).T
    d2 = (farms["latitude"].to_numpy()[:, None] - centres["lat"].to_numpy()) ** 2 + (
        (farms["longitude"].to_numpy()[:, None] - centres["lon"].to_numpy()) * 0.76) ** 2
    farms = farms.assign(region=centres.index.to_numpy()[d2.argmin(axis=1)],
                         kind=farms["primary_fuel"].str.lower())
    parts = []
    for region, (code, lat, lon) in CCAA.items():
        for y in YEARS:
            r = json.loads(get(REE.format(y, code), f"ree_{code}_{y}.json").read_text("utf-8"))
            mwh = {i["type"]: i["attributes"]["values"][0]["value"] for i in r.get("included", [])}
            for kind, name in (("wind", "Eólica"), ("solar", "Solar fotovoltaica")):
                f = farms[(farms["region"] == region) & (farms["kind"] == kind)]
                if name not in mwh:
                    continue
                # Output -> equivalent capacity (2,100 h / 1,700 h a year); totals are rescaled later.
                mw = mwh[name] / {"wind": 2100, "solar": 1700}[kind]
                pos = f[["latitude", "longitude", "capacity_mw"]].to_numpy() if len(f) else np.array([[lat, lon, 1.0]])
                parts.append(pd.DataFrame({"kind": kind, "year": y, "lat": pos[:, 0], "lon": pos[:, 1], "offshore": 0,
                                           "mw": mw * pos[:, 2] / pos[:, 2].sum()}))
    d = pd.concat(parts, ignore_index=True)
    # Output also follows the weather of the year (and this year is not over): farms do not shrink.
    d["mw"] = d.sort_values("year").groupby(["kind", "lat", "lon"])["mw"].cummax()
    return d


def scale_to_national(cap: pd.DataFrame, country: str) -> pd.DataFrame:
    """Germany (registry copy of Feb 2025) and Spain (deduced from output): national totals of
    energy-charts.info. Terna and REPD are already up to date."""
    if country not in ("DE", "ES"):
        return cap
    url = f"https://api.energy-charts.info/installed_power?country={country.lower()}&time_step=yearly"
    j = json.loads(get(url, f"ec_cap_{country.lower()}.json").read_text("utf-8"))
    names = {"Wind onshore": "wind", "Wind offshore": "wind", "Solar AC": "solar"}
    total = pd.concat([pd.DataFrame({"kind": names[p["name"]], "year": [int(x) for x in j["time"]], "gw": p["data"]})
                       for p in j["production_types"] if p["name"] in names]).astype({"gw": float})
    total = total.dropna().groupby(["kind", "year"])["gw"].sum() * 1000
    ratio = total / cap.groupby(["kind", "year"])["mw"].sum()
    key = pd.MultiIndex.from_frame(cap[["kind", "year"]])
    return cap.assign(mw=(cap["mw"] * ratio.reindex(key).fillna(1.0).to_numpy()).round(1))


def cluster(d: pd.DataFrame, country: str):
    """Farms -> about fifteen weather points; each farm goes to the nearest one."""
    k_on, k_off = POINTS[country]
    scale = np.cos(np.radians(d["lat"].mean()))
    xy = np.column_stack([d["lat"], d["lon"] * scale])
    # Wind varies more from place to place than sunshine: it weighs more.
    last = (d["year"] == d["year"].max()).to_numpy()
    weight = d["mw"].to_numpy() * np.where(d["kind"] == "wind", 1.0, 0.4)
    path, sites, site = GEO / "neighbour_sites.csv", [], np.empty(len(d), dtype=object)
    frozen = pd.read_csv(path) if path.exists() else None  # points no longer move: weather is cached
    for sea, k in ((0, k_on), (1, k_off)):
        m = (d["offshore"] == sea).to_numpy()
        if not k or not m.any():
            continue
        if frozen is not None:
            s = frozen[(frozen["country"] == country) & (frozen["offshore"] == sea)]
            centres = np.column_stack([s["lat"], s["lon"] * scale])
            site[m] = s["site"].to_numpy()[((xy[m][:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)]
            sites.append(s)
            continue
        km = KMeans(k, n_init=20, random_state=42).fit(xy[m & last], sample_weight=weight[m & last])
        names = np.array([f"{country}_{'M' if sea else 'T'}{i:02d}" for i in range(1, k + 1)])
        site[m] = names[km.predict(xy[m])]
        sites.append(pd.DataFrame({"country": country, "site": names, "lat": km.cluster_centers_[:, 0].round(3),
                                   "lon": (km.cluster_centers_[:, 1] / scale).round(3), "offshore": sea}))
    cap = d.assign(site=site).groupby(["kind", "year", "site"])["mw"].sum().round(1).reset_index()
    return pd.concat(sites), cap.assign(country=country)[["country", "kind", "year", "site", "mw"]]


def main():
    sites, caps = [], []
    for country, build in {"DE": germany, "GB": great_britain, "ES": spain, "IT": italy}.items():
        s, c = cluster(build(), country)
        c = scale_to_national(c, country)
        print(country, len(s), "points;", (c.groupby(["kind", "year"])["mw"].sum() / 1000).round(1).unstack().to_string())
        sites.append(s)
        caps.append(c)
    pd.concat(sites).to_csv(GEO / "neighbour_sites.csv", index=False)
    pd.concat(caps).to_csv(GEO / "neighbour_capacity.csv", index=False)


if __name__ == "__main__":
    main()
