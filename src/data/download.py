"""Télécharge toutes les données dans data/cache/ (reprend où il s'était arrêté).

    python -m src.data.download [--start 2023-01-01] [--end AAAA-MM-JJ] [--nuclear]
"""
import argparse
import sys

import pandas as pd
import requests

from src.data import loader

REGISTRY_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "registre-national-installation-production-stockage-electricite-agrege/exports/csv"
)


def download_registry() -> None:
    path = loader.REGISTRY_PATH
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with requests.get(REGISTRY_URL, params={"delimiter": ";"}, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(path)


def main() -> int:
    yesterday = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=f"{yesterday:%Y-%m-%d}")
    ap.add_argument("--nuclear", action="store_true", help="ajoute le nucléaire (~20 min)")
    a = ap.parse_args()

    steps = {
        "registre des installations": download_registry,
        "gaz TTF": lambda: loader.load_gas_price(a.start, a.end),
        "prix FR": lambda: loader.load_entsoe_data(a.start, a.end),
        "prévisions ENTSO-E": lambda: loader.load_entsoe_forecasts(a.start, a.end),
        "prix voisins": lambda: loader.load_entsoe_neighbour_prices(a.start, a.end),
        "météo": lambda: loader.load_meteo_all(a.start, a.end),
    }
    if a.nuclear:
        steps["nucléaire"] = lambda: loader.load_nuclear_features(a.start, a.end)

    failed = []
    for name, step in steps.items():
        print(f"=== {name}", flush=True)
        try:
            step()
        except Exception as exc:  # une source en panne ne bloque pas les autres
            failed.append(name)
            print(f"!!! {name} : {exc}", flush=True)
    print("Terminé." if not failed else f"Incomplet, à relancer : {', '.join(failed)}")
    return bool(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    sys.exit(main())
