"""Downloads all model data into data/cache/ (resumes where it stopped).

    python -m src.data.download [--end YYYY-MM-DD]

The first time, the free Open-Meteo quotas and ENTSO-E outages may spread it over several
days. Afterwards, only missing days are requested.
"""
import argparse
import sys

import pandas as pd
import requests

from src.data import loader, neighbours, wind_sites as ws
from src.models import price, quarter, renewables as rn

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
    ap.add_argument("--end", default=f"{yesterday:%Y-%m-%d}")
    end = ap.parse_args().end

    steps = {
        "generation registry": download_registry,
        "official capacity": loader.load_official_capacity,
        "TTF gas": lambda: loader.load_gas_price(price.GAS_START, end),
        "prices": lambda: loader.load_entsoe_data(price.GAS_START, end),
        "load forecast": lambda: loader.load_entsoe_forecasts(price.GAS_START, end),
        "quarter-hour prices and load": lambda: quarter.load_quarters(end),
        "solar and wind output": lambda: loader.load_renewable_generation(rn.HISTORY_START, end),
        "nuclear output": lambda: loader.load_nuclear_features(price.GAS_START, end, outages=False),
        "weather forecast": lambda: loader.load_meteo_all(loader.METEO_FC_START, end, source="forecast"),
        "observed weather": lambda: loader.load_meteo_all(rn.HISTORY_START, rn.OBS_END_SOLAR),
        "100 m wind forecast": lambda: ws.load_wind_sites(ws.WIND_FC_START, end, "forecast"),
        "observed 100 m wind": lambda: ws.load_wind_sites(rn.HISTORY_START, rn.OBS_END_WIND, "observed"),
        "neighbouring countries": lambda: neighbours.download(end),
    }
    failed = []
    for name, step in steps.items():
        print(f"=== {name}", flush=True)
        try:
            step()
        except Exception as exc:  # one failing source does not block the others
            failed.append(name)
            print(f"!!! {name} : {exc}", flush=True)
    print("Done." if not failed else f"Incomplete, run again: {', '.join(failed)}")
    return bool(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    sys.exit(main())
