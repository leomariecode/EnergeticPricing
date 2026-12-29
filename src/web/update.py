"""Updates the data of the website: forecasts the missing days and adds the published prices.

    python -m src.web.update

One file per year in site/data/, with 96 values per day (Paris time) for the forecast and the
actual price. A forecast, once written, is never changed. 'issued' is the time it was made, only
for forecasts made before the auction (the day before, 12:00); without it, the day was replayed
afterwards with the data known before the auction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.market.market import EnergyMarket
from src.models import quarter

DAY = pd.Timedelta(days=1)
SITE_DATA = Path("site") / "data"
REPLAY = Path("experiments") / "results" / "final_backtest_2026_15min.parquet"
RECENT_DAYS = 10  # prices published late are still added during this time
# Load forecasts are due by 10:00. After this time, do without rather than miss the auction.
LAST_CALL = pd.Timedelta(hours=10, minutes=30)


def paris_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Europe/Paris").tz_localize(None)


def last_forecast(days: dict) -> str:
    return max(k for k, d in days.items() if d["predicted"])


def recent(now: pd.Timestamp) -> str:
    return f"{now - RECENT_DAYS * DAY:%Y-%m-%d}"


def read_days(folder: Path) -> dict:
    """{'2026-01-01': {'issued', 'predicted', 'actual'}} for every stored day."""
    days = {}
    for path in sorted(folder.glob("prices_*.json")):
        days.update(json.loads(path.read_text(encoding="utf-8")))
    return days


def write_days(folder: Path, days: dict, now: pd.Timestamp) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    years = sorted({d[:4] for d in days})
    for year in years:
        rows = [f"{json.dumps(d)}:{json.dumps(days[d], separators=(',', ':'))}" for d in sorted(days) if d[:4] == year]
        # One line per day: readable differences in git.
        (folder / f"prices_{year}.json").write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8", newline="\n")
    index = {"updated": f"{now:%Y-%m-%dT%H:%M}", "years": [int(y) for y in years]}
    (folder / "index.json").write_text(json.dumps(index) + "\n", encoding="utf-8", newline="\n")


def day_values(s: pd.Series, day: pd.Timestamp) -> list | None:
    """The 96 values of one day, None if nothing is known. Missing quarter-hours are null."""
    v = s.reindex(pd.date_range(day, periods=96, freq="15min"))
    # A few isolated values are not a day (the clock change only removes four).
    if v.notna().sum() < 90:
        return None
    return [None if np.isnan(x) else round(float(x), 2) for x in v]


def add_forecast(days: dict, predicted: pd.Series, issued: pd.Timestamp | None = None) -> None:
    """Adds the days not forecast yet; those already there are left as they are."""
    for day in predicted.index.normalize().unique():
        key, values = f"{day:%Y-%m-%d}", day_values(predicted, day)
        if values is None or days.get(key, {}).get("predicted"):
            continue
        before_auction = issued is not None and issued < day - pd.Timedelta(hours=12)
        days[key] = {"issued": f"{issued:%Y-%m-%dT%H:%M}" if before_auction else None,
                     "predicted": values, "actual": None}


def add_actual(days: dict, actual: pd.Series, since: str) -> None:
    for key, d in days.items():
        if key >= since or d["actual"] is None:
            d["actual"] = day_values(actual, pd.Timestamp(key)) or d["actual"]


def update(market: EnergyMarket, days: dict, clock=paris_now) -> None:
    """Forecasts every day missing up to tomorrow, then adds the published prices."""
    now = clock()
    tomorrow = now.normalize() + DAY
    first = pd.Timestamp(last_forecast(days)) + DAY
    last_replayed = min(market.last_priced_day, tomorrow)
    if first <= last_replayed:
        add_forecast(days, market.backtest(first, last_replayed, plot=False)["predicted"])
    for day in pd.date_range(max(first, market.last_priced_day + DAY), tomorrow):
        if day in market.load_replaced and now < now.normalize() + LAST_CALL:
            print(f"[web] {day:%Y-%m-%d}: load forecast not published yet, left to the next run")
            break
        predicted = market.predict(day, plot=False)["predicted"]
        add_forecast(days, predicted, issued=clock())  # the time it is finished, not started
    add_actual(days, market.quarters["price"], recent(now))


def main() -> None:
    now = paris_now()
    tomorrow = f"{now + DAY:%Y-%m-%d}"
    days = read_days(SITE_DATA)
    before = json.dumps(days)
    if days and last_forecast(days) >= tomorrow:
        if days[tomorrow]["actual"]:
            print("[web] Forecast and prices of tomorrow already there: nothing to do")
            return
        # Only the prices are missing: no need for the model.
        add_actual(days, quarter.load_quarters(tomorrow)["price"], recent(now))
    else:
        market = EnergyMarket()
        market.initialize()
        if not days:
            replay = pd.read_parquet(REPLAY)
            add_forecast(days, replay["predicted"])
            # The day before the first one, to compare with "same price as the day before".
            days[f"{replay.index[0] - DAY:%Y-%m-%d}"] = {"issued": None, "predicted": None, "actual": None}
        update(market, days)
    if json.dumps(days) == before:
        print("[web] Nothing new")
        return
    write_days(SITE_DATA, days, paris_now())
    print(f"[web] {len(days)} days written to {SITE_DATA}, up to {max(days)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    main()
