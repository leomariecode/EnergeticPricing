"""Decides what a run of the daily workflow has to do, from the time and the stored days.

    python -m src.web.schedule live/data

GitHub starts scheduled runs up to 8 hours late, so the workflow is launched every hour and each
run decides here: wait for the morning forecast, work now, or stop. Standard library only, so that
it runs before anything is installed.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

FORECAST_FROM = time(9, 12)  # the load forecasts are due by 10:00, often earlier
LAST_TRY = time(10, 31)      # from here the forecast no longer waits for them (LAST_CALL in update.py)
PRICES_FROM = time(13, 0)
LONGEST_WAIT = timedelta(hours=3)  # a job may last 6 hours; runs arrive about every hour


def plan(now: datetime, days: dict) -> tuple[bool, timedelta]:
    """(is there something to do, how long to wait before). `now` in Paris time, without timezone."""
    tomorrow = days.get(f"{now + timedelta(days=1):%Y-%m-%d}") or {}
    none = timedelta(0)
    if tomorrow.get("predicted"):
        return not tomorrow.get("actual") and now.time() >= PRICES_FROM, none
    wait = max(datetime.combine(now, FORECAST_FROM) - now, none)
    return wait <= LONGEST_WAIT, wait


def retry(now: datetime, days: dict) -> bool:
    """After a run: is tomorrow's forecast still missing, with time left to wait for the load forecast?"""
    tomorrow = days.get(f"{now + timedelta(days=1):%Y-%m-%d}") or {}
    return not tomorrow.get("predicted") and FORECAST_FROM <= now.time() < LAST_TRY


def main() -> None:
    folder = Path(sys.argv[1])
    days = {}
    for path in folder.glob("prices_*.json"):
        days.update(json.loads(path.read_text(encoding="utf-8")))
    now = datetime.now(ZoneInfo("Europe/Paris")).replace(tzinfo=None)
    if "--retry" in sys.argv:
        print("yes" if retry(now, days) else "no")
        return
    go, wait = plan(now, days)
    print(f"go={'yes' if go else 'no'}\nwait={int(wait.total_seconds())}")


if __name__ == "__main__":
    main()
