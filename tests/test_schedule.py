from datetime import datetime, timedelta

import pytest

from src.web import update
from src.web.schedule import LAST_TRY, plan, retry

FORECAST = {"2027-01-05": {"predicted": [1.0], "actual": None}}
COMPLETE = {"2027-01-05": {"predicted": [1.0], "actual": [1.0]}}


def at(time):
    return datetime.fromisoformat(f"2027-01-04 {time}")


@pytest.mark.parametrize("time, days, go, minutes", [
    ("03:00", {}, False, None),       # too early: a later run will do it
    ("06:12", {}, True, 180),
    ("08:12", {}, True, 60),
    ("09:30", {}, True, 0),
    ("17:00", {}, True, 0),           # late, still better than a missing day
    ("09:30", FORECAST, False, None),
    ("12:59", FORECAST, False, None),
    ("13:00", FORECAST, True, 0),     # prices
    ("13:00", COMPLETE, False, None),
])
def test_plan(time, days, go, minutes):
    done, wait = plan(at(time), days)
    assert done is go
    if go:
        assert wait == timedelta(minutes=minutes)


def test_every_delay_leaves_a_run_before_the_auction():
    # Hourly runs, all late by the same time: one of them always works at 09:12.
    for late in range(0, 12 * 60, 7):
        starts = [at("00:12") - timedelta(days=1) + timedelta(hours=h, minutes=late) for h in range(36)]
        ready = [s + wait for s in starts for go, wait in [plan(s, {})] if go and s.date() == at("00:00").date()]
        assert min(ready) == at("09:12")


def test_retry_until_the_last_call():
    assert retry(at("09:20"), {}) and retry(at("10:30"), {})
    assert not retry(at("10:31"), {}) and not retry(at("00:30"), {})
    assert not retry(at("09:20"), FORECAST)
    # The last try must come once the update no longer waits for the load forecast.
    assert timedelta(hours=LAST_TRY.hour, minutes=LAST_TRY.minute) > update.LAST_CALL
