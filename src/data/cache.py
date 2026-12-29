"""Incremental parquet cache for downloaded time series.

One file per series, which grows as data is downloaded, and a .json that records what is
*final*. The last days (prices not published yet, weather forecasts) stay provisional and are
downloaded again on the next call: a partial file is never mistaken for a complete one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

DAY = pd.Timedelta(days=1)


def to_paris_naive(df: pd.DataFrame) -> pd.DataFrame:
    # Timezone-aware 'time' -> naive Paris local time, ONE row per local hour. When switching to
    # winter time, 02:00 exists twice: average both.
    out = df.copy()
    out["time"] = pd.DatetimeIndex(out["time"]).tz_convert("Europe/Paris").tz_localize(None)
    out["time"] = out["time"].astype("datetime64[ns]")
    return out.groupby("time", as_index=False).mean()


def _chunks(todo, meta, chunk_days):
    # Splits each range moving away from the stored data: backwards for the earlier part, forwards
    # for what follows.
    for lo, hi in todo:
        is_head = meta is not None and hi < meta["start"]
        step = (chunk_days or (hi - lo).days + 1) * DAY
        parts = []
        if is_head:
            while hi >= lo:
                parts.append((max(lo, hi - step + DAY), hi))
                hi = hi - step
        else:
            while lo <= hi:
                parts.append((lo, min(hi, lo + step - DAY)))
                lo = lo + step
        for a, b in parts:
            yield a, b, is_head


def cached_series(
    cache_dir: Path,
    key: str,
    start: str,
    end: str,
    fetch: Callable[[str, str], pd.DataFrame],
    settle_days: int,
    ttl: pd.Timedelta = pd.Timedelta(0),
    now: pd.Timestamp | None = None,
    chunk_days: int | None = None,
    needs_tomorrow: bool = False,
) -> pd.DataFrame:
    """Returns the series over [start, end] (days included), downloading only what is missing.

    fetch(start, end) -> DataFrame with 'time' (Paris, naive); may be empty.
    settle_days: age (days) from which data is considered final.
    ttl: how long the provisional part is reused as is.
    needs_tomorrow: only reuse it if tomorrow is there in full (prices, load forecasts): otherwise
    ask again, as it may just have been published.
    chunk_days: downloads in chunks, saved one by one (can resume).
    """
    now = pd.Timestamp.now() if now is None else now
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    path, meta_path = cache_dir / f"{key}.parquet", cache_dir / f"{key}.json"

    store, meta = None, None
    if path.exists() and meta_path.exists():
        store = pd.read_parquet(path)
        meta = {k: pd.Timestamp(v) for k, v in json.loads(meta_path.read_text()).items()}

    # Missing ranges. They always touch the stored data, which stays without gaps.
    todo = []
    if store is None:
        todo.append((s, e))
    else:
        if s < meta["start"]:
            todo.append((s, meta["start"] - DAY))
        fresh = e <= meta["end"] and now - meta["written"] < ttl
        if needs_tomorrow and not store.empty:
            needed = min(e, now.normalize() + DAY) + pd.Timedelta(hours=23)
            fresh = fresh and store["time"].max() >= needed
        if e > meta["settled"] and not fresh:
            todo.append((meta["settled"] + DAY, e))

    skip = None
    for lo, hi, is_head in _chunks(todo, meta, chunk_days):
        if skip == is_head:
            continue
        new = fetch(f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}")
        if new is None or new.empty:
            # Nothing received: nothing is settled. If data is stored, do not go further on this
            # side, so as not to leave a gap.
            skip = is_head if store is not None else None
            continue
        # Final = old enough AND actually received in full (up to 23:00).
        last = new["time"].max()
        last_full = last.normalize() if last.hour == 23 else last.normalize() - DAY
        settled = min(hi, now.normalize() - settle_days * DAY, last_full)
        store = new if store is None else pd.concat([store, new], ignore_index=True)
        store = (store.drop_duplicates("time", keep="last")
                 .sort_values("time").reset_index(drop=True))
        if meta is None:
            meta = {"start": lo, "settled": max(settled, lo - DAY), "end": hi}
        elif is_head:
            meta["start"] = lo
        else:
            meta["settled"] = max(meta["settled"], settled)
            meta["end"] = max(meta["end"], hi)
        meta["written"] = now
        cache_dir.mkdir(parents=True, exist_ok=True)
        store.to_parquet(path, index=False)
        meta_path.write_text(json.dumps({k: v.isoformat() for k, v in meta.items()}))

    if store is None:
        return pd.DataFrame({"time": pd.Series(dtype="datetime64[ns]")})
    keep = (store["time"] >= s) & (store["time"] < e + DAY)
    return store.loc[keep].reset_index(drop=True)
