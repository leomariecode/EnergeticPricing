"""Cache parquet incrémental pour les séries temporelles téléchargées.

Un fichier par série, qui s'allonge au fil des téléchargements, et un .json qui
retient ce qui est *définitif*. Les derniers jours (prix pas encore publiés,
prévisions météo) restent provisoires et sont re-téléchargés à l'appel suivant :
un fichier partiel n'est jamais pris pour un fichier complet.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

DAY = pd.Timedelta(days=1)


def to_paris_naive(df: pd.DataFrame) -> pd.DataFrame:
    # 'time' avec fuseau -> heure locale de Paris sans fuseau, UNE ligne par heure
    # locale. Au passage à l'heure d'hiver, 02:00 existe deux fois : on moyenne.
    out = df.copy()
    out["time"] = pd.DatetimeIndex(out["time"]).tz_convert("Europe/Paris").tz_localize(None)
    out["time"] = out["time"].astype("datetime64[ns]")
    return out.groupby("time", as_index=False).mean()


def _chunks(todo, meta, chunk_days):
    # Découpe chaque plage en s'éloignant toujours du stock : à rebours pour la partie
    # antérieure, dans l'ordre pour la suite.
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
) -> pd.DataFrame:
    """Renvoie la série sur [start, end] (jours inclus), en ne téléchargeant que le manquant.

    fetch(start, end) -> DataFrame avec 'time' (Paris, sans fuseau) ; peut être vide.
    settle_days : âge (jours) à partir duquel une donnée est considérée définitive.
    ttl : durée pendant laquelle la partie provisoire est réutilisée telle quelle.
    chunk_days : télécharge par tranches, enregistrées une à une (reprise possible).
    """
    now = pd.Timestamp.now() if now is None else now
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    path, meta_path = cache_dir / f"{key}.parquet", cache_dir / f"{key}.json"

    store, meta = None, None
    if path.exists() and meta_path.exists():
        store = pd.read_parquet(path)
        meta = {k: pd.Timestamp(v) for k, v in json.loads(meta_path.read_text()).items()}

    # Plages manquantes. Elles touchent toujours le stock, qui reste sans trou.
    todo = []
    if store is None:
        todo.append((s, e))
    else:
        if s < meta["start"]:
            todo.append((s, meta["start"] - DAY))
        fresh = e <= meta["end"] and now - meta["written"] < ttl
        if e > meta["settled"] and not fresh:
            todo.append((meta["settled"] + DAY, e))

    skip = None
    for lo, hi, is_head in _chunks(todo, meta, chunk_days):
        if skip == is_head:
            continue
        new = fetch(f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}")
        if new is None or new.empty:
            # Rien reçu : rien n'est acquis. Si un stock existe, on n'avance pas plus
            # loin de ce côté, pour ne pas y laisser de trou.
            skip = is_head if store is not None else None
            continue
        # Définitif = assez ancien ET réellement reçu en entier (jusqu'à 23 h).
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
