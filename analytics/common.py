"""Спільні засоби модулів аналізу мережі: читання розкладу GTFS, проєкції, збереження таблиць.

Модулі каталогу analytics працюють із даними конвеєра (розклад, зупинки на лініях, таблиця
відрізків) і записують результати в <data>/parquet/analytics. Тут зібрано те, що потрібне
кільком модулям: підключення функцій конвеєра, читання потрібних таблиць GTFS, переведення
часу формату HH:MM:SS у секунди та атомарний запис Parquet.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("processing", "modeling"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from match_to_shapes import TRANSFORMER, latest_static, load_static  # noqa: E402,F401

TO_WGS = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)

ROUTE_TYPE_NAMES = {0: "трамвай", 1: "метро", 2: "залізниця", 3: "автобус", 11: "тролейбус"}
SERVICE_DAY_COLUMN = "wednesday"     # середа береться як типовий будній день розкладу


def out_dir(data: Path) -> Path:
    path = data / "parquet" / "analytics"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def to_seconds(series: pd.Series) -> pd.Series:
    """Час HH:MM:SS (години можуть перевищувати 23) у секунди; некоректні значення дають NaN."""
    parts = series.astype("string").str.strip().str.split(":", expand=True)
    if parts.shape[1] < 3:
        return pd.Series(float("nan"), index=series.index)
    h, m, s = (pd.to_numeric(parts[i], errors="coerce") for i in range(3))
    return (h * 3600 + m * 60 + s).astype(float)


def read_tables(path: Path) -> dict:
    """Читає з ZIP розкладу таблиці маршрутів, рейсів, зупинок, часів проходження та календаря."""
    with zipfile.ZipFile(path) as z:
        def read(name, **kw):
            if name not in z.namelist():
                return None
            with z.open(name) as fh:
                return pd.read_csv(fh, dtype=str, encoding="utf-8-sig", **kw)

        tables = {"routes": read("routes.txt"), "trips": read("trips.txt"),
                  "stops": read("stops.txt"), "calendar": read("calendar.txt")}
        st = read("stop_times.txt", usecols=lambda c: c in
                  ("trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"))
    missing = [k for k in ("routes", "trips", "stops") if tables[k] is None]
    if missing or st is None:
        raise SystemExit("У розкладі бракує файлів: " + ", ".join(missing + ([] if st is not None else ["stop_times"])))
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    dep = st["departure_time"] if "departure_time" in st else st["arrival_time"]
    arr = st["arrival_time"] if "arrival_time" in st else st["departure_time"]
    st["arrival_s"] = to_seconds(arr).fillna(to_seconds(dep))
    st["departure_s"] = to_seconds(dep).fillna(st["arrival_s"])
    tables["stop_times"] = st
    return tables


def weekday_services(calendar: pd.DataFrame | None):
    """Множина service_id, що діють у типовий будній день; None, якщо календаря немає."""
    if calendar is None or SERVICE_DAY_COLUMN not in calendar:
        return None
    return set(calendar.loc[calendar[SERVICE_DAY_COLUMN].astype(str).str.strip() == "1", "service_id"])


def fmt_clock(seconds: float) -> str | None:
    if seconds is None or pd.isna(seconds):
        return None
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}"