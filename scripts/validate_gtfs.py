#!/usr/bin/env python3
"""Перевірка якості розкладу GTFS (Static) перед обробкою даних.

Перевіряється остання версія розкладу з <data>/static (або файл --static):
  - обов'язкові файли й колонки (routes, trips, stops, stop_times, shapes, calendar);
  - унікальність ідентифікаторів маршрутів, рейсів і зупинок;
  - цілісність посилань: рейс -> маршрут, лінія, календар; час проходження -> рейс, зупинка;
  - координати зупинок: коректні діапазони, потрапляння в околиці Львова;
  - час проходження: формат, відправлення не раніше прибуття, неспадний порядок у рейсі,
    унікальні й зростаючі stop_sequence, рейси без зупинок або з однією зупинкою;
  - правдоподібність швидкості між сусідніми зупинками рейсу (понад --max-kmh);
  - лінії: щонайменше дві точки, зростаюча послідовність точок, невикористані лінії;
  - «осиротілі» об'єкти: маршрути без рейсів, зупинки без проходів;
  - календар: чи діє розклад у поточну дату.

Кожна знахідка має рівень: ПОМИЛКА (дані непридатні для обробки), УВАГА (варто знати), ІНФО.
Код виходу 1 лише з ключем --gate і за наявності помилок. Звіт зберігається в
<data>/parquet/static/gtfs_validation.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "processing"))
from match_to_shapes import latest_static  # noqa: E402

REQUIRED = {
    "routes.txt": ["route_id"],
    "trips.txt": ["trip_id", "route_id", "service_id"],
    "stops.txt": ["stop_id", "stop_lat", "stop_lon"],
    "stop_times.txt": ["trip_id", "stop_id", "stop_sequence"],
    "shapes.txt": ["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
}
LVIV_BBOX = (49.3, 50.2, 23.5, 24.6)      # широка околиця Львова: приміські маршрути дозволені
ERR, WARN, INFO = "ПОМИЛКА", "УВАГА", "ІНФО"


class Report:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, level: str, code: str, text: str, count: int = 0, total: int = 0, examples=None) -> None:
        self.items.append({"level": level, "code": code, "text": text, "count": int(count),
                           "total": int(total), "examples": [str(x) for x in (list(examples) if examples is not None else [])][:3]})

    def by_level(self, level: str) -> list[dict]:
        return [i for i in self.items if i["level"] == level]


def share_level(count: int, total: int, error_share: float) -> str:
    """УВАГА для поодиноких випадків, ПОМИЛКА, коли частка проблемних записів перевищує поріг."""
    return ERR if total and count / total > error_share else WARN


def time_seconds(s: pd.Series) -> pd.Series:
    parts = s.astype("string").str.strip().str.split(":", expand=True)
    if parts.shape[1] < 3:
        return pd.Series(np.nan, index=s.index)
    h, m, sec = (pd.to_numeric(parts[i], errors="coerce") for i in range(3))
    return (h * 3600 + m * 60 + sec).astype(float)


def haversine_m(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742000 * np.arcsin(np.sqrt(a))


def read(z: zipfile.ZipFile, name: str, **kw) -> pd.DataFrame | None:
    if name not in z.namelist():
        return None
    with z.open(name) as fh:
        return pd.read_csv(fh, dtype=str, encoding="utf-8-sig", **kw)


def validate(path: Path, max_kmh: float, today: datetime) -> Report:
    r = Report()
    with zipfile.ZipFile(path) as z:
        tables = {n: read(z, n) for n in list(REQUIRED) + ["calendar.txt", "calendar_dates.txt", "agency.txt"]}
    bad_files = False
    for name, cols in REQUIRED.items():
        df = tables[name]
        if df is None:
            r.add(ERR, "файл", f"немає файлу {name}")
            bad_files = True
            continue
        missing = [c for c in cols if c not in df.columns]
        if missing:
            r.add(ERR, "колонки", f"у {name} немає колонок: {', '.join(missing)}")
            bad_files = True
        r.add(INFO, "рядків", f"{name}: {len(df)} рядків", len(df))
    if tables["calendar.txt"] is None and tables["calendar_dates.txt"] is None:
        r.add(ERR, "файл", "немає ні calendar.txt, ні calendar_dates.txt")
        bad_files = True
    if bad_files:
        return r

    routes, trips, stops = tables["routes.txt"], tables["trips.txt"], tables["stops.txt"]
    st, shapes = tables["stop_times.txt"], tables["shapes.txt"]
    cal, cald = tables["calendar.txt"], tables["calendar_dates.txt"]

    # унікальність
    for name, df, col in (("маршрутів", routes, "route_id"), ("рейсів", trips, "trip_id"), ("зупинок", stops, "stop_id")):
        dup = df[df[col].duplicated(keep=False)][col]
        if len(dup):
            r.add(ERR, "дублі", f"повторювані ідентифікатори {name}: {col}", dup.nunique(), df[col].nunique(), dup.unique())

    # посилання
    def refs(code, child, col, parent_ids, text):
        bad = child[~child[col].isin(parent_ids)]
        if len(bad):
            r.add(share_level(len(bad), len(child), 0.01), code, text, len(bad), len(child), bad[col].unique())

    refs("посилання", trips, "route_id", set(routes["route_id"]), "рейси з маршрутом, якого немає в routes.txt")
    refs("посилання", trips.dropna(subset=["shape_id"]) if "shape_id" in trips else trips.iloc[0:0], "shape_id",
         set(shapes["shape_id"]), "рейси з лінією, якої немає в shapes.txt")
    services = set()
    if cal is not None:
        services |= set(cal["service_id"])
    if cald is not None:
        services |= set(cald["service_id"])
    refs("посилання", trips, "service_id", services, "рейси з service_id, якого немає в календарі")
    refs("посилання", st, "trip_id", set(trips["trip_id"]), "проходження з рейсом, якого немає в trips.txt")
    refs("посилання", st, "stop_id", set(stops["stop_id"]), "проходження зі зупинкою, якої немає в stops.txt")
    if "shape_id" in trips and trips["shape_id"].isna().any():
        n = int(trips["shape_id"].isna().sum())
        r.add(share_level(n, len(trips), 0.2), "лінії", "рейси без shape_id", n, len(trips))

    # координати зупинок
    lat = pd.to_numeric(stops["stop_lat"], errors="coerce")
    lon = pd.to_numeric(stops["stop_lon"], errors="coerce")
    invalid = lat.isna() | lon.isna() | lat.abs().gt(90) | lon.abs().gt(180) | ((lat == 0) & (lon == 0))
    if invalid.any():
        r.add(ERR, "координати", "зупинки з некоректними або нульовими координатами", int(invalid.sum()), len(stops),
              stops.loc[invalid, "stop_id"])
    far = ~invalid & ~(lat.between(LVIV_BBOX[0], LVIV_BBOX[1]) & lon.between(LVIV_BBOX[2], LVIV_BBOX[3]))
    if far.any():
        r.add(WARN, "координати", "зупинки поза околицями Львова", int(far.sum()), len(stops), stops.loc[far, "stop_id"])

    # час проходження
    st = st.copy()
    st["seq"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    has_arr, has_dep = "arrival_time" in st, "departure_time" in st
    if not (has_arr or has_dep):
        r.add(ERR, "час", "у stop_times.txt немає ні arrival_time, ні departure_time")
        return r
    arr = time_seconds(st["arrival_time"]) if has_arr else pd.Series(np.nan, index=st.index)
    dep = time_seconds(st["departure_time"]) if has_dep else pd.Series(np.nan, index=st.index)
    raw_arr = st["arrival_time"] if has_arr else pd.Series(pd.NA, index=st.index)
    raw_dep = st["departure_time"] if has_dep else pd.Series(pd.NA, index=st.index)
    unparsed = (raw_arr.notna() & arr.isna()) | (raw_dep.notna() & dep.isna())
    if unparsed.any():
        r.add(ERR, "час", "час проходження у некоректному форматі (очікується HH:MM:SS)", int(unparsed.sum()), len(st),
              st.loc[unparsed, "trip_id"])
    empty = arr.isna() & dep.isna()
    if empty.any():
        r.add(share_level(int(empty.sum()), len(st), 0.5), "час", "проходження без жодного часу", int(empty.sum()), len(st))
    st["arr"], st["dep"] = arr.fillna(dep), dep.fillna(arr)
    wrong = st["dep"] < st["arr"]
    if wrong.any():
        r.add(WARN, "час", "відправлення раніше за прибуття", int(wrong.sum()), len(st), st.loc[wrong, "trip_id"].unique())
    st = st.sort_values(["trip_id", "seq"])
    g = st.groupby("trip_id", sort=False)
    dup_seq = st.duplicated(["trip_id", "seq"], keep=False) | st["seq"].isna()
    if dup_seq.any():
        r.add(ERR, "послідовність", "повторювані або порожні stop_sequence у рейсі", int(dup_seq.sum()), len(st),
              st.loc[dup_seq, "trip_id"].unique())
    back = (st["arr"] < g["dep"].shift()) & st["arr"].notna()
    if back.any():
        r.add(share_level(int(back.sum()), len(st), 0.01), "час", "час проходження зменшується вздовж рейсу",
              int(back.sum()), len(st), st.loc[back, "trip_id"].unique())
    sizes = g.size()
    short = sizes[sizes < 2]
    if len(short):
        r.add(WARN, "рейси", "рейси з однією зупинкою", len(short), len(sizes), short.index)
    no_stops = set(trips["trip_id"]) - set(sizes.index)
    if no_stops:
        r.add(share_level(len(no_stops), len(trips), 0.05), "рейси", "рейси без жодного проходження", len(no_stops),
              len(trips), sorted(no_stops))

    # швидкість між сусідніми зупинками
    coords = pd.DataFrame({"stop_id": stops["stop_id"], "lat": lat, "lon": lon}).drop_duplicates("stop_id").set_index("stop_id")
    pos = st[["trip_id", "stop_id"]].join(coords, on="stop_id")
    same = pos["trip_id"].eq(pos["trip_id"].shift())
    dist = haversine_m(pos["lat"].shift(), pos["lon"].shift(), pos["lat"], pos["lon"]).where(same)
    dt = (st["arr"] - st["dep"].shift()).where(same)
    fast = (dt > 0) & (dist / dt * 3.6 > max_kmh)
    instant = (dt <= 0) & (dist > 300)
    pairs = int(same.sum())
    if fast.any():
        r.add(share_level(int(fast.sum()), pairs, 0.01), "швидкість", f"між сусідніми зупинками швидкість понад {max_kmh:g} км/год",
              int(fast.sum()), pairs, st.loc[fast, "trip_id"].unique())
    if instant.any():
        r.add(share_level(int(instant.sum()), pairs, 0.01), "швидкість", "між зупинками понад 300 м, а часу не минуло",
              int(instant.sum()), pairs, st.loc[instant, "trip_id"].unique())

    # лінії
    sh = shapes.copy()
    sh["seq"] = pd.to_numeric(sh["shape_pt_sequence"], errors="coerce")
    pts = sh.groupby("shape_id").size()
    if (pts < 2).any():
        r.add(ERR, "лінії", "лінії з менш ніж двома точками", int((pts < 2).sum()), len(pts), pts[pts < 2].index)
    sh = sh.sort_values(["shape_id", "seq"])
    nonmono = sh.groupby("shape_id")["seq"].apply(lambda s: not s.is_monotonic_increasing or s.duplicated().any())
    if nonmono.any():
        r.add(WARN, "лінії", "лінії з незростаючою послідовністю точок", int(nonmono.sum()), len(pts), nonmono[nonmono].index)
    if "shape_id" in trips:
        unused = set(shapes["shape_id"]) - set(trips["shape_id"].dropna())
        if unused:
            r.add(INFO, "лінії", "лінії, які не використовує жоден рейс", len(unused), len(pts), sorted(unused))

    # осиротілі об'єкти
    no_trips = set(routes["route_id"]) - set(trips["route_id"])
    if no_trips:
        r.add(WARN, "маршрути", "маршрути без жодного рейсу", len(no_trips), len(routes), sorted(no_trips))
    unserved = set(stops["stop_id"]) - set(st["stop_id"])
    if unserved:
        r.add(INFO, "зупинки", "зупинки без жодного проходження", len(unserved), len(stops), sorted(unserved))

    # календар
    ymd = int(today.strftime("%Y%m%d"))
    if cal is not None and {"start_date", "end_date"} <= set(cal.columns):
        s = pd.to_numeric(cal["start_date"], errors="coerce")
        e = pd.to_numeric(cal["end_date"], errors="coerce")
        valid = int(((s <= ymd) & (e >= ymd)).sum())
        if valid == 0:
            r.add(WARN, "календар", f"жоден service_id не діє на {today:%Y-%m-%d}: розклад прострочений або ще не діє",
                  0, len(cal))
        else:
            r.add(INFO, "календар", f"service_id, що діють на {today:%Y-%m-%d}: {valid} із {len(cal)}", valid, len(cal))
        ends = e.max()
        if pd.notna(ends):
            r.add(INFO, "календар", f"розклад діє до {int(ends)}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description="Перевірка якості розкладу GTFS")
    ap.add_argument("--data", default="data")
    ap.add_argument("--static", help="ZIP розкладу (за замовчуванням остання версія в --data)")
    ap.add_argument("--max-kmh", type=float, default=100.0)
    ap.add_argument("--gate", action="store_true", help="повернути код 1, якщо є помилки")
    args = ap.parse_args()
    path = Path(args.static) if args.static else latest_static(Path(args.data), None)
    if not path or not path.exists():
        print("Немає розкладу (GTFS). Спочатку: python collector/static_loader.py --out " + args.data)
        return 1
    rep = validate(path, args.max_kmh, datetime.now())
    print(f"Розклад: {path.name}")
    for level in (ERR, WARN, INFO):
        items = rep.by_level(level)
        if not items:
            continue
        print(f"\n{level} ({len(items)}):")
        for i in items:
            part = f" — {i['count']} із {i['total']}" if i["total"] and level != INFO else ""
            ex = f"  (напр. {', '.join(i['examples'])})" if i["examples"] else ""
            print(f"   [{i['code']}] {i['text']}{part}{ex}")
    errors, warns = len(rep.by_level(ERR)), len(rep.by_level(WARN))
    verdict = "придатний" if not errors else "містить помилки"
    print(f"\nПідсумок: розклад {verdict}; помилок {errors}, застережень {warns}.")
    out = Path(args.data) / "parquet" / "static"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gtfs_validation.json").write_text(json.dumps(
        {"file": path.name, "checked_at": datetime.now().isoformat(timespec="seconds"), "errors": errors,
         "warnings": warns, "items": rep.items}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if (args.gate and errors) else 0


if __name__ == "__main__":
    raise SystemExit(main())