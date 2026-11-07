#!/usr/bin/env python3
"""Перевірка: чи існують trip_id з потоку в розкладі (GTFS Static).

Для кожної ЖИВОЇ машини дивимось, чи її trip_id є в trips.txt, а якщо потік
передає route_id, то чи збігається він із маршрутом цього рейсу в розкладі.
Також рахуємо, скільки маршрутів розкладу взагалі присутні в потоці.

Запуск (спершу завантажте розклад: python collector/static_loader.py --out data):
    python scripts/check_trip_ids.py --data data
    python scripts/check_trip_ids.py --data data --snapshots 60
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from google.transit import gtfs_realtime_pb2

ROUTE_TYPES = {"0": "трамвай", "3": "автобус", "11": "тролейбус"}


def file_time(path: Path) -> datetime:
    stamp = path.name.split(".")[0]
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def read_rows(z: zipfile.ZipFile, name: str) -> list[dict]:
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")))


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "н/д"


def latest_static(data: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    index = data / "static" / "index.json"
    if not index.exists():
        return None
    versions = json.loads(index.read_text(encoding="utf-8"))["versions"]
    return data / "static" / versions[-1]["file"] if versions else None


def main() -> int:
    p = argparse.ArgumentParser(description="Перевірка trip_id проти розкладу")
    p.add_argument("--data", default="data")
    p.add_argument("--static", help="шлях до ZIP розкладу (за замовчуванням остання версія)")
    p.add_argument("--date", help="дата YYYY-MM-DD (за замовчуванням остання)")
    p.add_argument("--snapshots", type=int, default=30,
                   help="скільки останніх знімків перевірити")
    p.add_argument("--live-seconds", type=float, default=60)
    args = p.parse_args()
    data = Path(args.data)

    static = latest_static(data, args.static)
    if not static or not static.exists():
        print("Немає розкладу. Спочатку: python collector/static_loader.py --out data")
        return 1
    base = data / "raw" / "vehicle_position"
    days = sorted(d.name for d in base.glob("*") if d.is_dir()) if base.exists() else []
    if not days:
        print("Немає зібраних позицій. Спочатку запустіть колектор.")
        return 1
    day = args.date or days[-1]
    files = sorted((base / day).glob("*.pb.gz"))[-args.snapshots:]
    if not files:
        print(f"Немає файлів за {day}.")
        return 1

    with zipfile.ZipFile(static) as z:
        trip_rows = read_rows(z, "trips.txt")
        trips = {r["trip_id"]: r["route_id"] for r in trip_rows}
        static_by_route: dict[str, list[str]] = collections.defaultdict(list)
        for r in trip_rows:
            static_by_route[r["route_id"]].append(r["trip_id"])
        routes = {r["route_id"]: r for r in read_rows(z, "routes.txt")}

    checked = found = with_route = route_match = no_trip = 0
    unknown_examples: dict[str, int] = {}
    live_routes: dict[str, set[str]] = collections.defaultdict(set)  # маршрут -> машини
    live_ids: set[str] = set()
    unknown_total = 0
    unknown_ids: set[str] = set()
    veh_known: collections.Counter = collections.Counter()
    veh_unknown: collections.Counter = collections.Counter()
    unknown_by_route: collections.Counter = collections.Counter()
    unknown_route_examples: dict[str, set[str]] = collections.defaultdict(set)

    for path in files:
        f_ts = file_time(path).timestamp()
        msg = gtfs_realtime_pb2.FeedMessage()
        with gzip.open(path, "rb") as fh:
            msg.ParseFromString(fh.read())
        for ent in msg.entity:
            if not ent.HasField("vehicle"):
                continue
            v = ent.vehicle
            if not v.timestamp or f_ts - v.timestamp > args.live_seconds:
                continue  # застарілі записи не перевіряємо
            vid = v.vehicle.id or ent.id
            live_ids.add(vid)
            tid = v.trip.trip_id
            if not tid:
                no_trip += 1
                continue
            checked += 1
            if tid in trips:
                found += 1
                veh_known[vid] += 1
                live_routes[trips[tid]].add(vid)
                if v.trip.route_id:
                    with_route += 1
                    route_match += v.trip.route_id == trips[tid]
            else:
                unknown_examples[tid] = unknown_examples.get(tid, 0) + 1
                unknown_total += 1
                unknown_ids.add(tid)
                veh_unknown[vid] += 1
                rid = v.trip.route_id or "?"
                unknown_by_route[rid] += 1
                if len(unknown_route_examples[rid]) < 3:
                    unknown_route_examples[rid].add(tid)
                if v.trip.route_id:
                    live_routes[v.trip.route_id].add(vid)

    print(f"Розклад: {static.name}")
    print(f"Знімків перевірено: {len(files)} (дата {day}, UTC). "
          f"Різних живих машин: {len(live_ids)}")
    print()
    print(f"Живих записів без trip_id: {no_trip}")
    print(f"Живих записів із trip_id: {checked}")
    print(f"  trip_id знайдено в розкладі: {pct(found, checked)}")
    if with_route:
        print(f"  route_id із потоку збігається з розкладом: {pct(route_match, with_route)}"
              f"  (перевірено {with_route})")
    else:
        print("  потік не передає route_id, збіг маршруту не перевірено")
    if unknown_examples:
        top = sorted(unknown_examples.items(), key=lambda x: -x[1])[:5]
        print("  приклади trip_id, яких немає в розкладі:", ", ".join(t for t, _ in top))
        print("  приклади trip_id з розкладу:", ", ".join(list(trips)[:5]))
    if unknown_total:
        both = sum(1 for v in veh_unknown if v in veh_known)
        print()
        print(f"Невідомі trip_id: записів {unknown_total}, різних рейсів {len(unknown_ids)}, "
              f"машин {len(veh_unknown)}")
        print(f"  машин, у яких ВСІ записи невідомі: {len(veh_unknown) - both}; "
              f"у яких вперемішку з відомими: {both}")
        in_static = sum(n for r, n in unknown_by_route.items() if r in routes)
        print(f"  частка невідомих записів, де route_id із потоку є в розкладі: "
              f"{pct(in_static, unknown_total)}")
        print("  найбільше невідомих за маршрутами:")
        for r, n in unknown_by_route.most_common(8):
            name = (routes[r].get("route_short_name") or r) if r in routes \
                else f"{r} (немає в розкладі)"
            ex = ", ".join(sorted(unknown_route_examples[r]))
            st = ", ".join(static_by_route.get(r, [])[:3]) or "немає"
            print(f"    {name}: {n} записів; з потоку: {ex}; з розкладу: {st}")
    print()
    type_counts = collections.Counter(r.get("route_type", "?") for r in routes.values())
    print("Типи маршрутів у розкладі (route_type: кількість): "
          + ", ".join(f"{ROUTE_TYPES.get(t, t)} ({t}): {n}" for t, n in sorted(type_counts.items())))
    present = {r for r in live_routes if r in routes}
    print(f"Маршрутів у розкладі: {len(routes)}; присутні серед живих машин: "
          f"{len(present)} ({pct(len(present), len(routes))})")
    by_type: dict[str, int] = collections.Counter()
    for rid in present:
        by_type[ROUTE_TYPES.get(routes[rid].get("route_type", ""), "інше")] += len(live_routes[rid])
    if by_type:
        print("Живих машин за видами транспорту (за маршрутом їхнього рейсу): "
              + ", ".join(f"{k} {n}" for k, n in sorted(by_type.items())))
    absent = sorted(set(routes) - present)
    if absent:
        names = [routes[r].get("route_short_name") or r for r in absent]
        print("Маршрути розкладу без жодної живої машини в цих знімках:", ", ".join(names[:20]),
              "…" if len(names) > 20 else "")
    print()
    print("Увага: збіг trip_id з розкладом ще не доводить, що машина справді їде цим рейсом.")
    print("Це перевіряється пізніше за геометрією маршруту (map matching).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())