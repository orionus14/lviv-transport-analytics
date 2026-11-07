#!/usr/bin/env python3
"""Перевірка зібраних даних: скільки машин живих, чи свіжі дані, як часто оновлюються.

Потік віддає не лише машини, що їдуть зараз, а й останні відомі позиції давно
«мовчазних» машин. Тому тут вони ділиться на живих (мітка свіжа) і застарілих.

Запуск:
    python scripts/audit_feed.py --data data
    python scripts/audit_feed.py --data data --date 2026-11-08
    python scripts/audit_feed.py --data data --live-seconds 90
"""
from __future__ import annotations

import argparse
import gzip
import statistics
from datetime import datetime, timezone
from pathlib import Path

from google.transit import gtfs_realtime_pb2


def file_time(path: Path) -> datetime:
    """Час отримання знімка беремо з імені файлу (UTC)."""
    stamp = path.name.split(".")[0]
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def load(path: Path):
    msg = gtfs_realtime_pb2.FeedMessage()
    with gzip.open(path, "rb") as fh:
        msg.ParseFromString(fh.read())
    return msg


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "н/д"


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def spread(values: list[float]) -> str:
    """Мінімум / медіана / максимум одним рядком."""
    if not values:
        return "н/д"
    return (f"мін {min(values):.0f}, медіана {statistics.median(values):.0f}, "
            f"макс {max(values):.0f}")


def quantiles_line(values: list[float]) -> str:
    if not values:
        return "н/д"
    return (f"50% {quantile(values, .5):.0f}, 90% {quantile(values, .9):.0f}, "
            f"99% {quantile(values, .99):.0f}, макс {max(values):.0f}")


def main() -> int:
    p = argparse.ArgumentParser(description="Перевірка зібраних позицій транспорту")
    p.add_argument("--data", default="data", help="папка з даними")
    p.add_argument("--feed", default="vehicle_position")
    p.add_argument("--date", help="дата YYYY-MM-DD (за замовчуванням остання)")
    p.add_argument("--live-seconds", type=float, default=60,
                   help="машина вважається живою, якщо її мітка не старша за стільки секунд")
    args = p.parse_args()

    base = Path(args.data) / "raw" / args.feed
    days = sorted(d.name for d in base.glob("*") if d.is_dir()) if base.exists() else []
    if not days:
        print(f"У {base} немає даних. Спочатку запустіть колектор.")
        return 1
    day = args.date or days[-1]
    files = sorted((base / day).glob("*.pb.gz"))
    if not files:
        print(f"Немає файлів за {day}. Доступні дати: {', '.join(days)}")
        return 1

    entries_per_snapshot, live_per_snapshot = [], []
    header_lag, ages = [], []
    gaps, update_deltas = [], []
    live_total = live_trip = stale_total = stale_trip = no_ts = 0
    compared = ts_changed = compared_live = moved_live = 0
    unique_obs: set[tuple[str, int]] = set()
    last_ts: dict[str, int] = {}
    prev_time, prev = None, {}

    for path in files:
        fetched = file_time(path)
        f_ts = fetched.timestamp()
        msg = load(path)
        cur = {}
        entries = live = 0
        for ent in msg.entity:
            if not ent.HasField("vehicle"):
                continue
            v = ent.vehicle
            vid = v.vehicle.id or ent.id
            entries += 1
            xy = (round(v.position.latitude, 6), round(v.position.longitude, 6))
            has_trip = bool(v.trip.trip_id)
            is_live = False
            if v.timestamp:
                age = f_ts - v.timestamp
                ages.append(age)
                is_live = age <= args.live_seconds
                unique_obs.add((vid, v.timestamp))
                old = last_ts.get(vid)
                if old is not None and v.timestamp > old:
                    delta = v.timestamp - old
                    if delta <= 300:  # довші проміжки це прогалини між запусками
                        update_deltas.append(delta)
                last_ts[vid] = max(v.timestamp, old or 0)
            else:
                no_ts += 1
            if is_live:
                live += 1
                live_total += 1
                live_trip += has_trip
            else:
                stale_total += 1
                stale_trip += has_trip
            cur[vid] = (xy, v.timestamp, is_live)
        entries_per_snapshot.append(entries)
        live_per_snapshot.append(live)
        if msg.header.timestamp:
            header_lag.append(f_ts - msg.header.timestamp)
        if prev_time is not None:
            gaps.append((fetched - prev_time).total_seconds())
            for vid, (xy, ts, is_live) in cur.items():
                if vid in prev:
                    compared += 1
                    ts_changed += ts != prev[vid][1]
                    if is_live:
                        compared_live += 1
                        moved_live += xy != prev[vid][0]
        prev_time, prev = fetched, cur

    first, last = file_time(files[0]), file_time(files[-1])
    # Час, коли колектор справді працював: проміжки довші за 60 с (зупинки, перезапуски) не рахуємо
    covered_s = sum(g for g in gaps if g <= 60) + (statistics.median(gaps) if gaps else 0)
    span_h = max(covered_s / 3600, 1e-9)

    print(f"Потік: {args.feed}, дата: {day} (UTC)")
    print(f"Знімків: {len(files)}  (від {first:%H:%M:%S} до {last:%H:%M:%S} UTC)")
    print(f"Пауза між знімками, с: {spread(gaps)}")
    print()
    print(f"Записів у знімку (усі): {spread(entries_per_snapshot)}")
    print(f"Живих машин у знімку (мітка не старша за {args.live_seconds:.0f} с): "
          f"{spread(live_per_snapshot)}")
    print(f"Застарілих записів: {pct(stale_total, live_total + stale_total)}"
          f"  (без мітки взагалі: {no_ts})")
    print()
    print(f"trip_id серед живих: {pct(live_trip, live_total)}")
    print(f"trip_id серед застарілих: {pct(stale_trip, stale_total)}")
    print()
    print(f"Вік мітки потоку, с: {spread(header_lag)}")
    print(f"Вік мітки машини, с: {quantiles_line(ages)}")
    print(f"Орієнтовна пауза між оновленнями однієї машини, с: "
          f"{quantiles_line(update_deltas)}")
    print(f"Машини з новою міткою між знімками: {pct(ts_changed, compared)}")
    print(f"Живі машини, що змінили позицію між знімками: "
          f"{pct(moved_live, compared_live)}")
    print()
    print(f"Колектор працював (без прогалин): {covered_s / 60:.1f} хв")
    print(f"Унікальних спостережень (машина + мітка): {len(unique_obs)}"
          f"  (~{len(unique_obs) / span_h:,.0f} на годину роботи)")
    print("Увага: trip_id тут лише перевірено на наявність, а не на правильність.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())