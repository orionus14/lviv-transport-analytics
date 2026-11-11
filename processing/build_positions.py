#!/usr/bin/env python3
"""Перетворення сирих знімків (data/raw) на таблицю позицій по днях.

Результат: data/parquet/positions/<дата>.parquet, один рядок = одне унікальне спостереження
(машина + мітка часу машини).

Виконується:
  * видалення дублікатів: однаковий (машина, мітка) з кількох знімків лишається один раз;
  * розрахунок віку запису на момент отримання (age_s) і позначення живих записів (is_live);
  * позначення записів з координатами поза межами Львова (valid_coords = False).
Записи за якістю не видаляються: усі фільтри застосовуються пізніше за колонками-прапорцями,
тому правила можна змінювати без повторного збору даних.
"""
from __future__ import annotations

import argparse
import gzip
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from google.transit import gtfs_realtime_pb2

# Приблизна рамка Львова та околиць: (lat_min, lat_max, lon_min, lon_max).
# Це груба межа для відсіву явного сміття, а не точний кордон міста.
LVIV_BBOX = (49.70, 49.95, 23.85, 24.20)

COLUMNS = [
    "vehicle_id", "vehicle_ts", "fetched_ts", "trip_id", "route_id", "direction_id",
    "start_date", "start_time", "lat", "lon", "bearing", "speed_mps", "stop_id",
    "status",
]
STATUS_NAMES = gtfs_realtime_pb2.VehiclePosition.VehicleStopStatus


def file_time(path: Path) -> int:
    """Час отримання знімка з імені файлу, секунди UTC."""
    stamp = path.name.split(".")[0]
    dt = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def read_snapshot(path: Path):
    msg = gtfs_realtime_pb2.FeedMessage()
    with gzip.open(path, "rb") as fh:
        msg.ParseFromString(fh.read())
    return msg


def build_day(day_dir: Path, live_seconds: float, bbox) -> tuple[pd.DataFrame, dict]:
    rows: list[tuple] = []
    seen: set[tuple[str, int]] = set()
    stats = {"files": 0, "bad_files": 0, "entities": 0, "no_ts": 0}

    for path in sorted(day_dir.glob("*.pb.gz")):
        try:
            msg = read_snapshot(path)
        except Exception:
            stats["bad_files"] += 1
            continue
        stats["files"] += 1
        fetched = file_time(path)
        for ent in msg.entity:
            if not ent.HasField("vehicle"):
                continue
            v = ent.vehicle
            stats["entities"] += 1
            if not v.timestamp:
                stats["no_ts"] += 1
                continue
            vid = v.vehicle.id or ent.id
            key = (vid, v.timestamp)
            if key in seen:
                continue
            seen.add(key)
            pos = v.position
            rows.append((
                vid, v.timestamp, fetched,
                v.trip.trip_id or None,
                v.trip.route_id or None,
                v.trip.direction_id if v.trip.HasField("direction_id") else None,
                v.trip.start_date or None,
                v.trip.start_time or None,
                pos.latitude, pos.longitude,
                pos.bearing if pos.HasField("bearing") else None,
                pos.speed if pos.HasField("speed") else None,
                v.stop_id or None,
                STATUS_NAMES.Name(v.current_status) if v.HasField("current_status") else None,
            ))

    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        return df, stats
    df["age_s"] = df["fetched_ts"] - df["vehicle_ts"]
    df["is_live"] = df["age_s"] <= live_seconds
    lat_min, lat_max, lon_min, lon_max = bbox
    df["valid_coords"] = (df["lat"].between(lat_min, lat_max)
                          & df["lon"].between(lon_min, lon_max))
    df["vehicle_ts"] = pd.to_datetime(df["vehicle_ts"], unit="s", utc=True)
    df["fetched_ts"] = pd.to_datetime(df["fetched_ts"], unit="s", utc=True)
    df["direction_id"] = pd.to_numeric(df["direction_id"]).astype("Int8")
    df["status"] = df["status"].astype("category")
    df = df.sort_values(["vehicle_id", "vehicle_ts"]).reset_index(drop=True)
    return df, stats


def main() -> int:
    p = argparse.ArgumentParser(description="Сирі знімки -> таблиця позицій (Parquet)")
    p.add_argument("--data", default="data")
    p.add_argument("--date", help="лише ця дата YYYY-MM-DD (за замовчуванням усі)")
    p.add_argument("--live-seconds", type=float, default=60,
                   help="запис вважається живим, якщо його вік при отриманні не більший за це")
    p.add_argument("--force", action="store_true", help="перебудувати навіть наявні дні")
    args = p.parse_args()

    data = Path(args.data)
    raw = data / "raw" / "vehicle_position"
    days = sorted(d.name for d in raw.glob("*") if d.is_dir()) if raw.exists() else []
    if args.date:
        days = [d for d in days if d == args.date]
    if not days:
        print("Немає сирих даних для обробки. Спочатку запустіть колектор.")
        return 1

    out_dir = data / "parquet" / "positions"
    out_dir.mkdir(parents=True, exist_ok=True)

    for day in days:
        out = out_dir / f"{day}.parquet"
        # День пропускається, лише якщо результат новіший за останній сирий знімок цього дня:
        # так не губляться знімки, що надійшли після попередньої обробки.
        newest = max((f.stat().st_mtime for f in (raw / day).glob("*") if f.is_file()), default=0.0)
        if out.exists() and out.stat().st_mtime >= newest and not args.force:
            print(f"{day}: вже оброблено ({out.name}), пропускаю (--force щоб перебудувати)")
            continue
        df, st = build_day(raw / day, args.live_seconds, LVIV_BBOX)
        if df.empty:
            print(f"{day}: немає придатних записів (файлів {st['files']}, "
                  f"пошкоджених {st['bad_files']})")
            continue
        tmp = out.with_name(out.name + ".tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out)
        n = len(df)
        print(f"{day}: знімків {st['files']} (пошкоджених {st['bad_files']}), "
              f"записів у знімках {st['entities']}, унікальних {n}")
        print(f"   живих: {100 * df['is_live'].mean():.1f}%, "
              f"координати поза Львовом: {100 * (~df['valid_coords']).mean():.2f}%, "
              f"без мітки часу: {st['no_ts']}, машин: {df['vehicle_id'].nunique()}")
        print(f"   файл: {out}  ({out.stat().st_size / 1e6:.1f} МБ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())