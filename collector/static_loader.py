#!/usr/bin/env python3
"""Завантажувач розкладу (GTFS Static).

Розклад оновлюється час від часу. Кожна нова версія зберігається окремим файлом, а журнал
data/static/index.json містить хеш версії, дати чинності та кількість маршрутів, рейсів і
зупинок. Це дозволяє відновити, за яким розкладом їхав транспорт у конкретний день.
Перед збереженням архів перевіряється на коректність і наявність обов'язкових файлів.
Підтримується разове завантаження та періодичне оновлення.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import signal
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

# Джерело: відкриті дані Львівської міської ради, ліцензія CC-BY-4.0.
DEFAULT_URL = "https://track.ua-gis.com/gtfs/lviv/static.zip"
REQUIRED = ("agency.txt", "routes.txt", "trips.txt", "stops.txt", "stop_times.txt")
USER_AGENT = "transport-analytics-research/0.1 (academic project)"

log = logging.getLogger("static_loader")
STOP = False


def _request_stop(signum, frame):
    global STOP
    STOP = True


def read_rows(z: zipfile.ZipFile, name: str) -> list[dict]:
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")))


def describe(z: zipfile.ZipFile) -> dict:
    """Короткий опис версії: кількість маршрутів, рейсів, зупинок і діапазон дат."""
    names = z.namelist()
    info: dict = {
        "routes": len(read_rows(z, "routes.txt")),
        "trips": len(read_rows(z, "trips.txt")),
        "stops": len(read_rows(z, "stops.txt")),
        "has_shapes": "shapes.txt" in names,
    }
    if "feed_info.txt" in names:
        rows = read_rows(z, "feed_info.txt")
        if rows:
            for key in ("feed_start_date", "feed_end_date", "feed_version"):
                if rows[0].get(key):
                    info[key] = rows[0][key]
    if "calendar.txt" in names:
        rows = read_rows(z, "calendar.txt")
        starts = [r["start_date"] for r in rows if r.get("start_date")]
        ends = [r["end_date"] for r in rows if r.get("end_date")]
        if starts and ends:
            info["calendar_start"], info["calendar_end"] = min(starts), max(ends)
    return info


def atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_once(url: str, out_dir: Path, timeout: float) -> str:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    body = resp.content
    if not zipfile.is_zipfile(io.BytesIO(body)):
        raise ValueError("відповідь не є ZIP-архівом")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        missing = [n for n in REQUIRED if n not in z.namelist()]
        if missing:
            raise ValueError(f"в архіві немає файлів: {', '.join(missing)}")
        info = describe(z)

    folder = out_dir / "static"
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.json"
    index = (json.loads(index_path.read_text(encoding="utf-8"))
             if index_path.exists() else {"versions": []})
    digest = hashlib.sha256(body).hexdigest()
    if index["versions"] and index["versions"][-1]["sha256"] == digest:
        return "без змін"

    now = datetime.now(timezone.utc)
    name = f"{now:%Y%m%dT%H%M%SZ}_{digest[:8]}.zip"
    atomic_write(folder / name, body)
    index["versions"].append({
        "file": name,
        "fetched_utc": now.isoformat(timespec="seconds"),
        "sha256": digest,
        "size_bytes": len(body),
        **info,
    })
    atomic_write(index_path, json.dumps(index, ensure_ascii=False, indent=2).encode("utf-8"))
    return (f"збережено нову версію {name}: маршрутів {info['routes']}, "
            f"рейсів {info['trips']}, зупинок {info['stops']}")


def main() -> int:
    p = argparse.ArgumentParser(description="Завантажувач розкладу GTFS Static")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--out", default="data")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--every-hours", type=float,
                   help="повторювати кожні N годин (без цього параметра: один раз)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    out_dir = Path(args.out)

    while True:
        try:
            log.info("Розклад: %s", download_once(args.url, out_dir, args.timeout))
        except Exception as exc:
            log.warning("Не вдалося отримати розклад: %s: %s", type(exc).__name__, exc)
            if not args.every_hours:
                return 1
        if not args.every_hours:
            return 0
        wake = time.monotonic() + args.every_hours * 3600
        while not STOP and time.monotonic() < wake:
            time.sleep(1)
        if STOP:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())