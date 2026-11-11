#!/usr/bin/env python3
"""Щоденна обробка накопичених даних: від сирих знімків до базових прогнозів.

Етапи виконуються послідовно, на першій помилці виконання зупиняється:
  1. (за вибором) оновлення розкладу; перевірка якості розкладу scripts/validate_gtfs.py
     (за наявності помилок обробка зупиняється; --skip-validation вимикає перевірку);
  2. позиції            processing/build_positions.py
  3. зіставлення        processing/match_to_shapes.py
  4. зупинки на лініях  processing/build_shape_stops.py (лише за зміни розкладу)
  5. час проїзду        processing/build_segment_times.py
  6. таблиця ознак      processing/build_dataset.py
  7. базові прогнози    modeling/baselines.py
  8. аналіз мережі      analytics/network_stats.py, coverage.py, speed_analysis.py, bunching.py;
                        додатково (не зупиняють решту): punctuality.py, load_profile.py, districts.py
                        (межа міста береться з <data>/boundary.geojson, райони з <data>/districts.geojson,
                        якщо ці файли є)

Перед обробкою перевіряється, чи колектор живий (data/health.json): якщо останній успішний
знімок старший за 10 хвилин, виводиться попередження. Сам колектор не керується цим файлом.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STALE_MIN = 10


def check_collector(data: Path) -> None:
    path = data / "health.json"
    if not path.exists():
        print("Колектор: файлу health.json немає. Чи запускався колектор?\n")
        return
    try:
        health = json.loads(path.read_text(encoding="utf-8"))
        feed = health["feeds"].get("vehicle_position") or next(iter(health["feeds"].values()))
        last = datetime.fromisoformat(feed["last_success_utc"])
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - last).total_seconds() / 60
    except Exception as exc:  # noqa: BLE001 — це лише інформативна перевірка
        print(f"Колектор: не вдалося прочитати health.json ({exc!r})\n")
        return
    if age > STALE_MIN:
        print(f"УВАГА: останній успішний знімок {age:.0f} хв тому. Схоже, колектор не працює. "
              f"Запустіть: python collector\\rt_collector.py --out data\n")
    else:
        print(f"Колектор живий: останній знімок {age * 60:.0f} с тому.\n")


def static_version(data: Path) -> str | None:
    index = data / "static" / "index.json"
    if not index.exists():
        return None
    versions = json.loads(index.read_text(encoding="utf-8")).get("versions", [])
    return versions[-1]["file"] if versions else None


def run(title: str, cmd: list[str], fatal: bool = True) -> bool:
    print(f"\n=== {title} ===")
    started = time.time()
    code = subprocess.call([sys.executable, *cmd], cwd=ROOT)
    took = time.time() - started
    if code != 0:
        print(f"\nКрок «{title}» завершився з помилкою (код {code})." + (" Зупиняюсь." if fatal else ""))
        return False
    print(f"--- готово за {took:.0f} с ---")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Щоденна обробка даних")
    ap.add_argument("--data", default="data")
    ap.add_argument("--with-static", action="store_true", help="спершу оновити розклад")
    ap.add_argument("--force", action="store_true", help="перебудувати й завершені дні")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-analytics", action="store_true")
    ap.add_argument("--skip-validation", action="store_true", help="не перевіряти якість розкладу GTFS")
    args = ap.parse_args()
    data = ROOT / args.data if not Path(args.data).is_absolute() else Path(args.data)
    d = ["--data", args.data]
    force = ["--force"] if args.force else []

    check_collector(data)
    before = static_version(data)
    if args.with_static and not run("Оновлення розкладу", ["collector/static_loader.py", "--out", args.data]):
        return 1
    after = static_version(data)
    shape_stops = data / "parquet" / "static" / "shape_stops.parquet"
    stops_stale = (not shape_stops.exists()) or (before != after)

    steps = []
    if not args.skip_validation:
        steps.append(("Перевірка розкладу GTFS", ["scripts/validate_gtfs.py", *d, "--gate"]))
    steps += [
        ("Позиції з сирих знімків", ["processing/build_positions.py", *d, *force]),
        ("Зіставлення з маршрутами", ["processing/match_to_shapes.py", *d, *force]),
    ]
    if stops_stale or args.force:
        steps.append(("Зупинки на лініях", ["processing/build_shape_stops.py", *d]))
    steps += [
        ("Час проїзду між зупинками", ["processing/build_segment_times.py", *d, *force]),
        ("Таблиця ознак", ["processing/build_dataset.py", *d]),
    ]
    if not args.skip_baselines:
        steps.append(("Базові прогнози", ["modeling/baselines.py", *d]))

    if not args.skip_analytics:
        coverage = ["analytics/coverage.py", *d]
        for flag, name in (("--boundary", "boundary.geojson"), ("--districts", "districts.geojson")):
            if (data / name).exists():
                coverage += [flag, str(data / name)]
        steps += [
            ("Статистика маршрутів і зупинок", ["analytics/network_stats.py", *d]),
            ("Покриття території", coverage),
            ("Аналіз фактичних швидкостей", ["analytics/speed_analysis.py", *d]),
            ("Скупчення машин і інтервали руху", ["analytics/bunching.py", *d]),
        ]

    # Додаткові кроки: їхня невдача (наприклад, замало днів даних) не зупиняє решту розрахунків.
    optional: list = []
    if not args.skip_analytics:
        optional += [("Пунктуальність відносно розкладу", ["analytics/punctuality.py", *d]),
                     ("Завантаженість за годинами доби", ["analytics/load_profile.py", *d])]
        if (data / "districts.geojson").exists():
            optional.append(("Проблемність районів", ["analytics/districts.py", *d]))

    total = time.time()
    for title, cmd in steps:
        if not run(title, cmd):
            return 1
    for title, cmd in optional:
        if not run(title, cmd, fatal=False):
            print(f"   (крок «{title}» пропущено: див. повідомлення вище; решта результатів збережена)")
    print(f"\nУсе готово за {time.time() - total:.0f} с.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())