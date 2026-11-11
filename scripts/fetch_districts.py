#!/usr/bin/env python3
"""Завантаження меж районів Львова з OpenStreetMap (сервіс Nominatim) у GeoJSON.

Для кожного з шести районів виконується пошук з обмеженням рамкою міста; береться полігон першого
знайденого результату. Файл використовують analytics/coverage.py (покриття по районах) і
analytics/districts.py (проблемність районів).

Результат: <out> (за замовчуванням data/districts.geojson), поле name з назвою району.
Дані OpenStreetMap: © OpenStreetMap contributors, ODbL.
Якщо пошук не вдався, межі можна експортувати вручну: на overpass-turbo.eu виконати запит
relation["boundary"="administrative"]["admin_level"="9"]({{bbox}}); out geom; і зберегти як GeoJSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DISTRICTS = ["Галицький", "Залізничний", "Личаківський", "Сихівський", "Франківський", "Шевченківський"]
CITY_BOX = "23.85,50.00,24.20,49.70"          # лівий верх і правий низ (lon,lat), Львів із запасом
URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "lviv-transport-analytics/1.0 (student project)"          # заголовки HTTP мають бути в ASCII


def pick_polygon(results: list[dict]) -> dict | None:
    """Геометрія першого результату, що є полігоном."""
    for r in results:
        geom = r.get("geojson")
        if geom and geom.get("type") in ("Polygon", "MultiPolygon"):
            return geom
    return None


def fetch(name: str, session) -> dict | None:
    params = {"q": f"{name} район, Львів", "format": "jsonv2", "polygon_geojson": 1, "limit": 5,
              "viewbox": CITY_BOX, "bounded": 1, "accept-language": "uk"}
    resp = session.get(URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return pick_polygon(resp.json())


def main() -> int:
    ap = argparse.ArgumentParser(description="Межі районів Львова з OpenStreetMap")
    ap.add_argument("--out", default="data/districts.geojson")
    args = ap.parse_args()
    try:
        import requests
    except ImportError:
        print("Потрібен requests: pip install requests")
        return 1
    session = requests.Session()
    feats, missing = [], []
    for name in DISTRICTS:
        try:
            geom = fetch(name, session)
        except Exception as e:  # noqa: BLE001
            print(f"   {name}: помилка запиту ({e})")
            geom = None
        if geom is None:
            missing.append(name)
        else:
            feats.append({"type": "Feature", "properties": {"name": f"{name} район"}, "geometry": geom})
            print(f"   {name}: полігон знайдено")
        time.sleep(1.2)                                   # правило сервісу: не частіше ніж раз на секунду
    if not feats:
        print("Жодного району не знайдено. Див. інструкцію ручного експорту на початку файлу.")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False), encoding="utf-8")
    print(f"Записано {len(feats)} районів у {out}" + (f"; не знайдено: {', '.join(missing)}" if missing else ""))
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())