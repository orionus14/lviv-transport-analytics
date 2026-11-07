#!/usr/bin/env python3
"""Готує файли для QGIS: лінії маршруту + точки, що не лягли на лінію.

Щоб зрозуміти, чому позиції далеко від маршруту, їх треба побачити на карті.
Для кожного вибраного маршруту скрипт створює data/qa/route_<id>.geojson, де є:
  kind = "shape"  лінії маршруту з розкладу;
  kind = "far"    позиції, далі за --max-dist від лінії (вибірка до --limit);
  kind = "ok"     невелика вибірка вдалих позицій для порівняння.

Запуск:
    python scripts/export_qa_geojson.py --data data
    python scripts/export_qa_geojson.py --data data --route А22 --route А15

Як відкрити: QGIS -> перетягніть .geojson у вікно програми; для підкладки в панелі
Browser: XYZ Tiles -> OpenStreetMap. Розфарбуйте шар за полем "kind".
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd


def latest_static(data: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    index = data / "static" / "index.json"
    if not index.exists():
        return None
    versions = json.loads(index.read_text(encoding="utf-8"))["versions"]
    return data / "static" / versions[-1]["file"] if versions else None


def read_csv(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with z.open(name) as fh:
        return pd.read_csv(fh, dtype=str, encoding="utf-8-sig")


def num(v, digits: int = 1):
    return None if pd.isna(v) else round(float(v), digits)


def main() -> int:
    p = argparse.ArgumentParser(description="Файли для QGIS: проблемні позиції")
    p.add_argument("--data", default="data")
    p.add_argument("--static")
    p.add_argument("--date", help="YYYY-MM-DD (за замовчуванням остання)")
    p.add_argument("--route", action="append",
                   help="коротка назва маршруту (наприклад А22), можна кілька разів; "
                        "без цього беруться 5 найгірших")
    p.add_argument("--max-dist", type=float, default=50)
    p.add_argument("--limit", type=int, default=2000, help="макс. «далеких» точок на маршрут")
    args = p.parse_args()
    data = Path(args.data)

    static = latest_static(data, args.static)
    mdir = data / "parquet" / "matched"
    files = sorted(mdir.glob("*.parquet")) if mdir.exists() else []
    if args.date:
        files = [f for f in files if f.stem == args.date]
    if not static or not static.exists() or not files:
        print("Потрібні розклад і результат match_to_shapes.py. Спочатку запустіть його.")
        return 1

    df = pd.read_parquet(files[-1])
    df = df[df["shape_id"].notna()].copy()
    df["ok"] = df["shape_dist_m"] <= args.max_dist

    with zipfile.ZipFile(static) as z:
        shapes = read_csv(z, "shapes.txt")
        trips = read_csv(z, "trips.txt")
        routes = read_csv(z, "routes.txt")
    for col in ("shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"):
        shapes[col] = pd.to_numeric(shapes[col])
    shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"])
    coords = {sid: g[["shape_pt_lon", "shape_pt_lat"]].values.tolist()
              for sid, g in shapes.groupby("shape_id", sort=False)}
    route_shapes = trips[["route_id", "shape_id"]].dropna().drop_duplicates()
    names = dict(zip(routes["route_id"], routes["route_short_name"]))

    if args.route:
        wanted = [rid for rid, nm in names.items() if nm in set(args.route)]
        missing = set(args.route) - {names[r] for r in wanted}
        if missing:
            print("Не знайдено маршрути:", ", ".join(sorted(missing)))
    else:
        by_route = df.groupby("route_used")["ok"].agg(["size", "mean"])
        wanted = list(by_route[by_route["size"] >= 50].sort_values("mean").head(5).index)
    if not wanted:
        print("Немає маршрутів для експорту.")
        return 1

    out_dir = data / "qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    df["ts"] = df["vehicle_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    for rid in wanted:
        feats = []
        for sid in route_shapes.loc[route_shapes["route_id"] == rid, "shape_id"]:
            if sid in coords:
                feats.append({"type": "Feature",
                              "geometry": {"type": "LineString", "coordinates": coords[sid]},
                              "properties": {"kind": "shape", "shape_id": sid,
                                             "route": names.get(rid, rid)}})
        sub = df[df["route_used"] == rid]
        far = sub[~sub["ok"]]
        far = far.sample(min(len(far), args.limit), random_state=1)
        good = sub[sub["ok"]]
        good = good.sample(min(len(good), 300), random_state=1)
        for kind, part in (("far", far), ("ok", good)):
            for r in part.itertuples():
                feats.append({"type": "Feature",
                              "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
                              "properties": {"kind": kind, "vehicle_id": r.vehicle_id,
                                             "ts": r.ts, "dist_m": num(r.shape_dist_m),
                                             "heading_diff": num(r.heading_diff_deg, 0),
                                             "speed_mps": num(r.speed_mps),
                                             "trip_known": bool(r.trip_known)}})
        path = out_dir / f"route_{rid}.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                   ensure_ascii=False), encoding="utf-8")
        print(f"{names.get(rid, rid)}: усього {len(sub)} записів, не лягли на лінію "
              f"{len(sub) - int(sub['ok'].sum())}; у файлі {len(far)} «far» + "
              f"{len(good)} «ok» точок -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())