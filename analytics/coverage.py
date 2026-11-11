#!/usr/bin/env python3
"""Транспортне покриття території: буферна модель доступності зупинок.

Навколо кожної обслуговуваної зупинки (з хоча б одним рейсом) будується зона заданого радіуса
(за замовчуванням 300 і 500 м). Рахується, яку частку території вкривають ці зони. Територія
розбивається на квадратні комірки (--cell, за замовчуванням 250 м); для кожної комірки
визначаються відстань до найближчої зупинки, кількість зупинок і маршрутів у межах найменшого
радіуса та клас доступності («≤300», «300–500», «>500»).

Межі території:
  - --boundary: GeoJSON із межею міста (полігони, WGS84). Це бажаний варіант;
  - інакше беруться опукла оболонка зупинок і --hull-buffer метрів навколо неї. Така територія
    охоплює й незабудовані ділянки, тож частка покриття буде лише наближеною.
За --districts (GeoJSON із полігонами районів і полем назви) покриття додатково рахується по
районах. Дані про населення не використовуються, тому комірки без зупинок означають лише
відсутність зупинок, а не обов'язково нестачу транспорту (парки, поля, промзони).

Результат у <data>/parquet/analytics: coverage_grid.parquet, coverage_summary.json,
coverage_layers.json (межа, зони покриття й зупинки для показу на карті),
district_coverage.parquet (якщо задано райони). Потрібен stop_stats.parquet від network_stats.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree
from shapely.geometry import shape

from common import TO_WGS, TRANSFORMER, out_dir, save_parquet


def to_metres(geom):
    """Геометрія з WGS84 у метри (UTM 35N)."""
    return shapely.transform(geom, lambda c: np.column_stack(TRANSFORMER.transform(c[:, 0], c[:, 1])))


def read_geojson_polygons(path: Path, name_keys=("name:uk", "name", "NAME", "Name")):
    """Полігони з GeoJSON у метрах (UTM 35N) разом із назвами."""
    data = json.loads(path.read_text(encoding="utf-8"))
    feats = data["features"] if data.get("type") == "FeatureCollection" else [data]
    out = []
    for i, f in enumerate(feats):
        geom = f.get("geometry") if "geometry" in f else f
        if not geom or geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        props = f.get("properties") or {}
        name = next((props[k] for k in name_keys if props.get(k)), f"район {i + 1}")
        out.append((str(name), to_metres(shape(geom))))
    return out


def build_territory(points, boundary: Path | None, hull_buffer: float):
    if boundary:
        polys = read_geojson_polygons(boundary)
        if not polys:
            raise SystemExit(f"У {boundary} немає полігонів.")
        return shapely.union_all([p for _, p in polys]), "boundary"
    return shapely.convex_hull(shapely.multipoints(points)).buffer(hull_buffer), "hull"


def to_wgs_geojson(geom, tolerance: float = 8.0) -> dict:
    """Геометрія з метрів у GeoJSON (WGS84), спрощена для показу на карті."""
    simple = shapely.simplify(geom, tolerance)
    wgs = shapely.transform(simple, lambda c: np.column_stack(TO_WGS.transform(c[:, 0], c[:, 1])))
    return json.loads(shapely.to_geojson(shapely.set_precision(wgs, 1e-6)))


def build_layers(territory, unions: dict, stops: pd.DataFrame, x, y) -> dict:
    """Шари для карти: межа території, зони покриття за радіусами, зупинки з ознакою «у межах»."""
    inside = shapely.contains_xy(territory, x, y)
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(float(lo), 6), round(float(la), 6)]},
              "properties": {"name": str(n), "routes": int(k), "inside": bool(i)}}
             for lo, la, n, k, i in zip(stops["lon"], stops["lat"], stops["stop_name"].fillna(""), stops["n_routes"], inside)]
    return {"boundary": to_wgs_geojson(territory, 20.0),
            "zones": {str(int(r)): to_wgs_geojson(u) for r, u in unions.items()},
            "stops": {"type": "FeatureCollection", "features": feats}}


def ring_json(cx: float, cy: float, half: float) -> str:
    xs = np.array([cx - half, cx + half, cx + half, cx - half, cx - half])
    ys = np.array([cy - half, cy - half, cy + half, cy + half, cy - half])
    lon, lat = TO_WGS.transform(xs, ys)
    return json.dumps([[round(float(a), 6), round(float(b), 6)] for a, b in zip(lon, lat)])


def class_labels(radii: list[float]) -> list[str]:
    r = [int(x) for x in radii]
    return [f"≤{r[0]}"] + [f"{a}–{b}" for a, b in zip(r[:-1], r[1:])] + [f">{r[-1]}"]


def build_grid(territory, stop_pts, stop_routes, radii, cell: float) -> pd.DataFrame:
    minx, miny, maxx, maxy = territory.bounds
    gx, gy = np.meshgrid(np.arange(minx + cell / 2, maxx, cell), np.arange(miny + cell / 2, maxy, cell))
    gx, gy = gx.ravel(), gy.ravel()
    inside = shapely.contains_xy(territory, gx, gy)
    gx, gy = gx[inside], gy[inside]
    centers = shapely.points(gx, gy)
    tree = STRtree(stop_pts)
    near = np.full(len(centers), np.nan)
    # query_nearest повертає пари (комірка, зупинка) і відстані; комірки без пари лишаються NaN
    idx, dist = tree.query_nearest(centers, return_distance=True, all_matches=False)
    near[idx[0]] = dist

    r0 = min(radii)
    ci, si = tree.query(centers, predicate="dwithin", distance=r0)
    n_stops = np.bincount(ci, minlength=len(centers))
    routes_by_cell: dict[int, set] = {}
    for c, s in zip(ci, si):
        routes_by_cell.setdefault(int(c), set()).update(stop_routes[int(s)])
    n_routes = np.array([len(routes_by_cell.get(i, ())) for i in range(len(centers))])

    labels = class_labels(sorted(radii))
    cls = np.searchsorted(sorted(radii), near, side="left")      # 0: у межах найменшого радіуса
    lon, lat = TO_WGS.transform(gx, gy)
    return pd.DataFrame({
        "cell_id": np.arange(len(gx)), "lon": np.round(lon, 6), "lat": np.round(lat, 6),
        "dist_nearest_m": np.round(near, 0), f"n_stops_{int(r0)}": n_stops, f"n_routes_{int(r0)}": n_routes,
        "cls": [labels[i] for i in cls],
        "geometry": [ring_json(x, y, cell / 2) for x, y in zip(gx, gy)],
    })


def coverage_share(territory, buffers_union) -> tuple[float, float]:
    area = territory.area
    covered = territory.intersection(buffers_union).area
    return covered / 1e6, (covered / area if area else float("nan"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Транспортне покриття території")
    ap.add_argument("--data", default="data")
    ap.add_argument("--radii", type=float, nargs="+", default=[300, 500], help="радіуси зон, м")
    ap.add_argument("--cell", type=float, default=500.0, help="розмір комірки сітки, м")
    ap.add_argument("--boundary", help="GeoJSON із межею території (місто)")
    ap.add_argument("--districts", help="GeoJSON із районами (для покриття по районах)")
    ap.add_argument("--hull-buffer", type=float, default=0.0, help="розширення оболонки зупинок, м")
    args = ap.parse_args()
    data = Path(args.data)
    out = out_dir(data)
    src = out / "stop_stats.parquet"
    if not src.exists():
        print("Немає stop_stats.parquet. Спочатку: python analytics/network_stats.py --data " + args.data)
        return 1
    stops = pd.read_parquet(src)
    stops = stops[stops["n_routes"] > 0].reset_index(drop=True)
    if len(stops) < 3:
        print("Замало обслуговуваних зупинок для аналізу покриття.")
        return 1

    x, y = TRANSFORMER.transform(stops["lon"].to_numpy(), stops["lat"].to_numpy())
    pts = shapely.points(x, y)
    stop_routes = [set(r.split(",")) if r else set() for r in stops["routes"]]
    radii = sorted(args.radii)

    territory, source = build_territory(pts, Path(args.boundary) if args.boundary else None, args.hull_buffer)
    unions = {r: shapely.union_all(shapely.buffer(pts, r)) for r in radii}
    summary = {"territory_source": source, "territory_km2": round(territory.area / 1e6, 2),
               "n_stops": len(stops), "radii": {}}
    for r in radii:
        km2, share = coverage_share(territory, unions[r])
        summary["radii"][str(int(r))] = {"area_km2": round(km2, 2), "share": round(share, 4)}

    inside = float(shapely.contains_xy(territory, x, y).mean())
    summary["stops_inside_share"] = round(inside, 4)
    grid = build_grid(territory, pts, stop_routes, radii, args.cell)
    labels = class_labels(radii)
    summary["cell_m"] = args.cell
    summary["cells"] = {lab: int((grid["cls"] == lab).sum()) for lab in labels}
    summary["dist_to_stop_median_m"] = float(grid["dist_nearest_m"].median())
    summary["dist_to_stop_p90_m"] = float(grid["dist_nearest_m"].quantile(0.9))
    summary["note"] = ("Територія — межа з файлу" if source == "boundary" else
                       "Територія — опукла оболонка зупинок: частка покриття наближена, для точності потрібна межа міста")
    save_parquet(grid, out / "coverage_grid.parquet")
    (out / "coverage_layers.json").write_text(
        json.dumps(build_layers(territory, unions, stops, x, y), ensure_ascii=False), encoding="utf-8")

    if args.districts:
        rows = []
        for name, poly in read_geojson_polygons(Path(args.districts)):
            row = {"district": name, "area_km2": round(poly.area / 1e6, 2),
                   "n_stops": int(shapely.contains_xy(poly, x, y).sum())}
            for r in radii:
                row[f"share_{int(r)}"] = round(coverage_share(poly, unions[r])[1], 4)
            rows.append(row)
        dist = pd.DataFrame(rows).sort_values(f"share_{int(radii[0])}")
        save_parquet(dist, out / "district_coverage.parquet")
        summary["districts"] = len(dist)

    (out / "coverage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Територія: {summary['territory_km2']} км² ({'межа з файлу' if source == 'boundary' else 'опукла оболонка зупинок'})")
    for r in radii:
        v = summary["radii"][str(int(r))]
        print(f"   зони {int(r)} м: {v['area_km2']} км², {100 * v['share']:.1f}% території")
    print(f"Зупинок у межах території: {100 * inside:.0f}% ({int(round(inside * len(stops)))} із {len(stops)})")
    print(f"Комірок {len(grid)} по {args.cell:.0f} м: " + ", ".join(f"{k} {v}" for k, v in summary["cells"].items()))
    print(f"Відстань від комірки до зупинки, м: медіана {summary['dist_to_stop_median_m']:.0f}, "
          f"90% {summary['dist_to_stop_p90_m']:.0f}")
    if args.districts:
        print("\nНайгірше покриті райони:")
        for r in dist.head(5).itertuples():
            print(f"   {r.district}: {100 * getattr(r, 'share_' + str(int(radii[0]))):.0f}% у зоні {int(radii[0])} м, "
                  f"{r.n_stops} зупинок, {r.area_km2} км²")
    if source == "boundary" and inside < 0.9:
        print("Увага: понад 10% зупинок лежить за межею. Це можуть бути приміські маршрути, але якщо "
              "площа території помітно менша за площу міста, перевірте файл межі.")
    if source == "hull":
        print("\nУвага: межі міста не задано, частки наближені. Дивіться опис --boundary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())