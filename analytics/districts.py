#!/usr/bin/env python3
"""Проблемність районів: де транспорт працює найгірше.

Вхід: GeoJSON з полігонами районів (--districts, за замовчуванням <data>/districts.geojson; завантажити
можна скриптом scripts/fetch_districts.py) і результати інших кроків аналізу.

Метод:
  1. Кожна зупинка, початок відрізка й аномалія відносяться до району, у який потрапляє її точка.
  2. Для району рахуються показники (кожен рахується лише з наявних файлів результатів):
       - щільність зупинок і рейсів за розкладом, кількість маршрутів;
       - частка території без зупинки в зоні 300 м (за сіткою покриття);
       - швидкість (зважена кількістю вимірів) і падіння швидкості в пік;
       - частка скупчень і розривів інтервалів (за зупинками);
       - частка запізнень і медіана запізнення (за зупинками);
       - аномалій на 1000 вимірів.
  3. Індекс проблемності 0–100 це середній відносний ранг району за показниками «чим гірше, тим
     вище»: мала швидкість, велике падіння в пік, скупчення, запізнення, аномалії, непокрита територія.
     Враховуються лише показники, доступні для щонайменше двох районів; кількість показників у
     складі індексу зазначається окремо. Індекс порівнює райони між собою, а не оцінює їх
     абсолютно.

Результат у <data>/parquet/analytics: district_problems.parquet, district_layers.json (GeoJSON
для карти), district_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TO_WGS, TRANSFORMER, out_dir, save_parquet  # noqa: E402
from coverage import read_geojson_polygons  # noqa: E402

# (колонка в таблиці району, напрям: +1 — більше означає гірше, -1 — менше означає гірше)
COMPONENTS = [("speed_kmh", -1, "мала швидкість"), ("peak_drop_pct", 1, "падіння швидкості в пік"),
              ("bunch_share", 1, "скупчення"), ("share_late", 1, "запізнення"),
              ("anomalies_per_1000", 1, "аномалії"), ("uncovered_share", 1, "непокрита територія")]


def assign(lon, lat, polys: list) -> np.ndarray:
    """Номер району (індекс у polys) для кожної точки; -1, якщо точка поза районами."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(len(lon), -1, dtype=int)
    ok = np.isfinite(lon) & np.isfinite(lat)
    if not ok.any() or not polys:
        return out
    x, y = TRANSFORMER.transform(lon[ok], lat[ok])
    tree = STRtree([p for _, p in polys])
    pts = shapely.points(x, y)
    hit_pt, hit_poly = tree.query(pts, predicate="within")
    res = np.full(len(pts), -1, dtype=int)
    for pi, di in sorted(zip(hit_pt, hit_poly), reverse=True):      # при перекритті лишається перший район
        res[pi] = di
    out[ok] = res
    return out


def first_point(geometry_json: str) -> tuple[float, float]:
    try:
        c = json.loads(geometry_json)[0]
        return float(c[0]), float(c[1])
    except (TypeError, ValueError, IndexError):
        return np.nan, np.nan


def wmean(values: pd.Series, weights: pd.Series) -> float:
    ok = values.notna() & weights.notna() & (weights > 0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() else np.nan


def read(folder: Path, name: str):
    p = folder / name
    return pd.read_parquet(p) if p.exists() else None


def district_table(polys, folder: Path, anomalies_path: Path) -> pd.DataFrame:
    rows = [{"district": n, "area_km2": round(p.area / 1e6, 2)} for n, p in polys]
    t = pd.DataFrame(rows)

    def add(col: str, values: dict):
        t[col] = [values.get(i, np.nan) for i in range(len(t))]

    stops = read(folder, "stop_stats.parquet")
    if stops is not None:
        d = assign(stops["lon"], stops["lat"], polys)
        s = stops.assign(d=d)
        s = s[s["d"] >= 0]
        add("n_stops", s.groupby("d").size().to_dict())
        add("n_trips_weekday", s.groupby("d")["n_trips_weekday"].sum().to_dict())
        route_sets = s.groupby("d")["routes"].apply(
            lambda col: len({r.strip() for v in col.dropna() for r in str(v).split(",") if r.strip()}))
        add("n_routes", route_sets.to_dict())
        t["stops_per_km2"] = t["n_stops"] / t["area_km2"]
        t["trips_per_km2"] = t["n_trips_weekday"] / t["area_km2"]
        stop_d = dict(zip(stops["stop_id"].astype(str), d))
    else:
        stop_d = {}

    grid = read(folder, "coverage_grid.parquet")
    if grid is not None and len(grid):
        d = assign(grid["lon"], grid["lat"], polys)
        # «покрита» клітинка це та, що в найближчому класі відстані (позначка з «≤»); решта — непокрита
        labels = sorted(grid["cls"].astype(str).unique())
        near = next((c for c in labels if "≤" in c), labels[0])
        g = grid.assign(d=d, far=grid["cls"].astype(str) != near)
        g = g[g["d"] >= 0]
        add("uncovered_share", g.groupby("d")["far"].mean().to_dict())
        add("n_cells", g.groupby("d").size().to_dict())

    seg = read(folder, "segment_speeds.parquet")
    if seg is not None and "geometry" in seg:
        lonlat = seg["geometry"].map(first_point)
        d = assign([p[0] for p in lonlat], [p[1] for p in lonlat], polys)
        sg = seg.assign(d=d)
        sg = sg[sg["d"] >= 0]
        add("n_obs", sg.groupby("d")["n_obs"].sum().to_dict())
        add("speed_kmh", {k: wmean(g["speed_kmh"], g["n_obs"]) for k, g in sg.groupby("d")})
        add("peak_drop_pct", {k: wmean(g["peak_drop_pct"], g["n_obs"]) for k, g in sg.groupby("d")})

    for name, cols in (("bunching_stops.parquet", {"bunch_share": "bunch_share", "gap_share": "gap_share"}),
                       ("punctuality_stops.parquet", {"share_late": "share_late", "median_delay_s": "median_delay_s"})):
        b = read(folder, name)
        if b is None or not stop_d:
            continue
        w = "n_headways" if "n_headways" in b else "n_obs"
        b = b.assign(d=b["stop_id"].astype(str).map(stop_d)).dropna(subset=["d"])
        b = b[b["d"] >= 0]
        for col in cols:
            add(col, {int(k): wmean(g[col], g[w]) for k, g in b.groupby("d")})

    if anomalies_path.exists():
        an = pd.read_parquet(anomalies_path)
        if len(an) and "geometry" in an:
            lonlat = an["geometry"].map(first_point)
            d = assign([p[0] for p in lonlat], [p[1] for p in lonlat], polys)
            counts = pd.Series(d[d >= 0]).value_counts().to_dict()
            add("anomalies", counts)
            if "n_obs" in t:
                t["anomalies_per_1000"] = t["anomalies"].fillna(0) / t["n_obs"] * 1000
    return t


def problem_index(t: pd.DataFrame) -> pd.DataFrame:
    """Індекс 0–100: середній відносний ранг району за показниками «чим гірше, тим вище»."""
    ranks = {}
    for col, sign, _ in COMPONENTS:
        if col in t and t[col].notna().sum() >= 2 and t[col].nunique() > 1:    # однакові значення нічого не розрізняють
            n = t[col].notna().sum()
            r = (sign * t[col]).rank(method="average")           # найгірше значення отримує найвищий ранг
            ranks[col] = ((r - 1) / (n - 1) * 100).where(t[col].notna())
    if not ranks:
        return t.assign(problem_index=np.nan, n_components=0, main_issue=None)
    rk = pd.DataFrame(ranks)
    t = t.copy()
    t["problem_index"] = rk.mean(axis=1).round(1)
    t["n_components"] = rk.notna().sum(axis=1)
    label = {c: n for c, _, n in COMPONENTS}
    strongest = rk.max(axis=1)
    t["main_issue"] = rk.idxmax(axis=1).map(label).where(strongest >= 60)      # слабкі відхилення не називаються проблемою
    for col in rk:
        t[f"rank_{col}"] = rk[col].round(0)
    return t


def layers(polys, table: pd.DataFrame) -> dict:
    feats = []
    for (name, poly), row in zip(polys, table.to_dict("records")):
        wgs = shapely.transform(shapely.simplify(poly, 15.0), lambda c: np.column_stack(TO_WGS.transform(c[:, 0], c[:, 1])))
        wgs = shapely.set_precision(wgs, 1e-6)
        props = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else
                     (round(v, 4) if isinstance(v, float) else v)) for k, v in row.items()}
        feats.append({"type": "Feature", "geometry": json.loads(shapely.to_geojson(wgs)), "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def main() -> int:
    ap = argparse.ArgumentParser(description="Проблемність районів")
    ap.add_argument("--data", default="data")
    ap.add_argument("--districts", help="GeoJSON із районами (за замовчуванням <data>/districts.geojson)")
    ap.add_argument("--analytics", help="каталог результатів аналітики (за замовчуванням <data>/parquet/analytics)")
    ap.add_argument("--anomalies", help="файл аномалій (за замовчуванням <data>/anomalies/anomalies.parquet)")
    args = ap.parse_args()
    data = Path(args.data)
    dpath = Path(args.districts) if args.districts else data / "districts.geojson"
    if not dpath.exists():
        print(f"Немає файлу з районами {dpath}. Завантажити: python scripts/fetch_districts.py --out {dpath}")
        return 1
    polys = read_geojson_polygons(dpath)
    if not polys:
        print(f"У {dpath} немає полігонів.")
        return 1
    folder = Path(args.analytics) if args.analytics else out_dir(data)
    table = district_table(polys, folder, Path(args.anomalies) if args.anomalies else data / "anomalies" / "anomalies.parquet")
    table = problem_index(table).sort_values("problem_index", ascending=False, na_position="last").reset_index(drop=True)
    synthetic = any(bool(read(folder, n)["is_synthetic"].any()) for n in ("segment_speeds.parquet",)
                    if read(folder, n) is not None and "is_synthetic" in read(folder, n))
    out = out_dir(data)
    save_parquet(table, out / "district_problems.parquet")
    order = {n: i for i, (n, _) in enumerate(polys)}
    (out / "district_layers.json").write_text(
        json.dumps(layers([polys[order[n]] for n in table["district"]], table), ensure_ascii=False), encoding="utf-8")
    summary = {"districts": len(table), "synthetic": synthetic,
               "components": [c for c, _, _ in COMPONENTS if c in table and table[c].notna().sum() >= 2],
               "note": "Індекс порівнює райони між собою (середній відносний ранг), а не оцінює їх абсолютно."}
    (out / "district_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Районів: {len(table)}; показники в індексі: {', '.join(summary['components']) or 'немає'}")
    if synthetic:
        print("УВАГА: частина даних штучна; результат перевіряє код, а не описує реальний рух.")
    for r in table.itertuples():
        idx = "—" if pd.isna(r.problem_index) else f"{r.problem_index:.0f}"
        issue = r.main_issue if isinstance(getattr(r, "main_issue", None), str) else "виражених відхилень немає"
        print(f"   {r.district}: індекс {idx}, головна проблема: {issue}")
    print(f"\nЗбережено в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())