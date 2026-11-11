#!/usr/bin/env python3
"""Експорт аномальних відрізків для карти: де і коли машина їхала довше за норму.

Усі дні з data/parquet/dataset/segments_all.parquet проходять оцінку: для кожного виміру
норма розраховується без його дня («день за днем»), далі обчислюються z-оцінки M1 і M3
(див. anomalies.py). Відрізки, що перевищили поріг, зберігаються разом з геометрією
(шматок лінії маршруту між двома зупинками).

Рівні:
  confirmed  M3 >= 3.5: два відрізки поспіль помітно довші за норму (у перевірці на штучних
             даних майже всі такі тривоги були справжніми);
  suspect    лише M1 >= 3.5: один відрізок помітно довший за норму (близько 4 з 5 справжні).

Для розрахунку норм потрібно щонайменше 3 дні даних. Таблиця ознак (--data) і джерело
геометрії (--geo: розклад і shape_stops) можуть лежати в різних папках: наприклад, штучні
виміри з геометрією справжнього розкладу.

Результат: <data>/anomalies/anomalies.parquet
Колонки: vehicle_id, route_id, route_name, shape_id, stop_idx, from_stop_id, to_stop_id,
t_from, t_to (UTC), travel_s, expected_s, z1, z3, level, geometry (JSON-рядок
[[lon, lat], …]), is_synthetic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.ops import substring

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processing"))
from anomalies import pair_score, sigma_tables, zscore  # noqa: E402
from gbm import oof_baselines  # noqa: E402
from match_to_shapes import latest_static, load_static  # noqa: E402

TO_WGS = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)


def line_between(line, a: float, b: float) -> list | None:
    """Координати (lon, lat) шматка лінії між відстанями a і b від початку."""
    if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
        return None
    part = substring(line, a, b)
    if part.is_empty or part.geom_type != "LineString":
        return None
    xs, ys = shapely.get_coordinates(part).T
    lon, lat = TO_WGS.transform(xs, ys)
    return [[round(float(x), 6), round(float(y), 6)] for x, y in zip(lon, lat)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Експорт аномалій для карти")
    ap.add_argument("--data", default="data", help="де лежить таблиця ознак (segments_all)")
    ap.add_argument("--geo", help="де лежать static і shape_stops (за замовчуванням --data)")
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--m1", type=float, default=3.5, help="поріг M1 для рівня suspect")
    ap.add_argument("--m3", type=float, default=3.5, help="поріг M3 для рівня confirmed")
    args = ap.parse_args()
    data = Path(args.data)
    geo = Path(args.geo) if args.geo else data

    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if df["date"].nunique() < 3:
        print(f"Днів лише {df['date'].nunique()}: для норм потрібно 3+. "
              f"Поки що візьміть штучні: --data data_sim --geo data")
        return 1
    ss_path = geo / "parquet" / "static" / "shape_stops.parquet"
    static = latest_static(geo, None)
    if not ss_path.exists() or not static or not static.exists():
        print(f"У {geo} немає розкладу або shape_stops.parquet (потрібні для геометрії).")
        return 1

    print(f"Рахую норми без власного дня для {len(df)} вимірів, {df['date'].nunique()} днів…")
    oof = oof_baselines(df, args.min_obs)
    oof = oof.sort_values(["vehicle_id", "shape_id", "date", "pass_id", "stop_idx"]).reset_index(drop=True)
    tables = sigma_tables(oof, "b2")
    oof["z1"] = zscore(oof, "b2", tables)
    oof["z3"] = pair_score(oof, oof["z1"]).replace([np.inf, -np.inf], np.nan)

    confirmed = oof["z3"] >= args.m3
    suspect = oof["z1"] >= args.m1
    flagged = oof[confirmed | suspect].copy()
    flagged["level"] = np.where(flagged["z3"] >= args.m3, "confirmed", "suspect")
    print(f"   позначено {len(flagged)} відрізків ({100 * len(flagged) / len(oof):.2f}%): "
          f"confirmed {int((flagged['level'] == 'confirmed').sum())}, "
          f"suspect {int((flagged['level'] == 'suspect').sum())}")

    # Геометрія: шматок лінії між двома зупинками.
    lines, _, _, route_names = load_static(static)
    stops = pd.read_parquet(ss_path).set_index(["shape_id", "stop_idx"])["along_m"]
    geoms = []
    for r in flagged.itertuples():
        line = lines.get(r.shape_id)
        a = stops.get((r.shape_id, r.stop_idx), np.nan)
        b = stops.get((r.shape_id, r.stop_idx + 1), np.nan)
        coords = line_between(line, a, b) if line is not None else None
        geoms.append(json.dumps(coords) if coords else None)
    flagged["geometry"] = geoms
    no_geom = flagged["geometry"].isna().sum()
    flagged = flagged[flagged["geometry"].notna()].copy()
    if no_geom:
        print(f"   без геометрії (немає відрізка в розкладі): {no_geom}, пропущено")

    flagged["route_name"] = flagged["route_id"].map(route_names).fillna(flagged["route_id"])
    flagged["expected_s"] = flagged["b2"]
    flagged["is_synthetic"] = (flagged["is_synthetic"].fillna(False).astype(bool)
                               if "is_synthetic" in flagged else False)
    cols = ["vehicle_id", "route_id", "route_name", "shape_id", "stop_idx", "from_stop_id",
            "to_stop_id", "t_from", "t_to", "travel_s", "expected_s", "z1", "z3", "level",
            "geometry", "is_synthetic"]
    out = flagged[cols].sort_values("t_from").reset_index(drop=True)
    out["z3"] = out["z3"].astype(float)

    if out.empty:
        print("   жодного відрізка не перевищило пороги: нічого зберігати.")
        return 0

    out_dir = data / "anomalies"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "anomalies.parquet"
    tmp = target.with_name(target.name + ".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)

    print(f"Збережено {target}: {len(out)} аномалій, "
          f"{out['t_from'].min():%Y-%m-%d} … {out['t_to'].max():%Y-%m-%d}")
    if out["is_synthetic"].any():
        print("   УВАГА: це ШТУЧНІ дані (симуляція), на карті вони позначаться як демо.")
    per_day = out.groupby(out["t_from"].dt.strftime("%Y-%m-%d")).size()
    print(f"   аномалій на день: мін {per_day.min()}, макс {per_day.max()}")
    top = out.sort_values("z1", ascending=False).head(3)
    for r in top.itertuples():
        print(f"   найсильніша: {r.t_from:%Y-%m-%d %H:%M} маршрут {r.route_name} машина {r.vehicle_id}: "
              f"{r.travel_s:.0f} с замість ~{r.expected_s:.0f} с ({r.level})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())