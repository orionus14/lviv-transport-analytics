#!/usr/bin/env python3
"""Статистика маршрутів і зупинок за розкладом GTFS.

Для кожного маршруту обчислюється: кількість рейсів (усього і в типовий будній день), кількість
унікальних зупинок, довжина (найдовша з ліній маршруту), запланована тривалість рейсу, запланована
середня швидкість, середня відстань між зупинками, межі часу роботи. Розрахунок спирається на
розклад, а не на фактичний рух; фактичні величини дає speed_analysis.py.

Для зупинок: кількість маршрутів і рейсів, відстань до найближчої іншої зупинки. Зупинки, що
лежать ближче за --node-radius метрів одна від одної (наприклад, протилежні боки вулиці),
об'єднуються у вузол. Вузол із щонайменше --hub-routes різними маршрутами вважається пересадковим
вузлом (хабом).

Результат у <data>/parquet/analytics: route_stats.parquet, stop_stats.parquet, nodes.parquet.
Календар враховується лише за файлом calendar.txt: вихідні винятки з calendar_dates.txt не
обробляються.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

from route_kind import resolve_type
from common import (ROUTE_TYPE_NAMES, TRANSFORMER, fmt_clock, latest_static, load_static, out_dir,
                    read_tables, save_parquet, weekday_services)


def build_trip_table(t: dict, lines: dict, services) -> pd.DataFrame:
    """Таблиця рейсів: тривалість, довжина лінії, швидкість і ознака типового будня."""
    trips = t["trips"][["trip_id", "route_id", "service_id", "shape_id"]].copy()
    per_trip = t["stop_times"].groupby("trip_id").agg(
        first_dep=("departure_s", "min"), last_arr=("arrival_s", "max"), n_stops=("stop_id", "size"))
    trips = trips.merge(per_trip, left_on="trip_id", right_index=True, how="left")
    trips["duration_s"] = trips["last_arr"] - trips["first_dep"]
    trips["shape_km"] = trips["shape_id"].map(lambda s: lines[s].length / 1000 if s in lines else np.nan)
    ok = trips["duration_s"] > 0
    trips["speed_kmh"] = np.where(ok, trips["shape_km"] / (trips["duration_s"] / 3600), np.nan)
    gaps = (trips["n_stops"] - 1).where(trips["n_stops"] > 1)
    trips["spacing_m"] = trips["shape_km"] * 1000 / gaps
    trips["is_weekday"] = trips["service_id"].isin(services) if services is not None else True
    return trips


def route_stats(t: dict, trips: pd.DataFrame) -> pd.DataFrame:
    routes = t["routes"].set_index("route_id")
    stops_per_route = (t["stop_times"].merge(trips[["trip_id", "route_id"]], on="trip_id")
                       .groupby("route_id")["stop_id"].nunique())
    rows = []
    for rid, g in trips.groupby("route_id"):
        wd = g[g["is_weekday"]]
        known = rid in routes.index
        rtype = resolve_type(routes.at[rid, "route_type"] if known else None,
                             routes.at[rid, "route_short_name"] if known else None)
        rows.append({
            "route_id": rid,
            "short_name": routes.at[rid, "route_short_name"] if rid in routes.index else rid,
            "long_name": routes.at[rid, "route_long_name"] if rid in routes.index and "route_long_name" in routes else None,
            "route_type": rtype,
            "route_type_name": ROUTE_TYPE_NAMES.get(rtype, "інший"),
            "n_trips": len(g), "n_trips_weekday": len(wd),
            "n_stops": int(stops_per_route.get(rid, 0)),
            "n_shapes": g["shape_id"].nunique(),
            "length_km": g["shape_km"].max(),
            "duration_min": g["duration_s"].median() / 60,
            "sched_speed_kmh": g["speed_kmh"].median(),
            "stop_spacing_m": g["spacing_m"].median(),
            "service_start": fmt_clock(wd["first_dep"].min()),
            "service_end": fmt_clock(wd["last_arr"].max()),
        })
    out = pd.DataFrame(rows)
    num = ["length_km", "duration_min", "sched_speed_kmh", "stop_spacing_m"]
    out[num] = out[num].round(2)
    return out.sort_values("short_name", key=lambda s: s.astype(str)).reset_index(drop=True)


def merge_nodes(x: np.ndarray, y: np.ndarray, radius: float) -> np.ndarray:
    """Номер вузла для кожної зупинки: зупинки ближче за radius об'єднуються (зв'язні компоненти)."""
    pts = shapely.points(x, y)
    left, right = STRtree(pts).query(pts, predicate="dwithin", distance=radius)
    parent = np.arange(len(x))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(left, right):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(i) for i in range(len(x))])
    return pd.factorize(roots)[0]


def stop_tables(t: dict, trips: pd.DataFrame, node_radius: float, hub_routes: int | None):
    stops = t["stops"].copy()
    stops["lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    stops["lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops = stops.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    x, y = TRANSFORMER.transform(stops["lon"].to_numpy(), stops["lat"].to_numpy())

    visits = t["stop_times"].merge(trips[["trip_id", "route_id", "is_weekday"]], on="trip_id")
    per_stop = visits.groupby("stop_id").agg(
        n_routes=("route_id", "nunique"), n_trips=("trip_id", "nunique"))
    per_stop["n_trips_weekday"] = visits[visits["is_weekday"]].groupby("stop_id")["trip_id"].nunique()
    stops = stops.merge(per_stop, left_on="stop_id", right_index=True, how="left")
    for c in ("n_routes", "n_trips", "n_trips_weekday"):
        stops[c] = stops[c].fillna(0).astype(int)

    pts = shapely.points(x, y)
    if len(pts) > 1:
        _, dist = STRtree(pts).query_nearest(pts, return_distance=True, exclusive=True, all_matches=False)
        nearest = np.full(len(pts), np.nan)
        nearest[:len(dist)] = dist
        stops["nearest_stop_m"] = np.round(nearest, 1)
    else:
        stops["nearest_stop_m"] = np.nan

    stops["node_id"] = merge_nodes(x, y, node_radius)
    route_sets = visits.groupby("stop_id")["route_id"].agg(lambda s: set(s))
    stops["routes"] = stops["stop_id"].map(route_sets)

    # Рейси вузла рахуються унікально: рейс, що заходить на кілька зупинок вузла, враховується раз.
    visits = visits.merge(stops[["stop_id", "node_id"]], on="stop_id")
    node_trips = visits[visits["is_weekday"]].groupby("node_id")["trip_id"].nunique()

    nodes = []
    for nid, g in stops.groupby("node_id"):
        routes = set().union(*[r for r in g["routes"] if isinstance(r, set)]) if g["routes"].notna().any() else set()
        names = [re.sub(r"\s*\(\d+\)\s*$", "", n) for n in g["stop_name"].dropna()]   # без коду зупинки: «Назва (12)»
        nodes.append({
            "node_id": int(nid),
            "name": Counter(names).most_common(1)[0][0] if names else None,
            "lon": round(float(g["lon"].mean()), 6), "lat": round(float(g["lat"].mean()), 6),
            "n_stops": len(g), "n_routes": len(routes),
            "n_trips_weekday": int(node_trips.get(nid, 0)),
            "routes": ",".join(sorted(routes)),
        })
    nodes = pd.DataFrame(nodes).sort_values(["n_routes", "n_trips_weekday"], ascending=False).reset_index(drop=True)
    if hub_routes is None:     # відносний поріг: верхні 5% вузлів за кількістю маршрутів, але не менше 5
        hub_routes = max(5, int(np.ceil(nodes["n_routes"].quantile(0.95))))
    nodes["is_hub"] = nodes["n_routes"] >= hub_routes
    nodes.attrs["hub_routes"] = hub_routes
    stops["routes"] = stops["routes"].map(lambda s: ",".join(sorted(s)) if isinstance(s, set) else "")
    cols = ["stop_id", "stop_name", "lon", "lat", "node_id", "n_routes", "n_trips", "n_trips_weekday",
            "nearest_stop_m", "routes"]
    return stops[cols], nodes


def main() -> int:
    ap = argparse.ArgumentParser(description="Статистика маршрутів і зупинок за розкладом")
    ap.add_argument("--data", default="data")
    ap.add_argument("--static", help="шлях до ZIP розкладу (за замовчуванням остання версія)")
    ap.add_argument("--node-radius", type=float, default=80.0, help="об'єднання зупинок у вузол, м")
    ap.add_argument("--hub-routes", type=int, default=None,
                    help="мінімум маршрутів для пересадкового вузла (за замовчуванням: верхні 5%% вузлів, не менше 5)")
    args = ap.parse_args()
    data = Path(args.data)
    static = latest_static(data, args.static)
    if not static or not static.exists():
        print("Немає розкладу. Спочатку: python collector/static_loader.py --out data")
        return 1

    t = read_tables(static)
    lines = load_static(static)[0]
    services = weekday_services(t["calendar"])
    trips = build_trip_table(t, lines, services)
    routes = route_stats(t, trips)
    stops, nodes = stop_tables(t, trips, args.node_radius, args.hub_routes)

    out = out_dir(data)
    save_parquet(routes, out / "route_stats.parquet")
    save_parquet(stops, out / "stop_stats.parquet")
    save_parquet(nodes, out / "nodes.parquet")

    print(f"Розклад: {static.name}" + ("" if services is not None else " (календаря немає: усі рейси вважаються будніми)"))
    print(f"Маршрутів {len(routes)}: " + ", ".join(f"{k} {v}" for k, v in routes["route_type_name"].value_counts().items()))
    print(f"Зупинок {len(stops)} (без жодного рейсу: {int((stops['n_routes'] == 0).sum())}), "
          f"вузлів {len(nodes)}, пересадкових вузлів (від {nodes.attrs['hub_routes']} маршрутів): {int(nodes['is_hub'].sum())}")
    print(f"Довжина маршруту, км: медіана {routes['length_km'].median():.1f}, "
          f"мін {routes['length_km'].min():.1f}, макс {routes['length_km'].max():.1f}")
    print(f"Відстань до найближчої зупинки, м: медіана {stops['nearest_stop_m'].median():.0f}")
    print("\nНайдовші за запланованою тривалістю маршрути:")
    for r in routes.sort_values("duration_min", ascending=False).head(5).itertuples():
        print(f"   {r.short_name}: {r.duration_min:.0f} хв, {r.length_km:.1f} км, {r.n_stops} зупинок")
    print("\nНайбільші вузли за кількістю маршрутів:")
    for r in nodes.head(5).itertuples():
        print(f"   {r.name}: {r.n_routes} маршрутів, {r.n_stops} зупинок, {r.n_trips_weekday} рейсів у будень")
    print(f"\nЗбережено в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())