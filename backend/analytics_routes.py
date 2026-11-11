"""Адреси API для результатів аналізу мережі (каталог analytics).

Читає таблиці Parquet, які створюють analytics/network_stats.py, coverage.py і speed_analysis.py:
  /api/analytics/info              які результати є, їхній обсяг і ознака штучних даних
  /api/analytics/summary           зведення мережі: маршрути, зупинки, вузли, швидкість, покриття
  /api/analytics/routes            таблиця маршрутів (розклад і фактичні швидкості), фільтр і сортування
  /api/analytics/routes/{id}       один маршрут із профілями швидкості за годиною і днем тижня
  /api/analytics/nodes             вузли (групи зупинок): кількість маршрутів і рейсів, пересадкові вузли
  /api/analytics/coverage          підсумок покриття території й покриття по районах
  /api/analytics/coverage/grid     комірки покриття (GeoJSON) із класом доступності
  /api/analytics/coverage/layers   межа території, зони покриття й зупинки (GeoJSON) для карти
  /api/analytics/bunching/summary  підсумок скупчень машин, розподіл за годинами
  /api/analytics/bunching/routes   маршрути: частка скупчень і провалів, тип маршруту
  /api/analytics/bunching/stops    зупинки зі скупченнями (GeoJSON) для карти
  /api/analytics/bunching/events   найтісніші скупчення (limit=)
  /api/analytics/temporal          швидкість за годиною доби і днем тижня (мережа або маршрут)
  /api/analytics/slow-segments     найповільніші відрізки або з найбільшим падінням у пік (GeoJSON)
  /api/analytics/answers           відповіді на основні запитання аналізу мережі
  /api/analytics/punctuality/{summary,routes,hourly,stops}   запізнення відносно розкладу
  /api/analytics/load/{summary,hourly,routes}                завантаженість за годинами, пікові години
  /api/analytics/districts, /districts/layers                проблемність районів (таблиця й GeoJSON)
Статичні результати (розклад, покриття) і результати за фактичним рухом можуть лежати в різних
каталогах: перші у static_dir, другі у speed_dir. Якщо таблиці немає, відповідь має код 404 з
підказкою, яку команду виконати.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

ROUTE_SORT = {"short_name", "route_type", "n_trips_weekday", "n_stops", "length_km", "duration_min",
              "sched_speed_kmh", "speed_kmh", "peak_ratio", "measured_duration_min", "cv_travel"}
HINTS = {
    "route_stats.parquet": "python analytics/network_stats.py --data data",
    "nodes.parquet": "python analytics/network_stats.py --data data",
    "coverage_grid.parquet": "python analytics/coverage.py --data data",
    "coverage_layers.json": "python analytics/coverage.py --data data",
    "bunching_routes.parquet": "python analytics/bunching.py --data data",
    "bunching_stops.parquet": "python analytics/bunching.py --data data",
    "bunching_events.parquet": "python analytics/bunching.py --data data",
    "bunching_summary.json": "python analytics/bunching.py --data data",
    "punctuality_routes.parquet": "python analytics/punctuality.py --data data",
    "punctuality_hourly.parquet": "python analytics/punctuality.py --data data",
    "punctuality_stops.parquet": "python analytics/punctuality.py --data data",
    "punctuality_summary.json": "python analytics/punctuality.py --data data",
    "load_hourly.parquet": "python analytics/load_profile.py --data data",
    "load_routes.parquet": "python analytics/load_profile.py --data data",
    "load_summary.json": "python analytics/load_profile.py --data data",
    "district_problems.parquet": "python scripts/fetch_districts.py, потім python analytics/districts.py --data data",
    "district_layers.json": "python scripts/fetch_districts.py, потім python analytics/districts.py --data data",
    "district_summary.json": "python scripts/fetch_districts.py, потім python analytics/districts.py --data data",
    "route_speeds.parquet": "python analytics/speed_analysis.py --data data",
    "hourly_profile.parquet": "python analytics/speed_analysis.py --data data",
    "weekday_profile.parquet": "python analytics/speed_analysis.py --data data",
    "segment_speeds.parquet": "python analytics/speed_analysis.py --data data",
}


def records(df: pd.DataFrame) -> list[dict]:
    """Рядки таблиці як словники; NaN стають null."""
    return json.loads(df.to_json(orient="records", force_ascii=False))


def make_router(static_dir: Path, speed_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/api/analytics", tags=["analytics"])
    cache: dict = {}

    def load(directory: Path, name: str, required: bool = True):
        path = directory / name
        if not path.exists():
            if required:
                raise HTTPException(404, f"Немає {name}. Створити: {HINTS.get(name, 'див. README')}")
            return None
        mtime = path.stat().st_mtime
        hit = cache.get(path)
        if not hit or hit[0] != mtime:
            df = pd.read_parquet(path) if path.suffix == ".parquet" else json.loads(path.read_text(encoding="utf-8"))
            cache[path] = hit = (mtime, df)
        return hit[1]

    def is_synthetic(df) -> bool:
        return bool(df is not None and "is_synthetic" in df and df["is_synthetic"].any())

    def routes_table() -> pd.DataFrame:
        base = load(static_dir, "route_stats.parquet")
        speeds = load(speed_dir, "route_speeds.parquet", required=False)
        if speeds is None:
            return base
        keep = [c for c in speeds.columns if c not in ("route_name",)]
        return base.merge(speeds[keep], on="route_id", how="left")

    @router.get("/info")
    def info():
        files = {}
        for directory, names in ((static_dir, ["route_stats.parquet", "stop_stats.parquet", "nodes.parquet",
                                               "coverage_grid.parquet", "district_coverage.parquet",
                                               "coverage_summary.json"]),
                                 (speed_dir, ["route_speeds.parquet", "hourly_profile.parquet",
                                              "weekday_profile.parquet", "segment_speeds.parquet"])):
            for n in names:
                p = directory / n
                files[n] = {"exists": p.exists()}
                if p.exists() and p.suffix == ".parquet":
                    files[n]["rows"] = int(len(pd.read_parquet(p, columns=None))) if p.stat().st_size < 50e6 else None
        speeds = load(speed_dir, "route_speeds.parquet", required=False)
        return {"files": files, "speed_results_synthetic": is_synthetic(speeds)}

    @router.get("/summary")
    def summary():
        routes = load(static_dir, "route_stats.parquet")
        nodes = load(static_dir, "nodes.parquet")
        stops = load(static_dir, "stop_stats.parquet", required=False)
        out = {
            "routes": int(len(routes)),
            "routes_by_type": routes["route_type_name"].value_counts().to_dict(),
            "stops": None if stops is None else int(len(stops)),
            "nodes": int(len(nodes)), "hubs": int(nodes["is_hub"].sum()),
            "length_km_median": float(routes["length_km"].median()),
            "sched_speed_kmh_median": float(routes["sched_speed_kmh"].median()),
        }
        cov = load(static_dir, "coverage_summary.json", required=False)
        if cov:
            out["coverage"] = cov
        speeds = load(speed_dir, "route_speeds.parquet", required=False)
        if speeds is not None:
            w = speeds["n_obs"]
            out["measured"] = {"speed_kmh": float((speeds["speed_kmh"] * w).sum() / w.sum()),
                               "peak_ratio_median": float(speeds["peak_ratio"].median()),
                               "synthetic": is_synthetic(speeds)}
        return out

    @router.get("/routes")
    def routes(type: str | None = None, sort: str = "short_name", desc: bool = False,
               limit: int = Query(200, ge=1, le=1000)):
        if sort not in ROUTE_SORT:
            raise HTTPException(400, "sort має бути одним із: " + ", ".join(sorted(ROUTE_SORT)))
        df = routes_table()
        if type:
            df = df[(df["route_type_name"] == type) | (df["route_type"].astype(str) == type)]
        if sort not in df:
            raise HTTPException(404, f"Немає колонки {sort}: потрібні результати speed_analysis.py")
        df = df.sort_values(sort, ascending=not desc, na_position="last",
                            key=(lambda s: s.astype(str)) if sort == "short_name" else None)
        return {"count": int(len(df)), "routes": records(df.head(limit))}

    @router.get("/routes/{route_id}")
    def route(route_id: str):
        df = routes_table()
        row = df[df["route_id"] == route_id]
        if row.empty:
            raise HTTPException(404, "маршруту немає в таблиці")
        out = {"route": records(row)[0]}
        for key, name in (("hourly", "hourly_profile.parquet"), ("weekday", "weekday_profile.parquet")):
            prof = load(speed_dir, name, required=False)
            out[key] = [] if prof is None else records(prof[prof["scope"] == route_id].drop(columns="scope"))
        return out

    @router.get("/nodes")
    def nodes(min_routes: int = 1, hubs_only: bool = False, sort: str = "n_routes",
              limit: int = Query(50, ge=1, le=1000)):
        if sort not in ("n_routes", "n_trips_weekday", "n_stops"):
            raise HTTPException(400, "sort: n_routes, n_trips_weekday або n_stops")
        df = load(static_dir, "nodes.parquet")
        df = df[df["n_routes"] >= min_routes]
        if hubs_only:
            df = df[df["is_hub"]]
        df = df.sort_values([sort, "n_trips_weekday"], ascending=False)
        return {"count": int(len(df)), "nodes": records(df.head(limit))}

    @router.get("/coverage")
    def coverage():
        out = {"summary": load(static_dir, "coverage_summary.json")}
        dist = load(static_dir, "district_coverage.parquet", required=False)
        out["districts"] = [] if dist is None else records(dist)
        return out

    @router.get("/bunching/summary")
    def bunching_summary():
        return load(static_dir, "bunching_summary.json")

    @router.get("/bunching/routes")
    def bunching_routes():
        return records(load(static_dir, "bunching_routes.parquet"))

    @router.get("/bunching/stops")
    def bunching_stops():
        df = load(static_dir, "bunching_stops.parquet")
        df = df.dropna(subset=["lon", "lat"]) if "lon" in df else df.iloc[0:0]
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
                  "properties": {"stop_id": r.stop_id, "name": r.stop_name, "n_headways": int(r.n_headways),
                                 "bunch_share": round(float(r.bunch_share), 4),
                                 "gap_share": round(float(r.gap_share), 4), "n_routes": int(r.n_routes),
                                 "top_routes": r.top_routes}} for r in df.itertuples()]
        return {"type": "FeatureCollection", "features": feats}

    @router.get("/bunching/events")
    def bunching_events(limit: int = Query(100, ge=1, le=2000)):
        return records(load(static_dir, "bunching_events.parquet").head(limit))

    # ------------------------------------------------------------ пунктуальність, завантаженість, райони
    def with_names(df: pd.DataFrame) -> pd.DataFrame:
        names = load(static_dir, "route_stats.parquet", required=False)
        if names is None or "route_id" not in df:
            return df
        return df.merge(names[["route_id", "short_name", "route_type_name"]], on="route_id", how="left")

    @router.get("/punctuality/summary")
    def punctuality_summary():
        return load(static_dir, "punctuality_summary.json")

    @router.get("/punctuality/routes")
    def punctuality_routes():
        df = with_names(load(static_dir, "punctuality_routes.parquet"))
        return {"synthetic": is_synthetic(df), "routes": records(df)}

    @router.get("/punctuality/hourly")
    def punctuality_hourly(route_id: str | None = None):
        df = load(static_dir, "punctuality_hourly.parquet")
        df = df[df["scope"] == (route_id or "network")]
        return {"scope": route_id or "network", "synthetic": is_synthetic(df), "hourly": records(df.drop(columns="scope"))}

    @router.get("/punctuality/stops")
    def punctuality_stops(limit: int = Query(30, ge=1, le=500), min_obs: int = 30):
        df = load(static_dir, "punctuality_stops.parquet")
        stops = load(static_dir, "stop_stats.parquet", required=False)
        df = df[df["n_obs"] >= min_obs].sort_values("share_late", ascending=False).head(limit)
        if stops is not None:
            df = df.merge(stops[["stop_id", "stop_name"]].astype({"stop_id": str}), on="stop_id", how="left")
        return {"stops": records(df)}

    @router.get("/load/summary")
    def load_summary():
        return load(static_dir, "load_summary.json")

    @router.get("/load/hourly")
    def load_hourly(route_id: str | None = None):
        df = load(static_dir, "load_hourly.parquet")
        df = df[df["scope"] == (route_id or "network")]
        return {"scope": route_id or "network", "synthetic": is_synthetic(df), "hourly": records(df.drop(columns="scope"))}

    @router.get("/load/routes")
    def load_routes():
        df = with_names(load(static_dir, "load_routes.parquet"))
        return {"synthetic": is_synthetic(df), "routes": records(df)}

    @router.get("/districts")
    def districts():
        df = load(static_dir, "district_problems.parquet")
        return {"summary": load(static_dir, "district_summary.json", required=False), "districts": records(df)}

    @router.get("/districts/layers")
    def district_layers():
        return load(static_dir, "district_layers.json")

    @router.get("/coverage/layers")
    def coverage_layers():
        return load(static_dir, "coverage_layers.json")

    @router.get("/coverage/grid")
    def coverage_grid(cls: str | None = None):
        df = load(static_dir, "coverage_grid.parquet")
        if cls:
            df = df[df["cls"] == cls]
        feats = [{"type": "Feature",
                  "geometry": {"type": "Polygon", "coordinates": [json.loads(r.geometry)]},
                  "properties": {"cls": r.cls, "dist_nearest_m": r.dist_nearest_m,
                                 **{c: int(getattr(r, c)) for c in df.columns if c.startswith(("n_stops_", "n_routes_"))}}}
                 for r in df.itertuples()]
        return {"type": "FeatureCollection", "features": feats}

    @router.get("/temporal")
    def temporal(route_id: str | None = None):
        scope = route_id or "network"
        hourly = load(speed_dir, "hourly_profile.parquet")
        weekday = load(speed_dir, "weekday_profile.parquet")
        h = hourly[hourly["scope"] == scope].drop(columns="scope")
        w = weekday[weekday["scope"] == scope].drop(columns="scope")
        if h.empty:
            raise HTTPException(404, "для цього маршруту профілів немає (рахуються для найзавантаженіших)")
        return {"scope": scope, "synthetic": is_synthetic(hourly), "hourly": records(h), "weekday": records(w)}

    @router.get("/slow-segments")
    def slow_segments(by: str = "speed", limit: int = Query(20, ge=1, le=500), min_obs: int = 10):
        if by not in ("speed", "peak_drop"):
            raise HTTPException(400, "by: speed або peak_drop")
        df = load(speed_dir, "segment_speeds.parquet")
        df = df[(df["n_obs"] >= min_obs) & df["geometry"].notna()]
        df = df.sort_values("speed_kmh") if by == "speed" else df.dropna(subset=["peak_drop_pct"]) \
            .sort_values("peak_drop_pct", ascending=False)
        feats = []
        for r in df.head(limit).itertuples():
            props = {k: (None if pd.isna(v) else v) for k, v in r._asdict().items()
                     if k not in ("geometry", "Index")}
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": json.loads(r.geometry)},
                          "properties": props})
        return {"type": "FeatureCollection", "features": feats, "synthetic": is_synthetic(df)}

    @router.get("/answers")
    def answers():
        """Короткі відповіді на запитання, поставлені перед аналізом мережі."""
        table = routes_table()
        out: dict = {}
        reliable = table[table["n_full_passes"] >= 3] if "n_full_passes" in table else table.iloc[0:0]
        measured = len(reliable) >= 5          # фактична тривалість лише за достатньої кількості проходів
        col = "measured_duration_min" if measured else "duration_min"
        base = reliable if measured else table
        cols = ["short_name", col, "length_km", "n_stops"]
        out["longest_routes"] = {"basis": "виміряна тривалість проходу" if measured else "запланована тривалість",
                                 "rows": records(base.sort_values(col, ascending=False).head(5)[cols])}
        out["busiest_routes"] = records(table.sort_values("n_trips_weekday", ascending=False)
                                        .head(5)[["short_name", "n_trips_weekday", "n_stops"]])
        nodes_df = load(static_dir, "nodes.parquet")
        out["important_nodes"] = records(nodes_df.sort_values(["n_routes", "n_trips_weekday"], ascending=False)
                                         .head(5)[["name", "n_routes", "n_stops", "n_trips_weekday"]])
        cov = load(static_dir, "coverage_summary.json", required=False)
        if cov:
            cells = cov.get("cells", {})
            total = sum(cells.values()) or 1
            worst = list(cells)[-1]
            out["coverage"] = {"territory_source": cov["territory_source"], "radii": cov["radii"],
                               "worst_class": worst, "worst_class_share": round(cells.get(worst, 0) / total, 4),
                               "note": cov.get("note")}
            dist = load(static_dir, "district_coverage.parquet", required=False)
            if dist is not None and len(dist):
                out["coverage"]["worst_districts"] = records(dist.head(3))
        segs = load(speed_dir, "segment_speeds.parquet", required=False)
        hourly = load(speed_dir, "hourly_profile.parquet", required=False)
        weekday = load(speed_dir, "weekday_profile.parquet", required=False)
        if segs is not None:
            s = segs[segs["n_obs"] >= 10].sort_values("speed_kmh").head(5)
            keep = [c for c in ("from_stop", "to_stop", "routes", "speed_kmh", "peak_drop_pct", "n_obs", "n_routes")
                    if c in s]
            out["slowest_segments"] = records(s[keep])
        if hourly is not None:
            net = hourly[(hourly["scope"] == "network") & (~hourly["is_weekend"])].sort_values("speed_kmh")
            wk = hourly[(hourly["scope"] == "network") & hourly["is_weekend"]]
            if len(net):
                out["time_changes"] = {
                    "slowest_hour": records(net.head(1))[0], "fastest_hour": records(net.tail(1))[0],
                    "weekday_vs_weekend_kmh": [float(net["speed_kmh"].mean()),
                                               float(wk["speed_kmh"].mean()) if len(wk) else None],
                    "by_weekday": [] if weekday is None else records(weekday[weekday["scope"] == "network"].drop(columns="scope"))}
        out["synthetic_speed_results"] = is_synthetic(segs if segs is not None else None)
        return out

    return router