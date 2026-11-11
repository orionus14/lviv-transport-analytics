"""API і жива карта руху транспорту Львова.

Адреси:
  /                              сторінка з картою
  /api/vehicles                  останні позиції машин (GeoJSON)
  /api/routes                    список маршрутів
  /api/routes/{id}/shapes        лінії маршруту (GeoJSON)
  /api/replay/sessions           проміжки, у які колектор збирав дані (для відтворення)
  /api/replay/vehicles?ts=       позиції машин у момент ts (епоха, секунди UTC)
  /api/anomalies/info            наявність файлу аномалій, період, ознака штучних даних
  /api/anomalies?ts=             аномальні відрізки, активні в момент ts
  /api/clusters/info             наявність типів відрізків (кластерів) і їхній опис
  /api/clusters                  відрізки з типом (GeoJSON), для кольорового шару на карті
  /api/analytics/...             результати аналізу мережі: маршрути, вузли, покриття, швидкості (див. analytics_routes.py)
  /api/db/info                   стан бази PostGIS і кількість записів (якщо база підключена)
  /api/nearby?lat=&lon=&radius_m=   зупинки, маршрути й аномалії навколо точки (PostGIS)
  /api/stops/{id}/vehicles?minutes= машини, що проходили біля зупинки за останні хвилини (PostGIS)
  /api/data/gtfs-validation      результат перевірки якості розкладу (scripts/validate_gtfs.py)
  /api/models                    результати порівняння моделей (MODELS_DIR, за замовчуванням <DATA_DIR>/parquet)
  /api/eta/status                стан моделі прогнозу прибуття
  /dashboard                     сторінка з вкладками аналітики
  /api/eta/{vehicle_id}?ts=      прогноз прибуття машини на наступні зупинки (ts: відтворення)
  /api/health                    свіжість даних і стан колектора

Джерела позицій для режиму «наживо»: останній знімок колектора (якщо він не старший за
STALE_S секунд), інакше потік завантажується напряму не частіше ніж раз на 10 с. У відповіді
вказано джерело ("source") і вік даних ("snapshot_age_s").

Налаштування через змінні середовища: DATA_DIR (data), STALE_S (120), FEED_URL,
ANOMALIES_FILE (за замовчуванням <DATA_DIR>/anomalies/anomalies.parquet),
CLUSTERS_FILE (за замовчуванням <DATA_DIR>/clusters/segments_geo.parquet),
ANALYTICS_DIR (результати за розкладом і покриття, за замовчуванням <DATA_DIR>/parquet/analytics),
SPEED_ANALYTICS_DIR (результати за фактичним рухом, за замовчуванням як ANALYTICS_DIR),
DATABASE_URL (рядок підключення до PostGIS; без нього адреси /api/db та /api/nearby вимкнені),
ETA_MODEL (файл моделі прогнозу прибуття, за замовчуванням <DATA_DIR>/models/eta.joblib).
"""
from __future__ import annotations

import bisect
import gzip
from contextlib import asynccontextmanager
import json
import os
import re
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

_ANALYTICS = str(Path(__file__).resolve().parent.parent / "analytics")
if _ANALYTICS not in __import__("sys").path:
    __import__("sys").path.insert(0, _ANALYTICS)
from route_kind import resolve_type  # noqa: E402


def _kind(gtfs_type, short_name) -> int:
    """Вид транспорту маршруту; якщо в розкладі тип не вказано, вважається автобусом."""
    kind = resolve_type(gtfs_type, short_name)
    return 3 if kind is None else kind


DATA = Path(os.environ.get("DATA_DIR", "data"))
STALE_S = float(os.environ.get("STALE_S", "120"))
FEED_URL = os.environ.get("FEED_URL", "https://track.ua-gis.com/gtfs/lviv/vehicle_position")
ANOMALIES_FILE = Path(os.environ.get("ANOMALIES_FILE", DATA / "anomalies" / "anomalies.parquet"))
DATABASE_URL = os.environ.get("DATABASE_URL")
CLUSTERS_FILE = Path(os.environ.get("CLUSTERS_FILE", DATA / "clusters" / "segments_geo.parquet"))
ANOMALY_LINGER_S = 300   # скільки аномалія лишається на карті після закінчення відрізка
LIVE_FETCH_MIN_S = 10.0
LVIV_BBOX = (49.70, 49.95, 23.85, 24.20)  # як у процесингу: позиції поза Львовом не показуються
USER_AGENT = "transport-analytics-research/0.1 (academic project)"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _static.update(load_static())
    yield


app = FastAPI(title="Львів: рух транспорту", lifespan=lifespan)
STATIC_DIR = Path(__file__).resolve().parent / "static"

_lock = threading.Lock()
_cache: dict = {"key": None, "payload": None}
_live: dict = {"t": 0.0, "bytes": None}
_static: dict = {}


# ---------------------------------------------------------------- розклад

def load_static() -> dict:
    """Читає найновіший розклад: назви маршрутів, зв'язок рейс -> маршрут, лінії маршрутів."""
    index = DATA / "static" / "index.json"
    if not index.exists():
        return {"routes": {}, "trip_route": {}, "shapes": {}, "file": None}
    versions = json.loads(index.read_text(encoding="utf-8")).get("versions", [])
    if not versions:
        return {"routes": {}, "trip_route": {}, "shapes": {}, "file": None}
    path = DATA / "static" / versions[-1]["file"]
    with zipfile.ZipFile(path) as z:
        def read(name):
            with z.open(name) as fh:
                return pd.read_csv(fh, dtype=str, encoding="utf-8-sig")
        routes = read("routes.txt")
        trips = read("trips.txt")
        shapes = read("shapes.txt") if "shapes.txt" in z.namelist() else None
    rt = {}
    for r in routes.itertuples():
        rt[r.route_id] = {
            "name": getattr(r, "route_short_name", None) or r.route_id,
            "long_name": getattr(r, "route_long_name", None),
            "type": _kind(getattr(r, "route_type", None), getattr(r, "route_short_name", None)),
        }
    trip_route = dict(zip(trips["trip_id"], trips["route_id"]))
    route_shapes: dict[str, list] = {}
    if shapes is not None:
        shapes["lat"] = pd.to_numeric(shapes["shape_pt_lat"])
        shapes["lon"] = pd.to_numeric(shapes["shape_pt_lon"])
        shapes["seq"] = pd.to_numeric(shapes["shape_pt_sequence"])
        coords = {sid: g.sort_values("seq")[["lon", "lat"]].values.tolist()
                  for sid, g in shapes.groupby("shape_id")}
        pairs = trips[["route_id", "shape_id"]].dropna().drop_duplicates()
        for rid, sid in zip(pairs["route_id"], pairs["shape_id"]):
            if sid in coords:
                route_shapes.setdefault(rid, []).append(coords[sid])
    return {"routes": rt, "trip_route": trip_route, "shapes": route_shapes, "file": path.name}


# ---------------------------------------------------------------- позиції

def latest_snapshot() -> tuple[Path | None, float | None]:
    base = DATA / "raw" / "vehicle_position"
    if not base.exists():
        return None, None
    days = sorted(p for p in base.iterdir() if p.is_dir())
    for day in reversed(days):
        files = sorted(day.glob("*.pb.gz"))
        if files:
            return files[-1], files[-1].stat().st_mtime
    return None, None


def get_feed_bytes() -> tuple[bytes | None, str, float | None]:
    """(байти, джерело, вік знімка в секундах за часом збереження)."""
    path, mtime = latest_snapshot()
    if path is not None:
        age = time.time() - mtime
        if age <= STALE_S:
            return gzip.decompress(path.read_bytes()), "collector", age
    # колектор не передає свіжих знімків: потік завантажується напряму, не частіше ніж раз на 10 с
    now = time.time()
    if _live["bytes"] is None or now - _live["t"] >= LIVE_FETCH_MIN_S:
        try:
            import requests
            r = requests.get(FEED_URL, headers={"User-Agent": USER_AGENT}, timeout=15)
            r.raise_for_status()
            _live["bytes"], _live["t"] = r.content, now
        except Exception:  # noqa: BLE001
            if path is not None:  # хоча б старий знімок, але чесно позначений
                return gzip.decompress(path.read_bytes()), "collector_stale", time.time() - mtime
            return None, "unavailable", None
    return _live["bytes"], "live", now - _live["t"]


def parse_vehicles(raw: bytes, max_age_s: float,
                   now: float | None = None) -> tuple[list, float | None]:
    """now: момент, відносно якого розраховується вік позицій (для відтворення це час знімка)."""
    from google.transit import gtfs_realtime_pb2
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(raw)
    header_ts = feed.header.timestamp or None
    now = time.time() if now is None else now
    feats = []
    for ent in feed.entity:
        if not ent.HasField("vehicle"):
            continue
        v = ent.vehicle
        if not v.HasField("position"):
            continue
        lat, lon = v.position.latitude, v.position.longitude
        if not (LVIV_BBOX[0] <= lat <= LVIV_BBOX[1] and LVIV_BBOX[2] <= lon <= LVIV_BBOX[3]):
            continue
        ts = v.timestamp or header_ts
        age = now - ts if ts else None
        if age is not None and age > max_age_s:
            continue
        trip_id = v.trip.trip_id or None
        route_id = v.trip.route_id or _static.get("trip_route", {}).get(trip_id)
        info = _static.get("routes", {}).get(route_id, {})
        vid = v.vehicle.id or v.vehicle.label or ent.id
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "vehicle_id": vid,
                "trip_id": trip_id,
                "route_id": route_id,
                "route_name": info.get("name", route_id),
                "route_type": info.get("type", 3),
                "speed_kmh": round(v.position.speed * 3.6, 1) if v.position.HasField("speed") else None,
                "bearing": v.position.bearing if v.position.HasField("bearing") else None,
                "age_s": round(age, 0) if age is not None else None,
                "trip_known": trip_id in _static.get("trip_route", {}),
            },
        })
    return feats, header_ts


@app.get("/api/vehicles")
def vehicles(max_age_s: float = 90):
    raw, source, snap_age = get_feed_bytes()
    if raw is None:
        return JSONResponse({"error": "дані недоступні: ні колектор, ні потік не відповідають",
                             "source": source}, status_code=503)
    key = (source, len(raw), hash(raw[:2000]), max_age_s)
    with _lock:
        if _cache["key"] == key:
            feats, header_ts = _cache["payload"]
        else:
            feats, header_ts = parse_vehicles(raw, max_age_s)
            _cache.update(key=key, payload=(feats, header_ts))
    header_age = time.time() - header_ts if header_ts else None
    return {
        "type": "FeatureCollection",
        "features": feats,
        "meta": {
            "count": len(feats),
            "source": source,
            "snapshot_age_s": round(snap_age, 1) if snap_age is not None else None,
            "feed_age_s": round(header_age, 1) if header_age is not None else None,
            "max_age_s": max_age_s,
            "server_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


# ---------------------------------------------------------------- відтворення

SNAP_RE = re.compile(r"^(\d{8}T\d{6})Z\.pb\.gz$")
SESSION_GAP_S = 180      # пауза між знімками більша за це: нова "сесія" збору
MAX_REPLAY_GAP_S = 120   # якщо найближчий знімок далі: відповідь «немає даних»
MIN_SESSION_SNAPS = 5
_index: dict = {"t": 0.0, "times": [], "paths": []}


def snapshot_index() -> tuple[list[int], list[Path]]:
    """Усі знімки вектора позицій, відсортовані за часом (час береться з імені файлу, UTC)."""
    now = time.time()
    if now - _index["t"] < 20 and _index["times"]:
        return _index["times"], _index["paths"]
    base = DATA / "raw" / "vehicle_position"
    items = []
    if base.exists():
        for day in base.iterdir():
            if not day.is_dir():
                continue
            for f in day.iterdir():
                m = SNAP_RE.match(f.name)
                if m:
                    t = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                    items.append((int(t.timestamp()), f))
    items.sort(key=lambda x: x[0])
    _index.update(t=now, times=[t for t, _ in items], paths=[f for _, f in items])
    return _index["times"], _index["paths"]


def sessions_from(times: list[int]) -> list[dict]:
    out, start, prev, n = [], None, None, 0
    for t in times:
        if start is None:
            start, prev, n = t, t, 1
        elif t - prev > SESSION_GAP_S:
            if n >= MIN_SESSION_SNAPS:
                out.append({"start": start, "end": prev, "snapshots": n})
            start, prev, n = t, t, 1
        else:
            prev, n = t, n + 1
    if start is not None and n >= MIN_SESSION_SNAPS:
        out.append({"start": start, "end": prev, "snapshots": n})
    return out


@app.get("/api/replay/sessions")
def replay_sessions():
    times, _ = snapshot_index()
    return {"sessions": sessions_from(times), "total_snapshots": len(times),
            "session_gap_s": SESSION_GAP_S}


@app.get("/api/replay/vehicles")
def replay_vehicles(ts: float, max_age_s: float = 90):
    times, paths = snapshot_index()
    if not times:
        return JSONResponse({"error": "немає збережених знімків"}, status_code=404)
    i = bisect.bisect_left(times, ts)
    cands = [j for j in (i - 1, i) if 0 <= j < len(times)]
    j = min(cands, key=lambda k: abs(times[k] - ts))
    gap = abs(times[j] - ts)
    meta = {"requested_ts": ts, "snapshot_ts": times[j], "gap_s": round(gap, 1),
            "max_age_s": max_age_s}
    if gap > MAX_REPLAY_GAP_S:
        return {"type": "FeatureCollection", "features": [],
                "meta": {**meta, "count": 0, "no_data": True}}
    raw = gzip.decompress(paths[j].read_bytes())
    feats, _ = parse_vehicles(raw, max_age_s, now=float(times[j]))
    return {"type": "FeatureCollection", "features": feats,
            "meta": {**meta, "count": len(feats), "no_data": False}}


# ---------------------------------------------------------------- аномалії

_anom: dict = {"mtime": None, "df": None}


def load_anomalies():
    """Читає файл аномалій (перечитує, якщо він змінився). Повертає DataFrame або None."""
    if not ANOMALIES_FILE.exists():
        _anom.update(mtime=None, df=None)
        return None
    mtime = ANOMALIES_FILE.stat().st_mtime
    if _anom["mtime"] != mtime:
        df = pd.read_parquet(ANOMALIES_FILE)
        # epoch у секундах незалежно від точності часу в файлі
        df["t0"] = (pd.to_datetime(df["t_from"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
        df["t1"] = (pd.to_datetime(df["t_to"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
        _anom.update(mtime=mtime, df=df.sort_values("t0").reset_index(drop=True))
    return _anom["df"]


@app.get("/api/anomalies/info")
def anomalies_info():
    df = load_anomalies()
    if df is None or df.empty:
        return {"available": False}
    return {"available": True, "count": int(len(df)), "from": float(df["t0"].min()),
            "to": float(df["t1"].max()), "synthetic": bool(df["is_synthetic"].any())}


@app.get("/api/anomalies")
def anomalies(ts: float, linger_s: float = ANOMALY_LINGER_S):
    df = load_anomalies()
    if df is None:
        return {"type": "FeatureCollection", "features": [], "meta": {"count": 0, "available": False}}
    sub = df[(df["t0"] <= ts) & (df["t1"] + linger_s >= ts)]
    feats = []
    for r in sub.itertuples():
        coords = json.loads(r.geometry)
        feats.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "vehicle_id": r.vehicle_id, "route_id": r.route_id, "route_name": r.route_name,
                "level": r.level, "travel_s": round(float(r.travel_s)),
                "expected_s": round(float(r.expected_s)),
                "z": round(float(r.z3 if r.level == "confirmed" else r.z1), 1),
                "synthetic": bool(r.is_synthetic),
            },
        })
    return {"type": "FeatureCollection", "features": feats,
            "meta": {"count": len(feats), "available": True,
                     "synthetic": bool(sub["is_synthetic"].any()) if len(sub) else False}}


# ---------------------------------------------------------------- типи відрізків

_clu: dict = {"mtime": None, "geojson": None, "info": {"available": False}}


def load_clusters() -> dict:
    """Читає файл кластерів (перечитує, якщо він змінився) і готує GeoJSON та опис."""
    if not CLUSTERS_FILE.exists():
        _clu.update(mtime=None, geojson=None, info={"available": False})
        return _clu
    mtime = CLUSTERS_FILE.stat().st_mtime
    if _clu["mtime"] != mtime:
        df = pd.read_parquet(CLUSTERS_FILE)
        feats = [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": json.loads(r.geometry)},
            "properties": {"cluster": int(r.cluster), "label": r.label, "severity": int(r.severity),
                           "route_id": r.route_id, "route_name": r.route_name, "speed_kmh": round(float(r.speed_kmh), 1),
                           "peak_ratio": round(float(r.peak_ratio), 2)},
        } for r in df.itertuples()]
        groups = (df.groupby(["cluster", "label", "severity"]).agg(
            count=("seg_key", "size"), peak_ratio=("peak_ratio", "first")).reset_index()
            .sort_values("severity"))
        info = {"available": True, "segments": int(len(df)), "n_clusters": int(df["n_clusters"].iat[0]),
                "synthetic": bool(df["is_synthetic"].any()),
                "clusters": [{"cluster": int(g.cluster), "label": g.label, "severity": int(g.severity),
                              "count": int(g.count), "peak_ratio": round(float(g.peak_ratio), 2)}
                             for g in groups.itertuples()]}
        _clu.update(mtime=mtime, geojson={"type": "FeatureCollection", "features": feats}, info=info)
    return _clu


@app.get("/api/clusters/info")
def clusters_info():
    return load_clusters()["info"]


@app.get("/api/clusters")
def clusters():
    data = load_clusters()["geojson"]
    return data or {"type": "FeatureCollection", "features": []}


# ---------------------------------------------------------------- маршрути

@app.get("/api/routes")
def routes():
    out = [{"route_id": rid, "name": info["name"], "type": info["type"],
            "has_shapes": rid in _static.get("shapes", {})}
           for rid, info in _static.get("routes", {}).items()]
    out.sort(key=lambda r: (r["type"], r["name"]))
    return {"routes": out, "schedule": _static.get("file")}


@app.get("/api/routes/{route_id}/shapes")
def route_shapes(route_id: str):
    lines = _static.get("shapes", {}).get(route_id)
    if not lines:
        raise HTTPException(404, "для цього маршруту немає ліній у розкладі")
    return {"type": "Feature", "properties": {"route_id": route_id},
            "geometry": {"type": "MultiLineString", "coordinates": lines}}


# ---------------------------------------------------------------- PostGIS

def db_query(sql: str, params: dict) -> list[dict]:
    """Виконує запит до PostGIS і повертає рядки словниками. Без бази відповідає 503."""
    if not DATABASE_URL:
        raise HTTPException(503, "база PostGIS не підключена (змінна DATABASE_URL не задана)")
    try:
        import psycopg
        from psycopg.rows import dict_row
        with psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=5) as conn:
            return conn.execute(sql, params).fetchall()
    except ImportError:
        raise HTTPException(503, "не встановлено psycopg (pip install -r requirements-db.txt)")
    except psycopg.Error as e:
        raise HTTPException(503, f"помилка бази: {str(e).splitlines()[0]}")


@app.get("/api/db/info")
def db_info():
    rows = db_query("""SELECT (SELECT count(*) FROM stops) AS stops,
                              (SELECT count(*) FROM shapes) AS shapes,
                              (SELECT count(*) FROM vehicle_positions) AS positions,
                              (SELECT count(*) FROM anomalies) AS anomalies,
                              (SELECT count(*) FROM segment_clusters) AS clusters,
                              PostGIS_Version() AS postgis""", {})
    out = rows[0]
    try:                          # нові таблиці з'являються після повторного запуску load_postgis.py
        extra = db_query("""SELECT (SELECT count(*) FROM route_stops) AS route_stops,
                                   (SELECT count(*) FROM vehicles) AS vehicles,
                                   (SELECT count(*) FROM analytical_results) AS analytical_results,
                                   (SELECT count(*) FROM ml_results) AS ml_results""", {})
        out.update(extra[0])
    except Exception:  # noqa: BLE001
        pass
    return out


@app.get("/api/nearby")
def nearby(lat: float, lon: float, radius_m: float = 300, limit: int = 20):
    """Усе, що лежить у межах radius_m метрів від точки: зупинки, маршрути, аномалії."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise HTTPException(400, "некоректні координати")
    radius_m = min(max(radius_m, 10), 5000)
    limit = min(max(limit, 1), 100)
    pt = "ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326)::geography"
    prm = {"lat": lat, "lon": lon, "r": radius_m, "n": limit}
    stops = db_query(f"""SELECT stop_id, name, lat, lon,
                                round(ST_Distance(geom::geography, {pt})::numeric, 1)::float AS distance_m
                         FROM stops WHERE ST_DWithin(geom::geography, {pt}, %(r)s)
                         ORDER BY distance_m LIMIT %(n)s""", prm)
    routes = db_query(f"""SELECT s.route_id, coalesce(r.short_name, s.route_id) AS name,
                                 round(min(ST_Distance(s.geom::geography, {pt}))::numeric, 1)::float AS distance_m
                          FROM shapes s LEFT JOIN routes r USING (route_id)
                          WHERE ST_DWithin(s.geom::geography, {pt}, %(r)s)
                          GROUP BY s.route_id, r.short_name ORDER BY distance_m, name LIMIT %(n)s""", prm)
    anomalies = db_query(f"""SELECT route_name, level, t_from, round(travel_s::numeric)::int AS travel_s,
                                    round(expected_s::numeric)::int AS expected_s, is_synthetic
                             FROM anomalies WHERE ST_DWithin(geom::geography, {pt}, %(r)s)
                             ORDER BY t_from DESC LIMIT %(n)s""", prm)
    for a in anomalies:
        a["t_from"] = a["t_from"].isoformat() if a["t_from"] else None
    return {"center": {"lat": lat, "lon": lon}, "radius_m": radius_m,
            "stops": stops, "routes": routes, "anomalies": anomalies}


@app.get("/api/stops/{stop_id}/vehicles")
def stop_vehicles(stop_id: str, radius_m: float = 50, minutes: float = 60):
    """Машини, зафіксовані ближче radius_m до зупинки за останні minutes хвилин (за записами в базі)."""
    radius_m = min(max(radius_m, 5), 1000)
    rows = db_query("""SELECT p.vehicle_id, p.route_id, p.ts,
                              round(ST_Distance(p.geom::geography, s.geom::geography)::numeric, 1)::float AS distance_m
                       FROM stops s JOIN vehicle_positions p
                         ON ST_DWithin(p.geom::geography, s.geom::geography, %(r)s)
                       WHERE s.stop_id = %(id)s
                         AND p.ts >= (SELECT max(ts) FROM vehicle_positions) - %(m)s * interval '1 minute'
                       ORDER BY p.ts DESC LIMIT 200""", {"id": stop_id, "r": radius_m, "m": minutes})
    for r in rows:
        r["ts"] = r["ts"].isoformat()
    return {"stop_id": stop_id, "radius_m": radius_m, "vehicles": rows}


# ---------------------------------------------------------------- прогноз прибуття

try:
    from backend.eta_service import EtaService
except ImportError:          # запуск без пакета backend (з каталогу backend)
    from eta_service import EtaService

_eta = EtaService(DATA, Path(os.environ["ETA_MODEL"]) if os.environ.get("ETA_MODEL") else None)


HISTORY_WINDOW_S = 1500         # скільки попередніх знімків використовується для відновлення проїзду зупинок
HISTORY_STEP_S = 20             # мінімальний крок між використаними знімками
_snap_cache: dict = {}


def snapshot_positions(path: Path, t: float) -> dict:
    """Компактний вміст знімка: {vehicle_id: (trip_id, lon, lat, момент позиції)}; результат кешується."""
    hit = _snap_cache.get(path)
    if hit is None:
        feats, _ = parse_vehicles(gzip.decompress(path.read_bytes()), 300, now=float(t))
        hit = {str(f["properties"]["vehicle_id"]): (f["properties"].get("trip_id"), *f["geometry"]["coordinates"],
                                                      t - float(f["properties"].get("age_s") or 0.0))
               for f in feats}
        if len(_snap_cache) > 300:
            _snap_cache.pop(next(iter(_snap_cache)))
        _snap_cache[path] = hit
    return hit


def vehicle_history(vehicle_id: str, trip_id: str | None, now: float) -> list:
    """Попередні позиції машини на тому ж рейсі за знімками колектора: [(епоха, lon, lat), ...]."""
    times, paths = snapshot_index()
    if not times or not trip_id:
        return []
    lo = bisect.bisect_left(times, now - HISTORY_WINDOW_S)
    hi = bisect.bisect_left(times, now)           # знімок у момент now сам дає поточну позицію
    out, last = [], None
    for j in range(lo, hi):
        if last is not None and times[j] - last < HISTORY_STEP_S:
            continue
        last = times[j]
        try:
            rec = snapshot_positions(paths[j], times[j]).get(vehicle_id)
        except Exception:  # noqa: BLE001  — пошкоджений знімок пропускається
            continue
        if rec and rec[0] == trip_id:
            out.append((rec[3], rec[1], rec[2]))
    return out


@app.get("/api/eta/status")
def eta_status():
    return _eta.status()


@app.get("/api/eta/{vehicle_id}")
def eta(vehicle_id: str, ts: float | None = None, stops: int = 6):
    """Прогноз прибуття на наступні зупинки. Без ts береться поточний потік, із ts знімок відтворення."""
    stops = max(1, min(stops, 12))
    if ts is None:
        raw, _, _ = get_feed_bytes()
        now = time.time()
        feats, _ = parse_vehicles(raw, 300) if raw else ([], None)
    else:
        resp = replay_vehicles(ts, 300)
        if isinstance(resp, JSONResponse):
            return resp
        feats, now = resp["features"], ts
    hit = next((f for f in feats if str(f["properties"]["vehicle_id"]) == vehicle_id), None)
    if hit is None:
        return JSONResponse({"available": False, "reason": "машини немає в потоці"}, status_code=404)
    lon, lat = hit["geometry"]["coordinates"]
    props = hit["properties"]
    hist = vehicle_history(vehicle_id, props.get("trip_id"), now)
    return _eta.predict({**props, "lon": lon, "lat": lat}, now, stops, history=hist)


@app.get("/api/data/gtfs-validation")
def gtfs_validation():
    path = DATA / "parquet" / "static" / "gtfs_validation.json"
    if not path.exists():
        raise HTTPException(404, "Немає звіту. Створити: python scripts/validate_gtfs.py --data data")
    return json.loads(path.read_text(encoding="utf-8"))


MODEL_FILES = {
    "clusters": ("clusters", "method_comparison.json"),
    "anomalies": ("anomalies", "method_comparison.json"),
    "anomaly_benchmark": ("anomalies", "benchmark.json"),
    "eta": ("eta", "eta_comparison.json"),
}
MODELS_DIR = Path(os.environ.get("MODELS_DIR", DATA / "parquet"))


@app.get("/api/models")
def models():
    """Результати порівняння методів. Відсутній файл дає null, а не помилку: вкладка покаже підказку."""
    out = {}
    for key, (folder, name) in MODEL_FILES.items():
        path = MODELS_DIR / folder / name
        out[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    out["eta_status"] = _eta.status()
    return out


@app.get("/api/health")
def health():
    path, mtime = latest_snapshot()
    out = {"snapshot_age_s": round(time.time() - mtime, 1) if mtime else None,
           "collector_alive": bool(mtime and time.time() - mtime <= STALE_S),
           "schedule": _static.get("file"), "routes": len(_static.get("routes", {}))}
    hf = DATA / "health.json"
    if hf.exists():
        try:
            out["collector"] = json.loads(hf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            out["collector"] = "не вдалося прочитати health.json"
    return out


# ---------------------------------------------------------------- сторінка

@app.get("/")
def index():
    # no-store: після оновлення файлів браузер не показує стару збережену сторінку
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/dashboard")
def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html", headers={"Cache-Control": "no-store"})


try:
    from backend.analytics_routes import make_router
except ImportError:          # запуск без пакета backend (з каталогу backend)
    from analytics_routes import make_router

ANALYTICS_DIR = Path(os.environ.get("ANALYTICS_DIR", DATA / "parquet" / "analytics"))
SPEED_ANALYTICS_DIR = Path(os.environ.get("SPEED_ANALYTICS_DIR", ANALYTICS_DIR))
app.include_router(make_router(ANALYTICS_DIR, SPEED_ANALYTICS_DIR))

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")