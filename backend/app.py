"""API і жива карта руху транспорту Львова.

Що віддає:
  GET /                          сторінка з картою
  GET /api/vehicles              останні позиції машин (GeoJSON)
  GET /api/routes                список маршрутів
  GET /api/routes/{id}/shapes    лінії маршруту (GeoJSON)
  GET /api/health                свіжість даних і стан колектора

Звідки беруться позиції:
  1) останній знімок колектора (data/raw/vehicle_position/…), якщо він не старіший за
     --stale секунд (STALE_S, 120 за замовчуванням);
  2) інакше потік завантажується напряму (не частіше ніж раз на 10 с).
У відповіді вказано, звідки дані й скільки їм секунд ("source", "snapshot_age_s").

Запуск з кореня проєкту:
    pip install -r requirements-backend.txt
    uvicorn backend.app:app --port 8000
    # відкрити http://127.0.0.1:8000
Налаштування через змінні середовища: DATA_DIR (data), STALE_S (120), FEED_URL.
"""
from __future__ import annotations

import gzip
from contextlib import asynccontextmanager
import json
import os
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DATA = Path(os.environ.get("DATA_DIR", "data"))
STALE_S = float(os.environ.get("STALE_S", "120"))
FEED_URL = os.environ.get("FEED_URL", "https://track.ua-gis.com/gtfs/lviv/vehicle_position")
LIVE_FETCH_MIN_S = 10.0
LVIV_BBOX = (49.70, 49.95, 23.85, 24.20)  # як у процесингу: поза Львовом не показуємо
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
            "type": int(r.route_type) if str(getattr(r, "route_type", "")).isdigit() else 3,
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
    # колектор мовчить: беремо потік напряму, але не частіше ніж раз на 10 с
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


def parse_vehicles(raw: bytes, max_age_s: float) -> tuple[list, float | None]:
    from google.transit import gtfs_realtime_pb2
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(raw)
    header_ts = feed.header.timestamp or None
    now = time.time()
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
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")