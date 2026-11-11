#!/usr/bin/env python3
"""Завантаження даних проєкту в базу PostGIS.

Джерела (каталог --data):
  static/index.json + ZIP розкладу        -> routes, stops, shapes (повністю замінюються);
  parquet/matched/*.parquet               -> vehicle_positions (дописуються, дублі пропускаються);
  anomalies/anomalies.parquet             -> anomalies (замінюються);
  clusters/segments_geo.parquet           -> segment_clusters (замінюються);
  parquet/static/shape_stops.parquet      -> route_stops (замінюються);
  vehicle_positions                       -> vehicles (перераховується з позицій);
  parquet/analytics/*.parquet|json        -> analytical_results (замінюються);
  parquet/{eta,anomalies,clusters}/*.json -> ml_results (замінюються).
Шляхи до файлів аномалій і кластерів можна задати окремо (--anomalies, --clusters), наприклад
для штучних даних. Рядки з штучних джерел мають is_synthetic = true.

Підключення береться з --dsn або змінної середовища DATABASE_URL
(формат postgresql://користувач:пароль@хост:порт/база). Схема з db/schema.sql створюється
автоматично, якщо її ще немає.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analytics"))
from route_kind import resolve_type  # noqa: E402

DEFAULT_DSN = "postgresql://transport:transport@localhost:5432/transport"


def latest_static_zip(data: Path) -> Path | None:
    index = data / "static" / "index.json"
    if not index.exists():
        return None
    versions = json.loads(index.read_text(encoding="utf-8")).get("versions", [])
    return data / "static" / versions[-1]["file"] if versions else None


def read_csv(z: zipfile.ZipFile, name: str) -> pd.DataFrame | None:
    if name not in z.namelist():
        return None
    with z.open(name) as fh:
        return pd.read_csv(fh, dtype=str, encoding="utf-8-sig")


def copy_df(cur, table: str, df: pd.DataFrame, columns: list[str]) -> None:
    """Швидке завантаження таблиці через COPY."""
    buf = io.StringIO()
    df[columns].to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
        while chunk := buf.read(1 << 20):
            cp.write(chunk)


def load_static(cur, data: Path) -> None:
    path = latest_static_zip(data)
    if not path or not path.exists():
        print("   розклад: не знайдено, пропущено")
        return
    with zipfile.ZipFile(path) as z:
        routes, stops = read_csv(z, "routes.txt"), read_csv(z, "stops.txt")
        trips, shapes = read_csv(z, "trips.txt"), read_csv(z, "shapes.txt")
    cur.execute("TRUNCATE routes, stops, shapes")
    r = pd.DataFrame({"route_id": routes["route_id"],
                      "short_name": routes.get("route_short_name"),
                      "long_name": routes.get("route_long_name"),
                      "route_type": pd.array([resolve_type(t, n) for t, n in zip(
                          routes.get("route_type", pd.Series([None] * len(routes))),
                          routes.get("route_short_name", pd.Series([None] * len(routes))))], dtype="Int64")})
    copy_df(cur, "routes", r, list(r.columns))
    s = pd.DataFrame({"stop_id": stops["stop_id"], "name": stops.get("stop_name"),
                      "lon": pd.to_numeric(stops["stop_lon"]), "lat": pd.to_numeric(stops["stop_lat"])})
    s = s.dropna(subset=["lon", "lat"])
    copy_df(cur, "stops", s, list(s.columns))
    n_shapes = 0
    if shapes is not None:
        shapes["lat"] = pd.to_numeric(shapes["shape_pt_lat"])
        shapes["lon"] = pd.to_numeric(shapes["shape_pt_lon"])
        shapes["seq"] = pd.to_numeric(shapes["shape_pt_sequence"])
        shape_route = trips[["shape_id", "route_id"]].dropna().drop_duplicates("shape_id") \
            .set_index("shape_id")["route_id"].to_dict()
        rows = []
        for sid, g in shapes.groupby("shape_id"):
            g = g.sort_values("seq")
            if len(g) < 2:
                continue
            wkt = "LINESTRING(" + ",".join(f"{x:.6f} {y:.6f}" for x, y in zip(g["lon"], g["lat"])) + ")"
            rows.append((sid, shape_route.get(sid), wkt))
        cur.executemany("INSERT INTO shapes (shape_id, route_id, geom) "
                        "VALUES (%s, %s, ST_SetSRID(ST_GeomFromText(%s), 4326))",
                        [(a, b, c) for a, b, c in rows])
        n_shapes = len(rows)
    print(f"   розклад {path.name}: маршрутів {len(r)}, зупинок {len(s)}, ліній {n_shapes}")


def load_positions(cur, data: Path) -> None:
    files = sorted((data / "parquet" / "matched").glob("*.parquet"))
    if not files:
        print("   позиції: немає parquet/matched, пропущено")
        return
    cur.execute("""CREATE TEMP TABLE pos_stage (vehicle_id text, ts timestamptz, route_id text,
                   trip_id text, shape_id text, state text, lon double precision,
                   lat double precision, speed_mps real, bearing real) ON COMMIT DROP""")
    total = 0
    for f in files:
        df = pd.read_parquet(f)
        ts = df["vehicle_ts"]
        ts = pd.to_datetime(ts, unit="s", utc=True) if pd.api.types.is_numeric_dtype(ts) \
            else pd.to_datetime(ts, utc=True)
        def col(*names):
            """Перша наявна колонка з переліку, інакше порожні значення."""
            for n in names:
                if n in df:
                    return df[n]
            return pd.Series([None] * len(df), index=df.index)

        out = pd.DataFrame({
            "vehicle_id": df["vehicle_id"], "ts": ts.dt.strftime("%Y-%m-%d %H:%M:%S+00"),
            "route_id": col("route_used", "route_id"), "trip_id": col("trip_id"),
            "shape_id": col("shape_id"), "state": col("state"), "lon": df["lon"], "lat": df["lat"],
            "speed_mps": col("speed_mps"), "bearing": col("bearing")}
        ).dropna(subset=["vehicle_id", "ts", "lon", "lat"])
        copy_df(cur, "pos_stage", out, list(out.columns))
        total += len(out)
    cur.execute("""INSERT INTO vehicle_positions (vehicle_id, ts, route_id, trip_id, shape_id, state,
                   lon, lat, speed_mps, bearing)
                   SELECT DISTINCT ON (vehicle_id, ts) * FROM pos_stage
                   ON CONFLICT DO NOTHING""")
    print(f"   позиції: прочитано {total}, нових записано {cur.rowcount}")


def _line_wkt(coords_json: str) -> str:
    pts = json.loads(coords_json)
    return "LINESTRING(" + ",".join(f"{x} {y}" for x, y in pts) + ")"


def load_geo_table(cur, path: Path, table: str, columns: list[str], title: str) -> None:
    if not path.exists():
        print(f"   {title}: файлу {path} немає, пропущено")
        return
    df = pd.read_parquet(path)
    cur.execute(f"TRUNCATE {table}")
    if df.empty:
        print(f"   {title}: порожньо")
        return
    for c in ("t_from", "t_to"):
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00")
    if "is_synthetic" not in df:
        df["is_synthetic"] = False
    df["wkt"] = df["geometry"].map(_line_wkt)
    cols = [c for c in columns if c in df.columns]
    stage = f"{table}_stage"
    cur.execute(f"CREATE TEMP TABLE {stage} AS SELECT {', '.join(cols)}, NULL::text AS wkt "
                f"FROM {table} WITH NO DATA")
    copy_df(cur, stage, df, cols + ["wkt"])
    cur.execute(f"INSERT INTO {table} ({', '.join(cols)}, geom) "
                f"SELECT {', '.join(cols)}, ST_SetSRID(ST_GeomFromText(wkt), 4326) FROM {stage}")
    cur.execute(f"DROP TABLE {stage}")
    print(f"   {title}: записано {len(df)}" + (" (ШТУЧНІ)" if df["is_synthetic"].any() else ""))


# ---------------------------------------------------------------- довідкові й результатні таблиці

def load_route_stops(cur, data: Path) -> None:
    path = data / "parquet" / "static" / "shape_stops.parquet"
    if not path.exists():
        print("   route_stops: немає shape_stops.parquet (python processing/build_shape_stops.py), пропущено")
        return
    df = pd.read_parquet(path)
    cur.execute("TRUNCATE route_stops")
    out = pd.DataFrame({"route_id": df["route_id"], "shape_id": df["shape_id"], "stop_seq": df["stop_idx"],
                        "stop_id": df["stop_id"], "along_m": df.get("along_m"), "seg_len_m": df.get("seg_len_m"),
                        "n_trips": df.get("n_trips")}).dropna(subset=["route_id", "shape_id", "stop_id"])
    out = out.drop_duplicates(["shape_id", "stop_seq"])
    copy_df(cur, "route_stops", out, list(out.columns))
    print(f"   route_stops: записано {len(out)}")


def build_vehicles(cur) -> None:
    """Довідник машин перераховується з усіх позицій, що є в базі."""
    cur.execute("TRUNCATE vehicles")
    cur.execute("""INSERT INTO vehicles (vehicle_id, first_seen, last_seen, n_positions, n_days, n_routes, main_route_id)
                   SELECT vehicle_id, min(ts), max(ts), count(*),
                          count(DISTINCT (ts AT TIME ZONE 'Europe/Kyiv')::date),
                          count(DISTINCT route_id), mode() WITHIN GROUP (ORDER BY route_id)
                   FROM vehicle_positions GROUP BY vehicle_id""")
    print(f"   vehicles: записано {cur.rowcount}")


def _num(v):
    """Скінченне число або None (NaN, нескінченність, нечислове)."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _mtime(path: Path) -> str:
    return pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S+00")


def _flatten(prefix: str, obj, out: list) -> None:
    """Вкладений словник зводиться до пар (назва показника, число); назви з'єднуються крапкою."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif _num(obj) is not None:
        out.append((prefix, _num(obj)))


def _table_rows(path: Path, entity_type: str, id_col: str, skip: set, synthetic_col="is_synthetic") -> list:
    """Рядки analytical_results із таблиці: кожна числова колонка дає окремий показник."""
    df = pd.read_parquet(path)
    ts, rows = _mtime(path), []
    syn = df[synthetic_col].astype(bool) if synthetic_col in df else pd.Series(False, index=df.index)
    metrics = [c for c in df.columns if c not in skip and c != id_col and c != synthetic_col
               and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    for c in metrics:
        for eid, val, sy in zip(df[id_col], df[c], syn):
            v = _num(val)
            if v is not None:
                rows.append((path.stem, entity_type, str(eid), c, None, v, bool(sy), ts))
    return rows


def _profile_rows(path: Path, key: str, label, metrics=("speed_kmh", "n_obs")) -> list:
    """Профілі за годиною або днем тижня: період описує годину або день, а показники беруться зі списку metrics."""
    df = pd.read_parquet(path)
    ts, rows = _mtime(path), []
    syn = df["is_synthetic"].astype(bool) if "is_synthetic" in df else pd.Series(False, index=df.index)
    for r, sy in zip(df.to_dict("records"), syn):
        scope = str(r["scope"])
        etype, eid = ("network", "all") if scope == "network" else ("route", scope)
        for metric in metrics:
            v = _num(r.get(metric))
            if v is not None:
                rows.append((path.stem, etype, eid, metric, label(r), v, bool(sy), ts))
    return rows


def load_analytics(cur, folder: Path) -> None:
    if not folder.exists():
        print(f"   analytical_results: каталогу {folder} немає, пропущено")
        return
    rows = []
    for name, etype, idc, skip in (("route_stats", "route", "route_id", {"route_type"}),
                                   ("route_speeds", "route", "route_id", set()),
                                   ("nodes", "node", "node_id", {"lon", "lat"}),
                                   ("bunching_routes", "route", "route_id", {"cluster"}),
                                   ("bunching_stops", "stop", "stop_id", {"lon", "lat"}),
                                   ("punctuality_routes", "route", "route_id", set()),
                                   ("punctuality_stops", "stop", "stop_id", set()),
                                   ("load_routes", "route", "route_id", set()),
                                   ("district_problems", "district", "district", set())):
        p = folder / f"{name}.parquet"
        if p.exists():
            rows += _table_rows(p, etype, idc, skip)
    for name, label in (("hourly_profile", lambda r: ("вихідні " if r.get("is_weekend") else "будні ") + f"{int(r['hour']):02d}"),
                        ("weekday_profile", lambda r: f"день {int(r['weekday'])}")):
        p = folder / f"{name}.parquet"
        if p.exists():
            rows += _profile_rows(p, name, label)
    hour_label = lambda r: ("вихідні " if r.get("is_weekend") else "будні ") + f"{int(r['hour']):02d}"  # noqa: E731
    for name, metrics in (("punctuality_hourly", ("median_delay_s", "share_late", "share_early", "n_obs")),
                          ("load_hourly", ("sched_trips_active", "sched_trips_started", "load_index",
                                           "obs_vehicles", "obs_speed_kmh", "speed_index"))):
        p = folder / f"{name}.parquet"
        if p.exists():
            rows += _profile_rows(p, name, hour_label, metrics)
    for name in ("coverage_summary", "bunching_summary", "punctuality_summary", "district_summary"):
        p = folder / f"{name}.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        syn = bool(obj.get("synthetic", False))
        by_hour = obj.pop("by_hour", None) if isinstance(obj, dict) else None
        flat = []
        _flatten("", obj, flat)
        rows += [(name, "network", "all", m, None, v, syn, _mtime(p)) for m, v in flat]
        for h, d in (by_hour or {}).items():
            for m, v in d.items():
                if _num(v) is not None:
                    rows.append((name, "network", "all", m, f"година {int(h):02d}", _num(v), syn, _mtime(p)))
    cur.execute("TRUNCATE analytical_results")
    if not rows:
        print("   analytical_results: результатів аналітики немає")
        return
    df = pd.DataFrame(rows, columns=["source", "entity_type", "entity_id", "metric", "period", "value",
                                     "is_synthetic", "computed_at"])
    copy_df(cur, "analytical_results", df, list(df.columns))
    print(f"   analytical_results: записано {len(df)}" + (" (є ШТУЧНІ)" if df["is_synthetic"].any() else ""))


def _ml_rows(models: Path) -> list:
    """Рядки ml_results із JSON-файлів порівняння методів: (task, method, scope, metric, value, params, synthetic, ts)."""
    rows = []

    def read(folder, name):
        p = models / folder / name
        return (json.loads(p.read_text(encoding="utf-8")), _mtime(p)) if p.exists() else (None, None)

    d, ts = read("clusters", "method_comparison.json")
    if d:
        syn = bool(d.get("synthetic"))
        for level in ("segments", "routes"):
            part = d.get(level) or {}
            for method in ("kmeans", "dbscan"):
                r = part.get(method)
                if not r or r.get("found") is False:
                    continue
                params = {**(r.get("params") or {}), "objects": part.get("objects"), "features": part.get("features")}
                for m in ("clusters", "noise_share", "silhouette", "davies_bouldin", "stability_ari", "ari_truth"):
                    if _num(r.get(m)) is not None:
                        rows.append(("clustering", method, level, m, _num(r[m]), params, syn, ts))
    d, ts = read("anomalies", "method_comparison.json")
    if d:
        syn, params = bool(d.get("synthetic")), {"budget": d.get("budget"), "tested": d.get("tested")}
        for method, r in (d.get("methods") or {}).items():
            for m, v in r.items():
                if _num(v) is not None:
                    rows.append(("anomalies", method, "injected", m, _num(v), params, syn, ts))
    d, ts = read("anomalies", "benchmark.json")
    if d:
        syn = bool(d.get("synthetic_background"))
        params = {k: d.get(k) for k in ("repeats", "budget_share", "events_per_repeat")}
        for method, r in (d.get("methods") or {}).items():
            for m, v in r.items():
                if isinstance(v, dict):
                    for stat in ("mean", "std"):
                        if _num(v.get(stat)) is not None:
                            rows.append(("anomaly_benchmark", method, "benchmark",
                                         m if stat == "mean" else m + "_std", _num(v[stat]), params, syn, ts))
    d, ts = read("eta", "eta_comparison.json")
    if d:
        syn = bool(d.get("synthetic"))
        params = {k: d.get(k) for k in ("train_examples", "test_examples", "schedule")}
        scopes = {"all": d.get("overall") or {}}
        scopes.update({f"h={h}": r for h, r in (d.get("by_horizon") or {}).items()})
        for scope, methods in scopes.items():
            for method, r in methods.items():
                for m, v in r.items():
                    if _num(v) is not None:
                        rows.append(("eta", method, scope, m, _num(v), params, syn, ts))
        if _num(d.get("gain_vs_schedule_pct")) is not None:
            rows.append(("eta", "Бустинг", "all", "gain_vs_schedule_pct", _num(d["gain_vs_schedule_pct"]), params, syn, ts))
        for feat, v in (d.get("importance") or {}).items():
            if _num(v) is not None:
                rows.append(("eta", "Бустинг", "all", f"importance:{feat}", _num(v), params, syn, ts))
    return rows


def load_ml(cur, models: Path) -> None:
    rows = _ml_rows(models)
    cur.execute("TRUNCATE ml_results")
    if not rows:
        print("   ml_results: файлів порівняння методів немає, пропущено")
        return
    df = pd.DataFrame(rows, columns=["task", "method", "scope", "metric", "value", "params", "is_synthetic", "computed_at"])
    df["params"] = df["params"].map(lambda p: json.dumps(p, ensure_ascii=False))
    copy_df(cur, "ml_results", df, list(df.columns))
    tasks = ", ".join(f"{t} {n}" for t, n in df["task"].value_counts().items())
    print(f"   ml_results: записано {len(df)} ({tasks})" + (" (є ШТУЧНІ)" if df["is_synthetic"].any() else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description="Завантаження даних у PostGIS")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL", DEFAULT_DSN))
    ap.add_argument("--anomalies", help="файл аномалій (за замовчуванням <data>/anomalies/anomalies.parquet)")
    ap.add_argument("--clusters", help="файл кластерів (за замовчуванням <data>/clusters/segments_geo.parquet)")
    ap.add_argument("--analytics", help="каталог результатів аналітики (за замовчуванням <data>/parquet/analytics)")
    ap.add_argument("--models", help="каталог з eta, anomalies, clusters (за замовчуванням <data>/parquet)")
    ap.add_argument("--skip-positions", action="store_true")
    args = ap.parse_args()
    try:
        import psycopg
    except ImportError:
        print("Потрібен psycopg: pip install -r requirements-db.txt")
        return 1
    data = Path(args.data)
    try:
        conn = psycopg.connect(args.dsn)
    except psycopg.OperationalError as e:
        print(f"Не вдалося підключитися до бази: {e}")
        return 1
    with conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA.read_text(encoding="utf-8"))
            print("Завантаження в PostGIS:")
            load_static(cur, data)
            if not args.skip_positions:
                load_positions(cur, data)
            load_route_stops(cur, data)
            if not args.skip_positions:
                build_vehicles(cur)
            load_analytics(cur, Path(args.analytics) if args.analytics else data / "parquet" / "analytics")
            load_ml(cur, Path(args.models) if args.models else data / "parquet")
            load_geo_table(cur, Path(args.anomalies) if args.anomalies else data / "anomalies" / "anomalies.parquet",
                           "anomalies", ["vehicle_id", "route_id", "route_name", "shape_id", "stop_idx",
                                         "t_from", "t_to", "travel_s", "expected_s", "z1", "z3", "level",
                                         "is_synthetic"], "аномалії")
            load_geo_table(cur, Path(args.clusters) if args.clusters else data / "clusters" / "segments_geo.parquet",
                           "segment_clusters", ["seg_key", "route_id", "route_name", "cluster", "label",
                                                "severity", "peak_ratio", "speed_kmh", "is_synthetic"],
                           "кластери")
    print("Готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())