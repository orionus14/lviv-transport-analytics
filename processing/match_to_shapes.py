#!/usr/bin/env python3
"""Зіставлення позицій транспорту з геометрією маршрутів (shapes з розкладу).

Для кожної живої позиції знаходить найкращу лінію її маршруту (shape) і рахує:
  shape_dist_m      відстань від точки до лінії, метри (чим менше, тим краще);
  along_m           скільки метрів від початку лінії до проєкції точки;
  heading_diff_deg  на скільки градусів напрямок машини (bearing) відрізняється від
                    напрямку лінії в цьому місці (0 = їде вздовж лінії, 180 = проти);
  score_gap_m       наскільки друга лінія гірша за обрану (мало = важко відрізнити);
  ambiguous         True, якщо score_gap_m менше 15 м;
  matched           True, якщо shape_dist_m не більша за --max-dist.

Вибір лінії: враховується і відстань, і напрямок. Якщо машина їде проти напрямку
лінії (різниця > 90°), до її відстані додається штраф (--heading-penalty, 40 м),
тож лінія зворотного напрямку на тій самій вулиці програє. Напрямок береться до
уваги лише коли машина рухається (швидкість >= 1 м/с); для стоячих машин bearing
ненадійний, і вони лишаються неоднозначними, якщо лінії збігаються.

Маршрут беремо з route_id потоку, а якщо його немає, то з trip_id через розклад.
Тому машини з рейсом, якого немає в розкладі, теж зіставляються.

Стан машини (колонка state):
  on_route    не далі FAR_M (200 м) від лінії;
  off_moving  далі 200 м, і за ±3 хв вона змістилась на 60 м і більше (їде без маршруту:
              у депо, назад, об'їзд);
  off_parked  далі 200 м, і за ±3 хв змістилась менше ніж на 60 м (депо, стоянка).
Проміжок: підряд записи однієї машини далі 200 м; пауза понад 10 хв його розриває.
Записи не на маршруті не викидаємо, але статистику руху рахуємо лише по on_route.

Запуск:
    python processing/match_to_shapes.py --data data
    python processing/match_to_shapes.py --data data --date 2026-11-07 --max-dist 40
"""
from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

# Проєкція в метрах для Львова (UTM, зона 35N).
TRANSFORMER = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)

MIN_SPEED_MPS = 1.0      # повільніше: вважаємо, що машина стоїть, bearing не використовуємо
AMBIGUOUS_GAP_M = 15.0   # лінії ближче одна до одної за цю різницю вважаються неоднозначними
FAR_M = 200.0            # далі цього від лінії: машина вважається поза маршрутом
PARKED_SPREAD_M = 60.0   # поза маршрутом і за вікно змістилась менше за це: стоїть
PARKED_WINDOW_S = 180    # вікно ±3 хв навколо запису
RUN_BREAK_S = 600        # пауза між записами більша за це розриває проміжок "поза маршрутом"
STATES = ("on_route", "off_moving", "off_parked")

OUT_COLUMNS = [
    "vehicle_id", "vehicle_ts", "route_used", "trip_id", "trip_known", "lat", "lon",
    "speed_mps", "bearing", "shape_id", "shape_dist_m", "along_m", "shape_len_m",
    "heading_diff_deg", "alt_shape_id", "alt_dist_m", "score_gap_m", "ambiguous",
    "matched", "state",
]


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


def load_static(path: Path):
    """Читає з розкладу лінії маршрутів, зв'язок маршрут -> лінії, рейс -> маршрут."""
    with zipfile.ZipFile(path) as z:
        if "shapes.txt" not in z.namelist():
            raise SystemExit("У розкладі немає shapes.txt, зіставляти не з чим.")
        shapes = read_csv(z, "shapes.txt")
        trips = read_csv(z, "trips.txt")
        routes = read_csv(z, "routes.txt")

    for col in ("shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"):
        shapes[col] = pd.to_numeric(shapes[col])
    shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"])
    x, y = TRANSFORMER.transform(shapes["shape_pt_lon"].values, shapes["shape_pt_lat"].values)
    shapes["x"], shapes["y"] = x, y
    lines = {}
    for sid, g in shapes.groupby("shape_id", sort=False):
        if len(g) >= 2:
            lines[sid] = shapely.LineString(np.column_stack([g["x"].values, g["y"].values]))

    pairs = trips[["route_id", "shape_id"]].dropna().drop_duplicates()
    route_shapes: dict[str, list[str]] = {}
    for rid, sid in zip(pairs["route_id"], pairs["shape_id"]):
        if sid in lines:
            route_shapes.setdefault(rid, []).append(sid)
    trip_route = dict(zip(trips["trip_id"], trips["route_id"]))
    route_names = dict(zip(routes["route_id"], routes.get("route_short_name", routes["route_id"])))
    return lines, route_shapes, trip_route, route_names


def heading_at(line, along: np.ndarray, half: float = 5.0) -> np.ndarray:
    """Напрямок лінії (градуси за годинниковою стрілкою від півночі) у точках along."""
    length = line.length
    a = np.clip(along - half, 0, length)
    b = np.clip(along + half, 0, length)
    pa = shapely.line_interpolate_point(line, a)
    pb = shapely.line_interpolate_point(line, b)
    dx = shapely.get_x(pb) - shapely.get_x(pa)
    dy = shapely.get_y(pb) - shapely.get_y(pa)
    h = np.degrees(np.arctan2(dx, dy)) % 360
    h[(dx == 0) & (dy == 0)] = np.nan
    return h


def match_points(df: pd.DataFrame, lines, route_shapes, heading_penalty: float) -> pd.DataFrame:
    """Додає колонки зіставлення. df має мати lat, lon, route_used (bearing, speed_mps не обов'язкові)."""
    n = len(df)
    shape_id = np.full(n, None, dtype=object)
    alt_shape = np.full(n, None, dtype=object)
    dist = np.full(n, np.nan)
    alt_dist = np.full(n, np.nan)
    gap = np.full(n, np.nan)
    along = np.full(n, np.nan)
    length = np.full(n, np.nan)
    hdiff = np.full(n, np.nan)

    bearing = (pd.to_numeric(df["bearing"], errors="coerce").to_numpy(float)
               if "bearing" in df else np.full(n, np.nan))
    speed = (pd.to_numeric(df["speed_mps"], errors="coerce").to_numpy(float)
             if "speed_mps" in df else np.full(n, np.nan))
    use_heading = ~np.isnan(bearing) & (np.isnan(speed) | (speed >= MIN_SPEED_MPS))

    x, y = TRANSFORMER.transform(df["lon"].values, df["lat"].values)
    pts = shapely.points(x, y)

    for rid, idx in df.groupby("route_used").indices.items():
        ids = route_shapes.get(rid)
        if not ids:
            continue
        p = pts[idx]
        m, k = len(idx), len(ids)
        cols = np.arange(m)
        d = np.empty((k, m))
        al = np.empty((k, m))
        diff = np.full((k, m), np.nan)
        for j, s in enumerate(ids):
            d[j] = shapely.distance(lines[s], p)
            al[j] = shapely.line_locate_point(lines[s], p)
            h = heading_at(lines[s], al[j])
            diff[j] = np.abs((bearing[idx] - h + 180) % 360 - 180)
        use = use_heading[idx]
        penalty = np.where(use & (diff > 90), heading_penalty, 0.0)
        score = d + penalty
        order = np.argsort(score, axis=0, kind="stable")
        best = order[0]
        ids_arr = np.array(ids, dtype=object)
        lens = np.array([lines[s].length for s in ids])
        shape_id[idx] = ids_arr[best]
        dist[idx] = d[best, cols]
        along[idx] = al[best, cols]
        length[idx] = lens[best]
        hdiff[idx] = np.where(use, diff[best, cols], np.nan)
        if k > 1:
            second = order[1]
            gap[idx] = score[second, cols] - score[best, cols]
            alt_shape[idx] = ids_arr[second]
            alt_dist[idx] = d[second, cols]

    out = df.copy()
    out["shape_id"], out["alt_shape_id"] = shape_id, alt_shape
    out["shape_dist_m"], out["alt_dist_m"] = dist, alt_dist
    out["along_m"], out["shape_len_m"] = along, length
    out["heading_diff_deg"], out["score_gap_m"] = hdiff, gap
    return out


def classify_state(df: pd.DataFrame) -> pd.Series:
    """Стан кожного запису: on_route / off_moving / off_parked (див. опис угорі)."""
    state = np.full(len(df), "on_route", dtype=object)
    far = (df["shape_dist_m"] > FAR_M).to_numpy()
    if not far.any():
        return pd.Series(state, index=df.index)
    x, y = TRANSFORMER.transform(df["lon"].values, df["lat"].values)
    ts = df["vehicle_ts"]
    if pd.api.types.is_numeric_dtype(ts):
        t = ts.to_numpy(float)
    else:
        t = (pd.to_datetime(ts, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
             ).dt.total_seconds().to_numpy()
    work = pd.DataFrame({"i": np.arange(len(df)), "v": df["vehicle_id"].to_numpy(),
                         "t": t, "x": x, "y": y})[far].sort_values(["v", "t"])
    new_run = (work["v"] != work["v"].shift()) | (work["t"].diff() > RUN_BREAK_S)
    work["run"] = new_run.cumsum()
    # Кожен запис оцінюємо за вікном ±PARKED_WINDOW_S у межах свого проміжку:
    # якщо за вікно машина змістилась менше PARKED_SPREAD_M, вона стоїть.
    labels = np.empty(len(work), dtype=object)
    pos = 0
    for _, g in work.groupby("run", sort=False):
        tt, xx, yy = g["t"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy()
        lo = np.searchsorted(tt, tt - PARKED_WINDOW_S, side="left")
        hi = np.searchsorted(tt, tt + PARKED_WINDOW_S, side="right")
        for k in range(len(g)):
            sx, sy = xx[lo[k]:hi[k]], yy[lo[k]:hi[k]]
            spread = max(sx.max() - sx.min(), sy.max() - sy.min())
            labels[pos + k] = "off_parked" if spread < PARKED_SPREAD_M else "off_moving"
        pos += len(g)
    state[work["i"].to_numpy()] = labels
    return pd.Series(state, index=df.index)


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "н/д"


def report(df: pd.DataFrame, route_names: dict, max_dist: float) -> None:
    n_input = len(df)
    has_route = df["route_used"].notna()
    has_shape = df["shape_id"].notna()
    d = df.loc[has_shape, "shape_dist_m"]
    print(f"   живих записів з коректними координатами: {n_input}")
    print(f"   без маршруту: {pct((~has_route).sum(), n_input)}; "
          f"маршрут є, але для нього немає ліній: {pct((has_route & ~has_shape).sum(), n_input)}")
    if d.empty:
        return
    print(f"   відстань до лінії, м: медіана {d.median():.1f}, 90% {d.quantile(.9):.1f}, "
          f"99% {d.quantile(.99):.1f}")
    print(f"   не далі ніж 25 м: {pct((d <= 25).sum(), len(d))}; "
          f"не далі ніж {max_dist:.0f} м (matched): {pct((d <= max_dist).sum(), len(d))}")

    ok = has_shape & (df["shape_dist_m"] <= max_dist)
    print(f"   напрямок використано у {pct(df.loc[ok, 'heading_diff_deg'].notna().sum(), ok.sum())} "
          f"зіставлених записів (решта: машина стоїть або немає bearing)")
    print(f"   неоднозначних (різниця між лініями < {AMBIGUOUS_GAP_M:.0f} м): "
          f"{pct(df.loc[ok, 'ambiguous'].sum(), ok.sum())}")
    hd = df.loc[ok, "heading_diff_deg"].dropna()
    if len(hd):
        print(f"   рух проти напрямку обраної лінії (>90°): {pct((hd > 90).sum(), len(hd))} "
              f"із {len(hd)} записів із напрямком")

    for known, label in ((True, "рейс є в розкладі"), (False, "рейсу немає в розкладі")):
        sub = df.loc[has_shape & (df["trip_known"] == known), "shape_dist_m"]
        if len(sub):
            print(f"   {label}: записів {len(sub)}, медіана {sub.median():.1f} м, "
                  f"у межах {max_dist:.0f} м: {pct((sub <= max_dist).sum(), len(sub))}")

    st = df.loc[has_shape, "state"].value_counts()
    print("   стан машин: " + ", ".join(
        f"{k} {pct(st.get(k, 0), has_shape.sum())} ({st.get(k, 0)})" for k in STATES))
    for k in ("off_moving", "off_parked"):
        sub = df[has_shape & (df["state"] == k)]
        if len(sub):
            top = (sub.groupby("vehicle_id").size().sort_values(ascending=False).head(3))
            print(f"     {k}: {len(sub)} записів у {sub['vehicle_id'].nunique()} машин; "
                  f"найбільше: " + ", ".join(f"{v} ({n})" for v, n in top.items()))

    far = df[has_shape & (df["shape_dist_m"] > FAR_M)]
    print(f"   далі {FAR_M:.0f} м від лінії: {len(far)} записів у {far['vehicle_id'].nunique()} машин")
    if len(far):
        per_vehicle = far.groupby("vehicle_id").agg(
            n=("vehicle_id", "size"), route=("route_used", lambda s: s.mode().iat[0]))
        per_vehicle = per_vehicle.sort_values("n", ascending=False)
        print("   найбільше таких записів у машин: " + ", ".join(
            f"{vid} (маршрут {route_names.get(r.route, r.route)}, {r.n})"
            for vid, r in per_vehicle.head(5).iterrows()))
        print(f"   10 найгірших машин дають {pct(per_vehicle['n'].head(10).sum(), len(far))} "
              f"цих записів")

    on = df[has_shape & (df["state"] == "on_route")]
    by_route = (on.assign(ok=lambda t: t["shape_dist_m"] <= max_dist)
                .groupby("route_used")["ok"].agg(["size", "mean"]))
    worst = by_route[by_route["size"] >= 50].sort_values("mean").head(5)
    if len(worst):
        print("   маршрути з найгіршим зіставленням (лише записи on_route, ≥50 записів):")
        for rid, row in worst.iterrows():
            print(f"     {route_names.get(rid, rid)}: {100 * row['mean']:.0f}% у межах "
                  f"{max_dist:.0f} м із {int(row['size'])} записів")


def main() -> int:
    p = argparse.ArgumentParser(description="Зіставлення позицій з маршрутами")
    p.add_argument("--data", default="data")
    p.add_argument("--static", help="шлях до ZIP розкладу (за замовчуванням остання версія)")
    p.add_argument("--date", help="лише ця дата YYYY-MM-DD (за замовчуванням усі)")
    p.add_argument("--max-dist", type=float, default=50,
                   help="далі цієї відстані від лінії позиція не вважається зіставленою, м")
    p.add_argument("--heading-penalty", type=float, default=40,
                   help="штраф у метрах для лінії, напрямок якої протилежний до руху машини")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    data = Path(args.data)

    static = latest_static(data, args.static)
    if not static or not static.exists():
        print("Немає розкладу. Спочатку: python collector/static_loader.py --out data")
        return 1
    pos_dir = data / "parquet" / "positions"
    files = sorted(pos_dir.glob("*.parquet")) if pos_dir.exists() else []
    if args.date:
        files = [f for f in files if f.stem == args.date]
    if not files:
        print("Немає таблиць позицій. Спочатку: python processing/build_positions.py --data data")
        return 1

    lines, route_shapes, trip_route, route_names = load_static(static)
    print(f"Розклад: {static.name}: ліній маршрутів {len(lines)}, "
          f"маршрутів із лініями {len(route_shapes)}")
    out_dir = data / "parquet" / "matched"
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for f in files:
        out = out_dir / f.name
        if out.exists() and f.stem < today and not args.force:
            print(f"{f.stem}: вже оброблено, пропускаю (--force щоб перебудувати)")
            continue
        df = pd.read_parquet(f)
        df = df[df["is_live"] & df["valid_coords"]].reset_index(drop=True)
        if df.empty:
            print(f"{f.stem}: немає живих записів із коректними координатами")
            continue
        df["route_used"] = df["route_id"].where(df["route_id"].notna(),
                                                df["trip_id"].map(trip_route))
        df["trip_known"] = df["trip_id"].isin(trip_route)
        res = match_points(df, lines, route_shapes, args.heading_penalty)
        res["ambiguous"] = res["score_gap_m"] < AMBIGUOUS_GAP_M
        res["matched"] = res["shape_dist_m"] <= args.max_dist
        res["state"] = classify_state(res)
        res.loc[res["shape_dist_m"].isna(), "state"] = None
        tmp = out.with_name(out.name + ".tmp")
        res[OUT_COLUMNS].to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out)
        print(f"{f.stem}: збережено {out} ({out.stat().st_size / 1e6:.1f} МБ)")
        report(res, route_names, args.max_dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())