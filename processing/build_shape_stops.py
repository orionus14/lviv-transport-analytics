#!/usr/bin/env python3
"""Прив'язка зупинок до ліній маршрутів: де на лінії стоїть кожна зупинка.

Для кожної лінії (shape) беремо найпоширеніший порядок зупинок серед її рейсів
і для кожної зупинки рахуємо along_m: скільки метрів від початку лінії до місця,
найближчого до зупинки. Відрізок між сусідніми зупинками = різниця їхніх along_m.

Лінія може йти двічі повз одне місце (петля). Тому кожну наступну зупинку шукаємо
лише далі за попередню, а не по всій лінії. Якщо зупинка лежить далі за 60 м від лінії
або порядок довелося виправляти, це позначається в колонках dist_to_line_m та fixed.

Результат: data/parquet/static/shape_stops.parquet
  shape_id, route_id, stop_idx, stop_id, stop_name, along_m, dist_to_line_m,
  seg_len_m (до наступної зупинки, для останньої пусто), shape_len_m, fixed, n_trips

Запуск:
    python processing/build_shape_stops.py --data data
"""
from __future__ import annotations

import argparse
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.ops import substring

from match_to_shapes import TRANSFORMER, latest_static, load_static, read_csv

FAR_STOP_M = 60.0        # зупинка далі цього від лінії: підозріла
BACKSTEP_M = 30.0        # дозволений крок назад (шум GPS у розкладі), далі виправляємо
MIN_SEG_M = 20.0         # відрізки коротші за це показуємо у звіті


def load_stop_data(path: Path):
    with zipfile.ZipFile(path) as z:
        stops = read_csv(z, "stops.txt")
        trips = read_csv(z, "trips.txt")
        with z.open("stop_times.txt") as fh:
            st = pd.read_csv(fh, dtype=str, encoding="utf-8-sig",
                             usecols=["trip_id", "stop_id", "stop_sequence"])
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"])
    return stops, trips, st


def representative_patterns(trips: pd.DataFrame, st: pd.DataFrame):
    """Для кожної лінії: найпоширеніший порядок зупинок і скільки рейсів його мають."""
    st = st.sort_values(["trip_id", "stop_sequence"])
    seq = st.groupby("trip_id")["stop_id"].apply(tuple)
    t = trips[["trip_id", "route_id", "shape_id"]].dropna()
    t = t[t["trip_id"].isin(seq.index)]
    t = t.assign(pattern=t["trip_id"].map(seq))
    result = {}
    for sid, g in t.groupby("shape_id"):
        cnt = Counter(g["pattern"])
        pattern, n = cnt.most_common(1)[0]
        route = g["route_id"].mode().iat[0]
        result[sid] = (route, pattern, n, len(g))
    return result


def place_stops(line, xs: np.ndarray, ys: np.ndarray):
    """Послідовно знаходить along для зупинок так, щоб порядок на лінії не йшов назад."""
    n = len(xs)
    along = np.empty(n)
    dist = np.empty(n)
    fixed = np.zeros(n, dtype=bool)
    prev = 0.0
    length = line.length
    for i in range(n):
        pt = shapely.points(xs[i], ys[i])
        a = float(shapely.line_locate_point(line, pt))
        d = float(shapely.distance(line, pt))
        if a < prev - BACKSTEP_M and prev < length - 1:
            # Повний пошук дав місце раніше за попередню зупинку: шукаємо лише далі.
            tail = substring(line, prev, length)
            a2 = prev + float(shapely.line_locate_point(tail, pt))
            d2 = float(shapely.distance(tail, pt))
            a, d, fixed[i] = a2, d2, True
        a = max(a, prev) if a < prev else a
        along[i], dist[i] = a, d
        prev = a
    return along, dist, fixed


def main() -> int:
    p = argparse.ArgumentParser(description="Прив'язка зупинок до ліній маршрутів")
    p.add_argument("--data", default="data")
    p.add_argument("--static", help="шлях до ZIP розкладу (за замовчуванням остання версія)")
    args = p.parse_args()
    data = Path(args.data)

    static = latest_static(data, args.static)
    if not static or not static.exists():
        print("Немає розкладу. Спочатку: python collector/static_loader.py --out data")
        return 1
    lines, route_shapes, trip_route, route_names = load_static(static)
    stops, trips, st = load_stop_data(static)
    stops = stops.set_index("stop_id")
    sx, sy = TRANSFORMER.transform(pd.to_numeric(stops["stop_lon"]).values,
                                   pd.to_numeric(stops["stop_lat"]).values)
    stop_xy = dict(zip(stops.index, zip(sx, sy)))
    names = stops["stop_name"].to_dict() if "stop_name" in stops else {}

    patterns = representative_patterns(trips, st)
    rows = []
    skipped = 0
    for shape_id, (route, pattern, n_same, n_trips) in patterns.items():
        if shape_id not in lines:
            skipped += 1
            continue
        ids = [s for s in pattern if s in stop_xy]
        if len(ids) < 2:
            skipped += 1
            continue
        xs = np.array([stop_xy[s][0] for s in ids])
        ys = np.array([stop_xy[s][1] for s in ids])
        line = lines[shape_id]
        along, dist, fixed = place_stops(line, xs, ys)
        seg = np.append(np.diff(along), np.nan)
        for i, sid in enumerate(ids):
            rows.append((shape_id, route, i, sid, names.get(sid), along[i], dist[i],
                         seg[i], line.length, bool(fixed[i]), n_same))
    out = pd.DataFrame(rows, columns=[
        "shape_id", "route_id", "stop_idx", "stop_id", "stop_name", "along_m",
        "dist_to_line_m", "seg_len_m", "shape_len_m", "fixed", "n_trips"])

    out_dir = data / "parquet" / "static"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "shape_stops.parquet"
    tmp = target.with_name(target.name + ".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)

    print(f"Розклад: {static.name}")
    print(f"Збережено {target}: ліній з зупинками {out['shape_id'].nunique()}, "
          f"записів зупинок {len(out)}, ліній пропущено {skipped}")
    d = out["dist_to_line_m"]
    print(f"   зупинка від лінії, м: медіана {d.median():.1f}, 90% {d.quantile(.9):.1f}, "
          f"макс {d.max():.0f}")
    far = out[d > FAR_STOP_M]
    print(f"   далі {FAR_STOP_M:.0f} м від лінії: {len(far)} зупинок "
          f"({100 * len(far) / len(out):.1f}%) у {far['shape_id'].nunique()} ліній")
    print(f"   порядок довелося виправляти: {int(out['fixed'].sum())} зупинок у "
          f"{out.loc[out['fixed'], 'shape_id'].nunique()} ліній")
    seg = out["seg_len_m"].dropna()
    print(f"   довжина відрізка між зупинками, м: медіана {seg.median():.0f}, "
          f"10% {seg.quantile(.1):.0f}, 90% {seg.quantile(.9):.0f}, макс {seg.max():.0f}")
    print(f"   відрізків коротших за {MIN_SEG_M:.0f} м: {int((seg < MIN_SEG_M).sum())}; "
          f"довших за 1500 м: {int((seg > 1500).sum())}")
    if len(far):
        worst = far.sort_values("dist_to_line_m", ascending=False).head(5)
        print("   найдальші від лінії зупинки:")
        for _, r in worst.iterrows():
            print(f"     маршрут {route_names.get(r.route_id, r.route_id)}, зупинка "
                  f"{r.stop_id} ({r.stop_name}): {r.dist_to_line_m:.0f} м")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())