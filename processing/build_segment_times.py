#!/usr/bin/env python3
"""Час проїзду між сусідніми зупинками, виміряний за позиціями машин.

Для кожної машини і лінії береться послідовність записів on_route за часом. Один «прохід»
це неперервна їзда вздовж лінії вперед (пауза між записами понад 5 хв або крок назад понад
200 м починає новий прохід). Момент проїзду зупинки визначається лінійною інтерполяцією
між двома сусідніми записами, між якими лежить місце зупинки.

Момент приймається лише за умов:
  - два записи розділені не більше ніж на MAX_GAP_S (інакше невідомо, що було між ними);
  - швидкість між ними реалістична (не більша за MAX_SPEED_MPS).

Час проїзду відрізка = момент проїзду наступної зупинки мінус поточної, лише якщо обидва
моменти належать одному проходу. Час включає стоянку на початковій зупинці: посадка
пасажирів є частиною реального руху.

Прапорець quality_ok: обидві зупинки близько до лінії (<= 60 м), порядок не виправлявся,
довжина відрізка від 20 до 1500 м.

Результат: data/parquet/segments/<дата>.parquet. Колонки:
  vehicle_id, shape_id, route_id, pass_id, stop_idx, from_stop_id, to_stop_id,
  t_from, t_to, travel_s, seg_len_m, speed_mps, quality_ok, trip_id
trip_id: рейс розкладу, який машина виконувала в цьому проході (найчастіший відомий trip_id
серед записів проходу; порожньо, якщо потік рейс не вказував або його немає в розкладі).
Він потрібен для порівняння фактичного руху з розкладом.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAX_GAP_S = 120.0        # між двома записами для інтерполяції
PASS_BREAK_S = 300.0     # пауза, що розриває прохід
BACKSTEP_BREAK_M = 200.0  # крок назад, що розриває прохід
MAX_SPEED_MPS = 30.0     # 108 км/год: швидше нереально для міського транспорту
FAR_STOP_M = 60.0
MIN_SEG_M = 20.0
MAX_SEG_M = 1500.0
MAX_MATCH_M = 50.0


def to_seconds(ts: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(ts):
        return ts.to_numpy(float)
    return (pd.to_datetime(ts, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
            ).dt.total_seconds().to_numpy()


def crossings_for_pass(t: np.ndarray, a: np.ndarray, stop_along: np.ndarray):
    """Моменти проїзду зупинок: масив довжини stop_along (NaN, якщо не визначено)."""
    a = np.maximum.accumulate(a)          # гасимо дрібний шум назад
    res = np.full(len(stop_along), np.nan)
    if len(a) < 2:
        return res
    j = np.searchsorted(a, stop_along, side="left")
    ok = (j > 0) & (j < len(a))
    jj, ii = j[ok], j[ok] - 1
    dt = t[jj] - t[ii]
    da = a[jj] - a[ii]
    good = (dt > 0) & (dt <= MAX_GAP_S) & (da / np.where(dt > 0, dt, 1) <= MAX_SPEED_MPS) & (da > 0)
    frac = np.where(good, (stop_along[ok] - a[ii]) / np.where(da > 0, da, 1), np.nan)
    tt = t[ii] + frac * dt
    res[np.flatnonzero(ok)] = np.where(good, tt, np.nan)
    return res


def build_day(matched: pd.DataFrame, shape_stops: pd.DataFrame) -> pd.DataFrame:
    df = matched[(matched["state"] == "on_route") & (matched["shape_dist_m"] <= MAX_MATCH_M)
                 & matched["shape_id"].notna()].copy()
    df["t"] = to_seconds(df["vehicle_ts"])
    df = df.sort_values(["vehicle_id", "shape_id", "t"])

    stops_by_shape = {sid: g.sort_values("stop_idx") for sid, g in shape_stops.groupby("shape_id")}
    out_rows = []
    for (vid, sid), g in df.groupby(["vehicle_id", "shape_id"], sort=False):
        ss = stops_by_shape.get(sid)
        if ss is None or len(ss) < 2:
            continue
        t = g["t"].to_numpy()
        a = g["along_m"].to_numpy()
        # розбиття на проходи
        brk = np.zeros(len(t), dtype=bool)
        brk[1:] = (np.diff(t) > PASS_BREAK_S)
        # крок назад визначається відносно найвищого досягнутого значення у проході
        pass_id = np.zeros(len(t), dtype=int)
        pid = 0
        peak = a[0]
        for k in range(1, len(t)):
            if brk[k] or a[k] < peak - BACKSTEP_BREAK_M:
                pid += 1
                peak = a[k]
            else:
                peak = max(peak, a[k])
            pass_id[k] = pid
        stop_along = ss["along_m"].to_numpy()
        known = g["trip_known"].to_numpy(bool) if "trip_known" in g else np.zeros(len(g), bool)
        trips = g["trip_id"].to_numpy()
        for p in np.unique(pass_id):
            m = pass_id == p
            if m.sum() < 2:
                continue
            tid = trips[m & known]
            trip = pd.Series(tid).mode().iloc[0] if len(tid) else None
            cross = crossings_for_pass(t[m], a[m], stop_along)
            for i in range(len(stop_along) - 1):
                t0, t1 = cross[i], cross[i + 1]
                if np.isnan(t0) or np.isnan(t1) or t1 <= t0:
                    continue
                r0, r1 = ss.iloc[i], ss.iloc[i + 1]
                seg = stop_along[i + 1] - stop_along[i]
                qual = (r0["dist_to_line_m"] <= FAR_STOP_M and r1["dist_to_line_m"] <= FAR_STOP_M
                        and not r0["fixed"] and not r1["fixed"]
                        and MIN_SEG_M <= seg <= MAX_SEG_M)
                out_rows.append((vid, sid, r0["route_id"], int(p), int(r0["stop_idx"]),
                                 r0["stop_id"], r1["stop_id"], t0, t1, t1 - t0, seg,
                                 seg / (t1 - t0), bool(qual), trip))
    cols = ["vehicle_id", "shape_id", "route_id", "pass_id", "stop_idx", "from_stop_id",
            "to_stop_id", "t_from", "t_to", "travel_s", "seg_len_m", "speed_mps", "quality_ok", "trip_id"]
    res = pd.DataFrame(out_rows, columns=cols)
    if len(res):
        res["t_from"] = pd.to_datetime(res["t_from"], unit="s", utc=True)
        res["t_to"] = pd.to_datetime(res["t_to"], unit="s", utc=True)
    return res


def report(seg: pd.DataFrame, shape_stops: pd.DataFrame, route_names: dict, n_on: int) -> None:
    if seg.empty:
        print("   жодного відрізка не отримано")
        return
    good = seg[seg["quality_ok"]]
    print(f"   відрізків між зупинками: {len(seg)} (якісних {len(good)}, "
          f"{100 * len(good) / len(seg):.0f}%), машин {seg['vehicle_id'].nunique()}, "
          f"маршрутів {seg['route_id'].nunique()}")
    q = good["speed_mps"] * 3.6
    print(f"   швидкість між зупинками, км/год: медіана {q.median():.1f}, "
          f"10% {q.quantile(.1):.1f}, 90% {q.quantile(.9):.1f}, макс {q.max():.0f}")
    t = good["travel_s"]
    print(f"   час проїзду відрізка, с: медіана {t.median():.0f}, 90% {t.quantile(.9):.0f}, "
          f"макс {t.max():.0f}")
    slow = (good["speed_mps"] * 3.6 < 3).mean()
    print(f"   повільніше 3 км/год (стоїть у затору чи на зупинці): {100 * slow:.1f}% якісних відрізків")
    n_pairs = (shape_stops.groupby("shape_id").size() - 1).clip(lower=0).sum()
    seen = seg[["shape_id", "stop_idx"]].drop_duplicates()
    print(f"   різних відрізків розкладу з даними: {len(seen)} із {int(n_pairs)} "
          f"({100 * len(seen) / n_pairs:.0f}%)")
    per_seg = good.groupby(["shape_id", "stop_idx"]).size()
    print(f"   спостережень на відрізок: медіана {per_seg.median():.0f}, макс {per_seg.max()}, "
          f"відрізків із 5+ спостережень {int((per_seg >= 5).sum())}")
    by_route = good.groupby("route_id").size().sort_values()
    print("   найменше даних: " + ", ".join(
        f"{route_names.get(r, r)} ({n})" for r, n in by_route.head(5).items()))
    print("   найбільше даних: " + ", ".join(
        f"{route_names.get(r, r)} ({n})" for r, n in by_route.tail(5).items()))


def main() -> int:
    from match_to_shapes import latest_static, load_static  # для назв маршрутів
    p = argparse.ArgumentParser(description="Час проїзду між зупинками")
    p.add_argument("--data", default="data")
    p.add_argument("--static", help="ZIP розкладу (для назв маршрутів)")
    p.add_argument("--date", help="лише ця дата YYYY-MM-DD")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    data = Path(args.data)

    ss_path = data / "parquet" / "static" / "shape_stops.parquet"
    if not ss_path.exists():
        print("Немає shape_stops.parquet. Спочатку: python processing/build_shape_stops.py --data data")
        return 1
    mdir = data / "parquet" / "matched"
    files = sorted(mdir.glob("*.parquet")) if mdir.exists() else []
    if args.date:
        files = [f for f in files if f.stem == args.date]
    if not files:
        print("Немає зіставлених позицій. Спочатку: python processing/match_to_shapes.py --data data")
        return 1
    shape_stops = pd.read_parquet(ss_path)
    route_names = {}
    static = latest_static(data, args.static)
    if static and static.exists():
        route_names = load_static(static)[3]

    out_dir = data / "parquet" / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = out_dir / f.name
        # Пропуск лише тоді, коли результат новіший за вхідну таблицю зіставлених позицій цього дня.
        if out.exists() and out.stat().st_mtime >= f.stat().st_mtime and not args.force:
            print(f"{f.stem}: вже оброблено, пропускаю (--force щоб перебудувати)")
            continue
        matched = pd.read_parquet(f)
        seg = build_day(matched, shape_stops)
        tmp = out.with_name(out.name + ".tmp")
        seg.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out)
        n_on = int((matched["state"] == "on_route").sum())
        print(f"{f.stem}: збережено {out} ({out.stat().st_size / 1e6:.1f} МБ), "
              f"записів on_route {n_on}")
        report(seg, shape_stops, route_names, n_on)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())