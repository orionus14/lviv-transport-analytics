#!/usr/bin/env python3
"""Завантаженість мережі за часом доби: пікові години за розкладом і за фактичним рухом.

У потоці немає даних про кількість пасажирів, тому завантаженість тут означає інтенсивність
роботи мережі: скільки рейсів одночасно перебуває на лінії і наскільки це відрізняється від
решти доби. Окремо вимірюється, чи падає в ці години швидкість.

Метод:
  1. За розкладом для будніх і вихідних днів (за календарем) для кожної години рахується кількість
     рейсів, що в цю годину перебувають на лінії (activ) і почалися (started). Рейси, що тривають
     після півночі, враховуються в годинах наступної доби.
  2. Індекс навантаження = рейсів на лінії / максимум за добу (для мережі й окремо для маршруту).
  3. Піковими вважаються години з індексом не нижче --peak-share (0.85); сусідні години зливаються
     у вікна.
  4. За фактичним рухом (segments_all.parquet, якщо є): кількість різних машин у годину й індекс
     швидкості (медіана швидкості години / медіана за день). Для маршруту: на скільки відсотків
     швидкість у його піковий час нижча, ніж поза піком.

Результат у <data>/parquet/analytics: load_hourly.parquet, load_routes.parquet, load_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import latest_static, out_dir, read_tables, save_parquet  # noqa: E402

DAY_COLUMNS = {False: ("monday", "tuesday", "wednesday", "thursday", "friday"), True: ("saturday", "sunday")}


def services_for(calendar: pd.DataFrame | None, weekend: bool):
    """service_id, що діють у типовий будній (або вихідний) день; None, якщо календаря немає."""
    if calendar is None:
        return None
    cols = [c for c in DAY_COLUMNS[weekend] if c in calendar]
    if not cols:
        return None
    flags = pd.concat([calendar[c].astype(str).str.strip() == "1" for c in cols], axis=1)
    return set(calendar.loc[flags.mean(axis=1) >= 0.5, "service_id"])


def trip_spans(t: dict) -> pd.DataFrame:
    """Для кожного рейсу: маршрут, початок і кінець руху в секундах."""
    per = t["stop_times"].groupby("trip_id").agg(start=("departure_s", "min"), end=("arrival_s", "max"))
    trips = t["trips"].copy()
    if "service_id" not in trips:
        trips["service_id"] = ""
    trips = trips[["trip_id", "route_id", "service_id"]].merge(per, left_on="trip_id", right_index=True)
    return trips.dropna(subset=["start", "end"])


def hourly_counts(spans: pd.DataFrame) -> pd.DataFrame:
    """Кількість рейсів на лінії й таких, що розпочалися, за годиною доби (години після 24 згортаються на початок доби)."""
    rows = []
    for h in range(48):
        lo, hi = h * 3600.0, (h + 1) * 3600.0
        active = spans[(spans["start"] < hi) & (spans["end"] > lo)]
        started = spans[(spans["start"] >= lo) & (spans["start"] < hi)]
        rows.append({"hour": h % 24, "active": len(active), "started": len(started)})
    return pd.DataFrame(rows).groupby("hour", as_index=False).sum()


def windows(hours: list[int]) -> list[list[int]]:
    """Сусідні години, злиті у вікна [початок, кінець включно]."""
    out: list[list[int]] = []
    for h in sorted(hours):
        if out and h == out[-1][1] + 1:
            out[-1][1] = h
        else:
            out.append([h, h])
    return out


def schedule_profile(t: dict, peak_share: float) -> pd.DataFrame:
    spans = trip_spans(t)
    rows = []
    for weekend in (False, True):
        svc = services_for(t["calendar"], weekend)
        if svc is None and weekend:
            continue                                  # без календаря вихідні від буднів не відрізнити
        day = spans if svc is None else spans[spans["service_id"].isin(svc)]
        if day.empty:
            continue
        for scope, part in [("network", day)] + [(r, g) for r, g in day.groupby("route_id")]:
            c = hourly_counts(part)
            top = c["active"].max()
            if top <= 0:
                continue
            c["scope"], c["is_weekend"] = scope, weekend
            c["load_index"] = c["active"] / top
            c["is_peak"] = c["load_index"] >= peak_share
            rows.append(c)
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"active": "sched_trips_active", "started": "sched_trips_started"})


def observed_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Фактичні: кількість машин і швидкість за годиною (мережа й маршрути)."""
    df = df[df["quality_ok"].astype(bool)].copy()
    t = pd.to_datetime(df["t_from"], utc=True).dt.tz_convert("Europe/Kyiv")
    df["hour"], df["is_weekend"], df["date"] = t.dt.hour, t.dt.day_of_week >= 5, t.dt.date.astype(str)
    df["kmh"] = df["speed_mps"] * 3.6
    df = df[df["kmh"] > 0]
    rows = []
    for scope, part in [("network", df)] + [(r, g) for r, g in df.groupby("route_id")]:
        for wk, g in part.groupby("is_weekend"):
            day_med = g["kmh"].median()
            veh = g.groupby(["date", "hour"])["vehicle_id"].nunique().groupby("hour").mean()
            for hour, gg in g.groupby("hour"):
                if len(gg) < (30 if scope == "network" else 10):
                    continue
                rows.append({"scope": scope, "is_weekend": bool(wk), "hour": int(hour),
                             "obs_vehicles": float(veh.get(hour, np.nan)), "obs_speed_kmh": float(gg["kmh"].median()),
                             "speed_index": float(gg["kmh"].median() / day_med), "obs_n": int(len(gg)),
                             "is_synthetic": bool(gg["is_synthetic"].any()) if "is_synthetic" in gg else False})
    return pd.DataFrame(rows)


def route_table(h: pd.DataFrame) -> pd.DataFrame:
    """За маршрутом: піковий час за розкладом, відношення пік/поза пік і падіння швидкості в піку."""
    rows = []
    for (rid, wk), g in h[(h["scope"] != "network")].groupby(["scope", "is_weekend"]):
        if wk:
            continue                                  # таблиця маршрутів описує будній день
        peak = g[g["is_peak"]]
        off = g[~g["is_peak"] & (g["sched_trips_active"] > 0)]
        r = {"route_id": rid, "peak_hours": ",".join(f"{a:02d}-{b + 1:02d}" for a, b in windows(peak["hour"].tolist())),
             "trips_peak": float(peak["sched_trips_active"].mean()) if len(peak) else np.nan,
             "trips_offpeak": float(off["sched_trips_active"].mean()) if len(off) else np.nan}
        r["peak_to_offpeak"] = r["trips_peak"] / r["trips_offpeak"] if r["trips_offpeak"] else np.nan
        if "speed_index" in g and g["speed_index"].notna().any():
            sp, so = g.loc[g["is_peak"], "obs_speed_kmh"].median(), g.loc[~g["is_peak"], "obs_speed_kmh"].median()
            r["peak_speed_drop_pct"] = float((1 - sp / so) * 100) if so and not np.isnan(sp) else np.nan
            if "is_synthetic" in g:
                r["is_synthetic"] = bool(g["is_synthetic"].fillna(False).any())
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Завантаженість мережі за годинами доби")
    ap.add_argument("--data", default="data")
    ap.add_argument("--geo", help="де лежить розклад, якщо не в --data")
    ap.add_argument("--static", help="ZIP розкладу")
    ap.add_argument("--peak-share", type=float, default=0.85)
    args = ap.parse_args()
    data = Path(args.data)
    static = latest_static(Path(args.geo or args.data), args.static)
    if not static or not static.exists():
        print("Немає розкладу (GTFS). Спочатку: python collector/static_loader.py --out data")
        return 1
    t = read_tables(static)
    sched = schedule_profile(t, args.peak_share)
    obs_path = data / "parquet" / "dataset" / "segments_all.parquet"
    obs = None
    if obs_path.exists():
        obs = observed_profile(pd.read_parquet(obs_path))
        if obs.empty:
            obs = None
    hourly = sched if obs is None else sched.merge(obs, on=["scope", "is_weekend", "hour"], how="left")
    if "is_synthetic" in hourly:
        hourly["is_synthetic"] = hourly["is_synthetic"].fillna(False).astype(bool)
    routes = route_table(hourly)
    out = out_dir(data)
    save_parquet(hourly, out / "load_hourly.parquet")
    save_parquet(routes, out / "load_routes.parquet")

    summary: dict = {"schedule": static.name, "peak_share": args.peak_share, "observed": obs is not None,
                     "synthetic": bool(obs is not None and obs["is_synthetic"].any()) if obs is not None and "is_synthetic" in obs else False,
                     "note": "Завантаженість — це інтенсивність руху рейсів; кількість пасажирів у потоці недоступна."}
    for wk, name in ((False, "weekday"), (True, "weekend")):
        net = hourly[(hourly["scope"] == "network") & (hourly["is_weekend"] == wk)].sort_values("hour")
        if net.empty:
            continue
        info = {"peak_windows": [[a, b + 1] for a, b in windows(net.loc[net["is_peak"], "hour"].tolist())],
                "max_trips_active": int(net["sched_trips_active"].max()),
                "peak_hour": int(net.loc[net["sched_trips_active"].idxmax(), "hour"])}
        if "speed_index" in net and net["speed_index"].notna().any():
            pk, off = net.loc[net["is_peak"], "obs_speed_kmh"].median(), net.loc[~net["is_peak"], "obs_speed_kmh"].median()
            info["speed_in_peak_kmh"], info["speed_off_peak_kmh"] = (None if np.isnan(pk) else round(float(pk), 2),
                                                                     None if np.isnan(off) else round(float(off), 2))
            both = net.dropna(subset=["speed_index"])
            if len(both) >= 6 and both["load_index"].std() > 0 and both["speed_index"].std() > 0:
                info["corr_load_speed"] = round(float(both["load_index"].corr(both["speed_index"])), 3)
        summary[name] = info
    (out / "load_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in ("weekday", "weekend"):
        if name in summary:
            w = ", ".join(f"{a:02d}:00–{b:02d}:00" for a, b in summary[name]["peak_windows"])
            print(f"{'Будні' if name == 'weekday' else 'Вихідні'}: пікові години за розкладом {w}; максимум {summary[name]['max_trips_active']} рейсів одночасно")
            if "speed_in_peak_kmh" in summary[name]:
                s = summary[name]
                print(f"   швидкість у піку {s['speed_in_peak_kmh']} км/год, поза піком {s['speed_off_peak_kmh']} км/год"
                      + (f"; кореляція навантаження й швидкості {s['corr_load_speed']}" if "corr_load_speed" in s else ""))
    if obs is None:
        print("Фактичного руху немає: показано лише профіль за розкладом.")
    print(f"\nЗбережено в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())