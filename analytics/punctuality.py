#!/usr/bin/env python3
"""Пунктуальність: наскільки фактичні прибуття на зупинки відрізняються від розкладу.

Метод:
  1. З таблиці відрізків (segments_all.parquet) беруться проїзди, для яких відомий рейс розкладу
     (trip_id) і надійний збіг із лінією (quality_ok).
  2. Кожен відрізок дає одне прибуття на зупинку «куди»; його час порівнюється з розкладовим часом
     прибуття цього рейсу на цю зупинку. Запізнення (с) = факт мінус розклад, зведене до ±12 годин
     (перехід через північ). Прибуття із запізненням понад --max-abs-delay-s вважаються хибним
     збігом рейсу й відкидаються.
  3. Прибуття вважається: запізненням, якщо воно пізніше за --late-s (за замовчуванням 300 с);
     раннім, якщо випереджає розклад більше ніж на --early-s (60 с); інакше вчасним.
  4. Показники рахуються за маршрутами, за годиною доби (будні й вихідні окремо) і за зупинками.
     Для маршруту додається наростання запізнення вздовж лінії: медіана в останній третині
     маршруту мінус медіана в першій.

Застереження: якщо trip_id із потоку хибний (збіг із розкладом лише приблизний), частка ранніх і
запізнених прибуттів завищується. Тому в підсумку виводиться частка проїздів, для яких вдалося
знайти розкладовий час, і медіана запізнення по мережі.

Результат у <data>/parquet/analytics: punctuality_routes.parquet, punctuality_hourly.parquet,
punctuality_stops.parquet, punctuality_summary.json.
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
from build_dataset import TZ  # noqa: E402

DAY_S = 86400.0


def wrap(x: pd.Series) -> pd.Series:
    """Різниця «факт мінус розклад» у секундах, зведена до діапазону ±12 годин."""
    return (x + DAY_S / 2) % DAY_S - DAY_S / 2


def arrivals(df: pd.DataFrame, static: Path) -> tuple[pd.DataFrame, float]:
    """Прибуття на зупинки із запізненням відносно розкладу. Друге значення — частка проїздів зі знайденим розкладом."""
    st = read_tables(static)["stop_times"]
    st = st.drop_duplicates(["trip_id", "stop_id"], keep=False)         # зупинки, що повторюються в рейсі, неоднозначні
    arr = st.set_index(["trip_id", "stop_id"])["arrival_s"]
    key = pd.MultiIndex.from_arrays([df["trip_id"], df["to_stop_id"].astype(str)])
    out = df.copy()
    out["sched_arr"] = arr.reindex(key).to_numpy()
    found = float(out["sched_arr"].notna().mean()) if len(out) else 0.0
    out = out[out["sched_arr"].notna()].copy()
    local = pd.to_datetime(out["t_to"], utc=True).dt.tz_convert(TZ)
    sod = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second + local.dt.microsecond / 1e6
    out["delay_s"] = wrap(sod - out["sched_arr"])
    out["arr_hour"] = local.dt.hour
    out["arr_weekend"] = local.dt.day_of_week >= 5
    out["arr_date"] = local.dt.date.astype(str)
    return out, found


def shares(g: pd.Series, late_s: float, early_s: float) -> dict:
    n = len(g)
    return {"n_obs": n, "median_delay_s": float(g.median()), "mean_delay_s": float(g.mean()),
            "p10_delay_s": float(g.quantile(0.1)), "p90_delay_s": float(g.quantile(0.9)),
            "share_late": float((g > late_s).mean()), "share_early": float((g < -early_s).mean()),
            "share_on_time": float(((g >= -early_s) & (g <= late_s)).mean())}


def route_table(a: pd.DataFrame, late_s: float, early_s: float, min_obs: int) -> pd.DataFrame:
    # положення зупинки вздовж маршруту: 0 на початку, 1 наприкінці
    top = a.groupby("shape_id")["stop_idx"].transform("max").clip(lower=1)
    a = a.assign(rel_pos=a["stop_idx"] / top)
    rows = []
    for rid, g in a.groupby("route_id"):
        if len(g) < min_obs:
            continue
        r = {"route_id": rid, **shares(g["delay_s"], late_s, early_s),
             "n_trips": int(g[["trip_id", "arr_date"]].drop_duplicates().shape[0])}
        first, last = g.loc[g["rel_pos"] <= 1 / 3, "delay_s"], g.loc[g["rel_pos"] >= 2 / 3, "delay_s"]
        r["delay_growth_s"] = float(last.median() - first.median()) if len(first) >= 10 and len(last) >= 10 else np.nan
        if "is_synthetic" in g:
            r["is_synthetic"] = bool(g["is_synthetic"].any())
        rows.append(r)
    return pd.DataFrame(rows).sort_values("share_late", ascending=False).reset_index(drop=True)


def hourly_table(a: pd.DataFrame, late_s: float, early_s: float, min_obs: int) -> pd.DataFrame:
    rows = []
    for scope, part in [("network", a)] + [(rid, g) for rid, g in a.groupby("route_id")]:
        for (wk, hour), g in part.groupby(["arr_weekend", "arr_hour"]):
            if len(g) < (min_obs if scope == "network" else max(5, min_obs // 3)):
                continue
            s = shares(g["delay_s"], late_s, early_s)
            rows.append({"scope": scope, "is_weekend": bool(wk), "hour": int(hour), "n_obs": s["n_obs"],
                         "median_delay_s": s["median_delay_s"], "share_late": s["share_late"],
                         "share_early": s["share_early"],
                         "is_synthetic": bool(g["is_synthetic"].any()) if "is_synthetic" in g else False})
    return pd.DataFrame(rows)


def stop_table(a: pd.DataFrame, late_s: float, early_s: float, min_obs: int) -> pd.DataFrame:
    rows = []
    for sid, g in a.groupby(a["to_stop_id"].astype(str)):
        if len(g) >= min_obs:
            s = shares(g["delay_s"], late_s, early_s)
            rows.append({"stop_id": sid, "n_obs": s["n_obs"], "median_delay_s": s["median_delay_s"],
                         "share_late": s["share_late"], "share_early": s["share_early"]})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Пунктуальність руху відносно розкладу")
    ap.add_argument("--data", default="data")
    ap.add_argument("--geo", help="де лежить розклад (static), якщо не в --data (для штучних даних)")
    ap.add_argument("--static", help="ZIP розкладу")
    ap.add_argument("--late-s", type=float, default=300.0, help="запізнення, с")
    ap.add_argument("--early-s", type=float, default=60.0, help="випередження розкладу, с")
    ap.add_argument("--max-abs-delay-s", type=float, default=7200.0)
    ap.add_argument("--min-obs", type=int, default=30)
    args = ap.parse_args()
    data = Path(args.data)
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці відрізків. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if "trip_id" not in df or df["trip_id"].notna().sum() == 0:
        print("У таблиці немає trip_id. Спочатку: python run_daily.py --force")
        return 1
    static = Path(args.static) if args.static else latest_static(Path(args.geo or args.data), None)
    if not static or not static.exists():
        print("Немає розкладу (GTFS). Вкажіть --static або запустіть collector/static_loader.py")
        return 1
    df = df[df["trip_id"].notna() & df["quality_ok"].astype(bool)]
    a, found = arrivals(df, static)
    n_all = len(a)
    a = a[a["delay_s"].abs() <= args.max_abs_delay_s]
    if len(a) < args.min_obs:
        print(f"Замало прибуттів із відомим розкладом ({len(a)}): trip_id із потоку не збігається з розкладом.")
        return 1
    synthetic = bool(a["is_synthetic"].any()) if "is_synthetic" in a else False
    if synthetic:
        print("УВАГА: дані штучні; результат перевіряє код, а не описує реальний рух.")
    days = sorted(a["arr_date"].unique())
    if len(days) < 3:
        print(f"УВАГА: днів лише {len(days)}; рейтинг маршрутів за пунктуальністю орієнтовний.")

    routes = route_table(a, args.late_s, args.early_s, args.min_obs)
    hourly = hourly_table(a, args.late_s, args.early_s, args.min_obs)
    stops = stop_table(a, args.late_s, args.early_s, max(5, args.min_obs // 3))
    out = out_dir(data)
    save_parquet(routes, out / "punctuality_routes.parquet")
    save_parquet(hourly, out / "punctuality_hourly.parquet")
    save_parquet(stops, out / "punctuality_stops.parquet")
    summary = {"synthetic": synthetic, "days": days, "schedule": static.name, "arrivals": int(len(a)),
               "dropped_implausible": int(n_all - len(a)), "schedule_found_share": round(found, 4),
               "late_s": args.late_s, "early_s": args.early_s,
               **{k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in shares(a["delay_s"], args.late_s, args.early_s).items()}}
    (out / "punctuality_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Прибуттів із розкладом: {len(a)} (знайдено розкладовий час для {found:.0%} проїздів, "
          f"відкинуто хибних збігів {n_all - len(a)})")
    print(f"Запізнення, с: медіана {summary['median_delay_s']:.0f}, 10% {summary['p10_delay_s']:.0f}, "
          f"90% {summary['p90_delay_s']:.0f}")
    print(f"Вчасно (від -{args.early_s:.0f} до +{args.late_s:.0f} с): {summary['share_on_time']:.0%}; "
          f"запізнень {summary['share_late']:.0%}; ранніх {summary['share_early']:.0%}")
    print("\nНайбільша частка запізнень за маршрутами:")
    for r in routes.head(5).itertuples():
        print(f"   {r.route_id}: {r.share_late:.0%} запізнень, медіана {r.median_delay_s:.0f} с, прибуттів {r.n_obs}")
    print(f"\nЗбережено в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())