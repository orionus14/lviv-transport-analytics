#!/usr/bin/env python3
"""Аналіз фактичних швидкостей руху за виміряним часом проїзду відрізків.

Джерело: таблиця відрізків data/parquet/dataset/segments_all.parquet (її створює
processing/build_dataset.py). Розклад і зупинки на лініях беруться з каталогу --geo
(за замовчуванням --data). Швидкість маршруту чи відрізка рахується як сума довжин, поділена
на суму часів проїзду, тому тривалі виміри не перебільшують і не занижують результат.

Результати у <out> (за замовчуванням <data>/parquet/analytics):
  route_speeds.parquet    по маршрутах: швидкість (загальна, за частинами доби, у вихідні),
                          відношення піку до дня, мінливість часу проїзду, фактична тривалість
                          повного проходу маршруту;
  hourly_profile.parquet  швидкість за годиною доби (будні/вихідні) для всієї мережі та маршрутів;
  weekday_profile.parquet швидкість за днем тижня;
  segment_speeds.parquet  по відрізках між парою зупинок (спільно для всіх маршрутів ділянки):
                          швидкість, відношення піку до дня, геометрія для карти.
Якщо в таблиці відрізків є штучні дані (is_synthetic), результати теж позначаються як штучні.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import latest_static, load_static, out_dir, save_parquet

PARTS = ["night", "morning_peak", "day", "evening_peak", "evening"]
MIN_PASSES = 3             # мінімум повних проходів, щоб тривалість маршруту вважалась надійною
FULL_PASS_SHARE = 0.9      # частка відрізків лінії, яку має покривати прохід, щоб вважатися повним


def speed(df: pd.DataFrame, by) -> pd.Series:
    """Швидкість, км/год: сума довжин / сума часів у кожній групі."""
    g = df.groupby(by)[["seg_len_m", "travel_s"]].sum()
    return g["seg_len_m"] / g["travel_s"] * 3.6


def route_speeds(df: pd.DataFrame, shape_segments: pd.Series, names: dict) -> pd.DataFrame:
    wd = df[~df["is_weekend"]]
    out = pd.DataFrame({
        "n_obs": df.groupby("route_id").size(),
        "n_days": df.groupby("route_id")["date"].nunique(),
        "n_segments": df.groupby("route_id")["seg_key"].nunique(),
        "speed_kmh": speed(df, "route_id"),
        "median_kmh": df.groupby("route_id")["kmh"].median(),
        "p25_kmh": df.groupby("route_id")["kmh"].quantile(0.25),
        "p75_kmh": df.groupby("route_id")["kmh"].quantile(0.75),
    })
    by_part = speed(wd, ["route_id", "daypart"]).unstack()
    for p in PARTS:
        out[f"kmh_{p}"] = by_part[p] if p in by_part else np.nan
    out["kmh_weekend"] = speed(df[df["is_weekend"]], "route_id") if df["is_weekend"].any() else np.nan
    out["peak_ratio"] = out[["kmh_morning_peak", "kmh_evening_peak"]].mean(axis=1) / out["kmh_day"]

    seg = df.groupby(["route_id", "seg_key"])["travel_s"].agg(["mean", "std", "size"])
    seg = seg[seg["size"] >= 5]
    out["cv_travel"] = (seg["std"] / seg["mean"]).groupby("route_id").median()

    keys = ["date", "vehicle_id", "shape_id", "pass_id"]
    passes = df.groupby(keys).agg(route_id=("route_id", "first"), n_seg=("seg_key", "nunique"),
                                  total_s=("travel_s", "sum")).reset_index()
    need = passes["shape_id"].map(shape_segments)
    full = passes[passes["n_seg"] >= FULL_PASS_SHARE * need]
    out["measured_duration_min"] = (full.groupby("route_id")["total_s"].median() / 60)
    out["n_full_passes"] = full.groupby("route_id").size()
    out["n_full_passes"] = out["n_full_passes"].fillna(0).astype(int)

    out = out.reset_index()
    out.insert(1, "route_name", out["route_id"].map(names).fillna(out["route_id"]))
    num = [c for c in out.columns if c.startswith("kmh_") or c.endswith("_kmh") or c in
           ("peak_ratio", "cv_travel", "measured_duration_min")]
    out[num] = out[num].round(3)
    return out


def profiles(df: pd.DataFrame, top_routes: list[str]):
    """Профілі швидкості за годиною та днем тижня: для мережі й для вибраних маршрутів."""
    hourly, weekly = [], []
    for scope, part in [("network", df)] + [(r, df[df["route_id"] == r]) for r in top_routes]:
        h = part.groupby(["is_weekend", "hour"])[["seg_len_m", "travel_s"]].sum()
        h["n_obs"] = part.groupby(["is_weekend", "hour"]).size()
        h["speed_kmh"] = (h["seg_len_m"] / h["travel_s"] * 3.6).round(2)
        h = h.reset_index()[["is_weekend", "hour", "speed_kmh", "n_obs"]]
        h.insert(0, "scope", scope)
        hourly.append(h)
        w = part.groupby("weekday")[["seg_len_m", "travel_s"]].sum()
        w["n_obs"] = part.groupby("weekday").size()
        w["speed_kmh"] = (w["seg_len_m"] / w["travel_s"] * 3.6).round(2)
        w = w.reset_index()[["weekday", "speed_kmh", "n_obs"]]
        w.insert(0, "scope", scope)
        weekly.append(w)
    return pd.concat(hourly, ignore_index=True), pd.concat(weekly, ignore_index=True)


def segment_speeds(df: pd.DataFrame, min_obs: int, names: dict) -> pd.DataFrame:
    """Швидкості за відрізками між зупинками.

    Відрізок визначається парою зупинок, а не лінією маршруту: кілька маршрутів, що їдуть тією
    самою ділянкою, дають спільні виміри, і ділянка не повторюється в рейтингу. Геометрія береться
    з лінії, яка має найбільше вимірів цієї пари.
    """
    if {"from_stop_id", "to_stop_id"} <= set(df.columns):
        df = df.assign(pair=df["from_stop_id"].astype(str) + ">" + df["to_stop_id"].astype(str))
    else:
        df = df.assign(pair=df["seg_key"])
    counts = df.groupby(["pair", "seg_key"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    rep = counts.drop_duplicates("pair").set_index("pair")["seg_key"]
    meta = df.drop_duplicates("seg_key").set_index("seg_key")[["shape_id", "stop_idx", "route_id"]]

    g = df.groupby("pair")
    out = pd.DataFrame({
        "n_obs": g.size(), "n_routes": g["route_id"].nunique(),
        "speed_kmh": speed(df, "pair"), "median_kmh": g["kmh"].median(),
        "p25_kmh": g["kmh"].quantile(0.25),
    })
    out["routes"] = g["route_id"].agg(lambda r: ",".join(sorted({str(names.get(x, x)) for x in r})))
    wd = df[~df["is_weekend"]]
    peak = wd[wd["daypart"].isin(["morning_peak", "evening_peak"])]
    day = wd[wd["daypart"] == "day"]
    out["peak_kmh"] = speed(peak, "pair") if len(peak) else np.nan
    out["day_kmh"] = speed(day, "pair") if len(day) else np.nan
    out["peak_drop_pct"] = (1 - out["peak_kmh"] / out["day_kmh"]) * 100
    out["seg_key"] = rep
    out = out.join(meta, on="seg_key")
    out = out[out["n_obs"] >= min_obs].reset_index()
    num = ["speed_kmh", "median_kmh", "p25_kmh", "peak_kmh", "day_kmh", "peak_drop_pct"]
    out[num] = out[num].round(2)
    return out


def add_geometry(seg: pd.DataFrame, geo: Path) -> pd.DataFrame:
    """Назви зупинок і геометрія відрізка (шматок лінії між двома зупинками) для карти."""
    from export_anomalies import line_between

    ss_path = geo / "parquet" / "static" / "shape_stops.parquet"
    static = latest_static(geo, None)
    seg["geometry"] = None
    seg["from_stop"] = None
    seg["to_stop"] = None
    if seg.empty:
        return seg
    if not ss_path.exists() or not static or not static.exists():
        print(f"   геометрію пропущено: у {geo} немає розкладу або shape_stops.parquet")
        return seg
    lines = load_static(static)[0]
    ss = pd.read_parquet(ss_path).set_index(["shape_id", "stop_idx"])
    geoms, a_names, b_names = [], [], []
    for r in seg.itertuples():
        line = lines.get(r.shape_id)
        k0, k1 = (r.shape_id, int(r.stop_idx)), (r.shape_id, int(r.stop_idx) + 1)
        a = ss["along_m"].get(k0, np.nan)
        b = ss["along_m"].get(k1, np.nan)
        coords = line_between(line, a, b) if line is not None else None
        geoms.append(json.dumps(coords) if coords else None)
        a_names.append(ss["stop_name"].get(k0))
        b_names.append(ss["stop_name"].get(k1))
    seg["geometry"], seg["from_stop"], seg["to_stop"] = geoms, a_names, b_names
    return seg


def main() -> int:
    ap = argparse.ArgumentParser(description="Аналіз фактичних швидкостей")
    ap.add_argument("--data", default="data")
    ap.add_argument("--geo", help="де лежать розклад і shape_stops (за замовчуванням --data)")
    ap.add_argument("--out", help="куди писати (за замовчуванням <data>/parquet/analytics)")
    ap.add_argument("--min-obs", type=int, default=10, help="мінімум вимірів відрізка в segment_speeds")
    ap.add_argument("--profile-routes", type=int, default=20, help="для скількох найзавантаженіших маршрутів рахувати профілі")
    args = ap.parse_args()
    data = Path(args.data)
    geo = Path(args.geo) if args.geo else data
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці відрізків. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    df = df[(df["travel_s"] > 0) & (df["seg_len_m"] > 0)].copy()
    df["kmh"] = df["seg_len_m"] / df["travel_s"] * 3.6
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    out = Path(args.out) if args.out else out_dir(data)
    out.mkdir(parents=True, exist_ok=True)

    names, shape_segments = {}, pd.Series(dtype=float)
    static = latest_static(geo, None)
    if static and static.exists():
        names = load_static(static)[3]
    ss_path = geo / "parquet" / "static" / "shape_stops.parquet"
    if ss_path.exists():
        ss = pd.read_parquet(ss_path)
        shape_segments = (ss.groupby("shape_id")["stop_idx"].nunique() - 1).astype(float)

    routes = route_speeds(df, shape_segments, names)
    routes["is_synthetic"] = synthetic
    top = df.groupby("route_id").size().sort_values(ascending=False).head(args.profile_routes).index.tolist()
    hourly, weekly = profiles(df, top)
    segs = segment_speeds(df, args.min_obs, names)
    segs = add_geometry(segs, geo)
    for t in (hourly, weekly, segs):
        t["is_synthetic"] = synthetic

    save_parquet(routes, out / "route_speeds.parquet")
    save_parquet(hourly, out / "hourly_profile.parquet")
    save_parquet(weekly, out / "weekday_profile.parquet")
    save_parquet(segs, out / "segment_speeds.parquet")

    if synthetic:
        print("УВАГА: у таблиці штучні дані. Результати нижче не описують реальний рух.\n")
    days = df["date"].nunique()
    print(f"Вимірів {len(df)}, днів {days}, маршрутів {len(routes)}, відрізків {df['seg_key'].nunique()} "
          f"(із {args.min_obs}+ вимірами: {len(segs)})")
    net = hourly[(hourly["scope"] == "network") & (~hourly["is_weekend"])].sort_values("speed_kmh")
    if len(net):
        lo, hi = net.iloc[0], net.iloc[-1]
        print(f"Швидкість мережі в будні: від {lo.speed_kmh:.1f} км/год о {int(lo.hour)}:00 "
              f"до {hi.speed_kmh:.1f} км/год о {int(hi.hour)}:00")
    print("\nНайповільніші маршрути (швидкість за вимірами):")
    for r in routes.sort_values("speed_kmh").head(5).itertuples():
        pr = "—" if pd.isna(r.peak_ratio) else f"{100 * r.peak_ratio:.0f}%"
        print(f"   {r.route_name}: {r.speed_kmh:.1f} км/год, у пік {pr} від денної")
    full = routes[routes["n_full_passes"] >= MIN_PASSES]
    if len(full):
        print(f"\nНайтриваліші проходи маршрутів (медіана повних проходів; маршрутів із {MIN_PASSES}+ проходами: {len(full)}):")
        for r in full.sort_values("measured_duration_min", ascending=False).head(5).itertuples():
            print(f"   {r.route_name}: {r.measured_duration_min:.0f} хв, повних проходів {r.n_full_passes}")
    else:
        print(f"\nМаршрутів із {MIN_PASSES}+ повними проходами поки немає: для оцінки тривалості потрібно більше даних.")
    if len(segs):
        print("\nНайповільніші відрізки:")
        for r in segs.sort_values("speed_kmh").head(5).itertuples():
            print(f"   {r.from_stop or r.seg_key} → {r.to_stop or ''}: {r.speed_kmh:.1f} км/год "
                  f"({r.n_obs} вимірів, маршрутів {r.n_routes})")
    else:
        print(f"\nВідрізків із {args.min_obs}+ вимірами поки немає: для рейтингу відрізків потрібно більше днів збору "
              f"(або зменшіть --min-obs).")
    print(f"\nЗбережено в {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())