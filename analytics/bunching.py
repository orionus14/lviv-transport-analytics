#!/usr/bin/env python3
"""Нерегулярність руху: скупчення машин одного маршруту й провали в інтервалах.

Скупчення це коли дві машини одного маршруту проїжджають зупинку майже одна за одною, а потім
довго нікого немає. Для пасажира це довше очікування, ніж за розкладом.

Метод:
  1. З таблиці відрізків (segments_all.parquet) беруться моменти проїзду зупинок кожною машиною.
  2. Для кожної пари сусідніх за часом проїздів різних машин одного маршруту на одній зупинці
     рахується фактичний інтервал (с).
  3. Розкладовий інтервал у цей час беруться з GTFS: медіана сусідніх проміжків між розкладовими
     відправленнями цього маршруту із цієї зупинки в той самий день тижня (за календарем). Якщо
     розкладу для зупинки немає, береться медіана фактичних інтервалів маршруту на зупинці
     (позначається в колонці ref).
  4. Інтервал вважається скупченням, якщо він менший за --bunch-ratio (0.35) розкладового, і
     провалом, якщо більший за --gap-ratio (2.0). Зупинки з розкладовим інтервалом коротшим за
     --min-sched-s (240 с) не враховуються: на частих маршрутах такі оцінки шумні.
  5. Для кожного маршруту: частка скупчень і провалів, розкид відношення інтервалу до розкладового,
     додатковий час очікування (EWT: очікування за фактичними інтервалами мінус за розкладом).
  6. Маршрути кластеризуються методом k-середніх за цими показниками (число кластерів за силуетом).

Застереження: машини, яких немає у вимірах (немає сигналу, поганий збіг із лінією), роблять
фактичні інтервали завеликими, тому частка провалів і EWT оцінюються зверху. Частка скупчень
надійніша: пропуск машини не створює короткого інтервалу.

Результат у <data>/parquet/analytics: bunching_routes.parquet, bunching_stops.parquet,
bunching_events.parquet, bunching_summary.json. Для карти потрібен stop_stats.parquet
(analytics/network_stats.py) із координатами зупинок.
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

TZ = "Europe/Kyiv"
DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
KEY = ["vehicle_id", "shape_id", "date", "pass_id"]


def passages(df: pd.DataFrame) -> pd.DataFrame:
    """Моменти проїзду зупинок: початок кожного відрізка (зупинка відправлення) і кінець (зупинка прибуття)."""
    a = df[KEY + ["route_id", "from_stop_id", "t_from"]].rename(columns={"from_stop_id": "stop_id", "t_from": "t"})
    b = df[KEY + ["route_id", "to_stop_id", "t_to"]].rename(columns={"to_stop_id": "stop_id", "t_to": "t"})
    p = pd.concat([a, b], ignore_index=True)
    p["stop_id"] = p["stop_id"].astype(str)
    p = p.sort_values("t").drop_duplicates(KEY + ["stop_id"], keep="first")
    local = p["t"].dt.tz_convert(TZ)
    p["epoch"] = (p["t"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    p["sod"] = (local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second).to_numpy(float)
    p["hour"] = local.dt.hour
    p["weekday"] = local.dt.day_of_week
    p["day"] = local.dt.strftime("%Y-%m-%d")
    return p.sort_values(["route_id", "stop_id", "day", "epoch"]).reset_index(drop=True)


def headways(p: pd.DataFrame, min_s: float, max_s: float) -> pd.DataFrame:
    """Інтервали між сусідніми проїздами різних машин одного маршруту на зупинці в межах дня."""
    g = p.groupby(["route_id", "stop_id", "day"], sort=False)
    prev_t = g["epoch"].shift()
    prev_v = g["vehicle_id"].shift()
    h = p["epoch"] - prev_t
    ok = prev_t.notna() & (prev_v != p["vehicle_id"]) & (h >= min_s) & (h <= max_s)
    out = p.loc[ok, ["route_id", "stop_id", "day", "hour", "weekday", "sod", "epoch", "vehicle_id"]].copy()
    out["h"] = h[ok]
    out["prev_vehicle"] = prev_v[ok]
    return out.reset_index(drop=True)


def schedule_arrays(static: Path):
    """Розкладові відправлення за (маршрут, зупинка, клас дня тижня) і відповідність дня тижня класу."""
    t = read_tables(static)
    trips = t["trips"][["trip_id", "route_id", "service_id"]]
    st = t["stop_times"][["trip_id", "stop_id", "departure_s"]].dropna()
    cal = t.get("calendar")
    sets = {}
    for d, name in enumerate(DAY_NAMES):
        if cal is not None and name in cal:
            sets[d] = frozenset(cal.loc[cal[name].astype(str).str.strip() == "1", "service_id"])
        else:
            sets[d] = frozenset(trips["service_id"])
    classes = {s: i for i, s in enumerate(dict.fromkeys(sets.values()))}
    day_class = {d: classes[s] for d, s in sets.items()}
    merged = st.merge(trips, on="trip_id")
    merged["stop_id"] = merged["stop_id"].astype(str)
    arrays = {}
    for s, c in classes.items():
        sub = merged[merged["service_id"].isin(s)]
        for (r, stop), v in sub.groupby(["route_id", "stop_id"])["departure_s"]:
            arrays[(r, stop, c)] = np.sort(v.to_numpy(float))
    return arrays, day_class


def scheduled_headway(hw: pd.DataFrame, arrays: dict, day_class: dict) -> np.ndarray:
    """Розкладовий інтервал поблизу моменту кожного проїзду (медіана 5 сусідніх проміжків)."""
    out = np.full(len(hw), np.nan)
    cls = hw["weekday"].map(day_class).to_numpy()
    for (r, stop, c), idx in hw.assign(_c=cls).groupby(["route_id", "stop_id", "_c"]).indices.items():
        d = arrays.get((r, stop, c))
        if d is None or len(d) < 3:
            continue
        gm = pd.Series(np.diff(d)).rolling(5, center=True, min_periods=1).median().to_numpy()
        i = np.searchsorted(d, hw["sod"].to_numpy()[idx], side="right")
        out[idx] = gm[np.clip(i - 1, 0, len(gm) - 1)]
    return out


def ewt(h: np.ndarray) -> float:
    """Середній час очікування пасажира, що приходить у випадковий момент: Σh² / (2Σh)."""
    return float((h ** 2).sum() / (2 * h.sum())) if h.sum() > 0 else float("nan")


def route_table(hw: pd.DataFrame, names: dict) -> pd.DataFrame:
    rows = []
    for rid, g in hw.groupby("route_id"):
        u = g[g["usable"]]
        if u.empty:
            continue
        ratio = u["ratio"]
        rows.append({
            "route_id": rid, "route_name": names.get(rid, rid), "n_headways": int(len(u)),
            "median_headway_s": float(u["h"].median()), "median_sched_s": float(u["sched_h"].median()),
            "bunch_share": float((u["bunch"]).mean()), "gap_share": float((u["gap"]).mean()),
            "ratio_cv": float(ratio.std() / ratio.mean()) if ratio.mean() > 0 else np.nan,
            "ewt_excess_s": ewt(u["h"].to_numpy()) - ewt(u["sched_h"].to_numpy()),
            "ref_schedule_share": float((u["ref"] == "розклад").mean())})
    return pd.DataFrame(rows).sort_values("bunch_share", ascending=False).reset_index(drop=True)


def cluster_routes(routes: pd.DataFrame, min_headways: int, k_max: int = 4) -> pd.DataFrame:
    """k-середніх за схильністю маршруту до скупчень і провалів; підписи за середньою часткою скупчень."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    routes = routes.copy()
    routes["cluster"], routes["cluster_label"] = -1, "замало інтервалів"
    ok = (routes["n_headways"] >= min_headways) & routes[["bunch_share", "gap_share", "ratio_cv"]].notna().all(axis=1)
    if ok.sum() < 12:
        return routes
    X = StandardScaler().fit_transform(routes.loc[ok, ["bunch_share", "gap_share", "ratio_cv"]])
    best = None
    for k in range(2, min(k_max, int(ok.sum()) - 1) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        s = silhouette_score(X, lab)
        if best is None or s > best[0]:
            best = (s, k, lab)
    lab = best[2]
    order = routes.loc[ok].assign(c=lab).groupby("c")["bunch_share"].mean().sort_values().index.tolist()
    words = {2: ["рівномірний рух", "схильний до скупчень"],
             3: ["рівномірний рух", "помірні скупчення", "схильний до скупчень"],
             4: ["рівномірний рух", "невеликі скупчення", "помірні скупчення", "схильний до скупчень"]}[best[1]]
    rank = {c: i for i, c in enumerate(order)}
    routes.loc[ok, "cluster"] = [rank[c] for c in lab]
    routes.loc[ok, "cluster_label"] = [words[rank[c]] for c in lab]
    routes.attrs["silhouette"] = float(best[0])
    return routes


def stop_table(hw: pd.DataFrame, stops: pd.DataFrame | None, names: dict, min_n: int) -> pd.DataFrame:
    u = hw[hw["usable"]]
    rows = []
    for sid, g in u.groupby("stop_id"):
        per = g.groupby("route_id").agg(n=("h", "size"), b=("bunch", "mean")).query("n >= 5").sort_values("b", ascending=False)
        top = "; ".join(f"{names.get(r, r)} {100 * v.b:.0f}% (n={int(v.n)})" for r, v in per.head(3).iterrows())
        rows.append({"stop_id": sid, "n_headways": int(len(g)), "bunch_share": float(g["bunch"].mean()),
                     "gap_share": float(g["gap"].mean()), "n_routes": int(g["route_id"].nunique()), "top_routes": top})
    out = pd.DataFrame(rows)
    if stops is not None and len(out):
        out = out.merge(stops[["stop_id", "stop_name", "lon", "lat"]].assign(stop_id=lambda d: d["stop_id"].astype(str)),
                        on="stop_id", how="left")
    return out[out["n_headways"] >= min_n].reset_index(drop=True) if len(out) else out


def main() -> int:
    ap = argparse.ArgumentParser(description="Скупчення машин і нерівномірність інтервалів")
    ap.add_argument("--data", default="data")
    ap.add_argument("--geo", help="де лежить розклад static (за замовчуванням --data)")
    ap.add_argument("--out", help="куди писати (за замовчуванням <data>/parquet/analytics)")
    ap.add_argument("--bunch-ratio", type=float, default=0.35)
    ap.add_argument("--gap-ratio", type=float, default=2.0)
    ap.add_argument("--min-sched-s", type=float, default=240.0, help="мінімальний розкладовий інтервал, що враховується")
    ap.add_argument("--min-headway-s", type=float, default=5.0)
    ap.add_argument("--max-headway-s", type=float, default=3600.0)
    ap.add_argument("--min-route-headways", type=int, default=30)
    ap.add_argument("--min-stop-headways", type=int, default=10)
    args = ap.parse_args()
    data = Path(args.data)
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    if synthetic:
        print("УВАГА: дані штучні; симулятор не відтворює інтервали руху, результат лише перевіряє код.")
    static = latest_static(Path(args.geo or args.data), None)
    if not static or not static.exists():
        print("Немає розкладу (GTFS): без нього інтервали не порівняти.")
        return 1

    p = passages(df)
    hw = headways(p, args.min_headway_s, args.max_headway_s)
    print(f"Проїздів зупинок: {len(p)}; інтервалів між сусідніми машинами: {len(hw)}")
    if hw.empty:
        print("   інтервалів немає: замало проїздів кількох машин одного маршруту.")
        return 1
    arrays, day_class = schedule_arrays(static)
    hw["sched_h"] = scheduled_headway(hw, arrays, day_class)
    hw["ref"] = np.where(hw["sched_h"].notna(), "розклад", "факт")
    fallback = hw.groupby(["route_id", "stop_id"])["h"].transform("median")
    hw["sched_h"] = hw["sched_h"].fillna(fallback)
    hw["usable"] = hw["sched_h"] >= args.min_sched_s
    hw["ratio"] = hw["h"] / hw["sched_h"]
    hw["bunch"] = hw["usable"] & (hw["ratio"] < args.bunch_ratio)
    hw["gap"] = hw["usable"] & (hw["ratio"] > args.gap_ratio)
    u = hw[hw["usable"]]
    print(f"   із розкладовим інтервалом: {100 * (hw['ref'] == 'розклад').mean():.0f}%; "
          f"враховано (розкладовий інтервал від {args.min_sched_s / 60:.0f} хв): {len(u)}")
    if u.empty:
        print("   жодного інтервалу не враховано: маршрути надто часті або розклад не збігається з даними.")
        return 1

    names = {}
    try:
        t = read_tables(static)
        names = dict(zip(t["routes"]["route_id"], t["routes"].get("route_short_name", t["routes"]["route_id"])))
    except SystemExit:
        pass
    routes = cluster_routes(route_table(hw, names), args.min_route_headways)
    outd = Path(args.out) if args.out else out_dir(data)
    sp = outd / "stop_stats.parquet"
    stops = pd.read_parquet(sp) if sp.exists() else None
    stops_t = stop_table(hw, stops, names, args.min_stop_headways)
    events = hw[hw["bunch"]][["route_id", "stop_id", "day", "sod", "epoch", "vehicle_id", "prev_vehicle", "h", "sched_h", "ratio"]]
    events = events.assign(route_name=events["route_id"].map(names)).sort_values("ratio").reset_index(drop=True)

    by_hour = u.groupby("hour").agg(n=("h", "size"), bunch_share=("bunch", "mean"), gap_share=("gap", "mean"))
    summary = {"synthetic": synthetic, "passages": int(len(p)), "headways": int(len(hw)), "usable": int(len(u)),
               "bunch_share": round(float(u["bunch"].mean()), 4), "gap_share": round(float(u["gap"].mean()), 4),
               "bunch_ratio": args.bunch_ratio, "gap_ratio": args.gap_ratio, "min_sched_s": args.min_sched_s,
               "ref_schedule_share": round(float((hw["ref"] == "розклад").mean()), 3),
               "ewt_excess_s": round(ewt(u["h"].to_numpy()) - ewt(u["sched_h"].to_numpy()), 1),
               "days": sorted(p["day"].unique()), "silhouette": routes.attrs.get("silhouette"),
               "by_hour": {int(h): {"n": int(r.n), "bunch_share": round(float(r.bunch_share), 4),
                                    "gap_share": round(float(r.gap_share), 4)} for h, r in by_hour.iterrows()},
               "note": "Частки провалів і EWT оцінюються зверху: машини, яких немає у вимірах, збільшують інтервали."}
    outd.mkdir(parents=True, exist_ok=True)
    save_parquet(routes, outd / "bunching_routes.parquet")
    save_parquet(stops_t, outd / "bunching_stops.parquet")
    save_parquet(events, outd / "bunching_events.parquet")
    (outd / "bunching_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nСкупчень (інтервал < {args.bunch_ratio:.0%} розкладового): {100 * summary['bunch_share']:.1f}% інтервалів; "
          f"провалів (> {args.gap_ratio:g}×): {100 * summary['gap_share']:.1f}% (оцінка зверху)")
    print(f"Додатковий час очікування проти розкладу: {summary['ewt_excess_s']:.0f} с")
    good = routes[routes["n_headways"] >= args.min_route_headways]
    print(f"\nМаршрутів з {args.min_route_headways}+ інтервалами: {len(good)}. Найбільша частка скупчень:")
    for r in good.head(5).itertuples():
        print(f"   {r.route_name}: скупчень {100 * r.bunch_share:.0f}%, провалів {100 * r.gap_share:.0f}%, "
              f"інтервалів {r.n_headways}, розкл. інтервал {r.median_sched_s / 60:.0f} хв, {r.cluster_label}")
    if (routes["cluster"] >= 0).any():
        print("\nТипи маршрутів (k-середніх; силует " + f"{routes.attrs.get('silhouette', float('nan')):.2f}):")
        for lab, g in routes[routes["cluster"] >= 0].groupby("cluster_label"):
            print(f"   {lab}: {len(g)} маршрутів, середня частка скупчень {100 * g['bunch_share'].mean():.0f}%")
    if len(stops_t):
        print("\nЗупинки з найбільшою часткою скупчень (від " f"{args.min_stop_headways} інтервалів):")
        for r in stops_t.sort_values("bunch_share", ascending=False).head(5).itertuples():
            print(f"   {getattr(r, 'stop_name', r.stop_id)}: {100 * r.bunch_share:.0f}% ({r.n_headways} інтервалів)")
    print(f"\nЗбережено в {outd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())