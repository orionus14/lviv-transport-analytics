#!/usr/bin/env python3
"""Кластеризація відрізків за добовим профілем швидкості.

Мета: виділити типи відрізків між зупинками за тим, як змінюється швидкість протягом доби,
наприклад «сильно сповільнюється в пік», «їздить рівно весь день», «швидкий вночі».

Ознаки відрізка (за відрізками з достатньою кількістю вимірів):
  - відносний профіль: log(медіанна швидкість у частині доби / загальна медіанна швидкість)
    для будніх night, morning_peak, day, evening_peak, evening та для всіх вихідних годин;
  - рівень: log загальної медіанної швидкості.
Частини доби без даних (наприклад, ніч під час комендантської години, коли транспорт не
працює) пропускаються автоматично; для роботи потрібен хоча б один із двох піків.
Ознаки стандартизуються, кластеризація виконується методом k-середніх. Кількість кластерів
обирається за коефіцієнтом силуету (діапазон --k-min..--k-max) або задається через --k.

Результат: data/parquet/clusters/segment_clusters.parquet (seg_key, cluster, ознаки).
У звіті кожен кластер отримує словесний опис за своїм центроїдом.

Для карти додатково створюється <data>/clusters/segments_geo.parquet: кожен відрізок з геометрією
(шматок лінії маршруту між двома зупинками), номером кластера, описом і «тяжкістю»
(severity: 0 = пік майже не відчувається, більше = сильніше сповільнення в пік). Геометрія
береться з розкладу й shape_stops у каталозі --geo (за замовчуванням --data).

Якщо поруч є штучна «правильна відповідь» (<data>/sim_truth/segment_profile.parquet, її створює
simulate_segments.py), збіг кластерів із прихованими типами оцінюється індексом Ренда (ARI,
1 = повний збіг, 0 = випадковий розподіл) і чистотою кластерів.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PARTS = ["night", "morning_peak", "day", "evening_peak", "evening"]
FEATURES = [f"wd_{p}" for p in PARTS] + ["weekend", "level"]
MIN_CELL_OBS = 5


def build_features(df: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    df = df.copy()
    df["kmh"] = df["seg_len_m"] / df["travel_s"] * 3.6
    df = df[df["kmh"] > 0]                      # відрізки нульової довжини не мають швидкості
    overall = df.groupby("seg_key")["kmh"].agg(["median", "size"])
    overall = overall[overall["size"] >= min_obs]

    wd = df[~df["is_weekend"]]
    cells = wd.groupby(["seg_key", "daypart"])["kmh"].agg(["median", "size"]).reset_index()
    cells = cells[cells["size"] >= MIN_CELL_OBS]
    piv = cells.pivot(index="seg_key", columns="daypart", values="median")
    feats = pd.DataFrame(index=overall.index)
    for p in PARTS:
        feats[f"wd_{p}"] = np.log(piv[p].reindex(feats.index) / overall["median"]) if p in piv else np.nan
    we = df[df["is_weekend"]].groupby("seg_key")["kmh"].agg(["median", "size"])
    we = we[we["size"] >= MIN_CELL_OBS]
    feats["weekend"] = np.log(we["median"].reindex(feats.index) / overall["median"])
    feats["level"] = np.log(overall["median"])
    return feats


PART_NAMES = {"night": "ніч", "morning_peak": "ранк.пік", "day": "день", "evening_peak": "веч.пік",
              "evening": "вечір"}


def available_features(feats: pd.DataFrame) -> list[str]:
    """Ознаки, за якими в даних є хоч якісь значення."""
    return [c for c in FEATURES if c in feats and feats[c].notna().any()]


def peak_ratio(centroid: pd.Series) -> float:
    """Відношення швидкості в пік до загальної: середнє за наявними піками (ранковий, вечірній)."""
    vals = [centroid[c] for c in ("wd_morning_peak", "wd_evening_peak")
            if c in centroid.index and np.isfinite(centroid[c])]
    return float(np.exp(np.mean(vals))) if vals else float("nan")


def describe(centroid: pd.Series, level_q: tuple[float, float]) -> str:
    """Словесний опис кластера за центроїдом (у вихідних одиницях ознак)."""
    peak = peak_ratio(centroid)
    night = np.exp(centroid["wd_night"]) if "wd_night" in centroid.index and np.isfinite(centroid["wd_night"]) else np.nan
    if peak < 0.78:
        a = "сильно сповільнюється в пік"
    elif peak < 0.92:
        a = "помірно сповільнюється в пік"
    else:
        a = "майже без піків"
    if centroid["level"] < level_q[0]:
        b = "повільний"
    elif centroid["level"] > level_q[1]:
        b = "швидкий"
    else:
        b = "середній за швидкістю"
    extra = ", швидший вночі" if np.isfinite(night) and night > 1.1 else ""
    return f"{b}, {a}{extra}"


def export_geo(data: Path, geo: Path, df: pd.DataFrame, feats: pd.DataFrame,
               centers: pd.DataFrame, lq: tuple[float, float]) -> None:
    """Зберігає відрізки з геометрією та описом кластера для шару на карті."""
    processing = str(Path(__file__).resolve().parent.parent / "processing")
    if processing not in sys.path:
        sys.path.insert(0, processing)
    from export_anomalies import line_between
    from match_to_shapes import latest_static, load_static

    ss_path = geo / "parquet" / "static" / "shape_stops.parquet"
    static = latest_static(geo, None)
    if not ss_path.exists() or not static or not static.exists():
        print(f"   карту кластерів пропущено: у {geo} немає розкладу або shape_stops.parquet")
        return
    lines, _, _, route_names = load_static(static)
    along = pd.read_parquet(ss_path).set_index(["shape_id", "stop_idx"])["along_m"]

    peak = {c: peak_ratio(centers.loc[c]) for c in centers.index}
    order = sorted(peak, key=lambda c: -peak[c])         # severity 0: найменше сповільнення в пік
    severity = {c: i for i, c in enumerate(order)}
    label = {c: describe(centers.loc[c], lq) for c in centers.index}

    meta = df.drop_duplicates("seg_key").set_index("seg_key")[["shape_id", "stop_idx", "route_id"]]
    rows = []
    for key, r in feats.iterrows():
        m = meta.loc[key]
        line = lines.get(m["shape_id"])
        a = along.get((m["shape_id"], int(m["stop_idx"])), np.nan)
        b = along.get((m["shape_id"], int(m["stop_idx"]) + 1), np.nan)
        coords = line_between(line, a, b) if line is not None else None
        if not coords:
            continue
        c = int(r["cluster"])
        rows.append({"seg_key": key, "route_id": m["route_id"],
                     "route_name": route_names.get(m["route_id"], m["route_id"]),
                     "cluster": c, "label": label[c], "severity": severity[c],
                     "n_clusters": len(centers), "peak_ratio": peak[c],
                     "speed_kmh": float(np.exp(r["level"])), "geometry": json.dumps(coords),
                     "is_synthetic": bool(df["is_synthetic"].any()) if "is_synthetic" in df else False})
    out_dir = data / "clusters"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "segments_geo.parquet"
    tmp = target.with_name(target.name + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)
    print(f"   для карти збережено {target}: {len(rows)} відрізків із геометрією")


def main() -> int:
    ap = argparse.ArgumentParser(description="Кластеризація відрізків")
    ap.add_argument("--data", default="data")
    ap.add_argument("--min-obs", type=int, default=30,
                    help="мінімум вимірів відрізка, щоб він брав участь")
    ap.add_argument("--k", type=int, help="задати кількість кластерів (інакше підбирається)")
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--geo", help="де лежать static і shape_stops (за замовчуванням --data)")
    args = ap.parse_args()
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score, silhouette_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn")
        return 1

    data = Path(args.data)
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    feats = build_features(df, args.min_obs)
    total = len(feats)
    features = available_features(feats)
    missing = [PART_NAMES[p] for p in PARTS if f"wd_{p}" not in features]
    if missing:
        print("   немає даних для частин доби (пропущено): " + ", ".join(missing))
    if "wd_morning_peak" not in features and "wd_evening_peak" not in features:
        print("   немає даних жодного піку в будні: потрібні виміри ранкового або вечірнього піку "
              "(кілька робочих днів збору)")
        return 1
    feats = feats.dropna(subset=features, thresh=len(features) - 2)   # дозволено до двох порожніх ознак
    feats[features] = feats[features].fillna(feats[features].median())   # поодинокі порожні клітинки: типове значення
    print(f"Відрізків з {args.min_obs}+ вимірами: {total}; з достатнім профілем: {len(feats)}")
    if len(feats) < 20:
        print("   замало відрізків для кластеризації (потрібно хоча б 20)")
        return 1

    X = StandardScaler().fit_transform(feats[features])
    if args.k:
        best_k = args.k
        print(f"   кількість кластерів задано: {best_k}")
    else:
        print("   кількість кластерів  силует (чим більше, тим чіткіше розділення)")
        scores = {}
        for k in range(args.k_min, min(args.k_max, len(feats) - 1) + 1):
            lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
            scores[k] = silhouette_score(X, lab)
            print(f"      {k:>2}                  {scores[k]:.3f}")
        best_k = max(scores, key=scores.get)
        print(f"   обрано {best_k} (найвищий силует)")
    km = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(X)
    feats["cluster"] = km.labels_

    centers = feats.groupby("cluster")[features].mean()
    lq = (feats["level"].quantile(1 / 3), feats["level"].quantile(2 / 3))
    sizes = feats["cluster"].value_counts().sort_index()
    shown = [p for p in PARTS if f"wd_{p}" in features]
    print("\n   кластери (відносна швидкість у частині доби до загальної медіани; 1.00 = така сама):")
    print(f"   {'№':>2} {'відрізків':>9} " + " ".join(f"{PART_NAMES[p]:>8}" for p in shown)
          + f" {'вих.':>6} {'км/год':>7}  опис")
    for c in centers.index:
        r = centers.loc[c]
        cells = " ".join(f"{np.exp(r[f'wd_{p}']):>8.2f}" for p in shown)
        weekend = f"{np.exp(r['weekend']):>6.2f}" if "weekend" in features else f"{'—':>6}"
        print(f"   {c:>2} {sizes[c]:>9} {cells} {weekend} {np.exp(r['level']):>7.1f}  {describe(r, lq)}")

    truth_path = data / "sim_truth" / "segment_profile.parquet"
    if truth_path.exists():
        truth = pd.read_parquet(truth_path).set_index("seg_key")["peak_strength"]
        common = feats.index.intersection(truth.index)
        if len(common) >= 20:
            ari = adjusted_rand_score(truth.loc[common].astype(str), feats.loc[common, "cluster"])
            tab = pd.crosstab(feats.loc[common, "cluster"], truth.loc[common])
            purity = tab.max(axis=1).sum() / tab.values.sum()
            print(f"\n   перевірка за штучною правильною відповіддю ({len(common)} відрізків):")
            print(f"   індекс Ренда (ARI) {ari:.2f}, чистота кластерів {purity:.0%}")
            print("   кластер × прихований тип (0 = пік не відчувається, 1 = звичайний, 1.7 = сильний):")
            print("   " + tab.to_string().replace("\n", "\n   "))

    out_dir = data / "parquet" / "clusters"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "segment_clusters.parquet"
    tmp = target.with_name(target.name + ".tmp")
    feats.reset_index().to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)
    print(f"\n   збережено {target}")
    export_geo(data, Path(args.geo) if args.geo else data, df, feats, centers, lq)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())