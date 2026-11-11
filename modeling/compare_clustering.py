#!/usr/bin/env python3
"""Порівняння методів кластеризації: k-середніх і DBSCAN.

Дві задачі за однаковими ознаками (добовий профіль швидкості, див. clustering.py):
  - відрізки між зупинками;
  - маршрути (профіль швидкості маршруту в цілому).

Для кожного методу виводяться:
  - кількість кластерів і частка «шуму» (для DBSCAN: об'єкти, не віднесені до жодного кластера);
  - силует (чим більше, тим чіткіше розділення), індекс Девіса-Болдіна (чим менше, тим краще);
  - стійкість: збіг (ARI) розбиття на 80% випадкових підвибірок із розбиттям на всіх об'єктах.
Якщо поруч є штучна «правильна відповідь» (sim_truth/segment_profile.parquet), додається збіг
із прихованими типами відрізків (ARI) для обох методів.

Параметри DBSCAN підбираються без міток: radius eps за сіткою значень, що максимізує силует
(шум у розрахунок силуету не входить), min_samples = --min-samples.

Результат: <data>/parquet/clusters/method_comparison.json (для звіту й інтерфейсу).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clustering import PARTS, available_features, build_features  # noqa: E402


def prepare_matrix(feats: pd.DataFrame):
    """Стандартизована матриця ознак; ознаки без даних відкидаються, поодинокі прогалини заповнюються медіаною."""
    from sklearn.preprocessing import StandardScaler
    cols = available_features(feats)
    f = feats.dropna(subset=cols, thresh=max(len(cols) - 2, 1)).copy()
    f[cols] = f[cols].fillna(f[cols].median())
    return f, StandardScaler().fit_transform(f[cols]), cols


def fit_kmeans(X, k_min: int, k_max: int, k_fixed: int | None = None):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = None
    ks = [k_fixed] if k_fixed else range(k_min, min(k_max, len(X) - 1) + 1)
    for k in ks:
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        s = silhouette_score(X, lab)
        if best is None or s > best[0]:
            best = (s, k, lab)
    return {"k": best[1]}, best[2]


def fit_dbscan(X, min_samples: int):
    """DBSCAN із підбором eps за найвищим силуетом (шум не рахується); None, якщо кластерів не знайдено."""
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors
    kth = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
    grid = np.unique(np.round(np.quantile(kth, np.linspace(0.3, 0.98, 18)), 3))
    best = None
    for eps in grid:
        lab = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X)
        mask = lab >= 0
        n = len(set(lab[mask]))
        if n < 2 or mask.sum() < 10 or mask.mean() < 0.5:
            continue
        s = silhouette_score(X[mask], lab[mask])
        if best is None or s > best[0]:
            best = (s, float(eps), lab)
    if best is None:
        return None, None
    return {"eps": best[1], "min_samples": min_samples}, best[2]


def internal_metrics(X, lab) -> dict:
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    mask = lab >= 0
    n = len(set(lab[mask]))
    out = {"clusters": n, "noise_share": round(float(1 - mask.mean()), 3)}
    if n >= 2 and mask.sum() > n:
        out["silhouette"] = round(float(silhouette_score(X[mask], lab[mask])), 3)
        out["davies_bouldin"] = round(float(davies_bouldin_score(X[mask], lab[mask])), 3)
    return out


def stability(X, method: str, params: dict, full_labels, rounds: int = 10, seed: int = 0) -> float:
    """Середній ARI між розбиттям на підвибірці (80%) і розбиттям на всіх об'єктах (шум — окремий клас)."""
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(rounds):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        if method == "kmeans":
            lab = KMeans(n_clusters=params["k"], n_init=5, random_state=int(rng.integers(1_000_000))).fit_predict(X[idx])
        else:
            lab = DBSCAN(eps=params["eps"], min_samples=params["min_samples"]).fit_predict(X[idx])
        vals.append(adjusted_rand_score(full_labels[idx], lab))
    return round(float(np.mean(vals)), 3)


def compare(name: str, feats: pd.DataFrame, args, truth: pd.Series | None) -> dict:
    from sklearn.metrics import adjusted_rand_score
    f, X, cols = prepare_matrix(feats)
    print(f"\n=== {name}: {len(f)} об'єктів, ознак {len(cols)} ===")
    if len(f) < 20:
        print("   замало об'єктів для порівняння (потрібно хоча б 20)")
        return {"objects": len(f)}
    res = {"objects": len(f), "features": cols}
    runs = {"kmeans": fit_kmeans(X, args.k_min, args.k_max, args.k),
            "dbscan": fit_dbscan(X, args.min_samples)}
    print(f"   {'метод':<9}{'кластерів':>10}{'шум':>7}{'силует':>8}{'Д-Б':>7}{'стійкість':>11}"
          + (f"{'ARI з істиною':>15}" if truth is not None else "") + "  параметри")
    for method, (params, lab) in runs.items():
        if lab is None:
            print(f"   {method:<9} не знайшов кластерів за жодного eps (дані без густих груп)")
            res[method] = {"found": False}
            continue
        m = internal_metrics(X, lab)
        m["stability_ari"] = stability(X, method, params, lab)
        m["params"] = params
        line = (f"   {method:<9}{m['clusters']:>10}{100 * m['noise_share']:>6.0f}%"
                f"{m.get('silhouette', float('nan')):>8.3f}{m.get('davies_bouldin', float('nan')):>7.2f}"
                f"{m['stability_ari']:>11.2f}")
        if truth is not None:
            t = truth.reindex(f.index)
            ok = t.notna().to_numpy()
            if ok.sum() >= 20:
                m["ari_truth"] = round(float(adjusted_rand_score(t[ok], lab[ok])), 3)
                line += f"{m['ari_truth']:>15.2f}"
        print(line + "  " + ", ".join(f"{k}={v}" for k, v in params.items()))
        res[method] = m
    if "dbscan" in res and res["dbscan"].get("noise_share", 0) > 0.1:
        print("   Примітка: силует DBSCAN рахується без шуму, тож за великої частки шуму він завищений; "
              "порівнювати його з k-середніх слід разом зі часткою шуму й стійкістю.")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Порівняння k-середніх і DBSCAN")
    ap.add_argument("--data", default="data")
    ap.add_argument("--min-obs", type=int, default=30, help="мінімум вимірів відрізка")
    ap.add_argument("--min-obs-route", type=int, default=200, help="мінімум вимірів маршруту")
    ap.add_argument("--min-samples", type=int, default=5, help="min_samples для DBSCAN")
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--k", type=int, help="задати кількість кластерів k-середніх (інакше за силуетом)")
    args = ap.parse_args()
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn")
        return 1
    data = Path(args.data)
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    if synthetic:
        print("УВАГА: дані штучні; порівняння перевіряє метод, а не описує реальний рух.")
    if not any(p in set(df["daypart"]) for p in ("morning_peak", "evening_peak")):
        print("У даних немає вимірів жодного піку: профілі швидкості неінформативні.")
        return 1

    truth = None
    tp = data / "sim_truth" / "segment_profile.parquet"
    if tp.exists():
        truth = pd.read_parquet(tp).set_index("seg_key")["peak_strength"].round(2).astype(str)

    seg = compare("Відрізки", build_features(df, args.min_obs), args, truth)
    route_df = df.assign(seg_key=df["route_id"])
    route = compare("Маршрути", build_features(route_df, args.min_obs_route), args, None)

    out = data / "parquet" / "clusters"
    out.mkdir(parents=True, exist_ok=True)
    (out / "method_comparison.json").write_text(
        json.dumps({"synthetic": synthetic, "segments": seg, "routes": route}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nЗбережено {out / 'method_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())