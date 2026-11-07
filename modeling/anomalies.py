#!/usr/bin/env python3
"""Пошук аномальних відрізків: де машина їхала помітно довше, ніж зазвичай.

Для кожного виміру рахуємо z-оцінку "наскільки повільніше за очікуване, у звичних
розкидах цього відрізка":
    r = log(факт / очікуване);  z = r / sigma_відрізка (сигма береться з навчальних даних,
    стійким способом, щоб самі аварії її не роздували).

Три способи (очікуване / як рахуємо):
  M1  очікуване = B2 (норма відрізка в цій частині доби). Проста статистика.
  M2  очікуване = прогноз GBM. Враховує, як машина їхала до цього.
      Плюс: менше хибних тривог на "повільній, але стабільно повільній" машині.
      Мінус: повільна ділянка, що триває, поступово "вчить" прогноз і ховає аварію.
  M3  аварія тримається: обидва останні відрізки рейсу мають z M1 високий
      (score = min(z_цього, z_попереднього)). Лише минуле, тож годиться для живого режиму;
      спрацьовує з затримкою в один відрізок, але майже не дає випадкових тривог.

Якщо в даних є колонка injected_anomaly (штучні дані), скрипт чесно рахує:
  - на рівні вимірів: середню точність (average precision), а для порогів 2.5 / 3.5 / 5
    precision (скільки з позначених справді аварії), recall (скільки аварій знайдено);
  - на рівні подій: яка частка вставлених аварій (ряд відрізків поспіль) виявлена хоч
    раз, і скільки хибних тривог припадає на 1000 рейсів.
Для справжніх даних міток немає: друкується лише кількість тривог і найсильніші випадки.

Запуск:
    python modeling/anomalies.py --data data_sim
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import predict, split  # noqa: E402
from gbm import (CATEGORICAL, FEATURES, add_history, oof_baselines,  # noqa: E402
                 prepare)

THRESHOLDS = (2.5, 3.5, 5.0)
MIN_SEG_OBS = 30


def robust_sigma(r: pd.Series) -> float:
    med = r.median()
    return float(1.4826 * (r - med).abs().median())


def sigma_tables(tr: pd.DataFrame, col: str):
    """Сигма розкиду log-відношення: по відрізку, інакше по маршруту, інакше загальна."""
    r = np.log(tr["travel_s"] / tr[col])
    d = pd.DataFrame({"seg_key": tr["seg_key"], "route_id": tr["route_id"], "r": r})
    glob = robust_sigma(d["r"])
    seg = d.groupby("seg_key")["r"].agg(["size", robust_sigma])
    seg = seg[seg["size"] >= MIN_SEG_OBS]["robust_sigma"]
    route = d.groupby("route_id")["r"].apply(robust_sigma)
    return seg, route, glob


def zscore(df: pd.DataFrame, expected_col: str, tables) -> pd.Series:
    seg, route, glob = tables
    sigma = df["seg_key"].map(seg).fillna(df["route_id"].map(route)).fillna(glob)
    sigma = sigma.clip(lower=0.05)
    return np.log(df["travel_s"] / df[expected_col]) / sigma


def pair_score(df: pd.DataFrame, z: pd.Series) -> pd.Series:
    """min(z цього відрізка, z попереднього відрізка того ж рейсу), лише минуле."""
    key = [df["vehicle_id"], df["shape_id"], df["date"], df["pass_id"]]
    prev = z.groupby(key, sort=False).shift(1)
    return np.fmin(z, prev).where(prev.notna(), -np.inf)


def event_ids(df: pd.DataFrame) -> pd.Series:
    """Номер вставленої аварії: ряд відрізків поспіль з injected_anomaly в одному рейсі."""
    inj = df["injected_anomaly"].to_numpy(bool)
    same_pass = (df[["vehicle_id", "shape_id", "date", "pass_id"]]
                 == df[["vehicle_id", "shape_id", "date", "pass_id"]].shift()).all(axis=1).to_numpy()
    start = inj & ~(np.roll(inj, 1) & same_pass)
    eid = np.cumsum(start)
    return pd.Series(np.where(inj, eid, 0), index=df.index)


def evaluate(df: pd.DataFrame, scores: dict) -> None:
    from sklearn.metrics import average_precision_score
    y = df["injected_anomaly"].to_numpy(bool)
    eid = event_ids(df)
    n_events = int(eid.max())
    n_pass = df.groupby(["vehicle_id", "shape_id", "date", "pass_id"]).ngroups
    print(f"\n   у перевірці: {len(df)} вимірів, вставлених аварій (рядів) {n_events}, "
          f"аварійних вимірів {int(y.sum())} ({y.mean():.2%}), рейсів {n_pass}")
    print(f"\n   {'метод':<6}{'AP':>6}   поріг  позначено   precision  recall  "
          f"аварій знайдено   хибних тривог на 1000 рейсів")
    for name, s in scores.items():
        s = s.replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy()
        ap = average_precision_score(y, s)
        for i, t in enumerate(THRESHOLDS):
            flag = s >= t
            tp = int((flag & y).sum())
            prec = tp / flag.sum() if flag.sum() else float("nan")
            rec = tp / y.sum()
            found = len(set(eid[flag & y]) - {0}) / n_events
            false_pass = df.loc[flag & ~y].groupby(
                ["vehicle_id", "shape_id", "date", "pass_id"]).ngroups
            head = f"{name:<6}{ap:>6.3f}" if i == 0 else " " * 12
            print(f"   {head}   {t:<5}{int(flag.sum()):>9}   {prec:>9.2f}  {rec:>6.2f}  "
                  f"{found:>14.0%}   {1000 * false_pass / n_pass:>10.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Пошук аномальних відрізків")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--top", type=int, default=10, help="скільки найсильніших випадків друкувати")
    args = ap.parse_args()
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn joblib")
        return 1
    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if df["date"].nunique() < 3:
        print("Днів менше трьох: для норм потрібно 3+. Візьміть штучні: --data data_sim")
        return 1
    train, test, note, _ = split(df, args.test_days, 0.3)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")

    t0 = time.time()
    tr = oof_baselines(train, args.min_obs)
    te = predict(train, test, args.min_obs)
    tr, te = add_history(tr), add_history(te)
    codes = {r: i for i, r in enumerate(sorted(train["route_id"].unique()))}
    tr, te = prepare(tr, codes), prepare(te, codes)
    ok = (tr["travel_s"] > 0) & (tr["b2"] > 0)
    model = HistGradientBoostingRegressor(
        max_iter=args.max_iter, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=[f in CATEGORICAL for f in FEATURES],
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)
    model.fit(tr.loc[ok, FEATURES], np.log(tr.loc[ok, "travel_s"] / tr.loc[ok, "b2"]))
    tr["gbm"] = tr["b2"] * np.exp(model.predict(tr[FEATURES]))
    te["gbm"] = te["b2"] * np.exp(model.predict(te[FEATURES]))
    print(f"   норми й модель готові за {time.time() - t0:.0f} с")

    tb2, tgbm = sigma_tables(tr, "b2"), sigma_tables(tr, "gbm")
    print(f"   типовий розкид (сигма log-відношення): M1 {tb2[2]:.2f}, M2 {tgbm[2]:.2f}")

    te = te.sort_values(["vehicle_id", "shape_id", "date", "pass_id", "stop_idx"]).reset_index(drop=True)
    z1 = zscore(te, "b2", tb2)
    z2 = zscore(te, "gbm", tgbm)
    scores = {"M1": z1, "M2": z2, "M3": pair_score(te, z1)}
    te["z1"], te["z3"] = z1, scores["M3"]

    if "injected_anomaly" in te:
        evaluate(te, scores)
    else:
        print("\n   міток аварій немає (справжні дані): друкую лише кількість тривог")
        for name, s in scores.items():
            s = s.replace([np.inf, -np.inf], np.nan)
            print(f"   {name}: " + ", ".join(f"z>={t}: {int((s >= t).sum())}" for t in THRESHOLDS))

    top = te.sort_values("z3", ascending=False).head(args.top)
    print(f"\n   {args.top} найсильніших випадків (M3: два відрізки поспіль помітно довші за норму):")
    for _, r in top.iterrows():
        extra = " [вставлена аварія]" if r.get("injected_anomaly") else ""
        print(f"     {r['t_from']:%Y-%m-%d %H:%M} машина {r['vehicle_id']} маршрут {r['route_id']} "
              f"відрізок {r['seg_key']}: {r['travel_s']:.0f} с замість ~{r['b2']:.0f} с "
              f"(z={r['z3']:.1f}){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())