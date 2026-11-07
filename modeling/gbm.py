#!/usr/bin/env python3
"""Прогноз часу проїзду відрізка градієнтним бустингом (scikit-learn).

Задача: машина виїжджає на відрізок між двома зупинками, а ми прогнозуємо, за скільки
секунд вона його проїде. Відомо: який це відрізок, коли, і як ця машина проїхала кілька
попередніх відрізків того самого рейсу (їх уже виміряно).

Модель вчиться не з нуля, а виправляє базовий прогноз B2 (медіана відрізка в цій частині
доби): ціль = log(факт / B2). Тому вона додає до базового прогнозу лише те, чого B2 не бачить:
як сьогодні їде саме ця машина, час усередині частини доби, особливості маршруту.

Ознаки:
  базові прогнози b0, b1, b2; довжина відрізка; номер зупинки; година, хвилина доби;
  день тижня; вихідний; маршрут; відхилення попередніх 1, 2, 3 відрізків цього рейсу від
  їхньої норми (dev1..dev3) та їхнє середнє; скільки відрізків рейсу вже пройдено.

Чесність (щоб не було "підглядання"):
  - для навчальних рядків норми B1/B2 рахуються без їхнього дня (залишаємо день за днем),
    тож рядок не бачить власного значення в нормі;
  - перевірка робиться на пізнішому дні, якого модель не бачила;
  - відхилення попередніх відрізків беруться лише з минулого того самого рейсу.

Потрібно 3+ днів. Для реальних даних доки замало, на штучних: --data data_sim.

Запуск:
    python modeling/gbm.py --data data_sim
    python modeling/gbm.py --data data_sim --test-days 2 --save
Залежності: pip install scikit-learn joblib
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import metrics, predict, split  # noqa: E402

FEATURES = [
    "b0", "b1", "b2", "seg_len_m", "stop_idx", "hour", "minute_of_day", "weekday",
    "is_weekend", "route_code", "dev1", "dev2", "dev3", "dev_mean", "n_before",
]
CATEGORICAL = ["route_code"]


def oof_baselines(train: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    """Базові прогнози для навчальних рядків без їхнього дня ("день за днем")."""
    parts = []
    for d in sorted(train["date"].unique()):
        rest = train[train["date"] != d]
        part = train[train["date"] == d]
        if rest.empty:
            continue
        parts.append(predict(rest, part, min_obs))
    return pd.concat(parts)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Відхилення попередніх відрізків цього ж рейсу від норми B2 (лише минуле)."""
    df = df.sort_values(["vehicle_id", "shape_id", "date", "pass_id", "stop_idx"]).copy()
    df["dev"] = df["travel_s"] / df["b2"] - 1
    grp = df.groupby(["vehicle_id", "shape_id", "date", "pass_id"], sort=False)["dev"]
    for k in (1, 2, 3):
        df[f"dev{k}"] = grp.shift(k)
    df["dev_mean"] = df[["dev1", "dev2", "dev3"]].mean(axis=1)
    df["n_before"] = grp.cumcount()
    return df


def prepare(df: pd.DataFrame, route_codes: dict) -> pd.DataFrame:
    df = df.copy()
    df["route_code"] = df["route_id"].map(route_codes).fillna(-1).astype(int)
    df["weekday"] = df["weekday"].astype(int)
    df["is_weekend"] = df["is_weekend"].astype(int)
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description="Прогноз часу проїзду бустингом")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--save", action="store_true", help="зберегти модель у models/")
    args = ap.parse_args()
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn joblib")
        return 1

    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if df["date"].nunique() < 3:
        print(f"Днів лише {df['date'].nunique()}: потрібно 3+. Для навчання коду візьміть "
              f"штучні дані: python modeling/simulate_segments.py ... --out data_sim")
        return 1
    train, test, note, _ = split(df, args.test_days, 0.3)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")

    t0 = time.time()
    tr = oof_baselines(train, args.min_obs)
    te = predict(train, test, args.min_obs)
    print(f"   базові прогнози пораховано за {time.time() - t0:.0f} с")
    tr, te = add_history(tr), add_history(te)

    routes = sorted(train["route_id"].unique())
    route_codes = {r: i for i, r in enumerate(routes)}
    tr, te = prepare(tr, route_codes), prepare(te, route_codes)

    cat_mask = [f in CATEGORICAL for f in FEATURES]
    # Ціль: log(факт / B2). Для підстрахування відкидаємо нульові значення.
    ok = (tr["travel_s"] > 0) & (tr["b2"] > 0)
    y_tr = np.log(tr.loc[ok, "travel_s"] / tr.loc[ok, "b2"])
    model = HistGradientBoostingRegressor(
        max_iter=args.max_iter, learning_rate=0.08, max_leaf_nodes=31,
        min_samples_leaf=100, l2_regularization=1.0, categorical_features=cat_mask,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)
    t0 = time.time()
    model.fit(tr.loc[ok, FEATURES], y_tr)
    print(f"   модель навчена за {time.time() - t0:.0f} с, ітерацій {model.n_iter_}")

    te["gbm"] = te["b2"] * np.exp(model.predict(te[FEATURES]))
    print(f"\n   {'прогноз':<8}{'MAE, с':>9}{'MedAE, с':>10}{'MAPE, %':>9}{'RMSE, с':>9}")
    rows = {}
    for name, col in (("B0", "b0"), ("B1", "b1"), ("B2", "b2"), ("B3", "b3"), ("GBM", "gbm")):
        m = metrics(te["travel_s"], te[col])
        rows[name] = m
        print(f"   {name:<8}{m['MAE']:>9.1f}{m['MedAE']:>10.1f}{m['MAPE%']:>9.1f}{m['RMSE']:>9.1f}")
    gain = 100 * (1 - rows["GBM"]["MAE"] / rows["B2"]["MAE"])
    gain3 = 100 * (1 - rows["GBM"]["MAE"] / rows["B3"]["MAE"])
    print(f"\n   GBM краще за B2 на {gain:.1f}% (за MAE), краще за B3 на {gain3:.1f}%")

    print("\n   за частинами доби (MAE, с): B2 -> GBM")
    for part, g in te.groupby("daypart"):
        print(f"     {part:<13} n={len(g):>6}  {metrics(g['travel_s'], g['b2'])['MAE']:.1f} -> "
              f"{metrics(g['travel_s'], g['gbm'])['MAE']:.1f}")

    no_hist = te["n_before"] == 0
    print(f"\n   перший відрізок рейсу (історії немає): {no_hist.mean():.0%} перевірки; "
          f"B2 {metrics(te.loc[no_hist, 'travel_s'], te.loc[no_hist, 'b2'])['MAE']:.1f} с -> "
          f"GBM {metrics(te.loc[no_hist, 'travel_s'], te.loc[no_hist, 'gbm'])['MAE']:.1f} с; "
          f"далі по рейсу: B2 {metrics(te.loc[~no_hist, 'travel_s'], te.loc[~no_hist, 'b2'])['MAE']:.1f} с -> "
          f"GBM {metrics(te.loc[~no_hist, 'travel_s'], te.loc[~no_hist, 'gbm'])['MAE']:.1f} с")

    sample = te.sample(min(20000, len(te)), random_state=0)
    imp = permutation_importance(
        model, sample[FEATURES], np.log(sample["travel_s"] / sample["b2"]),
        n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
    order = np.argsort(imp.importances_mean)[::-1]
    print("\n   що найбільше впливає на прогноз (чим більше, тим важливіше):")
    for i in order[:8]:
        print(f"     {FEATURES[i]:<14}{imp.importances_mean[i]:.4f}")

    if args.save:
        import joblib
        out = Path(args.data).parent / "models"
        out.mkdir(exist_ok=True)
        joblib.dump({"model": model, "features": FEATURES, "route_codes": route_codes},
                    out / "gbm_segment_time.joblib")
        print(f"\n   модель збережено: {out / 'gbm_segment_time.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())