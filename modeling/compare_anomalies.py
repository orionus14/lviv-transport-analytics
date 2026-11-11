#!/usr/bin/env python3
"""Порівняння методів пошуку аномальних відрізків.

Методи:
  M1   z-оцінка відхилення від норми відрізка (див. anomalies.py);
  M3   два відрізки рейсу поспіль із високим z (див. anomalies.py);
  IF   ізольований ліс (Isolation Forest): аномальним вважається вимір, який легко «відокремити»
       від решти за набором ознак;
  LOF  локальний коефіцієнт викиду (Local Outlier Factor): вимір, густина оточення якого
       помітно менша за густину оточення сусідів.

Ознаки для IF і LOF (однакові): z-оцінка M1 цього відрізка, z-оцінка попереднього відрізка
рейсу, логарифм часу проїзду, логарифм довжини відрізка, година доби (sin/cos), вихідний.
IF і LOF навчаються на навчальних днях без міток, оцінюються на днях перевірки.

Щоб порівняння було чесним, оцінки методів мають різні шкали, тому крім середньої точності (AP)
порівнюється рівний «бюджет тривог»: кожен метод позначає однакову кількість вимірів з найбільшою
оцінкою (--budget-share, за замовчуванням 1% вимірів перевірки). Для штучних даних (колонка injected_anomaly) друкуються
precision, recall, частка знайдених аварій і хибні тривоги на 1000 рейсів. Для справжніх даних міток
немає: друкується кількість тривог і збіг методів (частка спільних серед позначених).

Результат: <data>/parquet/anomalies/method_comparison.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anomalies import event_ids, pair_score, sigma_tables, zscore  # noqa: E402
from baselines import predict, split  # noqa: E402
from gbm import oof_baselines  # noqa: E402

PASS_KEY = ["vehicle_id", "shape_id", "date", "pass_id"]


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(PASS_KEY + ["stop_idx"]).reset_index(drop=True)


def feature_matrix(df: pd.DataFrame, z1: pd.Series) -> pd.DataFrame:
    prev = z1.groupby([df[k] for k in PASS_KEY], sort=False).shift(1)
    hour = df["t_from"].dt.hour + df["t_from"].dt.minute / 60
    return pd.DataFrame({
        "z": z1.clip(-10, 10).to_numpy(),
        "z_prev": prev.clip(-10, 10).fillna(0.0).to_numpy(),
        "log_travel": np.log(df["travel_s"].clip(lower=1)).to_numpy(),
        "log_len": np.log(df["seg_len_m"].clip(lower=1)).to_numpy(),
        "hour_sin": np.sin(2 * np.pi * hour / 24).to_numpy(),
        "hour_cos": np.cos(2 * np.pi * hour / 24).to_numpy(),
        "weekend": df["is_weekend"].astype(float).to_numpy(),
    })


def top_budget(score: np.ndarray, n: int) -> np.ndarray:
    """Позначає n вимірів із найбільшою оцінкою."""
    flag = np.zeros(len(score), bool)
    if n > 0:
        flag[np.argsort(-score, kind="stable")[:n]] = True
    return flag


def main() -> int:
    ap = argparse.ArgumentParser(description="Порівняння методів пошуку аномалій")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--budget-share", type=float, default=0.01, help="частка вимірів, яку позначає кожен метод")
    ap.add_argument("--lof-neighbors", type=int, default=30)
    ap.add_argument("--lof-sample", type=int, default=20000, help="розмір навчальної вибірки LOF")
    args = ap.parse_args()
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.metrics import average_precision_score
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn")
        return 1
    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if df["date"].nunique() < 3:
        print("Днів менше трьох: для норм потрібно 3+.")
        return 1
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    if synthetic:
        print("УВАГА: дані штучні; порівняння перевіряє методи, а не описує реальний рух.")
    train, test, note, _ = split(df, args.test_days, 0.3)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")

    tr = ordered(oof_baselines(train, args.min_obs))
    te = ordered(predict(train, test, args.min_obs))
    tables = sigma_tables(tr, "b2")
    z_tr, z_te = zscore(tr, "b2", tables), zscore(te, "b2", tables)
    f_tr, f_te = feature_matrix(tr, z_tr), feature_matrix(te, z_te)
    ok = np.isfinite(f_tr).all(axis=1).to_numpy()
    f_tr = f_tr[ok]
    scaler = StandardScaler().fit(f_tr)
    Xtr, Xte = scaler.transform(f_tr), scaler.transform(f_te.fillna(0.0))

    scores = {"M1": z_te.replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy(),
              "M3": pair_score(te, z_te).replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy()}
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr)
    scores["IF"] = -iso.score_samples(Xte)
    rng = np.random.default_rng(0)
    sample = Xtr[rng.choice(len(Xtr), min(args.lof_sample, len(Xtr)), replace=False)]
    lof = LocalOutlierFactor(n_neighbors=args.lof_neighbors, novelty=True).fit(sample)
    scores["LOF"] = -lof.score_samples(Xte)

    budget = max(int(round(args.budget_share * len(te))), 1)
    print(f"   бюджет тривог: {budget} вимірів із {len(te)} ({100 * args.budget_share:.1f}% вимірів на кожен метод)")
    flags = {name: top_budget(s, budget) for name, s in scores.items()}
    result = {"synthetic": synthetic, "budget": budget, "tested": int(len(te)), "methods": {}}

    if "injected_anomaly" in te:
        y = te["injected_anomaly"].to_numpy(bool)
        eid = event_ids(te)
        n_events = int(eid.max())
        n_pass = te.groupby(PASS_KEY).ngroups
        print(f"   вставлених аварій {n_events}, аварійних вимірів {int(y.sum())} ({y.mean():.2%}), рейсів {n_pass}")
        print(f"\n   {'метод':<6}{'AP':>7}{'precision':>11}{'recall':>8}{'аварій знайдено':>17}{'хибних тривог/1000 рейсів':>28}")
        for name, s in scores.items():
            fl = flags[name]
            tp = int((fl & y).sum())
            prec = tp / fl.sum() if fl.sum() else float("nan")
            found = len(set(eid[fl & y]) - {0}) / n_events
            false_pass = te.loc[fl & ~y].groupby(PASS_KEY).ngroups
            row = {"ap": round(float(average_precision_score(y, s)), 3), "precision": round(prec, 3),
                   "recall": round(tp / y.sum(), 3), "events_found": round(found, 3),
                   "false_alarms_per_1000": round(1000 * false_pass / n_pass, 1)}
            result["methods"][name] = row
            print(f"   {name:<6}{row['ap']:>7.3f}{row['precision']:>11.2f}{row['recall']:>8.2f}"
                  f"{found:>17.0%}{row['false_alarms_per_1000']:>28.1f}")
    else:
        print("\n   міток аварій немає (справжні дані): показую лише збіг методів")
        names = list(flags)
        print(f"   {'':<6}" + "".join(f"{n:>7}" for n in names) + "   (частка спільних серед позначених)")
        for a in names:
            cells = []
            for b in names:
                inter = int((flags[a] & flags[b]).sum())
                cells.append(f"{inter / max(int(flags[a].sum()), 1):>7.2f}")
            print(f"   {a:<6}" + "".join(cells))
        result["overlap_note"] = "частка вимірів, позначених методом рядка, які позначив і метод стовпця"
        top = te.assign(score=scores["IF"]).sort_values("score", ascending=False).head(5)
        print("\n   5 найсильніших випадків за ізольованим лісом:")
        for _, r in top.iterrows():
            print(f"     {r['t_from']:%Y-%m-%d %H:%M} маршрут {r['route_id']} відрізок {r['seg_key']}: "
                  f"{r['travel_s']:.0f} с замість ~{r['b2']:.0f} с")

    out = Path(args.data) / "parquet" / "anomalies"
    out.mkdir(parents=True, exist_ok=True)
    (out / "method_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено {out / 'method_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())