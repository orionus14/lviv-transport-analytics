#!/usr/bin/env python3
"""Перевірка методів пошуку аномалій: вставка аварій у справжні виміри.

Проблема: у справжніх даних немає міток аномалій, а штучні аварії симулятора створені так, що
їх легко знаходить z-оцінка. Тут тло беруться зі справжніх вимірів (будь-якої таблиці ознак), а
аварії з відомою «правдою» вставляються в день перевірки поверх них. Три типи:
  slowdown  затор чи аварія: час відрізка в 2-5 разів більший, 1-3 відрізки поспіль;
  stop      тривала зупинка: до часу відрізка додається 120-600 с, один відрізок;
  fast      збій даних: час у 2-4 рази менший за реальний, один відрізок.
Методи (див. compare_anomalies.py): M1 (лише повільніші за норму), M1± (двобічний варіант M1:
|z|, бачить і занадто швидкі виміри), M3, IF (ізольований ліс), LOF, а також AE
(автоенкодер: нейромережа стискає ознаки вимірів і відновлює їх; аномальним вважається вимір,
який відновлюється погано). Ознаки IF, LOF і AE однакові.

Вставка повторюється --repeats разів із різними випадковими аваріями, показники усереднюються:
  AP        середня точність (без порогу), середнє ± розкид за повторами;
  при рівному бюджеті тривог (--budget-share від вимірів перевірки): precision, частка знайдених
  аварій (подій) загалом і за типами, хибні тривоги на 1000 рейсів.
Справжні виміри тла можуть самі містити аномалії; вони рахуються хибними тривогами, тому
показники скромніші, ніж на чистому тлі, але чесні.

Результат: <data>/parquet/anomalies/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anomalies import pair_score, sigma_tables, zscore  # noqa: E402
from baselines import predict, split  # noqa: E402
from compare_anomalies import PASS_KEY, feature_matrix, ordered, top_budget  # noqa: E402
from gbm import oof_baselines  # noqa: E402

TYPES = ("slowdown", "stop", "fast")
TYPE_P = (0.5, 0.3, 0.2)
METHODS = ("M1", "M1±", "M3", "IF", "LOF", "AE")


def segment_runs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Для кожного рядка: скільки рядків (разом із ним) лишилося до кінця неперервного ряду відрізків."""
    same = (df[PASS_KEY] == df[PASS_KEY].shift()).all(axis=1)
    run = (~(same & (df["stop_idx"].diff() == 1))).cumsum().to_numpy()
    size = pd.Series(run).groupby(run).transform("size").to_numpy()
    rank = pd.Series(run).groupby(run).cumcount().to_numpy()
    return size - rank, run


def inject(df: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """Копія df зі вставленими аваріями: колонки travel_s, inj_event (номер події, 0 = немає), inj_type."""
    out = df.copy()
    travel = out["travel_s"].to_numpy(float).copy()
    left, _ = segment_runs(out)
    n_pass = out.groupby(PASS_KEY).ngroups
    n_events = max(int(round(rate * n_pass)), 1)
    event = np.zeros(len(out), int)
    kind = np.full(len(out), "", dtype=object)
    used = np.zeros(len(out), bool)
    starts = rng.permutation(len(out))
    placed = 0
    for s in starts:
        if placed >= n_events:
            break
        t = rng.choice(TYPES, p=TYPE_P)
        length = int(rng.integers(1, 4)) if t == "slowdown" else 1
        if left[s] < length or used[max(s - 1, 0):s + length + 1].any():
            continue
        sl = slice(s, s + length)
        if t == "slowdown":
            travel[sl] *= rng.uniform(2.0, 5.0)
        elif t == "stop":
            travel[sl] += rng.uniform(120.0, 600.0)
        else:
            travel[sl] = np.maximum(travel[sl] * rng.uniform(0.25, 0.5), 3.0)
        placed += 1
        event[sl], kind[sl], used[sl] = placed, t, True
    out["travel_s"] = travel
    out["inj_event"], out["inj_type"] = event, kind
    return out


def ap_score(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def main() -> int:
    ap = argparse.ArgumentParser(description="Перевірка методів аномалій вставкою аварій у справжні виміри")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--rate", type=float, default=0.03, help="кількість вставлених подій на рейс")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--budget-share", type=float, default=0.01)
    ap.add_argument("--lof-neighbors", type=int, default=30)
    ap.add_argument("--fit-sample", type=int, default=20000, help="розмір навчальної вибірки LOF і AE")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn")
        return 1
    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    if synthetic:
        print("УВАГА: тло штучне; результат перевіряє код, а не описує реальний рух.")
    if "injected_anomaly" in df and df["injected_anomaly"].any():
        print("   аварії симулятора тут вважаються звичайним тлом; оцінюються лише вставлені цим скриптом.")
    train, test, note, warn = split(df, args.test_days, 0.3)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")
    if warn:
        print("   УВАГА: " + warn)

    tr = ordered(oof_baselines(train, args.min_obs))
    te = ordered(predict(train, test, args.min_obs))
    tables = sigma_tables(tr, "b2")
    f_tr = feature_matrix(tr, zscore(tr, "b2", tables))
    f_tr = f_tr[np.isfinite(f_tr).all(axis=1)]
    scaler = StandardScaler().fit(f_tr)
    Xtr = scaler.transform(f_tr)
    rng = np.random.default_rng(args.seed)
    sample = Xtr[rng.choice(len(Xtr), min(args.fit_sample, len(Xtr)), replace=False)]
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr)
    lof = LocalOutlierFactor(n_neighbors=args.lof_neighbors, novelty=True).fit(sample)
    ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), max_iter=300, random_state=0).fit(sample, sample)
    print(f"   детектори навчено; вставка аварій: {args.repeats} повторів, {args.rate} подій на рейс")

    per = {m: {"ap": [], "precision": [], "recall": [], "events": [], "false": [],
               **{f"ev_{t}": [] for t in TYPES}} for m in METHODS}
    n_pass = te.groupby(PASS_KEY).ngroups
    for rep in range(args.repeats):
        inj = inject(te, args.rate, np.random.default_rng(args.seed + 1 + rep))
        y = (inj["inj_event"] > 0).to_numpy()
        z1 = zscore(inj, "b2", tables)
        X = scaler.transform(feature_matrix(inj, z1).fillna(0.0))
        scores = {"M1": z1.replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy(),
                  "M1±": z1.abs().replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy(),
                  "M3": pair_score(inj, z1).replace([np.inf, -np.inf], np.nan).fillna(-99).to_numpy(),
                  "IF": -iso.score_samples(X), "LOF": -lof.score_samples(X),
                  "AE": ((ae.predict(X) - X) ** 2).mean(axis=1)}
        budget = max(int(round(args.budget_share * len(inj))), 1)
        ev = inj["inj_event"].to_numpy()
        kinds = inj.groupby("inj_event")["inj_type"].first()
        for m in METHODS:
            s = scores[m]
            flag = top_budget(s, budget)
            hit = set(ev[flag & y])
            tp = int((flag & y).sum())
            per[m]["ap"].append(ap_score(y, s))
            per[m]["precision"].append(tp / flag.sum())
            per[m]["recall"].append(tp / y.sum())
            per[m]["events"].append(len(hit) / len(kinds))
            per[m]["false"].append(1000 * inj.loc[flag & ~y].groupby(PASS_KEY).ngroups / n_pass)
            for t in TYPES:
                ids = set(kinds.index[kinds == t])
                per[m][f"ev_{t}"].append(len(hit & ids) / len(ids) if ids else np.nan)

    def ms(v, digits=2, pct=False):
        a = np.nanmean(v) * (100 if pct else 1)
        d = np.nanstd(v) * (100 if pct else 1)
        return f"{a:.{digits}f}±{d:.{digits}f}" + ("%" if pct else "")

    print(f"\n   бюджет тривог: {100 * args.budget_share:.1f}% вимірів перевірки; вставлено подій у кожному повторі "
          f"≈{int(round(args.rate * n_pass))}")
    print(f"\n   {'метод':<4}{'AP':>12}{'precision':>12}{'знайдено подій':>17}"
          f"{'slowdown':>11}{'stop':>10}{'fast':>10}{'хибних/1000':>14}")
    result = {"synthetic_background": synthetic, "repeats": args.repeats, "budget_share": args.budget_share,
              "events_per_repeat": int(round(args.rate * n_pass)), "methods": {}}
    for m in METHODS:
        p = per[m]
        print(f"   {m:<4}{ms(p['ap'], 3):>11}{ms(p['precision']):>12}{ms(p['events'], 0, True):>17}"
              f"{ms(p['ev_slowdown'], 0, True):>11}{ms(p['ev_stop'], 0, True):>10}{ms(p['ev_fast'], 0, True):>10}"
              f"{ms(p['false'], 0):>14}")
        result["methods"][m] = {k: {"mean": round(float(np.nanmean(v)), 4), "std": round(float(np.nanstd(v)), 4)}
                                for k, v in p.items()}
    out = Path(args.data) / "parquet" / "anomalies"
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено {out / 'benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())