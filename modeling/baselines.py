#!/usr/bin/env python3
"""Прості базові прогнози часу проїзду відрізка між зупинками.

Це "планка", яку мають перебити складніші моделі. Усі базові прогнози чесні:
вчаться лише на минулому, перевіряються на пізніших даних.

Прогнози (кожен наступний покладається на попередній, якщо даних не вистачає):
  B0  довжина відрізка / медіанна швидкість усіх тренувальних вимірів;
  B1  медіана часу цього відрізка;
  B2  медіана цього відрізка в цій частині доби (будні/вихідні, пік/день/…);
  B3  B2 плюс поправка за тим, як машина проїхала попередній відрізок
      (якщо вона вже відстає від норми, то й цей, імовірно, повільніший).

Поділ на навчання й перевірку: за часом. Якщо днів 3 і більше, остання --test-days доба
(за замовчуванням 1) це перевірка. Якщо днів менше, перевірка це остання --test-share
частина вимірів за часом, і про це пишеться попередження: такий результат лише
перевіряє, що код працює, а не оцінює якість.

Метрики: MAE (середня помилка в секундах), медіанна помилка, MAPE (у %), RMSE,
а також частка прогнозів, зроблених із запасних правил (fallback) через брак даних.

Запуск:
    python modeling/baselines.py --data data
    python modeling/baselines.py --data data --test-days 2 --min-obs 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def split(df: pd.DataFrame, test_days: int, test_share: float):
    days = sorted(df["date"].unique())
    if len(days) >= 3:
        # Неповні доби (початок збору, поточний день, перехід через північ) для перевірки
        # не беремо: у них замало вимірів, і результат вийшов би випадковим.
        counts = df.groupby("date").size()
        full = [d for d in days if counts[d] >= 0.3 * counts.median()]
        test_set = set((full or days)[-test_days:])
        is_test = df["date"].isin(test_set)
        note = f"перевірка: останні {test_days} діб ({', '.join(sorted(test_set))})"
        warn = None
    else:
        cut = df["t_from"].quantile(1 - test_share)
        is_test = df["t_from"] >= cut
        note = f"перевірка: останні {test_share:.0%} вимірів за часом"
        warn = (f"днів лише {len(days)}: це лише перевірка коду, а не оцінка якості "
                f"(потрібно 3+ днів)")
    return df[~is_test].copy(), df[is_test].copy(), note, warn


def fit_medians(train: pd.DataFrame, min_obs: int):
    """Таблиці медіан і лічильників для B1, B2."""
    g1 = train.groupby("seg_key")["travel_s"].agg(["median", "size"])
    g1 = g1[g1["size"] >= min_obs]["median"]
    g2 = train.groupby(["seg_key", "daypart", "is_weekend"])["travel_s"].agg(["median", "size"])
    g2 = g2[g2["size"] >= min_obs]["median"]
    return g1, g2


def predict(train: pd.DataFrame, test: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    speed0 = (train["seg_len_m"] / train["travel_s"]).median()
    g1, g2 = fit_medians(train, min_obs)

    out = test.copy()
    out["b0"] = out["seg_len_m"] / speed0
    s1 = out["seg_key"].map(g1)
    out["b1"] = s1.fillna(out["b0"])
    key2 = pd.MultiIndex.from_frame(out[["seg_key", "daypart", "is_weekend"]])
    s2 = pd.Series(g2.reindex(key2).to_numpy(), index=out.index)
    out["b2"] = s2.fillna(out["b1"])
    out["src2"] = np.where(s2.notna(), "B2", np.where(s1.notna(), "B1", "B0"))

    # B3: поправка за попереднім відрізком. Норма береться так само, як у B2 (з урахуванням
    # частини доби), щоб не плутати "пік" з "машина відстає". Коефіцієнт alpha (МНК, 0..1):
    # відносне відхилення цього відрізка ~ alpha * відносне відхилення попереднього.
    def norm(df: pd.DataFrame, key_col: str) -> pd.Series:
        k = pd.MultiIndex.from_arrays([df[key_col], df["daypart"], df["is_weekend"]])
        v2 = pd.Series(g2.reindex(k).to_numpy(), index=df.index)
        return v2.fillna(df[key_col].map(g1))

    tr = train.copy()
    tr["norm"], tr["prev_norm"] = norm(tr, "seg_key"), norm(tr, "prev_seg_key")
    m = tr[["norm", "prev_norm", "prev_travel_s"]].notna().all(axis=1)
    x = (tr.loc[m, "prev_travel_s"] - tr.loc[m, "prev_norm"]) / tr.loc[m, "prev_norm"]
    y = (tr.loc[m, "travel_s"] - tr.loc[m, "norm"]) / tr.loc[m, "norm"]
    alpha = float((x * y).sum() / (x * x).sum()) if m.sum() > 50 and (x * x).sum() > 0 else 0.0
    alpha = float(np.clip(alpha, 0.0, 1.0))
    prev_norm = norm(out, "prev_seg_key")
    adj = ((out["prev_travel_s"] - prev_norm) / prev_norm).fillna(0.0)
    out["b3"] = out["b2"] * (1 + alpha * adj)
    out["prev_norm"], out["prev_adj"] = prev_norm, adj
    out.attrs["alpha"] = alpha
    out.attrs["speed0_kmh"] = speed0
    return out


def metrics(y: pd.Series, p: pd.Series) -> dict:
    e = p - y
    return {"MAE": e.abs().mean(), "MedAE": e.abs().median(),
            "MAPE%": 100 * (e.abs() / y).mean(), "RMSE": float(np.sqrt((e ** 2).mean()))}


def main() -> int:
    ap = argparse.ArgumentParser(description="Базові прогнози часу проїзду")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--min-obs", type=int, default=3,
                    help="мінімум спостережень у тренуванні, щоб довіряти медіані")
    args = ap.parse_args()
    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data data")
        return 1
    df = pd.read_parquet(path)
    train, test, note, warn = split(df, args.test_days, args.test_share)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")
    if warn:
        print(f"   УВАГА: {warn}")
    if train.empty or test.empty:
        print("   замало даних для поділу")
        return 1

    res = predict(train, test, args.min_obs)
    print(f"   медіанна швидкість для B0: {res.attrs['speed0_kmh'] * 3.6:.1f} км/год; "
          f"коефіцієнт поправки B3 (alpha): {res.attrs['alpha']:.2f}")
    print(f"   відрізків перевірки, відомих з навчання: "
          f"{100 * res['seg_key'].isin(train['seg_key']).mean():.0f}% вимірів")
    print("   прогноз з якого правила (B2/B1/B0): " + ", ".join(
        f"{k} {100 * v:.0f}%" for k, v in res["src2"].value_counts(normalize=True).items()))

    print(f"\n   {'прогноз':<8}{'MAE, с':>9}{'MedAE, с':>10}{'MAPE, %':>9}{'RMSE, с':>9}")
    for name, col in (("B0", "b0"), ("B1", "b1"), ("B2", "b2"), ("B3", "b3")):
        m = metrics(res["travel_s"], res[col])
        print(f"   {name:<8}{m['MAE']:>9.1f}{m['MedAE']:>10.1f}{m['MAPE%']:>9.1f}{m['RMSE']:>9.1f}")

    known = res["src2"] != "B0"
    if known.any():
        print("\n   лише виміри, де відрізок відомий з навчання:")
        for name, col in (("B1", "b1"), ("B2", "b2"), ("B3", "b3")):
            m = metrics(res.loc[known, "travel_s"], res.loc[known, col])
            print(f"   {name:<8}{m['MAE']:>9.1f}{m['MedAE']:>10.1f}{m['MAPE%']:>9.1f}{m['RMSE']:>9.1f}")

    br = res.assign(err=(res["b3"] - res["travel_s"]).abs()).groupby("route_id").agg(
        n=("err", "size"), mae=("err", "mean")).query("n >= 20").sort_values("mae")
    if len(br):
        print("\n   B3 за маршрутами (≥20 вимірів), найгірші: " + ", ".join(
            f"{r} ({row.mae:.0f} с, n={row.n})" for r, row in br.tail(3).iterrows()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())