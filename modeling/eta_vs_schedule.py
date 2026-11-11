#!/usr/bin/env python3
"""Прогноз часу прибуття машини на наступні зупинки: розклад проти моделей.

Задача: машина щойно виїхала із зупинки i. Потрібно передбачити, через скільки секунд вона
проїде зупинку i+h (h = 1, 3, 5, 10 зупинок уперед). Правильна відповідь з'являється сама,
коли машина проїде, тому оцінка не потребує ручної розмітки: це перевірка на справжніх даних.

Порівнюються способи прогнозу (помилка рахується в часі прибуття на зупинку):
  Розклад          час прибуття на зупинку за розкладом (те, що бачить пасажир у таблиці);
  Розклад+запізн.  поточне запізнення машини переноситься на наступні зупинки;
  Історія (B2)     сума типових часів проїзду відрізків за частиною доби (див. baselines.py);
  Бустинг          градієнтний бустинг: виправляє суму типових часів за поточним запізненням,
                   запасом часу в розкладі, відхиленнями попередніх відрізків, годиною,
                   днем тижня, маршрутом і горизонтом.
Показники: середня помилка (MAE), медіанна помилка і частка прогнозів, що помилилися не більше
ніж на 60 с. Головне запитання: чи бере модель верх над розкладом.

Дані: segments_all.parquet з колонкою trip_id (її створює build_segment_times.py; для старих
таблиць потрібно перерахувати: run_daily.py --force). Моменти за розкладом беруться з останньої
версії GTFS. Прохід без відомого рейсу, або рейс якого немає в розкладі, пропускається.

Захист від «підглядання»: перевірка на пізніших днях, яких модель не бачила; типові часи для
навчальних рядків рахуються без їхнього дня; ознаки беруться лише з минулого рейсу до
виїзду з зупинки i.

Результат: <data>/parquet/eta/eta_comparison.json.

З ключем --save після оцінки модель донавчається на всіх днях і зберігається разом із типовими
часами відрізків у <data>/models/eta.joblib (--model-out). Її використовує карта: у підказці
машини показується прогноз прибуття на наступні зупинки (backend/eta_service.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analytics"))
sys.path.insert(0, str(HERE.parent / "processing"))
from baselines import fit_medians, predict, split  # noqa: E402
from common import latest_static, read_tables  # noqa: E402
from gbm import oof_baselines  # noqa: E402

TZ = "Europe/Kyiv"
DAY_S = 86400.0
PASS_KEY = ["vehicle_id", "shape_id", "date", "pass_id"]
HORIZONS = (1, 3, 5, 10)
WITHIN_S = 60.0
FEATURES = ["h", "sum_b2", "sched_gap", "slack_ratio", "sum_len", "delay_from", "dev1", "dev2",
            "dev3", "dev_mean", "hour", "minute_of_day", "weekday", "is_weekend", "route_code",
            "stop_idx", "n_before"]
METHODS = ["Розклад", "Розклад+запізн.", "Історія (B2)", "Бустинг"]


def wrap(delay: pd.Series) -> pd.Series:
    """Різниця «факт мінус розклад» у секундах, зведена до діапазону ±12 годин (перехід через північ)."""
    return (delay + DAY_S / 2) % DAY_S - DAY_S / 2


def attach_schedule(df: pd.DataFrame, static: Path) -> pd.DataFrame:
    """Додає розкладові моменти відправлення з початку й прибуття в кінець відрізка, запізнення."""
    st = read_tables(static)["stop_times"]
    st = st.drop_duplicates(["trip_id", "stop_id"], keep=False)       # зупинки, що повторюються в рейсі, неоднозначні
    dep = st.set_index(["trip_id", "stop_id"])["departure_s"]
    arr = st.set_index(["trip_id", "stop_id"])["arrival_s"]
    k_from = pd.MultiIndex.from_arrays([df["trip_id"], df["from_stop_id"].astype(str)])
    k_to = pd.MultiIndex.from_arrays([df["trip_id"], df["to_stop_id"].astype(str)])
    out = df.copy()
    out["sched_dep"] = dep.reindex(k_from).to_numpy()
    out["sched_arr"] = arr.reindex(k_to).to_numpy()
    for col, ts in (("delay_from", "t_from"), ("delay_to", "t_to")):
        local = out[ts].dt.tz_convert(TZ)
        sod = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second + local.dt.microsecond / 1e6
        sched = out["sched_dep"] if col == "delay_from" else out["sched_arr"]
        out[col] = wrap(sod - sched)
    return out


def add_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Ділить проходи на неперервні ряди відрізків (stop_idx зростає на 1, час без розривів)."""
    df = df.sort_values(PASS_KEY + ["stop_idx"]).reset_index(drop=True)
    same = (df[PASS_KEY] == df[PASS_KEY].shift()).all(axis=1)
    step = df["stop_idx"].diff() == 1
    gap = (df["t_from"] - df["t_to"].shift()).dt.total_seconds().abs() <= 5
    df["run"] = (~(same & step & gap)).cumsum()
    return df


def examples(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Приклади для горизонту h: виїзд із зупинки i, ціль це прибуття на зупинку i+h."""
    g = df.groupby("run", sort=False)
    sh = h - 1
    out = pd.DataFrame(index=df.index)
    out["h"] = h
    out["actual_gap"] = (g["t_to"].shift(-sh) - df["t_from"]).dt.total_seconds()
    c_b2 = g["b2"].cumsum()
    out["sum_b2"] = c_b2.groupby(df["run"]).shift(-sh) - (c_b2 - df["b2"])
    c_len = g["seg_len_m"].cumsum()
    out["sum_len"] = c_len.groupby(df["run"]).shift(-sh) - (c_len - df["seg_len_m"])
    out["sched_gap"] = g["sched_arr"].shift(-sh) - df["sched_dep"]
    out["delay_to"] = g["delay_to"].shift(-sh)
    out["slack_ratio"] = out["sched_gap"] / out["sum_b2"]
    keep = df[["delay_from", "dev1", "dev2", "dev3", "dev_mean", "hour", "minute_of_day", "weekday",
               "is_weekend", "route_code", "stop_idx", "n_before", "date", "route_id", "run"]]
    out = pd.concat([out, keep], axis=1)
    need = ["actual_gap", "sum_b2", "sched_gap", "delay_to", "delay_from"]
    return out.dropna(subset=need)


def prepare_side(base: pd.DataFrame, route_codes: dict) -> pd.DataFrame:
    """Приєднує базові прогнози, ознаки минулого рейсу й кодування маршруту."""
    from gbm import add_history, prepare
    d = add_history(base)
    d = prepare(d, route_codes)
    return d


def fit_model(ex: pd.DataFrame, max_iter: int):
    """Бустинг для поправки до суми типових часів: ціль log(факт / сума B2), втрата за модулем помилки."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, loss="absolute_error",
        categorical_features=[f == "route_code" for f in FEATURES],
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)
    model.fit(ex[FEATURES], np.log(ex["actual_gap"] / ex["sum_b2"]))
    return model


def save_final_model(df: pd.DataFrame, args, result: dict, static: Path, synthetic: bool) -> Path:
    """Донавчання на всіх днях і збереження моделі з таблицями типових часів для прогнозу наживо."""
    import joblib
    base = oof_baselines(df, args.min_obs)
    codes = {r: i for i, r in enumerate(sorted(df["route_id"].unique()))}
    full = add_runs(prepare_side(base, codes))
    ex = pd.concat([examples(full, h) for h in args.horizons], ignore_index=True)
    ex = ex[(ex["actual_gap"] > 0) & (ex["sum_b2"] > 0)]
    if len(ex) > args.max_train:
        ex = ex.sample(args.max_train, random_state=0)
    model = fit_model(ex, args.max_iter)
    g1, g2 = fit_medians(df, args.min_obs)
    out = Path(args.model_out) if args.model_out else Path(args.data) / "models" / "eta.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "route_codes": codes, "g1": g1, "g2": g2,
                 "speed0": float((df["seg_len_m"] / df["travel_s"]).median()),
                 "days": sorted(df["date"].unique()), "synthetic": synthetic, "schedule": static.name,
                 "horizons": list(args.horizons), "examples": int(len(ex)),
                 "eval_overall": result.get("overall")}, out)
    return out


def metrics(err: np.ndarray) -> dict:
    a = np.abs(err)
    return {"mae_s": round(float(a.mean()), 1), "medae_s": round(float(np.median(a)), 1),
            f"within_{int(WITHIN_S)}s": round(float((a <= WITHIN_S).mean()), 3), "n": int(len(a))}


def main() -> int:
    ap = argparse.ArgumentParser(description="Прогноз прибуття: розклад проти моделей")
    ap.add_argument("--data", default="data")
    ap.add_argument("--static", help="ZIP розкладу (за замовчуванням остання версія в --geo або --data)")
    ap.add_argument("--geo", help="де лежить розклад (static), якщо не в --data; для штучних даних це каталог зі справжніми")
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=400000, help="максимум навчальних прикладів")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    ap.add_argument("--save", action="store_true", help="донавчити на всіх днях і зберегти модель для карти")
    ap.add_argument("--model-out", help="файл моделі (за замовчуванням <data>/models/eta.joblib)")
    args = ap.parse_args()
    try:
        from sklearn.inspection import permutation_importance
    except ImportError:
        print("Потрібен scikit-learn: pip install scikit-learn joblib")
        return 1

    data = Path(args.data)
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if "trip_id" not in df or df["trip_id"].notna().sum() == 0:
        print("У таблиці немає trip_id (рейсів розкладу). Спочатку: python run_daily.py --force")
        return 1
    if df["date"].nunique() < 3:
        print(f"Днів лише {df['date'].nunique()}: потрібно 3+. Для перевірки коду візьміть штучні дані.")
        return 1
    synthetic = bool(df["is_synthetic"].any()) if "is_synthetic" in df else False
    if synthetic:
        print("УВАГА: дані штучні; результат перевіряє код, а не описує реальний рух.")
    static = Path(args.static) if args.static else latest_static(Path(args.geo or args.data), None)
    if not static or not static.exists():
        print("Немає розкладу (GTFS). Вкажіть --static або запустіть collector/static_loader.py")
        return 1

    t0 = time.time()
    df = attach_schedule(df, static)
    has = df["sched_dep"].notna() & df["sched_arr"].notna()
    print(f"Розклад: {static.name}; відрізків із відомим розкладовим часом: {has.mean():.0%} "
          f"({int(has.sum())} із {len(df)})")
    if has.sum() < 1000:
        print("   замало відрізків із розкладом: trip_id з потоку не збігається з розкладом.")
        return 1
    dl = df.loc[has, "delay_from"]
    print(f"   запізнення на виїзді з зупинки, с: медіана {dl.median():.0f}, "
          f"10% {dl.quantile(.1):.0f}, 90% {dl.quantile(.9):.0f}")
    if abs(dl.median()) > 1800:
        print("   УВАГА: типове запізнення понад пів години: рейси потоку, імовірно, не відповідають "
              "цій версії розкладу; результат недостовірний.")
    df = df[has].copy()

    train, test, note, _ = split(df, args.test_days, 0.3)
    print(f"Навчання: {len(train)} вимірів, перевірка: {len(test)}. {note}")
    tr_b = oof_baselines(train, args.min_obs)
    te_b = predict(train, test, args.min_obs)
    codes = {r: i for i, r in enumerate(sorted(train["route_id"].unique()))}
    tr, te = prepare_side(tr_b, codes), prepare_side(te_b, codes)
    tr, te = add_runs(tr), add_runs(te)
    print(f"   підготовка за {time.time() - t0:.0f} с")

    tr_ex = pd.concat([examples(tr, h) for h in args.horizons], ignore_index=True)
    te_ex = pd.concat([examples(te, h) for h in args.horizons], ignore_index=True)
    tr_ex = tr_ex[(tr_ex["actual_gap"] > 0) & (tr_ex["sum_b2"] > 0)]
    te_ex = te_ex[(te_ex["actual_gap"] > 0) & (te_ex["sum_b2"] > 0)]
    if len(tr_ex) > args.max_train:
        tr_ex = tr_ex.sample(args.max_train, random_state=0)
    print(f"   прикладів: навчання {len(tr_ex)}, перевірка {len(te_ex)} "
          f"(горизонти, зупинок: {', '.join(map(str, args.horizons))})")
    if len(te_ex) < 200 or len(tr_ex) < 1000:
        print("   замало прикладів: потрібно більше днів із відомими рейсами.")
        return 1

    model = fit_model(tr_ex, args.max_iter)
    gbm_gap = te_ex["sum_b2"] * np.exp(model.predict(te_ex[FEATURES]))
    print(f"   модель навчена за {time.time() - t0:.0f} с")

    errors = {"Розклад": -te_ex["delay_to"].to_numpy(),                      # прогноз часу за розкладом мінус факт
              "Розклад+запізн.": (te_ex["sched_gap"] - te_ex["actual_gap"]).to_numpy(),
              "Історія (B2)": (te_ex["sum_b2"] - te_ex["actual_gap"]).to_numpy(),
              "Бустинг": (gbm_gap - te_ex["actual_gap"]).to_numpy()}
    result = {"synthetic": synthetic, "schedule": static.name, "train_examples": int(len(tr_ex)),
              "test_examples": int(len(te_ex)), "by_horizon": {}, "overall": {}}
    hs = te_ex["h"].to_numpy()

    def table(title: str, mask: np.ndarray, store: dict) -> None:
        print(f"\n   {title} (n={int(mask.sum())}):")
        print(f"   {'спосіб':<17}{'MAE, с':>9}{'MedAE, с':>10}{'у межах 60 с':>14}")
        for name in METHODS:
            m = metrics(errors[name][mask])
            store[name] = m
            print(f"   {name:<17}{m['mae_s']:>9.1f}{m['medae_s']:>10.1f}{100 * m['within_60s']:>13.0f}%")

    for h in args.horizons:
        result["by_horizon"][str(h)] = {}
        table(f"Прибуття через {h} зуп.", hs == h, result["by_horizon"][str(h)])
    table("Усі горизонти разом", np.ones(len(hs), bool), result["overall"])
    base, gb = result["overall"]["Розклад"]["mae_s"], result["overall"]["Бустинг"]["mae_s"]
    result["gain_vs_schedule_pct"] = round(100 * (base - gb) / base, 1) if base else None
    print(f"\n   Бустинг проти розкладу: помилка {'менша' if gb < base else 'більша'} на "
          f"{abs(result['gain_vs_schedule_pct'])}%")

    sample = te_ex.sample(min(20000, len(te_ex)), random_state=0)
    imp = permutation_importance(model, sample[FEATURES], np.log(sample["actual_gap"] / sample["sum_b2"]),
                                 n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
    order = np.argsort(-imp.importances_mean)
    result["importance"] = {FEATURES[i]: round(float(imp.importances_mean[i]), 4) for i in order}
    print("\n   що найбільше впливає на прогноз бустингу (зменшення якості, якщо ознаку перемішати):")
    for i in order[:6]:
        print(f"      {FEATURES[i]:<16}{imp.importances_mean[i]:.4f}")

    if args.save:
        saved = save_final_model(df, args, result, static, synthetic)
        print(f"\n   модель для карти (навчена на всіх {df['date'].nunique()} днях) збережено: {saved}")

    out = data / "parquet" / "eta"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eta_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено {out / 'eta_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())