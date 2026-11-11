#!/usr/bin/env python3
"""Симулятор: штучні виміри часу проїзду між зупинками на багато днів.

РЕЗУЛЬТАТ НЕ Є РЕАЛЬНИМИ ДАНИМИ. Він записується в окрему папку (за замовчуванням data_sim)
у тому самому форматі, що й справжні відрізки, тому решта скриптів працює з ним без змін.
У таблицях є колонки is_synthetic=True та injected_anomaly (позначка вставленої «аварії»).

Побудова симуляції:
  - відрізки та їхні довжини беруться зі справжнього розкладу (shape_stops.parquet);
  - базова швидкість відрізка: медіана зі справжніх вимірів цього відрізка, інакше медіана
    маршруту, інакше загальна (з data/parquet/dataset/segments_all.parquet);
  - частота рейсів залежить від частини доби, у вихідні рейсів менше; поза вікном роботи
    транспорту (комендантська година) рейсів немає. Вікно береться з розкладу
    (data/parquet/analytics/route_stats.parquet), інакше з --service-start/--service-end;
  - час проїзду = довжина / швидкість x коефіцієнт доби (у пік повільніше, вночі швидше)
    x «настрій» рейсу (повільний рейс лишається повільним на кількох відрізках поспіль)
    x випадковий шум + стоянка на зупинці;
  - кожен відрізок має прихований тип за силою впливу піку (0 / 1 / 1.7); сусідні відрізки
    лінії мають однаковий тип. Типи записуються в <out>/sim_truth/segment_profile.parquet
    як «правильна відповідь» для перевірки кластеризації;
  - з імовірністю --incident-rate на рейс стається «аварія»: 2-5 відрізків поспіль у 2-4 рази
    повільніше; такі виміри позначаються injected_anomaly=True.

Закономірності (коефіцієнти піку тощо) закладені в генераторі, а не виміряні. Тому моделі
на цих даних показують, чи здатний код знайти закладене, а не якість прогнозу для реального
Львова. Параметр --seed забезпечує відтворюваність.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TZ = ZoneInfo("Europe/Kyiv")

# Скільки проходів на годину на лінію (будні / вихідні) за годиною доби (місцевий час).
def passes_per_hour(hour: int, weekend: bool) -> float:
    if hour < 5:
        return 0.1
    if hour < 6:
        return 0.8
    if weekend:
        return 1.5 if 8 <= hour < 21 else 0.7
    if 7 <= hour < 10 or 16 <= hour < 19:
        return 3.0
    if 10 <= hour < 16:
        return 2.0
    return 1.0 if hour < 22 else 0.4


# Приховані типи відрізків: сила впливу піку (0 = пік не відчувається, 1 = звичайний, 1.7 = сильний).
PEAK_STRENGTHS = (0.0, 1.0, 1.7)
PEAK_WEIGHTS = (0.25, 0.50, 0.25)
BLOCK = 4  # сусідні зупинки одного маршруту мають однаковий тип, як у реальних районах міста


def speed_factor(hour: int, weekend: bool, strength: float = 1.0) -> float:
    """Множник швидкості: 1 = звичайна, менше = повільніше. strength задає силу піку."""
    if hour < 6 or hour >= 22:
        return 1.20
    if weekend:
        return 1.05
    if 7 <= hour < 10:
        return 1 - 0.30 * strength
    if 16 <= hour < 19:
        return 1 - 0.35 * strength
    return 1.00


def is_peak(hour: int, weekend: bool) -> bool:
    return (not weekend) and (7 <= hour < 10 or 16 <= hour < 19)


def service_window(data: Path) -> tuple[int, int]:
    """Години (місцевий час), у межах яких ходить транспорт: з розкладу, якщо він оброблений."""
    path = data / "parquet" / "analytics" / "route_stats.parquet"
    if not path.exists():
        return 5, 23
    rs = pd.read_parquet(path)
    starts = pd.to_numeric(rs["service_start"].str.slice(0, 2), errors="coerce").dropna()
    ends = pd.to_numeric(rs["service_end"].str.slice(0, 2), errors="coerce").dropna()
    if starts.empty or ends.empty:
        return 5, 23
    return int(starts.min()), int(min(ends.max() + 1, 24))


def calibration(data: Path):
    path = data / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        return {}, {}, 18.0, 0.20
    df = pd.read_parquet(path)
    df["kmh"] = df["speed_mps"] * 3.6
    by_seg = df.groupby("seg_key")["kmh"].median().to_dict()
    by_route = df.groupby("route_id")["kmh"].median().to_dict()
    glob = float(df["kmh"].median())
    g = df.groupby("seg_key")["travel_s"].agg(["size", "median", "std"])
    g = g[g["size"] >= 5]
    cv = float((g["std"] / g["median"]).median()) if len(g) >= 20 else 0.20
    return by_seg, by_route, glob, cv


def peak_strengths(shape_id: str, n: int, truth: dict, rng_truth: np.random.Generator) -> np.ndarray:
    """Сила піку для кожного відрізка лінії; значення зберігаються як «правильна відповідь»."""
    if shape_id not in truth:
        blocks = rng_truth.choice(PEAK_STRENGTHS, size=(n + BLOCK - 1) // BLOCK, p=PEAK_WEIGHTS)
        truth[shape_id] = np.repeat(blocks, BLOCK)[:n]
    return truth[shape_id]


def simulate_day(day: date, shape_stops: pd.DataFrame, base_kmh: dict, route_kmh: dict,
                 glob_kmh: float, sigma: float, incident_rate: float,
                 rng: np.random.Generator, pass_counter: list[int],
                 truth: dict, rng_truth: np.random.Generator,
                 window: tuple[int, int] = (0, 24)) -> pd.DataFrame:
    weekend = day.weekday() >= 5
    frames = []
    for shape_id, g in shape_stops.groupby("shape_id", sort=False):
        g = g.sort_values("stop_idx")
        if len(g) < 3:
            continue
        route = g["route_id"].iat[0]
        seg_len = g["seg_len_m"].to_numpy()[:-1]
        keys = [f"{shape_id}|{i}" for i in g["stop_idx"].to_numpy()[:-1]]
        base = np.array([base_kmh.get(k, route_kmh.get(route, glob_kmh)) for k in keys]) / 3.6
        base = np.clip(base, 2.0, 20.0)
        from_ids = g["stop_id"].to_numpy()[:-1]
        to_ids = g["stop_id"].to_numpy()[1:]
        idx = g["stop_idx"].to_numpy()[:-1]
        n = len(seg_len)
        strengths = peak_strengths(shape_id, n, truth, rng_truth)
        for hour in range(window[0], window[1]):
            sf = np.array([speed_factor(hour, weekend, st) for st in strengths])
            dwell_k = 1.3 if is_peak(hour, weekend) else 1.0
            k = rng.poisson(passes_per_hour(hour, weekend))
            for _ in range(k):
                start = datetime(day.year, day.month, day.day, hour, tzinfo=TZ) \
                    + timedelta(seconds=float(rng.uniform(0, 3600)))
                mood = rng.lognormal(0, 0.12)
                f = 0.0
                mult = np.empty(n)
                for i in range(n):
                    f = 0.7 * f + 0.3 * rng.normal(0, 0.15)
                    mult[i] = mood * np.exp(f)
                noise = rng.lognormal(0, sigma, n)
                incident = np.zeros(n, dtype=bool)
                if rng.random() < incident_rate and n >= 5:
                    ln = int(rng.integers(2, 6))
                    s0 = int(rng.integers(0, n - ln + 1))
                    mult[s0:s0 + ln] *= rng.uniform(2.0, 4.0)
                    incident[s0:s0 + ln] = True
                # швидкість змінюється по ходу рейсу разом з годиною
                run = seg_len / (base * sf) * mult * noise
                dwell = rng.gamma(2.0, 6.0, n) * dwell_k
                tt = run + dwell
                t_to = np.cumsum(tt)
                t_from = np.concatenate([[0.0], t_to[:-1]])
                pass_counter[0] += 1
                frames.append(pd.DataFrame({
                    "vehicle_id": f"sim{int(rng.integers(1, 400))}",
                    "shape_id": shape_id, "route_id": route, "pass_id": pass_counter[0],
                    "stop_idx": idx, "from_stop_id": from_ids, "to_stop_id": to_ids,
                    "t_from": [start + timedelta(seconds=float(s)) for s in t_from],
                    "t_to": [start + timedelta(seconds=float(s)) for s in t_to],
                    "travel_s": tt, "seg_len_m": seg_len, "speed_mps": seg_len / tt,
                    "quality_ok": True, "is_synthetic": True, "injected_anomaly": incident,
                }))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    for c in ("t_from", "t_to"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Симулятор відрізків (ШТУЧНІ дані)")
    ap.add_argument("--data", default="data", help="де лежать справжні shape_stops і таблиця ознак")
    ap.add_argument("--out", default="data_sim", help="куди писати штучні дані")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--end-date", help="останній день YYYY-MM-DD (за замовчуванням вчора)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--incident-rate", type=float, default=0.03,
                    help="імовірність "
                    "аварії на рейс")
    ap.add_argument("--service-start", type=int, help="година початку руху (за замовчуванням з розкладу, інакше 5)")
    ap.add_argument("--service-end", type=int, help="година, до якої ходить транспорт, не включно (інакше 23)")
    ap.add_argument("--max-shapes", type=int, help="обмежити кількість ліній (для швидкого тесту)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    if out.resolve() == data.resolve():
        print("--out не може збігатися з --data: штучні дані не змішуємо зі справжніми.")
        return 1
    ss_path = data / "parquet" / "static" / "shape_stops.parquet"
    if not ss_path.exists():
        print("Немає shape_stops.parquet. Спочатку: python processing/build_shape_stops.py --data data")
        return 1
    shape_stops = pd.read_parquet(ss_path)
    shape_stops = shape_stops[shape_stops["dist_to_line_m"] <= 60]
    if args.max_shapes:
        keep = shape_stops["shape_id"].drop_duplicates().head(args.max_shapes)
        shape_stops = shape_stops[shape_stops["shape_id"].isin(keep)]
    window = service_window(data)
    if args.service_start is not None or args.service_end is not None:
        window = (args.service_start if args.service_start is not None else window[0],
                  args.service_end if args.service_end is not None else window[1])
    print(f"Вікно роботи транспорту: {window[0]:02d}:00–{window[1] % 24:02d}:00 (поза ним рейсів немає)")
    base_kmh, route_kmh, glob_kmh, sigma = calibration(data)
    print(f"Калібрування за справжніми даними: відрізків із швидкістю {len(base_kmh)}, "
          f"маршрутів {len(route_kmh)}, загальна швидкість {glob_kmh:.1f} км/год, "
          f"типовий розкид (CV) {sigma:.2f}")

    end = date.fromisoformat(args.end_date) if args.end_date else date.today() - timedelta(days=1)
    rng = np.random.default_rng(args.seed)
    seg_dir = out / "parquet" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (out / "SIMULATED.txt").write_text(
        "ШТУЧНІ ДАНІ, створені modeling/simulate_segments.py. Не використовувати як реальні.\n",
        encoding="utf-8")
    counter = [0]
    truth: dict = {}
    rng_truth = np.random.default_rng(args.seed + 1)
    total = 0
    for k in range(args.days):
        day = end - timedelta(days=args.days - 1 - k)
        df = simulate_day(day, shape_stops, base_kmh, route_kmh, glob_kmh, sigma,
                          args.incident_rate, rng, counter, truth, rng_truth, window)
        if df.empty:
            continue
        # Файл дня за місцевою датою початку відрізка; прохід може перетнути північ, це нормально.
        target = seg_dir / f"{day.isoformat()}.parquet"
        df.to_parquet(target, index=False, compression="zstd")
        total += len(df)
        print(f"{day} ({'вихідний' if day.weekday() >= 5 else 'будній'}): "
              f"{len(df)} вимірів, аварійних {int(df['injected_anomaly'].sum())}")
    # «Правильна відповідь» для перевірки кластеризації: прихований тип кожного відрізка.
    rows = [(f"{sid}|{int(idx)}", float(st)) for sid, arr in truth.items()
            for idx, st in zip(shape_stops[shape_stops["shape_id"] == sid].sort_values("stop_idx")["stop_idx"], arr)]
    truth_dir = out / "sim_truth"
    truth_dir.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["seg_key", "peak_strength"]).to_parquet(
        truth_dir / "segment_profile.parquet", index=False)
    print(f"\nГотово: {total} штучних вимірів у {seg_dir}")
    print("Далі: python processing\\build_dataset.py --data " + str(out)
          + "  і  python modeling\\baselines.py --data " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())