#!/usr/bin/env python3
"""Збирає всі дні відрізків в одну таблицю з ознаками для моделей.

Береться data/parquet/segments/*.parquet (лише quality_ok) і додається:
  seg_key         "<shape_id>|<stop_idx>": унікальний відрізок розкладу;
  date, hour, minute_of_day, weekday, is_weekend   за київським часом (початок відрізка);
  daypart         night / morning_peak / day / evening_peak / evening;
  prev_travel_s   час проїзду попереднього відрізка тією ж машиною в тому ж проході;
  prev_seg_key    ключ попереднього відрізка (для порівняння з його нормою).

Відкидаємо виміри з нереальною швидкістю (> --max-kmh, 80 за замовчуванням): це майже
завжди помилки прив'язки на коротких відрізках. Скільки відкинуто, пишемо у звіті.

Результат: data/parquet/dataset/segments_all.parquet

Запуск:
    python processing/build_dataset.py --data data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Kyiv"


def daypart(hour: pd.Series, weekend: pd.Series) -> pd.Series:
    """Частина доби. На вихідних піків немає."""
    out = np.select(
        [hour < 6, (hour >= 7) & (hour < 10), (hour >= 16) & (hour < 19), hour >= 21],
        ["night", "morning_peak", "evening_peak", "evening"], default="day")
    out = pd.Series(out, index=hour.index)
    out[weekend & out.isin(["morning_peak", "evening_peak"])] = "day"
    return out


def build(seg_dir: Path, max_kmh: float) -> tuple[pd.DataFrame, dict]:
    files = sorted(seg_dir.glob("*.parquet"))
    if not files:
        raise SystemExit("Немає таблиць відрізків. Спочатку: "
                         "python processing/build_segment_times.py --data data")
    # pass_id кожного дня починається з нуля, тому додаємо день-джерело до ключа проходу.
    df = pd.concat([pd.read_parquet(f).assign(src=f.stem) for f in files], ignore_index=True)
    stats = {"files": len(files), "rows_all": len(df)}
    df = df[df["quality_ok"]].copy()
    stats["rows_quality"] = len(df)
    fast = df["speed_mps"] * 3.6 > max_kmh
    stats["dropped_fast"] = int(fast.sum())
    df = df[~fast].copy()
    # Той самий вимір міг потрапити у два дні (пізній прохід о півночі): прибираємо дублі.
    before = len(df)
    df = df.drop_duplicates(["vehicle_id", "shape_id", "stop_idx", "t_from"])
    stats["dropped_dupes"] = before - len(df)

    df["seg_key"] = df["shape_id"].astype(str) + "|" + df["stop_idx"].astype(str)
    local = df["t_from"].dt.tz_convert(TZ)
    df["date"] = local.dt.strftime("%Y-%m-%d")
    df["hour"] = local.dt.hour
    df["minute_of_day"] = local.dt.hour * 60 + local.dt.minute
    df["weekday"] = local.dt.day_of_week
    df["is_weekend"] = df["weekday"] >= 5
    df["daypart"] = daypart(df["hour"], df["is_weekend"])

    # Попередній відрізок у тому ж проході тією ж машиною.
    prev = df[["vehicle_id", "shape_id", "src", "pass_id", "stop_idx", "t_from", "t_to",
               "travel_s", "seg_key"]].copy()
    prev["stop_idx"] = prev["stop_idx"] + 1
    prev = prev.rename(columns={"travel_s": "prev_travel_s", "seg_key": "prev_seg_key",
                                "t_to": "prev_t_to"}).drop(columns="t_from")
    df = df.merge(prev, on=["vehicle_id", "shape_id", "src", "pass_id", "stop_idx"],
                  how="left", validate="one_to_one")
    # Попередній відрізок має закінчитися там, де почався цей (з запасом 5 с).
    bad = (df["t_from"] - df["prev_t_to"]).abs().dt.total_seconds() > 5
    df.loc[bad, ["prev_travel_s", "prev_seg_key"]] = np.nan
    df = df.drop(columns="prev_t_to").drop(columns="src").sort_values("t_from").reset_index(drop=True)
    return df, stats


def main() -> int:
    p = argparse.ArgumentParser(description="Збірка таблиці ознак")
    p.add_argument("--data", default="data")
    p.add_argument("--max-kmh", type=float, default=80)
    args = p.parse_args()
    data = Path(args.data)

    df, st = build(data / "parquet" / "segments", args.max_kmh)
    out_dir = data / "parquet" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "segments_all.parquet"
    tmp = target.with_name(target.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(target)

    print(f"Збережено {target} ({target.stat().st_size / 1e6:.1f} МБ)")
    print(f"   файлів днів: {st['files']}; усього вимірів {st['rows_all']}, "
          f"якісних {st['rows_quality']}")
    print(f"   відкинуто швидших за {args.max_kmh:.0f} км/год: {st['dropped_fast']}; "
          f"дублів: {st['dropped_dupes']}")
    print(f"   у таблиці: {len(df)} вимірів, {df['seg_key'].nunique()} відрізків, "
          f"{df['route_id'].nunique()} маршрутів, {df['vehicle_id'].nunique()} машин")
    days = df.groupby("date").size()
    print(f"   днів: {len(days)} ({days.index.min()} … {days.index.max()}); "
          f"вимірів на день: мін {days.min()}, макс {days.max()}")
    print("   за частинами доби: " + ", ".join(
        f"{k} {v}" for k, v in df["daypart"].value_counts().items()))
    print(f"   з попереднім відрізком: {100 * df['prev_travel_s'].notna().mean():.0f}%")
    per = df.groupby("seg_key").size()
    print(f"   спостережень на відрізок: медіана {per.median():.0f}, "
          f"відрізків із 10+ спостережень {int((per >= 10).sum())} із {len(per)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())