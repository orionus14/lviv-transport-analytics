#!/usr/bin/env python3
"""Прив'язка штучних проходів до рейсів справжнього розкладу (для демонстрації прогнозу прибуття).

Симулятор створює проходи ліній без рейсів розкладу, тому порівняти їх із розкладом неможливо.
Тут кожному штучному проходу надається trip_id справжнього рейсу тієї ж лінії, розкладовий час
відправлення якого з початкової зупинки проходу найближчий до штучного (не далі ніж --max-gap-s).
Тоді модель прогнозу прибуття (eta_vs_schedule.py) можна навчити на штучних даних, але з
розкладом, що збігається зі справжнім, і застосувати до справжніх машин на карті.

Календар не враховується: рейс обирається серед усіх рейсів лінії. Дані лишаються штучними
(колонка is_synthetic), тому і модель, і прогноз на карті позначаються як демонстраційні.

Результат: у <data>/parquet/dataset/segments_all.parquet з'являється колонка trip_id.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analytics"))
sys.path.insert(0, str(HERE.parent / "processing"))
from common import latest_static, read_tables  # noqa: E402

TZ = "Europe/Kyiv"
PASS_KEY = ["vehicle_id", "shape_id", "date", "pass_id"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Прив'язка штучних проходів до справжніх рейсів")
    ap.add_argument("--data", default="data_sim", help="штучні дані (таблиця ознак)")
    ap.add_argument("--geo", default="data", help="де лежить справжній розклад (static)")
    ap.add_argument("--max-gap-s", type=float, default=900.0)
    args = ap.parse_args()
    path = Path(args.data) / "parquet" / "dataset" / "segments_all.parquet"
    if not path.exists():
        print("Немає таблиці ознак. Спочатку: python processing/build_dataset.py --data " + args.data)
        return 1
    df = pd.read_parquet(path)
    if not (df["is_synthetic"].any() if "is_synthetic" in df else False):
        print("Це не штучні дані: прив'язка потрібна лише для даних симулятора.")
        return 1
    static = latest_static(Path(args.geo), None)
    if not static or not static.exists():
        print(f"У {args.geo} немає розкладу (GTFS).")
        return 1
    with zipfile.ZipFile(static) as z:
        with z.open("trips.txt") as fh:
            trips = pd.read_csv(fh, dtype=str, encoding="utf-8-sig", usecols=["trip_id", "shape_id"])
    st = read_tables(static)["stop_times"][["trip_id", "stop_id", "departure_s"]]
    sched = st.merge(trips, on="trip_id").dropna(subset=["shape_id", "departure_s"])
    sched["stop_id"] = sched["stop_id"].astype(str)
    sched = sched.drop_duplicates(["trip_id", "stop_id"], keep=False).sort_values("departure_s")

    df = df.drop(columns="trip_id", errors="ignore").sort_values(PASS_KEY + ["stop_idx"]).reset_index(drop=True)
    first = df.groupby(PASS_KEY, sort=False).head(1)
    local = first["t_from"].dt.tz_convert(TZ)
    probe = pd.DataFrame({"shape_id": first["shape_id"].to_numpy(),
                          "stop_id": first["from_stop_id"].astype(str).to_numpy(),
                          "sod": (local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second).to_numpy(float)})
    probe[PASS_KEY] = first[PASS_KEY].to_numpy()
    probe = probe.sort_values("sod")
    hit = pd.merge_asof(probe, sched.rename(columns={"departure_s": "sod"}), on="sod",
                        by=["shape_id", "stop_id"], direction="nearest", tolerance=args.max_gap_s)
    df = df.merge(hit[PASS_KEY + ["trip_id"]], on=PASS_KEY, how="left")
    share = df["trip_id"].notna().mean()
    print(f"Проходів: {len(first)}; прив'язано до рейсів розкладу {hit['trip_id'].notna().mean():.0%} "
          f"({df['trip_id'].nunique()} різних рейсів), вимірів із рейсом {share:.0%}")
    if share < 0.3:
        print("   замало збігів: перевірте, що --geo це каталог із розкладом тієї самої лінійної мережі, що й симулятор.")
        return 1
    df.to_parquet(path, index=False)
    print(f"Збережено {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())