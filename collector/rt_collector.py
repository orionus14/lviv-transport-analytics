#!/usr/bin/env python3
"""Колектор GTFS-Realtime.

Періодично завантажує з відкритого сервісу потоки позицій машин і оновлень рейсів та зберігає
кожну відповідь без змін у вигляді стиснутих файлів (сирий архів): data/raw/<потік>/<дата>/<час>.pb.gz.
Аналіз тут не виконується: розбір даних відбувається на пізніших етапах, а втрачені знімки
відновити неможливо.

Ідентичні відповіді не дублюються (порівняння за хешем), тимчасові збої мережі та обірвані
відповіді повторюються, після тривалих збоїв пауза між запитами зростає. Стан роботи
записується у data/health.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import signal
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    from google.transit import gtfs_realtime_pb2
except ImportError:  # перевірка формату вимкнена, якщо бібліотеки немає
    gtfs_realtime_pb2 = None

# Джерело: відкриті дані Львівської міської ради, ліцензія CC-BY-4.0.
# Потік оповіщень (.../alerts) 7.11.2026 повертав помилку 404, тому його тут немає.
# Якщо він з'явиться, його можна додати без зміни коду:
#   --feed vehicle_position=URL --feed trip_updates=URL --feed alerts=URL
DEFAULT_FEEDS = {
    "vehicle_position": "https://track.ua-gis.com/gtfs/lviv/vehicle_position",
    "trip_updates": "https://track.ua-gis.com/gtfs/lviv/trip_updates",
}
# Як часто опитувати кожен потік (секунди). Не робіть частіше ~10 с.
DEFAULT_INTERVALS = {"vehicle_position": 11, "trip_updates": 30, "alerts": 60}
MAX_BACKOFF = 120  # після помилки пауза росте, але не більше 2 хвилин
QUICK_RETRIES = 2        # додаткові швидкі спроби, якщо відповідь обірвалась
QUICK_RETRY_PAUSE = 1.5  # пауза між ними, секунди
# Тимчасові збої (обрив з'єднання, пошкоджена відповідь, таймаут):
TRANSIENT_ERRORS = (
    ValueError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)
USER_AGENT = "transport-analytics-research/0.1 (academic project)"

log = logging.getLogger("collector")
STOP = False


def _request_stop(signum, frame):
    global STOP
    STOP = True


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class FeedState:
    """Поточний стан одного потоку: коли опитувати, скільки успіхів і помилок."""

    name: str
    url: str
    interval: float
    next_due: float = 0.0
    consecutive_fails: int = 0
    ok_saved: int = 0
    ok_unchanged: int = 0
    quick_retries: int = 0  # скільки разів довелось повторити обірвану відповідь
    fail_total: int = 0
    last_success_utc: str | None = None
    last_error: str | None = None
    last_bytes: int | None = None
    last_hash: str | None = None


def validate(body: bytes) -> None:
    """Перевіряє, що відповідь схожа на дані GTFS-Realtime."""
    if not body:
        raise ValueError("порожня відповідь")
    if gtfs_realtime_pb2 is None:
        return
    msg = gtfs_realtime_pb2.FeedMessage()
    try:
        msg.ParseFromString(body)
    except Exception as exc:  # protobuf кидає різні типи помилок
        raise ValueError(f"не вдалося розібрати protobuf: {exc}") from exc
    if not msg.HasField("header"):
        raise ValueError("у відповіді немає заголовка GTFS-RT")


def save_raw(out_dir: Path, name: str, body: bytes, when: datetime) -> Path:
    """Зберігає знімок у data/raw/<потік>/<дата>/<час>.pb.gz (атомарно)."""
    folder = out_dir / "raw" / name / when.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (when.strftime("%Y%m%dT%H%M%S") + "Z.pb.gz")
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb") as fh:
        fh.write(body)
    tmp.replace(path)  # файл з'являється лише повністю записаним
    return path


def download(session: requests.Session, st: FeedState, timeout: float) -> bytes:
    """Завантажує потік. Якщо відповідь обірвалась, швидко пробує ще раз.

    Обриви трапляються на боці сервера. Повторювати їх варто одразу, а не
    чекати довгу паузу: інакше в даних з'являється прогалина.
    Помилки на кшталт 404 чи 503 не повторюються тут, їх обробляє основний цикл.
    """
    last_exc: Exception | None = None
    for attempt in range(QUICK_RETRIES + 1):
        try:
            resp = session.get(st.url, timeout=timeout)
            resp.raise_for_status()
            body = resp.content
            validate(body)
            return body
        except TRANSIENT_ERRORS as exc:
            last_exc = exc
            if attempt < QUICK_RETRIES:
                st.quick_retries += 1
                time.sleep(QUICK_RETRY_PAUSE)
    raise last_exc  # type: ignore[misc]


def fetch_and_store(session: requests.Session, st: FeedState, out_dir: Path,
                    timeout: float) -> str:
    body = download(session, st, timeout)
    st.last_bytes = len(body)
    digest = hashlib.sha256(body).hexdigest()
    if digest == st.last_hash:  # потік не змінився: дублікат не зберігається
        return "unchanged"
    save_raw(out_dir, st.name, body, utc_now())
    st.last_hash = digest
    return "saved"


def write_health(out_dir: Path, states: list[FeedState], started: str) -> None:
    """Файл data/health.json: за ним видно, чи колектор живий."""
    data = {
        "started_utc": started,
        "updated_utc": utc_now().isoformat(timespec="seconds"),
        "feeds": {s.name: {k: v for k, v in asdict(s).items()
                           if k not in ("last_hash", "next_due")} for s in states},
    }
    tmp = out_dir / "health.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "health.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Колектор GTFS-Realtime")
    p.add_argument("--out", default="data", help="куди зберігати дані (data)")
    p.add_argument("--feed", action="append", metavar="ІМ'Я=URL",
                   help="свій потік замість стандартних (можна кілька разів)")
    p.add_argument("--interval", type=float,
                   help="одна й та сама пауза для всіх потоків, секунди")
    p.add_argument("--timeout", type=float, default=15, help="ліміт очікування, с")
    p.add_argument("--once", action="store_true", help="один запит до кожного потоку й вихід")
    p.add_argument("--duration", type=float, help="працювати лише N секунд (для тестів)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    feeds = dict(DEFAULT_FEEDS)
    if args.feed:
        feeds = {}
        for item in args.feed:
            name, _, url = item.partition("=")
            feeds[name] = url

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now().isoformat(timespec="seconds")
    states = [FeedState(name, url,
                        args.interval or DEFAULT_INTERVALS.get(name, 30))
              for name, url in feeds.items()]

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    deadline = time.monotonic() + args.duration if args.duration else None
    log.info("Старт. Потоки: %s. Дані: %s", ", ".join(feeds), out_dir.resolve())

    while not STOP:
        now = time.monotonic()
        for st in states:
            if now < st.next_due:
                continue
            try:
                result = fetch_and_store(session, st, out_dir, args.timeout)
                st.consecutive_fails = 0
                st.last_error = None
                st.last_success_utc = utc_now().isoformat(timespec="seconds")
                if result == "saved":
                    st.ok_saved += 1
                else:
                    st.ok_unchanged += 1
                # наступний запит через рівний інтервал, без накопичення зсуву
                st.next_due = max(st.next_due + st.interval, now + 1)
            except Exception as exc:
                st.fail_total += 1
                st.consecutive_fails += 1
                st.last_error = f"{type(exc).__name__}: {exc}"[:200]
                pause = min(st.interval * 2 ** st.consecutive_fails, MAX_BACKOFF)
                st.next_due = now + pause
                log.warning("%s: помилка (%s). Повтор через %.0f с",
                            st.name, st.last_error, pause)
            write_health(out_dir, states, started)

        if args.once or (deadline and time.monotonic() >= deadline):
            break
        time.sleep(0.5)

    write_health(out_dir, states, started)
    log.info("Зупинено.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())