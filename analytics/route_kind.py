"""Визначення виду транспорту маршруту.

У розкладі Львова тролейбуси записані як автобуси (route_type 3), тому вид визначається за
номером маршруту: назва, що починається з «Тр» і цифри (Тр22, Тр38), означає тролейбус.
Латинські T, p, r у такій назві (схожі на кириличні літери) вважаються тими самими літерами.
Решта значень береться з route_type розкладу: 0 трамвай, 3 автобус, 11 тролейбус.
"""
from __future__ import annotations

import re

TROLLEYBUS = 11
_TROLLEY_NAME = re.compile(r"^\s*[ТT][рpr]\s*\d", re.IGNORECASE)


def resolve_type(gtfs_type, short_name) -> int | None:
    """Вид транспорту: 11 для маршрутів «ТрN», інакше route_type розкладу (або None, якщо він невідомий)."""
    if short_name is not None and _TROLLEY_NAME.match(str(short_name)):
        return TROLLEYBUS
    try:
        return int(str(gtfs_type).strip())
    except (TypeError, ValueError):
        return None