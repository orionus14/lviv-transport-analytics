"""Прогноз прибуття машини на наступні зупинки для підказки на карті.

Модель створює modeling/eta_vs_schedule.py --save (файл <data>/models/eta.joblib). Тут вона
застосовується до машини з потоку позицій:
  1. рейс машини (trip_id) дає лінію маршруту, перелік зупинок і розкладові часи;
  2. позиція проєктується на лінію, визначається остання пройдена зупинка i;
  3. момент виїзду із зупинки i оцінюється за типовим часом відрізка (потік дає лише поточну
     позицію, а не момент проїзду);
  4. запізнення на виїзді, запас часу в розкладі й типові часи відрізків формують ті самі
     ознаки, що й під час навчання; модель дає час до кожної з наступних зупинок.
Історія: якщо передано попередні позиції цієї ж машини (знімки колектора), з них відновлюються
моменти проїзду останніх зупинок. Тоді момент виїзду з зупинки i й запізнення відомі точно, а
відхилення трьох попередніх відрізків від норми (dev1..dev3, dev_mean) і кількість відрізків
позаду (n_before) є справжніми, як під час навчання. Без історії ці ознаки порожні, як на початку
рейсу, і прогноз трохи грубіший за оцінений у eta_comparison.json.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "processing", _ROOT / "analytics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from build_dataset import TZ, daypart  # noqa: E402
from common import TRANSFORMER, latest_static, load_static, to_seconds  # noqa: E402

MAX_CROSS_GAP_S = 180.0    # між двома позиціями, що оточують зупинку, не більше цього часу: інакше момент проїзду невідомий
MAX_LINE_DIST_M = 80.0     # далі цього від лінії машина вважається такою, що з'їхала з маршруту
DAY_S = 86400.0


def _wrap(x: float) -> float:
    return (x + DAY_S / 2) % DAY_S - DAY_S / 2


class EtaService:
    def __init__(self, data: Path, model_path: Path | None = None):
        self.data = data
        self.model_path = model_path or data / "models" / "eta.joblib"
        self._model: tuple[float, dict] | None = None
        self._static: dict | None = None

    # ------------------------------------------------------------ ресурси
    def _load_model(self) -> dict | None:
        if not self.model_path.exists():
            return None
        mtime = self.model_path.stat().st_mtime
        if self._model is None or self._model[0] != mtime:
            import joblib
            self._model = (mtime, joblib.load(self.model_path))
        return self._model[1]

    def _load_static(self) -> dict:
        path = latest_static(self.data, None)
        if not path or not path.exists():
            raise RuntimeError("немає розкладу (GTFS)")
        if self._static is not None and self._static["file"] == path.name:
            return self._static
        lines, _, _, _ = load_static(path)
        with zipfile.ZipFile(path) as z:
            def read(name, **kw):
                with z.open(name) as fh:
                    return pd.read_csv(fh, dtype=str, encoding="utf-8-sig", **kw)
            trips = read("trips.txt", usecols=lambda c: c in ("trip_id", "route_id", "shape_id"))
            st = read("stop_times.txt", usecols=lambda c: c in (
                "trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"))
        st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
        dep = st["departure_time"] if "departure_time" in st else st["arrival_time"]
        arr = st["arrival_time"] if "arrival_time" in st else st["departure_time"]
        st["arrival_s"] = to_seconds(arr).fillna(to_seconds(dep))
        st["departure_s"] = to_seconds(dep).fillna(st["arrival_s"])
        st = st.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
        ss_path = self.data / "parquet" / "static" / "shape_stops.parquet"
        if not ss_path.exists():
            raise RuntimeError("немає shape_stops.parquet (python processing/build_shape_stops.py)")
        shape_stops = {sid: g.sort_values("stop_idx").reset_index(drop=True)
                       for sid, g in pd.read_parquet(ss_path).groupby("shape_id")}
        self._static = {"file": path.name, "lines": lines, "trips": trips.set_index("trip_id"),
                        "st": st, "st_idx": st.groupby("trip_id").indices, "shape_stops": shape_stops}
        return self._static

    # ------------------------------------------------------------ історія
    @staticmethod
    def _crossings(history, line, a, i: int, t_ref: float, along: float, pt) -> dict[int, float]:
        """Моменти проїзду зупинок i-3..i за попередніми позиціями машини: {індекс зупинки: епоха, с}.
        Позиції проєктуються на лінію; відстань уздовж лінії робиться неспадною (шум GPS), момент
        проїзду знаходиться лінійною інтерполяцією між двома сусідніми позиціями."""
        if not history:
            return {}
        import shapely
        from_pts = []
        for t, lon, lat in history:
            x, y = TRANSFORMER.transform(float(lon), float(lat))
            p = shapely.Point(x, y)
            if p.distance(line) <= MAX_LINE_DIST_M:
                from_pts.append((float(t), float(line.project(p))))
        from_pts.append((t_ref, along))
        from_pts.sort()
        ts = np.array([p[0] for p in from_pts])
        al = np.maximum.accumulate(np.array([p[1] for p in from_pts]))
        out: dict[int, float] = {}
        for k in range(max(i - 3, 0), i + 1):
            n = int(np.searchsorted(al, a[k], side="left"))        # перша позиція не раніше зупинки
            if n == 0 or n >= len(al):
                continue
            if al[n] > a[k] + 1e-9 and ts[n] - ts[n - 1] > MAX_CROSS_GAP_S:
                continue
            span = al[n] - al[n - 1]
            out[k] = float(ts[n - 1] + (ts[n] - ts[n - 1]) * ((a[k] - al[n - 1]) / span)) if span > 1e-9 else float(ts[n])
        return out

    # ------------------------------------------------------------ стан
    def status(self) -> dict:
        m = self._load_model()
        if m is None:
            return {"available": False,
                    "reason": "модель не навчена: python modeling/eta_vs_schedule.py --data data --save"}
        ev = (m.get("eval_overall") or {})
        return {"available": True, "synthetic": bool(m.get("synthetic")), "days": m.get("days"),
                "schedule": m.get("schedule"), "horizons": m.get("horizons"),
                "mae_s": {k: v.get("mae_s") for k, v in ev.items()}}

    # ------------------------------------------------------------ прогноз
    def predict(self, v: dict, now: float, n_stops: int = 6,
                history: list | None = None) -> dict:
        """v: vehicle_id, trip_id, route_id, lon, lat, age_s. now: момент запиту (епоха, с).
        history: попередні позиції цієї машини [(епоха, lon, lat), ...] (необов'язково)."""
        m = self._load_model()
        if m is None:
            return {"available": False, "reason": self.status()["reason"]}
        try:
            S = self._load_static()
        except RuntimeError as err:
            return {"available": False, "reason": str(err)}
        trip = v.get("trip_id")
        if not trip or trip not in S["st_idx"] or trip not in S["trips"].index:
            return {"available": False, "reason": "рейсу машини немає в розкладі"}
        shape_id = S["trips"].loc[trip, "shape_id"]
        ss = S["shape_stops"].get(shape_id)
        line = S["lines"].get(shape_id)
        if ss is None or line is None or len(ss) < 2:
            return {"available": False, "reason": "для лінії рейсу немає зупинок"}

        import shapely
        x, y = TRANSFORMER.transform(float(v["lon"]), float(v["lat"]))
        pt = shapely.Point(x, y)
        if pt.distance(line) > MAX_LINE_DIST_M:
            return {"available": False, "reason": "машина поза лінією маршруту"}
        along = float(line.project(pt))
        a = ss["along_m"].to_numpy(float)
        i = int(np.searchsorted(a, along, side="right") - 1)
        before_start = i < 0
        i = max(i, 0)
        if i >= len(ss) - 1:
            return {"available": False, "reason": "машина вже на кінцевій зупинці"}

        rows = S["st"].iloc[S["st_idx"][trip]].drop_duplicates("stop_id", keep=False).set_index("stop_id")
        sid = ss["stop_id"].astype(str).to_numpy()
        if sid[i] not in rows.index:
            return {"available": False, "reason": "для зупинки виїзду немає розкладового часу"}
        sched_dep_i = float(rows.loc[sid[i], "departure_s"])

        t_ref = now - float(v.get("age_s") or 0.0)
        local_ref = pd.Timestamp(t_ref, unit="s", tz="UTC").tz_convert(TZ)
        weekend = bool(local_ref.dayofweek >= 5)
        dpart = daypart(pd.Series([local_ref.hour]), pd.Series([weekend])).iloc[0]

        seg_len = ss["seg_len_m"].to_numpy(float)
        g1, g2 = m["g1"], m["g2"]

        def typical(k: int) -> float:
            """Типовий час відрізка k: за добовою частиною, інакше за всім днем, інакше за довжиною."""
            key = f"{shape_id}|{int(ss.loc[k, 'stop_idx'])}"
            val = g2.get((key, dpart, weekend)) if (key, dpart, weekend) in g2.index else None
            if val is None or not np.isfinite(val):
                val = g1.get(key)
            if val is None or not np.isfinite(val):
                val = seg_len[k] / m["speed0"]
            return float(val)

        b2 = {k: typical(k) for k in range(max(i - 3, 0), min(i + n_stops, len(ss) - 1))}

        cross = self._crossings(history, line, a, i, t_ref, along, pt)
        frac = 0.0 if before_start else float(np.clip((along - a[i]) / max(seg_len[i], 1.0), 0, 1))
        if i in cross:
            t_from, from_history = cross[i], True            # момент виїзду з зупинки i відомий зі знімків
        else:
            t_from, from_history = t_ref - frac * b2[i], False
        local_from = pd.Timestamp(t_from, unit="s", tz="UTC").tz_convert(TZ)
        sod = local_from.hour * 3600 + local_from.minute * 60 + local_from.second
        delay_from = _wrap(sod - sched_dep_i)
        sched_epoch_i = t_from - delay_from
        code = m["route_codes"].get(v.get("route_id"), -1)

        dev = [np.nan, np.nan, np.nan]
        for k in (1, 2, 3):                                   # відхилення k-го відрізка перед зупинкою i
            j = i - k
            if j >= 0 and j in cross and j + 1 in cross and j in b2:
                dev[k - 1] = (cross[j + 1] - cross[j]) / b2[j] - 1.0
        n_before = 0
        while i - n_before - 1 >= 0 and (i - n_before - 1) in cross and (i - n_before) in cross:
            n_before += 1
        dev_mean = float(np.nanmean(dev)) if not np.all(np.isnan(dev)) else np.nan

        stops, feats = [], []
        for j in range(i + 1, min(i + n_stops, len(ss) - 1) + 1):
            if sid[j] not in rows.index:
                continue
            sched_arr = float(rows.loc[sid[j], "arrival_s"])
            sum_b2 = float(sum(b2[k] for k in range(i, j)))
            sched_gap = sched_arr - sched_dep_i
            feats.append({"h": j - i, "sum_b2": sum_b2, "sched_gap": sched_gap,
                          "slack_ratio": sched_gap / sum_b2, "sum_len": float(seg_len[i:j].sum()),
                          "delay_from": delay_from, "dev1": dev[0], "dev2": dev[1], "dev3": dev[2],
                          "dev_mean": dev_mean, "hour": local_from.hour,
                          "minute_of_day": local_from.hour * 60 + local_from.minute,
                          "weekday": int(local_from.dayofweek), "is_weekend": int(weekend),
                          "route_code": code, "stop_idx": int(ss.loc[i, "stop_idx"]), "n_before": n_before})
            stops.append({"stop_id": sid[j], "name": ss.loc[j, "stop_name"], "h": j - i,
                          "sum_b2": sum_b2, "sched_gap": sched_gap})
        if not stops:
            return {"available": False, "reason": "для наступних зупинок немає розкладових часів"}
        X = pd.DataFrame(feats)[m["features"]]
        gap = X["sum_b2"].to_numpy() * np.exp(m["model"].predict(X))
        eta = np.maximum.accumulate(np.maximum(t_from + gap, now + 1.0))     # прибуття не раніше за поточну мить, порядок зупинок
        for s, g_, e_ in zip(stops, gap, eta):
            s["scheduled_ts"] = round(sched_epoch_i + s.pop("sched_gap"), 0)
            s["eta_ts"] = round(float(e_), 0)
            s["history_ts"] = round(float(max(t_from + s.pop("sum_b2"), now + 1.0)), 0)
            s["delta_s"] = round(s["eta_ts"] - s["scheduled_ts"], 0)
        return {"available": True, "vehicle_id": v.get("vehicle_id"), "trip_id": trip,
                "origin_stop": ss.loc[i, "stop_name"], "delay_s": round(float(delay_from), 0),
                "stops": stops, "model": self.status(),
                "history": {"used": from_history, "known_segments_before": n_before,
                            "points": len(history or [])}}