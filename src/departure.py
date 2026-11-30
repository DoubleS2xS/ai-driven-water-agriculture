"""Detecting departures from the controller from the moisture sensor alone.

The flow meter tells, after the fact, which commands delivered no water
and which deliveries had no command (:mod:`src.label_qc`).  A farm that
runs this controller has the moisture probe — the controller needs it —
but not necessarily a meter.  The question here is what the probe alone
can catch, and how early:

**Supply faults — the no-response watchdog.**  After a commanded
opening, a nominal delivery lifts the reading by several quantisation
steps within about half an hour.  If the valve is still commanded open
*W* minutes after opening and the reading has not risen by
:attr:`DepartureConfig.response_steps` steps, the watchdog alarms.
Ground truth: the episode's flow-meter class (``no_flow`` or
``low_flow`` counts as a fault).  *W* is chosen causally — twice the
median response time of earlier episodes that wetted the bed, read from
the probe — and the full trade-off over a grid of *W* is reported
beside it.

**Water without a command — the wetting detector.**  With the valve
closed and no command for a while, a rise of
:attr:`DepartureConfig.wetting_steps` steps within an hour means water
arrived from somewhere.  Alarms are attributed to rain when the
reanalysis has rain in the preceding hours; the rest are unexplained
wetting.  Ground truth: the uncommanded deliveries the meter registered.

Both detectors read only the moisture series and the relay command —
the two signals the controller itself has.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.label_qc import QC_LOW_FLOW, QC_NO_FLOW
from src.sensor_record import SensorRecord, estimate_quantisation_step

FAULT_CLASSES: Tuple[str, ...] = (QC_NO_FLOW, QC_LOW_FLOW)


@dataclass(frozen=True)
class DepartureConfig:
    """Settings of the two detectors.

    Attributes
    ----------
    response_steps : int
        Rise, in quantisation steps, that counts as a response.
    wait_grid_min : tuple of float
        Watchdog waits *W* for the trade-off curve.
    default_wait_min : float
        *W* used before enough past responses have been seen.
    wait_factor : float
        *W* is this multiple of the median past response time.
    min_history : int
        Past responding episodes needed before *W* is learned.
    wetting_steps : int
        Rise, in steps, that the wetting detector alarms on.
    wetting_window_min : float
        Window over which that rise is measured.
    guard_after_close_min : float
        No wetting alarm this soon after a commanded episode closed.
    merge_min : float
        Wetting alarms closer than this are one alarm.
    match_after_end_min : float
        An alarm up to this long after an uncommanded delivery ends
        still detects it.
    rain_window_h : float
        Rain in this many hours before an alarm explains it.
    rain_min_mm : float
        Rain total that counts as explaining a rise.
    """

    response_steps: int = 2
    wait_grid_min: Tuple[float, ...] = (30, 40, 50, 60, 75, 90, 120, 180, 240)
    default_wait_min: float = 60.0
    wait_factor: float = 2.0
    min_history: int = 5
    wetting_steps: int = 2
    wetting_window_min: float = 60.0
    guard_after_close_min: float = 90.0
    merge_min: float = 120.0
    match_after_end_min: float = 90.0
    rain_window_h: float = 3.0
    rain_min_mm: float = 1.0


# ======================================================================
# Supply faults: the no-response watchdog
# ======================================================================

def causal_waits(episodes: pd.DataFrame, config: Optional[DepartureConfig] = None) -> np.ndarray:
    """Watchdog wait for each episode, learned from the moisture record alone.

    For episode *i*, the wait is :attr:`~DepartureConfig.wait_factor`
    times the median ``minutes_to_response`` of earlier episodes — those
    that *closed* before *i* opened, did not span a logging gap, and
    wetted the bed.  "Wetted" is read from the probe, not the meter, so
    the rule needs nothing a controller without a flow meter lacks.
    Until :attr:`~DepartureConfig.min_history` such episodes exist the
    wait is :attr:`~DepartureConfig.default_wait_min`.
    """
    cfg = config or DepartureConfig()
    past_ok = episodes[episodes["responded"].astype(bool) & ~episodes["spans_gap"]
                       & episodes["minutes_to_response"].notna()]
    waits = np.full(len(episodes), cfg.default_wait_min)
    for k, t_open in enumerate(episodes["open_time"]):
        past = past_ok[past_ok["close_time"] < t_open]["minutes_to_response"]
        if len(past) >= cfg.min_history:
            waits[k] = cfg.wait_factor * float(np.median(past))
    return waits


def watchdog(
    record: SensorRecord,
    episodes: pd.DataFrame,
    waits: Sequence[float] | float,
    config: Optional[DepartureConfig] = None,
) -> pd.DataFrame:
    """Apply the no-response watchdog to every commanded episode.

    The watchdog alarms at ``open_time + W`` when the valve is still
    commanded open then and no reading in ``(open_time, open_time + W]``
    rose :attr:`~DepartureConfig.response_steps` steps above the reading
    before the opening.

    Parameters
    ----------
    episodes : pd.DataFrame
        Output of :func:`src.label_qc.classify_episodes`.
    waits : float or sequence of float
        *W* in minutes, one for all episodes or one per episode.

    Returns
    -------
    pd.DataFrame
        ``episode``, ``open_time``, ``close_time``, ``qc_class``,
        ``fault``, ``wait_min``, ``eligible`` (open for longer than *W*),
        ``alarm``, ``alarm_time``, ``avoidable_h`` (time the episode
        stayed open after a correct alarm).
    """
    cfg = config or DepartureConfig()
    step = estimate_quantisation_step(record.moisture["soil_moisture"])
    rise = cfg.response_steps * step - 1e-6
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    w = np.broadcast_to(np.asarray(waits, dtype=float), (len(episodes),))
    rows = []
    for k, (_, e) in enumerate(episodes.iterrows()):
        t_alarm = e["open_time"] + pd.Timedelta(minutes=float(w[k]))
        still_open = e["close_time"] > t_alarm
        lo = np.searchsorted(mt, e["open_time"].to_datetime64(), side="right")
        hi = np.searchsorted(mt, t_alarm.to_datetime64(), side="right")
        responded = hi > lo and np.nanmax(mv[lo:hi]) >= e["moisture_before"] + rise
        alarm = bool(still_open and not responded and np.isfinite(e["moisture_before"]))
        fault = e["qc_class"] in FAULT_CLASSES
        rows.append({
            "episode": int(e["episode"]), "open_time": e["open_time"],
            "close_time": e["close_time"], "duration_h": float(e["duration_h"]),
            "qc_class": e["qc_class"], "fault": fault, "wait_min": float(w[k]),
            "eligible": bool(still_open), "alarm": alarm,
            "alarm_time": t_alarm if alarm else pd.NaT,
            "avoidable_h": (
                float((e["close_time"] - t_alarm) / pd.Timedelta(hours=1))
                if alarm and fault else 0.0
            ),
        })
    return pd.DataFrame(rows)


def summarise_watchdog(result: pd.DataFrame) -> Dict[str, float]:
    """Detection and false-alarm rates of one watchdog run."""
    faults = result[result["fault"]]
    nominal = result[~result["fault"]]
    elig_f = faults[faults["eligible"]]
    return {
        "n_faults": int(len(faults)),
        "n_faults_open_longer_than_wait": int(len(elig_f)),
        "detected": int(faults["alarm"].sum()),
        "detection_rate": float(faults["alarm"].mean()) if len(faults) else float("nan"),
        "detection_rate_eligible": float(elig_f["alarm"].mean()) if len(elig_f) else float("nan"),
        "n_nominal": int(len(nominal)),
        "false_alarms": int(nominal["alarm"].sum()),
        "false_alarm_rate": float(nominal["alarm"].mean()) if len(nominal) else float("nan"),
        "fault_hours": float(faults["duration_h"].sum()),
        "avoidable_fault_hours": float(result["avoidable_h"].sum()),
        "median_wait_min": float(result["wait_min"].median()),
        "by_class": {
            cls: {"n": int(len(g)), "eligible": int(g["eligible"].sum()),
                  "alarms": int(g["alarm"].sum())}
            for cls, g in result.groupby("qc_class")
        },
    }


def watchdog_curve(
    record: SensorRecord, episodes: pd.DataFrame, config: Optional[DepartureConfig] = None,
) -> pd.DataFrame:
    """Watchdog trade-off over :attr:`DepartureConfig.wait_grid_min`."""
    cfg = config or DepartureConfig()
    rows = []
    for w in cfg.wait_grid_min:
        s = summarise_watchdog(watchdog(record, episodes, w, cfg))
        rows.append({"wait_min": w, **s})
    return pd.DataFrame(rows)


def time_below_setpoint(
    record: SensorRecord, episodes: pd.DataFrame, low: float,
) -> pd.DataFrame:
    """Hours each episode spent with the reading at or below *low*.

    Each reading stands for the interval up to the next one, clipped to
    the episode and capped at one hour so that logging gaps are not
    counted as time.
    """
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    nxt = np.append(mt[1:], mt[-1])
    hour = np.timedelta64(1, "h")
    out = []
    for _, e in episodes.iterrows():
        a, b = e["open_time"].to_datetime64(), e["close_time"].to_datetime64()
        lo = max(int(np.searchsorted(mt, a, side="right")) - 1, 0)
        hi = int(np.searchsorted(mt, b, side="left"))
        idx = np.arange(lo, hi)
        starts = np.maximum(mt[idx], a)
        ends = np.minimum(np.minimum(nxt[idx], b), mt[idx] + hour)
        dur = np.clip((ends - starts) / hour, 0.0, None)
        out.append(float(dur[mv[idx] <= low + 1e-9].sum()))
    return pd.DataFrame({"episode": episodes["episode"].to_numpy(), "hours_at_or_below_low": out})


# ======================================================================
# Water without a command: the wetting detector
# ======================================================================

def _effective_closures(record: SensorRecord, need: float) -> np.ndarray:
    """Closure times of commanded episodes during which the reading rose.

    After such a closure water is still infiltrating, so a rise is not
    evidence of an uncommanded delivery.  A closure that ends a dry
    episode carries no such water, and gets no guard.
    """
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    rt = record.relay["timestamp"].to_numpy()
    rs = record.relay["relay"].to_numpy(dtype=int)
    d = np.diff(rs)
    opens = rt[1:][d == 1]
    closes = rt[1:][d == -1]
    out = []
    for c in closes:
        k = np.searchsorted(opens, c, side="left") - 1
        if k < 0:
            continue
        i = np.searchsorted(mt, opens[k], side="right") - 1
        j = np.searchsorted(mt, c, side="right")
        if i < 0 or j <= i + 1:
            continue
        if np.nanmax(mv[i + 1:j]) >= mv[i] + need:
            out.append(c)
    return np.asarray(out, dtype="datetime64[ns]")


def wetting_hits(
    record: SensorRecord, config: Optional[DepartureConfig] = None,
) -> pd.DataFrame:
    """Readings that rose while the valve was closed and had been for a while.

    A reading counts when it exceeds the minimum of the readings in the
    preceding :attr:`~DepartureConfig.wetting_window_min` by
    :attr:`~DepartureConfig.wetting_steps` steps, the relay was logged
    and read 0 throughout that window, and no commanded episode that
    wetted the bed closed within
    :attr:`~DepartureConfig.guard_after_close_min`.

    Returns
    -------
    pd.DataFrame
        ``time``, ``rise``.
    """
    cfg = config or DepartureConfig()
    step = estimate_quantisation_step(record.moisture["soil_moisture"])
    need = cfg.wetting_steps * step - 1e-6
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    rt = record.relay["timestamp"].to_numpy()
    rs = record.relay["relay"].to_numpy(dtype=int)
    win = np.timedelta64(int(cfg.wetting_window_min * 60), "s")
    guard = np.timedelta64(int(cfg.guard_after_close_min * 60), "s")
    closes = _effective_closures(record, cfg.response_steps * step - 1e-6)
    ones = np.cumsum(np.concatenate([[0], rs]))
    hits = []
    for k in range(1, len(mt)):
        lo = np.searchsorted(mt, mt[k] - win, side="left")
        if lo >= k:
            continue
        r = mv[k] - np.nanmin(mv[lo:k])
        if not r >= need:
            continue
        a = np.searchsorted(rt, mt[k] - win, side="left")
        b = np.searchsorted(rt, mt[k], side="right")
        if b <= a or ones[b] - ones[a] > 0:
            continue  # unlogged, or a command was open in the window
        c = np.searchsorted(closes, mt[k], side="right")
        if c > 0 and mt[k] - closes[c - 1] < guard:
            continue
        hits.append((pd.Timestamp(mt[k]), round(float(r), 2)))
    return pd.DataFrame(hits, columns=["time", "rise"])


def wetting_alarms(
    record: SensorRecord,
    rain: Optional[pd.Series] = None,
    config: Optional[DepartureConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Merge wetting hits into alarms and attribute them to rain.

    Hits closer than :attr:`~DepartureConfig.merge_min` form one alarm.

    Returns
    -------
    alarms, hits
        *alarms*: ``alarm``, ``time`` (first hit), ``last_hit``,
        ``n_hits``, ``rise`` (largest), ``rain_mm`` (in the
        :attr:`~DepartureConfig.rain_window_h` before the first hit) and
        ``attributed`` (``rain`` / ``unexplained``).  *hits*: the hits of
        :func:`wetting_hits` with their ``alarm`` id.
    """
    cfg = config or DepartureConfig()
    hits = wetting_hits(record, cfg)
    cols = ["alarm", "time", "last_hit", "n_hits", "rise", "rain_mm", "attributed"]
    if hits.empty:
        return pd.DataFrame(columns=cols), hits.assign(alarm=pd.Series(dtype=int))
    hits["alarm"] = (hits["time"].diff() > pd.Timedelta(minutes=cfg.merge_min)).cumsum()
    al = hits.groupby("alarm").agg(
        time=("time", "first"), last_hit=("time", "last"),
        n_hits=("time", "size"), rise=("rise", "max"),
    ).reset_index()
    if rain is not None:
        r = rain.sort_index()
        al["rain_mm"] = [
            round(float(r[(r.index >= (t - pd.Timedelta(hours=cfg.rain_window_h)).floor("h"))
                          & (r.index <= t.floor("h"))].sum()), 2)
            for t in al["time"]
        ]
    else:
        al["rain_mm"] = np.nan
    al["attributed"] = np.where(al["rain_mm"] >= cfg.rain_min_mm, "rain", "unexplained")
    return al[cols], hits


def match_wetting(
    alarms: pd.DataFrame,
    hits: pd.DataFrame,
    events: pd.DataFrame,
    config: Optional[DepartureConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score wetting alarms against the metered uncommanded deliveries.

    An event is detected when a hit falls between its start and
    :attr:`~DepartureConfig.match_after_end_min` after its end; an alarm
    is explained by metered water when any of its hits detects an event.

    Returns
    -------
    events_scored, alarms_scored
        *events_scored* adds ``detected`` and ``minutes_to_alarm`` (first
        hit after the event start); *alarms_scored* adds ``explanation``
        (``metered`` / ``rain`` / ``none``).
    """
    cfg = config or DepartureConfig()
    after = pd.Timedelta(minutes=cfg.match_after_end_min)
    ev = events.copy().reset_index(drop=True)
    al = alarms.copy().reset_index(drop=True)
    metered_alarms: set = set()
    det, delay = [], []
    for _, e in ev.iterrows():
        inside = hits[(hits["time"] >= e["start"]) & (hits["time"] <= e["end"] + after)]
        det.append(bool(len(inside)))
        delay.append(
            float((inside["time"].min() - e["start"]) / pd.Timedelta(minutes=1))
            if len(inside) else float("nan")
        )
        metered_alarms.update(int(a) for a in inside["alarm"])
    ev["detected"] = det
    ev["minutes_to_alarm"] = delay
    al["explanation"] = np.where(
        al["alarm"].isin(metered_alarms), "metered",
        np.where(al["attributed"] == "rain", "rain", "none"),
    )
    return ev, al


def summarise_wetting(
    events_scored: pd.DataFrame, alarms_scored: pd.DataFrame, days: float,
) -> Dict[str, float]:
    """Event recall, alarm explanations and false alarms per day."""
    resp = events_scored[events_scored["responded"].astype(bool)]
    expl = alarms_scored["explanation"].value_counts().to_dict() if len(alarms_scored) else {}
    return {
        "n_uncommanded_events": int(len(events_scored)),
        "n_with_moisture_response": int(len(resp)),
        "detected_all": int(events_scored["detected"].sum()),
        "recall_all": float(events_scored["detected"].mean()) if len(events_scored) else float("nan"),
        "detected_responding": int(resp["detected"].sum()),
        "recall_responding": float(resp["detected"].mean()) if len(resp) else float("nan"),
        "litres_detected": float(events_scored.loc[events_scored["detected"], "volume_l"].sum()),
        "litres_total": float(events_scored["volume_l"].sum()),
        "median_minutes_to_alarm": float(resp["minutes_to_alarm"].median()) if resp["detected"].any() else float("nan"),
        "n_alarms": int(len(alarms_scored)),
        "alarms_by_explanation": {k: int(v) for k, v in expl.items()},
        "unexplained_alarms_per_day": float(expl.get("none", 0) / days) if days else float("nan"),
    }


def describe_config(config: Optional[DepartureConfig] = None) -> Dict[str, object]:
    """The detector settings, for the metadata file."""
    return asdict(config or DepartureConfig())
