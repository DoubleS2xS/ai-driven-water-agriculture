"""Flow-meter quality control of the irrigation labels.

The relay file records the state the controller *commanded*, not the
water the field received.  The two part company in both directions, and
the flow meter — logged at the same 5-minute cadence and never used for
labels before — tells them apart:

**Commanded but dry.**  The valve is commanded open while the meter
registers (almost) nothing.  The hysteresis controller then holds the
valve open, because moisture never climbs to the upper set point, and a
supply outage turns into a multi-day "irrigation episode".  The 117-hour
episode that dominated fold 4 of the original study is one of these.

**Water without a command.**  The meter registers deliveries of hundreds
of litres while the relay reads 0 and moisture jumps.  The companion
article (Orihuela et al., 2025) compares the automated system against
the farmer's manual irrigation; these events are that manual irrigation,
on the same line and the same bed.

Each relay episode is classified by the water that followed it, each
uncommanded delivery is listed as an event, and every UTC hour gets a QC
state.  Thresholds are physical and chosen from gaps in the observed
distributions, not tuned to any downstream result:

* nominal deliveries run at roughly 600–1 700 L/h;
* a handful of episodes ran at 75–300 L/h (degraded supply, valve open
  for many hours until the bed was wet);
* dry episodes ran at 0–11 L/h.

No threshold below sits near any observed episode, so moving it within
its gap changes no classification (``tests/test_label_qc.py`` checks
the boundary cases).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.sensor_record import (
    SensorRecord,
    counter_at,
    estimate_quantisation_step,
    last_reading_before,
    max_reading_between,
    relay_episodes,
)

#: Paraguay standard time, for reporting when people irrigated by hand.
LOCAL_UTC_OFFSET_HOURS: float = -4.0

QC_NOMINAL = "nominal"
QC_LOW_FLOW = "low_flow"
QC_NO_FLOW = "no_flow"
QC_UNCOMMANDED = "uncommanded"
QC_IDLE = "idle"
QC_GAP = "gap"


@dataclass(frozen=True)
class QCConfig:
    """Thresholds of the flow-meter audit.

    Attributes
    ----------
    tail_minutes : float
        Water registered up to this long after a closure still belongs
        to the episode (meter and pipe lag).
    no_flow_rate_l_per_h : float
        Mean delivery rate below which a commanded episode counts as
        dry.  Observed dry episodes: 0–11 L/h; the slowest wet one: 74.
    nominal_rate_l_per_h : float
        Rate at or above which supply counts as nominal.  Observed
        degraded episodes: 74–282 L/h; the slowest nominal one: 427.
    flowing_increment_l : float
        A 5-minute counter increment above this counts as water moving.
    guard_minutes : float
        Flow this close to an open-command sample is attributed to that
        command, not counted as uncommanded.
    merge_minutes : float
        Uncommanded flow samples closer than this form one event.
    min_event_volume_l : float
        Smallest uncommanded delivery reported as an event.
    response_window_h : float
        How long after a closure (or event end) a moisture rise is still
        attributed to it.
    response_steps : int
        Rise, in sensor quantisation steps, that counts as a response.
    rain_min_mm : float
        Rainfall in the episode window above which an unmetered rise is
        attributed to rain.
    hourly_min_delivery_l : float
        Hourly volume above which water counts as delivered in that hour.
    """

    tail_minutes: float = 10.0
    no_flow_rate_l_per_h: float = 30.0
    nominal_rate_l_per_h: float = 350.0
    flowing_increment_l: float = 2.0
    guard_minutes: float = 15.0
    merge_minutes: float = 30.0
    min_event_volume_l: float = 50.0
    response_window_h: float = 1.0
    response_steps: int = 2
    rain_min_mm: float = 1.0
    hourly_min_delivery_l: float = 20.0


def _rain_between(
    rain: Optional[pd.Series], starts: pd.Series, ends: pd.Series,
) -> np.ndarray:
    """Total hourly rainfall over the hours overlapping each window."""
    if rain is None:
        return np.full(len(starts), np.nan)
    r = rain.sort_index()
    out = np.empty(len(starts))
    for k, (a, b) in enumerate(zip(starts, ends)):
        hours = r[(r.index >= a.floor("h")) & (r.index <= b.floor("h"))]
        out[k] = float(hours.sum())
    return out


def _time_to_response(
    record: SensorRecord, starts, ends, before: np.ndarray, rise: float,
) -> np.ndarray:
    """Minutes from each start to the first reading ``rise`` above *before*."""
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    out = np.full(len(before), np.nan)
    for k, (a, b) in enumerate(zip(pd.to_datetime(starts), pd.to_datetime(ends))):
        lo = np.searchsorted(mt, a.to_datetime64(), side="left")
        hi = np.searchsorted(mt, b.to_datetime64(), side="right")
        hit = np.flatnonzero(mv[lo:hi] >= before[k] + rise - 1e-9)
        if len(hit) and np.isfinite(before[k]):
            out[k] = (mt[lo + hit[0]] - a.to_datetime64()) / np.timedelta64(1, "m")
    return out


def classify_episodes(
    record: SensorRecord,
    config: Optional[QCConfig] = None,
    rain: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Classify every commanded episode by the water that followed it.

    Parameters
    ----------
    record : SensorRecord
        Native-resolution sensor record.
    config : QCConfig, optional
        Audit thresholds.
    rain : pd.Series, optional
        Hourly precipitation (mm/h) indexed by UTC hour, used to attribute
        moisture rises that the meter cannot explain.

    Returns
    -------
    pd.DataFrame
        The columns of :func:`src.sensor_record.relay_episodes` plus
        ``delivered_l``, ``rate_l_per_h``, ``flowing_minutes``,
        ``moisture_before``, ``moisture_peak``, ``moisture_rise``,
        ``responded``, ``minutes_to_response``, ``rain_mm``,
        ``qc_class`` (nominal / low_flow / no_flow) and
        ``wetting_source`` (metered / rain / unmetered / none).
    """
    cfg = config or QCConfig()
    eps = relay_episodes(record.relay)
    tail = pd.Timedelta(minutes=cfg.tail_minutes)
    window = pd.Timedelta(hours=cfg.response_window_h)
    step = estimate_quantisation_step(record.moisture["soil_moisture"])

    delivered = (
        counter_at(record.flow, eps["close_time"] + tail)
        - counter_at(record.flow, eps["open_time"])
    )
    eps["delivered_l"] = np.round(delivered, 1)
    # Rate over the *logged* part of the episode.  Where the log is
    # interrupted, water registered across the gap is still counted (the
    # counter is cumulative), so this is the most generous rate the data
    # allow: an episode classed dry on it was dry.
    hours = (eps["duration_h"] - eps["gap_hours"]).clip(lower=1.0 / 60.0)
    eps["rate_l_per_h"] = np.round(delivered / hours, 1)

    ft = record.flow["timestamp"].to_numpy()
    fl = record.flow["flow_l"].to_numpy()
    flowing = []
    for a, b in zip(eps["open_time"], eps["close_time"] + tail):
        lo = np.searchsorted(ft, a.to_datetime64(), side="right")
        hi = np.searchsorted(ft, b.to_datetime64(), side="right")
        flowing.append(5.0 * int((fl[lo:hi] > cfg.flowing_increment_l).sum()))
    eps["flowing_minutes"] = flowing

    # A rise is attributed to an episode only until the next one opens,
    # so a nominal delivery cannot lend its response to a dry predecessor.
    next_open = eps["open_time"].shift(-1).fillna(pd.Timestamp.max)
    resp_end = pd.concat(
        [eps["close_time"] + window, next_open - pd.Timedelta(seconds=1)],
        axis=1,
    ).min(axis=1)
    before, _ = last_reading_before(record.moisture, eps["open_time"])
    peak = max_reading_between(record.moisture, eps["open_time"], resp_end)
    eps["moisture_before"] = before
    eps["moisture_peak"] = peak
    eps["moisture_rise"] = np.round(peak - before, 2)
    threshold = cfg.response_steps * step
    eps["responded"] = eps["moisture_rise"] >= threshold - 1e-6
    eps["minutes_to_response"] = _time_to_response(
        record, eps["open_time"], resp_end, before, threshold,
    )
    eps["rain_mm"] = np.round(
        _rain_between(rain, eps["open_time"] - pd.Timedelta(hours=1), resp_end), 2,
    )

    rate = eps["rate_l_per_h"]
    eps["qc_class"] = np.where(
        rate < cfg.no_flow_rate_l_per_h, QC_NO_FLOW,
        np.where(rate < cfg.nominal_rate_l_per_h, QC_LOW_FLOW, QC_NOMINAL),
    )
    source = np.where(eps["responded"], "unmetered", "none").astype(object)
    source[(eps["qc_class"] != QC_NO_FLOW).to_numpy() & eps["responded"].to_numpy()] = "metered"
    rainy = (eps["rain_mm"] >= cfg.rain_min_mm).to_numpy()
    source[(eps["qc_class"] == QC_NO_FLOW).to_numpy() & eps["responded"].to_numpy() & rainy] = "rain"
    eps["wetting_source"] = source
    return eps


def uncommanded_flow_events(
    record: SensorRecord,
    config: Optional[QCConfig] = None,
    rain: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """List deliveries the flow meter registered with no open command.

    A 5-minute increment counts when it exceeds
    :attr:`QCConfig.flowing_increment_l`, no relay sample reading 1 lies
    within :attr:`QCConfig.guard_minutes`, and the relay log is not
    interrupted around it (a sample exists within the guard).  Such
    increments closer than :attr:`QCConfig.merge_minutes` are merged.

    Returns
    -------
    pd.DataFrame
        ``start``, ``end``, ``volume_l``, ``n_increments``,
        ``moisture_before``, ``moisture_peak``, ``moisture_rise``,
        ``responded``, ``minutes_to_response``, ``rain_mm``,
        ``start_hour_utc``, ``start_hour_local``.
    """
    cfg = config or QCConfig()
    guard = np.timedelta64(int(cfg.guard_minutes * 60), "s")
    f = record.flow
    r = record.relay
    ft = f["timestamp"].to_numpy()
    rt = r["timestamp"].to_numpy()
    open_t = r.loc[r["relay"] == 1, "timestamp"].to_numpy()

    def nearest(sorted_times: np.ndarray, t: np.ndarray) -> np.ndarray:
        if len(sorted_times) == 0:
            return np.full(len(t), np.timedelta64(10**12, "s"))
        i = np.searchsorted(sorted_times, t)
        left = sorted_times[np.clip(i - 1, 0, len(sorted_times) - 1)]
        right = sorted_times[np.clip(i, 0, len(sorted_times) - 1)]
        return np.minimum(np.abs(t - left), np.abs(right - t))

    flowing = f["flow_l"].to_numpy() > cfg.flowing_increment_l
    near_open = nearest(open_t, ft) <= guard
    logged = nearest(rt, ft) <= guard
    mask = flowing & ~near_open & logged
    sel = f.loc[mask, ["timestamp", "flow_l"]].reset_index(drop=True)
    columns = [
        "start", "end", "volume_l", "n_increments", "moisture_before",
        "moisture_peak", "moisture_rise", "responded", "minutes_to_response",
        "rain_mm", "start_hour_utc", "start_hour_local",
    ]
    if sel.empty:
        return pd.DataFrame(columns=columns)
    new = sel["timestamp"].diff() > pd.Timedelta(minutes=cfg.merge_minutes)
    sel["event"] = new.cumsum()
    ev = sel.groupby("event").agg(
        end=("timestamp", "last"),
        first=("timestamp", "first"),
        volume_l=("flow_l", "sum"),
        n_increments=("flow_l", "size"),
    ).reset_index(drop=True)
    # An increment covers the interval ending at its timestamp.
    ev["start"] = ev["first"] - pd.Timedelta(minutes=5)
    ev = ev[ev["volume_l"] >= cfg.min_event_volume_l].reset_index(drop=True)
    window = pd.Timedelta(hours=cfg.response_window_h)
    step = estimate_quantisation_step(record.moisture["soil_moisture"])
    opens = record.relay.loc[
        record.relay["relay"].diff() == 1, "timestamp"
    ].to_numpy()
    nxt = np.searchsorted(opens, ev["end"].to_numpy(), side="right")
    next_open = pd.Series(
        [pd.Timestamp(opens[i]) if i < len(opens) else pd.Timestamp.max for i in nxt]
    )
    resp_end = pd.concat(
        [ev["end"] + window, next_open - pd.Timedelta(seconds=1)], axis=1,
    ).min(axis=1)
    before, _ = last_reading_before(record.moisture, ev["start"])
    peak = max_reading_between(record.moisture, ev["start"], resp_end)
    ev["volume_l"] = ev["volume_l"].round(1)
    ev["moisture_before"] = before
    ev["moisture_peak"] = peak
    ev["moisture_rise"] = np.round(peak - before, 2)
    threshold = cfg.response_steps * step
    ev["responded"] = ev["moisture_rise"] >= threshold - 1e-6
    ev["minutes_to_response"] = _time_to_response(
        record, ev["start"], resp_end, before, threshold,
    )
    ev["rain_mm"] = np.round(
        _rain_between(rain, ev["start"] - pd.Timedelta(hours=1), resp_end), 2,
    )
    ev["start_hour_utc"] = ev["start"].dt.hour
    ev["start_hour_local"] = (ev["start"] + pd.Timedelta(hours=LOCAL_UTC_OFFSET_HOURS)).dt.hour
    return ev[columns]


def hourly_qc(
    record: SensorRecord,
    episodes: pd.DataFrame,
    events: pd.DataFrame,
    config: Optional[QCConfig] = None,
) -> pd.DataFrame:
    """Give every UTC hour a QC state.

    States, in order of precedence: ``gap`` (no relay sample in the
    hour), the class of the commanded episode overlapping the hour most
    (``nominal`` / ``low_flow`` / ``no_flow``), ``uncommanded`` (an
    uncommanded delivery fell in the hour) and ``idle``.

    Returns
    -------
    pd.DataFrame
        Indexed by hour start: ``commanded`` (hourly maximum relay, the
        original label), ``flow_l``, ``uncommanded_l``, ``delivered``
        (``flow_l`` above :attr:`QCConfig.hourly_min_delivery_l`),
        ``state``, ``episode`` (overlapping episode id or -1).
    """
    cfg = config or QCConfig()
    start = record.start.floor("h")
    end = record.end.floor("h")
    hours = pd.date_range(start, end, freq="1h")
    r = record.relay.set_index("timestamp")["relay"]
    commanded = r.resample("1h").max().reindex(hours)
    n_relay = r.resample("1h").size().reindex(hours, fill_value=0)
    flow_h = (
        record.flow.set_index("timestamp")["flow_l"].resample("1h").sum()
        .reindex(hours, fill_value=0.0)
    )
    unc = pd.Series(0.0, index=hours)
    for _, e in events.iterrows():
        f = record.flow
        inside = (f["timestamp"] > e["start"]) & (f["timestamp"] <= e["end"])
        add = f.loc[inside].set_index("timestamp")["flow_l"].resample("1h").sum()
        unc = unc.add(add.reindex(hours, fill_value=0.0), fill_value=0.0)

    best_episode = np.full(len(hours), -1)
    best_overlap = np.zeros(len(hours))
    h0 = hours.to_numpy()
    h1 = (hours + pd.Timedelta(hours=1)).to_numpy()
    for _, e in episodes.iterrows():
        a = e["open_time"].to_datetime64()
        b = e["close_time"].to_datetime64()
        lo = np.searchsorted(h1, a, side="right")
        hi = np.searchsorted(h0, b, side="left")
        for k in range(lo, hi):
            ov = (min(h1[k], b) - max(h0[k], a)) / np.timedelta64(1, "m")
            if ov > best_overlap[k]:
                best_overlap[k] = ov
                best_episode[k] = int(e["episode"])
    cls = episodes.set_index("episode")["qc_class"]
    state = np.where(best_episode >= 0, cls.reindex(best_episode).to_numpy(), QC_IDLE).astype(object)
    state[(state == QC_IDLE) & (unc.to_numpy() >= cfg.hourly_min_delivery_l)] = QC_UNCOMMANDED
    state[(n_relay.to_numpy() == 0)] = QC_GAP
    out = pd.DataFrame({
        "commanded": commanded.to_numpy(),
        "flow_l": flow_h.round(1).to_numpy(),
        "uncommanded_l": unc.round(1).to_numpy(),
        "delivered": (flow_h.to_numpy() >= cfg.hourly_min_delivery_l),
        "state": state,
        "episode": best_episode,
    }, index=hours)
    out.index.name = "hour"
    return out


def summarise_qc(
    episodes: pd.DataFrame, events: pd.DataFrame, hourly: pd.DataFrame,
    config: Optional[QCConfig] = None,
) -> Dict[str, object]:
    """Headline numbers of the audit, for ``label_qc_summary.json``."""
    cfg = config or QCConfig()
    commanded_hours = hourly[hourly["commanded"] == 1]
    by_state = commanded_hours["state"].value_counts().to_dict()
    total_l = float(hourly["flow_l"].sum())
    unc_l = float(events["volume_l"].sum()) if len(events) else 0.0
    ep = episodes
    dry = ep[ep["qc_class"] == QC_NO_FLOW]
    return {
        "config": asdict(cfg),
        "episodes": {
            "n": int(len(ep)),
            "by_class": ep["qc_class"].value_counts().to_dict(),
            "hours_by_class": ep.groupby("qc_class")["duration_h"].sum().round(2).to_dict(),
            "litres_by_class": ep.groupby("qc_class")["delivered_l"].sum().round(1).to_dict(),
            "no_flow_but_moisture_rose": dry[dry["responded"]]["wetting_source"].value_counts().to_dict(),
            "spanning_a_logging_gap": int(ep["spans_gap"].sum()),
        },
        "commanded_hours": {
            "n": int(len(commanded_hours)),
            "by_state": {k: int(v) for k, v in by_state.items()},
            "share_no_flow": round(by_state.get(QC_NO_FLOW, 0) / max(len(commanded_hours), 1), 4),
            "share_without_delivery": round(
                float((~commanded_hours["delivered"]).mean()) if len(commanded_hours) else 0.0, 4),
        },
        "uncommanded": {
            "n_events": int(len(events)),
            "litres": round(unc_l, 1),
            "share_of_metered_water": round(unc_l / total_l, 4) if total_l else 0.0,
            "n_with_moisture_response": int(events["responded"].sum()) if len(events) else 0,
            "start_hour_local_counts": (
                events["start_hour_local"].value_counts().sort_index().to_dict()
                if len(events) else {}
            ),
        },
        "metered_litres_total": round(total_l, 1),
        "hours": {
            "n": int(len(hourly)),
            "by_state": {k: int(v) for k, v in hourly["state"].value_counts().items()},
        },
    }
