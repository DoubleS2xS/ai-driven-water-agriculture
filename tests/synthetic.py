"""A small simulator of the field: a hysteresis controller, a quantised
probe, a flow meter, and the departures the study looks for.

Tests of the new modules run on records whose truth is known by
construction: which episodes were dry, when water arrived without a
command, where the log is silent.  The simulator runs on the relay's
5-minute clock; the probe reports every 20 minutes on the sensor's
0.41-point grid, and the controller acts on each report.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.sensor_record import SensorRecord, build_sensor_record

Window = Tuple[str, str]

GRID_BASE = 70.61
STEP = 0.41


def quantise(value: float) -> float:
    """Reading on the probe's grid (…, 70.20, 70.61, 71.02, …)."""
    return round(GRID_BASE + STEP * round((value - GRID_BASE) / STEP), 2)


def _inside(ts: pd.Timestamp, windows: Iterable[Tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    return any(a <= ts < b for a, b in windows)


def simulate(
    start: str = "2022-08-01",
    days: float = 6,
    low: float = 70.61,
    high: float = 77.14,
    initial: float = 74.0,
    dry_per_h: float = 0.3,
    wet_per_5min: float = 0.75,
    litres_per_5min: float = 75.0,
    dry_faults: Iterable[Window] = (),
    low_flow: Iterable[Window] = (),
    manual: Iterable[Window] = (),
    hold_closed: Iterable[Window] = (),
    gaps: Iterable[Window] = (),
) -> SensorRecord:
    """Simulate the controlled bed and return its record.

    Parameters
    ----------
    dry_faults : windows
        Supply off: the valve can be commanded open but no water flows.
    low_flow : windows
        Supply degraded to a sixth of nominal.
    manual : windows
        Water delivered with the valve commanded closed.
    hold_closed : windows
        The relay is held closed whatever the law says (an operator
        stepping in); the law resumes at the end of the window.
    gaps : windows
        Nothing is logged by any series.
    """
    def ts_windows(ws):
        return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ws]

    dry_w, low_w, man_w, gap_w, hold_w = map(
        ts_windows, (dry_faults, low_flow, manual, gaps, hold_closed))
    times = pd.date_range(start, periods=int(days * 288), freq="5min")
    state, m, cum = 0, float(initial), 0.0
    rows_m, rows_r, rows_f = [], [], []
    for k, ts in enumerate(times):
        held = _inside(ts, hold_w)
        if held:
            state = 0
        supply = 0.0 if _inside(ts, dry_w) else (1 / 6 if _inside(ts, low_w) else 1.0)
        delivered = litres_per_5min * supply if state == 1 else 0.0
        if _inside(ts, man_w):
            delivered += litres_per_5min
        cum += delivered
        m += wet_per_5min * delivered / litres_per_5min - dry_per_h / 12.0
        logged = not _inside(ts, gap_w)
        if k % 4 == 0:
            reading = quantise(m)
            if logged:
                rows_m.append((ts, reading))
            if held:
                pass
            elif reading <= low + 1e-9:
                state = 1
            elif reading >= high - 1e-9:
                state = 0
        if logged:
            rows_r.append((ts, state))
            rows_f.append((ts, cum))
    moisture = pd.DataFrame(rows_m, columns=["timestamp", "soil_moisture"])
    relay = pd.DataFrame(rows_r, columns=["timestamp", "relay"])
    flow = pd.DataFrame(rows_f, columns=["timestamp", "flow_l_cumulative"])
    return build_sensor_record(moisture, relay, flow)


def hourly_weather(
    start: str = "2022-07-30", days: float = 10, rain: Optional[dict] = None,
) -> pd.DataFrame:
    """UTC-indexed hourly weather with a plain diurnal cycle."""
    idx = pd.date_range(start, periods=int(days * 24), freq="1h")
    h = idx.hour.to_numpy()
    solar = np.clip(900 * np.cos(2 * np.pi * (h - 16) / 24), 0, None)
    w = pd.DataFrame({
        "air_temp": 18 + 8 * np.cos(2 * np.pi * (h - 18) / 24),
        "humidity": 70 - 20 * np.cos(2 * np.pi * (h - 18) / 24),
        "wind_speed": np.full(len(idx), 3.0),
        "solar_radiation": solar,
        "precipitation": np.zeros(len(idx)),
    }, index=idx)
    w.index.name = "timestamp"
    for t, mm in (rain or {}).items():
        w.loc[pd.Timestamp(t), "precipitation"] = mm
    return w
