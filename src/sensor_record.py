"""The sensor record at its native resolution, in UTC.

The original pipeline resampled the three Mendeley series to one hourly
grid before anything else: hourly *mean* moisture, hourly *maximum*
relay state, hourly *differenced* flow.  That throws away exactly the
information an audit needs — when the valve opened to the minute, how
much water followed, which reading the controller acted on.  This module
keeps each series on its own clock:

* ``moisture`` — capacitive soil-moisture reading, about every 20 min,
  quantised in steps of about 0.41 percentage points;
* ``relay`` — the state *commanded* to the electrovalve relay, about
  every 5 min (1 = open);
* ``flow`` — the cumulative flow-meter counter, about every 5 min, with
  the per-sample increment derived from it.

Timestamps are UTC as recorded (the dataset record says so; see
:mod:`src.time_alignment` for the cross-checks).  Logging gaps are made
explicit rather than interpolated across: the longest, 4–7 September
2022, removes 63 hours from all three series at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import DataLoaderConfig
from src.data_loader import load_mendeley_csv, localize_mendeley_to_utc

#: A 5-minute series is treated as interrupted when consecutive samples
#: are further apart than this.
RELAY_MAX_INTERVAL = pd.Timedelta(minutes=15)

#: A 20-minute moisture series is treated as interrupted beyond this.
MOISTURE_MAX_INTERVAL = pd.Timedelta(minutes=60)


@dataclass(frozen=True)
class SensorRecord:
    """The three Mendeley series, sorted, in UTC.

    Attributes
    ----------
    moisture : pd.DataFrame
        ``timestamp``, ``soil_moisture`` (%).
    relay : pd.DataFrame
        ``timestamp``, ``relay`` (commanded state, 0 or 1).
    flow : pd.DataFrame
        ``timestamp``, ``flow_l_cumulative`` (L), ``flow_l`` (L since the
        previous sample; 0 for the first).
    gaps : pd.DataFrame
        ``start``, ``end``, ``hours`` — intervals in which the relay log
        is silent for longer than :data:`RELAY_MAX_INTERVAL`.
    """

    moisture: pd.DataFrame
    relay: pd.DataFrame
    flow: pd.DataFrame
    gaps: pd.DataFrame

    @property
    def start(self) -> pd.Timestamp:
        return min(
            self.moisture["timestamp"].iloc[0],
            self.relay["timestamp"].iloc[0],
            self.flow["timestamp"].iloc[0],
        )

    @property
    def end(self) -> pd.Timestamp:
        return max(
            self.moisture["timestamp"].iloc[-1],
            self.relay["timestamp"].iloc[-1],
            self.flow["timestamp"].iloc[-1],
        )


# ======================================================================
# Loading
# ======================================================================

def _find_files(directory: Path) -> dict[str, Path]:
    files = sorted(directory.glob("*.txt")) + sorted(directory.glob("*.csv"))
    found: dict[str, Path] = {}
    for f in files:
        stem = f.stem.lower()
        for key in ("moisture", "valve", "flow"):
            if key in stem:
                found[key] = f
    missing = {"moisture", "valve", "flow"} - set(found)
    if missing:
        raise FileNotFoundError(
            f"Could not find the {sorted(missing)} file(s) in {directory}"
        )
    return found


def find_logging_gaps(
    timestamps: pd.Series, max_interval: pd.Timedelta,
) -> pd.DataFrame:
    """Return the intervals in which consecutive samples are too far apart.

    Parameters
    ----------
    timestamps : pd.Series
        Sorted sample times.
    max_interval : pd.Timedelta
        Largest spacing still considered continuous logging.

    Returns
    -------
    pd.DataFrame
        ``start`` (last sample before the gap), ``end`` (first sample
        after it) and ``hours``.
    """
    ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    step = ts.diff()
    idx = np.flatnonzero((step > max_interval).to_numpy())
    out = pd.DataFrame({
        "start": ts.iloc[idx - 1].to_numpy(),
        "end": ts.iloc[idx].to_numpy(),
    })
    out["hours"] = (out["end"] - out["start"]).dt.total_seconds() / 3600.0
    return out


def build_sensor_record(
    moisture: pd.DataFrame, relay: pd.DataFrame, flow: pd.DataFrame,
) -> SensorRecord:
    """Assemble a :class:`SensorRecord` from three already-UTC frames.

    Parameters
    ----------
    moisture : pd.DataFrame
        ``timestamp``, ``soil_moisture``.
    relay : pd.DataFrame
        ``timestamp`` and ``relay`` (or ``irrigation_event``).
    flow : pd.DataFrame
        ``timestamp``, ``flow_l_cumulative``.

    Raises
    ------
    ValueError
        If the relay holds values other than 0 and 1, or the flow
        counter ever decreases.
    """
    m = moisture[["timestamp", "soil_moisture"]].sort_values("timestamp")
    r = relay.rename(columns={"irrigation_event": "relay"})
    r = r[["timestamp", "relay"]].sort_values("timestamp")
    if not r["relay"].dropna().isin([0, 1]).all():
        raise ValueError("Relay values must be 0 or 1.")
    r["relay"] = r["relay"].astype(int)
    f = flow[["timestamp", "flow_l_cumulative"]].sort_values("timestamp").copy()
    inc = f["flow_l_cumulative"].diff()
    if (inc < -1e-9).any():
        raise ValueError(
            "The flow counter decreases; it is assumed cumulative and "
            "monotone."
        )
    f["flow_l"] = inc.fillna(0.0).clip(lower=0.0)
    gaps = find_logging_gaps(r["timestamp"], RELAY_MAX_INTERVAL)
    return SensorRecord(
        moisture=m.reset_index(drop=True),
        relay=r.reset_index(drop=True),
        flow=f.reset_index(drop=True),
        gaps=gaps,
    )


def load_sensor_record(
    config: Optional[DataLoaderConfig] = None,
) -> SensorRecord:
    """Load the three Mendeley files at native resolution, in UTC.

    Parameters
    ----------
    config : DataLoaderConfig, optional
        Supplies the data directory and the timestamp offset (0: the
        record is UTC).
    """
    cfg = config or DataLoaderConfig()
    files = _find_files(Path(cfg.mendeley_dir))
    offset = cfg.mendeley_utc_offset_hours
    moisture = localize_mendeley_to_utc(
        load_mendeley_csv(files["moisture"], target_value_name="soil_moisture"),
        offset,
    )
    relay = localize_mendeley_to_utc(
        load_mendeley_csv(files["valve"], target_value_name="relay"), offset,
    )
    flow = localize_mendeley_to_utc(
        load_mendeley_csv(files["flow"], target_value_name="flow_l_cumulative"),
        offset,
    )
    return build_sensor_record(moisture, relay, flow)


# ======================================================================
# Queries
# ======================================================================

def relay_episodes(
    relay: pd.DataFrame, max_interval: pd.Timedelta = RELAY_MAX_INTERVAL,
) -> pd.DataFrame:
    """Return every commanded-open episode of the relay.

    An episode opens at the first sample reading 1 after a sample reading
    0, and closes at the first later sample reading 0.  Episodes already
    open at the first sample, or still open at the last, are kept and
    flagged as censored.

    Parameters
    ----------
    relay : pd.DataFrame
        ``timestamp``, ``relay``.
    max_interval : pd.Timedelta
        Sample spacing beyond which the log counts as interrupted.

    Returns
    -------
    pd.DataFrame
        One row per episode: ``episode`` (0-based), ``open_time``,
        ``close_time``, ``duration_h``, ``spans_gap`` (the log was
        interrupted while the relay was open, so the true duration is
        unknown), ``censored`` (open at the start or end of the record),
        ``gap_hours`` (time lost to interruptions inside the episode).
    """
    r = relay.sort_values("timestamp").reset_index(drop=True)
    state = r["relay"].to_numpy()
    ts = pd.to_datetime(r["timestamp"]).to_numpy()
    change = np.diff(state)
    opens = list(np.flatnonzero(change == 1) + 1)
    closes = list(np.flatnonzero(change == -1) + 1)
    censored_start = bool(state[0] == 1)
    if censored_start:
        opens = [0] + opens
    rows = []
    for k, i in enumerate(opens):
        later = [j for j in closes if j > i]
        j = later[0] if later else None
        close_t = ts[j] if j is not None else ts[-1]
        seg = ts[i: (j if j is not None else len(ts)) + 1]
        spacing = np.diff(seg)
        long = spacing[spacing > np.timedelta64(max_interval)]
        rows.append({
            "episode": k,
            "open_time": pd.Timestamp(ts[i]),
            "close_time": pd.Timestamp(close_t),
            "spans_gap": bool(len(long)),
            "gap_hours": float(
                long.sum() / np.timedelta64(1, "h")) if len(long) else 0.0,
            "censored": bool((k == 0 and censored_start) or j is None),
        })
    out = pd.DataFrame(rows, columns=[
        "episode", "open_time", "close_time", "spans_gap", "gap_hours",
        "censored",
    ])
    out.insert(
        3, "duration_h",
        (out["close_time"] - out["open_time"]).dt.total_seconds() / 3600.0,
    )
    return out


def counter_at(flow: pd.DataFrame, times) -> np.ndarray:
    """Cumulative flow-meter reading interpolated at arbitrary times."""
    t = pd.to_datetime(pd.Series(times)).astype("int64").to_numpy()
    ft = pd.to_datetime(flow["timestamp"]).astype("int64").to_numpy()
    return np.interp(t, ft, flow["flow_l_cumulative"].to_numpy())


def last_reading_before(
    moisture: pd.DataFrame, times, *, inclusive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Latest moisture reading before each time, and its age in minutes.

    Parameters
    ----------
    moisture : pd.DataFrame
        ``timestamp``, ``soil_moisture``.
    times : array-like of datetime
        Query times.
    inclusive : bool
        Whether a reading exactly at the query time counts.

    Returns
    -------
    values, ages_min : np.ndarray
        NaN where no earlier reading exists.
    """
    mt = pd.to_datetime(moisture["timestamp"]).to_numpy()
    mv = moisture["soil_moisture"].to_numpy(dtype=float)
    q = pd.to_datetime(pd.Series(times)).to_numpy()
    side = "right" if inclusive else "left"
    idx = np.searchsorted(mt, q, side=side) - 1
    ok = idx >= 0
    values = np.full(len(q), np.nan)
    ages = np.full(len(q), np.nan)
    values[ok] = mv[idx[ok]]
    ages[ok] = (q[ok] - mt[idx[ok]]) / np.timedelta64(1, "m")
    return values, ages


def max_reading_between(moisture: pd.DataFrame, starts, ends) -> np.ndarray:
    """Highest moisture reading in each closed window ``[start, end]``."""
    mt = pd.to_datetime(moisture["timestamp"]).to_numpy()
    mv = moisture["soil_moisture"].to_numpy(dtype=float)
    s = pd.to_datetime(pd.Series(starts)).to_numpy()
    e = pd.to_datetime(pd.Series(ends)).to_numpy()
    lo = np.searchsorted(mt, s, side="left")
    hi = np.searchsorted(mt, e, side="right")
    out = np.full(len(s), np.nan)
    for k, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            out[k] = mv[a:b].max()
    return out


def estimate_quantisation_step(moisture: pd.Series) -> float:
    """Most common non-zero difference between distinct reading levels.

    The capacitive sensor reports a small set of levels (70.20, 70.61,
    71.02, …); the spacing between adjacent levels is the smallest change
    the record can show.
    """
    levels = np.unique(np.round(moisture.dropna().to_numpy(dtype=float), 2))
    steps = np.round(np.diff(levels), 2)
    steps = steps[steps > 0]
    if len(steps) == 0:
        return float("nan")
    vals, counts = np.unique(steps, return_counts=True)
    return float(vals[np.argmax(counts)])
