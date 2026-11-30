"""Does the sensor clock run on UTC?  Two checks against the weather.

The dataset record says the Mendeley timestamps are UTC.  The original
pipeline treated them as Paraguayan local time (UTC−4) and added four
hours, and its only safeguard — the diurnal peak of NASA irradiance —
could not notice, because NASA POWER is requested in UTC whatever the
sensor clock does.  A check that can arbitrate has to use the *sensor*
series and a signal that ties it to the weather.  The record offers two:

**Rain.**  Moisture rises when rain falls.  Outside the hours shaped by
metered water, hourly moisture increments should correlate with NASA
precipitation in the *same* hour (or the next, while water infiltrates),
not four hours apart.

**Temperature.**  Capacitive probes read a little higher as the soil
warms.  In quiet hours — no water, no command — the increments of the
hourly reading track the hourly change in air temperature.

Both checks scan a lag *k* and correlate the sensor response at recorded
time τ with the weather at UTC time τ − *k*.  If the recorded clock is
UTC + *o* (the convention of ``mendeley_utc_offset_hours``), the peak
falls at *k* = *o*, plus any physical delay.  The two hypotheses on the
table predict *k* = 0 (UTC, as the dataset record states) and *k* = −4
(local time, as the original pipeline assumed).

The scans must run on the record **as recorded** (offset 0), which is
what :func:`src.sensor_record.load_sensor_record` returns under the
default configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from src.sensor_record import SensorRecord
from src.statistics import _moving_block_indices

#: Hypotheses compared: recorded clock = UTC + offset (hours).
DATASET_OFFSET_H: int = 0
ORIGINAL_PIPELINE_OFFSET_H: int = -4


@dataclass(frozen=True)
class AlignmentConfig:
    """Settings of the two clock checks.

    Attributes
    ----------
    max_lag_h : int
        Lags scanned on each side of zero.
    metered_l : float
        Hourly metered volume above which an hour counts as watered.
    rain_exclusion_h : int
        Hours after a watered hour excluded from the rain scan (the
        moisture response to irrigation lasts about this long).
    quiet_before_h, quiet_after_h : int
        For the temperature scan, an hour is quiet when no water flowed
        and no command was open from *quiet_before_h* hours before it to
        *quiet_after_h* hours after it.
    n_bootstrap : int
        Moving-block bootstrap replicates for the lag contrast.
    block_hours : int
        Block length of that bootstrap.
    seed : int
        Seed of the bootstrap generator.
    """

    max_lag_h: int = 8
    metered_l: float = 20.0
    rain_exclusion_h: int = 2
    quiet_before_h: int = 8
    quiet_after_h: int = 1
    n_bootstrap: int = 2000
    block_hours: int = 24
    seed: int = 0


# ======================================================================
# Hourly views of the record
# ======================================================================

def hourly_moisture_increment(record: SensorRecord) -> pd.Series:
    """Change of the hourly mean reading from one hour to the next."""
    m = record.moisture.set_index("timestamp")["soil_moisture"]
    hourly = m.resample("1h").mean()
    return hourly.diff()


def hourly_metered_litres(record: SensorRecord, index: pd.DatetimeIndex) -> pd.Series:
    """Metered litres per hour on *index* (0 where nothing was logged)."""
    f = record.flow.set_index("timestamp")["flow_l"].resample("1h").sum()
    return f.reindex(index, fill_value=0.0)


def hourly_commanded(record: SensorRecord, index: pd.DatetimeIndex) -> pd.Series:
    """Hourly maximum of the relay command on *index* (1 where unknown)."""
    r = record.relay.set_index("timestamp")["relay"].resample("1h").max()
    # An hour without relay samples is treated as possibly commanded, so
    # it can never count as quiet.
    return r.reindex(index).fillna(1.0)


# ======================================================================
# Lag scan
# ======================================================================

def lag_scan(
    response: pd.Series,
    driver: pd.Series,
    lags: Iterable[int],
    mask: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Correlate ``response(τ)`` with ``driver(τ − k)`` for each lag *k*.

    Parameters
    ----------
    response : pd.Series
        Hourly series on the sensor clock.
    driver : pd.Series
        Hourly series on UTC.
    lags : iterable of int
        Lags *k* in hours.
    mask : pd.Series of bool, optional
        Hours of *response* to use (aligned to its index).

    Returns
    -------
    pd.DataFrame
        ``lag_h``, ``r`` (Pearson) and ``n`` (pairs used).
    """
    y = response.to_numpy(dtype=float)
    use = np.ones(len(y), dtype=bool) if mask is None else mask.reindex(
        response.index, fill_value=False).to_numpy(dtype=bool)
    rows = []
    for k in lags:
        x = driver.reindex(response.index - pd.Timedelta(hours=int(k))).to_numpy(dtype=float)
        ok = use & np.isfinite(x) & np.isfinite(y)
        r = float("nan")
        if ok.sum() > 2 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            r = float(np.corrcoef(y[ok], x[ok])[0, 1])
        rows.append({"lag_h": int(k), "r": r, "n": int(ok.sum())})
    return pd.DataFrame(rows)


def lag_contrast_bootstrap(
    response: pd.Series,
    driver: pd.Series,
    mask: pd.Series,
    lag_a: int,
    lag_b: int,
    *,
    n_bootstrap: int = 2000,
    block_hours: int = 24,
    seed: int = 0,
) -> Dict[str, float]:
    """Moving-block bootstrap of ``r(lag_a) − r(lag_b)``.

    Hours are resampled in contiguous blocks, keeping each hour's
    response paired with the driver at both lags, so the two
    correlations are compared on the same resampled hours.

    Returns
    -------
    dict
        ``r_a``, ``r_b``, ``diff``, ``ci_low``, ``ci_high`` (95 %),
        ``share_diff_le_0`` (bootstrap share of replicates in which
        *lag_b* correlates at least as well as *lag_a*), ``n_valid``.
    """
    idx = response.index
    y = response.to_numpy(dtype=float)
    xa = driver.reindex(idx - pd.Timedelta(hours=int(lag_a))).to_numpy(dtype=float)
    xb = driver.reindex(idx - pd.Timedelta(hours=int(lag_b))).to_numpy(dtype=float)
    use = mask.reindex(idx, fill_value=False).to_numpy(dtype=bool)
    ok = use & np.isfinite(y) & np.isfinite(xa) & np.isfinite(xb)
    y, xa, xb = y[ok], xa[ok], xb[ok]

    def corr(u: np.ndarray, v: np.ndarray) -> float:
        if np.std(u) == 0 or np.std(v) == 0:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    r_a, r_b = corr(y, xa), corr(y, xb)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        i = _moving_block_indices(len(y), block_hours, rng)
        d = corr(y[i], xa[i]) - corr(y[i], xb[i])
        if np.isfinite(d):
            diffs.append(d)
    diffs_arr = np.asarray(diffs)
    lo, hi = (np.quantile(diffs_arr, [0.025, 0.975]) if len(diffs_arr)
              else (float("nan"), float("nan")))
    return {
        "lag_a": int(lag_a), "lag_b": int(lag_b),
        "r_a": r_a, "r_b": r_b, "diff": r_a - r_b,
        "ci_low": float(lo), "ci_high": float(hi),
        "share_diff_le_0": float(np.mean(diffs_arr <= 0)) if len(diffs_arr) else float("nan"),
        "n_hours": int(ok.sum()), "n_valid": int(len(diffs_arr)),
    }


# ======================================================================
# The two checks
# ======================================================================

def rain_scan_inputs(
    record: SensorRecord, config: Optional[AlignmentConfig] = None,
) -> tuple[pd.Series, pd.Series]:
    """Moisture increments and the hours usable for the rain scan."""
    cfg = config or AlignmentConfig()
    dm = hourly_moisture_increment(record)
    watered = hourly_metered_litres(record, dm.index) >= cfg.metered_l
    # Exclude the watered hour and the hours its response occupies.
    recent = watered.astype(int).rolling(cfg.rain_exclusion_h + 1, min_periods=1).max()
    return dm, recent == 0


def temperature_scan_inputs(
    record: SensorRecord, config: Optional[AlignmentConfig] = None,
) -> tuple[pd.Series, pd.Series]:
    """Moisture increments and the quiet hours used for the temperature scan."""
    cfg = config or AlignmentConfig()
    dm = hourly_moisture_increment(record)
    flow = hourly_metered_litres(record, dm.index)
    cmd = hourly_commanded(record, dm.index)
    wet = ((flow > 2.0) | (cmd > 0)).astype(int)
    window = cfg.quiet_before_h + cfg.quiet_after_h + 1
    # Any wetting from quiet_before_h before to quiet_after_h after.
    near = wet.rolling(window, min_periods=1).max().shift(-cfg.quiet_after_h)
    return dm, near.fillna(1) == 0


def assess_clock(
    record: SensorRecord,
    weather: pd.DataFrame,
    config: Optional[AlignmentConfig] = None,
) -> Dict[str, object]:
    """Run both checks and contrast the two offset hypotheses.

    Parameters
    ----------
    record : SensorRecord
        The record as recorded (offset 0).
    weather : pd.DataFrame
        UTC-indexed hourly weather with ``precipitation`` and
        ``air_temp`` (see :func:`src.data_loader.load_weather_utc`).

    Returns
    -------
    dict
        ``rain`` and ``temperature`` blocks with the full scan, the lag
        of the peak, and the bootstrap contrast between the dataset's
        offset (0) and the original pipeline's (−4); plus ``verdict``.
    """
    cfg = config or AlignmentConfig()
    lags = range(-cfg.max_lag_h, cfg.max_lag_h + 1)
    out: Dict[str, object] = {"config": asdict(cfg)}

    checks = {
        "rain": (rain_scan_inputs(record, cfg), weather["precipitation"]),
        "temperature": (temperature_scan_inputs(record, cfg), weather["air_temp"].diff()),
    }
    peaks = {}
    for name, ((dm, mask), driver) in checks.items():
        scan = lag_scan(dm, driver, lags, mask)
        best = scan.loc[scan["r"].idxmax()]
        contrast = lag_contrast_bootstrap(
            dm, driver, mask, DATASET_OFFSET_H, ORIGINAL_PIPELINE_OFFSET_H,
            n_bootstrap=cfg.n_bootstrap, block_hours=cfg.block_hours, seed=cfg.seed,
        )
        peaks[name] = int(best["lag_h"])
        out[name] = {
            "scan": scan.round(4).to_dict(orient="records"),
            "peak_lag_h": int(best["lag_h"]),
            "peak_r": round(float(best["r"]), 4),
            "contrast_utc_vs_local": {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in contrast.items()},
        }

    def supports_utc(p: int) -> bool:
        # A physical delay of up to one hour is allowed on the UTC side.
        return DATASET_OFFSET_H <= p <= DATASET_OFFSET_H + 1

    out["verdict"] = (
        "utc" if all(supports_utc(p) for p in peaks.values())
        else "local" if all(p == ORIGINAL_PIPELINE_OFFSET_H for p in peaks.values())
        else "inconclusive"
    )
    return out


def scans_frame(assessment: Dict[str, object]) -> pd.DataFrame:
    """Both scans as one long table, for ``time_alignment_scan.csv``."""
    rows = []
    for name in ("rain", "temperature"):
        for row in assessment[name]["scan"]:
            rows.append({"check": name, **row})
    return pd.DataFrame(rows)
