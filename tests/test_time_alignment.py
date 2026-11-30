"""Tests for src.time_alignment — the clock checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.time_alignment import lag_contrast_bootstrap, lag_scan

DATA = Path("Smart irrigation control system data with soil moisture, flow meter and electrovalve relay")


def _pair(offset_h: int, n: int = 24 * 40, seed: int = 0):
    """A driver on UTC and a response recorded on a clock UTC + offset."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-07-12", periods=n, freq="1h")
    driver = pd.Series(rng.normal(size=n), index=idx)
    # An event at UTC t is recorded at t + offset.
    response = pd.Series(driver.to_numpy(), index=idx + pd.Timedelta(hours=offset_h))
    response = response + rng.normal(scale=1.0, size=n)
    return response, driver


class TestLagScan:
    @pytest.mark.parametrize("offset", [0, -4, 3])
    def test_peak_falls_at_the_clock_offset(self, offset) -> None:
        response, driver = _pair(offset)
        scan = lag_scan(response, driver, range(-8, 9))
        assert int(scan.loc[scan["r"].idxmax(), "lag_h"]) == offset

    def test_mask_restricts_the_hours(self) -> None:
        response, driver = _pair(0)
        mask = pd.Series(False, index=response.index)
        mask.iloc[:100] = True
        scan = lag_scan(response, driver, [0], mask)
        assert scan["n"].iloc[0] == 100

    def test_contrast_interval_excludes_zero_when_the_signal_is_clear(self) -> None:
        response, driver = _pair(0)
        mask = pd.Series(True, index=response.index)
        c = lag_contrast_bootstrap(response, driver, mask, 0, -4, n_bootstrap=300)
        assert c["diff"] > 0.4 and c["ci_low"] > 0


@pytest.mark.skipif(not DATA.exists(), reason="Mendeley record not present")
def test_real_record_runs_on_utc() -> None:
    from src.data_loader import load_weather_utc
    from src.sensor_record import load_sensor_record
    from src.time_alignment import AlignmentConfig, assess_clock

    a = assess_clock(load_sensor_record(), load_weather_utc(), AlignmentConfig(n_bootstrap=200))
    assert a["verdict"] == "utc"
    assert a["temperature"]["contrast_utc_vs_local"]["ci_low"] > 0
