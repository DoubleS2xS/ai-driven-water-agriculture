"""Tests for src.departure — the probe-only fault and wetting detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.departure import (
    DepartureConfig,
    causal_waits,
    match_wetting,
    summarise_watchdog,
    summarise_wetting,
    time_below_setpoint,
    watchdog,
    wetting_alarms,
)
from src.label_qc import classify_episodes, uncommanded_flow_events
from tests.synthetic import simulate


@pytest.fixture(scope="module")
def record():
    # Day 2: the line runs dry at noon; the valve opens into it at 16:40
    # and an operator closes it at 20:00.  Day 3: water by hand at 18:00.
    return simulate(days=6,
                    dry_faults=[("2022-08-02 12:00", "2022-08-03 06:00")],
                    hold_closed=[("2022-08-02 20:00", "2022-08-03 06:00")],
                    manual=[("2022-08-04 14:00", "2022-08-04 14:40")])


class TestWatchdog:
    def test_alarms_on_the_dry_episode_only(self, record) -> None:
        eps = classify_episodes(record)
        wd = watchdog(record, eps, 60.0)
        dry = wd[wd["qc_class"] == "no_flow"]
        assert len(dry) == 1 and bool(dry["alarm"].iloc[0])
        assert dry["alarm_time"].iloc[0] == dry["open_time"].iloc[0] + pd.Timedelta(minutes=60)
        assert dry["avoidable_h"].iloc[0] == pytest.approx(dry["duration_h"].iloc[0] - 1.0)
        assert not wd.loc[wd["qc_class"] == "nominal", "alarm"].any()

    def test_short_episode_cannot_be_alarmed(self, record) -> None:
        eps = classify_episodes(record)
        wd = watchdog(record, eps, 10_000.0)
        assert not wd["eligible"].any() and not wd["alarm"].any()
        s = summarise_watchdog(wd)
        assert s["detected"] == 0 and s["n_faults"] == 1

    def test_wait_is_learned_only_from_the_past(self, record) -> None:
        eps = classify_episodes(record)
        cfg = DepartureConfig(min_history=2, wait_factor=2.0, default_wait_min=99.0)
        w = causal_waits(eps, cfg)
        ok = eps[eps["responded"] & eps["minutes_to_response"].notna()]
        for k, t_open in enumerate(eps["open_time"]):
            past = ok.loc[ok["close_time"] < t_open, "minutes_to_response"]
            expected = 2.0 * float(np.median(past)) if len(past) >= 2 else 99.0
            assert w[k] == pytest.approx(expected)
        assert w[0] == 99.0 and (w != 99.0).any()

    def test_time_below_set_point(self, record) -> None:
        eps = classify_episodes(record)
        t = time_below_setpoint(record, eps, 70.61)
        dry_id = int(eps.loc[eps["qc_class"] == "no_flow", "episode"].iloc[0])
        hours = t.set_index("episode").loc[dry_id, "hours_at_or_below_low"]
        duration = eps.set_index("episode").loc[dry_id, "duration_h"]
        assert hours == pytest.approx(duration)


class TestWettingDetector:
    def test_detects_the_manual_delivery_and_nothing_else(self, record) -> None:
        alarms, hits = wetting_alarms(record)
        assert len(alarms) == 1
        ev = uncommanded_flow_events(record)
        ev_s, al_s = match_wetting(alarms, hits, ev)
        assert bool(ev_s["detected"].iloc[0])
        assert 0 <= ev_s["minutes_to_alarm"].iloc[0] <= 60
        assert list(al_s["explanation"]) == ["metered"]
        s = summarise_wetting(ev_s, al_s, days=6)
        assert s["recall_responding"] == 1.0 and s["unexplained_alarms_per_day"] == 0.0

    def test_rain_attribution(self, record) -> None:
        rain = pd.Series(3.0, index=pd.date_range("2022-08-04 12:00", periods=3, freq="1h"))
        alarms, _ = wetting_alarms(record, rain)
        assert list(alarms["attributed"]) == ["rain"]

    def test_clean_record_raises_no_alarm(self) -> None:
        alarms, hits = wetting_alarms(simulate(days=5))
        assert alarms.empty and hits.empty
