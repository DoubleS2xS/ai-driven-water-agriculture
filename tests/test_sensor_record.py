"""Tests for src.sensor_record — the native-resolution record."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.sensor_record import (
    build_sensor_record,
    counter_at,
    estimate_quantisation_step,
    find_logging_gaps,
    last_reading_before,
    max_reading_between,
    relay_episodes,
)
from tests.synthetic import simulate


def _relay(states, start="2022-08-01", freq="5min", drop=()):
    ts = pd.date_range(start, periods=len(states), freq=freq)
    df = pd.DataFrame({"timestamp": ts, "relay": states})
    return df.drop(index=list(drop)).reset_index(drop=True)


class TestLoggingGaps:
    def test_finds_only_long_intervals(self) -> None:
        ts = pd.Series(pd.to_datetime([
            "2022-08-01 00:00", "2022-08-01 00:05", "2022-08-01 01:05", "2022-08-01 01:10",
        ]))
        gaps = find_logging_gaps(ts, pd.Timedelta(minutes=15))
        assert len(gaps) == 1
        assert gaps.iloc[0]["start"] == pd.Timestamp("2022-08-01 00:05")
        assert gaps.iloc[0]["hours"] == pytest.approx(1.0)


class TestRelayEpisodes:
    def test_open_and_close_times(self) -> None:
        eps = relay_episodes(_relay([0, 0, 1, 1, 1, 0, 0]))
        assert len(eps) == 1
        e = eps.iloc[0]
        assert e["open_time"] == pd.Timestamp("2022-08-01 00:10")
        assert e["close_time"] == pd.Timestamp("2022-08-01 00:25")
        assert e["duration_h"] == pytest.approx(0.25)
        assert not e["censored"] and not e["spans_gap"]

    def test_censoring_at_both_ends(self) -> None:
        eps = relay_episodes(_relay([1, 1, 0, 0, 1, 1]))
        assert list(eps["censored"]) == [True, True]

    def test_gap_inside_an_episode_is_flagged(self) -> None:
        r = _relay([0, 1, 1, 1, 1, 1, 0], drop=[3, 4])  # 15 min silent, then 5
        eps = relay_episodes(r, max_interval=pd.Timedelta(minutes=10))
        assert bool(eps.iloc[0]["spans_gap"])
        assert eps.iloc[0]["gap_hours"] == pytest.approx(15 / 60)


class TestQueries:
    def setup_method(self) -> None:
        self.m = pd.DataFrame({
            "timestamp": pd.to_datetime(["2022-08-01 00:00", "2022-08-01 00:20", "2022-08-01 00:40"]),
            "soil_moisture": [71.02, 70.61, 75.0],
        })

    def test_last_reading_exclusive_and_inclusive(self) -> None:
        t = ["2022-08-01 00:20"]
        v, age = last_reading_before(self.m, t)
        assert v[0] == 71.02 and age[0] == pytest.approx(20)
        v, age = last_reading_before(self.m, t, inclusive=True)
        assert v[0] == 70.61 and age[0] == 0

    def test_no_earlier_reading_is_nan(self) -> None:
        v, age = last_reading_before(self.m, ["2022-07-31 23:00"])
        assert np.isnan(v[0]) and np.isnan(age[0])

    def test_max_between_is_closed_window(self) -> None:
        out = max_reading_between(self.m, ["2022-08-01 00:00"], ["2022-08-01 00:20"])
        assert out[0] == 71.02
        out = max_reading_between(self.m, ["2022-08-01 01:00"], ["2022-08-01 02:00"])
        assert np.isnan(out[0])

    def test_counter_interpolates(self) -> None:
        f = pd.DataFrame({"timestamp": pd.to_datetime(["2022-08-01 00:00", "2022-08-01 01:00"]),
                          "flow_l_cumulative": [100.0, 160.0]})
        assert counter_at(f, ["2022-08-01 00:30"])[0] == pytest.approx(130.0)

    def test_quantisation_step(self) -> None:
        s = pd.Series([70.20, 70.61, 71.02, 71.43, 70.61, 72.65])
        assert estimate_quantisation_step(s) == pytest.approx(0.41)


class TestBuild:
    def test_rejects_non_binary_relay(self) -> None:
        r = _relay([0, 2, 0])
        with pytest.raises(ValueError, match="0 or 1"):
            build_sensor_record(pd.DataFrame({"timestamp": r["timestamp"], "soil_moisture": 70.0}),
                                r, pd.DataFrame({"timestamp": r["timestamp"], "flow_l_cumulative": 0.0}))

    def test_rejects_decreasing_counter(self) -> None:
        r = _relay([0, 0, 0])
        f = pd.DataFrame({"timestamp": r["timestamp"], "flow_l_cumulative": [5.0, 4.0, 6.0]})
        with pytest.raises(ValueError, match="decreases"):
            build_sensor_record(pd.DataFrame({"timestamp": r["timestamp"], "soil_moisture": 70.0}), r, f)

    def test_flow_increment_and_gaps(self) -> None:
        rec = simulate(days=1, gaps=[("2022-08-01 06:00", "2022-08-01 07:00")])
        assert rec.flow["flow_l"].iloc[0] == 0.0
        assert (rec.flow["flow_l"] >= 0).all()
        assert len(rec.gaps) == 1
        assert rec.gaps.iloc[0]["hours"] == pytest.approx(65 / 60)
