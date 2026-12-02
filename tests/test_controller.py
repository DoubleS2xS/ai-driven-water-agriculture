"""Tests for src.controller — the identified hysteresis law."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.controller import (
    HysteresisLaw,
    classify_departures,
    emulate,
    fidelity,
    fit_setpoints,
    match_transitions,
    setpoint_brackets,
    transition_readings,
)
from src.sensor_record import relay_episodes
from tests.synthetic import simulate


class TestLaw:
    def test_rejects_inverted_set_points(self) -> None:
        with pytest.raises(ValueError):
            HysteresisLaw(low=77.0, high=70.0)

    def test_hysteresis_keeps_state_inside_the_band(self) -> None:
        law = HysteresisLaw(low=70.61, high=77.14)
        assert law.step(0, 73.0) == 0 and law.step(1, 73.0) == 1
        assert law.step(0, 70.61) == 1
        assert law.step(1, 77.14) == 0
        assert law.step(1, np.nan) == 1

    def test_simulate_with_resync(self) -> None:
        law = HysteresisLaw(low=70.0, high=76.0)
        readings = np.array([72.0, 69.0, 73.0, 73.0, 80.0])
        resync = np.array([False, False, False, True, False])
        out = law.simulate(readings, 0, resync=resync, resync_states=np.array([0, 0, 0, 0, 0]))
        assert list(out) == [0, 1, 1, 0, 0]


@pytest.fixture(scope="module")
def clean_record():
    return simulate(days=8)


class TestIdentification:
    def test_recovers_the_set_points(self, clean_record) -> None:
        tr = transition_readings(clean_record, relay_episodes(clean_record.relay))
        levels = clean_record.moisture["soil_moisture"].to_numpy()
        law = fit_setpoints(tr, levels)
        assert law.low == pytest.approx(70.61)
        # Closures fire on the first reading at or above U = 77.14, which
        # overshoots by up to one 20-minute rise (4 × 0.75 points); the
        # brackets still give the first logged level at or above U.
        assert law.high == pytest.approx(77.17)
        b = setpoint_brackets(tr, levels)
        assert b["low"].interval[0] <= 70.61 < b["low"].interval[1]
        assert b["high"].interval[0] < 77.14 <= b["high"].interval[1]
        assert b["high"].consistent == b["high"].n

    def test_brackets_ignore_overshoot_and_off_law_switches(self) -> None:
        # Closures logged well above U after fast rises, two of them at
        # the first level above it, and one closure into a dry line.
        closes = [(75.92, 79.18), (73.88, 76.33), (71.84, 80.82), (75.51, 76.33),
                  (74.29, 78.37), (69.80, 70.20)]
        opens = [(71.02, 70.61), (71.02, 70.61), (71.02, 70.61), (71.43, 71.02)]
        tr = pd.DataFrame(
            [{"kind": "close", "previous_reading": p, "reading": r} for p, r in closes]
            + [{"kind": "open", "previous_reading": p, "reading": r} for p, r in opens]
        )
        b = setpoint_brackets(tr)
        assert b["high"].level == pytest.approx(76.33)
        assert b["high"].interval == pytest.approx((75.92, 76.33))
        assert (b["high"].consistent, b["high"].n) == (5, 6)
        assert b["low"].level == pytest.approx(70.61)
        assert b["low"].interval == pytest.approx((70.61, 71.02))
        # The median closure reading would have overstated U by over two steps.
        assert tr.loc[tr["kind"] == "close", "reading"].median() > 76.33 + 2 * 0.41

    def test_needs_both_kinds_of_switch(self) -> None:
        tr = pd.DataFrame([{"kind": "open", "previous_reading": 71.02, "reading": 70.61}])
        with pytest.raises(ValueError):
            fit_setpoints(tr)

    def test_emulation_reproduces_its_own_law(self, clean_record) -> None:
        tr = transition_readings(clean_record, relay_episodes(clean_record.relay))
        f = fidelity(emulate(clean_record, HysteresisLaw(70.61, 77.14)))
        assert f["state_agreement"] > 0.99
        for kind in ("open", "close"):
            assert f[kind]["recall"] == 1.0 and f[kind]["precision"] == 1.0
        assert len(tr) > 0

    def test_operator_closure_is_early(self) -> None:
        # Opens into a dry line at 16:40; an operator closes it at 20:00.
        rec = simulate(days=4, dry_faults=[("2022-08-02 12:00", "2022-08-03 06:00")],
                       hold_closed=[("2022-08-02 20:00", "2022-08-03 06:00")])
        tr = transition_readings(rec, relay_episodes(rec.relay))
        lab = classify_departures(tr, HysteresisLaw(70.61, 77.14), step=0.41)
        early = lab[(lab["kind"] == "close") & (lab["departure"] == "early")]
        assert len(early) == 1
        assert early["time"].iloc[0] == pd.Timestamp("2022-08-02 20:00")
        # Held closed below L, the valve reopens only when the hold ends:
        # the law would have reopened at the first reading, so it is late.
        opens = lab[lab["kind"] == "open"].set_index("time")["departure"]
        assert opens.loc[pd.Timestamp("2022-08-03 06:00")] == "late"
        assert (opens.drop(pd.Timestamp("2022-08-03 06:00")) == "on_law").all()


class TestMatching:
    def test_greedy_one_to_one(self) -> None:
        a = np.array(["2022-08-01T00:00", "2022-08-01T05:00"], dtype="datetime64[ns]")
        s = np.array(["2022-08-01T00:10", "2022-08-01T09:00"], dtype="datetime64[ns]")
        m = match_transitions(a, s, pd.Timedelta(minutes=30))
        assert m["matched"] == 1
        assert m["recall"] == 0.5 and m["precision"] == 0.5
        assert m["median_abs_error_min"] == pytest.approx(10.0)
