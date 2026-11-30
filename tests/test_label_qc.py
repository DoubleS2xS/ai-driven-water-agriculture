"""Tests for src.label_qc — the flow-meter audit of the labels.

Synthetic records check that each departure lands in its class; the
real record checks the module's promise that no threshold sits near an
observed episode, so moving one within its gap changes nothing.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.label_qc import (
    QC_LOW_FLOW,
    QC_NO_FLOW,
    QC_NOMINAL,
    QCConfig,
    classify_episodes,
    hourly_qc,
    summarise_qc,
    uncommanded_flow_events,
)
from tests.synthetic import simulate

DATA = Path("Smart irrigation control system data with soil moisture, flow meter and electrovalve relay")


@pytest.fixture(scope="module")
def faulty_record():
    return simulate(
        days=6,
        dry_faults=[("2022-08-02 12:00", "2022-08-03 02:00")],
        hold_closed=[("2022-08-02 23:00", "2022-08-03 02:00")],
        low_flow=[("2022-08-05 00:00", "2022-08-06 00:00")],
        manual=[("2022-08-03 18:00", "2022-08-03 18:40")],
    )


class TestSyntheticClasses:
    def test_each_departure_gets_its_class(self, faulty_record) -> None:
        eps = classify_episodes(faulty_record)
        by_open = eps.set_index("open_time")["qc_class"]
        assert by_open.iloc[0] == QC_NOMINAL
        # The dry episode: opened during the outage, closed by hand.
        dry = eps[(eps["open_time"] >= "2022-08-02 12:00") & (eps["open_time"] < "2022-08-02 23:00")]
        assert list(dry["qc_class"]) == [QC_NO_FLOW]
        assert dry["delivered_l"].iloc[0] == 0.0
        assert not dry["responded"].iloc[0]
        slow = eps[(eps["open_time"] >= "2022-08-05 00:00") & (eps["open_time"] < "2022-08-06 00:00")]
        assert (slow["qc_class"] == QC_LOW_FLOW).all() and len(slow) >= 1

    def test_manual_delivery_is_an_uncommanded_event(self, faulty_record) -> None:
        ev = uncommanded_flow_events(faulty_record)
        assert len(ev) == 1
        e = ev.iloc[0]
        assert e["volume_l"] == pytest.approx(8 * 75.0)
        assert bool(e["responded"])
        assert e["start_hour_local"] == (e["start_hour_utc"] - 4) % 24

    def test_hourly_states(self, faulty_record) -> None:
        eps = classify_episodes(faulty_record)
        ev = uncommanded_flow_events(faulty_record)
        h = hourly_qc(faulty_record, eps, ev)
        assert h.loc["2022-08-02 18:00", "state"] == QC_NO_FLOW
        assert h.loc["2022-08-03 18:00", "state"] == "uncommanded"
        assert h.loc["2022-08-03 18:00", "commanded"] == 0
        s = summarise_qc(eps, ev, h)
        assert s["uncommanded"]["n_events"] == 1
        assert 0 < s["uncommanded"]["share_of_metered_water"] < 1

    def test_rain_explains_an_unmetered_rise(self) -> None:
        # Valve opens at 10:40 into a dry line; water arrives anyway at
        # 11:00, and an operator closes the valve at 12:00.
        rec = simulate(days=1, dry_faults=[("2022-08-01 00:00", "2022-08-02 00:00")],
                       manual=[("2022-08-01 11:00", "2022-08-01 11:30")],
                       hold_closed=[("2022-08-01 12:00", "2022-08-02 00:00")])
        # Hide the manual delivery from the meter: this is what rain looks like.
        flow = rec.flow.copy()
        flow["flow_l_cumulative"] = 0.0
        flow["flow_l"] = 0.0
        from src.sensor_record import SensorRecord
        hidden = SensorRecord(rec.moisture, rec.relay, flow, rec.gaps)
        rain = pd.Series(4.0, index=pd.date_range("2022-08-01 10:00", periods=2, freq="1h"))
        eps = classify_episodes(hidden, rain=rain)
        wet = eps[eps["responded"] & (eps["qc_class"] == QC_NO_FLOW)]
        assert len(wet) == 1 and wet["wetting_source"].iloc[0] == "rain"
        eps_no_rain = classify_episodes(hidden)
        assert eps_no_rain.loc[wet.index, "wetting_source"].iloc[0] == "unmetered"


@pytest.mark.skipif(not DATA.exists(), reason="Mendeley record not present")
class TestRealRecord:
    @pytest.fixture(scope="class")
    def record(self):
        from src.sensor_record import load_sensor_record
        return load_sensor_record()

    def test_headline_counts(self, record) -> None:
        eps = classify_episodes(record)
        counts = eps["qc_class"].value_counts().to_dict()
        assert counts == {QC_NOMINAL: 41, QC_NO_FLOW: 10, QC_LOW_FLOW: 8}
        assert len(uncommanded_flow_events(record)) == 35

    @pytest.mark.parametrize("field,values", [
        ("no_flow_rate_l_per_h", (15.0, 30.0, 60.0)),
        ("nominal_rate_l_per_h", (300.0, 350.0, 420.0)),
    ])
    def test_thresholds_sit_in_gaps(self, record, field, values) -> None:
        classes = [
            tuple(classify_episodes(record, replace(QCConfig(), **{field: v}))["qc_class"])
            for v in values
        ]
        assert len(set(classes)) == 1, f"moving {field} within its gap changed a class"
