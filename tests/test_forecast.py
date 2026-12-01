"""Tests for src.forecast — the onset-forecast benchmark.

The contract that matters most is the information set: everything at
decision time τ must be computable from data stamped at or before τ.
It is tested the way the original pipeline's contract was: cut the
record at τ₀ and require every feature up to τ₀ to stay put.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecast import (
    FEATURE_SETS,
    ForecastConfig,
    ModelSpec,
    build_forecast_frame,
    eligible,
    null_control,
    reference_score,
    run_benchmark,
    shift_labels,
    summarise_null,
    switch_times,
    weekly_folds,
)
from src.evaluation import pooled_metrics
from src.sensor_record import SensorRecord
from tests.synthetic import hourly_weather, simulate

FEATURES = sorted(set(FEATURE_SETS["MCW"]))


@pytest.fixture(scope="module")
def record():
    return simulate(start="2022-08-01", days=16,
                    manual=[("2022-08-06 14:00", "2022-08-06 14:30")],
                    gaps=[("2022-08-09 03:00", "2022-08-09 05:00")])


@pytest.fixture(scope="module")
def weather():
    return hourly_weather(start="2022-07-30", days=20, rain={"2022-08-05 10:00": 2.0})


def _cut(record: SensorRecord, t0: pd.Timestamp) -> SensorRecord:
    keep = lambda df: df[df["timestamp"] <= t0].reset_index(drop=True)  # noqa: E731
    return SensorRecord(keep(record.moisture), keep(record.relay), keep(record.flow), record.gaps)


class TestInformationSet:
    @pytest.mark.parametrize("t0", ["2022-08-07 13:00", "2022-08-10 02:00"])
    def test_features_do_not_move_when_the_future_is_removed(self, record, weather, t0) -> None:
        t0 = pd.Timestamp(t0)
        full = build_forecast_frame(record, weather)
        cut = build_forecast_frame(_cut(record, t0), weather[weather.index < t0])
        common = cut.index[cut.index <= t0]
        a = full.loc[common, FEATURES + ["state"]]
        b = cut.loc[common, FEATURES + ["state"]]
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)

    def test_weather_comes_from_completed_hours(self, record, weather) -> None:
        f = build_forecast_frame(record, weather)
        tau = pd.Timestamp("2022-08-05 11:00")
        assert f.loc[tau, "rain_3h"] == pytest.approx(2.0)
        assert f.loc[pd.Timestamp("2022-08-05 10:00"), "rain_3h"] == pytest.approx(0.0)


class TestLabels:
    def test_label_marks_an_opening_inside_the_window(self, record, weather) -> None:
        f = build_forecast_frame(record, weather)
        opens = pd.to_datetime(switch_times(record)["open"])
        for H in (1, 3, 6):
            known = f[f[f"y_{H}h"].notna()]
            for tau, y in known[f"y_{H}h"].items():
                hit = ((opens > tau) & (opens <= tau + pd.Timedelta(hours=H))).any()
                assert bool(y) == bool(hit)

    def test_unobserved_windows_are_unknown(self, record, weather) -> None:
        # Nothing is logged from 03:00 to 05:00 on 9 August, and no
        # opening is seen: windows reaching into the gap have no label.
        f = build_forecast_frame(record, weather)
        at = lambda t: f.loc[pd.Timestamp(t)]  # noqa: E731
        assert at("2022-08-08 23:00")["y_3h"] == 0.0
        assert np.isnan(at("2022-08-09 01:00")["y_3h"])
        assert np.isnan(at("2022-08-09 04:00")["state"])
        assert at("2022-08-09 05:00")["y_3h"] == 0.0

    def test_eligible_rows_have_the_valve_closed(self, record, weather) -> None:
        f = build_forecast_frame(record, weather)
        m = eligible(f, 3)
        assert (f.loc[m, "state"] == 0).all()
        assert f.loc[m, "y_3h"].notna().all()


class TestReferences:
    def test_margin_score_rises_as_the_reading_nears_the_set_point(self) -> None:
        X = pd.DataFrame({"margin": [3.0, 1.0, 0.0], "m_slope3h": [0.0, 0.0, 0.0]})
        s = reference_score(ModelSpec("controller_margin", "controller_margin"), X, 3)
        assert s[0] < s[1] < s[2]

    def test_extrapolation_uses_the_slope(self) -> None:
        X = pd.DataFrame({"margin": [1.0, 1.0], "m_slope3h": [0.0, -0.5]})
        s = reference_score(ModelSpec("x", "controller_extrapolation"), X, 3)
        assert s[1] > s[0]


class TestBenchmark:
    def test_embargo_and_out_of_fold_predictions(self, record, weather) -> None:
        cfg = ForecastConfig(horizons=(3,), first_test="2022-08-09", fold_days=4,
                             n_bootstrap=50, n_jobs=1)
        frame = build_forecast_frame(record, weather, cfg)
        specs = [ModelSpec("controller_margin", "controller_margin"),
                 ModelSpec("logistic_M", "logistic", "M")]
        preds, fits = run_benchmark(frame, specs, cfg)
        folds = weekly_folds(frame, cfg)
        data = frame[eligible(frame, 3, cfg)]
        for _, fit in fits.iterrows():
            start = folds.set_index("fold").loc[fit["fold"], "test_start"]
            expected = int((data.index + pd.Timedelta(hours=3) <= start).sum())
            assert fit["n_train"] == expected
        # Every eligible test hour is predicted once per model.
        for _, g in preds.groupby("model"):
            assert g["tau"].is_unique
            assert (g["tau"] >= folds["test_start"].min()).all()
        assert preds["p"].between(0, 1).all()


class TestNullControl:
    CFG = ForecastConfig(horizons=(3,), first_test="2022-08-09", fold_days=4,
                         n_bootstrap=0, n_jobs=1)

    def test_shift_moves_labels_and_nothing_else(self, record, weather) -> None:
        frame = build_forecast_frame(record, weather, self.CFG)
        shifted = shift_labels(frame, 0.5, self.CFG)
        m = eligible(frame, 3, self.CFG)
        a = frame.loc[m, "y_3h"].to_numpy()
        b = shifted.loc[m, "y_3h"].to_numpy()
        assert a.sum() == b.sum(), "prevalence is kept"
        assert np.array_equal(np.roll(a, int(round(0.5 * len(a)))), b)
        assert not np.array_equal(a, b)
        assert shifted.loc[~m, "y_3h"].equals(frame.loc[~m, "y_3h"])
        rest = [c for c in frame.columns if not c.startswith("y_")]
        assert shifted[rest].equals(frame[rest]), "features are untouched"

    def test_shifted_labels_remove_the_skill_of_the_law(self, record, weather) -> None:
        # The simulated field follows the law exactly, so the law has real
        # skill; on shifted labels it must fall well below it, every time.
        frame = build_forecast_frame(record, weather, self.CFG)
        specs = [ModelSpec("climatology", "climatology"),
                 ModelSpec("controller_margin", "controller_margin")]
        preds, _ = run_benchmark(frame, specs, self.CFG)
        g = preds[preds["model"] == "controller_margin"]
        real = pooled_metrics(g["y"], g["p"], g["alarm"])["pr_auc"]
        null = null_control(frame, n_replicates=4, specs=specs, config=self.CFG)
        assert set(null["replicate"]) == {0, 1, 2, 3}
        assert null["fraction"].between(0.1, 0.9).all()
        law = null[null["model"] == "controller_margin"]
        assert (law["pr_auc"] < real).all()
        assert (law["pr_auc"] - law["prevalence"]).median() < 0.5 * (real - g["y"].mean())

    def test_null_control_is_seeded(self, record, weather) -> None:
        frame = build_forecast_frame(record, weather, self.CFG)
        specs = [ModelSpec("controller_margin", "controller_margin")]
        a = null_control(frame, n_replicates=2, specs=specs, config=self.CFG)
        b = null_control(frame, n_replicates=2, specs=specs, config=self.CFG)
        pd.testing.assert_frame_equal(a, b)

    def test_summary_permutation_p_value(self) -> None:
        null = pd.DataFrame({"replicate": [0, 1, 2], "model": "m", "horizon": 1,
                             "pr_auc": [0.10, 0.20, 0.30], "prevalence": [0.05, 0.05, 0.05]})
        scores = pd.DataFrame({"subset": ["all"], "model": ["m"], "horizon": [1],
                               "pr_auc": [0.25], "prevalence": [0.05]})
        row = summarise_null(null, scores).iloc[0]
        assert row["p_value"] == pytest.approx(2 / 4)
        assert row["null_median"] == pytest.approx(0.20)
        assert row["excess"] == pytest.approx(0.20)
        assert row["null_excess_median"] == pytest.approx(0.15)
        assert row["p_value_excess"] == pytest.approx(2 / 4)

    def test_excess_p_value_ignores_a_prevalence_shift(self) -> None:
        # Shifted labels can make the scored hours rarer than the real ones;
        # compared on raw PR-AUC a no-skill model would then look skilful.
        null = pd.DataFrame({"replicate": [0, 1, 2], "model": "m", "horizon": 1,
                             "pr_auc": [0.040, 0.041, 0.042], "prevalence": [0.040, 0.040, 0.040]})
        scores = pd.DataFrame({"subset": ["all"], "model": ["m"], "horizon": [1],
                               "pr_auc": [0.055], "prevalence": [0.055]})
        row = summarise_null(null, scores).iloc[0]
        assert row["p_value"] == pytest.approx(1 / 4)
        assert row["p_value_excess"] == pytest.approx(4 / 4)
        assert row["null_excess_max"] == pytest.approx(0.002)
