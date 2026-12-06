"""Tests for the statistics stage of src.study: Holm families and detector intervals.

The stage only reads artefacts, so its output can be checked twice: on a
small constructed table whose answer is known, and against the files of
the finished study, which must not drift from the inputs they were made from.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import REFERENCE
from src.statistics import holm_adjust, wilson_interval
from src.study import _sha256, detection_intervals, holm_table

STUDY = Path("data/outputs/study")


def _paired() -> pd.DataFrame:
    rows = []
    models = ["logistic_M", "lightgbm_M", "xgboost_M", "climatology",
              "controller_extrapolation", "lightgbm_CW"]
    p_by_model = {"logistic_M": 0.0, "lightgbm_M": 0.02, "xgboost_M": 0.4,
                  "climatology": 0.0, "controller_extrapolation": 0.0, "lightgbm_CW": 0.0}
    for H in (1, 3):
        for m in models:
            for metric in ("pr_auc", "brier"):
                rows.append({"horizon": H, "family": "vs_reference", "model_a": m,
                             "model_b": REFERENCE, "n": 100, "metric": metric, "diff": -0.1,
                             "ci_low": -0.2, "ci_high": 0.0, "p_value": p_by_model[m],
                             "n_valid": 2000})
        for metric in ("pr_auc", "brier"):
            rows.append({"horizon": H, "family": "feature_set", "model_a": "logistic_MC",
                         "model_b": "logistic_M", "n": 100, "metric": metric, "diff": 0.01,
                         "ci_low": -0.1, "ci_high": 0.1, "p_value": 0.5, "n_valid": 2000})
    return pd.DataFrame(rows)


class TestHolmTable:
    def test_families_hold_only_learned_models_against_the_law(self) -> None:
        table = holm_table(_paired())
        law = table[table["holm_family"] == "learned_vs_law"]
        assert set(law["model_a"]) == {"logistic_M", "lightgbm_M", "xgboost_M"}
        assert (law["model_b"] == REFERENCE).all()
        # Three learners at two leads, per metric.
        assert (law.groupby("metric").size() == 6).all()
        assert (law["family_size"] == 6).all()

    def test_zero_p_is_raised_to_the_bootstrap_resolution(self) -> None:
        table = holm_table(_paired())
        zero = table[(table["holm_family"] == "learned_vs_law") & (table["p_value"] == 0)]
        assert not zero.empty
        np.testing.assert_allclose(zero["p_bounded"], 2 / 2000)
        assert (table["p_holm"] > 0).all()

    def test_adjustment_is_holm_within_each_family_and_metric(self) -> None:
        table = holm_table(_paired())
        for (_, _), g in table.groupby(["holm_family", "metric"]):
            np.testing.assert_allclose(g["p_holm"], np.round(holm_adjust(g["p_bounded"]), 10))

    def test_feature_set_family_is_kept_apart(self) -> None:
        table = holm_table(_paired())
        fs = table[table["holm_family"] == "feature_set"]
        assert set(fs["model_a"]) == {"logistic_MC"}
        assert (fs["family_size"] == 2).all()


class TestInputHash:
    def test_line_ends_do_not_change_the_hash(self, tmp_path) -> None:
        lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
        lf.write_bytes(b"a,b\n1,2\n")
        crlf.write_bytes(b"a,b\r\n1,2\r\n")
        assert _sha256(lf) == _sha256(crlf)


class TestDetectionIntervals:
    SUMMARY = {
        "watchdog": {"n_faults": 18, "n_faults_open_longer_than_wait": 15, "detected": 12,
                     "n_nominal": 41, "false_alarms": 4},
        "wetting": {"n_uncommanded_events": 35, "n_with_moisture_response": 24,
                    "detected_all": 22, "detected_responding": 22},
    }

    def test_every_rate_gets_its_wilson_interval(self) -> None:
        out = detection_intervals(self.SUMMARY)
        cases = {
            "watchdog_faults_detected": (12, 18),
            "watchdog_eligible_faults_detected": (12, 15),
            "watchdog_alarms_on_nominal": (4, 41),
            "wetting_detected_of_responding": (22, 24),
            "wetting_detected_of_all": (22, 35),
        }
        for key, (k, n) in cases.items():
            entry = out[key]
            assert (entry["successes"], entry["n"]) == (k, n)
            assert entry["share"] == pytest.approx(k / n)
            assert (entry["ci_low"], entry["ci_high"]) == pytest.approx(wilson_interval(k, n))


@pytest.mark.skipif(not (STUDY / "study_statistics.json").exists(),
                    reason="the study has not been run")
class TestArtefacts:
    @pytest.fixture(scope="class")
    def stats(self) -> dict:
        return json.loads((STUDY / "study_statistics.json").read_text(encoding="utf-8"))

    def test_inputs_are_the_files_now_on_disk(self, stats) -> None:
        for name, digest in stats["inputs"].items():
            content = (STUDY / name).read_bytes().replace(b"\r\n", b"\n")
            assert hashlib.sha256(content).hexdigest() == digest, name

    def test_holm_table_reproduces_from_the_paired_contrasts(self) -> None:
        expected = holm_table(pd.read_csv(STUDY / "forecast_paired.csv"))
        written = pd.read_csv(STUDY / "forecast_paired_holm.csv")
        assert list(written.columns) == list(expected.columns)
        assert len(written) == len(expected) == 108
        np.testing.assert_allclose(written["p_holm"], expected["p_holm"], atol=1e-6)

    def test_intervals_reproduce_from_the_departure_summary(self, stats) -> None:
        summary = json.loads((STUDY / "departure_summary.json").read_text(encoding="utf-8"))
        expected = detection_intervals(summary)
        for key, entry in expected.items():
            if isinstance(entry, dict):
                assert stats["detection_intervals"][key] == pytest.approx(entry), key

    def test_results_come_from_a_clean_tree(self, stats) -> None:
        assert stats["git"]["dirty"] is False
