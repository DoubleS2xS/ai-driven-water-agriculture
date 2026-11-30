"""Tests for src.evaluation — the shared decision layer and statistics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import (
    PlattMap,
    best_f1_threshold,
    bootstrap_metrics,
    calibrate_and_threshold,
    paired_difference,
    pooled_metrics,
    reliability_table,
)


def _sample(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    good = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, n), 0, 1)
    poor = np.clip(0.2 + 0.1 * y + rng.normal(0, 0.15, n), 0, 1)
    return y, good, poor


class TestPlatt:
    def test_monotone_and_bounded(self) -> None:
        y, good, _ = _sample()
        p = PlattMap().fit(good, y).predict(np.linspace(-1, 2, 50))
        assert np.all(np.diff(p) >= 0) and p.min() >= 0 and p.max() <= 1

    def test_single_class_falls_back_to_prevalence(self) -> None:
        p = PlattMap().fit(np.arange(5.0), np.zeros(5)).predict(np.arange(3.0))
        assert np.all(p == 0.0)


class TestThreshold:
    def test_maximises_f1(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.4, 0.35, 0.8])
        assert best_f1_threshold(y, p) == pytest.approx(0.35)

    def test_no_positive_means_never_alarm(self) -> None:
        assert best_f1_threshold(np.zeros(4, int), np.array([0.2, 0.9, 0.5, 0.1])) > 1.0

    def test_calibrate_reports_inner_sizes(self) -> None:
        y, good, _ = _sample()
        platt, thr, info = calibrate_and_threshold(good, y)
        assert info["inner_n"] == len(y) and info["inner_positives"] == y.sum()
        assert 0 < thr < 1


class TestStatistics:
    def test_pooled_metrics_counts(self) -> None:
        y = np.array([0, 1, 1, 0])
        m = pooled_metrics(y, [0.1, 0.9, 0.4, 0.6], [False, True, False, True], hours=24)
        assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
        assert m["false_alarms_per_day"] == pytest.approx(1.0)
        assert m["prevalence"] == 0.5

    def test_bootstrap_interval_brackets_the_estimate(self) -> None:
        y, good, _ = _sample()
        m = pooled_metrics(y, good, good > 0.5)
        ci = bootstrap_metrics(y, good, good > 0.5, n_bootstrap=300)
        lo, hi = ci["pr_auc"]
        assert lo <= m["pr_auc"] <= hi

    def test_paired_difference_signs(self) -> None:
        y, good, poor = _sample()
        d = paired_difference(y, good, poor, metric="pr_auc", n_bootstrap=300)
        assert d["diff"] > 0 and d["ci_low"] > 0 and d["p_value"] < 0.05
        b = paired_difference(y, good, poor, metric="brier", n_bootstrap=300)
        assert b["diff"] < 0
        with pytest.raises(ValueError):
            paired_difference(y, good, poor, metric="accuracy")

    def test_reliability_bins_cover_every_row(self) -> None:
        y, good, _ = _sample()
        t = reliability_table(y, good, n_bins=5)
        assert t["n"].sum() == len(y)
