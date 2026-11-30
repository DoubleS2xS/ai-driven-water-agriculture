"""One decision layer and one set of statistics for every model.

The original protocol (v1) compared a moisture rule whose cut point was
tuned for training F1 against learned models scored at a fixed 0.5, and
summarised five non-exchangeable folds with Student-*t* intervals.  This
module replaces both halves:

**Decision layer** (:func:`calibrate_and_threshold`).  Every model —
the controller reference included — produces a score; inside the
training window, a time-ordered inner split yields out-of-sample scores,
a Platt map is fitted on them, and the alarm threshold is the one that
maximises F1 on the calibrated inner scores.  Class weighting, where a
learner has it, is chosen on the same inner scores by log-loss.  The
test block never informs any of these choices.

**Statistics** (:func:`pooled_metrics`, :func:`bootstrap_metrics`,
:func:`paired_difference`).  Out-of-fold predictions are pooled in time
order and scored once; intervals and paired tests come from a
moving-block bootstrap over the pooled hours, with day-long blocks so
that the dependence between neighbouring hours is resampled with them.
Per-fold scores are reported beside the pooled ones with each fold's
prevalence, never averaged into the headline.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.statistics import _moving_block_indices

EPS: float = 1e-6


# ======================================================================
# Calibration and thresholds
# ======================================================================

class PlattMap:
    """Monotone logistic map from a raw score to a probability.

    Fitted with a weak ridge so that a perfectly separating inner sample
    — a few positives, all ranked first — still yields a finite slope.
    A sample with a single class falls back to the constant prevalence.
    """

    def __init__(self) -> None:
        self.model: Optional[LogisticRegression] = None
        self.constant: Optional[float] = None

    def fit(self, score: np.ndarray, y: np.ndarray) -> "PlattMap":
        score = np.asarray(score, dtype=float)
        y = np.asarray(y, dtype=int)
        ok = np.isfinite(score)
        score, y = score[ok], y[ok]
        if len(y) == 0:
            self.constant = 0.0
            return self
        if y.min() == y.max():
            self.constant = float(y.mean())
            return self
        self.model = LogisticRegression(C=100.0, max_iter=1000)
        self.model.fit(score.reshape(-1, 1), y)
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, dtype=float)
        if self.constant is not None:
            return np.full(len(score), self.constant)
        filled = np.where(np.isfinite(score), score, np.nanmin(score) if np.isfinite(score).any() else 0.0)
        return self.model.predict_proba(filled.reshape(-1, 1))[:, 1]


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds of probabilities clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Probability threshold that maximises F1 on (*y*, *p*).

    Ties go to the higher threshold (fewer alarms).  With no positive in
    *y* the threshold is set above every probability, so the model never
    alarms rather than alarming at random.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.sum() == 0 or len(y) == 0:
        return 1.0 + EPS
    candidates = np.unique(p)
    best_t, best_f1 = 1.0 + EPS, -1.0
    for t in candidates[::-1]:
        alarm = p >= t
        tp = int((alarm & (y == 1)).sum())
        fp = int((alarm & (y == 0)).sum())
        fn = int((~alarm & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1 + 1e-12:
            best_t, best_f1 = float(t), f1
    return best_t


def calibrate_and_threshold(
    inner_score: np.ndarray, inner_y: np.ndarray,
) -> tuple[PlattMap, float, Dict[str, float]]:
    """Fit the Platt map and the F1 threshold on inner out-of-sample scores.

    Returns
    -------
    platt, threshold, info
        *info* carries ``inner_n``, ``inner_positives`` and the inner
        ``inner_log_loss`` of the calibrated scores.
    """
    platt = PlattMap().fit(inner_score, inner_y)
    p = platt.predict(inner_score)
    thr = best_f1_threshold(inner_y, p)
    info = {
        "inner_n": int(len(inner_y)),
        "inner_positives": int(np.sum(inner_y)),
        "inner_log_loss": (
            float(log_loss(inner_y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))
            if len(inner_y) else float("nan")
        ),
    }
    return platt, thr, info


# ======================================================================
# Pooled metrics
# ======================================================================

def _safe(fn: Callable[[], float]) -> float:
    try:
        return float(fn())
    except ValueError:
        return float("nan")


def pooled_metrics(
    y: Sequence[int], p: Sequence[float], alarm: Sequence[bool], hours: Optional[float] = None,
) -> Dict[str, float]:
    """Threshold-free and thresholded scores of one pooled prediction set.

    Parameters
    ----------
    y, p, alarm : array-like
        Labels, calibrated probabilities, alarms at the tuned threshold.
    hours : float, optional
        Hours of decision time covered, for ``false_alarms_per_day``.
    """
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    a = np.asarray(alarm, dtype=bool)
    both = 0 < y.sum() < len(y)
    tp = int((a & (y == 1)).sum())
    fp = int((a & (y == 0)).sum())
    fn = int((~a & (y == 1)).sum())
    out = {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "pr_auc": _safe(lambda: average_precision_score(y, p)) if both else float("nan"),
        "roc_auc": _safe(lambda: roc_auc_score(y, p)) if both else float("nan"),
        "brier": float(brier_score_loss(y, p)) if len(y) else float("nan"),
        "log_loss": _safe(lambda: log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
        "tp": tp, "fp": fp, "fn": fn,
    }
    if hours:
        out["false_alarms_per_day"] = fp / (hours / 24.0)
    return out


#: Metrics resampled by the bootstrap; all are cheap on ~10³ rows.
BOOTSTRAP_METRICS: tuple[str, ...] = ("pr_auc", "roc_auc", "brier", "f1", "recall", "precision")


def _metric_vector(y: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
    both = 0 < y.sum() < len(y)
    tp = float((a & (y == 1)).sum())
    fp = float((a & (y == 0)).sum())
    fn = float((~a & (y == 1)).sum())
    return np.array([
        average_precision_score(y, p) if both else np.nan,
        roc_auc_score(y, p) if both else np.nan,
        np.mean((p - y) ** 2),
        2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
        tp / (tp + fn) if (tp + fn) else np.nan,
        tp / (tp + fp) if (tp + fp) else np.nan,
    ])


def bootstrap_metrics(
    y: Sequence[int], p: Sequence[float], alarm: Sequence[bool],
    *, n_bootstrap: int = 2000, block_hours: int = 24, seed: int = 0,
) -> Dict[str, tuple[float, float]]:
    """95 % moving-block bootstrap intervals of :data:`BOOTSTRAP_METRICS`.

    The rows must be in time order, one per decision hour, so that a
    block of *block_hours* consecutive rows is (close to) a day.
    """
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    a = np.asarray(alarm, dtype=bool)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_bootstrap, len(BOOTSTRAP_METRICS)))
    for b in range(n_bootstrap):
        i = _moving_block_indices(len(y), block_hours, rng)
        draws[b] = _metric_vector(y[i], p[i], a[i])
    out = {}
    for k, name in enumerate(BOOTSTRAP_METRICS):
        col = draws[:, k]
        col = col[np.isfinite(col)]
        out[name] = (
            (float(np.quantile(col, 0.025)), float(np.quantile(col, 0.975)))
            if len(col) else (float("nan"), float("nan"))
        )
    return out


def paired_difference(
    y: Sequence[int], p_a: Sequence[float], p_b: Sequence[float],
    *, metric: str = "pr_auc", n_bootstrap: int = 2000, block_hours: int = 24, seed: int = 0,
) -> Dict[str, float]:
    """Paired moving-block bootstrap of ``metric(a) − metric(b)``.

    Both models are scored on the same resampled hours.  The p-value is
    the two-sided bootstrap share on the far side of zero.

    Parameters
    ----------
    metric : {"pr_auc", "roc_auc", "brier"}
        For ``brier`` a negative difference favours *a*.
    """
    scorers = {
        "pr_auc": average_precision_score,
        "roc_auc": roc_auc_score,
        "brier": lambda yy, pp: float(np.mean((pp - yy) ** 2)),
    }
    if metric not in scorers:
        raise ValueError(f"Unknown metric {metric!r}.")
    score = scorers[metric]
    y = np.asarray(y, dtype=int)
    p_a = np.clip(np.asarray(p_a, dtype=float), 0.0, 1.0)
    p_b = np.clip(np.asarray(p_b, dtype=float), 0.0, 1.0)
    observed = float(score(y, p_a) - score(y, p_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        i = _moving_block_indices(len(y), block_hours, rng)
        yy = y[i]
        if metric != "brier" and not (0 < yy.sum() < len(yy)):
            continue
        diffs.append(score(yy, p_a[i]) - score(yy, p_b[i]))
    d = np.asarray(diffs)
    p_value = float(np.clip(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 0, 1)) if len(d) else float("nan")
    return {
        "metric": metric,
        "diff": observed,
        "ci_low": float(np.quantile(d, 0.025)) if len(d) else float("nan"),
        "ci_high": float(np.quantile(d, 0.975)) if len(d) else float("nan"),
        "p_value": p_value,
        "n_valid": int(len(d)),
    }


def reliability_table(y: Sequence[int], p: Sequence[float], n_bins: int = 10) -> pd.DataFrame:
    """Observed frequency against mean predicted probability, by bin.

    Bins are quantiles of *p* (so each holds about the same number of
    hours), merged where the probabilities tie.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return pd.DataFrame({"bin": [0], "p_mean": [p.mean()], "observed": [y.mean()], "n": [len(y)]})
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": b, "p": p, "y": y})
    out = df.groupby("bin").agg(p_mean=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return out.reset_index()
