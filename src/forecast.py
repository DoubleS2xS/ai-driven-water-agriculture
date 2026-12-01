"""Will the controller open the valve within the next *H* hours?

The original protocol (v1) asked whether the valve would be open during
hour *t* from features of hour *t* − 1: a command issued in the first
minutes of hour *t* counted as "forecast" with almost no lead, and a
valve held open for days by a dry supply counted as dozens of correct
predictions.  This module asks the question the controller makes
well-posed:

    At decision time τ, with the valve closed, will the controller
    command an opening in (τ, τ + H]?

for H ∈ {1, 3, 6} h, issued every hour on the hour.  Everything used at
τ was observable at τ: moisture readings stamped at or before τ, relay
samples at or before τ, and weather for hours that ended by τ.  Rows
are dropped, not imputed, where the valve state at τ is unknown (relay
log interrupted), the last moisture reading is over an hour old, or the
relay log is interrupted inside the label window without an observed
opening.

Models
------
* ``climatology`` — the training prevalence: the no-skill reference.
* ``controller_margin`` — the identified law: the closer the latest
  reading is to the lower set point, the likelier an opening.  The set
  point is tracked causally, as the median trigger reading of the last
  seven openings before τ.
* ``controller_extrapolation`` — the law plus the current drying rate:
  the reading is projected *H* hours ahead along its 3-hour slope.
* ``logistic``, ``lightgbm``, ``xgboost`` — on three nested feature sets:
  ``M`` (moisture history and controller state), ``MC`` (+ time of day)
  and ``MCW`` (+ weather), and ``lightgbm_CW`` (time of day and weather
  only), a negative control that cannot see the soil.

Every model's score goes through the same decision layer
(:mod:`src.evaluation`): Platt calibration and an F1 threshold fitted on
time-ordered inner splits of the training window, and for the learners
the class weighting chosen on the same inner splits.

Validation
----------
Weekly test blocks from 1 August 2022, each trained on every earlier
decision hour whose label window closed before the block starts (an
embargo of *H* hours).  Predictions are pooled across blocks and scored
once; see :mod:`src.evaluation` for the intervals and paired tests.

Negative control
----------------
:func:`null_control` re-runs the whole benchmark on labels shifted
circularly against the decision hours, which keeps the number of
positives and their runs but removes their link to the features.  Every
model should then fall to the no-skill level; the real scores are
compared with that distribution by a permutation p-value, on PR-AUC in
excess of the prevalence of the hours scored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import (
    bootstrap_metrics,
    calibrate_and_threshold,
    logit,
    paired_difference,
    pooled_metrics,
    reliability_table,
)
from src.sensor_record import RELAY_MAX_INTERVAL, SensorRecord

# ======================================================================
# Configuration
# ======================================================================

MOISTURE_FEATURES: Tuple[str, ...] = (
    "m_last", "m_age_min", "m_d1h", "m_d3h", "m_d6h", "m_slope3h",
    "m_min24h", "m_max24h", "h_since_open", "h_since_close", "n_open_24h",
    "L_hat", "U_hat", "margin", "band_position", "m_drop_since_close",
)
CALENDAR_FEATURES: Tuple[str, ...] = ("hour_sin", "hour_cos")
WEATHER_FEATURES: Tuple[str, ...] = (
    "solar_1h", "solar_3h", "solar_24h", "temp_1h", "temp_3h", "temp_24h",
    "rh_3h", "wind_3h", "rain_3h", "rain_24h",
)
FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "M": MOISTURE_FEATURES,
    "MC": MOISTURE_FEATURES + CALENDAR_FEATURES,
    "MCW": MOISTURE_FEATURES + CALENDAR_FEATURES + WEATHER_FEATURES,
    "CW": CALENDAR_FEATURES + WEATHER_FEATURES,
}

REFERENCE = "controller_margin"


@dataclass(frozen=True)
class ForecastConfig:
    """Settings of the onset-forecast benchmark.

    Attributes
    ----------
    horizons : tuple of int
        Forecast horizons *H* in hours.
    first_test : str
        Start of the first weekly test block (UTC).
    fold_days : int
        Length of a test block.
    steady_from : str
        Start of the steady control phase, for the subset analysis.
    history_h : int
        History needed before the first decision time.
    setpoint_memory : int
        Openings (closures) whose trigger readings give the tracked
        lower (upper) set point.
    max_reading_age_min : float
        A decision hour is dropped when the latest reading is older.
    inner_splits : int
        Time-ordered inner splits of the training window used for
        calibration, threshold and class weighting.
    n_bootstrap, block_hours, seed : int
        Moving-block bootstrap settings.
    n_jobs : int
        Parallel model fits.
    """

    horizons: Tuple[int, ...] = (1, 3, 6)
    first_test: str = "2022-08-01"
    fold_days: int = 7
    steady_from: str = "2022-08-09"
    history_h: int = 24
    setpoint_memory: int = 7
    max_reading_age_min: float = 60.0
    inner_splits: int = 3
    n_bootstrap: int = 2000
    block_hours: int = 24
    seed: int = 0
    n_jobs: int = 4


@dataclass(frozen=True)
class ModelSpec:
    """One model of the benchmark: a learner and its feature set."""

    name: str
    learner: str
    features: Optional[str] = None


def default_specs() -> List[ModelSpec]:
    """The benchmark's models, references first."""
    specs = [
        ModelSpec("climatology", "climatology"),
        ModelSpec("controller_margin", "controller_margin"),
        ModelSpec("controller_extrapolation", "controller_extrapolation"),
    ]
    for fs in ("M", "MC", "MCW"):
        for learner in ("logistic", "lightgbm", "xgboost"):
            specs.append(ModelSpec(f"{learner}_{fs}", learner, fs))
    specs.append(ModelSpec("lightgbm_CW", "lightgbm", "CW"))
    return specs


# ======================================================================
# Switches and the decision grid
# ======================================================================

def switch_times(record: SensorRecord) -> Dict[str, np.ndarray]:
    """Commanded openings and closures, with the reading that preceded each.

    Returns
    -------
    dict
        ``open``/``close`` (datetime64), ``open_reading``/``close_reading``
        (latest reading at or before the switch) and ``open_after_gap``
        (the opening is first seen after a logging gap, so its true time
        is only bounded).
    """
    r = record.relay
    t = r["timestamp"].to_numpy()
    s = r["relay"].to_numpy(dtype=int)
    d = np.diff(s)
    oi = np.flatnonzero(d == 1) + 1
    ci = np.flatnonzero(d == -1) + 1
    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)

    def reading_at(times: np.ndarray) -> np.ndarray:
        i = np.searchsorted(mt, times, side="right") - 1
        out = np.full(len(times), np.nan)
        out[i >= 0] = mv[i[i >= 0]]
        return out

    gap = np.timedelta64(RELAY_MAX_INTERVAL)
    return {
        "open": t[oi], "close": t[ci],
        "open_reading": reading_at(t[oi]), "close_reading": reading_at(t[ci]),
        "open_after_gap": (t[oi] - t[oi - 1]) > gap,
    }


def decision_times(record: SensorRecord, config: ForecastConfig) -> pd.DatetimeIndex:
    """Hourly decision times with *history_h* of record behind them."""
    start = (record.start + pd.Timedelta(hours=config.history_h)).ceil("h")
    return pd.date_range(start, record.end.floor("h"), freq="1h")


def _last_index(sorted_times: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.searchsorted(sorted_times, q, side="right") - 1


def build_forecast_frame(
    record: SensorRecord,
    weather: pd.DataFrame,
    config: Optional[ForecastConfig] = None,
) -> pd.DataFrame:
    """Features and labels at every decision time.

    Parameters
    ----------
    record : SensorRecord
        Native-resolution record, UTC.
    weather : pd.DataFrame
        UTC-hour-indexed weather (:func:`src.data_loader.load_weather_utc`).

    Returns
    -------
    pd.DataFrame
        Indexed by decision time ``tau``: ``state`` (valve state at τ,
        NaN when unknown), the features of :data:`FEATURE_SETS`,
        ``next_open`` and, per horizon, ``y_{H}h`` (1, 0 or NaN when the
        label is unobserved).  Rows are *not* filtered here; see
        :func:`eligible`.
    """
    cfg = config or ForecastConfig()
    T = decision_times(record, cfg)
    tq = T.to_numpy()
    hour = np.timedelta64(1, "h")
    minute = np.timedelta64(1, "m")

    mt = record.moisture["timestamp"].to_numpy()
    mv = record.moisture["soil_moisture"].to_numpy(dtype=float)
    i0 = _last_index(mt, tq)
    ok0 = i0 >= 0
    f = pd.DataFrame(index=pd.DatetimeIndex(T, name="tau"))
    m_last = np.where(ok0, mv[np.clip(i0, 0, None)], np.nan)
    f["m_last"] = m_last
    f["m_age_min"] = np.where(ok0, (tq - mt[np.clip(i0, 0, None)]) / minute, np.nan)
    for d in (1, 3, 6):
        q = tq - d * hour
        j = _last_index(mt, q)
        fresh = (j >= 0) & ((q - mt[np.clip(j, 0, None)]) <= 60 * minute)
        f[f"m_d{d}h"] = np.where(fresh, m_last - mv[np.clip(j, 0, None)], np.nan)

    slope = np.full(len(tq), np.nan)
    mn = np.full(len(tq), np.nan)
    mx = np.full(len(tq), np.nan)
    lo3 = np.searchsorted(mt, tq - 3 * hour, side="right")
    lo24 = np.searchsorted(mt, tq - 24 * hour, side="right")
    for k in range(len(tq)):
        hi = i0[k] + 1
        if hi - lo3[k] >= 4:
            x = (mt[lo3[k]:hi] - tq[k]) / hour
            slope[k] = np.polyfit(x, mv[lo3[k]:hi], 1)[0]
        if hi > lo24[k]:
            mn[k] = mv[lo24[k]:hi].min()
            mx[k] = mv[lo24[k]:hi].max()
    f["m_slope3h"] = slope
    f["m_min24h"] = mn
    f["m_max24h"] = mx

    sw = switch_times(record)
    K = cfg.setpoint_memory
    for kind, col_h, col_sp in (("open", "h_since_open", "L_hat"),
                                ("close", "h_since_close", "U_hat")):
        times = sw[kind]
        reads = sw[f"{kind}_reading"]
        n = np.searchsorted(times, tq, side="right")
        f[col_h] = np.where(n > 0, (tq - times[np.clip(n - 1, 0, None)]) / hour, np.nan)
        f[col_sp] = [
            float(np.nanmedian(reads[max(0, c - K):c])) if c > 0 else np.nan for c in n
        ]
    n_open = np.searchsorted(sw["open"], tq, side="right")
    f["n_open_24h"] = n_open - np.searchsorted(sw["open"], tq - 24 * hour, side="right")
    f["margin"] = f["m_last"] - f["L_hat"]
    band = (f["U_hat"] - f["L_hat"]).where(lambda s: s > 0)
    f["band_position"] = f["margin"] / band
    n_close = np.searchsorted(sw["close"], tq, side="right")
    drop = np.full(len(tq), np.nan)
    for k in range(len(tq)):
        if n_close[k] == 0 or not ok0[k]:
            continue
        a = np.searchsorted(mt, sw["close"][n_close[k] - 1], side="left")
        if i0[k] + 1 > a:
            drop[k] = m_last[k] - mv[a:i0[k] + 1].max()
    f["m_drop_since_close"] = drop

    h = T.hour.to_numpy()
    f["hour_sin"] = np.sin(2 * np.pi * h / 24)
    f["hour_cos"] = np.cos(2 * np.pi * h / 24)

    grid = pd.date_range(T[0] - pd.Timedelta(hours=30), T[-1], freq="1h")
    w = weather.reindex(grid)
    past = w.shift(1)  # value at τ: the hour [τ−1h, τ)
    roll = lambda col, n, how: getattr(past[col].rolling(n, min_periods=n), how)()  # noqa: E731
    wf = pd.DataFrame({
        "solar_1h": past["solar_radiation"],
        "solar_3h": roll("solar_radiation", 3, "mean"),
        "solar_24h": roll("solar_radiation", 24, "mean"),
        "temp_1h": past["air_temp"],
        "temp_3h": roll("air_temp", 3, "mean"),
        "temp_24h": roll("air_temp", 24, "mean"),
        "rh_3h": roll("humidity", 3, "mean"),
        "wind_3h": roll("wind_speed", 3, "mean"),
        "rain_3h": roll("precipitation", 3, "sum"),
        "rain_24h": roll("precipitation", 24, "sum"),
    }).reindex(T)
    for c in WEATHER_FEATURES:
        f[c] = wf[c].to_numpy()

    rt = record.relay["timestamp"].to_numpy()
    rs = record.relay["relay"].to_numpy(dtype=float)
    j = _last_index(rt, tq)
    fresh = (j >= 0) & ((tq - rt[np.clip(j, 0, None)]) <= np.timedelta64(RELAY_MAX_INTERVAL))
    f["state"] = np.where(fresh, rs[np.clip(j, 0, None)], np.nan)

    opens = sw["open"]
    k1 = np.searchsorted(opens, tq, side="right")
    f["next_open"] = pd.to_datetime(
        np.where(k1 < len(opens), opens[np.clip(k1, 0, len(opens) - 1)], np.datetime64("NaT"))
    )
    big = np.concatenate([[0], np.cumsum(np.diff(rt) > np.timedelta64(RELAY_MAX_INTERVAL))])
    for H in cfg.horizons:
        end = tq + H * hour
        k2 = np.searchsorted(opens, end, side="right")
        pos = k2 > k1
        jl = _last_index(rt, tq)
        jr = np.searchsorted(rt, end, side="left")
        covered = (jl >= 0) & (jr < len(rt))
        jl_c = np.clip(jl, 0, len(rt) - 1)
        jr_c = np.clip(jr, 0, len(rt) - 1)
        covered &= (big[jr_c] - big[jl_c]) == 0
        covered &= fresh
        f[f"y_{H}h"] = np.where(pos, 1.0, np.where(covered, 0.0, np.nan))
    return f


def eligible(frame: pd.DataFrame, horizon: int, config: Optional[ForecastConfig] = None) -> pd.Series:
    """Decision hours that enter the benchmark at *horizon*."""
    cfg = config or ForecastConfig()
    return (
        (frame["state"] == 0)
        & (frame["m_age_min"] <= cfg.max_reading_age_min)
        & frame[f"y_{horizon}h"].notna()
    )


def weekly_folds(frame: pd.DataFrame, config: Optional[ForecastConfig] = None) -> pd.DataFrame:
    """Weekly test blocks from :attr:`ForecastConfig.first_test` to the end."""
    cfg = config or ForecastConfig()
    start = pd.Timestamp(cfg.first_test)
    end = frame.index.max() + pd.Timedelta(hours=1)
    rows = []
    k = 0
    while start < end:
        stop = min(start + pd.Timedelta(days=cfg.fold_days), end)
        rows.append({"fold": k + 1, "test_start": start, "test_end": stop})
        start = stop
        k += 1
    return pd.DataFrame(rows)


# ======================================================================
# Models
# ======================================================================

def _estimator(learner: str, class_weight: Optional[str], y: np.ndarray, seed: int):
    if learner == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=1.0, max_iter=5000, class_weight=class_weight),
        )
    if learner == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, reg_lambda=1.0, class_weight=class_weight,
            random_state=seed, n_jobs=1, verbose=-1, deterministic=True,
            force_row_wise=True,
        )
    if learner == "xgboost":
        from xgboost import XGBClassifier
        pos = max(int(y.sum()), 1)
        spw = (len(y) - pos) / pos if class_weight == "balanced" else 1.0
        return XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
            random_state=seed, n_jobs=1, tree_method="hist",
        )
    raise ValueError(f"Unknown learner {learner!r}.")


def reference_score(spec: ModelSpec, X: pd.DataFrame, horizon: int) -> np.ndarray:
    """Score of a reference model: larger means an opening is likelier."""
    if spec.learner == "climatology":
        return np.zeros(len(X))
    margin = X["margin"].to_numpy(dtype=float)
    if spec.learner == "controller_margin":
        return -margin
    if spec.learner == "controller_extrapolation":
        slope = np.nan_to_num(X["m_slope3h"].to_numpy(dtype=float), nan=0.0)
        return -(margin + horizon * slope)
    raise ValueError(f"{spec.learner!r} is not a reference model.")


def _fit_score(spec, X_tr, y_tr, X_te, horizon, class_weight, seed):
    """Fit on (X_tr, y_tr) and score X_te; references need no fit."""
    if spec.features is None:
        return reference_score(spec, X_te, horizon)
    cols = list(FEATURE_SETS[spec.features])
    if y_tr.min() == y_tr.max():
        return np.full(len(X_te), np.nan)
    est = _estimator(spec.learner, class_weight, y_tr, seed)
    est.fit(X_tr[cols], y_tr)
    return logit(est.predict_proba(X_te[cols])[:, 1])


def _inner_scores(spec, X, y, tau, horizon, class_weight, n_splits, seed):
    """Out-of-sample scores on the later inner chunks of the training window."""
    edges = np.linspace(0, len(X), n_splits + 2).astype(int)
    scores = np.full(len(X), np.nan)
    use = np.zeros(len(X), dtype=bool)
    for i in range(1, n_splits + 1):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        cut = tau[a] - np.timedelta64(horizon, "h")
        tr = tau < cut
        if spec.features is not None and (tr.sum() < 10 or y[tr].min() == y[tr].max()):
            continue
        scores[a:b] = _fit_score(spec, X[tr], y[tr], X.iloc[a:b], horizon, class_weight, seed)
        use[a:b] = np.isfinite(scores[a:b])
    return scores, use


def fit_predict(
    spec: ModelSpec,
    X_tr: pd.DataFrame, y_tr: np.ndarray,
    X_te: pd.DataFrame,
    horizon: int,
    config: ForecastConfig,
) -> Tuple[np.ndarray, float, Dict[str, object]]:
    """Train *spec* with the shared decision layer and predict the test block.

    Returns
    -------
    proba, threshold, info
    """
    tau = X_tr.index.to_numpy()
    if spec.learner == "climatology":
        prev = float(y_tr.mean())
        return np.full(len(X_te), prev), 1.0 + 1e-6, {"class_weight": None}
    weights = [None] if spec.features is None else [None, "balanced"]
    best = None
    for cw in weights:
        s, use = _inner_scores(spec, X_tr, y_tr, tau, horizon, cw, config.inner_splits, config.seed)
        if use.sum() == 0:
            continue
        platt, thr, info = calibrate_and_threshold(s[use], y_tr[use])
        if best is None or info["inner_log_loss"] < best[3]["inner_log_loss"] - 1e-12:
            best = (cw, platt, thr, info)
    if best is None:
        # No usable inner split (too few positives): calibrate in-sample.
        cw = None
        s = _fit_score(spec, X_tr, y_tr, X_tr, horizon, cw, config.seed)
        platt, thr, info = calibrate_and_threshold(s, y_tr)
        info["in_sample_calibration"] = True
        best = (cw, platt, thr, info)
    cw, platt, thr, info = best
    score_te = _fit_score(spec, X_tr, y_tr, X_te, horizon, cw, config.seed)
    proba = platt.predict(score_te)
    return proba, thr, {"class_weight": cw, **info}


# ======================================================================
# Running the benchmark
# ======================================================================

def _run_one(spec, frame, folds, horizon, config):
    mask = eligible(frame, horizon, config)
    data = frame[mask]
    y_all = data[f"y_{horizon}h"].to_numpy(dtype=int)
    rows, fits = [], []
    for _, fold in folds.iterrows():
        te = (data.index >= fold.test_start) & (data.index < fold.test_end)
        tr = data.index + pd.Timedelta(hours=horizon) <= fold.test_start
        if te.sum() == 0 or y_all[tr].sum() == 0:
            continue
        proba, thr, info = fit_predict(spec, data[tr], y_all[tr], data[te], horizon, config)
        rows.append(pd.DataFrame({
            "tau": data.index[te], "fold": int(fold.fold), "horizon": horizon,
            "model": spec.name, "y": y_all[te], "p": proba, "alarm": proba >= thr,
            "next_open": data.loc[te, "next_open"].to_numpy(),
        }))
        fits.append({"model": spec.name, "horizon": horizon, "fold": int(fold.fold),
                     "threshold": thr, "n_train": int(tr.sum()),
                     "train_positives": int(y_all[tr].sum()), **info})
    return pd.concat(rows, ignore_index=True), fits


def run_benchmark(
    frame: pd.DataFrame,
    specs: Optional[Sequence[ModelSpec]] = None,
    config: Optional[ForecastConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold predictions of every model at every horizon.

    Returns
    -------
    predictions, fits
        *predictions*: ``tau``, ``fold``, ``horizon``, ``model``, ``y``,
        ``p`` (calibrated), ``alarm``, ``next_open``.  *fits*: one row per
        model × horizon × fold with the threshold, class weighting and
        inner-split sizes.
    """
    cfg = config or ForecastConfig()
    specs = list(specs or default_specs())
    folds = weekly_folds(frame, cfg)
    jobs = [(s, h) for h in cfg.horizons for s in specs]
    out = Parallel(n_jobs=cfg.n_jobs)(
        delayed(_run_one)(s, frame, folds, h, cfg) for s, h in jobs
    )
    preds = pd.concat([o[0] for o in out], ignore_index=True)
    fits = pd.DataFrame([f for o in out for f in o[1]])
    return preds, fits


# ======================================================================
# Scoring
# ======================================================================

def event_table(pred: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per opening that the test hours could warn of.

    ``detected`` — some decision hour within *horizon* before the opening
    alarmed; ``warning_min`` — minutes from the earliest such alarm to
    the opening.
    """
    pos = pred[pred["y"] == 1]
    rows = []
    for t_open, g in pos.groupby("next_open"):
        hit = g[g["alarm"]]
        rows.append({
            "open_time": t_open, "fold": int(g["fold"].iloc[0]),
            "n_hours": int(len(g)), "detected": bool(len(hit)),
            "warning_min": float((t_open - hit["tau"].min()) / pd.Timedelta(minutes=1)) if len(hit) else float("nan"),
        })
    return pd.DataFrame(rows, columns=["open_time", "fold", "n_hours", "detected", "warning_min"])


def score_benchmark(
    preds: pd.DataFrame,
    config: Optional[ForecastConfig] = None,
    subset: str = "all",
) -> pd.DataFrame:
    """Pooled metrics with block-bootstrap intervals, per model and horizon.

    Parameters
    ----------
    subset : {"all", "steady"}
        ``steady`` keeps decision hours from :attr:`ForecastConfig.steady_from`.
    """
    cfg = config or ForecastConfig()
    rows = []
    for (model, H), g in preds.groupby(["model", "horizon"], sort=False):
        if subset == "steady":
            g = g[g["tau"] >= pd.Timestamp(cfg.steady_from)]
        g = g.sort_values("tau")
        m = pooled_metrics(g["y"], g["p"], g["alarm"], hours=float(len(g)))
        ci = bootstrap_metrics(g["y"], g["p"], g["alarm"], n_bootstrap=cfg.n_bootstrap,
                               block_hours=cfg.block_hours, seed=cfg.seed)
        ev = event_table(g, H)
        row = {"subset": subset, "model": model, "horizon": H, **m}
        for k, (lo, hi) in ci.items():
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
        row["n_events"] = int(len(ev))
        row["event_recall"] = float(ev["detected"].mean()) if len(ev) else float("nan")
        row["median_warning_min"] = float(ev["warning_min"].median()) if ev["detected"].any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def per_fold_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC, Brier and prevalence per model, horizon and test week."""
    rows = []
    for (model, H, fold), g in preds.groupby(["model", "horizon", "fold"], sort=False):
        m = pooled_metrics(g["y"], g["p"], g["alarm"], hours=float(len(g)))
        rows.append({"model": model, "horizon": H, "fold": fold,
                     "test_start": g["tau"].min(), "n": m["n"], "n_positive": m["n_positive"],
                     "prevalence": m["prevalence"], "pr_auc": m["pr_auc"],
                     "roc_auc": m["roc_auc"], "brier": m["brier"], "f1": m["f1"]})
    return pd.DataFrame(rows)


def paired_comparisons(
    preds: pd.DataFrame, config: Optional[ForecastConfig] = None,
) -> pd.DataFrame:
    """Every model against the controller reference, and the weather contrasts.

    Rows compare *a* with *b* on the same pooled hours: ``a − b`` on
    PR-AUC (positive favours *a*) and on Brier (negative favours *a*).
    """
    cfg = config or ForecastConfig()
    pairs: List[Tuple[str, str, str]] = []
    models = preds["model"].unique().tolist()
    for m in models:
        if m != REFERENCE:
            pairs.append(("vs_reference", m, REFERENCE))
    for learner in ("logistic", "lightgbm", "xgboost"):
        for a, b in (("MCW", "M"), ("MCW", "MC"), ("MC", "M")):
            ma, mb = f"{learner}_{a}", f"{learner}_{b}"
            if ma in models and mb in models:
                pairs.append(("feature_set", ma, mb))
    rows = []
    for H, g in preds.groupby("horizon"):
        wide = g.pivot_table(index="tau", columns="model", values="p")
        y = g.drop_duplicates("tau").set_index("tau")["y"].reindex(wide.index)
        for family, a, b in pairs:
            both = wide[[a, b]].dropna()
            yy = y.reindex(both.index).to_numpy(dtype=int)
            for metric in ("pr_auc", "brier"):
                d = paired_difference(yy, both[a], both[b], metric=metric,
                                      n_bootstrap=cfg.n_bootstrap,
                                      block_hours=cfg.block_hours, seed=cfg.seed)
                rows.append({"horizon": H, "family": family, "model_a": a,
                             "model_b": b, "n": int(len(yy)), **d})
    return pd.DataFrame(rows)


# ======================================================================
# Negative control: labels that carry no signal
# ======================================================================

def shift_labels(
    frame: pd.DataFrame, fraction: float, config: Optional[ForecastConfig] = None,
) -> pd.DataFrame:
    """Shift every horizon's labels circularly against the decision hours.

    Among the eligible decision hours of a horizon, in time order, the
    label of row *i* moves to row ``(i + k) mod n`` with
    ``k = round(fraction × n)``.  The labels keep their prevalence and
    their runs, but lose any relationship with the features of their new
    rows.  Rows that are not eligible keep their (unused) labels.
    """
    cfg = config or ForecastConfig()
    out = frame.copy()
    for H in cfg.horizons:
        col = f"y_{H}h"
        m = eligible(frame, H, cfg).to_numpy()
        y = frame.loc[m, col].to_numpy()
        if len(y) == 0:
            continue
        k = int(round(fraction * len(y))) % len(y)
        out.loc[m, col] = np.roll(y, k)
    return out


def null_control(
    frame: pd.DataFrame,
    n_replicates: int = 50,
    specs: Optional[Sequence[ModelSpec]] = None,
    config: Optional[ForecastConfig] = None,
    min_fraction: float = 0.1,
) -> pd.DataFrame:
    """Re-run the whole benchmark on circularly shifted labels.

    Each replicate shifts the labels (:func:`shift_labels`) by a fraction
    of the record drawn uniformly from [*min_fraction*, 1 − *min_fraction*],
    so every label lands about a week or more away from its own features.
    Folds, embargo, inner splits, calibration, thresholds and class
    weighting then run exactly as in :func:`run_benchmark`.  With no
    signal left, every model should score at the no-skill level; a model
    that still scored above it would be drawing on something other than
    the features, such as a leak through the protocol or the pooling of
    test weeks with different prevalence.

    Returns
    -------
    pd.DataFrame
        One row per replicate × model × horizon: ``replicate``,
        ``fraction``, ``model``, ``horizon``, ``n``, ``n_positive``,
        ``prevalence``, ``pr_auc``, ``brier``.
    """
    cfg = config or ForecastConfig()
    rng = np.random.default_rng([cfg.seed, 1])
    fractions = rng.uniform(min_fraction, 1.0 - min_fraction, size=n_replicates)
    rows = []
    for r, u in enumerate(fractions):
        preds, _ = run_benchmark(shift_labels(frame, float(u), cfg), specs, cfg)
        for (model, H), g in preds.groupby(["model", "horizon"], sort=False):
            m = pooled_metrics(g["y"], g["p"], g["alarm"], hours=float(len(g)))
            rows.append({"replicate": r, "fraction": float(u), "model": model, "horizon": H,
                         "n": m["n"], "n_positive": m["n_positive"],
                         "prevalence": m["prevalence"], "pr_auc": m["pr_auc"],
                         "brier": m["brier"]})
    return pd.DataFrame(rows)


def summarise_null(null: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Each model's real pooled PR-AUC against its distribution on shifted labels.

    ``excess`` is PR-AUC minus the prevalence of the pooled test hours,
    the no-skill level.  ``p_value`` is the permutation p-value
    (1 + #{null PR-AUC ≥ real}) / (R + 1).  A shift spreads the positives
    over the whole record, so a replicate's test hours can be rarer or
    more common than the real ones; ``p_value_excess`` therefore compares
    the excess of each replicate over its own prevalence with the real
    excess, and is the one to read.
    """
    real = scores[scores["subset"] == "all"].set_index(["model", "horizon"])
    rows = []
    for (model, H), g in null.groupby(["model", "horizon"], sort=False):
        g = g.dropna(subset=["pr_auc"])
        v = g["pr_auc"].to_numpy()
        ex = (g["pr_auc"] - g["prevalence"]).to_numpy()
        obs = float(real.loc[(model, H), "pr_auc"]) if (model, H) in real.index else float("nan")
        prev = float(real.loc[(model, H), "prevalence"]) if (model, H) in real.index else float("nan")
        rows.append({
            "model": model, "horizon": H, "n_replicates": int(len(v)),
            "pr_auc": obs, "excess": obs - prev,
            "null_median": float(np.median(v)), "null_q025": float(np.quantile(v, 0.025)),
            "null_q975": float(np.quantile(v, 0.975)), "null_max": float(v.max()),
            "null_prevalence_median": float(g["prevalence"].median()),
            "null_excess_median": float(np.median(ex)),
            "null_excess_q975": float(np.quantile(ex, 0.975)),
            "null_excess_max": float(ex.max()),
            "p_value": float((1 + (v >= obs).sum()) / (len(v) + 1)),
            "p_value_excess": float((1 + (ex >= obs - prev).sum()) / (len(ex) + 1)),
        })
    return pd.DataFrame(rows)


def reliability(preds: pd.DataFrame, models: Sequence[str], n_bins: int = 8) -> pd.DataFrame:
    """Reliability-diagram data for *models* at every horizon."""
    rows = []
    for (model, H), g in preds[preds["model"].isin(models)].groupby(["model", "horizon"]):
        t = reliability_table(g["y"], g["p"], n_bins=n_bins)
        t.insert(0, "horizon", H)
        t.insert(0, "model", model)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def describe_design(frame: pd.DataFrame, config: Optional[ForecastConfig] = None) -> Dict[str, object]:
    """Row counts and prevalence per horizon, for the metadata file."""
    cfg = config or ForecastConfig()
    out: Dict[str, object] = {"config": asdict(cfg), "n_decision_hours": int(len(frame))}
    for H in cfg.horizons:
        m = eligible(frame, H, cfg)
        y = frame.loc[m, f"y_{H}h"]
        out[f"H{H}"] = {"n_rows": int(m.sum()), "n_positive": int(y.sum()),
                        "prevalence": round(float(y.mean()), 4)}
    return out
