"""Run the reworked study end to end and write every artefact.

    python -m src.study                      # full run, about 25 minutes on 4 cores
    python -m src.study --bootstrap 200 --null-replicates 0   # quick check

Stages, each writing to ``data/outputs/study/``:

1. **Clock** — rain and temperature lag scans (:mod:`src.time_alignment`).
2. **Labels** — flow-meter QC of every command and every uncommanded
   delivery (:mod:`src.label_qc`).
3. **Controller** — the hysteresis law identified from the logs, its
   fidelity in and out of sample, and every switch labelled against it
   (:mod:`src.controller`).
4. **Forecast** — onset within 1, 3 and 6 h, every model through the same
   in-fold decision layer, pooled block-bootstrap statistics, and the
   negative control on labels shifted in time (:mod:`src.forecast`).
5. **Departures** — the no-response watchdog and the uncommanded-wetting
   detector, scored against the flow meter (:mod:`src.departure`).
6. **Statistics** — Holm's adjustment of the paired contrasts and Wilson
   intervals for the detection rates, from the files the stages above wrote
   (``--statistics-only`` redoes just this stage).

``study_summary.json`` collects the headline numbers that the README
quotes; ``tests/test_readme_consistency.py`` pins them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import warnings
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import DataLoaderConfig
from src.controller import (
    classify_departures,
    emulate,
    fidelity,
    fit_setpoints,
    setpoint_brackets,
    transition_readings,
    weekly_setpoints,
)
from src.data_loader import load_weather_utc
from src.departure import (
    DepartureConfig,
    causal_waits,
    describe_config,
    match_wetting,
    summarise_watchdog,
    summarise_wetting,
    time_below_setpoint,
    watchdog,
    watchdog_curve,
    wetting_alarms,
)
from src.export import git_provenance, package_versions
from src.statistics import holm_adjust, wilson_interval
from src.forecast import (
    REFERENCE,
    ForecastConfig,
    build_forecast_frame,
    describe_design,
    null_control,
    paired_comparisons,
    per_fold_scores,
    reliability,
    run_benchmark,
    score_benchmark,
    summarise_null,
    weekly_folds,
)
from src.label_qc import (
    QCConfig,
    classify_episodes,
    hourly_qc,
    summarise_qc,
    uncommanded_flow_events,
)
from src.sensor_record import (
    estimate_quantisation_step,
    load_sensor_record,
    relay_episodes,
)
from src.time_alignment import AlignmentConfig, assess_clock, scans_frame

logger = logging.getLogger(__name__)

OUT_DIR = Path("data/outputs/study")

#: Start of the steady control phase: every opening before it departs
#: from the law (set points still being changed), every one after it
#: fits.  See ``controller_law.json``.
STEADY_FROM = pd.Timestamp("2022-08-09")

#: Split of the steady phase for the out-of-sample check of the law:
#: identify on the first two weeks, emulate on the rest.
LAW_SPLIT = pd.Timestamp("2022-08-25")


def _json_default(o: Any) -> Any:
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timedelta,)):
        return o.total_seconds()
    raise TypeError(f"Not serialisable: {type(o)}")


def _clean(obj: Any) -> Any:
    """Replace non-finite floats by None so the JSON is standard."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(obj: Any, path: Path) -> None:
    path.write_text(
        json.dumps(_clean(obj), indent=2, default=_json_default, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, float_format="%.6g")


# ======================================================================
# Stages
# ======================================================================

def stage_clock(record, weather, out: Path, n_bootstrap: int) -> Dict[str, Any]:
    cfg = AlignmentConfig(n_bootstrap=n_bootstrap)
    a = assess_clock(record, weather, cfg)
    write_json(a, out / "time_alignment.json")
    write_csv(scans_frame(a), out / "time_alignment_scan.csv")
    return {
        "verdict": a["verdict"],
        "rain_peak_lag_h": a["rain"]["peak_lag_h"],
        "rain_r_utc": a["rain"]["contrast_utc_vs_local"]["r_a"],
        "rain_r_local": a["rain"]["contrast_utc_vs_local"]["r_b"],
        "rain_diff_ci": [a["rain"]["contrast_utc_vs_local"]["ci_low"],
                         a["rain"]["contrast_utc_vs_local"]["ci_high"]],
        "temperature_peak_lag_h": a["temperature"]["peak_lag_h"],
        "temperature_r_utc": a["temperature"]["contrast_utc_vs_local"]["r_a"],
        "temperature_r_local": a["temperature"]["contrast_utc_vs_local"]["r_b"],
        "temperature_diff_ci": [a["temperature"]["contrast_utc_vs_local"]["ci_low"],
                                a["temperature"]["contrast_utc_vs_local"]["ci_high"]],
    }


def stage_labels(record, rain, out: Path):
    cfg = QCConfig()
    eps = classify_episodes(record, cfg, rain)
    ev = uncommanded_flow_events(record, cfg, rain)
    hourly = hourly_qc(record, eps, ev, cfg)
    summary = summarise_qc(eps, ev, hourly, cfg)
    write_csv(eps, out / "label_qc_episodes.csv")
    write_csv(ev, out / "label_qc_uncommanded.csv")
    write_csv(hourly.reset_index(), out / "label_qc_hourly.csv")
    write_json(summary, out / "label_qc_summary.json")
    return eps, ev, hourly, summary


def stage_controller(record, eps, out: Path) -> Dict[str, Any]:
    step = estimate_quantisation_step(record.moisture["soil_moisture"])
    tr = transition_readings(record, relay_episodes(record.relay))
    levels = record.moisture["soil_moisture"].dropna().to_numpy(dtype=float)
    law_all = fit_setpoints(tr, levels)
    steady = tr[tr["time"] >= STEADY_FROM]
    brackets_steady = setpoint_brackets(steady, levels)
    law_steady = fit_setpoints(steady, levels)
    early = tr[tr["time"] < STEADY_FROM]
    brackets_early = setpoint_brackets(early, levels)
    law_early = fit_setpoints(early, levels)
    ident = tr[(tr["time"] >= STEADY_FROM) & (tr["time"] < LAW_SPLIT)]
    law_ident = fit_setpoints(ident, levels)

    labelled = classify_departures(tr, law_steady, step)
    qc = eps.set_index("episode")["qc_class"]
    labelled["qc_class"] = qc.reindex(labelled["episode"]).to_numpy()
    labelled["phase"] = np.where(labelled["time"] >= STEADY_FROM, "steady", "commissioning")
    write_csv(labelled, out / "controller_transitions.csv")
    write_csv(weekly_setpoints(tr), out / "controller_weekly_setpoints.csv")

    fid_in = fidelity(emulate(record, law_steady, start=STEADY_FROM))
    fid_out = fidelity(emulate(record, law_ident, start=LAW_SPLIT))
    fid_early = fidelity(emulate(record, law_steady, end=STEADY_FROM))

    def compact(f):
        return {
            "n_samples": f["n_samples"],
            "state_agreement": f["state_agreement"],
            "cohen_kappa": f["cohen_kappa"],
            **{f"{k}_{m}": f[k][m] for k in ("open", "close")
               for m in ("n_actual", "n_simulated", "matched", "recall", "precision",
                         "median_abs_error_min")},
            **{f"{k}_{m}": [t.isoformat() for t in f[k][m]] for k in ("open", "close")
               for m in ("unmatched_actual", "unmatched_simulated")},
        }

    crosstab = (
        labelled.groupby(["phase", "kind", "departure"]).size()
        .unstack(fill_value=0).reset_index()
    )
    write_csv(crosstab, out / "controller_departures_by_phase.csv")
    by_qc = (
        labelled[labelled["phase"] == "steady"]
        .groupby(["kind", "qc_class", "departure"]).size()
        .unstack(fill_value=0).reset_index()
    )
    write_csv(by_qc, out / "controller_departures_by_qc.csv")

    result = {
        "quantisation_step": step,
        "steady_from": STEADY_FROM,
        "law_all_data": asdict(law_all),
        "law_commissioning": asdict(law_early),
        "law_steady": asdict(law_steady),
        "law_identified_before": {"until": LAW_SPLIT, **asdict(law_ident)},
        "brackets_commissioning": {k: asdict(v) for k, v in brackets_early.items()},
        "brackets_steady": {k: asdict(v) for k, v in brackets_steady.items()},
        "fidelity_steady_in_sample": compact(fid_in),
        "fidelity_out_of_sample": {"from": LAW_SPLIT, **compact(fid_out)},
        "fidelity_commissioning_with_steady_law": compact(fid_early),
        "n_openings": int((tr["kind"] == "open").sum()),
        "openings_at_lower_setpoint": int(
            ((tr["kind"] == "open") & (tr["reading"].round(2) == round(law_steady.low, 2))).sum()
        ),
        "departures": {
            phase: {kind: g.groupby("departure").size().to_dict()
                    for kind, g in grp.groupby("kind")}
            for phase, grp in labelled.groupby("phase")
        },
    }
    write_json(result, out / "controller_law.json")
    return result


def stage_forecast(record, weather, out: Path, n_bootstrap: int, n_jobs: int,
                   null_replicates: int = 50) -> Dict[str, Any]:
    cfg = ForecastConfig(n_bootstrap=n_bootstrap, n_jobs=n_jobs, steady_from=str(STEADY_FROM.date()))
    frame = build_forecast_frame(record, weather, cfg)
    preds, fits = run_benchmark(frame, config=cfg)
    scores = pd.concat([score_benchmark(preds, cfg, "all"),
                        score_benchmark(preds, cfg, "steady")], ignore_index=True)
    paired = paired_comparisons(preds, cfg)
    folds = weekly_folds(frame, cfg)
    null = null_control(frame, n_replicates=null_replicates, config=cfg) if null_replicates else None
    write_csv(preds, out / "forecast_predictions.csv")
    write_csv(fits, out / "forecast_fits.csv")
    write_csv(scores, out / "forecast_scores.csv")
    write_csv(per_fold_scores(preds), out / "forecast_per_fold.csv")
    write_csv(paired, out / "forecast_paired.csv")
    write_csv(folds, out / "forecast_folds.csv")
    null_summary = None
    if null is not None:
        null_summary = summarise_null(null, scores)
        write_csv(null, out / "forecast_null.csv")
        write_csv(null_summary, out / "forecast_null_summary.csv")
    best_learned = (
        scores[(scores["subset"] == "all") & scores["model"].str.contains("_")
               & ~scores["model"].str.startswith(("controller", "lightgbm_CW"))]
        .sort_values("pr_auc", ascending=False).groupby("horizon").head(1)
    )
    write_csv(reliability(preds, [REFERENCE, "climatology", *best_learned["model"].unique()]),
              out / "forecast_reliability.csv")
    design = describe_design(frame, cfg)
    write_json(design, out / "forecast_design.json")

    headline: Dict[str, Any] = {"design": {k: v for k, v in design.items() if k != "config"}}
    s_all = scores[scores["subset"] == "all"].set_index(["model", "horizon"])
    for H in cfg.horizons:
        ref = s_all.loc[(REFERENCE, H)]
        bl = best_learned[best_learned["horizon"] == H].iloc[0]
        cmp_ = paired[(paired["horizon"] == H) & (paired["family"] == "vs_reference")
                      & (paired["model_a"] == bl["model"]) & (paired["metric"] == "pr_auc")].iloc[0]
        weather_rows = paired[(paired["horizon"] == H) & (paired["family"] == "feature_set")
                              & paired["model_a"].str.endswith("_MCW")
                              & paired["model_b"].str.endswith("_MC")
                              & (paired["metric"] == "pr_auc")]
        headline[f"H{H}"] = {
            "prevalence": ref["prevalence"],
            "climatology_pr_auc": s_all.loc[("climatology", H), "pr_auc"],
            "reference_pr_auc": ref["pr_auc"],
            "reference_pr_auc_ci": [ref["pr_auc_ci_low"], ref["pr_auc_ci_high"]],
            "reference_event_recall": ref["event_recall"],
            "reference_false_alarms_per_day": ref["false_alarms_per_day"],
            "best_learned": bl["model"],
            "best_learned_pr_auc": bl["pr_auc"],
            "best_learned_minus_reference": cmp_["diff"],
            "best_learned_minus_reference_ci": [cmp_["ci_low"], cmp_["ci_high"]],
            "best_learned_minus_reference_p": cmp_["p_value"],
            "weather_contrasts": weather_rows[["model_a", "model_b", "diff", "ci_low", "ci_high", "p_value"]]
                .to_dict(orient="records"),
            "weather_only_pr_auc": s_all.loc[("lightgbm_CW", H), "pr_auc"],
        }
        if null_summary is not None:
            ns = null_summary[null_summary["horizon"] == H].set_index("model")
            top = ns["null_q975"].idxmax()
            # The law, its extrapolation and the learned models: every model
            # except the no-skill reference and the weather-only control.
            fitted = ns.drop(index=[m for m in ("climatology", "lightgbm_CW") if m in ns.index])
            headline[f"H{H}"]["null_control"] = {
                "n_replicates": int(ns["n_replicates"].min()),
                "null_prevalence_median": float(ns["null_prevalence_median"].median()),
                "reference_null_median": float(ns.loc[REFERENCE, "null_median"]),
                "reference_null_q975": float(ns.loc[REFERENCE, "null_q975"]),
                "reference_p": float(ns.loc[REFERENCE, "p_value"]),
                "reference_p_excess": float(ns.loc[REFERENCE, "p_value_excess"]),
                "best_learned_null_median": float(ns.loc[bl["model"], "null_median"]),
                "best_learned_null_q975": float(ns.loc[bl["model"], "null_q975"]),
                "best_learned_p": float(ns.loc[bl["model"], "p_value"]),
                "best_learned_p_excess": float(ns.loc[bl["model"], "p_value_excess"]),
                "highest_null_q975": float(ns.loc[top, "null_q975"]),
                "highest_null_q975_model": top,
                "null_excess_median_range": [float(ns["null_excess_median"].min()),
                                             float(ns["null_excess_median"].max())],
                "law_and_learned_largest_null_pr_auc": float(fitted["null_max"].max()),
                "law_and_learned_smallest_real_pr_auc": float(fitted["pr_auc"].min()),
                "law_and_learned_above_null": int((fitted["p_value_excess"] < 0.05).sum()),
                "n_law_and_learned": int(len(fitted)),
                "models_above_null": int((ns["p_value_excess"] < 0.05).sum()),
                "n_models": int(len(ns)),
            }
    return headline


def stage_departures(record, eps, ev, rain, law_low: float, out: Path) -> Dict[str, Any]:
    cfg = DepartureConfig()
    waits = causal_waits(eps, cfg)
    wd = watchdog(record, eps, waits, cfg)
    below = time_below_setpoint(record, eps, law_low)
    wd = wd.merge(below, on="episode")
    write_csv(wd, out / "departure_watchdog.csv")
    curve = watchdog_curve(record, eps, cfg)
    write_csv(curve.drop(columns=["by_class"]), out / "departure_watchdog_curve.csv")
    alarms, hits = wetting_alarms(record, rain, cfg)
    ev_s, al_s = match_wetting(alarms, hits, ev, cfg)
    write_csv(ev_s, out / "departure_wetting_events.csv")
    write_csv(al_s, out / "departure_wetting_alarms.csv")
    days = float((record.end - record.start) / pd.Timedelta(days=1))
    faults = wd[wd["fault"]]
    summary = {
        "config": describe_config(cfg),
        "watchdog": summarise_watchdog(wd),
        "fault_hours_at_or_below_lower_setpoint": float(faults["hours_at_or_below_low"].sum()),
        "lower_setpoint": law_low,
        "wetting": summarise_wetting(ev_s, al_s, days),
        "record_days": days,
    }
    write_json(summary, out / "departure_summary.json")
    return summary


#: The learners of the benchmark. The law's extrapolation, climatology and
#: the weather-only control (``lightgbm_CW``) are references, not candidates.
LEARNERS = ("logistic", "lightgbm", "xgboost")
WEATHER_CONTROL = "lightgbm_CW"

#: Significance level after adjustment.
ALPHA = 0.05


def _is_learned(model: str) -> bool:
    return model.split("_")[0] in LEARNERS and model != WEATHER_CONTROL


def holm_table(paired: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjusted p-values for the two families of paired contrasts.

    Each family is taken per metric across the three leads:

    ``learned_vs_law``
        the nine learned models against the law (27 contrasts);
    ``feature_set``
        the feature-set contrasts within each learner (27 contrasts).

    A bootstrap share of zero is first raised to the bootstrap's resolution,
    ``2 / n_valid`` for a two-sided p, so that no contrast enters the
    adjustment with p = 0.
    """
    masks = {
        "learned_vs_law": (paired["family"] == "vs_reference")
        & (paired["model_b"] == REFERENCE) & paired["model_a"].map(_is_learned),
        "feature_set": paired["family"] == "feature_set",
    }
    parts = []
    for family, mask in masks.items():
        for metric, g in paired[mask].groupby("metric", sort=False):
            g = g.copy()
            g["holm_family"] = family
            g["p_bounded"] = np.maximum(g["p_value"].to_numpy(dtype=float),
                                        2.0 / g["n_valid"].to_numpy(dtype=float))
            # Rounded so that a product such as 25 × 0.002 compares as 0.05.
            g["p_holm"] = np.round(holm_adjust(g["p_bounded"].to_numpy()), 10)
            g["family_size"] = len(g)
            parts.append(g)
    cols = ["holm_family", "metric", "horizon", "model_a", "model_b", "diff", "ci_low",
            "ci_high", "p_value", "p_bounded", "p_holm", "family_size"]
    return pd.concat(parts, ignore_index=True)[cols]


def detection_intervals(departures: Dict[str, Any],
                        confidence: float = 0.95) -> Dict[str, Any]:
    """Wilson intervals for the detection and alarm rates of both detectors."""
    wd, wt = departures["watchdog"], departures["wetting"]

    def entry(k: int, n: int) -> Dict[str, Any]:
        low, high = wilson_interval(int(k), int(n), confidence)
        return {"successes": int(k), "n": int(n), "share": k / n,
                "ci_low": low, "ci_high": high}

    return {
        "method": "Wilson score interval",
        "confidence": confidence,
        "watchdog_faults_detected": entry(wd["detected"], wd["n_faults"]),
        "watchdog_eligible_faults_detected": entry(
            wd["detected"], wd["n_faults_open_longer_than_wait"]),
        "watchdog_alarms_on_nominal": entry(wd["false_alarms"], wd["n_nominal"]),
        "wetting_detected_of_responding": entry(
            wt["detected_responding"], wt["n_with_moisture_response"]),
        "wetting_detected_of_all": entry(wt["detected_all"], wt["n_uncommanded_events"]),
    }


def _sha256(path: Path) -> str:
    """SHA-256 of a text artefact, with CRLF line ends read as LF.

    ``.gitattributes`` normalises text files, so a Windows checkout of the
    same commit may hold CRLF copies; both must hash alike.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stage_statistics(out: Path) -> Dict[str, Any]:
    """Adjust the paired contrasts for multiplicity and bound the detection rates.

    The stage reads only what the forecast and departure stages wrote, so it
    also runs on its own on a finished study (``--statistics-only``) and
    records the hashes of the files it read.
    """
    # Provenance first, so the files this stage writes are not counted as
    # untracked on a first run.
    provenance = git_provenance()
    paired_path, dep_path = out / "forecast_paired.csv", out / "departure_summary.json"
    holm = holm_table(pd.read_csv(paired_path))
    write_csv(holm, out / "forecast_paired_holm.csv")
    departures = json.loads(dep_path.read_text(encoding="utf-8"))

    def family_summary(family: str, metric: str) -> Dict[str, Any]:
        g = holm[(holm["holm_family"] == family) & (holm["metric"] == metric)]
        kept = g[g["p_holm"] < ALPHA].sort_values(["p_holm", "horizon", "model_a"])
        return {
            "family_size": int(len(g)),
            "significant_unadjusted": int((g["p_value"] < ALPHA).sum()),
            "significant_adjusted": int(len(kept)),
            "smallest_p_holm": float(g["p_holm"].min()),
            "significant_adjusted_contrasts": kept[
                ["horizon", "model_a", "model_b", "diff", "p_value", "p_holm"]
            ].to_dict(orient="records"),
        }

    result = {
        "holm": {
            "alpha": ALPHA,
            "families": {f"{family}_{metric}": family_summary(family, metric)
                         for family in ("learned_vs_law", "feature_set")
                         for metric in ("pr_auc", "brier")},
        },
        "detection_intervals": detection_intervals(departures),
        "inputs": {paired_path.name: _sha256(paired_path), dep_path.name: _sha256(dep_path)},
        "git": provenance,
    }
    write_json(result, out / "study_statistics.json")
    return result


# ======================================================================
# Runner
# ======================================================================

def run_study(out: Path = OUT_DIR, n_bootstrap: int = 2000, n_jobs: int = 4,
              null_replicates: int = 50) -> Dict[str, Any]:
    """Run every stage and write ``study_summary.json`` and the metadata."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loader_cfg = DataLoaderConfig()
    record = load_sensor_record(loader_cfg)
    weather = load_weather_utc(loader_cfg)
    rain = weather["precipitation"]
    timings: Dict[str, float] = {}

    def timed(name, fn, *args):
        t = time.time()
        res = fn(*args)
        timings[name] = round(time.time() - t, 1)
        logger.info("Stage %s done in %.1f s", name, timings[name])
        return res

    clock = timed("clock", stage_clock, record, weather, out, n_bootstrap)
    eps, ev, hourly, qc = timed("labels", stage_labels, record, rain, out)
    law = timed("controller", stage_controller, record, eps, out)
    fc = timed("forecast", stage_forecast, record, weather, out, n_bootstrap, n_jobs,
               null_replicates)
    dep = timed("departures", stage_departures, record, eps, ev, rain,
                law["law_steady"]["low"], out)
    timed("statistics", stage_statistics, out)

    summary = {
        "clock": clock,
        "labels": {
            "n_episodes": qc["episodes"]["n"],
            "episodes_by_class": qc["episodes"]["by_class"],
            "commanded_hours": qc["commanded_hours"]["n"],
            "commanded_hours_without_delivery": round(
                qc["commanded_hours"]["share_without_delivery"] * qc["commanded_hours"]["n"]),
            "share_commanded_hours_without_delivery": qc["commanded_hours"]["share_without_delivery"],
            "uncommanded_events": qc["uncommanded"]["n_events"],
            "uncommanded_litres": qc["uncommanded"]["litres"],
            "uncommanded_share_of_water": qc["uncommanded"]["share_of_metered_water"],
            "metered_litres_total": qc["metered_litres_total"],
        },
        "controller": {
            "law_steady": law["law_steady"],
            "law_commissioning": law["law_commissioning"],
            "brackets_steady": law["brackets_steady"],
            "fidelity_out_of_sample": law["fidelity_out_of_sample"],
            "departures": law["departures"],
        },
        "forecast": fc,
        "departures": {
            "watchdog": dep["watchdog"],
            "fault_hours_at_or_below_lower_setpoint": dep["fault_hours_at_or_below_lower_setpoint"],
            "wetting": dep["wetting"],
        },
    }
    write_json(summary, out / "study_summary.json")
    write_json({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_provenance(),
        "packages": package_versions(),
        "settings": {"n_bootstrap": n_bootstrap, "null_replicates": null_replicates,
                     "steady_from": STEADY_FROM,
                     "law_split": LAW_SPLIT,
                     "mendeley_utc_offset_hours": loader_cfg.mendeley_utc_offset_hours,
                     "weather_snapshot": loader_cfg.weather_snapshot_csv,
                     "site": {"name": loader_cfg.nasa_power.site_name,
                              "latitude": loader_cfg.nasa_power.latitude,
                              "longitude": loader_cfg.nasa_power.longitude}},
        "timings_s": {**timings, "total": round(time.time() - t0, 1)},
    }, out / "study_metadata.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reworked study.")
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--null-replicates", type=int, default=50,
                        help="re-runs of the forecast benchmark on time-shifted labels (0 skips them)")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--statistics-only", action="store_true",
                        help="only redo the Holm adjustment and the detector intervals "
                             "from the artefacts already in --out")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s")
    warnings.filterwarnings("ignore")
    out = Path(args.out)
    if args.statistics_only:
        stage_statistics(out)
        return
    run_study(out, args.bootstrap, args.jobs, args.null_replicates)
    if not args.no_figures:
        from src.study_figures import make_all
        make_all(out)
    logger.info("Study complete: %s", out)


if __name__ == "__main__":
    main()
