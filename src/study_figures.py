"""Figures of the reworked study, drawn from the written artefacts only.

    python -m src.study_figures            # after python -m src.study

Every figure reads ``data/outputs/study/`` and nothing else, so it can be
redrawn without re-running the analysis.  Colours follow one fixed
categorical order (blue, orange, aqua, yellow); identity is always also
carried by a legend or a direct label.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.forecast import REFERENCE  # noqa: E402

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

QC_COLOURS = {"nominal": SLOT[0], "low_flow": SLOT[1], "no_flow": SLOT[2], "uncommanded": SLOT[3]}
QC_NAMES = {"nominal": "Commanded, nominal flow", "low_flow": "Commanded, low flow",
            "no_flow": "Commanded, no flow", "uncommanded": "Uncommanded delivery"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
        "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 10,
        "axes.titleweight": "semibold", "axes.titlelocation": "left",
    })


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def fig_clock(study: Path, out: Path) -> None:
    scan = pd.read_csv(study / "time_alignment_scan.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=False)
    titles = {"rain": "Moisture rise vs rainfall", "temperature": "Moisture change vs warming"}
    for ax, (check, g) in zip(axes, scan.groupby("check", sort=False)):
        ax.plot(g["lag_h"], g["r"], color=SLOT[0], lw=2, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        lo, hi = g["r"].min(), g["r"].max()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.45 * (hi - lo))
        for k, lab, ha, dx in ((0, "k = 0: UTC\n(dataset record)", "left", 0.25),
                               (-4, "k = −4: UTC−4\n(local time)", "right", -0.25)):
            r = float(g.loc[g["lag_h"] == k, "r"].iloc[0])
            ax.axvline(k, color=AXIS, lw=1, zorder=1)
            ax.text(k + dx, 0.97, f"{lab}\nr = {r:.2f}", transform=ax.get_xaxis_transform(),
                    ha=ha, va="top", fontsize=8, color=INK)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_title(titles[check])
        ax.set_xlabel("Lag k (h): sensor at τ vs weather at τ − k")
        ax.set_xticks(range(-8, 9, 2))
    axes[0].set_ylabel("Pearson r")
    fig.tight_layout()
    _save(fig, out, "fig1_clock_check")


def fig_record(study: Path, out: Path) -> None:
    from src.sensor_record import load_sensor_record
    from src.data_loader import load_weather_utc

    rec = load_sensor_record()
    rain = load_weather_utc()["precipitation"]
    eps = pd.read_csv(study / "label_qc_episodes.csv", parse_dates=["open_time", "close_time"])
    unc = pd.read_csv(study / "label_qc_uncommanded.csv", parse_dates=["start", "end"])
    hourly = pd.read_csv(study / "label_qc_hourly.csv", parse_dates=["hour"])
    law = json.loads((study / "controller_law.json").read_text())
    steady_from = pd.Timestamp(law["steady_from"])

    fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 0.9, 1.6, 1.0], "hspace": 0.18})
    ax = axes[0]
    m = rec.moisture[["timestamp", "soil_moisture"]].copy()
    gap = m["timestamp"].diff() > pd.Timedelta(minutes=60)
    breaks = m[gap].assign(soil_moisture=np.nan)
    breaks["timestamp"] = breaks["timestamp"] - pd.Timedelta(minutes=1)
    m = pd.concat([m, breaks]).sort_values("timestamp")
    ax.plot(m["timestamp"], m["soil_moisture"], color=INK, lw=0.9)
    x0, x1 = m["timestamp"].min(), m["timestamp"].max()
    for (a, b, key) in ((x0, steady_from, "law_commissioning"), (steady_from, x1, "law_steady")):
        for lvl, name in (("low", "L"), ("high", "U")):
            v = law[key][lvl]
            ax.hlines(v, a, b, color=SLOT[0] if lvl == "low" else SLOT[1], lw=1.2)
        box = dict(facecolor="white", edgecolor="none", pad=1.0)
        ax.text(a + pd.Timedelta(hours=10), law[key]["low"] - 0.6, f"L = {law[key]['low']:.2f}",
                ha="left", va="top", fontsize=8, color=INK, bbox=box)
        ax.text(a + pd.Timedelta(hours=10), law[key]["high"] + 0.6, f"U = {law[key]['high']:.2f}",
                ha="left", va="bottom", fontsize=8, color=INK, bbox=box)
    ax.axvline(steady_from, color=AXIS, lw=1)
    ax.text(steady_from + pd.Timedelta(hours=8), 90.5, "steady control →", fontsize=8, color=INK2, va="top")
    ax.text(steady_from - pd.Timedelta(hours=8), 90.5, "← commissioning", fontsize=8, color=INK2,
            va="top", ha="right")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("A  Moisture reading and the identified set points")
    ax.set_ylim(66, 91)

    ax = axes[1]
    for _, e in eps.iterrows():
        ax.barh(1, (e["close_time"] - e["open_time"]) / pd.Timedelta(days=1),
                left=e["open_time"], height=0.6, color=QC_COLOURS[e["qc_class"]], linewidth=0)
    for _, e in unc.iterrows():
        ax.barh(0, max((e["end"] - e["start"]) / pd.Timedelta(days=1), 0.04),
                left=e["start"], height=0.6, color=QC_COLOURS["uncommanded"], linewidth=0)
    ax.set_yticks([0, 1], ["Uncommanded", "Commanded"])
    ax.set_ylim(-0.6, 1.6)
    ax.grid(axis="y", visible=False)
    ax.set_title("B  Commands by flow-meter class, and deliveries without a command")

    ax = axes[2]
    h = hourly.copy()
    kinds = []
    for state in ("nominal", "low_flow", "no_flow"):
        sel = h["state"] == state
        ax.bar(h.loc[sel, "hour"], h.loc[sel, "flow_l"], width=1 / 24, color=QC_COLOURS[state],
               linewidth=0, align="edge")
        kinds.append(state)
    sel = h["uncommanded_l"] > 0
    ax.bar(h.loc[sel, "hour"], h.loc[sel, "uncommanded_l"], width=1 / 24,
           color=QC_COLOURS["uncommanded"], linewidth=0, align="edge")
    ax.set_ylabel("Litres per hour")
    ax.set_title("C  Metered water")
    handles = [plt.Rectangle((0, 0), 1, 1, color=QC_COLOURS[k]) for k in QC_COLOURS]
    fig.legend(handles, [QC_NAMES[k] for k in QC_COLOURS], ncol=4, loc="lower left",
               bbox_to_anchor=(0.07, 0.0), fontsize=8, handlelength=1.2)

    ax = axes[3]
    r = rain[(rain.index >= x0.floor("h")) & (rain.index <= x1)]
    ax.bar(r.index, r.to_numpy(), width=1 / 24, color=INK2, linewidth=0, align="edge")
    ax.set_ylabel("Rain (mm/h)")
    ax.set_title("D  Rainfall (NASA POWER, UTC)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    fig.subplots_adjust(bottom=0.09)
    _save(fig, out, "fig2_record_timeline")


def fig_triggers(study: Path, out: Path) -> None:
    tr = pd.read_csv(study / "controller_transitions.csv", parse_dates=["time"])
    law = json.loads((study / "controller_law.json").read_text())
    steady_from = pd.Timestamp(law["steady_from"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    markers = {"on_law": ("o", True), "early": ("o", False), "late": ("^", True)}
    for kind, col in (("open", SLOT[0]), ("close", SLOT[1])):
        for dep, (mk, filled) in markers.items():
            g = tr[(tr["kind"] == kind) & (tr["departure"] == dep)]
            if g.empty:
                continue
            ax.scatter(g["time"], g["reading"], s=30, marker=mk,
                       facecolor=col if filled else "white", edgecolor=col,
                       linewidth=1.5, zorder=3)
    x0, x1 = tr["time"].min(), tr["time"].max()
    for (a, b, key) in ((x0, steady_from, "law_commissioning"), (steady_from, x1, "law_steady")):
        ax.hlines(law[key]["low"], a, b, color=SLOT[0], lw=1)
        ax.hlines(law[key]["high"], a, b, color=SLOT[1], lw=1)
    ax.axvline(steady_from, color=AXIS, lw=1)
    ax.set_ylabel("Reading at the switch (%)")
    ax.set_title("Every commanded switch against the identified law")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", color=SLOT[0], label="Opening"),
        Line2D([], [], marker="o", ls="", color=SLOT[1], label="Closure"),
        Line2D([], [], marker="o", ls="", markerfacecolor=INK2, markeredgecolor=INK2, label="On the law"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, label="Early (set point not reached)"),
        Line2D([], [], marker="^", ls="", markerfacecolor=INK2, markeredgecolor=INK2, label="Late (crossed a reading earlier)"),
    ]
    ax.legend(handles=handles, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    _save(fig, out, "fig3_controller_switches")


SHOWN_MODELS = [
    ("climatology", "Climatology (no skill)"),
    ("controller_margin", "Law: distance to set point"),
    ("controller_extrapolation", "Law + drying-rate extrapolation"),
    ("logistic_M", "Logistic · moisture"),
    ("logistic_MC", "Logistic · + time of day"),
    ("logistic_MCW", "Logistic · + weather"),
    ("lightgbm_M", "LightGBM · moisture"),
    ("lightgbm_MC", "LightGBM · + time of day"),
    ("lightgbm_MCW", "LightGBM · + weather"),
    ("xgboost_M", "XGBoost · moisture"),
    ("xgboost_MC", "XGBoost · + time of day"),
    ("xgboost_MCW", "XGBoost · + weather"),
    ("lightgbm_CW", "LightGBM · weather + time only"),
]


def fig_forecast(study: Path, out: Path) -> None:
    s = pd.read_csv(study / "forecast_scores.csv")
    s = s[s["subset"] == "all"]
    null_path = study / "forecast_null_summary.csv"
    null = pd.read_csv(null_path) if null_path.exists() else None
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.8), sharey=True)
    names = [n for _, n in SHOWN_MODELS]
    ypos = np.arange(len(SHOWN_MODELS))[::-1]
    for ax, H in zip(axes, sorted(s["horizon"].unique())):
        g = s[s["horizon"] == H].set_index("model")
        for y, (m, _) in zip(ypos, SHOWN_MODELS):
            if m not in g.index:
                continue
            row = g.loc[m]
            col = SLOT[0] if m.startswith("controller") else (INK2 if m in ("climatology", "lightgbm_CW") else SLOT[1])
            ax.hlines(y, row["pr_auc_ci_low"], row["pr_auc_ci_high"], color=col, lw=2)
            ax.plot(row["pr_auc"], y, "o", color=col, ms=6, markeredgecolor="white", markeredgewidth=1.5)
        if null is not None:
            n = null[null["horizon"] == H]
            ax.axvspan(n["null_q025"].min(), n["null_q975"].max(), color=GRID, alpha=0.8, lw=0, zorder=0)
        ref = g.loc[REFERENCE, "pr_auc"]
        ax.axvline(ref, color=SLOT[0], lw=1, alpha=0.5)
        ax.axvline(g.loc["climatology", "prevalence"], color=AXIS, lw=1)
        ax.set_title(f"Within {H} h · prevalence {g.loc['climatology', 'prevalence']:.2f}")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, names)
    fig.supxlabel("PR-AUC of the opening forecast, pooled out-of-fold, with 95 % block-bootstrap interval",
                  fontsize=9, color=INK2, y=0.06)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=c, lw=2, marker="o", label=lab) for c, lab in (
        (SLOT[0], "Identified law"), (SLOT[1], "Learned models"),
        (INK2, "No-skill and weather-only controls"))]
    if null is not None:
        handles.append(Patch(facecolor=GRID, edgecolor="none", label="Time-shifted labels, 95 % range"))
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.55, -0.02),
               fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "fig4_forecast_skill")


def fig_reliability(study: Path, out: Path) -> None:
    rel = pd.read_csv(study / "forecast_reliability.csv")
    s = pd.read_csv(study / "forecast_scores.csv")
    s = s[(s["subset"] == "all")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, H in zip(axes, sorted(rel["horizon"].unique())):
        learned = s[(s["horizon"] == H) & s["model"].str.contains("_")
                    & ~s["model"].str.startswith(("controller", "lightgbm_CW"))]
        best = learned.sort_values("pr_auc", ascending=False)["model"].iloc[0]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
        label = dict(SHOWN_MODELS)
        for m, col, lab in ((REFERENCE, SLOT[0], label[REFERENCE]), (best, SLOT[1], f"Best learned: {label[best]}")):
            g = rel[(rel["horizon"] == H) & (rel["model"] == m)]
            ax.plot(g["p_mean"], g["observed"], color=col, lw=2, marker="o", ms=4,
                    markeredgecolor="white", markeredgewidth=1.5, label=lab)
        ax.set_title(f"Opening within {H} h")
        ax.set_xlabel("Mean forecast probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Observed frequency")
    fig.tight_layout()
    _save(fig, out, "fig5_reliability")


def fig_watchdog(study: Path, out: Path) -> None:
    c = pd.read_csv(study / "departure_watchdog_curve.csv")
    d = json.loads((study / "departure_summary.json").read_text())["watchdog"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(c["wait_min"], c["detection_rate"], color=SLOT[0], lw=2, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=1.5,
            label=f"Faults detected (of {d['n_faults']}), fixed wait")
    ax.plot(c["wait_min"], c["false_alarm_rate"], color=SLOT[1], lw=2, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=1.5,
            label=f"Nominal episodes alarmed (of {d['n_nominal']}), fixed wait")
    # The operating point: each episode waits twice the median response
    # time of the episodes before it, so it sits off the fixed-wait curves.
    w = d["median_wait_min"]
    ax.axvline(w, color=AXIS, lw=1)
    for rate, colour in ((d["detection_rate"], SLOT[0]), (d["false_alarm_rate"], SLOT[1])):
        ax.plot([w], [rate], ls="none", marker="D", ms=7, color=colour,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.plot([], [], ls="none", marker="D", ms=7, color=INK2, markeredgecolor="white",
            label="Wait learned per episode from the probe")
    ax.annotate(f"learned wait, median ≈ {w:.0f} min:\n"
                f"{d['detected']} of {d['n_faults']} faults, "
                f"{d['false_alarms']} of {d['n_nominal']} nominal alarmed",
                (w, 0.9), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xlabel("Watchdog wait W after opening (min)")
    ax.set_ylabel("Share of episodes")
    ax.set_ylim(0, 1)
    ax.set_title("No-response watchdog: detection vs false alarms")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3), fontsize=8)
    _save(fig, out, "fig6_watchdog")


def make_all(study: Path = Path("data/outputs/study")) -> None:
    """Draw every figure into ``<study>/figures``."""
    _style()
    out = study / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_clock(study, out)
    fig_record(study, out)
    fig_triggers(study, out)
    fig_forecast(study, out)
    fig_reliability(study, out)
    fig_watchdog(study, out)


if __name__ == "__main__":
    make_all(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/outputs/study"))
