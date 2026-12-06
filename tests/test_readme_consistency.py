"""The README's numbers must match the artefacts that produce them.

Why this file exists
--------------------
An earlier README quoted nested-CV deltas of −0.001 and −0.033 while the
artefacts said +0.005 and −0.027. Nothing was wrong with the pipeline:
the README had been written against an earlier run and never revisited.
For a study whose central claim is reproducibility, that reads worse than
the arithmetic slip it was, so every figure the README quotes is pinned
here to the file it comes from. A re-run that moves a number fails until
the README is updated with it.

The tests parse the README rather than templating it, so the prose stays
readable and reviewable in a diff. Whitespace is collapsed before
matching, so re-wrapping a paragraph never breaks a pattern. A printed
number passes when it is a correct rounding of the artefact value at the
precision it is printed with: ``0.338`` must be within 0.0005 of the
truth, ``25 537`` within 0.5.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pandas as pd
import pytest

from src.study import detection_intervals, holm_table

README = Path("README.md")
OUTPUTS = Path("data/outputs")
STUDY = OUTPUTS / "study"

#: A signed decimal, as printed (U+2212 for minus).
N = r"([−+\-]?\d+(?:\.\d+)?)"
#: An integer that may be grouped by thousands with spaces ("25 537").
K = r"(\d{1,3}(?: \d{3})+|\d+)"

LEADS = (1, 3, 6)
FAMILIES = ("logistic", "lightgbm", "xgboost")
SETS = ("M", "MC", "MCW")
LEARNED = tuple(f"{f}_{s}" for f in FAMILIES for s in SETS)
TREES = tuple(m for m in LEARNED if not m.startswith("logistic"))
LAW = "controller_margin"
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


# ── Helpers ──────────────────────────────────────────────────────────


def _value(printed: str) -> float:
    return float(printed.replace(" ", "").replace("−", "-").replace("+", ""))


def _rounds_to(printed: str, actual: float, scale: float = 1.0) -> bool:
    """Whether *printed* is a correct rounding of ``actual * scale``."""
    digits = printed.replace(" ", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return abs(_value(printed) - actual * scale) <= 0.5 * 10 ** -decimals + 1e-9


def _groups(text: str, pattern: str) -> List[str]:
    """The groups of the one sentence *pattern* pins, or fail naming it."""
    match = re.search(pattern, text)
    if match is None:
        pytest.fail(
            "README no longer contains the sentence this test pins.\n"
            f"Pattern: {pattern}\n"
            "Restore the claim, or update the test to the new wording."
        )
    return list(match.groups())


def _check(printed: str, actual: float, what: str, scale: float = 1.0) -> None:
    assert _rounds_to(printed, actual, scale), (
        f"README prints {printed} for {what}; the artefact gives "
        f"{actual * scale:.6g}."
    )


def _pct(printed: str, share: float, what: str) -> None:
    _check(printed, share, what, scale=100.0)


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def text() -> str:
    """The README with every run of whitespace collapsed to one space."""
    return re.sub(r"\s+", " ", README.read_text(encoding="utf-8"))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def study() -> SimpleNamespace:
    scores = pd.read_csv(STUDY / "forecast_scores.csv")
    paired = pd.read_csv(STUDY / "forecast_paired.csv")
    departures = _json(STUDY / "departure_summary.json")
    # The adjusted p-values and the intervals are recomputed here from the
    # files they are made from; tests/test_study_statistics.py checks that
    # the written copies agree.
    return SimpleNamespace(
        summary=_json(STUDY / "study_summary.json"),
        clock=_json(STUDY / "time_alignment.json"),
        qc=_json(STUDY / "label_qc_summary.json"),
        law=_json(STUDY / "controller_law.json"),
        departures=departures,
        intervals=detection_intervals(departures),
        metadata=_json(STUDY / "study_metadata.json"),
        design=_json(STUDY / "forecast_design.json"),
        scores=scores[scores["subset"] == "all"].set_index(["horizon", "model"]),
        steady=scores[scores["subset"] == "steady"].set_index(["horizon", "model"]),
        paired=paired,
        holm=holm_table(paired),
        fits=pd.read_csv(STUDY / "forecast_fits.csv"),
        folds=pd.read_csv(STUDY / "forecast_folds.csv"),
        by_qc=pd.read_csv(STUDY / "controller_departures_by_qc.csv"),
        transitions=pd.read_csv(STUDY / "controller_transitions.csv", parse_dates=["time"]),
        episodes=pd.read_csv(STUDY / "label_qc_episodes.csv",
                             parse_dates=["open_time", "close_time"]),
    )


@pytest.fixture(scope="module")
def v1() -> SimpleNamespace:
    results = pd.read_csv(OUTPUTS / "results_summary.csv")
    return SimpleNamespace(
        results=results[results["metric"] == "pr_auc"].set_index("model")["mean"],
        nested=pd.read_csv(OUTPUTS / "nested_cv.csv"),
        ablation=pd.read_csv(OUTPUTS / "ablation.csv").set_index(["feature_set", "model"]),
        onset=pd.read_csv(OUTPUTS / "onset_results.csv").set_index("model"),
        metadata=_json(OUTPUTS / "run_metadata.json"),
    )


# ── 1–3. Findings, data and clock ────────────────────────────────────


class TestClock:
    @pytest.mark.parametrize("check, label", [("rain", "Rain → moisture rise"),
                                              ("temperature", "Warming → reading change")])
    def test_scan_row(self, text, study, check, label) -> None:
        hours, lag, r0, r4, lo, hi = _groups(
            text, rf"\| {re.escape(label)} \| {K} \| {N} h \| {N} \| {N} \| \[{N}, {N}\] \|")
        c = study.clock[check]["contrast_utc_vs_local"]
        assert _value(hours) == c["n_hours"]
        assert _value(lag) == study.clock[check]["peak_lag_h"] == 0
        assert c["lag_a"] == 0 and c["lag_b"] == -4
        _check(r0, c["r_a"], f"{check} r at UTC")
        _check(r4, c["r_b"], f"{check} r at the v1 offset")
        _check(lo, c["ci_low"], f"{check} contrast CI low")
        _check(hi, c["ci_high"], f"{check} contrast CI high")

    def test_only_temperature_excludes_the_old_offset(self, study) -> None:
        """The README says the rain contrast alone is not decisive."""
        assert study.clock["rain"]["contrast_utc_vs_local"]["ci_low"] < 0
        assert study.clock["temperature"]["contrast_utc_vs_local"]["ci_low"] > 0
        assert study.clock["verdict"] == "utc"

    def test_bootstrap_settings(self, text, study) -> None:
        (n,) = _groups(text, rf"24-hour blocks and {K} replicates")
        assert _value(n) == study.metadata["settings"]["n_bootstrap"]
        assert study.design["config"]["block_hours"] == 24
        assert study.metadata["git"]["dirty"] is False, (
            "The study artefacts were produced from uncommitted code; "
            "commit and re-run before quoting them."
        )


# ── 4. Labels ────────────────────────────────────────────────────────


class TestLabelAudit:
    @pytest.mark.parametrize("label, cls", [("nominal", "nominal"), ("low flow", "low_flow"),
                                            ("no flow", "no_flow")])
    def test_class_table(self, text, study, label, cls) -> None:
        n, hours, litres = _groups(
            text, rf"\| {label} \| [^|]+ \| {K} \| {N} \| {K} \|")
        ep = study.qc["episodes"]
        assert _value(n) == ep["by_class"][cls]
        _check(hours, ep["hours_by_class"][cls], f"{cls} hours")
        _check(litres, ep["litres_by_class"][cls], f"{cls} litres")

    def test_episode_counts_in_the_findings(self, text, study) -> None:
        dry, n, low = _groups(
            text, rf"{K} of the {K} commanded episodes delivered almost nothing and {K} more")
        by = study.qc["episodes"]["by_class"]
        assert (_value(dry), _value(n), _value(low)) == (
            by["no_flow"], study.qc["episodes"]["n"], by["low_flow"])

    def test_commanded_hours_without_water(self, text, study) -> None:
        hits = re.findall(rf"{K} of the {K} commanded hours \({N} %\) delivered less than {K} L", text)
        assert len(hits) == 2, "both the findings and §4 state this figure"
        ch = study.qc["commanded_hours"]
        for dry, n, share, litres in hits:
            assert _value(n) == ch["n"]
            assert _value(dry) == round(ch["share_without_delivery"] * ch["n"])
            _pct(share, ch["share_without_delivery"], "share of commanded hours without water")
            assert _value(litres) == study.qc["config"]["hourly_min_delivery_l"]

    def test_uncommanded_water(self, text, study) -> None:
        u = study.qc["uncommanded"]
        litres, share, n = _groups(
            text, rf"Meanwhile {K} L, {N} % of all metered water, arrived in {K} events")
        _check(litres, u["litres"], "uncommanded litres")
        _pct(share, u["share_of_metered_water"], "uncommanded share")
        assert _value(n) == u["n_events"]

        n2, litres2, share2, total, responded = _groups(
            text, rf"registered {K} deliveries with the valve closed, {K} L in all, "
                  rf"which is {N} % of the {K} L metered over the record\. {K} of them")
        assert _value(n2) == u["n_events"] and _value(responded) == u["n_with_moisture_response"]
        _check(litres2, u["litres"], "uncommanded litres")
        _pct(share2, u["share_of_metered_water"], "uncommanded share")
        _check(total, study.qc["metered_litres_total"], "metered total")

    def test_version_one_longest_episode_was_dry(self, text, study, v1) -> None:
        hours, share, litres = _groups(
            text, rf"longest \"irrigation episode\", {K} hours that supplied {N} % of its "
                  rf"positive hours, is two back-to-back commands from 28 August to 2 "
                  rf"September that delivered {K} L")
        big = v1.metadata["episode_dominance"]["largest_episode"]
        assert _value(hours) == big["duration_hours"]
        _pct(share, big["share_of_design_matrix_positives"], "largest-episode share")

        hourly = pd.read_csv("data/processed/merged_hourly.csv", parse_dates=["timestamp"])
        on = hourly["irrigation_event"].fillna(0).astype(int)
        run_id = (on.diff().fillna(on.iloc[0]) != 0).cumsum()
        runs = hourly[on == 1].groupby(run_id[on == 1])["timestamp"].agg(["min", "max", "size"])
        longest = runs.loc[runs["size"].idxmax()]
        assert longest["size"] == big["duration_hours"]
        inside = study.episodes[
            (study.episodes["open_time"] >= longest["min"])
            & (study.episodes["open_time"] < longest["max"] + pd.Timedelta(hours=1))
        ]
        assert len(inside) == 2, "the run is two commands"
        assert set(inside["qc_class"]) == {"no_flow"}
        _check(litres, float(inside["delivered_l"].sum()), "litres in v1's longest run")


# ── 5. Controller ────────────────────────────────────────────────────


class TestController:
    @pytest.mark.parametrize("label, key", [("Commissioning, before 9 August", "law_commissioning"),
                                            ("Steady control, from 9 August", "law_steady")])
    def test_set_points(self, text, study, label, key) -> None:
        low, high = _groups(text, rf"\| {re.escape(label)} \| {N} \| {N} \|")
        _check(low, study.law[key]["low"], f"{key} L")
        _check(high, study.law[key]["high"], f"{key} U")

    def test_steady_set_points_in_the_findings(self, text, study) -> None:
        low, high, band_low, band_high = _groups(
            text, rf"From 9 August it opens at a reading of {N} and closes at {N}, within one "
                  rf"quantisation step of the band of {N} and {N} that the operators set\.")
        _check(low, study.law["law_steady"]["low"], "steady L")
        _check(high, study.law["law_steady"]["high"], "steady U")
        assert study.law["steady_from"].startswith("2022-08-09")
        step = study.law["quantisation_step"]
        assert abs(_value(band_low) - study.law["law_steady"]["low"]) < step
        assert abs(_value(band_high) - study.law["law_steady"]["high"]) < step

    def test_set_point_brackets(self, text, study) -> None:
        (step,) = _groups(text, rf"The probe logs in steps of {N}, so each set point")
        assert _value(step) == study.law["quantisation_step"]
        o_n, o_all, o_level, c_n, c_all, c_level, lo0, lo1, hi0, hi1 = _groups(
            text, rf"In the steady phase the brackets of {K} of the {K} openings contain {N} and "
                  rf"those of {K} of the {K} closures contain {N}, so any configured band with "
                  rf"\*L\* in \[{N}, {N}\) and \*U\* in \({N}, {N}\] reproduces those switches")
        b = study.law["brackets_steady"]
        for key, (n, n_all, level, lo, hi) in (("low", (o_n, o_all, o_level, lo0, lo1)),
                                               ("high", (c_n, c_all, c_level, hi0, hi1))):
            assert (_value(n), _value(n_all)) == (b[key]["consistent"], b[key]["n"])
            _check(level, b[key]["level"], f"bracketed {key} set point")
            assert b[key]["level"] == study.law["law_steady"][key]
            _check(lo, b[key]["interval"][0], f"{key} set point range, lower end")
            _check(hi, b[key]["interval"][1], f"{key} set point range, upper end")
        band_low, band_high = _groups(
            text, rf"The band the operators set in mid-August, {N} and {N} as plotted by")
        assert b["low"]["interval"][0] <= _value(band_low) < b["low"]["interval"][1]
        assert b["high"]["interval"][0] < _value(band_high) <= b["high"]["interval"][1]

    def test_closure_overshoot(self, text, study) -> None:
        median, steps = _groups(
            text, rf"the on-law closures of the steady phase were logged at a median of {N}, "
                  rf"(\w+) steps above \*U\*")
        t = study.transitions
        on = t[(t["phase"] == "steady") & (t["kind"] == "close") & (t["departure"] == "on_law")]
        _check(median, float(on["reading"].median()), "median on-law closure reading")
        words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        excess = (on["reading"].median() - study.law["law_steady"]["high"]) / study.law["quantisation_step"]
        assert words[steps] == round(excess)

    @pytest.mark.parametrize("label, kind", [("Openings", "open"), ("Closures", "close")])
    def test_departure_table(self, text, study, label, kind) -> None:
        on, early, late = _groups(text, rf"\| {label} \| {K} \| {K} \| {K} \|")
        d = study.law["departures"]["steady"][kind]
        assert (_value(on), _value(early), _value(late)) == (
            d.get("on_law", 0), d.get("early", 0), d.get("late", 0))

    def test_findings_counts(self, text, study) -> None:
        opens_on, opens, closes_on, closes, dry, dry_n = _groups(
            text, rf"{K} of {K} openings and {K} of {K} closures follow the law, and {K} of the "
                  rf"{K} dry-line episodes were closed early")
        d = study.law["departures"]["steady"]
        assert _value(opens_on) == d["open"]["on_law"]
        assert _value(opens) == sum(d["open"].values())
        assert _value(closes_on) == d["close"]["on_law"]
        assert _value(closes) == sum(d["close"].values())
        q = study.by_qc[(study.by_qc["kind"] == "close") & (study.by_qc["qc_class"] == "no_flow")]
        assert _value(dry) == int(q["early"].iloc[0])
        assert _value(dry_n) == int(q[["early", "late", "on_law"]].sum(axis=1).iloc[0])

    def test_early_closures_by_class(self, text, study) -> None:
        dry, dry_n = _groups(
            text, rf"In the steady phase {K} of the {K} no-flow episodes were closed early, and "
                  rf"no low-flow or nominal one was")
        c = study.by_qc[study.by_qc["kind"] == "close"].set_index("qc_class")
        total = c[["early", "late", "on_law"]].sum(axis=1)
        assert (_value(dry), _value(dry_n)) == (c.loc["no_flow", "early"], total["no_flow"])
        assert c.loc["low_flow", "early"] == 0 and c.loc["nominal", "early"] == 0

    def test_rain_closure(self, text, study) -> None:
        before, after = _groups(
            text, rf"The seventh no-flow episode was closed on the law on 2 September, when rain "
                  rf"lifted the reading from {N} to {N} between two readings")
        t = study.transitions
        row = t[(t["phase"] == "steady") & (t["kind"] == "close") & (t["qc_class"] == "no_flow")
                & (t["departure"] == "on_law")]
        assert len(row) == 1
        assert row["time"].iloc[0].strftime("%Y-%m-%d") == "2022-09-02"
        _check(before, row["previous_reading"].iloc[0], "reading before the rain closure")
        _check(after, row["reading"].iloc[0], "reading at the rain closure")

    def test_commissioning_openings(self, text, study) -> None:
        (n,) = _groups(text, rf"every one of the {K} openings fired above the steady")
        d = study.law["departures"]["commissioning"]["open"]
        assert _value(n) == d.get("early", 0) == sum(d.values())

    def test_out_of_sample_emulation(self, text, study) -> None:
        agree, kappa, matched, actual, error = _groups(
            text, rf"agrees with the logged valve state {N} % of the time \(Cohen's κ = {N}\) "
                  rf"and reproduces {K} of the {K} openings, with a median timing error of {N} min")
        f = study.law["fidelity_out_of_sample"]
        assert f["from"].startswith("2022-08-25")
        _pct(agree, f["state_agreement"], "state agreement")
        _check(kappa, f["cohen_kappa"], "Cohen's kappa")
        assert (_value(matched), _value(actual)) == (f["open_matched"], f["open_n_actual"])
        _check(error, f["open_median_abs_error_min"], "opening timing error")

    def test_out_of_sample_misses(self, text, study) -> None:
        missed, reopened, gap_lo, gap_hi = _groups(
            text, rf"Of the {K} openings it misses, {K} reopen a dry line {K} to {K} min after "
                  rf"an early closure")
        rest, level, lowered, still, lead_lo, lead_hi = _groups(
            text, rf"and {K} come on 15 and 16 September, when the logged openings fire at {N} "
                  rf"and below: the operators lowered \*L\* to {N} on 15 September "
                  rf"\(Orihuela et al\., 2025, Fig\. 9\), and the emulated law, still at {N}, "
                  rf"opens {N} to {N} h earlier")
        f = study.law["fidelity_out_of_sample"]
        miss = pd.to_datetime(pd.Series(f["open_unmatched_actual"]))
        assert _value(missed) == len(miss) == f["open_n_actual"] - f["open_matched"]
        t = study.transitions.sort_values("time")
        closes = t[t["kind"] == "close"]
        reading = t[t["kind"] == "open"].set_index("time")["reading"]
        gaps, others = [], []
        for m in miss:
            prev = closes[closes["time"] < m].iloc[-1]
            if prev["departure"] == "early":
                gaps.append((m - prev["time"]).total_seconds() / 60)
            else:
                others.append(m)
        assert _value(reopened) == len(gaps)
        _check(gap_lo, min(gaps), "shortest wait before a missed reopening")
        _check(gap_hi, max(gaps), "longest wait before a missed reopening")
        assert _value(rest) == len(others)
        assert {o.strftime("%Y-%m-%d") for o in others} == {"2022-09-15", "2022-09-16"}
        top = float(reading.loc[others].max())
        _check(level, top, "highest reading at the late-September openings")
        law_low = study.law["law_identified_before"]["low"]
        _check(still, law_low, "lower set point of the emulated law")
        assert top <= _value(lowered) < law_low
        sim = pd.to_datetime(pd.Series(f["open_unmatched_simulated"]))
        leads = [(o - sim[sim < o].max()).total_seconds() / 3600 for o in others]
        _check(lead_lo, min(leads), "shortest lead of the emulated openings")
        _check(lead_hi, max(leads), "longest lead of the emulated openings")


# ── 6. Forecast ──────────────────────────────────────────────────────


class TestForecast:
    @pytest.mark.parametrize("H", LEADS)
    def test_results_table(self, text, study, H) -> None:
        (n, pos, prev, clim, law, law_lo, law_hi, best, best_pr,
         diff, d_lo, d_hi, p) = _groups(
            text, rf"\| {H} h \| {K} \| {K} \({N} %\) \| {N} \| {N} \[{N}, {N}\] \| `(\w+)` \| "
                  rf"{N} \| {N} \[{N}, {N}\] \| {N} \|")
        f = study.summary["forecast"][f"H{H}"]
        row = study.scores.loc[(H, "climatology")]
        assert _value(n) == row["n"] and _value(pos) == row["n_positive"]
        _pct(prev, f["prevalence"], f"prevalence at {H} h")
        _check(clim, f["climatology_pr_auc"], f"climatology at {H} h")
        _check(law, f["reference_pr_auc"], f"law PR-AUC at {H} h")
        _check(law_lo, f["reference_pr_auc_ci"][0], f"law CI low at {H} h")
        _check(law_hi, f["reference_pr_auc_ci"][1], f"law CI high at {H} h")
        assert best == f["best_learned"]
        _check(best_pr, f["best_learned_pr_auc"], f"best learned PR-AUC at {H} h")
        _check(diff, f["best_learned_minus_reference"], f"learned − law at {H} h")
        _check(d_lo, f["best_learned_minus_reference_ci"][0], f"difference CI low at {H} h")
        _check(d_hi, f["best_learned_minus_reference_ci"][1], f"difference CI high at {H} h")
        _check(p, f["best_learned_minus_reference_p"], f"p at {H} h")

    def test_headline_in_the_findings(self, text, study) -> None:
        laws = _groups(text, rf"the law reaches PR-AUC {N}, {N} and {N} at 1, 3 and 6 h")
        gaps = _groups(text, rf"model at each lead scores {N}, {N} and {N} lower")
        for H, law, gap in zip(LEADS, laws, gaps):
            f = study.summary["forecast"][f"H{H}"]
            _check(law, f["reference_pr_auc"], f"law PR-AUC at {H} h")
            _check(gap, -f["best_learned_minus_reference"], f"gap to the law at {H} h")

    def test_holm_in_the_findings(self, text, study) -> None:
        kept, total = _groups(
            text, r"every tree ensemble scores lower than the law, though only (\w+) of those "
                  r"(\w+) contrasts stay significant after Holm's adjustment")
        trees = self._tree_contrasts(study)
        assert (WORDS[kept], WORDS[total]) == ((trees["p_holm"] < 0.05).sum(), len(trees))

    def test_no_learned_model_beats_the_law(self, study) -> None:
        for H in LEADS:
            law = study.scores.loc[(H, LAW), "pr_auc"]
            for model in LEARNED:
                assert study.scores.loc[(H, model), "pr_auc"] < law, (H, model)
            assert study.steady.loc[(H, LAW), "pr_auc"] > max(
                study.steady.loc[(H, m), "pr_auc"] for m in LEARNED), H

    @staticmethod
    def _tree_contrasts(study) -> pd.DataFrame:
        """The twelve tree-vs-law PR-AUC contrasts at 3 and 6 h, Holm-adjusted."""
        h = study.holm
        return h[(h["holm_family"] == "learned_vs_law") & (h["metric"] == "pr_auc")
                 & h["model_a"].isin(TREES) & h["horizon"].isin([3, 6])]

    def test_trees_score_lower_at_three_and_six_hours(self, text, study) -> None:
        (bound,) = _groups(
            text, rf"tree-ensemble variants score lower \(paired bootstrap, unadjusted \*p\* ≤ {N}\)")
        vs = study.paired[(study.paired["model_b"] == LAW) & (study.paired["metric"] == "pr_auc")
                          & study.paired["model_a"].isin(TREES) & study.paired["horizon"].isin([3, 6])]
        assert len(vs) == 2 * len(TREES)
        assert (vs["ci_high"] < 0).all() and (vs["p_value"] < 0.05).all()
        _check(bound, float(vs["p_value"].max()), "largest p of the tree-vs-law contrasts")

    def test_holm_families(self, text, study) -> None:
        law_n, fs_n = _groups(
            text, rf"the {K} learned-versus-law contrasts \(nine learners at three leads\) and "
                  rf"the {K} feature-set contrasts")
        sizes = study.holm.groupby(["holm_family", "metric"]).size()
        assert set(sizes.loc["learned_vs_law"]) == {_value(law_n)} == {len(LEARNED) * len(LEADS)}
        assert set(sizes.loc["feature_set"]) == {_value(fs_n)}

    def test_holm_keeps_two_tree_contrasts(self, text, study) -> None:
        (size, kept, total, first, second, lead, p_kept, p_third, third,
         third_lead) = _groups(
            text, rf"Holm's adjustment over the {K} learned-versus-law contrasts keeps (\w+) of "
                  rf"these (\w+) below 0\.05 \(`(\w+)` and `(\w+)` at {K} h, adjusted \*p\* = "
                  rf"{N}\) and leaves a third at {N} \(`(\w+)` at {K} h\)")
        h = study.holm
        law = h[(h["holm_family"] == "learned_vs_law") & (h["metric"] == "pr_auc")]
        assert _value(size) == len(law)
        trees = self._tree_contrasts(study).sort_values(["p_holm", "model_a"])
        held = trees[trees["p_holm"] < 0.05]
        assert (WORDS[kept], WORDS[total]) == (len(held), len(trees)) == (2, 12)
        assert (law["p_holm"] < 0.05).sum() == len(held), "another learner survives Holm"
        assert set(held["model_a"]) == {first, second}
        assert set(held["horizon"]) == {_value(lead)}
        for p in held["p_holm"]:
            _check(p_kept, p, "Holm-adjusted p of a surviving contrast")
        nxt = trees.iloc[len(held)]
        assert (nxt["model_a"], nxt["horizon"]) == (third, _value(third_lead))
        assert nxt["p_holm"] >= 0.05
        _check(p_third, nxt["p_holm"], "Holm-adjusted p of the third contrast")

    def test_the_only_learned_advantage_is_calibration_at_six_hours(self, text, study) -> None:
        diff, lo, hi, p_adj = _groups(
            text, rf"`logistic_MC` has the lower Brier score \({N}, 95 % CI \[{N}, {N}\]\), and "
                  rf"it does not survive the same adjustment \(adjusted \*p\* = {N}\)")
        vs = study.paired[(study.paired["model_b"] == LAW) & study.paired["model_a"].isin(LEARNED)]
        better_pr = vs[(vs["metric"] == "pr_auc") & (vs["ci_low"] > 0)]
        better_brier = vs[(vs["metric"] == "brier") & (vs["ci_high"] < 0)]
        assert better_pr.empty
        assert list(zip(better_brier["horizon"], better_brier["model_a"])) == [(6, "logistic_MC")]
        row = better_brier.iloc[0]
        _check(diff, row["diff"], "Brier difference")
        _check(lo, row["ci_low"], "Brier CI low")
        _check(hi, row["ci_high"], "Brier CI high")
        h = study.holm
        p_holm = h.loc[(h["holm_family"] == "learned_vs_law") & (h["metric"] == "brier")
                       & (h["horizon"] == 6) & (h["model_a"] == "logistic_MC"), "p_holm"].item()
        assert p_holm >= 0.05
        _check(p_adj, p_holm, "Holm-adjusted p of the Brier advantage")

    def test_weather_contrasts(self, text, study) -> None:
        lo, hi = _groups(text, rf"changes PR-AUC by {N} to {N} across the three learners")
        contrasts = [c for H in LEADS for c in study.summary["forecast"][f"H{H}"]["weather_contrasts"]]
        assert len(contrasts) == 9
        assert all(c["ci_low"] < 0 < c["ci_high"] for c in contrasts), "a contrast is significant"
        _check(lo, min(c["diff"] for c in contrasts), "smallest weather contrast")
        _check(hi, max(c["diff"] for c in contrasts), "largest weather contrast")

    def test_weather_only_control(self, text, study) -> None:
        groups = _groups(
            text, rf"Weather and time of day alone score {N}, {N} and {N}, against "
                  rf"climatology's {N}, {N} and {N}")
        for H, wx, clim in zip(LEADS, groups[:3], groups[3:]):
            f = study.summary["forecast"][f"H{H}"]
            _check(wx, f["weather_only_pr_auc"], f"weather-only PR-AUC at {H} h")
            _check(clim, f["climatology_pr_auc"], f"climatology at {H} h")

    def test_event_scores(self, text, study) -> None:
        (n,) = _groups(text, rf"The test period holds {K} openings")
        law = _groups(text, rf"the law warns of {N} %, {N} % and {N} % of them at 1, 3 and 6 h, "
                            rf"with {N}, {N} and {N} false alarms per 24 decision hours")
        best = _groups(text, rf"warn of more openings, {N} %, {N} % and {N} %, .*? false alarms "
                             rf"\({N}, {N} and {N}\)")
        for k, H in enumerate(LEADS):
            r = study.scores.loc[(H, LAW)]
            b = study.scores.loc[(H, study.summary["forecast"][f"H{H}"]["best_learned"])]
            assert _value(n) == r["n_events"] == b["n_events"]
            _pct(law[k], r["event_recall"], f"law event recall at {H} h")
            _check(law[3 + k], r["false_alarms_per_day"], f"law false alarms at {H} h")
            _pct(best[k], b["event_recall"], f"best learned event recall at {H} h")
            _check(best[3 + k], b["false_alarms_per_day"], f"best learned false alarms at {H} h")
            assert 2.5 <= b["false_alarms_per_day"] / r["false_alarms_per_day"] <= 6.5

    def test_training_positives(self, text, study) -> None:
        lo, hi = _groups(text, rf"At 1 h the learned models train on {K} to {K} positive hours")
        fits = study.fits[(study.fits["horizon"] == 1) & study.fits["model"].isin(LEARNED)]
        assert (_value(lo), _value(hi)) == (fits["train_positives"].min(), fits["train_positives"].max())

    def test_fold_count(self, text, study) -> None:
        words = {"Seven": 7, "Six": 6, "Eight": 8}
        (count,) = _groups(text, r"(\w+) weekly test blocks from 1 August")
        assert words.get(count) == len(study.folds)


class TestNegativeControl:
    def test_null_control(self, text, study) -> None:
        (reps,) = _groups(text, rf"re-run {K} times on labels rolled circularly in time")
        lo, hi = _groups(text, rf"median excess of PR-AUC over prevalence {N} to {N}")
        largest = _groups(text, rf"reaches on shifted labels is {N}, {N} and {N} at 1, 3 and 6 h, "
                                rf"against real scores of at least {N}, {N} and {N}")
        (p,) = _groups(text, rf"each has p = {N} on the excess over prevalence")
        prev = _groups(text, rf"makes the test hours rarer \({N}, {N} and {N} against {N}, {N} and {N}\)")
        summary = pd.read_csv(STUDY / "forecast_null_summary.csv")
        fitted = summary[~summary["model"].isin(["climatology", "lightgbm_CW"])]
        floor = 1 / (_value(reps) + 1)  # the CSV keeps six significant digits
        assert ((fitted["p_value_excess"] - floor).abs() < 1e-6).all(), "a fitted model reaches its null"
        _check(p, floor, "smallest attainable p-value")
        for k, H in enumerate(LEADS):
            f = study.summary["forecast"][f"H{H}"]
            nc = f["null_control"]
            assert nc["n_replicates"] == _value(reps)
            _check(largest[k], nc["law_and_learned_largest_null_pr_auc"], f"largest null PR-AUC at {H} h")
            _check(largest[3 + k], nc["law_and_learned_smallest_real_pr_auc"], f"smallest real PR-AUC at {H} h")
            _check(prev[k], nc["null_prevalence_median"], f"null prevalence at {H} h")
            _check(prev[3 + k], f["prevalence"], f"test prevalence at {H} h")
        ranges = [study.summary["forecast"][f"H{H}"]["null_control"]["null_excess_median_range"] for H in LEADS]
        _check(lo, min(r[0] for r in ranges), "lowest median null excess")
        _check(hi, max(r[1] for r in ranges), "highest median null excess")


# ── 7. Departures ────────────────────────────────────────────────────


class TestDepartures:
    def test_watchdog(self, text, study) -> None:
        w = study.departures["watchdog"]
        cfg = study.departures["config"]
        default, history, median = _groups(
            text, rf"\({K} min until (\w+) responses have been seen\).*? its median is {K} min")
        assert _value(default) == cfg["default_wait_min"]
        assert {"five": 5}.get(history) == cfg["min_history"]
        _check(median, w["median_wait_min"], "median wait")
        (det, n, share, lo, hi, dry, low, low_n, fa, nom, fa_share, fa_lo,
         fa_hi) = _groups(
            text, rf"detects {K} of the {K} faulty episodes \({N} %, 95 % Wilson interval {N} to "
                  rf"{N} %\): all {K} no-flow episodes that stayed open longer than their wait, "
                  rf"and {K} of the {K} such low-flow ones\. It alarms on {K} of the {K} nominal "
                  rf"episodes \({N} %, {N} to {N} %\)")
        c = w["by_class"]
        assert (_value(det), _value(n)) == (w["detected"], w["n_faults"])
        assert _value(dry) == c["no_flow"]["alarms"] == c["no_flow"]["eligible"]
        assert (_value(low), _value(low_n)) == (c["low_flow"]["alarms"], c["low_flow"]["eligible"])
        assert (_value(fa), _value(nom)) == (w["false_alarms"], w["n_nominal"])
        for (s, l, u), key, (k, m) in (
                ((share, lo, hi), "watchdog_faults_detected", (det, n)),
                ((fa_share, fa_lo, fa_hi), "watchdog_alarms_on_nominal", (fa, nom))):
            ci = study.intervals[key]
            assert (ci["successes"], ci["n"]) == (_value(k), _value(m)), key
            _pct(s, ci["share"], key)
            _pct(l, ci["ci_low"], f"{key} interval low")
            _pct(u, ci["ci_high"], f"{key} interval high")
        hours, after, below = _groups(
            text, rf"were open for {N} h, of which {N} h came after the alarm would have fired, "
                  rf"and the reading sat at or below the lower set point for {N} h")
        _check(hours, w["fault_hours"], "fault hours")
        _check(after, w["avoidable_fault_hours"], "fault hours after the alarm")
        _check(below, study.departures["fault_hours_at_or_below_lower_setpoint"], "hours below L")

    def test_watchdog_in_the_findings(self, text, study) -> None:
        w = study.departures["watchdog"]
        det, n, dry, fa, nom = _groups(
            text, rf"detects {K} of the {K} faulty episodes, including all {K} dry-line episodes "
                  rf"that ran past its wait, and alarms on {K} of the {K} nominal ones")
        assert (_value(det), _value(n), _value(dry)) == (
            w["detected"], w["n_faults"], w["by_class"]["no_flow"]["alarms"])
        assert (_value(fa), _value(nom)) == (w["false_alarms"], w["n_nominal"])

    def test_wetting_detector(self, text, study) -> None:
        wt = study.departures["wetting"]
        cfg = study.departures["config"]
        window, guard = _groups(
            text, rf"rises by two steps within {K} min, except in the {K} min after a commanded")
        assert _value(window) == cfg["wetting_window_min"] and cfg["wetting_steps"] == 2
        assert _value(guard) == cfg["guard_after_close_min"]
        (n, resp, det, recall, r_lo, r_hi, l_det, l_tot, minutes) = _groups(
            text, rf"Of the {K} uncommanded deliveries, {K} reached the probe, and the detector "
                  rf"finds {K} of those \({N} %, 95 % Wilson interval {N} to {N} %\), carrying "
                  rf"{K} of the {K} L, with a median of {K} min")
        assert (_value(n), _value(resp), _value(det)) == (
            wt["n_uncommanded_events"], wt["n_with_moisture_response"], wt["detected_responding"])
        assert wt["detected_all"] == wt["detected_responding"]
        _pct(recall, wt["recall_responding"], "wetting recall")
        ci = study.intervals["wetting_detected_of_responding"]
        assert (ci["successes"], ci["n"]) == (wt["detected_responding"],
                                             wt["n_with_moisture_response"])
        _pct(r_lo, ci["ci_low"], "wetting recall interval low")
        _pct(r_hi, ci["ci_high"], "wetting recall interval high")
        _check(l_det, wt["litres_detected"], "litres detected")
        _check(l_tot, wt["litres_total"], "uncommanded litres")
        _check(minutes, wt["median_minutes_to_alarm"], "minutes to alarm")
        alarms, metered, rain, none, per_day = _groups(
            text, rf"It raises {K} alarms: {K} explained by metered water, {K} by rain and {K} by "
                  rf"neither, which is {N} unexplained alarms per day")
        e = wt["alarms_by_explanation"]
        assert (_value(alarms), _value(metered), _value(rain), _value(none)) == (
            wt["n_alarms"], e.get("metered", 0), e.get("rain", 0), e.get("none", 0))
        _check(per_day, wt["unexplained_alarms_per_day"], "unexplained alarms per day")

    def test_wetting_in_the_findings(self, text, study) -> None:
        wt = study.departures["wetting"]
        det, resp, per_day = _groups(
            text, rf"finds {K} of the {K} uncommanded deliveries that reached the probe, with {N} "
                  rf"unexplained alarms per day")
        assert (_value(det), _value(resp)) == (wt["detected_responding"], wt["n_with_moisture_response"])
        _check(per_day, wt["unexplained_alarms_per_day"], "unexplained alarms per day")


# ── 9. Version 1 on the UTC clock ────────────────────────────────────


class TestVersionOne:
    @pytest.mark.parametrize("label, model", [("Moisture threshold", "moisture_threshold"),
                                              ("Logistic regression", "logistic"),
                                              ("XGBoost", "xgboost"), ("LightGBM", "lightgbm")])
    def test_rerun_column(self, text, v1, label, model) -> None:
        _, utc = _groups(text, rf"\| {label} \| {N} \| {N} \|")
        _check(utc, v1.results[model], f"version 1 PR-AUC of {model}")

    def test_the_rule_does_not_read_weather(self, text, v1) -> None:
        """Its PR-AUC must be the same under both clocks."""
        shifted, utc = _groups(text, r"\| Moisture threshold \| " + N + r" \| " + N + r" \|")
        assert shifted == utc

    def test_nested_cv_deltas(self, text, v1) -> None:
        xgb, lgbm = _groups(text, rf"Nested cross-validation moves PR-AUC by {N} \(XGBoost\) and "
                                  rf"{N} \(LightGBM\)")
        for printed, model in ((xgb, "xgboost"), (lgbm, "lightgbm")):
            tuned = float(v1.nested[v1.nested["model"] == model]["pr_auc"].mean())
            delta = tuned - v1.results[model]
            _check(printed, delta, f"nested-CV delta of {model}")
            assert (_value(printed) >= 0) == (delta >= 0), "the sign inverts the argument"
            assert tuned < v1.results["moisture_threshold"]

    def test_weather_ablation(self, text, v1) -> None:
        la, lb, xa, xb = _groups(
            text, rf"lowers logistic regression's PR-AUC from {N} to {N} and leaves XGBoost at "
                  rf"{N} → {N}")
        ab = v1.ablation
        _check(la, ab.loc[("A", "logistic"), "pr_auc_mean"], "logistic set A")
        _check(lb, ab.loc[("B", "logistic"), "pr_auc_mean"], "logistic set B")
        _check(xa, ab.loc[("A", "xgboost"), "pr_auc_mean"], "xgboost set A")
        _check(xb, ab.loc[("B", "xgboost"), "pr_auc_mean"], "xgboost set B")
        lo, hi = _groups(text, rf"Weather alone sits at ROC-AUC {N}–{N}")
        e = ab.loc["E", "roc_auc_mean"]
        _check(lo, e.min(), "weather-only ROC-AUC low")
        _check(hi, e.max(), "weather-only ROC-AUC high")

    def test_onset(self, text, v1) -> None:
        best, no_skill = _groups(text, rf"the threshold rule scores PR-AUC {N} against a no-skill {N}")
        assert v1.onset["pr_auc_mean"].idxmax() == "moisture_threshold"
        _check(best, v1.onset["pr_auc_mean"].max(), "best onset PR-AUC")
        _check(no_skill, v1.onset.loc["majority", "pr_auc_mean"], "onset no-skill")

    def test_design_matrix(self, text, v1) -> None:
        n, rate, hours, share = _groups(
            text, rf"The design matrix is {K} hours with a positive rate of {N}, and its "
                  rf"{K}-hour dry-line run supplies {N} % of the positive hours")
        d = v1.metadata["dataset"]
        big = v1.metadata["episode_dominance"]["largest_episode"]
        assert _value(n) == d["n_rows"]
        _check(rate, d["positive_rate"], "positive rate")
        assert _value(hours) == big["duration_hours"]
        _pct(share, big["share_of_design_matrix_positives"], "largest-episode share")

    def test_rerun_recorded_a_clean_commit(self, v1) -> None:
        assert v1.metadata["git"]["dirty"] is False


# ── The suite itself ─────────────────────────────────────────────────


def test_test_count(text) -> None:
    """Both places that advertise the suite size must match what pytest collects."""
    claims = {int(n) for n in re.findall(r"pytest -q # ([0-9]+) tests", text)}
    claims |= {int(n) for n in re.findall(r"tests/ ([0-9]+) tests,", text)}
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider"],
        capture_output=True, text=True, check=False,
    ).stdout
    match = re.search(r"([0-9]+) tests collected", collected)
    if match is None:
        pytest.skip("could not determine the collected test count")
    assert claims == {int(match.group(1))}
