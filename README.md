# Reading an Irrigation Controller from Its Sensor Record

**Set-point identification, onset forecasting and probe-only fault detection on an open drip-irrigation IoT dataset**

A soil-moisture probe, a valve relay and a flow meter logged a drip-irrigated
strawberry field in Itauguá, Paraguay, from 12 July to 16 September 2022
([Mendeley Data, doi:10.17632/cjb4vy4mzj.3](https://data.mendeley.com/datasets/cjb4vy4mzj/3)).
The valve in that field is switched by an on/off controller reading the probe:
it opens when the reading falls to a lower set point and closes when it climbs
to an upper one. This repository studies the record as what it is, a
controlled system, and asks five questions of it.

| | Question | Answered by |
|:-:|:--|:--|
| 1 | Which clock are the sensor timestamps on? | `src/time_alignment.py` |
| 2 | Did each valve command deliver water, and did water arrive without one? | `src/label_qc.py` |
| 3 | What law does the controller follow, and where does the record depart from it? | `src/controller.py` |
| 4 | Can a learned model forecast the next opening, 1, 3 or 6 h ahead, better than the controller's own law? | `src/forecast.py`, `src/evaluation.py` |
| 5 | Can the probe alone tell that a watering failed, or that water arrived without a command? | `src/departure.py` |

`python -m src.study` answers all five and writes every table and figure to
`data/outputs/study/`; the file names in §3–§7 are relative to that folder.
Every result quoted in this README is read from `data/outputs/`, and
`tests/test_readme_consistency.py` fails if one of them disagrees with the
file it comes from.

This is version 2 of the study. Version 1 forecast whether the valve would be
open in the next hour, with gradient-boosted trees and weather features. It
still runs, and §9 explains what changed and why its question is superseded.

---

## 1. Findings

1. **The sensor clock is UTC**, as the dataset record states. Version 1
   treated the timestamps as Paraguayan local time and so placed every sensor
   row four hours late against the weather. Two lag scans against the weather
   both peak at zero lag (§3).
2. **A valve command is not an irrigation.** By the flow meter, 10 of the 59
   commanded episodes delivered almost nothing and 8 more ran at a degraded
   rate: 238 of the 333 commanded hours (71.5 %) delivered less than 20 L.
   Meanwhile 25 537 L, 32.1 % of all metered water, arrived in 35 events with
   the valve closed (§4).
3. **The controller follows a hysteresis law until something overrides it.**
   From 9 August it opens at a reading of 70.61 and closes at 76.33, within one
   quantisation step of the band of 71 and 76 that the operators set. In that
   phase 39 of 43 openings and 37 of 43 closures follow the law, and 6 of the 7
   dry-line episodes were closed early, before the probe reached the upper set
   point (§5).
4. **No learned model ranks coming openings better than the law.** With the
   same in-fold calibration and alarm threshold for every model, the law
   reaches PR-AUC 0.338, 0.641 and 0.782 at 1, 3 and 6 h. The best learned
   model at each lead scores 0.032, 0.076 and 0.038 lower, and at 3 h and 6 h
   every tree ensemble scores lower than the law, though only two of those
   twelve contrasts stay significant after Holm's adjustment. Weather adds
   nothing at any lead, and weather alone scores at climatology. On labels
   shifted in time every model falls to the no-skill level (§6).
5. **The probe alone catches dry-line faults within about an hour, and most
   uncommanded watering within about half an hour.** A watchdog that waits
   twice the usual response time detects 12 of the 18 faulty episodes,
   including all 8 dry-line episodes that ran past its wait, and alarms on 4 of
   the 41 nominal ones. A wetting detector finds 22 of the 24 uncommanded
   deliveries that reached the probe, with 0.09 unexplained alarms per day
   (§7).

---

## 2. Data and time base

| | |
|:--|:--|
| Sensor data | Mendeley Data, [doi:10.17632/cjb4vy4mzj.3](https://data.mendeley.com/datasets/cjb4vy4mzj/3), CC BY 4.0: soil moisture about every 20 min (quantised in steps of 0.41), relay state and cumulative flow about every 5 min |
| Site | Itauguá, Central Department, Paraguay (−25.38, −57.35), strawberry field; the deployment is described by Orihuela et al. (2025), *J. Irrig. Drain. Eng.*, [doi:10.1061/JIDEDH.IRENG-10124](https://doi.org/10.1061/JIDEDH.IRENG-10124) |
| Period | 2022-07-12 → 2022-09-16, UTC |
| Weather | NASA POWER hourly for the site (MERRA-2 reanalysis; irradiance from CERES satellite estimates), requested in UTC and frozen as a snapshot in `data/raw/` |

The study reads each series at its own sampling (`src/sensor_record.py`).
Logging gaps stay explicit rather than being interpolated, and a decision hour
that the record cannot label is dropped, not imputed. Sources, licences and
the time convention are documented in `data_provenance.yaml`.

---

## 3. The clock check

Version 1 added four hours to every sensor timestamp, and its safeguard, the
diurnal peak of NASA irradiance, could not notice the error, because NASA
POWER is served in UTC whatever the sensor clock does. A check that can decide
the question has to use the sensor series. `src/time_alignment.py` runs two,
each correlating the sensor response at recorded time τ with the weather at
UTC time τ − *k*, so that a clock running at UTC + *o* peaks at *k* = *o*:

* **Rain.** Hourly moisture rises against hourly NASA rainfall, in hours
  untouched by metered water.
* **Temperature.** Capacitive probes read slightly higher as the soil warms.
  In quiet hours, with no water and no command, hourly changes in the reading
  track hourly changes in air temperature.

| Check | Hours | Peak lag | *r* at UTC (*k* = 0) | *r* at the version 1 offset (*k* = −4) | Difference, 95 % CI |
|:--|--:|--:|--:|--:|:--|
| Rain → moisture rise | 1 138 | 0 h | 0.132 | 0.055 | [−0.045, 0.174] |
| Warming → reading change | 397 | 0 h | 0.224 | −0.009 | [0.154, 0.365] |

Both scans peak at zero lag. The rain contrast alone does not exclude the old
offset, but the temperature contrast does. Intervals come from a 24-hour
moving-block bootstrap. Figure: `figures/fig1_clock_check.png`.

---

## 4. What the flow meter says about the labels

The relay logs commands, not water. `src/label_qc.py` audits every commanded
episode against the meter, by its mean delivery rate over the hours it was
logged:

| Class | Rule | Episodes | Hours commanded | Litres |
|:--|:--|--:|--:|--:|
| nominal | ≥ 350 L/h | 41 | 51.4 | 41 026 |
| low flow | 30–350 L/h | 8 | 47.6 | 7 050 |
| no flow | < 30 L/h | 10 | 260.0 | 508 |

238 of the 333 commanded hours (71.5 %) delivered less than 20 L. Version 1
counted every one of them as an irrigation hour. Its longest "irrigation
episode", 117 hours that supplied 37.7 % of its positive hours, is two
back-to-back commands from 28 August to 2 September that delivered 63 L
between them: a dry line, not an irrigation.

The reverse also happens. The meter registered 35 deliveries with the valve
closed, 25 537 L in all, which is 32.1 % of the 79 480 L metered over the
record. 24 of them raised the probe reading. Most come before 5 August or on
7–9 September, and most start between 05:00 and 10:00 or between 13:00 and
18:00 local time, a pattern consistent with watering by hand or by a second
system.

Tables: `label_qc_episodes.csv`, `label_qc_uncommanded.csv`,
`label_qc_hourly.csv`, `label_qc_summary.json`. Figure:
`figures/fig2_record_timeline.png`.

---

## 5. The controller

`src/controller.py` reads the set points off the log. The controller opens on
the first reading at or below *L* and closes on the first at or above *U*, so
each switch brackets its set point between two logged readings: an opening
fires at a reading at or below *L* after one above it, a closure at a reading
at or above *U* after one below it. The probe logs in steps of 0.41, so each
set point is identified as the logged level that falls inside the most
brackets; a command issued off the law falls outside them and does not move
the estimate. The reading at a closure alone would overstate *U*: during a
delivery the probe climbs several steps between two readings, and the on-law
closures of the steady phase were logged at a median of 77.96, four steps
above *U*.

| Phase | Lower set point *L* | Upper set point *U* |
|:--|--:|--:|
| Commissioning, before 9 August | 71.43 | 76.33 |
| Steady control, from 9 August | 70.61 | 76.33 |

In the steady phase the brackets of 33 of the 43 openings contain 70.61 and
those of 37 of the 43 closures contain 76.33, so any configured band with *L*
in [70.61, 71.02) and *U* in (75.92, 76.33] reproduces those switches. The
band the operators set in mid-August, 71 and 76 as plotted by Orihuela et al.
(2025, Fig. 8), lies in both ranges.

Every switch is then labelled against the steady law, using the reading before
it: on the law, **early** (the set point had not been reached) or **late**
(it had been crossed a reading earlier).

| Steady phase | On the law | Early | Late |
|:--|--:|--:|--:|
| Openings | 39 | 0 | 4 |
| Closures | 37 | 6 | 0 |

The early closures are where something other than the law took over. In the
steady phase 6 of the 7 no-flow episodes were closed early, and no low-flow or
nominal one was: the line was dry, the probe never reached *U*, and the valve
was closed anyway, presumably by an operator or a timeout. The seventh no-flow
episode was closed on the law on 2 September, when rain lifted the reading
from 69.80 to 76.33 between two readings. In the commissioning phase every one
of the 16 openings fired above the steady *L*, because the set point was still
higher.

Run forward on the readings after 25 August with set points fitted before it,
the law agrees with the logged valve state 95.4 % of the time (Cohen's
κ = 0.91) and reproduces 14 of the 23 openings, with a median timing error of
7.5 min. Of the 9 openings it misses, 5 reopen a dry line 10 to 15 min after
an early closure, which the law cannot produce, and 4 come on 15 and 16
September, when the logged openings fire at 69.80 and below: the operators
lowered *L* to 70 on 15 September (Orihuela et al., 2025, Fig. 9), and the
emulated law, still at 70.61, opens 2.5 to 8 h earlier.

Tables: `controller_transitions.csv`, `controller_law.json`,
`controller_weekly_setpoints.csv`, `controller_departures_by_phase.csv`,
`controller_departures_by_qc.csv`. Figure:
`figures/fig3_controller_switches.png`.

---

## 6. Forecasting the next opening

**Question.** At decision time τ, on the hour, with the valve closed: will the
controller command an opening in (τ, τ + *H*], for *H* = 1, 3 or 6 h?

**Information set.** Everything used at τ was stamped at or before τ:
moisture readings and relay samples, and weather for hours that had ended. A
decision hour is dropped when the valve state at τ is unknown, the last
reading is more than an hour old, or the relay log is interrupted inside the
label window. `tests/test_forecast.py` cuts the record at τ₀ and requires
every feature up to τ₀ to stay unchanged.

**Models.**

| Model | Score |
|:--|:--|
| `climatology` | the training prevalence, the no-skill reference |
| `controller_margin` | **the law**: distance of the latest reading above the lower set point, tracked causally as the median trigger of the last seven openings |
| `controller_extrapolation` | the law with the reading projected *H* hours ahead along its 3-hour slope |
| `logistic_*`, `lightgbm_*`, `xgboost_*` | on feature set `M` (16 probe and controller-state features), `MC` (+ time of day) or `MCW` (+ 10 weather features) |
| `lightgbm_CW` | time of day and weather only, a control that cannot see the soil |

**One decision layer for all.** Inside each training window, time-ordered
inner splits give out-of-sample scores. A Platt map is fitted on them, the
alarm threshold maximises F1 on the calibrated inner scores, and each
learner's class weighting is chosen on the same scores by log-loss. The law
goes through exactly the same layer; no model ever sees its test block before
it is scored.

**Validation.** Seven weekly test blocks from 1 August, each trained on every
earlier decision hour whose label window closed before the block starts.
Predictions are pooled across blocks and scored once. Intervals and paired
differences come from a moving-block bootstrap over the pooled hours, with
24-hour blocks and 2 000 replicates. Holm's step-down adjustment then
controls the family-wise error within each set of contrasts, per metric: the
27 learned-versus-law contrasts (nine learners at three leads) and the 27
feature-set contrasts. A bootstrap *p* of 0 enters the adjustment as 2
divided by the number of valid replicates.

| Lead | Test hours | Openings in window | Climatology | Law, PR-AUC [95 % CI] | Best learned model | PR-AUC | Learned − law [95 % CI] | *p* |
|:--|--:|--:|--:|:--|:--|--:|:--|--:|
| 1 h | 796 | 44 (5.5 %) | 0.065 | 0.338 [0.292, 0.540] | `lightgbm_M` | 0.306 | −0.032 [−0.208, 0.063] | 0.379 |
| 3 h | 790 | 128 (16.2 %) | 0.192 | 0.641 [0.579, 0.761] | `logistic_MC` | 0.565 | −0.076 [−0.218, 0.067] | 0.273 |
| 6 h | 784 | 254 (32.4 %) | 0.399 | 0.782 [0.712, 0.860] | `logistic_MC` | 0.744 | −0.038 [−0.138, 0.068] | 0.535 |

* **Against the law.** None of the nine learned models scores a higher PR-AUC
  than the law at any of the three leads. At 3 h and 6 h all six
  tree-ensemble variants score lower (paired bootstrap, unadjusted
  *p* ≤ 0.036). Holm's adjustment over the 27 learned-versus-law contrasts
  keeps two of these twelve below 0.05 (`lightgbm_M` and `xgboost_MC` at
  3 h, adjusted *p* = 0.027) and leaves a third at 0.050 (`xgboost_M` at
  6 h). The only advantage learning shows is calibration at 6 h, where
  `logistic_MC` has the lower Brier score (−0.032, 95 % CI [−0.058,
  −0.006]), and it does not survive the same adjustment (adjusted
  *p* = 0.486).
* **Weather.** Adding the ten weather features to `MC` changes PR-AUC by
  −0.080 to +0.100 across the three learners and three leads, and none of the
  nine contrasts is significant. Weather and time of day alone score 0.061,
  0.180 and 0.380, against climatology's 0.065, 0.192 and 0.399.
* **Events.** The test period holds 44 openings. At the F1 threshold the law
  warns of 43.2 %, 59.1 % and 65.9 % of them at 1, 3 and 6 h, with 1.12, 0.94
  and 0.55 false alarms per 24 decision hours. The best learned models warn of
  more openings, 47.7 %, 68.2 % and 90.9 %, at the price of roughly three to
  six times as many false alarms (3.20, 3.74 and 3.21).
* **Scope.** At 1 h the learned models train on 5 to 38 positive hours per
  fold. The benchmark shows that the law is hard to beat with one season of
  data, not that it cannot be beaten. Scoring only the steady phase keeps the
  law ahead of every learned model at every lead (`forecast_scores.csv`,
  subset `steady`).

**Negative control.** The whole benchmark, decision layer included, is
re-run 50 times on labels rolled circularly in time by 10 to 90 % of their
length, which keeps the positives and their runs but cuts their link to the
features. Every model falls to the no-skill level, with a median excess of
PR-AUC over prevalence −0.029 to +0.002. The largest PR-AUC that the law or
any learned model reaches on shifted labels is 0.109, 0.242 and 0.396 at 1,
3 and 6 h, against real scores of at least 0.213, 0.300 and 0.490, and each
has p = 0.02 on the excess over prevalence, the smallest value 50 replicates
allow. The comparison uses the excess because the roll spreads the positives
over the record and so makes the test hours rarer (0.040, 0.121 and 0.242
against 0.055, 0.162 and 0.324).

Tables: `forecast_scores.csv`, `forecast_paired.csv`, `forecast_paired_holm.csv`,
`forecast_per_fold.csv`, `forecast_reliability.csv`, `forecast_fits.csv`,
`forecast_folds.csv`, `forecast_design.json`, `forecast_null.csv`,
`forecast_null_summary.csv`, and every out-of-fold prediction in
`forecast_predictions.csv`. Figures: `figures/fig4_forecast_skill.png`,
`figures/fig5_reliability.png`.

---

## 7. Departures the probe can see

The meter is the ground truth here, and the detectors never read it.

**No-response watchdog.** After every opening, wait *W* and alarm if the
reading has not risen two quantisation steps above its value at the opening.
*W* is twice the median response time of the episodes that closed before this
one opened (60 min until five responses have been seen), so it is learned
from the probe alone and never from the future; its median is 57 min.

The watchdog detects 12 of the 18 faulty episodes (67 %, 95 % Wilson
interval 44 to 84 %): all 8 no-flow episodes that stayed open longer than
their wait, and 4 of the 7 such low-flow ones. It alarms on 4 of the 41
nominal episodes (10 %, 4 to 23 %). The faulty episodes were open for
307.6 h, of which 287.1 h came after the alarm would have fired, and the
reading sat at or below the lower set point for 193.4 h of them.

**Uncommanded-wetting detector.** With the valve closed, alarm when the
reading rises by two steps within 60 min, except in the 90 min after a
commanded episode closes. Of the 35 uncommanded deliveries, 24 reached the
probe, and the detector finds 22 of those (91.7 %, 95 % Wilson interval 74
to 98 %), carrying 22 587 of the 25 537 L, with a median of 35 min from the
start of flow to the alarm. It raises 28 alarms: 18 explained by metered
water, 4 by rain and 6 by neither, which is 0.09 unexplained alarms per day.

Tables: `departure_watchdog.csv`, `departure_watchdog_curve.csv`,
`departure_wetting_events.csv`, `departure_wetting_alarms.csv`,
`departure_summary.json`, and `study_statistics.json` with the Wilson
intervals and the Holm summary. Figure: `figures/fig6_watchdog.png`.

---

## 8. Running

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

```bash
python -m src.study                                       # the study, about 25 min on 4 cores
python -m src.study_figures                               # redraw its figures from the artefacts
python -m src.evaluate_pipeline --config configs/default.yaml   # version 1 protocol, about 90 s
python -m src.figures                                     # version 1 figures
pytest -q                                                 # 585 tests
```

Flags for `src.study`: `--bootstrap N` (default 2000), `--jobs N` (default
4), `--null-replicates N` (default 50; 0 skips the negative control, which
takes most of the run time), `--out DIR`, `--no-figures`, `--statistics-only`
(redo only the last stage, Holm's adjustment and the detector intervals,
from the files of a finished run). `python -m src.data_loader --config
configs/default.yaml` rebuilds `data/processed/merged_hourly.csv`, the hourly
table version 1 reads.

---

## 9. Version 1, and what changed

Version 1 asked whether the valve would be open during hour *t*, from
features of hour *t* − 1, and compared gradient-boosted trees with a
moisture-threshold rule, logistic regression and persistence. Checked against
the raw logs, its design fails in six places, and version 2 replaces each.

| Version 1 | What the record shows | Version 2 |
|:--|:--|:--|
| Sensor timestamps shifted by +4 h as local time | The record is in UTC (§3) | No shift; two lag scans confirm it |
| Site at Areguá (−25.31, −57.39) | The deployment is in Itauguá | Itauguá coordinates; same MERRA-2 and CERES cells, so the weather values are unchanged |
| Relay state as the irrigation label | 71.5 % of commanded hours delivered no water (§4) | Flow-meter audit of every command and every uncommanded delivery |
| Target: valve open during hour *t* | Mostly persistence; a valve held open by a dry line counts as dozens of correct forecasts | Opening within *H* hours, from closed-valve decision hours |
| Threshold rule tuned for training F1, learners scored at 0.5 | The rule is the controller itself, and the comparison was not like for like | The identified law as the reference, one in-fold decision layer for every model |
| Student-*t* intervals over five non-exchangeable folds | Regimes differ sharply between folds | Pooled out-of-fold scores, block bootstrap, paired differences |

**Version 1 re-run on the UTC clock.** `python -m src.evaluate_pipeline`
still reproduces the original protocol, now on the corrected clock, and
writes it to `data/outputs/`. The moisture rule is unaffected, since it never
reads weather; the learned models move, but not past it.

| PR-AUC, rolling-origin CV | Four-hour shift | UTC clock |
|:--|--:|--:|
| Moisture threshold | 0.700 | 0.700 |
| Logistic regression | 0.696 | 0.645 |
| XGBoost | 0.596 | 0.644 |
| LightGBM | 0.657 | 0.627 |

On the UTC clock:

* Nested cross-validation moves PR-AUC by −0.002 (XGBoost) and −0.008
  (LightGBM). Tuning does not close the gap to the threshold rule.
* Adding weather to the moisture lags lowers logistic regression's PR-AUC
  from 0.634 to 0.528 and leaves XGBoost at 0.603 → 0.606. Weather alone sits
  at ROC-AUC 0.455–0.562.
* For onsets, the threshold rule scores PR-AUC 0.385 against a no-skill
  0.053.
* The design matrix is 1 313 hours with a positive rate of 0.2361, and its
  117-hour dry-line run supplies 37.7 % of the positive hours (§4).

The four-hour-shift column is from commit `a2dfc0e`. Tables:
`results_summary.csv`, `nested_cv.csv`, `ablation.csv`, `onset_results.csv`,
`folds.csv`, `per_fold_metrics.csv`, `sensitivity_summary.csv`, and SHAP
explanations (`shap_*.png`, `shap_instances.json`). Figures:
`data/outputs/figures/`. The version 1 modules are listed below.

---

## 10. Repository structure

```text
.
├── configs/default.yaml          site, clock offset, weather snapshot, feature windows
├── data/
│   ├── raw/                      NASA POWER snapshot (coordinates and dates in the name)
│   ├── processed/                merged_hourly.csv (version 1 input)
│   └── outputs/
│       ├── study/                version 2: every table, figures/ and run metadata
│       └── …                     version 1 artefacts and figures/
├── src/
│   ├── sensor_record.py          the three series at native sampling, gaps explicit
│   ├── time_alignment.py         rain and temperature lag scans of the sensor clock
│   ├── label_qc.py               flow-meter audit of commands and uncommanded deliveries
│   ├── controller.py             hysteresis law: identification, emulation, departures
│   ├── evaluation.py             shared decision layer, pooled block-bootstrap statistics
│   ├── forecast.py               onset-forecast benchmark
│   ├── departure.py              probe-only watchdog and wetting detector
│   ├── study.py                  runs the study end to end
│   ├── study_figures.py          figures from the study artefacts
│   ├── data_loader.py            sensor and weather loading, UTC merge, diurnal check
│   ├── statistics.py             intervals, moving-block resampling, Holm's adjustment
│   ├── export.py                 artefacts and run provenance
│   └── …                         version 1: features, validation, baselines, tuning,
│                                 onset, sensitivity, evaluate_pipeline, figures,
│                                 robustness study, models/
└── tests/                        585 tests, including a small field simulator
                                  (tests/synthetic.py) with known faults
```

---

## 11. Reproducibility

* Every model is deterministic and every bootstrap is seeded.
* The weather is read from a frozen NASA POWER snapshot, so a re-run does not
  depend on the live API.
* `data/outputs/study/study_metadata.json` and `data/outputs/run_metadata.json`
  record the git commit, whether the working tree was dirty, the package
  versions and the settings of the run. `study_statistics.json` also records
  the SHA-256 of the two files it was computed from.
* `tests/test_readme_consistency.py` pins the numbers in this README to the
  artefacts.

---

## 12. License

See `LICENCE`. The Mendeley dataset is CC BY 4.0; NASA POWER data are public
domain.

[![DOI](https://zenodo.org/badge/1278263631.svg)](https://doi.org/10.5281/zenodo.22826975)
