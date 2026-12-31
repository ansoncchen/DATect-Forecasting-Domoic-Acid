# Reported numbers

Every metric DATect reports, the file it comes from and the protocol behind it, then how
the headline got here. The README, CLAUDE.md and the dashboard
(`GET /api/metrics/summary`) quote this page; when a re-run changes a number, change it
here first. The paper draft's tables are older: they report `a2de8dac` and describe the
retired per-site configuration.

Every number below comes from commit `6dba3e83` (one random forest with shared settings
at every beach, fed only past toxin results and the time of year) unless its section
names another commit. Hyak golden job 44715784 (`scripts/eval/golden_baseline.sbatch`)
produced all of them, the all-years run behind the error band included. Every model is seeded with `MODEL_SEED = 42`.

This page was shortened after commit `aa761b33`. The full history, with every
intermediate table, is there: `git show aa761b33:docs/CORRECTED_NUMBERS.md`.

## Headline: deterministic chronological evaluation

Every real DA measurement in the window is a test point (no sampling), each
forecast trained only on data up to `test_date - 7 days`. 95% CIs are row-level
bootstrap. Spike = actual DA ≥ 20 µg/g; the regression alert fires at a predicted
≥ 12 µg/g.

| Window | N | Spikes | R² [95% CI] | MAE µg/g [95% CI] | RMSE | Spike recall | Precision | F2 |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **Holdout 2022–2023** | **409** | 84 | **0.471 [0.249, 0.611]** | **7.38 [6.05, 8.91]** | 16.27 | **0.857** | 0.477 | **0.739** |
| Validation 2019–2021 | 635 | 114 | 0.396 [0.188, 0.594] | 6.62 [5.56, 7.80] | 15.86 | 0.825 | 0.540 | 0.746 |

Naive persistence on the same rows: R² 0.225, MAE 7.89 (holdout) and 0.213, 6.83 (validation).

**Read the pooled R² with two caveats.** It is carried by a few large values: on
the holdout, Coos Bay alone scores 0.727 and the other sites together 0.200
(validation: 0.264 and 0.398). On a log scale (R² of `log1p` values), which weighs
every row, the holdout scores 0.393 [0.243, 0.532] and validation 0.371 [0.249, 0.486].

Source: `results/chronological/chronological_regression_ensemble_{20220101_20240101,20190101_20220101}.{json,parquet}`.
`tests/test_chronological_eval_smoke.py` pins the holdout row.

### Spike onsets

An **onset** is a test point whose last value known at the anchor was below 20 and
whose measurement reached 20; the other below-20 points are **quiet weeks**. Points
already at or above 20 are left out, because carrying the last value forward
catches those for free. The **hybrid alert** (`spike_alert`) is the pooled spike
classifier's probability ≥ 0.10 OR the forecast ≥ 12. AUC ranks onsets
against quiet weeks (`forecasting.metrics.onset_scores`; the chronological JSON's
`overall.onset` block).

| Window | Onsets / quiet weeks | Hybrid alert: onsets caught, quiet weeks alarmed | Classifier AUC | Forecast ≥ 12: caught, alarmed | Forecast AUC | Last-value AUC |
|---|---|---|---:|---|---:|---:|
| Holdout 2022–2023 | 27 / 292 | **20 (0.74)**, 39.0% | **0.705** | 15, 16.1% | 0.727 | 0.550 |
| Validation 2019–2021 | 34 / 486 | **24 (0.71)**, 22.6% | **0.822** | 18, 9.5% | 0.750 | 0.651 |

The hybrid alert's recall, precision and F2 over all spikes are 0.917 / 0.344 /
0.688 on the holdout and 0.912 / 0.418 / 0.738 on validation. For scale: alerting
on the highest last known values, with as many below-20 alerts as the hybrid
raises, catches 15 of the 27 holdout onsets and 21 of the 34 validation onsets.
The hybrid alert's lead over that rule (5 and 3 onsets) is what the models add for
early warning; the forecast alone (≥ 12) catches about half the onsets (15 of 27,
18 of 34).

**The classifier's score is not a calibrated chance.** It ranks weeks, but its
value does not say how often a jump follows: on the holdout, scores of 0.35–0.60
were followed by a jump 16% of the time and scores of 0.60 or more 27%. The
dashboard therefore prints it as a score to two decimals, never as a percentage,
beside what weeks at that level were followed by. Weeks whose last known value
was below 20, followed by a jump to ≥ 20:

| Score | Holdout 2022–2023 | Validation 2019–2021 |
|---|---:|---:|
| Below 0.10 | 9 of 191 | 12 of 392 |
| 0.10–0.35 | 5 of 64 | 6 of 70 |
| 0.35–0.60 | 6 of 38 | 6 of 32 |
| 0.60+ | 7 of 26 | 10 of 26 |

Bins are left-closed. The rows sum to the onsets and quiet weeks above (27 of 319,
34 of 520). Source: `results/conformal_band/band_predictions.parquet`
(`spike_probability`, `naive_prediction` < 20, `actual_da` ≥ 20).

### Per-site holdout (2022–2023)

| Site | State | N | Spikes | R² [95% CI] | MAE | log R² |
|---|---|---:|---:|---|---:|---:|
| Coos Bay | OR | 35 | 14 | 0.727 [0.592, 0.910] | 12.26 | 0.817 |
| Quinault | WA | 55 | 9 | 0.653 [0.363, 0.833] | 3.00 | 0.647 |
| Kalaloch | WA | 35 | 1 | 0.635 [0.235, 0.797] | 2.10 | 0.605 |
| Copalis | WA | 60 | 6 | 0.634 [0.383, 0.796] | 3.04 | 0.750 |
| Twin Harbors | WA | 42 | 8 | 0.593 [0.273, 0.791] | 3.89 | 0.483 |
| Long Beach | WA | 44 | 8 | 0.565 [0.194, 0.885] | 3.65 | 0.630 |
| Clatsop Beach | OR | 48 | 16 | 0.477 [0.247, 0.663] | 6.33 | 0.609 |
| Newport | OR | 48 | 16 | 0.095 [−0.531, 0.422] | 21.57 | −0.062 |
| Gold Beach | OR | 40 | 6 | −0.291 [−3.803, 0.271] | 12.64 | −0.556 |
| Cannon Beach | OR | 2 | — | too few measurements in the window | — | — |

8 of the 9 evaluable sites have positive R². All five Washington sites score
0.56–0.65; the two southern Oregon sites score lowest (Newport 0.10, Gold Beach
below zero), where a last-value forecast had almost nothing to work with either: their
persistence ceilings were 0.05 on data to November 2023 (Gold Beach's is higher since, below).

### Error band on the forecast line

An 80% split-conformal band from the model's own past errors (log1p scale,
pooled across sites; the most recent 250 errors known at the anchor from
forecasts in the same predicted category, [0,5) [5,20) [20,∞), or from every
forecast while that category has fewer than 30; chosen on validation). Protocol
and full results: `docs/ERROR_BAND.md`.

| Window | 50% band | 80% band | 90% band | Median 80% width |
|---|---:|---:|---:|---:|
| Holdout 2022–2023 | 0.506 | **0.809** | 0.914 | 16.9 µg/g |
| Validation 2019–2021 | 0.515 | 0.798 | 0.907 | 11.5 µg/g |

Calibrated overall and roughly by forecast size (holdout 0.78 below 5, 0.84 from
5 to 20, 0.79 from 20 up), not by site: holdout 80% coverage is 0.50 at Gold
Beach and at Newport, 0.74–0.96 elsewhere. The declared one-model test kept
the spike classifier: on the holdout the band's P(DA ≥ 20) catches 17 of 27
onsets at 42.8% quiet alarms (hybrid alert: 20 at 39.0%), onset AUC 0.684 vs
0.705, difference −0.021 [−0.116, +0.070].

Source: `results/conformal_band/band_eval.json`, from the all-years run
`results/chronological/chronological_regression_ensemble_20030101_20240101.parquet`
(its 2019–2023 rows equal the headline predictions exactly). The dashboard's band reads the run to
`config.DATASET_END`, `..._20030101_20261130.parquet`.

## Confirmation: 5-seed bootstrap

`multi_seed_baseline.py` in the golden job, seeds 42–46, a random 20% of all real measurements
(N = 1,054 per seed), same configuration. Source: `results/multi_seed/baseline_seed{42..46}_predictions.parquet`.

| Subset | R² mean ± std (min–max) | MAE | Spike recall | F2 |
|---|---|---:|---:|---:|
| All years | 0.423 ± 0.044 (0.369–0.479) | 6.03 ± 0.31 | 0.854 ± 0.022 | 0.761 ± 0.019 |
| Holdout rows only (N 100–133 per seed) | 0.380 ± 0.094 (sample SD; the API's `r2_std` of 0.084 is the population SD of the same five values) | | | |
| Validation rows only (N 171–183 per seed) | 0.560 ± 0.101 | | | |

The retired per-site configuration scored 0.448 ± 0.034 (MAE 6.32) on the same
samples: higher R², but a higher MAE than the forest's 6.03. The holdout subset's seed-to-seed spread (± 0.094) is why a
single seed is never reported alone; the deterministic evaluation above has no
sampling noise.

## Paper sample (seed 123, 40%, N = 2,105)

`eval_paper_metrics.py --seed 123 --sample-fraction 0.40` (all years, 2003–2023).
Source: `results/paper_metrics/` (`table1_model_comparison.csv`,
`table2_per_site.csv`, `table3_classification.csv`, `paper_metrics.json`).

**Table 1: models**

| Model | R² [95% CI] | MAE [95% CI] | RMSE | ΔR² of the random forest vs model [95% CI] |
|---|---|---|---:|---|
| **Random forest (served)** | **0.446 [0.345, 0.536]** | **6.36 [5.68, 7.08]** | 17.76 | — |
| XGBoost (same features and settings) | 0.417 [0.307, 0.515] | 6.63 [5.91, 7.41] | 18.22 | +0.029 [−0.016, +0.076] |
| Ridge | 0.411 [0.288, 0.517] | 6.46 [5.75, 7.15] | 18.31 | +0.035 [−0.018, +0.093] |
| Naive persistence | 0.166 [−0.128, 0.402] | 6.62 [5.78, 7.54] | 21.78 | +0.279 [+0.095, +0.528] |

The random forest is statistically tied with both XGBoost and Ridge, a plain linear model
(both paired CIs include zero), and has the lowest MAE of the four. With the 44 inputs used
until December 2026 it beat XGBoost clearly (+0.148 [+0.053, +0.286]).
The retired per-site configuration scored R² 0.464 [0.367, 0.552], MAE 6.61 on the
same 2,105 points.

**Table 2: per site**

| Site | N | R² [95% CI] | MAE | 4-category accuracy |
|---|---:|---|---:|---:|
| Kalaloch | 222 | 0.828 [0.588, 0.910] | 2.57 | 0.851 |
| Clatsop Beach | 309 | 0.688 [0.508, 0.821] | 4.86 | 0.790 |
| Copalis | 275 | 0.683 [0.538, 0.828] | 2.22 | 0.873 |
| Quinault | 196 | 0.645 [0.513, 0.775] | 3.02 | 0.776 |
| Long Beach | 209 | 0.575 [0.387, 0.727] | 3.59 | 0.809 |
| Twin Harbors | 216 | 0.553 [0.381, 0.839] | 4.43 | 0.815 |
| Coos Bay | 110 | 0.495 [0.322, 0.620] | 22.65 | 0.609 |
| Gold Beach | 242 | 0.155 [−0.147, 0.364] | 12.98 | 0.723 |
| Cannon Beach | 118 | 0.106 [−2.301, 0.237] | 3.32 | 0.831 |
| Newport | 208 | −0.004 [−0.779, 0.371] | 11.47 | 0.519 |

**Table 3: four categories** (left-closed bins [0,5) [5,20) [20,40) [40,∞))

| Category | N | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Low | 1,370 | 0.886 | 0.885 | 0.886 |
| Moderate | 457 | 0.599 | 0.608 | 0.604 |
| High | 160 | 0.382 | 0.406 | 0.394 |
| Extreme | 118 | 0.608 | 0.525 | 0.564 |
| Macro average | 2,105 | 0.619 | 0.606 | 0.612 |

Overall accuracy 0.769.

## Spike detection and transitions (seed 123, 40%)

`spike_detection_eval.py --seed 123 --sample-fraction 0.40` on the same 2,105
predictions: 278 spikes, of which 93 are **transitions** (the site's previous
measurement was below 20; unlike an onset above, that measurement may fall
inside the 7-day forecast gap). Here the regression rows alert at a predicted
≥ 20 unless noted; the classifier alerts at probability ≥ 0.10; the hybrid alert
is classifier ≥ 0.10 OR forecast ≥ 12, exactly as the engine's `spike_alert`.

| Alert | Spike recall | Precision | F2 | Transition recall |
|---|---:|---:|---:|---:|
| Naive persistence (≥ 20) | 0.687 | 0.668 | 0.683 | 0.129 |
| Forecast (≥ 20) | 0.644 | 0.658 | 0.647 | 0.237 |
| Forecast (≥ 12) | 0.827 | 0.524 | 0.741 | — |
| Spike classifier (p ≥ 0.10) | 0.903 | 0.426 | 0.738 | 0.731 |
| **Hybrid alert** | **0.914** | **0.416** | **0.737** | **0.763** |

On the deterministic 2022–2023 holdout (409 rows, 84 spikes, 29 transitions) the
hybrid alert catches 22 of the 29 transitions (0.759; scored with the snippet in
[`QUICKSTART_FOR_REVIEWERS.md`](QUICKSTART_FOR_REVIEWERS.md)).

The forecast's mean on transition rows is 19.0 µg/g against a mean actual 50.2:
regression shrinks toward the mean and rarely crosses 20 at onset,
which is why the separate classifier exists. Sources:
`results/spike_metrics_seed123/{spike_metrics_by_model,per_site_metrics,threshold_sweep}.csv`.

## Exploratory analyses (full data, not out-of-sample)

**Environmental lead signals before a spike** (`scripts/eval/spike_env_lead_analysis.py`):
224 raw-observation transitions (previous measurement < 20, this one ≥ 20) at 10
sites, to the end of 2023. Largest Wilcoxon effect sizes |r| over the 1–4 week leads: Pseudo-nitzschia
0.56 (lower than the site baseline before a spike), SST anomaly 0.45, PDO 0.43,
discharge 0.35 (lower), SST 0.30, BEUTI 0.24. ONI shows no lead signal
(p ≥ 0.43 at every lead). Nominal p-values, no multiple-comparison correction.
Sources: `results/env_lead/{spike_events,statistical_tests}.csv`,
`results/final_verification/spike_env_lead_analysis.txt`.

**Persistence ceiling** (`scripts/eval/autocorrelation_diagnostic.py`): squared
lag-1 autocorrelation of consecutive measurements at most 28 days apart, the R² a
last-value forecast could reach, on data to November 2026. Washington sites 0.73–0.81 (mean 0.77);
Oregon mean 0.30: Clatsop Beach 0.71, Coos Bay 0.27, Gold Beach 0.25, Cannon Beach 0.23, Newport
0.05. The results since December 2023 raised Gold Beach from 0.05; no other site moved by more
than 0.02.
Source: `results/final_verification/autocorrelation_diagnostic.txt`.

## Spike-classifier importance and per-site spread

**Spike-classifier gain importance, of the classifier used until December 2026** (44 inputs;
not re-run for the present one, which has no `pdo`; `spike_classifier_importance.py`: the pooled
classifier retrained as the engine does at 60 anchors per seed, seeds 42–46, Hyak
job 42671547 at `93518c7d`; `results/spike_classifier/importance_by_seed.csv`). The three rolling
DA maxima carry 57% of the gain; PDO is the strongest environmental feature.

| Feature | Mean gain | Range over seeds |
|---|---:|---|
| `raw_obs_roll_max_4` | 0.327 | 0.314–0.350 |
| `raw_obs_roll_max_8` | 0.155 | 0.133–0.169 |
| `raw_obs_roll_max_12` | 0.091 | 0.083–0.099 |
| `pdo` | 0.031 | 0.030–0.032 |
| `raw_obs_roll_mean_4` | 0.025 | 0.022–0.027 |
| `da_raw_prev_obs_1` | 0.020 | 0.019–0.021 |

**Per-site R² by seed** (`seed_stability_table.py` over `results/multi_seed`;
`results/multi_seed/per_site_r2_by_seed.csv`, the random forest): Washington means
0.55–0.75 (std 0.06–0.19), Clatsop Beach 0.67 ± 0.04, Coos Bay 0.39 ± 0.16, the
other Oregon sites −0.32 to 0.12.

## How the headline got here

| # | Protocol | Holdout R² | N | Why it moved |
|---|---|---|---:|---|
| 1 | Single seed 42, hand-tuned config | 0.492 | ~160 | Lucky seed |
| 2 | 5 seeds (42–46), hand-tuned | 0.386 ± 0.145 | ~160/seed | Honest seed noise; the hand-tuned values had seen part of the validation window |
| 3 | 5 seeds, grid-search winners (leak-free) | 0.433 ± 0.092 | ~160/seed | Tuned with chronological CV on pre-2022 data only |
| 4 | Deterministic chronological (reported May–October 2026) | 0.485 [0.330, 0.604] | 404 | All holdout measurements; no sampling noise |
| 5 | Cleanup fixes (`0330150b`…`d53fb6d5`) | 0.441 [0.257, 0.571] | 409 | Spike rule, non-detects, PN parsing, mae070 OAD, classifier encoding |
| 6 | One measurement per site-day (`a2de8dac`) | 0.419 [0.247, 0.546] | 409 | Same-day duplicates scored at their daily max |
| 7 | Leakage fixes (`e14db2eb`, `2688fb8d`) | 0.497 [0.365, 0.601] | 409 | Training persistence features no longer contain the target; only weeks that end by the anchor |
| 8 | No clip; forecast-row lags (`0f4466d2`, `c099f20b`) | 0.516 [0.308, 0.654] | 409 | Forecasts no longer capped below real highs; forecast rows built like training rows |
| 9 | One random forest at every beach (`1c9206c6`) | 0.473 [0.200, 0.644] | 409 | Per-beach model picks, feature lists and hyperparameters replaced by one shared configuration; a tie with step 8 |
| 10 | Training rows need a last known value (`edf64987`) | 0.482 [0.218, 0.647] | 409 | Each beach's first measured week in the weekly table, with no earlier one there to build its features from, left out of training; removes the forest's early-year over-forecast |
| **11** | **Past toxin results and the calendar only (`6dba3e83`)** | **0.471 [0.249, 0.611]** | **409** | The 25 inputs that stopped in December 2023 left out, so the model can forecast the present; a tie with step 10 |

**What each step was.** (0.485 was the number in the README, the paper draft and the
dashboard from May to October 2026.)

- **Step 5, cleanup fixes.** One spike rule (`af778bd1`); `"<1"` read as 0.5 and PN
  counts with thousands separators parsed (`6ac5ea78`); OAD features from the `mae070`
  checkpoint (`a3368361`); the spike classifier scores rows with its own encoding
  (`0330150b`). Per-anchor XGBoost tuning was switched off and later removed: it changed
  23% of predictions without improving skill (pooled R² 0.414 on, 0.417 off).
- **Step 6, one measurement per site-day.** 1,184 site-days have several same-day DA
  samples and 982 of those disagree (Gold Beach 2019-01-24 recorded 0 and 190 µg/g; the
  CSVs carry no species or station to tell them apart). The evaluation scored whichever
  sample sorted first, so 0.485 depended on file order. The unchanged pre-cleanup
  predictions score 0.419 against daily-max targets, so the whole move from 0.485 comes
  from the target definition, not from the model.
- **Step 7, two training-data errors.** `e14db2eb`: in training rows the "last
  observation" was the row's own target (all 4,447 real-measurement rows). The model
  learned to copy it and lagged every onset; it was a train/test mismatch, not test-time
  leakage. `2688fb8d`: weekly rows dated by the anchor held up to six days after it (14 of
  409 holdout points' persistence values, about 23% of evaluation points' PN maximum).
  This one was real future information. `tests/test_leakage_audit.py` guards both.
- **Step 8, clip and lags.** `0f4466d2`: forecasts were capped at a quantile of training
  targets that are about 59% gap-filled (Coos Bay capped at 81 µg/g, its real 95th
  percentile 145). Removing the cap moved holdout R² 0.497 → 0.550 and validation 0.324 →
  0.426, with every spike metric unchanged. `c099f20b`: a forecast row's lags stopped
  13–19 days before the target, unlike a training row's; they are now built the same way
  (exact on 2,977 of 2,977 sampled rows). Onsets caught rose 24 → 27 of 34 (validation)
  and 18 → 19 of 27 (holdout); holdout R² fell 0.034 [−0.090, +0.005], nearly all at
  Newport. It was kept for correctness and for the onsets. `3f9bfba6` deleted a
  classifier filter that had never removed a row.

## How often the holdout has been read

No setting has used 2022–2023 as a tuning objective since the chronological protocol
was fixed in May 2026. It is still not an untouched test:

- **Early development sampled all years.** Before the protocol, settings were tried on
  random samples of 2003–2023 (`5e381b35`), so the project defaults that are still used
  (the forest's settings, the alert thresholds, the dropped features) may have been
  shaped by 2022–2023 rows.
- **Every step in the table above re-scored it**, and decisions to keep a fix were made
  with the result known (`c099f20b` was kept although the holdout fell).
- **Declared checks on the main line**, each read after a choice on earlier years: the
  Optuna search (rejected, `6a3cc564`); the Spark re-tune (`e76647bd`) and the
  weights-only tuner, neither adopted; the
  five shortlisted changes and the pooled comparison
  ([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md) §3b, §4); the per-site-off check
  (below); the error band's three runs ([`ERROR_BAND.md`](ERROR_BAND.md)); the
  one-algorithm comparison (`FORECAST_EXPERIMENTS.md` §3c); the toxin-only model, adopted
  before it was scored on these years and then scored once to report it (§3d).
- **The onset research logged seven uses of its own** (9 to 15 November 2026), the last
  for the training-row fix below. "Read seven times" in earlier versions of this page
  counted only those.

Describe it as an out-of-sample check that has been looked at often.

## Past toxin results and the calendar only (`6dba3e83`)

Satellite, climate, river, algae and OAD inputs stop in December 2023, so a model that needs
them cannot forecast today. The model now uses the 19 inputs that public lab results keep
current. A comparison declared in advance on 2015–2021 allowed it
([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md) §3d), and it was adopted before being
scored on 2022–2023. Same forest, settings, classifier and thresholds. Before → after:

| Years | N | R² | MAE µg/g | Hybrid alert: onsets caught | Quiet weeks alarmed |
|---|---:|---|---|---|---|
| 2005–2010 | 805 | 0.227 → 0.185 | 1.49 → 1.62 | 3 → 3 of 5 | 25 → 50 of 792 |
| 2011–2015 | 961 | 0.572 → 0.555 | 4.72 → 4.80 | 13 → 13 of 23 | 28 → 42 of 817 |
| 2016–2018 | 700 | 0.212 → 0.231 | 12.14 → 12.10 | 38 → 43 of 52 | 117 → 117 of 483 |
| Validation 2019–2021 | 635 | 0.406 → 0.396 | 6.51 → 6.62 | 27 → 24 of 34 | 72 → 110 of 486 |
| **Holdout 2022–2023** | 409 | **0.482 → 0.471** | **7.31 → 7.38** | **19 → 20 of 27** | **89 → 114 of 292** |
| All years | 3,510 | 0.401 → 0.402 | 6.08 → 6.15 | 100 → 103 of 141 | 331 → 433 of 2,870 |

Paired intervals (2,000 row resamples), after − before: holdout ΔR² −0.011 [−0.063, +0.060],
ΔMAE +0.07 [−0.22, +0.38]; validation ΔMAE +0.11 [−0.11, +0.33]; all years ΔR² +0.001
[−0.024, +0.028], ΔMAE +0.07 [−0.03, +0.17].

**What it costs.** The forecast is as accurate; the alert is not as good. Quiet weeks alarmed
rise from 30.5% to 39.0% on the holdout and from 14.8% to 22.6% on validation, and the
classifier ranks onsets less well (AUC 0.773 → 0.705 and 0.874 → 0.822). On the holdout it no
longer ranks them better than the forecast itself (0.727). The alert thresholds were chosen for
the old classifier and were not re-chosen. The old model's outputs are at `8c046755`.

## Training rows need a last known value (`edf64987`)

After step 9 the forest over-forecast quiet weeks before 2016. Each beach's first
measured week has no earlier measurement in the weekly table, which starts in 2003 (the 2002
results are not used in training rows), so its last-value, lag and rolling features are empty and the imputer fills them with the column median (0.5–2 µg/g). At eight beaches
that week measured 54–140 µg/g, so the forest learned from a row that looks like a quiet
week with a huge target. A forecast is never made without a last known value, so these
rows were never examples of the task.

`edf64987` leaves training rows whose `last_observed_da_raw` is empty out of
`get_site_training_frame` (`DATECT_TRAIN_REQUIRE_HISTORY`, default `true`; `false`
restores them). That is 2 rows per beach (15 at Quinault, 21 at Coos Bay, 22 at
Newport: the first measured week and the gap-filled zero weeks before it). Nothing
else changed: the spike classifier has its own training rows, and its scores are
identical on all 3,510 rows. The forecasts before 2022 equal the research run's
row for row (3,101 rows). All-years run by period, before → after:

| Years | N | R² | MAE µg/g | Mean error when the measurement is below 5 | Hybrid alert: onsets caught, quiet weeks alarmed |
|---|---:|---|---|---|---|
| 2005–2010 | 805 | −0.190 → 0.227 | 2.95 → 1.49 | +2.52 → +0.68 | 3 → 3 of 5, 28 → 25 |
| 2011–2015 | 961 | 0.559 → 0.572 | 6.30 → 4.72 | +3.33 → +1.02 | 14 → 13 of 23, 35 → 28 |
| 2016–2018 | 700 | 0.213 → 0.212 | 12.11 → 12.14 | +10.62 → +10.70 | 39 → 38 of 52, 118 → 117 |
| Validation 2019–2021 | 635 | 0.409 → 0.406 | 6.57 → 6.51 | +2.94 → +2.93 | 27 → 27 of 34, 74 → 72 |
| **Holdout 2022–2023** | 409 | **0.473 → 0.482** | **7.34 → 7.31** | +5.32 → +5.27 | **20 → 19 of 27**, 89 → 89 |
| All years | 3,510 | 0.394 → 0.401 | 6.86 → 6.08 | +4.01 → +2.62 | 103 → 100 of 141, 344 → 331 |

Paired intervals (2,000 row resamples), after − before: holdout ΔR² +0.009
[−0.005, +0.026], ΔMAE −0.03 [−0.11, +0.05]; validation ΔR² −0.004 [−0.013,
+0.005], ΔMAE −0.06 [−0.11, +0.00]; all years ΔMAE −0.77 [−0.84, −0.71].

**What it costs, and what is left.** The alert loses one holdout onset (20 → 19 of 27)
and 3 of 141 over all years, and alarms 13 fewer quiet weeks over all years. The
over-forecast after large events (2016–2018 mean error +10.7 on weeks below 5, holdout
+5.3) is a different problem and is not fixed.

## One random forest at every beach (`1c9206c6`)

The per-site configuration picked XGBoost, a random forest or a blend per beach, with its
own feature list and hyperparameters, from a grid search. A comparison declared in advance
([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md) §3c) replaced it with the random
forest: it beat XGBoost on validation (ΔR² XGBoost − forest −0.160 [−0.405, −0.029]) and,
read once after the pick, on the holdout (−0.132 [−0.292, −0.024]).

| | Per-site configuration (`93518c7d`) | Random forest (`1c9206c6`) | ΔR² forest − per-site [95% CI] |
|---|---|---|---|
| Validation 2019–2021 (N = 635) | R² 0.423, MAE 6.55, onsets 27/34 | R² 0.409, MAE 6.57, onsets 27/34 | −0.014 [−0.095, +0.042] |
| Holdout 2022–2023 (N = 409) | R² 0.516, MAE 7.44, onsets 19/27 | R² 0.473, MAE 7.34, onsets 20/27 | −0.043 [−0.154, +0.030] |
| 5 seeds, all years (20%) | R² 0.448 ± 0.034, MAE 6.32 | R² 0.407 ± 0.035, MAE 6.75 | — |
| Paper sample (seed 123, 40%, all years) | R² 0.464, MAE 6.61 | R² 0.447, MAE 7.04 | — |

Both deterministic windows are ties. The samples that draw from all years fell because
the forest over-forecast early quiet weeks; `edf64987` (above) removed most of that.

## The retired per-site configuration (`93518c7d`)

These studies measured the per-site configuration, not the served model, and were not
re-run. The paper's appendix uses them. The configuration, its scripts and its switches
are at `aa761b33`; the outputs are in `results/ablation/`. One seed (42, 20%, N = 1,054),
baseline R² 0.459, MAE 6.35; ΔR² is paired on the same points.

| Study | ΔR² of each change |
|---|---|
| Components removed | gap-filled training rows −0.031; per-site configuration −0.095; observation-order lags −0.000; `pn_log` −0.001; 16 OAD features −0.026 |
| Feature groups removed | satellite +0.006; climate indices −0.007; BEUTI −0.001; discharge −0.001; PN −0.001; rolling DA +0.005; calendar +0.005; all environmental at once −0.010 |
| Models and features | XGBoost everywhere −0.026; random forest everywhere −0.031; all features everywhere +0.021; 4 features only −0.081; no monotone constraints +0.002 |
| Forest settings | depth 6 with 200 trees, depth 16 with 600, 800 trees, leaf 1: all ±0.000 |
| Forecast clip restored | at the 0.95 training quantile −0.101; at 0.99 −0.020 |

Switched off on the deterministic windows (at the time: an equal XGBoost/forest blend),
R² moved −0.079 [−0.258, +0.012] on validation and −0.097 [−0.268, +0.005] on the
holdout, with the same onsets caught. Those two outputs are in `results/chronological_no_per_site/`
at `aa761b33`, their prediction rows in `c2c5e08e`.

## What did not help

Every failed experiment is listed in
[`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md), "What was tried and did not help".

## Reproducing

```bash
# Hyak: every evaluation, in a disposable worktree
bash scripts/eval/golden_baseline.sh 6dba3e83 toxin-6dba3e83
# Spike-classifier importance
python scripts/eval/spike_classifier_importance.py

# Laptop, after copying the golden run's results/retro_seed123/ (the seed-123 retrospective
# parquets spike_detection_eval.py writes and reloads; not the dashboard's precomputed store)
.venv/bin/python scripts/eval/spike_detection_eval.py --seed 123 --sample-fraction 0.40
.venv/bin/python scripts/eval/spike_env_lead_analysis.py
.venv/bin/python scripts/eval/autocorrelation_diagnostic.py
.venv/bin/python scripts/eval/seed_stability_table.py
```

The retired per-site configuration and its ablations: check out `aa761b33` and follow its
version of this section. The paper draft's main tables: `a2de8dac`.
