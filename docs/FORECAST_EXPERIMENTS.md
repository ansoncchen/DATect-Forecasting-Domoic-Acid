# What was tried: forecast audit and experiments

What was adopted, what failed, and the comparisons declared before they were run. Most of
it was measured against the engine at `def401da` (per-site models, clipped forecasts;
holdout R² 0.497, validation 0.324), so read the differences, not the levels. Current
numbers are in [`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md).

Every table with every interval is in the long version of this page:
`git show aa761b33:docs/FORECAST_EXPERIMENTS.md`. The experiment code and per-experiment
outputs are on branch `claude/forecast-experiments-b1c907` (`779d419d`).

**How experiments are judged.** Validation is 2019–2021 (635 measurements, 34 onsets) and
2015–2018 is a second look (942 measurements, 74 onsets). The 2022–2023 holdout (409
measurements, 27 onsets) is read only after a choice. An **onset** is a measurement of 20
or more after a last known value below 20. Differences are paired on identical rows
(2,000 bootstrap resamples). Changing only the model seed moves R² by up to 0.007 and
onset AUC by up to 0.008, so smaller effects count as ties.

## 1. What was adopted

| Change | Commit | Why |
|---|---|---|
| No clip on forecasts | `0f4466d2` | The cap was a quantile of mostly gap-filled targets, far below real highs. ΔR² +0.102 / +0.090 / +0.053 (validation / 2015–2018 / holdout) |
| Forecast-row lags rebuilt like training rows | `c099f20b` | They were 13–19 days old. Classifier onset AUC +0.010 / +0.018 / +0.015, R² a tie |
| No-op classifier filter removed | `3f9bfba6` | It compared scaled values with 20 and kept every row |
| Onset scores and log-scale R² reported | `93518c7d` | The pooled R² rests on a few rows and one site |
| One random forest at every beach | `1c9206c6` | Declared comparison, §3c |
| Training rows need a last known value | `edf64987` | Each beach's first week, median-imputed, made the forest over-forecast quiet weeks |

## 2. Known weaknesses of the forecast

Found in the audit and still true unless noted. The shares are for the audited engine.

- **High values are under-forecast.** The forecasts' standard deviation was 0.54–0.62 of
  the measurements'; measurements of 40 or more were under-forecast by about 45 µg/g and
  held 74–80% of the squared error. Onsets were forecast at about 10 against 43 measured
  on validation. Persistence beats the model while toxin stays high; the model wins when
  it falls.
- **The pooled R² rests on few rows.** The ten worst rows held about 60% of the squared
  error, and without Coos Bay the holdout R² fell from 0.497 to 0.292.
- **Environmental columns are fresher in training rows than in forecast rows** (same week
  against one to two weeks older). This is a train/test mismatch, not leakage; dropping
  each group is a tie.
- **Data availability.** ONI can use a value published a few days later than the row
  allows; one Columbia River gauge serves every beach; the OAD autoencoder saw imagery of
  all years; satellite columns are median-imputed with no missing flag (fluorescence 41%,
  SST 12%). None moves the forecast measurably.

## What was tried and did not help

ΔR² and Δ onset AUC are validation / 2015–2018 unless noted.

**Targets, losses and post-processing**

| Tried | Result |
|---|---|
| log1p target | ΔR² −0.040 / −0.112, onset AUC −0.091 / −0.128 |
| log1p target with smearing | ΔR² −0.019 / −0.087, onset AUC −0.061 / −0.091 |
| sqrt target | ΔR² −0.016 / −0.050, onset AUC −0.074 / −0.081 |
| Tweedie loss | ΔR² −0.002 / −0.029, onset AUC −0.023 / −0.049 |
| Poisson loss | R² tie on validation, −0.039 on 2015–2018 |
| Pseudo-Huber loss | ΔR² −0.011 / −0.048, onset AUC −0.051 / −0.045 |
| Forecasting the change from the last value | ΔR² −0.071 / −0.079, onset AUC −0.131 / −0.189 |
| The same on horizon-consistent rows | R² tie; onset AUC −0.040 / −0.040 |
| Spike rows weighted ×3 | R² tie, MAE +0.77 |
| Per-site online bias correction (additive or multiplicative) | Only made up for the clip; −0.024 / +0.004 once it was gone |
| Blending in 10–30% persistence | Same: −0.009 at 20% once the clip was gone |
| Scaling forecasts ×1.2 | Tie, MAE +0.44 |
| Adding 10 or 20 × spike probability to the forecast | Onset AUC up (+0.057 / +0.026 for 10), but holdout MAE +0.81 and R² unchanged |
| Clip at a higher quantile, or over real rows only | Better than the old clip, worse than none |
| Regression alert at 10 or 14 instead of 12 | F2 0.740 and 0.718 against 0.734: flat |

**Training rows**

| Tried | Result |
|---|---|
| Training rows built exactly like forecast rows | R² tie, onset AUC +0.048 / −0.003, MAE +0.55 |
| The same with gap-filled rows kept | R² tie, onset AUC +0.058 / −0.010 |
| The same plus other beaches' DA and raw cell counts | Onset AUC +0.077 / +0.017, but holdout +0.014 [−0.042, +0.081] and MAE +0.39 |
| Real measurements only, no gap-filled rows | R² tie, MAE +0.59 |
| Recency weights (5- or 10-year half-life) | Tie |
| Last 8 years only | R² tie on validation, −0.098 on 2015–2018 |
| Forest leaves of at least 10 rows (on top of `edf64987`) | Validation MAE +0.16 [−0.01, +0.41]; not used |

**Features**

| Tried | Result |
|---|---|
| Dropping PN, OAD, ONI, discharge or satellite columns, or all environmental ones | All ties for R² (within ±0.02) and onsets (within ±0.01) |
| Other beaches' DA; raw cell-count features; age of the last measurement; no lags 1–4 | All ties |
| Lagged PN means, BEUTI derivatives, NEMO mooring, ESP offshore toxin, buoy wind | Each \|ΔR²\| < 0.003 (before the cleanup; code at tag `archive/pre-cleanup`) |
| Offshore transport (wind reversals, mooring, lagged offshore OAD) | None of seven variants passed (branch `claude/transport-trigger`, §7) |
| LiveOcean modelled sea level and salinity near each beach, six inputs (the public surface files have no currents) | Failed its declared test, so no large gain; a small one is not ruled out. At 10% of quiet weeks alarmed, the spike classifier caught 55 of 108 onsets in 2015–2021 against 52 (+3 [−6, +7]), AUC −0.004; the same columns from the wrong year caught 53 |
| The satellite autoencoder's 32 latent values instead of its error score (declared, 2015–2021) | Void by its own rule: the log-error half could not see even a planted signal. The latent values beat no control. On onsets, where the planted signal was seen, AUC was 0.800 against 0.796 for the engine without the 14 error-score columns, 0.800 with random numbers added and 0.806 with channel means; a small gain is not ruled out |
| OAD anomaly scores (16 columns) | No reliable gain: ΔR² −0.026 to +0.009 for removing them ([`PIPELINE_DEEP_DIVE.md`](PIPELINE_DEEP_DIVE.md)) |

**Models and tuning**

| Tried | Result |
|---|---|
| Per-site models, feature lists and weights | Tie with one shared forest (§3c); retired |
| Optuna over 18 per-site hyperparameters | Validation +0.07 R², holdout −0.16: overfit |
| Grid search over weights × clip | Its weights served until §3c; the clip was removed |
| Spark re-tune, weights and clip (`e76647bd`), then weights only | Per-site picks tie one shared rule; the weights-only proposal scored holdout R² 0.507 against 0.516. Neither adopted |
| Per-anchor XGBoost grid search | Changed 23% of predictions, no skill |
| 50/50 weights everywhere; no monotone constraints; depth 3; leaf 1 | Ties |
| Twice the XGBoost trees | R² tie, onset AUC −0.036 / −0.013 |
| One XGBoost across all sites | ΔR² −0.036 / −0.051, onset AUC −0.039 / −0.111 |
| One pooled level model against per-site models | Unsettled: holdout −0.079 [−0.263, +0.055] (§3b) |

**Spike classifier** (Δ onset AUC against the engine's 0.864 on validation)

| Tried | Result |
|---|---|
| Training only on weeks last seen below 20, as once documented | −0.023 [−0.046, −0.002] / −0.004 |
| Horizon-consistent rows | −0.058 / +0.026 |
| Horizon-consistent rows, last seen below 20 only | −0.076 [−0.147, −0.011] / +0.004 |
| The same plus the documented filter | −0.089 / −0.011 |
| Adding other beaches' DA, raw cell counts or both to those rows | −0.061 to −0.092 on validation |
| Adding other beaches' DA to the engine's rows | −0.012 |
| Using the error band's chance of 20 or more instead of the classifier | Fails the declared test ([`ERROR_BAND.md`](ERROR_BAND.md)) |

At a one-week lead, onset skill comes from the toxin's own history. In the pooled models
of §3b, removing the seven rolling DA features lowers onset AUC in all three families
(−0.029 [−0.057, −0.007] linear, −0.014 forest, −0.008 XGBoost). Removing any one
environmental group costs at most 0.004, and removing all of them raises it (+0.032
[+0.001, +0.068], +0.013, +0.029). That is validation only, with 34 onsets: it is no
licence to drop features. New field data, not more derived features, is the likely route
to better skill.

## 3b. One pooled model: declared comparison

**Declared before any pooled model was run.** One model across all 10 sites; one training
row per real measurement, built like a forecast row; no gap-filled rows, clip or per-site
settings. Three families with fixed default settings (logistic/Ridge, random forest,
XGBoost) and two feature sets: F1, the engine's features plus a site indicator; F2, F1
plus other beaches' DA and raw cell counts. Rule, validation only: highest onset AUC
wins, unless its paired interval against a simpler family includes zero, then the simpler
one; F2 only if it clearly beats F1. The holdout is run once and does not choose.

The rule picked **F1 linear**: no family differs significantly on F1 in any window.

| Onset AUC (rows with last known < 20) | Validation (34 onsets) | 2015–2018 (74) | Holdout (27) |
|---|---:|---:|---:|
| Last-value rule | 0.651 | 0.508 | 0.550 |
| Engine regression (per-site ensemble as the score) | 0.738 | 0.729 | 0.747 |
| Engine pooled classifier (committed) | **0.864** | 0.736 | 0.758 |
| Engine pooled classifier, refreshed lags (S4) | **0.874** | **0.754** | 0.773 |
| F1 linear (declared pick) | 0.740 | 0.736 | 0.744 |
| F1 RF | 0.759 | 0.722 | 0.755 |
| F1 XGBoost | 0.774 | 0.737 | **0.799** |
| F2 linear | 0.773 | 0.727 | 0.787 |
| F2 RF | 0.749 | 0.742 | 0.730 |
| F2 XGBoost | 0.786 | 0.742 | 0.790 |

| Level R² | Validation | 2015–2018 | Holdout |
|---|---:|---:|---:|
| Naive persistence | 0.213 | −0.111 | 0.225 |
| Engine, committed (per-site, clipped) | 0.324 | 0.230 | 0.497 |
| Engine, no clip (S2) | 0.426 | 0.320 | **0.550** |
| F1 linear (Ridge) | 0.364 | 0.276 | 0.447 |
| F1 RF | 0.437 | 0.284 | 0.471 |
| F1 XGBoost | 0.378 | 0.261 | 0.456 |
| F2 RF | **0.455** | 0.280 | 0.468 |

- **The onset half was already one model.** The engine's pooled XGBoost classifier is best
  or tied in every window, so it stayed.
- **For the level, one pooled model is not proven equal.** Against the unclipped per-site
  ensemble: validation +0.011 [−0.135, +0.147], holdout −0.079 [−0.263, +0.055] (F1
  forest).

## 3c. One algorithm at every beach: declared comparison (2026-11-15)

**Question.** The level forecast picks a model per beach: XGBoost alone at six, random
forest alone at three, 25/75 at Twin Harbors, plus per-beach feature lists and
hyperparameters. Those picks came from the removed weight × clip grid search, chosen
jointly with a clip that no longer exists. Replace them with **one algorithm and one
configuration at every beach**. **This subsection was written and committed before the run
it describes.**

**Candidates.** All features and one set of shared hyperparameters at every beach, no
clip: **X**, XGBoost alone, and **R**, the random forest alone. Training rows, the spike
classifier and the error band are unchanged. The 50/50 average and the per-beach
configuration are shown for reference.

**Rule (validation 2019–2021 only).**
1. **R² on every real measurement.** A paired bootstrap (2,000 resamples of the same rows)
   gives ΔR² = X − R. If its 95% interval excludes zero, the higher R² wins.
2. **If it includes zero (a tie),** the lower validation MAE wins.
3. **Reported, not used to pick:**
   - 2015–2018 R² and MAE;
   - the hybrid alert's onsets caught and quiet weeks alarmed with each candidate's
     regression part;
   - per-site R².

**Holdout.** 2022–2023 is read once, after the pick is committed, and reported for every
row; it does not change the pick. Adopting the pick as the served model is a separate
decision.

**Already seen before this declaration:** an older shared-settings run of the 50/50
average (validation R² 0.344, holdout 0.419), and the forest's forecasts with the
per-beach settings.

**Validation result and pick** (Hyak job 43274247 at `fa8160d2`, 19.6 min; summary in
`results/one_algorithm/`; scored by `scripts/eval/one_algorithm_compare.py ... validation`,
which is with its input rows at tag `model-choice-evidence`, `59bb0597`).
Committed before the holdout was read.

| | 2015–2018 R² / MAE | 2019–2021 R² / MAE | 2019–2021 alert: onsets caught, quiet weeks alarmed |
|---|---|---|---|
| X: XGBoost alone | 0.074 / 14.14 | 0.250 / 6.98 | 27 of 34, 72 of 486 |
| **R: random forest alone** | **0.275 / 13.37** | **0.409 / 6.57** | 27 of 34, 74 of 486 |
| 50/50 average (ref) | 0.202 / 13.54 | 0.344 / 6.72 | 27 of 34, 71 of 486 |
| Per-beach picks, committed (ref) | 0.314 / 12.86 | 0.423 / 6.55 | 27 of 34, 73 of 486 |

- **ΔR² X − R on 2019–2021: −0.160 [−0.405, −0.029].** The interval excludes zero, so
  **the rule picks R, the random forest alone.** 2015–2018 agrees: −0.201 [−0.380, −0.064].
- **XGBoost's loss is concentrated at Gold Beach and Newport** (per-site R² −0.47 vs 0.04
  and −0.75 vs −0.42). Elsewhere the two are within about 0.05 of each other.
- **Alert:** onset detection is the same for every row (27 of 34). The classifier carries
  it, and the regression part changes at most 3 quiet-week alarms.
- **Shared random forest vs per-beach picks:** validation R² 0.409 vs 0.423 and MAE 6.57 vs
  6.55. The per-beach picks were tuned on this window, so the gap overstates them.

**Holdout 2022–2023, read once after the pick** (`one_algorithm_compare.py ... holdout`):

| | R² [95% CI] | MAE | Onsets caught (of 27) | Quiet weeks alarmed (of 292) |
|---|---|---|---|---|
| X: XGBoost alone | 0.342 | 8.02 | 19 | 88 |
| **R: random forest alone (pick)** | **0.473 [0.190, 0.642]** | **7.34** | **20** | 89 |
| 50/50 average (ref) | 0.419 | 7.61 | 19 | 89 |
| Per-beach picks, committed (ref) | 0.516 [0.308, 0.654] | 7.44 | 19 | 87 |

- **The pick holds on the holdout:** ΔR² X − R = −0.132 [−0.292, −0.024].
- **Shared random forest vs per-beach picks:** ΔR² −0.043 [−0.154, +0.030] on the holdout
  (−0.014 [−0.095, +0.042] on validation), so a tie. The random forest has the lower MAE
  (7.34 vs 7.44) and catches one more onset.
- **Adopted afterwards in `1c9206c6`**: its golden re-run reproduces the R column exactly
  (635, 409 and 3,510 rows). The comparison did not look before 2015, where the forest
  over-forecast quiet weeks; `edf64987` found the cause and removed most of it
  ([`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md), "Training rows need a last known value").

## 3d. Toxin history only: declared comparison (2026-12-21)

**Question.** The served model takes 44 inputs. The satellite, climate and cell-count inputs
stop in December 2023, so it cannot forecast today. Does it do as well with only the 19 that
can be kept current from the public lab results: 16 from past DA and 3 from the calendar?
**This subsection was committed before the run it describes.**

**Candidates.** Same forest, settings, training rows, spike classifier and alert.
- **A:** the served model, from the committed all-years run (`results/chronological/`).
- **F:** the same with `DATECT_EXTRA_DROP_FEATURES` naming every other input: `oni`, `pdo`,
  `discharge`, `pn`, `pn_log`, `beuti`, `modis-flr`, `modis-sst`, `sst-anom` and the 16 `oad_*`.

**Run.** `chronological_eval.py --window 2003-01-01:2022-01-01` on Hyak at `aa761b33`. No
2022–2023 row is written or read.

**Rule.** F is good enough to replace A for live forecasts if all four hold on 2015–2021 pooled:
1. ΔR² (F − A): the 95% interval's lower end is above −0.10.
2. ΔMAE (F − A) is at most +0.30 µg/g.
3. The hybrid alert catches at most 2 fewer onsets than A.
4. The share of quiet readings alarmed rises by at most 3 points.

The interval is a paired bootstrap (2,000 resamples) over coast-wide calendar quarters, because
beaches move together. Reported, not used to decide: 2015–2018 and 2019–2021 separately,
Washington and Oregon separately, onset AUC, and the last value as a reference.

**Already seen.** Pooled models without these inputs scored about the same on 2015–2021 (§3b),
so a pass is expected. It would show the inputs are not needed, not that F is better.
Scored by `scripts/eval/toxin_only_compare.py` (at commit `3aaa2c64`).

**Result (2026-12-21): F passes all four checks.** Paired ΔR² +0.003 [−0.023, +0.034] over 28
quarters.

| Window | N | R² A / F | MAE A / F | Onsets caught A / F | Quiet alarmed A / F | Onset AUC A / F |
|---|---|---|---|---|---|---|
| 2015–2021 (decides) | 1,577 | 0.313 / 0.316 | 10.48 / 10.56 | 78 / 79 of 108 | 20.1% / 22.9% | 0.796 / 0.786 |
| 2015–2018 | 942 | 0.273 / 0.279 | 13.16 / 13.22 | 51 / 55 of 74 | 24.5% / 23.2% | 0.754 / 0.771 |
| 2019–2021 | 635 | 0.406 / 0.396 | 6.51 / 6.62 | 27 / 24 of 34 | 14.8% / 22.6% | 0.874 / 0.822 |
| Washington | 866 | 0.607 / 0.595 | 5.33 / 5.41 | 24 / 25 of 38 | 10.9% / 11.8% | 0.737 / 0.760 |
| Oregon | 711 | 0.210 / 0.218 | 16.75 / 16.84 | 54 / 54 of 70 | 33.5% / 39.0% | 0.789 / 0.757 |

The forecast is as accurate without the 25 other inputs. The alert check passes narrowly: quiet
alarms rise 2.8 points against a limit of 3. In 2019–2021 the alert is worse on both counts
(3 fewer onsets, 7.8 points more quiet alarms), so the pooled pass hides a recent loss. F is
acceptable for a live forecast that A cannot make at all; it is not a better model, and its
alert needs watching. The 2022–2023 holdout was not used.

**Adopted (2026-12-25).** F replaces A at every beach and for every week, because A cannot
forecast the present and the site should run one model. This was decided on the numbers above and
on a replay of autumn 2026, where F's error was larger than repeating the last value (MAE 18.0
against 15.0 µg/g, 51 samples) and its alert caught 2 of 4 sudden rises. It was decided before F
was scored on 2022–2023; that window is read once more to report the new headline numbers. A's
results are at commit `8c046755`.

**On 2022–2023, read once after adoption (A / F, N = 409):** R² 0.482 / 0.471, MAE 7.31 / 7.38,
onsets caught 19 / 20 of 27, quiet weeks alarmed 30.5% / 39.0%, onset AUC 0.773 / 0.705. The
same picture as 2019–2021: equal forecasts, more false alarms.

## 3e. New years, 2024 to November 2026: declared before scoring (2026-12-26)

The dataset now runs to 29 November 2026 (it ended in November 2023), with 520 more public lab
results at nine beaches: WDFW's beach pages, and for Oregon the state's sheet, whose copies at the
Internet Archive cover December 2023 to November 2025. **This subsection was committed before the
served model was scored on these years.**

- **What is scored.** The served model (§3d) as it is: no setting, threshold or input changes.
  Every real measurement in `[2024-01-01, 2026-11-30)`, each forecast made from data up to a week
  before it. Same metrics as the holdout, with persistence on the same rows.
- **Nothing hangs on the result.** It is reported whatever it is, beside the 2022-2023 holdout,
  which stays the headline because it is the number earlier versions can be compared on.
- **Already seen.** The replay of autumn 2026 (§3d: 51 samples, model MAE 18.0 against 15.0 for the
  last value) overlaps the end of this window. The rest was never forecast.
- **Not like the older years.** Oregon's results carry the report date, 1 to 6 days after
  sampling. Quinault has no newer public results, Cannon Beach one, Kalaloch seven.
- **The holdout gains rows.** Results from December 2023, missing before, fall inside
  `[2022-01-01, 2024-01-01)`. Forecasts for measurements up to November 2023 must not change.

**Note, 2026-12-30, before any 2024–2026 result of this run was seen.** A measurement is scored
once its beach has a third of its measurements behind it. That total counted every measurement, so
the 520 new results would have dropped 145 of the 3,510 older points from the all-years run. The
total is now counted on measurements before 2023-12-01 (`config.HISTORY_TOTAL_BEFORE`), so all 3,510
stay. The points above and their criteria are unchanged.

**Result (`da845546`, 2026-12-31).** 428 measurements, 55 of them at 20 or more.

| | Served model | Last value | Ridge |
|---|---|---|---|
| R² | 0.216 [−0.434, 0.452] | 0.231 | 0.332 |
| MAE µg/g | 11.18 [7.97, 14.82] | 10.04 | 10.36 |
| R² / MAE without Gold Beach (N = 359) | 0.564 / 4.16 | 0.578 / 3.89 | 0.631 / 3.87 |

- **The forecast does not beat repeating the last value**: MAE +1.14 [−1.32, +3.71]. Ridge scores
  higher on these rows; no choice is made from that, as declared.
- **The alert does add something.** It caught 18 of 20 onsets and alarmed on 89 of 354 quiet
  weeks. Alerting on the highest last values as often catches 10. Classifier onset AUC 0.884.
- **The holdout's older 409 forecasts did not change**; 11 results from December 2023 joined it.
- The rerun matches the first run of these years (`062ad07a`) on all 428 forecasts.

## 4. Shortlist and one-time holdout check

Five changes were fixed from validation and 2015–2018, committed, then run once on the
holdout against the audited engine (R² 0.497, MAE 7.60, classifier onset AUC 0.758).

| # | Change | Holdout result | Verdict |
|---|---|---|---|
| S1 | Clip quantile over real rows only | ΔR² +0.046 [−0.002, +0.110], MAE −0.17 | Holds; S2 is better |
| S2 | No clip | ΔR² +0.053 [−0.013, +0.118], MAE −0.22 | Adopted |
| S3 | Forecast + 10 × spike probability | ΔR² −0.000, MAE +0.81, onset AUC +0.016 [−0.008, +0.046] | Not adopted |
| S4 | Classifier with refreshed forecast-row lags | Onset AUC +0.015 [−0.033, +0.065]; alert 19 of 27 at 29.1% quiet alarms (was 18 at 30.5%) | Adopted |
| S5 | Horizon-consistent rows + other beaches' DA + raw cell counts | ΔR² −0.010 [−0.080, +0.046], MAE +0.39, onset AUC +0.014 [−0.042, +0.081] | Not adopted |

## 5. Later onset research

Later rounds tried to catch more onsets (branches `claude/onset-experiments` and
`claude/transport-trigger`); no alert change passed. The research set the dashboard's
Warning level at a classifier score of 0.35 (14 of 34 validation onsets, 10 of 27 on the
holdout) and found the training-row problem fixed in `edf64987`.
