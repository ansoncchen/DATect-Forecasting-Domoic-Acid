# How DATect works: data, features, forecast

One page for the whole path, from raw files to a forecast a week ahead, and why none of it
sees the future. Part 1 is the forecast engine (`forecasting/raw_forecast_engine.py`),
part 2 the dataset it reads, part 3 the satellite anomaly features. Current results are in
[`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md); how to re-run them is in
[`QUICKSTART_FOR_REVIEWERS.md`](QUICKSTART_FOR_REVIEWERS.md).

# Part 1: the forecast engine

## Configuration

| Source | Holds |
|---|---|
| `config/tuned_hyperparameters.json` | Model settings, alert thresholds, dropped features and evaluation windows, with where each came from. Loaded by `forecasting/tuned_config.py` |
| `config.py` | Paths, the 7-day horizon, seeds, category bins, gap-fill constants, sampling fractions and the few `DATECT_*` switches |

`config.py` reads the switches when it is imported, so an experiment that changes one runs
the engine in a fresh process (`scripts/eval/_subprocess.py`).

## Inputs

- **Raw DA measurements** — `raw_data_forecaster.load_raw_da_measurements()` reads the 10 CSVs in `config.ORIGINAL_DA_FILES` (`data/raw/da-input/`). Two schemas are detected per file: `CollectDate` + `Domoic Result`, or `Harvest Month/Date/Year` + `Domoic Acid`. Values and dates are parsed by `forecasting/measurements.py` (below-detection `"<1"` becomes LOD/2 = 0.5; part 2). Several samples on one site-day (1,184 site-days; the CSVs record no species or station) collapse to their maximum, like the weekly MAX used for training targets. Output: `[date, site, da_raw]`, one row per site-day. These are the only evaluation targets.
- **Processed weekly dataset** — `data/processed/final_output.parquet` (Monday rows, environmental + satellite + OAD columns, and the gap-filled `da`/`pn`).

## Features (`_load_feature_frame` → `build_raw_feature_frame`)

1. `add_temporal_features` (`feature_utils.py`): `sin_day_of_year`, `cos_day_of_year`, `month`.
2. `aggregate_raw_to_weekly`: raw DA bucketed to the Monday of its week using **MAX**, then left-joined onto the processed rows by `(site, date)`. Most rows have `da_raw = NaN`.
3. `pn_log = log1p(pn)`.
4. Persistence: `last_observed_da_raw` (per-site forward fill of `da_raw`) and `weeks_since_last_spike` (weeks since `da_raw >= SPIKE_THRESHOLD`; 999 if none), both from observations before the row's own week, so a row never sees its own target.
5. Rolling stats, computed on that already shifted `last_observed_da_raw`, so the current row never contributes: window 4 → mean, std, max; windows 8 and 12 → std, max.
6. Observation-order lags (`create_raw_lag_features`, `LAG_FEATURES = [1, 2, 3, 4]`): `da_raw_prev_obs_1..4` are the Nth most recent real measurements strictly before the row date; `da_raw_prev_obs_2_weeks_ago` and `_3_weeks_ago` give their age; `da_raw_prev_obs_diff_1_2` is the latest change. Grid-shift lags would be mostly NaN on sparse sampling.

The model uses **19 features** at every beach: 3 calendar, 2 persistence, 7 rolling and 7 lag features, all from past DA and the date. `config.EXCLUDED_FEATURES` leaves out the rest of the dataset (lists and reasons in the tuned JSON): `zero_importance_features`, and `unrefreshable_features`, the 25 satellite, climate, river, algae and OAD columns that stop in December 2023. The model used those 25 until December 2026 ([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md) §3d).

## Training and test rows

Every prediction trains fresh models; nothing is pre-trained.

- **Anchor** = `test_date − FORECAST_HORIZON_DAYS` (7 days). The anchor is the knowledge cutoff.
- **Training rows** (`get_site_training_frame`): the site's weeks that end by the anchor (`date + 6 days <= anchor`, `week_complete_by`; a weekly row is labelled with its Monday but holds Monday–Sunday). With `USE_INTERPOLATED_TRAINING` (default true, `DATECT_USE_INTERPOLATED_TRAINING`), every row with a non-null gap-filled `da` is kept; the target is the real `da_raw` where one exists, otherwise `da`. `_is_interpolated` marks the filled rows. With `TRAIN_REQUIRE_HISTORY` (default true, `DATECT_TRAIN_REQUIRE_HISTORY`), rows with no last known value (`last_observed_da_raw` empty: each site's first measured week and the gap-filled weeks before it) are left out; their median-imputed features made a large first measurement look like a quiet week. At least `MIN_TRAINING_SAMPLES = 10` rows are required.
- **Test row** (`get_site_anchor_row`): the latest processed row whose week ends by the anchor, so its Monday is 13–19 days before `test_date` (a row more than 28 days before the anchor is refused). Its `date` is reset to `test_date` so only the calendar features describe the target date.
- **Persistence recompute** (`recompute_test_row_persistence_features`): every persistence feature (`last_observed_da_raw`, `weeks_since_last_spike`, the observation-order lags and the rolling statistics) is rebuilt from real daily measurements dated on or before the anchor, exactly as `build_raw_feature_frame` builds the training row of the target's week: weekly maxima of the weeks before it, where the anchor's week holds only the days up to the anchor. The anchor row's own lags stop one to two weeks earlier, so they are not used (`tests/test_leakage_audit.py::TestTestRowMatchesTrainingRows`).
- **Leak check** (`_verify_no_data_leakage`): asserts that no training week ends after the anchor and that the test date is after it. A failed check raises and stops the run.

## Preprocessing (`create_transformer`)

Keys, targets and the gap-fill marker (`NON_FEATURE_COLUMNS`) and `config.EXCLUDED_FEATURES`
are dropped. The remaining numeric columns that are not entirely empty go through
`SimpleImputer(median)` → `MinMaxScaler`, fit on the training rows only.

## Models (`raw_model_factory.py`)

Every model is seeded with `config.MODEL_SEED` (42). The forecast is the random forest
alone; XGBoost and Ridge are fitted beside it for comparison.

| Model | Details |
|---|---|
| Random forest (served; the API calls it `ensemble`) | `rf_base_params`: 400 trees, depth 12, leaf 3, the same at every beach. Chosen over XGBoost in a declared comparison ([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md) §3c) |
| XGBoost | `xgb_base_params`, never decreasing in `last_observed_da_raw`, `raw_obs_roll_max_4` and `raw_obs_roll_mean_4` |
| Naive persistence | Last real DA at or before the anchor, however old. A site with no earlier measurement gets no forecast |
| Ridge (`linear`) | `linear_regression_alpha` on the same features |

Forecasts are floored at 0 and have no upper limit.

**One function.** The retrospective evaluation and the dashboard's single forecast both
call `RawForecastEngine._point_forecast`, so the dashboard shows the evaluated model.
XGBoost trains on one thread: with more, its sums can round differently, and one in 50
precomputed forecasts once differed in the last float32 bit. Stored rows and responses
keep an `ensemble_weights` field, now always `[0, 1, 0]` (XGBoost, forest, naive).

## Spikes, alerts and categories

One convention everywhere (`forecasting/metrics.py`, `config.py`): **reaching a threshold
counts**.

- **Spike**: actual DA `>= SPIKE_THRESHOLD` (20 µg/g). `metrics.exceeds()` is always `>=`; `metrics.detection_scores()` computes recall, precision, F1, F2, FNR, FPR from confusion counts with scikit-learn's formulas.
- **Regression alert**: forecast `>= SPIKE_REGRESSION_ALERT_THRESHOLD` (12 µg/g).
- **Hybrid spike alert** (`spike_alert` in each result): pooled spike-classifier probability `>= SPIKE_ALERT_PROB_THRESHOLD` (0.1) **or** the regression alert. The classifier (`ClassificationAdapter.train_spike_binary_classifier`) is an XGBoost model trained per prediction on real measurements from all sites up to the anchor (at least 30 rows), on every row, including weeks already above 20 (the lag and rolling DA features stay), without `last_observed_da_raw` / `weeks_since_last_spike`, with balanced class weights and `SPIKE_CLASSIFIER_PARAMS`. If it cannot be trained, the regression rule alone decides.
- **Risk categories**: `DA_CATEGORY_BINS` with `pd.cut(..., right=False)`: Low `[0, 5)`, Moderate `[5, 20)`, High `[20, 40)`, Extreme `>= 40`. A value on a boundary belongs to the higher category. `ClassificationAdapter.threshold_classify` bins the regression prediction into `predicted_category`. Regression is the only task: `task != "regression"`, or a `model_type` outside `SUPPORTED_MODELS` (`ensemble`, `xgboost` or its alias `xgb`, `rf`, `naive`, `linear`), raises `ValueError`.

## Single forecasts (dashboard and `/api/forecast/*`)

`generate_single_forecast(data_path, forecast_date, site, task, model_type)` calls
`_point_forecast`, then adds the chosen model's prediction, the category and the spike
alert. The engine computes no prediction interval: `/api/forecast/enhanced` draws the 80%
conformal band (`backend/band.py`, [`ERROR_BAND.md`](ERROR_BAND.md)) for the served model
only. Weekly dates come from the precomputed store when its rows match the running code
([`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md)).

## Retrospective evaluation (`run_retrospective_evaluation(task, model_type, max_test_samples)`)

1. Candidates: raw measurements on or after `MIN_TEST_DATE` whose site already has at least `max(ceil(HISTORY_REQUIREMENT_FRACTION · site total), MIN_TRAINING_SAMPLES)` measurements on or before the anchor (`HISTORY_REQUIREMENT_FRACTION = 0.33`).
2. Per-site sample of `ceil(TEST_SAMPLE_FRACTION · site total)` points (`TEST_SAMPLE_FRACTION = 0.20`), drawn with `RandomState(config.RANDOM_SEED)`.
3. Each point runs `_point_forecast` in parallel (`joblib`, `N_JOBS = -1`).
4. The `ensemble` column is the forest's forecast, `predicted_da` is set from the requested `model_type`, categories are derived, and duplicate `(date, site)` rows are dropped.

`scripts/eval/chronological_eval.py` instead scores every real measurement in a date window (validation `[2019-01-01, 2022-01-01)`, holdout `[2022-01-01, 2024-01-01)`, from the JSON's `eval_windows`).

**Seeds.** `RANDOM_SEED` (42) only chooses test points; evaluation scripts set it per run (123 for the paper sample, 42–46 for multi-seed). `MODEL_SEED` (42) seeds every fitted model, so serial, joblib and Spark runs train identical models regardless of the sampling seed.

## Leakage safeguards (summary)

- Training weeks end by the anchor (`date + 6 days <= anchor`); `_verify_no_data_leakage` checks it for every prediction.
- Test-row environmental features come from the last processed row whose week ends by the anchor; satellite, climate-index and OAD columns carry their own reporting lags from dataset creation.
- `da_raw` and `da` never enter the feature matrix.
- Lags and rolling stats use only observations strictly before the row; test-row persistence and the naive baseline use real measurements only.
- Gap-filled `da` is a past-only exponential decay (part 2) and is used only as a training target, never as a test target.
- Imputer and scaler are fit on training rows only.

Tests: `tests/test_leakage_audit.py`.

# Part 2: the dataset

## Output dataset

`data/processed/final_output.parquet` (tracked in git):

- One row per site per Monday from 2003-01-06: 10 sites × 1,095 weeks to 2023-12-25, then 9 sites × 152 weeks to 2026-11-23 (none for Quinault, which has no newer public results) = 12,318 rows. After 2023 only `da` is filled (`scripts/data/add_state_results.py`). The daily update adds the weeks from `config.DATASET_END` on.
- **33 columns**: `date`, `site`, `lat`, `lon`, `oni`, `pdo`, `discharge`, `da`, `pn`, `beuti`, 7 satellite columns (`chla-anom`, `modis-chla`, `modis-flr`, `modis-k490`, `modis-par`, `modis-sst`, `sst-anom`) and 16 OAD columns (14 score features + 2 cloud fractions, below).
- Column names are lowercase. `date` is stored as a string `"MM/DD/YYYY"`; call `pd.to_datetime(df["date"])` before joins.
- `da` and `pn` are gap-filled weekly series used as training targets/features. Evaluation never scores against them; it uses the raw measurements in `data/raw/da-input/`.

## Rebuilding: use the offline path first

`scripts/data/dataset_creation.py` rebuilds everything from scratch, which re-downloads every MODIS chunk and the PDO / ONI / BEUTI series from NOAA ERDDAP plus USGS streamflow. There is no tracked satellite cache and ERDDAP downloads are slow and unreliable, so **do not re-run it for changes that only touch measurements or OAD features**. Use:

```bash
# da, pn: re-parse data/raw/{da,pn}-input and redo the decay fill
.venv/bin/python scripts/data/rebuild_final_output.py --recompute measurements

# oad_*: recompute the 16 OAD features from data/processed/oad_scores.parquet
#        and data/processed/oad_cloud_fractions.parquet
.venv/bin/python scripts/data/rebuild_final_output.py --recompute oad

# compare only (exit 1 if anything would change); --output PATH writes elsewhere
.venv/bin/python scripts/data/rebuild_final_output.py --recompute all --check
```

The script imports `scripts/data/dataset_creation.py`'s own functions (`process_da`, `process_pn`, `compile_da_pn`, `add_oad_features`) without running `main()`, keeps every environmental and satellite column unchanged, and preserves the existing row order, column order, dtypes and date format. It prints per-column change counts. Recompute only what changed: the `*_30day_trend` OAD columns use `np.polyfit`, whose last bits differ across machines.

**Switching the OAD checkpoint.** DATect reads one tracked copy of a checkpoint's regional scores, `data/processed/oad_scores.parquet` (currently `ae_3d_l32_c4_t4_s42_mae070`). To change it:

```bash
.venv/bin/python scripts/data/export_oad_features.py ae_3d_l32_c4_t4_s42_mae070 \
    [--scores-dir /path/to/oad/outputs/scores]   # default: oad/outputs/scores (generated on Hyak)
.venv/bin/python scripts/data/rebuild_final_output.py --recompute oad
```

The export checks the schema (`date, region, method, aggregation, score, checkpoint`), a single method with `aggregation == "mean"`, every region a DATect site maps to, and unique `(date, region)`. The cloud-fraction input does not depend on the checkpoint. The MODIS Delta lake produces it (`python -m datect_spark.modis_lake export` on Hyak, from the gold `oad_region_valid_frac` table; see `datect_spark/RESULTS.md`).

Run the full `scripts/data/dataset_creation.py` only when environmental or satellite sources themselves change (new date range, new variable). Heavy runs belong on Hyak (see [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md)).

## Measurement parsing (`forecasting/measurements.py`)

One implementation shared by `scripts/data/dataset_creation.py` (weekly `da`/`pn`) and `raw_data_forecaster.load_raw_da_measurements` (evaluation targets, and every measurement the API shows):

| Function | Rule |
|---|---|
| `parse_da_values` | Numeric strings as-is. Below-detection values `"<x"` become **x / 2** (LOD/2; `"<1"` → 0.5), so non-detects are real low observations, training targets and test points. Anything else non-numeric → NaN. |
| `parse_pn_values` | Accepts thousands separators (`"12,345"`, `"1,234,567"`). Ambiguous strings such as `"999,99"` stay NaN. |
| `parse_dates` | Strips surrounding whitespace before parsing; unparseable dates (e.g. typos) → NaT and the row is dropped. |

DA files use one of two schemas: `CollectDate` + `Domoic Result`, or `Harvest Month` / `Harvest Date` / `Harvest Year` + `Domoic Acid`. PN files need a `Date` column and exactly one column whose name contains both "pseudo" and "nitzschia". CSVs are read with pandas (Polars rejected several raw files). Same-day DA samples are kept as separate rows in the CSVs; every consumer aggregates them with **max** (weekly `da` here, weekly training targets and the one-row-per-site-day evaluation targets in `raw_data_forecaster`).

## Full pipeline (`scripts/data/dataset_creation.py` `main()`)

1. **CSV → Parquet** for the DA/PN inputs (temporary files, deleted at the end).
2. **Satellite** (`generate_satellite_parquet`): for each site and variable in `SATELLITE_DATA` (`scripts/data/sources.py`), download month-sized chunks from ERDDAP (avoids output caps), stitch, and average over a per-site bounding box (0.2° for the seven northern sites, 0.4° for Newport, Coos Bay and Gold Beach). The result is cached at `SATELLITE_CACHE_PATH` (`data/intermediate/satellite_data_intermediate.parquet`, git-ignored) and reused unless `FORCE_SATELLITE_REPROCESSING = True` in the script.
   - 8-day composites: `erdMWchla8day`, `erdMWsstd8day`, `erdMWpar08day`, `erdMWcflh8day`, `erdMWk4908day`.
   - Monthly anomalies: `osu2ChlaAnom`, `osu2SstAnom`.
3. **DA / PN** (`process_da`, `process_pn`): parse as above, bucket by ISO week (`%G-%V`, Monday), weekly **MAX** per site.
4. **Environmental series**: USGS discharge (site 14246900, daily), PDO and ONI (monthly means of the ERDDAP series), BEUTI (daily, interpolated to each site's latitude by inverse-distance weighting with power 2).
5. **Weekly lattice** (`generate_compiled_data`): every site × Monday, with `lat`/`lon` from `config.SITES`.
6. **Merges** (`compile_data`, `compile_da_pn`, `add_satellite_data`, then BEUTI), with the lags in the next section.
7. **Gap fill** of `da` and `pn` (below).
8. **OAD features** (`forecasting/oad_features.add_oad_features`), when `data/processed/oad_scores.parquet` exists; the 2 cloud columns stay NaN if `oad_cloud_fractions.parquet` is missing.
9. **Select, rename, write**: `final_core_cols` + sorted `sat_*` columns + OAD columns; date to `"MM/DD/YYYY"`; write `config.FINAL_OUTPUT_PATH`.

**Adding a column:** `final_core_cols` is an allow-list, so a new column is silently dropped unless it is added there (or appended to `final_cols` like the OAD block). Satellite columns are renamed **by position** after sorting the `sat_*` names, so adding a satellite variable shifts the mapping; update `sat_mapping` too.

## Temporal safeguards

Each source is lagged so that a row dated *R* holds only information available by *R*. The forecasting engine then reads environmental values from the latest row whose week ends by the anchor (target date − 7 days).

| Column(s) | How it is joined to row date *R* | Why |
|---|---|---|
| 8-day satellite (`modis-*`) | Latest composite with timestamp ≤ *R* − 7 days (`merge_asof`, backward, per site) | Processing / availability delay of composites |
| Monthly anomalies (`chla-anom`, `sst-anom`) | Value for month(*R*) − 2; falls back to month(*R*) − 1 when that month is missing | Monthly products are published after the month ends |
| `pdo`, `oni` | Monthly mean for month(*R*) − 2 | Reporting delay of climate indices |
| `discharge` | Latest daily value at or before *R*, within 7 days (`merge_asof`, backward) | Daily gauge data are available in near real time |
| `beuti` | Daily value on *R*; per-site forward fill, then the overall median for anything left | Upwelling regimes persist; 0 would wrongly mean "neutral" (BEUTI can be negative) |
| `oad_*` | Scores up to *R* − 5 days (part 3) | MODIS 8-day composites behind the OAD scores are centered on their date |
| `da`, `pn` | Weekly MAX of measurements in the ISO week of *R*, then past-only gap fill | Worst-case exposure; the fill never looks forward |

Satellite, climate and discharge values that cannot be matched stay NaN; the engine median-imputes them from training rows.

## Gap filling of `da` and `pn`

`compile_da_pn` applies `biological_decay_fill` per site after the weekly merge, using `config.py` constants:

| Series | Decay rate per week | `*_MAX_GAP_WEEKS` |
|---|---|---|
| DA | `DA_DECAY_RATE = 0.2` (half-life ≈ 3.5 weeks) | `DA_MAX_GAP_WEEKS = 2` |
| PN | `PN_DECAY_RATE = 0.3` (half-life ≈ 2.3 weeks) | `PN_MAX_GAP_WEEKS = 4` |

A missing week *k* weeks after the last value *v* gets *v* · exp(−rate · *k*). Only earlier values are used, so the fill is causal. Weeks before a site's first measurement are set to 0.

**The gap limit does not limit anything:** the loop fills at most `*_MAX_GAP_WEEKS` weeks
at a time, but each filled week then seeds the next stretch, so a gap of any length decays
until the next real measurement. Changing this needs
`rebuild_final_output.py --recompute measurements` and a re-run of the evaluation.

Why decay rather than linear interpolation or unlimited forward fill: interpolation uses the next measurement (future information), and forward fill makes stale toxin levels persist indefinitely. Exponential decay is past-only and lets a reading fade toward zero. The fill affects only training targets (with `USE_INTERPOLATED_TRAINING`) and the `pn`/`pn_log` features; evaluation targets are always raw measurements.

## Why weekly MAX on ISO weeks

- Monday-anchored ISO weeks (`%G-%V`) give every source the same weekly boundaries.
- MAX keeps the worst-case toxin reading and the bloom peak for PN; a single high sample in a week is what matters for closures.

# Part 3: satellite anomaly (OAD) features

The `oad/` subproject trains an autoencoder on MODIS imagery and scores how unusual each
coastal region looks each day ([`../oad/README.md`](../oad/README.md)). DATect reads the
scores of one checkpoint, `ae_3d_l32_c4_t4_s42_mae070`, into its dataset; the model stopped
using them in December 2026 (§3d). Each day and region reaches DATect
as one number, the mean reconstruction error; the autoencoder's 32-dimensional latent
state is not used. A declared test of it was void, and it beat no control
([`FORECAST_EXPERIMENTS.md`](FORECAST_EXPERIMENTS.md)).

**They do not help the beach forecast.** Removing all 16 columns moved R² by −0.026 on one
20% sample, +0.009 on 2019–2021 and −0.016 on 2015–2018 (per-site model, since retired):
small, and the sign changes. An earlier checkpoint (`mae050`) gave the same answer. They
are kept in the dataset as a record. Offshore, the score does follow *Pseudo-nitzschia* cell
counts modestly at one mooring ([`../oad/RESULTS.md`](../oad/RESULTS.md)). What the
integration work found:

- Beach DA is almost uncorrelated with raw chlorophyll and with the OAD score at lags of
  0 to 16 weeks; the SST anomaly, already a feature, was the strongest satellite correlate.
- The autoencoder learns the yearly bloom cycle as normal, so blooms do not look unusual
  to it.
- Offshore records (Moore et al. 2021,
  [J. Mar. Sci. Eng. 9(3):336](https://www.mdpi.com/2077-1312/9/3/336)) show cells and
  toxin rising about two days *before* surface chlorophyll, so colour lags the bloom.

To measure the effect again, take them out of `unrefreshable_features` in the tuned JSON in
a disposable worktree and compare with the seed-to-seed noise.

## The path of the scores

```
oad/outputs/scores/<checkpoint>.parquet           (Hyak; daily regional scores, not tracked)
   └─ scripts/data/export_oad_features.py <checkpoint>
        → data/processed/oad_scores.parquet         (tracked; schema-checked copy)
data/processed/oad_cloud_fractions.parquet          (tracked; from the MODIS Delta lake,
                                                     datect_spark/modis_lake.py export)
   └─ forecasting/oad_features.py: add_oad_features()
        → 16 oad_* columns in data/processed/final_output.parquet
```

## The 16 features

For a weekly row dated R at a site, using the daily score series of the site's
region (`oad_*`) and of the coastwide envelope (`oad_overall_*`):

| Feature (local / overall) | Definition |
|---|---|
| `oad_score` / `oad_overall_score` | 7-day mean ending at R − 5 |
| `…_lag1week` | 7-day mean ending at R − 12 |
| `…_lag2week` | 7-day mean ending at R − 19 |
| `…_30day_mean`, `…_30day_max` | over [R − 35, R − 5]; needs ≥ 5 daily values |
| `…_30day_trend` | least-squares slope (per day) over the same window |
| `…_zscore_doy` | `oad_score` standardized against earlier years' scores within ±16 days of the same day of year (needs ≥ 10 values) |
| `oad_valid_frac` / `oad_overall_valid_frac` | 7-day mean in-region valid-pixel (cloud-free) fraction ending at R − 5 |

That is 7 local + 7 overall score features + 2 cloud features. The cloud
fractions let the trees discount cloudy weeks: the OAD score correlates
moderately with valid-pixel fraction (r ≈ 0.4–0.5, `oad/RESULTS.md`).

Site-to-region mapping (`SITE_TO_REGION` in `forecasting/oad_features.py`):

| Region | Sites |
|---|---|
| Olympic Coast (WA) | Kalaloch, Quinault, Copalis |
| SW Washington / Long Beach | Twin Harbors, Long Beach, Clatsop Beach, Cannon Beach |
| Central Oregon | Newport, Coos Bay |
| Southern OR / N CA | Gold Beach |

## Why they cannot see the future

DATect rows are weekly (Monday). A forecast for `test_date` uses the latest row R
whose week ends by the anchor (`get_site_anchor_row()`: R + 6 ≤ `anchor_date =
test_date − 7`).
MODIS 8-day composites are centered: the composite labeled D covers roughly
[D − 4, D + 4]. Every OAD feature therefore anchors at D ≤ R − 5
(`LEAK_SHIFT_DAYS = 5`):

| Step | Constraint | Range |
|---|---|---|
| Forecast window | (anchor_date, test_date] | (test_date − 7, test_date] |
| Anchor row R | R + 6 ≤ anchor_date, weekly rows | [test_date − 19, test_date − 13] |
| Latest OAD day D | D = R − 5 | [test_date − 24, test_date − 18] |
| Latest MODIS day in that composite | D + 4 | [test_date − 20, test_date − 14] |

In the worst case (R = test_date − 13) the newest satellite pixel behind any OAD
feature is from test_date − 14, seven days before the anchor. The 30-day window and
the cloud fraction end at the same D; the day-of-year z-score uses only earlier
years. `tests/test_oad_features.py` covers the feature construction.

The shift also determines how much signal is left. The score's own skill is modest a
week ahead and near zero at two weeks (`oad/RESULTS.md`). DATect's newest OAD
value is 18–24 days before the target date.

## Coverage

The MODIS cube has no frames for 2009–2011, so all OAD features are missing for
those years and are median-imputed like any other missing feature. Coverage in
2003–2008 is sparser than from 2012 onward; the 2022–2023 holdout is almost
fully covered.
