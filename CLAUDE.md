# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository. Model
results live in `docs/CORRECTED_NUMBERS.md`; this file holds how to work here.

## Quick commands

```bash
.venv/bin/python run_datect.py                # API (:8000) + frontend (:3000) + browser
.venv/bin/python -m pytest tests/ -q          # test suite (20-35 s, order-independent)
cd frontend && npm run lint && npm test && npm run build

# Data: rebuild final_output.parquet offline (never re-download; see below)
python scripts/data/rebuild_final_output.py --recompute measurements   # da, pn
python scripts/data/rebuild_final_output.py --recompute oad            # oad_* features
python scripts/data/export_oad_features.py ae_3d_l32_c4_t4_s42_mae070  # OAD input
# oad_cloud_fractions.parquet comes from the MODIS Delta lake (Hyak): modis_lake.sbatch, step export

# Hyak: every evaluation that backs a reported number, in a disposable worktree
bash scripts/eval/golden_baseline.sh <git-ref> <label>
python scripts/eval/compare_golden.py <golden_root>/<a> <golden_root>/<b>

gh workflow run publish-image.yml -f store_tag=store-<commit>          # image, then the Render deploy (datect.onrender.com)
```

Local Python is `.venv/bin/python` (system `python3` lacks the deps). Install with
`pip install -r requirements.txt -r requirements-dev.txt -c constraints.txt`: the pins are the
versions behind the reported numbers.

## Hard rules

1. **Never re-download ERDDAP data.** MODIS satellite chunks, PDO, ONI and BEUTI all come
   from NOAA ERDDAP, which is too unreliable to re-fetch, and there is no local satellite
   cache. Treat the environmental columns in `data/processed/final_output.parquet` as frozen
   and use `scripts/data/rebuild_final_output.py` for anything derived from local files. (The
   code that downloaded them is last at `3aaa2c64`.)
2. **Heavy compute runs on Hyak** (the precomputed store's Spark build, retrospective/multi-seed/
   ablation evals). The laptop is for editing, tests and the dashboard.
3. **Leak-free, past-only training is non-negotiable.** A weekly row is labelled with its
   Monday but aggregates Monday-Sunday, so training and the anchor row use only weeks that
   end by the anchor (`date + 6 days <= anchor_date`, `anchor = test_date - 7 days`;
   `week_complete_by`). Test-time persistence features and the naive baseline come from raw
   daily measurements dated `<= anchor_date`; in training rows they use only earlier weeks.
   Test points are raw DA measurements only. Any new feature or
   imputer needs an explicit story for why it cannot see the future.
4. **Behavior-neutral refactors must reproduce the golden baseline exactly**
   (`compare_golden.py`: prediction parquets byte-identical; metric tables may differ only
   by ~1e-12 rounding). Behavior-changing fixes go in their own commit with before/after
   numbers, then the reported numbers are re-run and updated.
5. **Judge improvements on the leak-free raw retrospective**, not on the gap-filled weekly
   panel. Keep the gap-fill (synthetic training targets) and the model choice as separate
   experimental dimensions.

## Conventions that are easy to get wrong

- **Spike rule:** a value at a threshold counts. Spike = actual DA `>= 20` ug/g; the
  regression alert fires at predicted `>= 12`. Categories are left-closed bins
  `[0,5) [5,20) [20,40) [40,inf)` (`pd.cut(..., right=False)`). Use
  `forecasting/metrics.py` (`exceeds`, `detection_scores`, `bootstrap_samples`) instead of
  writing comparisons or F-scores by hand.
- **Measurement parsing** is in `forecasting/measurements.py`: `"<1"` (below detection) is
  LOD/2 = 0.5; PN counts with thousands separators (`"12,345"`) are parsed; dates are
  stripped of whitespace. All three readers (dataset build, evaluation targets, API) use it.
- **Same-day DA samples:** 1,255 site-days have several samples and 1,049 of those disagree
  (Gold Beach 2019-01-24 = [0, 190]; the CSVs record no species or station).
  `load_raw_da_measurements` returns one row per site-day at the **max**, like the weekly
  MAX used everywhere else. Never pick "the first" duplicate: it made the evaluation
  target depend on sort order and inflated the holdout R² reported until October 2026 (0.485 vs 0.419).
- **Seeds:** `config.RANDOM_SEED` only chooses retrospective test points;
  `config.MODEL_SEED` (42) seeds every model. Joblib/Spark workers re-import `config`, so
  patching `config` in the parent never reaches them; vary behavior through env vars.
- **One per-point forecast function:** the retrospective and `generate_single_forecast` both
  call `RawForecastEngine._point_forecast`. XGBoost (the regressor and the spike classifier)
  trains with `n_jobs=1`: with more threads its sums can round differently, so results would
  depend on the core count. An unknown `model_type` raises, and `ForecastRequest.model`
  rejects it with a 422; `task` is regression only.
- **Names that mislead:** `ensemble` is the served random forest alone. `predicted_da` from
  `_point_forecast` is XGBoost's forecast; the forest's is `predicted_da_rf`. Stored rows and
  responses keep `ensemble_weights`, always `[0, 1, 0]`.
- **The dashboard's forecast** (`/api/forecast/enhanced`, `backend/api.py::_forecast_payload`)
  is one engine run plus the 80% conformal band (`backend/band.py`, calibrated at request
  time from the committed all-years run), category chances from that band, and the alert's
  Quiet/Watch/Warning level (`forecasting.metrics.alert_parts`; Watch is the hybrid alert,
  Warning is the classifier at >= 0.35, chosen on validation). The engine computes no
  prediction interval.
- **A failed leak check or model stops the run.** `_point_forecast` catches nothing: add no
  `try/except`, or a leak would silently drop the point. Only too little data gives `None`.
- **Which measurements are scored:** those whose beach already had a third of its measurements by
  the anchor, the total counted before `config.HISTORY_TOTAL_BEFORE` (2023-12-01). The date is
  fixed so that adding results never changes which older points are scored.
- **Track record and reliability** (`backend/track_record.py`): window summaries are computed
  server-side from `results/chronological` joined with `results/conformal_band`; R²/MAE come
  verbatim from the runs' JSON. The dashboard computes no metric in the browser.
  Two analysis scripts (`spike_detection_eval.py`, `spike_env_lead_analysis.py`) list each
  site's state by hand.
- **The pooled spike classifier** is trained on a pooled imputer/MinMax encoding of all
  sites; test rows must be encoded with that same transformer (returned by
  `_build_pooled_spike_data`), not the per-site one.
- **`final_output.parquet`:** lowercase `date`/`site` columns; `date` is a `"MM/DD/YYYY"`
  string (`pd.to_datetime` before joins, `.dt.strftime("%m/%d/%Y")` before writing); 33
  columns including 16 OAD features.
- **The decay fill cascades:** each filled week seeds the next gap, so `*_MAX_GAP_WEEKS` does
  not limit fills; only weeks before a site's first measurement become 0.
- **API handlers are plain `def`** (FastAPI runs them in its thread pool). Model work inside
  `async def` blocks the event loop for every user. `/health` alone is async: it reads only memory
  and must answer while forecasts hold every thread. Forecasts not in the store are computed one
  at a time; a request that waits 120 s gets a 503. Settings such as task/model travel with
  each request; the server holds no per-user state (there is no `POST /api/config`).
- **The precomputed store** (`backend/precomputed.py`, `DATECT_PRECOMPUTED_DIR`): one Delta table
  (forecasts) built on Spark by `datect_spark/store.sbatch`.
  A row is served only if its `config_hash` matches the running API's: a hash of
  `forecasting/*.py`, `config.py`, `backend/visualizations.py`, `backend/records.py` (how stored
  rows are written: change the row format there, never in `api.py`), the tuned JSON,
  `final_output.parquet`, the raw DA CSVs, the `DATECT_*` variables those sources name, the numpy/pandas/sklearn/xgboost/scipy versions, the CPU architecture and the
  Python version. Any change there makes the store stale (misses, computed on demand; `/health`
  reports it) until it is rebuilt, and the image build refuses a stale store. The image pins
  those libraries and Python 3.10 to the Hyak Spark env (`constraints.txt`,
  `datect_spark/env-freeze.txt`); change them together. Only the `ensemble` model's forecasts are precomputed.
- **One dataset, in two parts.** Committed: results and weekly rows before `config.DATASET_END`
  (2026-11-30), served from the store and evaluated. After it: the daily update (`live/`).
  `live-update.yml` runs `live/update.py` and commits `samples.csv`, `forecasts.csv`, `latest.json`
  (This week) and `weeks.json` (Past weeks after `DATASET_END`) to the `live-data` branch;
  `backend/live.py` reads the two JSON files, so new forecasts need no deploy or store rebuild. The
  job builds an extended copy of the dataset in a temporary folder with the same functions.
  For anchors from `DATASET_END` on, the API serves only that update's Monday `ensemble`
  forecasts. `forecasts.csv` is append-only and never edited by hand; only forecasts issued before
  a result's `first_seen` are scored. A page whose layout changed must raise, never guess. Oregon
  non-detects count as 0, as in the older Oregon files.
- **To move `DATASET_END`** (about once a year: the daily job refits every week since then, within
  its 20-minute limit): `add_state_results.py --until <Monday> --samples samples.csv`, set
  `config.DATASET_END` and `eval_windows.recent_end` in the tuned JSON (a test compares them),
  then the golden run, the store, the pinned numbers, and a publish. A `weeks.json` made for
  another `DATASET_END` is ignored. A result published late for an earlier date enters only here;
  the daily job prints a warning when a page differs from the committed files.
- **Oregon dates:** results up to November 2023 carry the sampling date, later ones the report
  date (1 to 6 days after). Satellite, climate, river and algae columns end in 2023 and are empty after.
- **No forecast on an old result:** the API gives none when the last result is more than
  `config.MAX_RESULT_AGE_DAYS` (45) before the anchor, on every page and for every year. The
  evaluations still score every measurement.
- **Tests:** use the `fast_models` fixture in `tests/conftest.py` (class-scoped model shrinking,
  restored afterwards). Never mutate shared config dicts without restoring them; tests must
  pass in any file order.

## Env-var hooks (ablations and experiments)

Read at import by `config.py`, so set them in the
subprocess environment (see `scripts/eval/_subprocess.py`):

| Variable | Effect |
|---|---|
| `DATECT_USE_INTERPOLATED_TRAINING` | `false` trains on real DA rows only |
| `DATECT_TRAIN_REQUIRE_HISTORY` | default `true`: training rows need a last known DA value (each beach's first measured week in the weekly table and the weeks before it are left out); `false` restores them to reproduce earlier numbers |
| `DATECT_EXTRA_DROP_FEATURES` | CSV of extra features to drop |
| `DATECT_PRECOMPUTED_DIR` | API only: directory of the precomputed store's Delta table; hits are served, misses computed |

Backend/deploy variables (`DATECT_PRECOMPUTED_DIR`, `DATECT_LIVE_URL`, `ALLOWED_ORIGINS`,
`PORT`, `DATECT_USE_GRANIAN`, `VITE_API_URL`) are documented in `docs/DEPLOYMENT_GUIDE.md`. Set `ALLOWED_ORIGINS` in production.

## Evaluation protocol

- **Three chronological windows:** training = pre-anchor data (engine-enforced); validation =
  `[2019-01-01, 2022-01-01)` (tuning objective); holdout = `[2022-01-01, 2024-01-01)`
  (final report only, never a tuning objective). Defined in the tuned JSON's `eval_windows`,
  with a fourth, `recent` (2024-01-01 to `DATASET_END`), reported beside the holdout and used for
  no choice (`docs/FORECAST_EXPERIMENTS.md` §3e).
  Never call the holdout untouched: early development sampled all years (`5e381b35`) and it has
  been read many times to check changes (`docs/CORRECTED_NUMBERS.md`, "How often the holdout has been read").
- **Headline = deterministic chronological eval** (`scripts/eval/chronological_eval.py`):
  every real DA measurement in the window, no sampling. Confirm with the 5-seed bootstrap
  (seeds 42-46 at 20%, run by the golden job). Single-seed R² at N~1,000 is noise-dominated
  (std across seeds ~0.05 pooled, ~0.10 on the holdout rows); never report one seed alone.
- **The served model has no per-site tuning** (one random forest, shared settings; §3c of
  `docs/FORECAST_EXPERIMENTS.md`). The retired per-site configuration, its weight tuner and
  its ablation scripts are at commit `aa761b33`.
- **Never tune all dimensions at once.** A full Optuna search over 18 dims overfit badly
  (validation +0.07 R², holdout -0.16). Per-site fold CV with < 50 test points per fold is
  unreliable.
- **Results files:** `results/chronological` (headline), `results/multi_seed`,
  `results/paper_metrics`, `results/spike_metrics_seed123`, `results/final_verification`,
  `results/conformal_band`; `results/ablation` describes the retired per-site model. The
  dashboard reads the first and the last through `GET /api/metrics/summary`.
- **Error band:** `forecasting/conformal.py` calibrates each forecast only on errors of
  forecasts measured by its anchor; `docs/ERROR_BAND.md` holds the declared protocol. Its
  input is the all-years run (a step of `scripts/eval/golden_baseline.sbatch`), whose pooled
  metrics are not reported (pre-2019 rows overlap tuning). The API serves the band from that run
  and fails without it, so regenerate it whenever the engine's predictions change.

## Hyak

- SSH alias `klone-login` (ControlMaster; re-auth with `ssh klone-login 'whoami'` when it
  expires). Conda env `/gscratch/stf/ac283/envs/datect_scratch/bin/python` (Python 3.10).
- Submit sbatch files from the repo root: they `cd "$SLURM_SUBMIT_DIR"` and accept
  `DATECT_PY` (Spark jobs: `DATECT_SPARK_PY`). Prefer `--partition=ckpt --account=stf-ckpt --requeue`; exclusive nodes can
  wait hours on a busy queue, and results do not depend on core count. Keep requests small
  (16 cores, 32 GB): evals peak under 6 GB RSS, and 32 cores / 96 GB sat pending for hours.
  `logs/` must exist (it is tracked) because Slurm opens `--output=logs/...` before the job runs.
- Run long jobs in a disposable worktree (`golden_baseline.sh <ref> <label> [sbatch]`) so
  relative outputs never dirty a checkout. Parallel jobs must not write the same file (four
  chains writing `final_output.parquet` once corrupted it).
- **Do not poll the login node in loops.** A fail2ban-style block hits your IP after
  ~50-100 failed SSH attempts per hour (symptom: `Connection refused` everywhere while jobs
  keep running); wait 15-30 min, don't reboot. When waiting remotely for a process, don't
  use `pgrep -f <pattern>` from a shell whose own command line contains the pattern.
- `git fetch` over HTTPS on Hyak can hang on a credential prompt; use
  `GIT_TERMINAL_PROMPT=0`. The old checkout at `/gscratch/stf/ac283/DATect-Forecasting-Domoic-Acid`
  holds untracked OAD data; work happens in worktrees such as `/gscratch/stf/ac283/datect-cleanup`.
- OAD data lives behind `/gscratch/stf/ac283/oad_current` (symlink to that checkout's
  `ocean anomaly detection/`); OAD sbatch files default `OAD_ROOT` to it.

## Architecture

| Path | Purpose |
|---|---|
| `forecasting/raw_forecast_engine.py` | Engine: retrospective evaluation, single forecasts (`_point_forecast`), spike classifier |
| `forecasting/raw_data_forecaster.py` | Raw DA loading, feature frame, observation-order lags, leak-free test rows |
| `config/tuned_hyperparameters.json`, `forecasting/tuned_config.py` | Every tuned value with its origin, and the loader |
| `forecasting/metrics.py`, `measurements.py` | Shared spike/bootstrap metrics; raw measurement parsing |
| `forecasting/raw_model_factory.py`, `classification_adapter.py` | XGB/RF/Ridge builders; threshold categories and the binary spike classifier |
| `backend/api.py` | FastAPI: forecasts, track record, history, visualizations, `/api/metrics/summary` |
| `live/`, `backend/live.py` | The daily update from the states' public result pages, and the API's reader of it |
| `frontend/` | React + Vite dashboard (trimmed Plotly bundle in `src/utils/Plot.js`) |
| `scripts/data/` | Offline dataset tools: weekly `da`/`pn` (`dataset_creation.py`, imported, not run), the 16 OAD features (`oad_features.py`) |
| `scripts/eval/` | Evaluation (index in `docs/QUICKSTART_FOR_REVIEWERS.md`) |
| `datect_spark/` | Spark 4 + Delta + MLflow on Hyak: MODIS -> Delta lake (makes `oad_cloud_fractions.parquet`), the precomputed store (`RESULTS.md`) |
| `backend/precomputed.py` | The precomputed store: loads its Delta table with deltalake (no JVM) for the API |
| `backend/band.py`, `backend/track_record.py` | Serve-time error band; track record and per-site reliability summaries |
| `oad/` | Ocean Anomaly Detection subproject (MODIS autoencoder; see `oad/README.md`) |
| `papers/` | Out-of-date, unpublished drafts (`papers/README.md`): never quote them |

**Inputs:** 19 features, all from past DA and the calendar, so public lab results alone keep the
model current. `config.EXCLUDED_FEATURES` leaves out the dataset's other columns (satellite, climate,
river, algae, OAD; they stop in December 2023). The model used them until December 2026 (§3d of
`docs/FORECAST_EXPERIMENTS.md`).

**Models:** one random forest with shared settings at every beach (served as `ensemble`; chosen over XGBoost in `docs/FORECAST_EXPERIMENTS.md` §3c); naive persistence
is an external baseline; Ridge (`linear`) is a competitor. Training uses real plus
gap-filled DA rows; evaluation uses real raw measurements only.

**OAD integration (dataset only, not a model input since December 2026):** the AE checkpoint `ae_3d_l32_c4_t4_s42_mae070` scores 5 PNW regions;
each site maps to one region. Each row uses scores dated 5 days before it or earlier, because the
8-day composites are centered on their date. The valid-pixel fraction is a parallel feature
because the score rises with it (r ~ 0.4-0.5): it partly tracks clear sky.

## Results

All current numbers, their protocol and history are in `docs/CORRECTED_NUMBERS.md`.
Headline (2022–2023 holdout, every real measurement, commit `da845546`, one random forest
at every beach, 19 inputs): R² 0.473 [0.253, 0.610], MAE 7.26 ug/g, spike recall 0.857, F2
0.739, N = 420; the hybrid alert catches 20 of 27 onsets (last known value < 20, measurement
≥ 20) and alarms on 38% of quiet weeks. New years (2024 to November 2026, N = 428): R² 0.216,
MAE 11.18, no better than the last value (0.231, 10.04), but the alert catches 18 of 20 onsets
at 25%. Never quote the forecast as beating persistence without this.
The over-forecast after large events (2016-2018, holdout) remains.
`tests/test_chronological_eval_smoke.py` pins it, and `tests/test_track_record.py` pins the
track-record counts served to the dashboard; change them together.

## Docs

`README.md` (setup, reading the dashboard) · `docs/CORRECTED_NUMBERS.md` (all numbers) ·
`docs/FORECAST_EXPERIMENTS.md` (what was tried and failed) · `docs/PIPELINE_DEEP_DIVE.md`
(engine, dataset, OAD features) · `docs/ERROR_BAND.md` · `docs/QUICKSTART_FOR_REVIEWERS.md`
(reproducing claims, script index) · `docs/DEPLOYMENT_GUIDE.md` (deploy, Hyak) ·
`datect_spark/RESULTS.md` · `oad/README.md`, `oad/RESULTS.md`. Longer versions and code
removed before December 2026 are at commit `aa761b33`.

Before pasting a file path from memory or an old note into an instruction, check it exists.
