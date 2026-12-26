# DATect — Domoic Acid Forecasting System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-green.svg)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-teal.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React-blue.svg)](https://reactjs.org/)

## Overview

DATect forecasts domoic acid (DA), the harmful-algal-bloom toxin, in shellfish at 10 monitoring beaches on the Washington and Oregon coast, one week ahead. It learns from past toxin measurements and the time of year, with strict safeguards against using future data. Satellite, climate, river and algae data were tried at length: they made the forecast no more accurate, and they cannot be kept current ([§3d](docs/FORECAST_EXPERIMENTS.md)).

**Live demo:** https://datect.onrender.com (Render's free plan: the first load after a pause takes about a minute). Every day it reads the newest public lab results and forecasts a week ahead at the beaches that have a recent one. It is an experiment, not safety advice: always follow the official closures.

How it works, in short:

- **Forecast:** one random forest, with the same features and settings at every beach,
  retrained for each forecast on past weeks only.
- **Alert:** a second model, one XGBoost classifier trained on all beaches together, scores
  each week for toxin at 20 µg/g or more.
- **Comparison:** carrying the last measurement forward (naive persistence), Ridge
  regression and XGBoost.
- **Evaluation:** every real measurement in 2022–2023 (the holdout) and 2019–2021
  (validation), each forecast made from data up to a week before it. The holdout has not
  been a tuning objective since May 2026, but it is not untouched
  ([how often it has been read](docs/CORRECTED_NUMBERS.md#how-often-the-holdout-has-been-read)).

## Performance

One-week-ahead forecasts on the 2022–2023 holdout, scored against every real DA
measurement in the window (N = 409, no sampling):

| Metric | Value |
|---|---|
| R² [95% CI] | 0.471 [0.249, 0.611] (naive persistence 0.225) |
| MAE | 7.38 µg/g (naive persistence 7.89) |
| Spike recall (actual ≥ 20 µg/g, alert at predicted ≥ 12) | 0.857 (F2 0.739) |
| Spike onsets caught by the hybrid alert (last known value < 20, measurement ≥ 20) | 20 of 27, alarming on 39% of quiet weeks |

The pooled R² leans on Coos Bay (0.73 there, 0.20 for the other sites together).
All five Washington sites score R² 0.56–0.65 on the holdout. Newport (0.10) and
Gold Beach (below zero) in southern Oregon score lowest: their toxin levels have
almost no week-to-week persistence (lag-1 R² ≈ 0.05), so a one-week-ahead forecast
has little to work with.

All reported metrics, with their sources and history, are in [docs/CORRECTED_NUMBERS.md](docs/CORRECTED_NUMBERS.md).

## Quick Start

### Prerequisites

| Software | Version |
|----------|---------|
| Python | 3.10+ |
| Node.js | 18+ |
| Git | any |

```bash
# macOS
brew install python node git

# Ubuntu / Debian (NodeSource provides a current Node.js)
sudo apt update && sudo apt install -y python3 python3-venv python3-pip git
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
```

On Windows, install Python (tick "Add Python to PATH"), Node.js and Git from their websites.

### Run locally

```bash
git clone https://github.com/ansoncchen/DATect-Forecasting-Domoic-Acid.git
cd DATect-Forecasting-Domoic-Acid
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_datect.py
```

The dataset (`data/processed/final_output.parquet`) ships with the repo, so no data download is needed. `run_datect.py` installs the Python and frontend dependencies, starts the API and the dashboard, and opens the browser:

- Dashboard: http://localhost:3000
- API: http://localhost:8000 (health check: `curl http://localhost:8000/health`)
- API docs: http://localhost:8000/docs

It uses the fastest tools it finds: `uv` or `pip` for Python, `bun` or `npm` for the frontend, `granian` or `uvicorn` for the API. It stops anything already listening on ports 8000 and 3000 (via `lsof`, so not on Windows).

### Precomputed forecasts (optional)

Each forecast takes seconds to compute on a laptop. The live site serves them from a table
built on Hyak ([docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)). `run_datect.py` uses a
copy in `./store` if there is one, but serves its rows only when code, data, library
versions, Python version and CPU architecture all match the build, so on a laptop they are
normally computed instead.

## Commands

| Command | What it does |
|---------|--------------|
| `python run_datect.py` | Start API + dashboard locally |
| `pip install -r requirements-dev.txt && pytest tests/` | Run the test suite |
| `cd frontend && npm run dev` / `npm run build` / `npm run lint` | Frontend development |
| `python -m live.update --state <dir>` | One daily update by hand (needs `pdftotext`); GitHub runs it every day |
| `sbatch datect_spark/store.sbatch` | Build the precomputed store on Spark (Hyak only) |
| `python scripts/data/rebuild_final_output.py --recompute measurements` | Rebuild `da`/`pn` columns of the dataset offline after a change to the raw CSVs or their parsing |
| `python scripts/data/export_oad_features.py <checkpoint>` then `rebuild_final_output.py --recompute oad` | Switch or refresh the OAD input and features |
| `python scripts/data/dataset_creation.py` | Full dataset rebuild from source (re-downloads every satellite and climate series from NOAA ERDDAP; slow and often fails). Use the offline rebuild above for anything else |
| `bash scripts/eval/golden_baseline.sh <git-ref>` | Re-run every evaluation behind a reported number (Hyak) |
| `gh workflow run publish-image.yml -f store_tag=store-<commit>` | Build, check and publish the production image that Render runs (`render.yaml`) |

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `ALLOWED_ORIGINS` | unset | Comma-separated CORS origins; unset allows only localhost dev servers, so set it in production |
| `DATECT_PRECOMPUTED_DIR` | unset (`run_datect.py` sets `./store` if it exists) | Directory of the precomputed store's Delta table (forecasts; built on Spark). Rows whose config hash matches are served; everything else is computed on demand |

Four more `DATECT_*` switches for experiments are listed in [CLAUDE.md](CLAUDE.md).

## Repository Layout

```
DATect-Forecasting-Domoic-Acid/
├── run_datect.py                   # Local launcher (API + dashboard + browser)
├── config.py                       # Sites, paths, structural constants
├── config/
│   └── tuned_hyperparameters.json  # All tuned values + provenance
├── forecasting/                    # Forecasting engine
│   ├── raw_forecast_engine.py      # Forecast pipeline, leakage checks, retrospective evaluation
│   ├── raw_data_forecaster.py      # Raw DA loading, feature frames, lags, leak-free test rows
│   ├── tuned_config.py             # Loader for config/tuned_hyperparameters.json
│   ├── measurements.py             # Raw DA / PN / date parsing (shared by data, eval and API)
│   ├── metrics.py                  # Spike detection and bootstrap metrics
│   ├── conformal.py                # Error band and category chances
│   ├── oad_features.py             # OAD ocean-anomaly features (16 per row, leak-safe)
│   ├── classification_adapter.py   # Risk categories and the spike classifier
│   ├── raw_model_factory.py        # Model builders (XGBoost, RF, Ridge)
│   ├── feature_utils.py            # Temporal features + transformers
│   └── logging_config.py
├── backend/                        # FastAPI server (api.py, precomputed.py, band.py, track_record.py,
│                                   #  records.py, visualizations.py)
├── live/                           # The daily update: results.py (reads the public result pages), update.py
├── frontend/                       # React + Vite dashboard
├── data/
│   ├── raw/da-input/, raw/pn-input/  # Raw toxin and Pseudo-nitzschia measurements (one CSV per site)
│   └── processed/                  # final_output.parquet, oad_scores.parquet, oad_cloud_fractions.parquet
├── scripts/
│   ├── eval/                       # Evaluation, golden baseline
│   └── data/                       # Offline dataset rebuild, full build from downloads, OAD feature export
├── results/                        # Committed outputs behind reported numbers
│                                   # (chronological, multi_seed, paper_metrics, conformal_band,
│                                   #  spark_lake, serving, store, ablation, ...)
├── datect_spark/                   # Spark + Delta Lake + MLflow on Hyak (MODIS lake, serving)
├── oad/                            # Ocean Anomaly Detection subproject (MODIS autoencoder)
├── papers/                         # out-of-date drafts (see papers/README.md)
├── docs/                           # Documentation (below)
├── tests/                          # Pytest suite
├── Dockerfile.production
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Tests, linting, figure scripts
└── CITATION.cff
```

## Using the Dashboard

1. This week: each beach's last public lab result, the forecast for a week ahead with its range and alert level, and how the live forecasts have done so far.
2. Past weeks: pick a site and a forecast date. The page shows the predicted DA with its error range, the spike alert level, the latest measurement before the forecast, and what happened. It runs from 2003 to this week; no forecast is shown when the last lab result is more than 45 days old.
3. Track record: how the forecasts performed on the 2022–2023 holdout and the 2019–2021 validation windows.
4. Data explorer and About: the toxin at every site and the algae beside it over time, and the method and its limits.

**Risk categories** (left-closed bins; a value on a boundary belongs to the higher category):

| Category | DA (µg/g) |
|----------|-----------|
| Low | 0 to < 5 |
| Moderate | 5 to < 20 |
| High | 20 to < 40 (at or above the 20 µg/g regulatory action level) |
| Extreme | 40 and above |

A spike is an actual DA of 20 µg/g or more.

**Reading it:**

- The range is meant to hold 8 times in 10. It held 0.81 of the time on the holdout, but
  only about half of it at Gold Beach and Newport, and at 12 of the 27 jumps.
- The alert is **Quiet**, **Watch** (the classifier's score is at least 0.10, or the
  forecast is at least 12 µg/g) or **Warning** (score at least 0.35). The score ranks weeks;
  it is not a chance.
- "What the model leaned on" shows association, not cause, and is empty for some weeks.
- The Data explorer draws gap-filled weekly values: a smooth decline between peaks is the
  fill, not a measurement.
- Figures for one beach rest on few measurements.

## Data Sources

The model uses the toxin results only. The other columns stay in the dataset and end in 2023.

- **Results from December 2023**: [WDFW](https://wdfw.wa.gov/fishing/basics/domoic-acid) beach pages and the [Oregon Department of Agriculture](https://www.oregon.gov/oda/food-safety/shellfish/pages/shellfish-closures.aspx) sheet (its December 2023 to November 2025 results come from the Internet Archive's copies, listed in `data/raw/state-results/`). New ones are copied daily to the `live-data` branch. For the Washington results: "This is a reproduction of a Washington Department of Fish and Wildlife document and is not the official document or regulations of the Washington Department of Fish and Wildlife. The accuracy of the reproduction cannot be guaranteed by WDFW."
- **Satellite** (NOAA CoastWatch ERDDAP): MODIS-Aqua chlorophyll-a, SST, PAR, fluorescence line height, K490 (8-day composites), plus chlorophyll and SST anomalies
- **Climate indices**: PDO and ONI (2-month reporting delay enforced); BEUTI upwelling (daily)
- **Streamflow**: USGS Columbia River discharge (gauge 14246900)
- **Toxin and Pseudo-nitzschia data**: Washington and Oregon state monitoring programs
- **Ocean anomaly scores**: the `oad/` subproject's MODIS autoencoder (checkpoint `ae_3d_l32_c4_t4_s42_mae070`)

## Temporal Safeguards

1. **Chronological training**: each forecast trains only on weeks that end by the anchor (`date + 6 days <= anchor_date`; anchor = target date − 7 days) and that have a last known value
2. **Forward-only gap-filling**: training targets between real measurements decay from past observations only
3. **Satellite buffer**: 7-day processing delay
4. **Climate buffer**: 2-month reporting delay for PDO and ONI
5. **OAD buffer**: OAD features end 5 days before each weekly row, so the centered 8-day MODIS composites never reach the forecast window
6. **Observation-order lags**: past-only shifts over real measurements
7. **Persistence features**: recomputed from real observations only, not gap-filled values
8. **Fresh model per test point**: no shared state between forecasts
9. **Leak check**: a forecast whose training weeks end after the anchor is dropped, not served

## Documentation

| Read this | To find |
|----------|----------|
| [docs/CORRECTED_NUMBERS.md](docs/CORRECTED_NUMBERS.md) | Every reported number, how it was measured and how it got there |
| [docs/FORECAST_EXPERIMENTS.md](docs/FORECAST_EXPERIMENTS.md) | What was tried, and what did not help |
| [docs/PIPELINE_DEEP_DIVE.md](docs/PIPELINE_DEEP_DIVE.md) | How the data, features and forecast work, and why nothing sees the future |
| [docs/ERROR_BAND.md](docs/ERROR_BAND.md) | The 80% range: protocol and results |
| [docs/QUICKSTART_FOR_REVIEWERS.md](docs/QUICKSTART_FOR_REVIEWERS.md) | How to trace and re-run a number; script index |
| [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | Deploying the app; working on the Hyak cluster |
| [datect_spark/RESULTS.md](datect_spark/RESULTS.md) | The Spark and Delta Lake jobs, their checks and limits |
| [oad/README.md](oad/README.md), [oad/RESULTS.md](oad/RESULTS.md) | The satellite anomaly subproject: workflow; results and known problems |
| [CLAUDE.md](CLAUDE.md) | Conventions and gotchas for working in this repository |

These pages were shortened in December 2026. The long versions, and the retired per-site
model, are at commit `aa761b33`.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: requests` when starting | Activate the virtual environment and `pip install -r requirements.txt` |
| `python: command not found` | Use `python3` |
| Port 8000 or 3000 in use | The launcher frees them on macOS/Linux; otherwise `lsof -ti:8000,3000 \| xargs kill` |
| Node.js missing or older than 18 | Install a current version from [nodejs.org](https://nodejs.org/) or `brew upgrade node` |
| Forecasts are slow | Expected on a laptop: each one trains its models. `/health` shows whether a store in `./store` matches this code |

## License

Code is released under the [MIT License](LICENSE). If you use DATect in published research, please cite it (`CITATION.cff`) and acknowledge the data providers listed above. The manuscript in `papers/datect/` is a draft that still describes the retired per-site model (its numbers are from `a2de8dac`); for numbers use [docs/CORRECTED_NUMBERS.md](docs/CORRECTED_NUMBERS.md).

## Acknowledgments

- NOAA CoastWatch for satellite data (MODIS-Aqua via ERDDAP)
- USGS for Columbia River streamflow data
- Olympic Region HAB Partnership, WA DOH, OR DFW for toxin measurements
