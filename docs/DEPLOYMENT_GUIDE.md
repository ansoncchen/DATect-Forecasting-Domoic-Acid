# Running on Hyak and deploying

How to deploy the app (first half) and how to use the Hyak cluster (second half).

DATect deploys as one container: the FastAPI backend serves the API and the built React app from the same origin, with the precomputed store baked into the image. It runs on Render's free tier (no billing account).

**Live:** https://datect.onrender.com since 2026-11-12, last deployed 2026-12-24 with the store built at `cdbfe356` (all 10,950 forecasts identical to the previous store, `edf64987`).

```
Hyak (Spark)                     GitHub                                     Render (free)
datect_spark/store.sbatch  ──→   prerelease store-<commit>/store.tar.gz ──→  web service from
  → ~/datect-store/<commit>/     publish-image workflow → ghcr.io/…/datect   render.yaml
```

## 1. Build the store on Hyak

The store is a directory holding one Delta table that the API reads with `deltalake` (no JVM) and serves from memory:

| Table | Contents | Built by |
|---|---|---|
| `forecasts` | `generate_single_forecast` output for every (site, week) in `final_output.parquet`, model `ensemble`, 12,318 entries | `datect_spark/forecast_serving.py precompute` |

Every row carries a **config hash**: a hash of `forecasting/*.py`, `config.py`, `backend/visualizations.py`, `backend/records.py` (how rows are written), the tuned JSON, `final_output.parquet`, the raw DA CSVs, the `DATECT_*` variables the engine reads (all but `DATECT_TEMPORAL_HOLDOUT_CUTOFF`), the model-library versions, the CPU architecture and the Python version. The API serves only rows whose hash equals its own; anything else is computed on demand, and `/health` reports stale rows. **Rebuild the store whenever code, config or data change** — at the commit you deploy. The image pins the model libraries to the versions the store is built with (`constraints.txt`, matching the Hyak Spark env), and uses the same Python (3.10), so a store built on Hyak at the deployed commit matches the image's hash (CI prints both hashes; the image build refuses a stale or incomplete store).

From any Hyak checkout at the commit to deploy (1 h 17 min at `edf64987`, 1 h 42 min at `cdbfe356`; it saves the table to `~/datect-store/<commit>/`):

```bash
L="-o $HOME/datect-spark-logs/%x-%j.out -e $HOME/datect-spark-logs/%x-%j.err"
sbatch $L --export=ALL,STEPS="forecasts parity save" datect_spark/store.sbatch
```

`store/` is git-ignored. Measurements and parity checks: [`datect_spark/RESULTS.md`](../datect_spark/RESULTS.md).

## 2. Copy the store to your machine

```bash
cd /path/to/DATect-Forecasting-Domoic-Acid
rsync -a klone-login:datect-store/$(git rev-parse HEAD)/ ./store/
```

Check it against the image before deploying. A store's rows are served only where the config hash matches: the same code, data, model-library versions (`constraints.txt`), Python version (3.10) and CPU architecture (x86_64) as the Hyak env that built it. On a laptop (arm64, other versions) every row shows as stale on `/health` and requests are computed; check a store against the image instead (`docker build --platform linux/amd64 ...`, whose build fails unless the store is complete and current). The image build runs the same check (`python -m backend.precomputed check ./store`):

```bash
docker build --platform linux/amd64 -f Dockerfile.production -t datect .   # fails on a stale or incomplete store
docker run --platform linux/amd64 -p 8080:8080 datect
curl -s localhost:8080/health | python3 -m json.tool                       # tables, entries, stale rows
```

## 3. Deploy to Render (free)

The image is built on GitHub Actions (x86_64, so the store's hash check runs exactly as on the server) and published to GitHub's container registry; Render runs it.

1. Attach the store to a GitHub prerelease named after the commit it was built at:

   ```bash
   ssh klone-login 'tar -czf - -C datect-store/<commit> .' > store.tar.gz
   gh release create store-<commit> store.tar.gz --target <commit> --prerelease \
     --title "Precomputed store for <commit>" --notes "Built by datect_spark/store.sbatch."
   ```

2. Build, check and publish the image from a commit whose hashed inputs match the store's (a later commit that changes only workflows, docs or the frontend still matches):

   ```bash
   gh workflow run publish-image.yml -f store_tag=store-<commit>
   ```

   `.github/workflows/publish-image.yml` builds `Dockerfile.production` (which refuses a stale or incomplete store), starts the container, requires a forecast for Newport on 2019-06-03 to come from the store, then pushes `ghcr.io/<owner>/datect:<sha>` and `:latest`. If the package's page on GitHub shows it as private after the first push, change its visibility to public (package settings) so Render can pull it without credentials.

3. On Render, **New → Blueprint**, pick this repository; `render.yaml` defines the service (image `ghcr.io/ansoncchen/datect:latest`, free plan, Oregon, health check `/health`, `PORT=8080`). After later image pushes Render needs a deploy: either save the service's deploy hook (Render: the service's **Settings → Deploy Hook**) once as the repository secret `RENDER_DEPLOY_HOOK` (`gh secret set RENDER_DEPLOY_HOOK`, then paste it), and the workflow's last step triggers the deploy itself, or use **Manual Deploy → Deploy latest reference**.

Free-tier limits: 512 MB RAM (the API peaks around 330 MB), 0.1 CPU, and the service sleeps after 15 idle minutes, so the first request after a pause takes about a minute. Forecasts in the store are lookups; other dates or models are computed on demand, which is slow at 0.1 CPU.

## Daily forecasts

`.github/workflows/live-update.yml` runs every day at 16:17 UTC. It downloads the four WDFW beach
pages and Oregon's sheet, saves new results, issues each beach's forecast for a week ahead, scores
earlier forecasts, and commits the files to the `live-data` branch (created on the first
run). The site reads `latest.json` (This week) and `weeks.json` (Past weeks after the committed
dataset) from there within 10 minutes; nothing is deployed.

- **Run it now:** `gh workflow run live-update.yml`.
- **It failed:** nothing was saved, and the site says updates have stopped after more than two days.
  Usually a page changed: fix the parser in `live/results.py`, whose tests use made-up pages.
- **Missed days** are not filled in: a forecast made later would not be a forecast.
- `DATECT_LIVE_URL` points the API at another copy of the branch's files, for local work.

## The production image (`Dockerfile.production`)

Three stages:

1. **Python deps** (`python:3.10-slim`, the Hyak Spark env's Python): `uv pip install -r requirements.txt -c constraints.txt`.
2. **Frontend** (`node:22-slim`): `npm ci`, `npm run build` → `frontend/dist`.
3. **Runtime** (`python:3.10-slim`): copies `backend/`, `forecasting/`, `data/`, `config/` (needed: `config.py` loads `config/tuned_hyperparameters.json` at import), `config.py`, `results/chronological` and `results/conformal_band` (read by `GET /api/metrics/summary`, the track record and the error band), `store/`, and the built frontend. The build fails early if `store/` or `frontend/dist` is missing, `import fastapi, granian, deltalake, config` fails, or the store is not complete and current for the image (skipped with `--build-arg REQUIRE_CURRENT_STORE=0`, which CI's stub store uses). Runs as a non-root user on port 8080 with a `/health` healthcheck; starts Granian (`DATECT_USE_GRANIAN=1`, the default) or Uvicorn.

Build inputs are whitelisted: `.dockerignore` admits only what the Dockerfile copies. A new directory the image needs must be added to both.

Run the image locally:

```bash
docker build -f Dockerfile.production -t datect .
docker run -p 8080:8080 datect          # http://localhost:8080
```

**CI** (`.github/workflows/docker.yml`): on pushes and pull requests to `main` (except docs/papers-only changes) it builds the image with a stub `store/` and fails unless `/health` answers within about a minute. It then prints the image's config hash next to the Hyak env's (`results/store/hyak_config_hash.txt`), builds a two-entry forecasts table inside the image (`python -m backend.precomputed sample`), and checks that the container serves that forecast from the store and computes another on demand.

## Environment variables

Read by the server code (`backend/`), `run_datect.py` and the image:

| Variable | Read by | Effect |
|---|---|---|
| `DATECT_PRECOMPUTED_DIR` | `backend/precomputed.py`, `run_datect.py` | Directory of the store's Delta table. Unset → every request is computed on demand. `run_datect.py` sets it to `<repo>/store` when that exists; the image sets `/app/store`. |
| `ALLOWED_ORIGINS` | `backend/api.py` | Comma-separated CORS origins. Unset → `http://localhost:3000`, `http://localhost:5173`. Not needed for the single-origin deploy; set it if another origin calls the API. |
| `PORT` | Docker `CMD`, `backend/api.py` | Listen port: 8080 in the image; `python -m backend.api` defaults to 8000. |
| `DATECT_USE_GRANIAN` | Docker `CMD`, `backend/api.py` | `1` (default) Granian, otherwise Uvicorn. |
| `WORKERS` | `backend/api.py` | Granian worker count, only when started with `python -m backend.api` (default 1). The Docker `CMD` does not read it. |
| `VITE_API_URL` | `frontend/src/services/api.js` (build time) | API base URL baked into the frontend. Unset → same origin (`/api`); the Vite dev server proxies `/api` to `localhost:8000`. |

The engine's `DATECT_*` overrides (see `config.py`) apply to the API process too, and are part of the config hash; the deployed service uses none.

There is no runtime configuration endpoint: task and model travel with each request.

## Verify and operate

```bash
curl https://SERVICE_URL/health            # includes the store's table, entries and stale rows
curl https://SERVICE_URL/api/metrics/summary
```

| Problem | Fix |
|---|---|
| Docker build fails at `ls -la ./store/` | `store/` absent from the build context. Build the store on Hyak and copy it (sections 1–2). |
| Container exits at startup | Check the logs; startup errors reach them (no stderr redirection). A missing `COPY` (e.g. `config/`) shows up as an import error. |
| `/api/metrics/summary` returns 404 | `results/chronological` missing from the image. |
| Forecasts are slow | `/health` shows why: no store, or its rows are stale (`stale_rows` > 0: built from other code, config, data or library versions). Rebuild the store at the deployed commit. Forecasts are precomputed for weekly dates and the `ensemble` model only; other requests are always computed. |

# Hyak (klone)

All heavy compute (evaluations, the store's Spark build, OAD training) runs on Hyak. The laptop is for editing, tests and the dashboard.

## SSH

`~/.ssh/config` on your machine:

```
Host klone-login
    User YOUR_UWNETID
    Hostname klone.hyak.uw.edu
    ServerAliveInterval 30
    ServerAliveCountMax 1200
    ControlMaster auto
    ControlPersist 3600
    ControlPath ~/.ssh/%r@klone-login:%p

Host klone-node
    User YOUR_UWNETID
    Hostname n3000          # replace with the node salloc gives you
    ProxyJump klone-login
```

The ControlMaster connection expires periodically (2FA); re-authenticate from a terminal with `ssh klone-login 'whoami'`.

**Do not poll Hyak in SSH loops.** Many failed or rapid connections get your client IP blocked (symptom: `Connection refused` on `ssh klone-login` from every terminal while jobs keep running). If that happens, stop all polling and wait 15–30 minutes. For long waits, check by hand or with a single poll using long, increasing intervals.

`klone-node` is only needed for interactive work on a compute node: `salloc --partition=ckpt --account=stf-ckpt --cpus-per-task=4 --mem=32G --time=4:00:00`, then put the granted node name in the `Hostname` line.

## Environment

The project uses a single conda environment with Python 3.10 on `/gscratch`. The existing one is `/gscratch/stf/ac283/envs/datect_scratch`; it is the default interpreter of every sbatch file. To create your own:

```bash
module load foster/python/miniconda/3.8
conda create -p /gscratch/stf/$USER/envs/datect_scratch python=3.10 -y
PY=/gscratch/stf/$USER/envs/datect_scratch/bin/python

cd /gscratch/stf/$USER/DATect-Forecasting-Domoic-Acid     # your clone
$PY -m pip install -r requirements.txt -r requirements-dev.txt -r oad/requirements.txt
```

`requirements.txt` covers the engine, API and `scripts/data/dataset_creation.py`; `requirements-dev.txt` adds pytest, ruff and matplotlib; `oad/requirements.txt` adds torch, zarr and dask for the OAD subproject. Call the interpreter by path (no activation needed). DATect sbatch files take it from `DATECT_PY`:

```bash
export DATECT_PY=/gscratch/stf/$USER/envs/datect_scratch/bin/python
```

## Submitting DATect jobs

The sbatch files in `scripts/eval/` run the checkout they were **submitted from** (`$SLURM_SUBMIT_DIR`), so submit from the repo root:

```bash
cd /gscratch/stf/$USER/DATect-Forecasting-Domoic-Acid
mkdir -p logs                     # Slurm opens logs/... before the script runs
sbatch scripts/eval/multi_seed_baseline.sbatch
```

- **Partition:** `--partition=ckpt --account=stf-ckpt --requeue` (already set in the files). `ckpt` is preemptible but free; the `compute` partition often fails with `QOSGrpMemLimit` even for modest memory requests. A requeued job restarts from the beginning, so long jobs should write resumable outputs.
- **Parallel tasks must not write shared files** (e.g. `data/processed/final_output.parquet`); give each task its own output or serialize with `--array=0-N%1`.
- **Progress:** `print()` output is buffered into `.out`; tqdm writes to `.err`. Check with `tail -1 logs/*.err | tr "\r" "\n" | tail -3`.

Script-level documentation is in the script index of [`QUICKSTART_FOR_REVIEWERS.md`](QUICKSTART_FOR_REVIEWERS.md).

## Golden-baseline workflow

Every evaluation that backs a reported number can be snapshotted for a git ref and compared file by file. Behavior-neutral commits must reproduce the previous snapshot exactly.

```bash
# from any Hyak checkout of the repo
bash scripts/eval/golden_baseline.sh <git-ref> [label]
```

This creates a detached worktree at `${GOLDEN_ROOT:-/gscratch/scrubbed/$USER/golden}/<label>` (label defaults to the short SHA) and submits `scripts/eval/golden_baseline.sbatch` inside it (ckpt, 16 cores, 32 GB, 6 h limit; about 2 h in practice). The job records `golden_sha.txt` and runs, with the default (headline) config:

1. `chronological_eval.py` on the validation window `2019-01-01:2022-01-01` and the holdout `2022-01-01:2024-01-01`;
2. `multi_seed_baseline.py` for seeds 42–46 (into `golden_multi_seed/`);
3. `eval_paper_metrics.py --seed 123 --sample-fraction 0.40 --force-rerun`;
4. `spike_detection_eval.py --seed 123 --sample-fraction 0.40`.

Compare two snapshots:

```bash
$DATECT_PY scripts/eval/compare_golden.py <golden_root>/<label_a> <golden_root>/<label_b>
```

Prediction parquets must match exactly; metric tables may differ only within a relative 1e-12 (reported as rounding). Exit code 0 means identical. For differing files it prints the headline-metric deltas to quote in the commit message. Remove a finished worktree with `git worktree remove <path>`.

## OAD subproject

- OAD data and outputs live under `/gscratch/stf/ac283/oad_current`, a symlink to the OAD tree on scratch (raw NetCDFs under `data/raw/`, the cube at `data/cube.zarr`, and `outputs/`).
- The OAD sbatch files in `oad/hyak/` `cd` into `OAD_ROOT` (default: that symlink) and run the OAD code found there (`config.py`, `scripts/`, `src/`), not the checkout you submit from. Point them elsewhere with `sbatch --export=ALL,OAD_ROOT=/path/to/oad ...`.
- Their interpreter is fixed to `/gscratch/stf/ac283/envs/datect_scratch/bin/python` (they do not read `DATECT_PY`). Most use `--account=stf` with GPU or ckpt partitions as set in each file.
- After new scores are produced, bring a checkpoint into DATect with `scripts/data/export_oad_features.py <checkpoint> --scores-dir <OAD_ROOT>/outputs/scores` (see [`PIPELINE_DEEP_DIVE.md`](PIPELINE_DEEP_DIVE.md)).

Workflow details: [`../oad/README.md`](../oad/README.md).

## Hyak troubleshooting

| Symptom | Fix |
|---|---|
| `Access denied by pam_slurm_adopt: you have no active jobs on this node` | The interactive job ended; `salloc` again and update `klone-node`. |
| `Connection refused` from `ssh klone-login` everywhere | IP block from too many connections; stop polling and wait 15–30 min. |
| Job fails instantly with no log | `logs/` did not exist in the submit directory. |
| `SLURM_SUBMIT_DIR: submit from the repo root` | The file was run with `bash` instead of submitted; use `sbatch` from the repo root. |
| `QOSGrpMemLimit` pending reason | Use the ckpt partition. |
