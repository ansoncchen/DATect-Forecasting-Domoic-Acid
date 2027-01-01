# Data systems: Spark, Delta Lake and MLflow on Hyak

What the data side of DATect does, how each part was checked, and what the measurements do
not show. Open-source Spark 4.0, Delta Lake 4.0 and MLflow 3.17 on UW's Hyak cluster, in
Spark local mode on one 16-core node per job. It is not Databricks.

| Job | Where it runs |
|---|---|
| MODIS imagery → Delta Lake → the forecast's two cloud features | `modis_lake.py` (Spark) |
| Precomputed forecasts for the dashboard | `forecast_serving.py` (Spark), read by `backend/precomputed.py` |
| Every evaluation behind a reported number | joblib engine (`scripts/eval/`), the reference every Spark output is checked against |
| Autoencoder training data | `cube.zarr` from `oad/scripts/02_build_cube.py` |

No Spark job counted as done until its output equalled the existing pipeline's exactly.
Longer write-ups, with every timing, are at commit `aa761b33` (this file and
`docs/DATA_ENGINEERING.md`).

```mermaid
flowchart TB
  subgraph sources["Sources"]
    nc["MODIS NetCDF<br/>13.9 GB, read in place"]
    csv["DA and PN CSVs<br/>20 files"]
    env["Downloaded columns<br/>PDO, ONI, BEUTI, streamflow<br/>(frozen, never re-downloaded)"]
  end
  nc --> bronze["bronze<br/>files, times, 1.96 B pixels"]
  bronze --> silver["silver<br/>dedup, 4-channel cube<br/>Z-ordered"]
  silver --> gold["gold<br/>region valid fractions"]
  nc --> zarr["cube.zarr"] --> ae["3D conv autoencoder"] --> oad["OAD anomaly scores"]
  gold --> features["final_output.parquet<br/>12,318 site-weeks"]
  oad --> features
  csv --> features
  env --> features
  features --> engine["Forecast engine<br/>leak-free, retrains per anchor"]
  engine -- joblib --> evals["Evaluation<br/>golden baselines"]
  engine -- Spark tasks --> pre["Precompute<br/>12,318 forecasts"]
  pre --> mlflow[("MLflow<br/>model registry")]
  pre --> table[("Delta<br/>gold/forecasts")]
  mlflow -. model_version .-> table
  table -- delta-rs --> api["FastAPI"] --> ui["React dashboard"]
```

## Hardware and versions

| | |
|---|---|
| Nodes | Hyak `ckpt` partition, 1 node per job, 16 cores and 32 GB requested (Slurm) |
| Spark | PySpark 4.0.1, local mode `local[16]`, Java 17 (`coenv/jdk/17.0.8`) |
| Delta Lake | delta-spark 4.0.0 (writes), deltalake 1.6.6 / delta-rs (API reads, no JVM) |
| MLflow | 3.17.2, sqlite tracking and model registry on `/gscratch/stf` |
| Python stack | Python 3.10, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, xgboost 3.1.3, pyarrow 23.0.0 |
| Storage | MODIS read in place from `/gscratch/stf`; lake, Spark scratch and API runs on the node's local disk (`/tmp`, see the environment notes); MLflow on `/gscratch/stf` |

## 1. MODIS imagery into Delta Lake (bronze / silver / gold)

`modis_lake.py` reads the MODIS 8-day composites (chlorophyll-a, Kd490, fluorescence
line height, SST; Aqua, 2003–2024) that are already on Hyak, in place. They are never
re-downloaded from ERDDAP. It builds three layers and checks the result against
the existing OAD pipeline (`oad/scripts/02_build_cube.py` → a region count over
`cube.zarr`, then in `07_cloud_confound.py`, now `modis_lake.reference_valid_fractions` →
`data/processed/oad_cloud_fractions.parquet`, the input of two DATect forecast
features). Since these runs, the lake is that file's producer (`export` step).

**Input.** 2,563 NetCDF files totalling 13,904,484,780 bytes (13.90 GB): chla 4.78 GB,
k490 2.57 GB, nflh 2.63 GB, sst 3.92 GB. That is 264 monthly files per channel plus
1,507 per-day files, mostly chlorophyll 2003–2006, that repeat composites already in
the monthly files. Every file shares one 321 × 409 grid (0.025°, 41–49° N,
131–120.8° W); the job checks this from a hash of the coordinates. 29 macOS
AppleDouble stubs (`._chla_*.nc`, 163 B each) sit beside the data. The reference's
`chla_*.nc` glob never matched them, so they are skipped too.

| Layer | Table | Rows | Delta size | Files |
|---|---|---:|---:|---:|
| bronze | `satellite_files` (path, rank in the reference's sort order, bytes, sha256, grid hash) | 2,563 | 0.2 MB | 1 |
| bronze | `satellite_times` (every timestamp of every file, fully cloudy ones included) | 26,417 | 5.1 MB | 2,563 |
| bronze | `satellite_pixels` (non-NaN pixels; partitioned by channel and year) | 1,956,017,408 | 5.85 GB | 2,584 |
| silver | `satellite_times` (one source per channel and time: the first file in sorted order) | 24,668 | | |
| silver | `cube_times` (times present in all four channels) | 4,692 | | |
| silver | `satellite_cube` (one row per time and pixel with any channel; four values + `valid`; by year) | 373,593,583 | 4.06 GB | 407 |
| gold | `oad_region_valid_frac` (valid pixels / pixels in each region's box, 5 regions) | 23,460 | 0.3 MB | 1 |

Deduplication drops 1,749 repeated (channel, time) rows. The four channels have
7,778 / 4,708 / 4,814 / 7,368 unique times, of which 4,692 are present in all four.
299,461,004 cube rows have all four channels valid. After VACUUM the lake takes
12.4 GB on disk (bronze 8.0 GB after compaction, silver 4.4 GB). It peaked at
about 22 GB (21 GiB) before VACUUM.

**Parity** (job 42764314, all exact):
- the gold table equals `oad_cloud_fractions.parquet`: `assert_frame_equal(check_exact=True)`, 23,460 of 23,460 rows, max abs diff 0.0;
- the silver time axis equals `cube.zarr`'s, all 4,692 timestamps;
- five dates (2003-01-05, 2015-03-22, 2018-06-09, 2021-09-13, 2024-12-31) were re-standardized from silver with the cube's stored mean and std. Their mask and all four channels are **bitwise identical** to `cube.zarr` (65k–86k valid pixels per date);
- the reference itself reproduces: re-running `02_build_cube.py` gives the committed parquet, the same time axis and the same mask (job 42763175).

**Timings** (one 16-core node each; the Spark job ran in `local[16]`):

| Step | Wall time |
|---|---:|
| bronze (438 s): file metadata + sha256 of all 13.9 GB | 110 s |
| bronze: decode NetCDFs, write 1.96 B pixel rows | 292 s |
| bronze: Spark start-up, grid and table statistics | 36 s |
| silver: dedup, time axis, pivot (one range shuffle on time) | 699 s |
| gold: region aggregation and write | 26 s |
| **Spark, raw → gold** | **1,163 s (19.4 min)** |
| Reference: `02_build_cube.py` (dense standardized cube, 5.4 GB zarr, 13.7 GB peak RSS) | 553 s |
| Reference: `compute_region_valid_fractions` | 1.9 s |
| **Reference, raw → valid fractions** | **555 s (9.3 min)** |

On one node Spark is about 2× slower than xarray. It also hashes every input byte and
writes three queryable layers (about 2 billion rows) where xarray writes one dense array.
The gain is SQL over every pixel, not speed. Time travel and tracing a gold row to its
file were never used: the job runs `vacuum(0)` and deletes the lake when it ends.

**OPTIMIZE / Z-ORDER** (target file size 64 MB, 440 s in all):

| | Before | After |
|---|---:|---:|
| bronze pixels: compaction (263 s) | 2,584 files, 5.85 GB | 130 files, 7.92 GB |
| silver cube: `ZORDER BY (lon_idx, lat_idx)` (141 s) | 407 files, 4.06 GB | 59 files, 4.38 GB |
| silver: files and bytes a region-box filter cannot skip (log statistics), Overall box | 407 files, 4.06 GB | 42 files, 3.16 GB |
| silver: same, SW Washington / Long Beach box | 407 files, 4.06 GB | 19 files, 1.35 GB |
| silver: same, other three boxes | 407 files, 4.06 GB | 36–41 files, 2.74–3.07 GB |
| gold region query, wall (cold, warm) | 9.0 s, 6.1 s | 6.5 s, 6.6 s |

Z-ordering clusters files spatially, so Delta's min/max statistics let a region filter skip
22–67% of silver's bytes. That is counted from the transaction log, not from measured reads,
and the one timed query got no faster. Compaction cut bronze's file count 20× but made it
35% larger.

`modis_lake.py export` writes `data/processed/oad_cloud_fractions.parquet` from the gold
table, byte-identical to the committed file (sha256 `7ad73afb…`, job 42774330).

## 2. Serving precomputed forecasts from Delta Lake

A dashboard forecast retrains its models on data up to the anchor, which takes seconds.
`forecast_serving.py precompute` runs `generate_single_forecast` for every site and week
(one Spark task each, one thread) and stores the output unchanged, as lossless JSON, in
one Delta table. The API loads it with `deltalake` (no JVM) into memory at startup. Each
row carries a config hash of the code, settings, data and library versions; a row whose
hash differs from the running code is ignored and the forecast is computed instead.

**The store built at `edf64987`** held 10,950 forecasts (10 sites × 1,095 Mondays, 2003-01-06 to
2023-12-25, the then-served model; job 43283814, 1 h 17 min; 50 of 50 sampled entries equal a
fresh run). Today's grid is the dataset's 12,318 site-weeks, to 2026-11-23. The measurements below are from the first build (job 42764310), when each week stored two outputs,
regression and a since-removed classification.

**First build.** 21,900 entries, 0 errors. 220 of them are early
dates with too little training data, stored as `None` exactly as the engine
returns it. The Delta table holds 21,900 rows in 4 files, 16.9 MB.

| Precompute (Spark, `local[16]`) | |
|---|---:|
| Wall time | 7,887 s (2.19 h) |
| Task time | 93,623 s (26.0 h): 11.9× the wall time (summed task time ÷ wall) |
| Mean task time per (site, date), both forecasts, 1 thread | 8.55 s |
| Daily grid instead (76,590 site-days), estimated | 11.4 node-hours at a perfect 16×; about 15.3 at the measured 11.9× |

**MLflow Model Registry.** `datect-forecaster` is a pyfunc wrapping the forecast
procedure, since the model is retrained for every anchor. Its tags record the config hash,
git SHA and entry count, and every table row carries the version it was built with. The
API never loads it; it only reports the version.

**Parity** (all exact):
- 50 random table entries were compared with `generate_single_forecast` run fresh in
  a separate process with the API's threading (no one-thread pin): 50 of 50 equal in
  every value and type (floats bitwise, `np.float32` feature importances, timestamps);
- the registered pyfunc, loaded from `models:/datect-forecaster/1`, reproduces 3 of 3
  entries;
- end to end, all 20 timed responses are identical to `main`'s on-demand responses
  (sha256 of the body without `source`/`model_version`);
- a later build found one entry in 50 that differed in the last float32 bit at 16 threads,
  so every model now trains on one thread (#31).

**Latency of `POST /api/forecast/enhanced`.** The same 20 (site, date) requests
(seed 0, drawn from the weekly rows), one at a time, after one untimed warm-up
request. API on the same node, uvicorn, 16 cores.

| | Before: `main` e665a53c, computed on demand | After: 4a99460c, served from Delta |
|---|---:|---:|
| p50 | 3.283 s | **0.122 s** (27× lower) |
| p95 | 10.628 s | **0.127 s** (84× lower) |
| mean | 4.920 s | 0.122 s |
| max | 16.625 s | 0.128 s |
| Sources | 20 computed | 20 precomputed |

These are 20 sequential requests on a Hyak node. They were not measured again after a
request went from two model calls to one and gained the error band.

## 3. The weight tuner (removed)

A Spark job trained one XGBoost and forest pair for each of 1,990 test points (7,362 s of
task time in 815 s of wall time, 2,040 MLflow runs) and scored per-site weights on yearly
folds. Its predictions equalled the committed evaluation on all 1,044 rows that had one.
Its proposal scored holdout R² 0.507 against 0.516 for the weights then in use, and was not
adopted. One forest at every beach has no weights to tune, so the tuner was removed; it is
at `aa761b33` (`datect_spark/retune.py`).

## 4. Making results repeatable

- **Golden baselines.** `scripts/eval/golden_baseline.sh <ref> <label>` evaluates any
  commit; `compare_golden.py` requires every prediction file to match byte for byte.
- **Workers do not see patched settings.** They re-import `config`, so seeds and switches
  travel as environment variables. Thread counts are pinned to 1, and the time zone to UTC,
  before any worker starts.
- **Seeds are separate.** `MODEL_SEED` seeds every model; `RANDOM_SEED` only picks sampled
  test points.
- **`np.polyfit` differs in its last bits across machines,** so an offline rebuild
  recomputes only the columns that changed.

## What these runs do not show

- Multi-node scaling: every job ran on one node.
- A speedup: 9.0× and 11.9× are task time over wall time. There was no serial run.
- Better forecasts: the headline comes from the joblib evaluation.
- The live site's latency, load or uptime. Render's free plan sleeps when idle, and the
  first request after a pause takes about a minute.
- Speed beyond weekly dates and the served model; anything else is computed on demand.

## Environment notes (Hyak)

- The shared scratch filesystems were 98–99% full and refused writes at times (EDQUOT).
  Jobs run from a `git archive` on the node's local disk, read the MODIS files in place and
  copy only their results out (`hyak_stage.sh`).
- The environment is a venv layered on the Hyak conda env
  (`/gscratch/scrubbed/ac283/envs/datect_spark`, `module load coenv/jdk/17.0.8`), frozen in
  `env-freeze.txt`.
- Compute nodes set `http_proxy` without `127.0.0.1` in `no_proxy`, so scripts that start a
  local API ignore the proxy.
- No ERDDAP data was downloaded; "13.9 GB" is the satellite imagery alone.

## Reproduce

```bash
# from any Hyak checkout; logs outside the full filesystems
L="-o $HOME/datect-spark-logs/%x-%j.out -e $HOME/datect-spark-logs/%x-%j.err"
sbatch $L datect_spark/modis_lake.sbatch                                  # MODIS -> Delta + parity
sbatch $L --export=ALL,STEPS=reference datect_spark/modis_lake.sbatch     # timed xarray reference
sbatch $L --export=ALL,STEPS="forecasts parity save" datect_spark/store.sbatch
```

Results: `results/spark_lake/` (MODIS), `results/serving/` (first build, parity, latency)
and `results/store/` (the old file cache's move into the store: 29 of 29 responses equal;
files at commit `aa761b33`).
