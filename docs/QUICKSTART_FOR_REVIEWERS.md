# Quickstart for Reviewers

How to trace a reported number to its file, check the leak-free protocol and re-run the
evaluations. The numbers themselves are in [`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md).

**The paper draft's own numbers are older.** Its tables come from `a2de8dac` and describe
the retired per-site model. The files below hold the current run, so they will not match
the draft. The per-site model, its switches and its ablation scripts were removed after
`aa761b33`: check out that commit to re-run the ablation appendix, and `a2de8dac` for the
draft's main tables, which predate the leakage fixes.

Run everything from the repository root. Locally, use a virtual environment with
`requirements.txt` and `requirements-dev.txt` installed under `-c constraints.txt` (the
project's own is `.venv/bin/python`). Heavy runs belong on Hyak (see [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md)).

## Where each number comes from

| Claim | File |
|---|---|
| Holdout (2022–2023) regression metrics: Abstract, Table 3, Conclusions | `results/chronological/chronological_regression_ensemble_20220101_20240101.{json,parquet}` |
| Validation-window (2019–2021) metrics | `results/chronological/chronological_regression_ensemble_20190101_20220101.{json,parquet}` |
| New years (2024 to November 2026) | `results/chronological/chronological_regression_ensemble_20240101_20261130.{json,parquet}` |
| 5-seed bootstrap confirmation | `results/multi_seed/baseline_seed{42..46}_predictions.parquet` |
| Tables 1–2 and the 4-category classification table (single-seed paper sample) | `results/paper_metrics/{table1_model_comparison,table2_per_site,table3_classification}.csv`, `paper_metrics.json` |
| Spike / transition recall, including the hybrid alert (Table 5, Figure 4) | `results/spike_metrics_seed123/{spike_metrics_by_model,per_site_metrics,threshold_sweep}.csv` |
| Environmental lead signals before spikes (exploratory, full data) | `results/env_lead/{spike_events,statistical_tests}.csv`, log in `results/final_verification/spike_env_lead_analysis.txt` (`scripts/eval/spike_env_lead_analysis.py`) |
| Persistence ceiling per site | `results/final_verification/autocorrelation_diagnostic.txt` (`scripts/eval/autocorrelation_diagnostic.py`) |
| Ablations and design changes of the retired per-site model (appendix tables A1, A2) | `results/ablation/*.json`, from `93518c7d`; the scripts are at `aa761b33` |
| Per-site R² by seed (Appendix Table A3) | `results/multi_seed/per_site_r2_by_seed.csv` (`scripts/eval/seed_stability_table.py`) |
| Spike-classifier feature importance | `results/spike_classifier/importance_by_seed.csv` (`scripts/eval/spike_classifier_importance.py`) |
| How each setting was chosen | `config/tuned_hyperparameters.json` (`provenance`) |
| OAD vs ESP mooring correlations | [`../oad/RESULTS.md`](../oad/RESULTS.md), "Check against a mooring" |

The headline, 5-seed, paper-sample, spike and error-band files come from the re-run at
commit `da845546`.

## Read the headline metrics

```bash
.venv/bin/python -c "
import json
d = json.load(open('results/chronological/chronological_regression_ensemble_20220101_20240101.json'))
ov = d['overall']
print('window:', d['window'])
print(f'R2  {ov[\"r2\"][0]:.3f}  95% CI [{ov[\"r2\"][1]:.3f}, {ov[\"r2\"][2]:.3f}]')
print(f'MAE {ov[\"mae\"][0]:.2f} ug/g   N={ov[\"n\"]}  spikes={ov[\"n_spikes\"]}')
print(f'spike recall {ov[\"spike_recall\"]:.3f}  precision {ov[\"spike_precision\"]:.3f}  F2 {ov[\"spike_f2\"]:.3f}')
"
```

The 5-seed confirmation is the holdout-window R² of each seed's predictions, with the
sample standard deviation:

```bash
.venv/bin/python -c "
import glob, numpy as np, pandas as pd
from sklearn.metrics import r2_score
r2 = []
for p in sorted(glob.glob('results/multi_seed/*_predictions.parquet')):
    df = pd.read_parquet(p); df['date'] = pd.to_datetime(df['date'])
    h = df[(df['date'] >= '2022-01-01') & (df['date'] < '2024-01-01')]
    r2.append(r2_score(h['actual_da'], h['predicted_da']))
print(f'{len(r2)} seeds: R2 {np.mean(r2):.3f} +/- {np.std(r2, ddof=1):.3f}')
"
```

`pytest tests/test_chronological_eval_smoke.py` checks that the holdout artifact
covers only its window, that its metrics are in the expected range, and that the
stored forecast is the random forest alone at every beach.

## Check the leak-free protocol

```bash
# 1. The per-prediction check: training weeks must end by the anchor
grep -A 12 "def _verify_no_data_leakage" forecasting/raw_forecast_engine.py

# 2. Leakage audit tests (anchor cut-off, persistence from training data only, past-only lags)
.venv/bin/python -m pytest tests/test_leakage_audit.py -v

# 3. The forecast horizon is exactly 7 days for every holdout prediction
.venv/bin/python -c "
import pandas as pd
df = pd.read_parquet('results/chronological/chronological_regression_ensemble_20220101_20240101.parquet')
gap = (pd.to_datetime(df['date']) - pd.to_datetime(df['anchor_date'])).dt.days
assert (gap == 7).all(), gap.value_counts()
print('all', len(df), 'rows have a 7-day horizon')
"

# 4. The split: tuning objectives use the validation window, never the holdout
#    (the holdout is not untouched: docs/CORRECTED_NUMBERS.md, "How often the holdout has been read")
.venv/bin/python -c "
from forecasting.tuned_config import get_eval_windows
w = get_eval_windows()
print('validation', w['validation_start'], '->', w['validation_end'])
print('holdout   ', w['holdout_start'], '->', w['holdout_end'])
"
```

## Check a spike-detection claim

```bash
.venv/bin/python -c "
import pandas as pd
df = pd.read_csv('results/spike_metrics_seed123/spike_metrics_by_model.csv')
print(df[['model', 'recall', 'precision', 'f2', 'transition_recall']].round(3).to_string(index=False))
"
```

The hybrid alert (spike classifier OR regression forecast ≥ 12 µg/g) is stored per
prediction as `spike_alert`. To score it with the project's spike rule (actual
≥ 20 µg/g, shared through `forecasting/metrics.py`) on any predictions parquet:

```bash
.venv/bin/python -c "
import sys, pandas as pd
from forecasting.metrics import exceeds, detection_scores
df = pd.read_parquet(sys.argv[1])
df['date'] = pd.to_datetime(df['date']); df = df.sort_values(['site', 'date']).reset_index(drop=True)
spike = exceeds(df['actual_da'], 20.0)
trans = (df.groupby('site')['actual_da'].shift(1) < 20.0).to_numpy() & spike
alert = df['spike_alert'].fillna(False).astype(bool).to_numpy()
print('spike events:', detection_scores(spike, alert))
print('transition recall:', detection_scores(spike[trans], alert[trans])['recall'])
" results/chronological/chronological_regression_ensemble_20220101_20240101.parquet
```

A transition is a spike whose previous measurement at the same site was below 20 µg/g.

## Re-run every evaluation (golden baseline)

`scripts/eval/golden_baseline.sh` runs every evaluation behind a reported number
for one git ref, in a disposable worktree on Hyak scrubbed storage, as one Slurm job:
chronological validation, holdout, recent (2024–2026) and all years, the error band, multi-seed 42–46, paper metrics (seed 123,
40% sample) and spike detection.

```bash
ssh klone-login
cd /gscratch/stf/ac283/DATect-Forecasting-Domoic-Acid      # any Hyak checkout
bash scripts/eval/golden_baseline.sh <git-ref> [label]
# outputs: ${GOLDEN_ROOT:-/gscratch/scrubbed/$USER/golden}/<label>

# Compare two runs: predictions must match exactly, metric tables within 1e-12
python scripts/eval/compare_golden.py <golden_root>/<label_a> <golden_root>/<label_b>
```

`compare_golden.py` exits 0 when the runs are identical and otherwise prints the
headline-metric deltas for each file that differs. The job uses
`/gscratch/stf/ac283/envs/datect_scratch/bin/python` unless `DATECT_PY` is set.

Single evaluations, from the repo root:

```bash
python scripts/eval/chronological_eval.py --window 2022-01-01:2024-01-01   # default: holdout; takes several windows
python scripts/eval/multi_seed_baseline.py --seed 42 --out-dir <dir>       # one of the seeds 42-46
python scripts/eval/eval_paper_metrics.py --seed 123 --force-rerun
python scripts/eval/spike_detection_eval.py --seed 123 --sample-fraction 0.40
```

## Script index

Run from the repo root; `scripts/eval/_repo.py` puts the repo root on `sys.path`
and changes into it. None of these are imported by the API or `run_datect.py`.

**`scripts/eval/`**

| Script | Purpose | Default output |
|---|---|---|
| `chronological_eval.py` | Deterministic evaluation on every real DA measurement in one or more date windows, with row-bootstrap CIs | `results/chronological/` |
| `multi_seed_baseline.py --seed N --out-dir DIR` | One sampled retrospective for one seed; an existing file is kept | `golden_multi_seed/` in the golden job, committed as `results/multi_seed/` |
| `eval_paper_metrics.py` | Paper Tables 1–3: model comparison, per-site metrics, 4-category classification, bootstrap CIs | `results/paper_metrics/` |
| `spike_detection_eval.py` | Spike and transition detection of each model vs naive persistence | `results/spike_metrics_seed<N>/` |
| `conformal_band_eval.py` | The error band's declared protocol ([`ERROR_BAND.md`](ERROR_BAND.md)) | `results/conformal_band/` |
| `spike_classifier_importance.py` | Gain importance of the pooled spike classifier | `results/spike_classifier/` |
| `seed_stability_table.py` | Per-site R² for each of the five seeds | `results/multi_seed/per_site_r2_by_seed.csv` |
| `spike_env_lead_analysis.py` | Environmental signals in the weeks before a spike (exploratory) | `results/env_lead/` |
| `endpoint_bodies.py` | Save the forecast and chart responses, to compare two versions of the API | JSON |
| `golden_baseline.sh` / `.sbatch` | Re-run every reported evaluation for a git ref (Hyak) | worktree under `/gscratch/scrubbed/$USER/golden/` |
| `compare_golden.py` | Diff two golden runs, the error band included; fails if it finds no files | stdout |
| `autocorrelation_diagnostic.py` | Per-site lag-1 autocorrelation; ρ² bounds a persistence-only forecast | stdout |
| `_repo.py`, `_subprocess.py` | Helpers: repo-root setup; run engine code in a fresh interpreter so `DATECT_*` variables take effect | — |

**`scripts/data/`**

| Script | Purpose |
|---|---|
| `add_state_results.py --until <Monday> --samples samples.csv` | Move the end of the committed dataset forward with the states' newer results |
| `rebuild_final_output.py --recompute {measurements,oad,all} [--check]` | Rebuild `data/processed/final_output.parquet` offline: recompute `da`/`pn` and/or the `oad_*` columns, keep every downloaded column unchanged |
| `export_oad_features.py <checkpoint>` | Validate one OAD checkpoint's regional scores and write `data/processed/oad_scores.parquet` |
| `dataset_creation.py`, `oad_features.py` | Imported by the others, not run: weekly `da`/`pn` from the raw CSVs; the 16 OAD features |

## Reporting a discrepancy

1. Run the tests: `pytest tests/`.
2. Check [`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md); the difference may already be recorded there.
3. Otherwise open an issue at
   <https://github.com/ansoncchen/DATect-Forecasting-Domoic-Acid/issues>
   with the paper line and the value you found.
