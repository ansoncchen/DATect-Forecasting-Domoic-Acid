#!/bin/bash
#SBATCH --job-name=datect-golden
#SBATCH --partition=ckpt
#SBATCH --account=stf-ckpt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=golden-%j.out
#SBATCH --error=golden-%j.err
#
# Runs every evaluation that backs a reported number, with the headline (default)
# config. Submit via golden_baseline.sh so the job runs in a disposable worktree;
# outputs land at their usual relative paths.
# Results do not depend on the core count: every forecast is independent and seeded.
set -euo pipefail

PY=${DATECT_PY:-/gscratch/stf/ac283/envs/datect_scratch/bin/python}
export TMPDIR=/gscratch/scrubbed/$USER/tmp
mkdir -p "$TMPDIR"

step() { echo "== $1 @ $(date +%T) =="; }

git rev-parse HEAD > golden_sha.txt
nproc > golden_nproc.txt

step "chronological validation window"
$PY scripts/eval/chronological_eval.py --window 2019-01-01:2022-01-01

step "chronological holdout window"
$PY scripts/eval/chronological_eval.py --window 2022-01-01:2024-01-01

step "chronological recent window (2024-2026)"
$PY scripts/eval/chronological_eval.py --window 2024-01-01:2026-11-30

step "chronological, all years (the error band's history)"
$PY scripts/eval/chronological_eval.py --window 2003-01-01:2026-11-30

step "error band"
$PY scripts/eval/conformal_band_eval.py

for seed in 42 43 44 45 46; do
    step "multi-seed $seed"
    $PY scripts/eval/multi_seed_baseline.py --seed "$seed" --out-dir golden_multi_seed
done

step "paper metrics (seed 123, 40%)"
$PY scripts/eval/eval_paper_metrics.py --seed 123 --sample-fraction 0.40 --force-rerun

step "spike detection (reuses the seed-123 retrospective cache)"
$PY scripts/eval/spike_detection_eval.py --seed 123 --sample-fraction 0.40

step "done"
