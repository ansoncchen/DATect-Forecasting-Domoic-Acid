#!/bin/bash
#SBATCH --job-name=datect-store
#SBATCH --partition=ckpt
#SBATCH --account=stf-ckpt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/store-%j.out
#SBATCH --error=logs/store-%j.err
#
# Build the API's precomputed store (a Delta table in $DATECT_LAKE/gold) on Spark and
# check it. STEPS picks what runs, in order:
#   forecasts      forecast_serving precompute (gold/forecasts, MLflow registry entry)
#   parity         50 forecasts vs a fresh on-demand computation
#   before         OLD_SHA's API: response bodies computed on demand (the baseline)
#   after          this commit's API: the same bodies from the store ($STORE_DIR, default
#                  this job's lake), compared with BEFORE_JSON (a `before` run)
#   save           copy the store to $DATECT_STORE_OUT/<sha>/ (the deploy input)
# Runs on node-local disk (hyak_stage.sh); results/store/*.json is kept.
#   sbatch -o ~/datect-spark-logs/%x-%j.out -e ~/datect-spark-logs/%x-%j.err \
#       --export=ALL,STEPS="forecasts parity save" datect_spark/store.sbatch
#   sbatch ... --export=ALL,STEPS=before,OLD_SHA=<sha> datect_spark/store.sbatch
#   sbatch ... --export=ALL,STEPS=after,STORE_DIR=~/datect-store/<sha>,BEFORE_JSON=<path> datect_spark/store.sbatch
# LIMIT=N precomputes only N (site, date) pairs (smoke runs).
set -euo pipefail

export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-sqlite:////gscratch/stf/ac283/datect-mlflow/mlflow.db}
RESULTS_SUBDIR=store
source "$SLURM_SUBMIT_DIR/datect_spark/hyak_stage.sh"
mkdir -p results/store

for step in ${STEPS:-forecasts parity save}; do
    echo "== $step @ $(date +%T) =="
    case $step in
        forecasts)     $PY -u -m datect_spark.forecast_serving precompute ${GRID:+--grid $GRID} ${LIMIT:+--limit $LIMIT}
                       mv results/serving/precompute.json results/store/precompute_forecasts.json ;;
        parity)        $PY -u -m datect_spark.forecast_serving parity
                       mv results/serving/parity.json results/store/parity_forecasts.json ;;
        after)         DATECT_PRECOMPUTED_DIR=${STORE_DIR:-$DATECT_LAKE/gold} \
                           $PY -u scripts/eval/endpoint_bodies.py --repo . \
                           --out results/store/bodies_after.json \
                           ${BEFORE_JSON:+--compare-to $BEFORE_JSON} ;;
        before)        archive "${OLD_SHA:?set OLD_SHA}" "$JOB_DIR/old"
                       $PY -u scripts/eval/endpoint_bodies.py --repo "$JOB_DIR/old" \
                           --out results/store/bodies_before.json ;;
        save)          # A smoke or limited run is not a store: save it apart from the real one
                       dest=${DATECT_STORE_OUT:-$HOME/datect-store}/$SHA${LIMIT:+-smoke}
                       mkdir -p "$dest"
                       rm -rf "$dest/forecasts"  # replace, never merge into an older copy
                       cp -r "$DATECT_LAKE/gold/forecasts" "$dest/" && echo "saved forecasts -> $dest"
                       du -sh --apparent-size "$dest" ;;
        *) echo "unknown step $step"; exit 1 ;;
    esac
done
echo "== done @ $(date +%T) =="
