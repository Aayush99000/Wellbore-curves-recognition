#!/bin/bash
#SBATCH --job-name=q-train
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/qtrain-%j.log
# one link of a resumable query-model training chain: runs the code snapshot runs/$RUN/code, continues last.pt
# smoke test: RUN=q_overfit ARGS="--overfit 2 --steps 400 --val-every 100 --workers 2" sbatch qcurve_train.sbatch
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
RUN=${RUN:-q01}
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $M/runs/$RUN
# ONCE=1: the same link submitted to several GPU types; only the first to start trains
if [ -n "${ONCE:-}" ] && ! mkdir $M/runs/$RUN/.started 2>/dev/null; then echo "another job already started $RUN"; exit 0; fi
[ -d $M/runs/$RUN/code ] || cp -r $M/qrepo $M/runs/$RUN/code
/scratch/katoch.aa/rogii24/env/bin/python $M/runs/$RUN/code/scripts/train_qcurve.py --qdir ${QDIR:-$M/data/qcurve} \
    --out $M/runs/$RUN --resume --max-minutes ${MAXMIN:-110} ${ARGS:-}
