#!/bin/bash
#SBATCH --job-name=q-eval
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/qeval-%j.log
# batch-12 evaluation of a query-model checkpoint: RUN (runs/$RUN, its code snapshot), CKPT (default last.pt) -> runs/$RUN/eval
# after the pilot: RUN=q_pilot sbatch --dependency=afterok:<train job> qcurve_eval.sbatch
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
RUN=${RUN:-q_pilot}
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CODE=${CODE:-$M/qrepo}
/scratch/katoch.aa/rogii24/env/bin/python -u $CODE/scripts/eval_qcurve.py --ckpt $M/runs/$RUN/${CKPT:-last.pt} \
    --data $M/data --metric-dir /scratch/katoch.aa/rogii24/test --out $M/runs/$RUN/${OUT:-eval} --procs 16 ${ARGS:-}
