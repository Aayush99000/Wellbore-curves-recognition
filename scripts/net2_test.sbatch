#!/bin/bash
#SBATCH --job-name=m-test
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d1025
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/test-%j.log
# net2 curves + copy candidates of the test wells, one shard (SHARD=k/n); resumable: resubmit with the same OUT
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/katoch.aa/rogii24/env/bin/python $M/repo/scripts/net2_test.py --test ${TEST:-/scratch/katoch.aa/rogii24/test} \
    --ckpt ${CKPT:-$M/runs/m01/ema_10000.pt} --out $OUT --shard ${SHARD:-0/1} --procs 24 \
    --scratch ${TMPDIR:-/tmp} ${ARGS:-}
