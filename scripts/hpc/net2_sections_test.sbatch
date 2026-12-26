#!/bin/bash
#SBATCH --job-name=sec-test
#SBATCH --partition=gpu-short,gpu-interactive
#SBATCH --gres=gpu:1
#SBATCH --exclude=d1025
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii27/logs/sectest-%j.log
# net2 maps -> depth-local sections + refit window classifier (CARD = sections_hpc card.pkl) on the test wells,
# one shard (SHARD=k/n); resumable: resubmit with the same OUT
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
R=/scratch/katoch.aa/rogii27
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib:$R/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/katoch.aa/rogii24/env/bin/python -W ignore $R/scripts/net2_test.py --test /scratch/katoch.aa/rogii24/test \
    --ckpt ${CKPT:-$M/runs/m01/ema_10000.pt} --sections ${CARD:-$R/own10k_s/card.pkl} --out $OUT \
    --shard ${SHARD:-0/1} --procs 24 --scratch ${TMPDIR:-/tmp} ${ARGS:-}
