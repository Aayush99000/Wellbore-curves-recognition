#!/bin/bash
#SBATCH --job-name=m-eval
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d1025
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/eval-%j.log
# batch-12 evaluation: CKPT (net2 checkpoint or "public") -> OUT; maps kept in MAPS (re-used when present)
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CODE=${CODE:-$M/repo}
/scratch/katoch.aa/rogii24/env/bin/python $CODE/scripts/eval_net2.py --ckpt $CKPT --data $M/data \
    --metric-dir /scratch/katoch.aa/rogii24/test --out $OUT --maps ${MAPS:-$OUT/maps} --procs 24 ${ARGS:-}
