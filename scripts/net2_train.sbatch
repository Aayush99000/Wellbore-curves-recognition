#!/bin/bash
#SBATCH --job-name=m-train
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --exclude=d1025
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/train-%j.log
# one link of a resumable training chain: runs the code snapshot in runs/$RUN/code, continues runs/$RUN/last.pt
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
RUN=${RUN:-m01}
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$M/pylib HF_HOME=$M/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $M/runs/$RUN
[ -d $M/runs/$RUN/code ] || cp -r $M/repo $M/runs/$RUN/code
/scratch/katoch.aa/rogii24/env/bin/python $M/runs/$RUN/code/scripts/train_net2.py --data $M/data/crops --out $M/runs/$RUN \
    --resume --max-minutes ${MAXMIN:-106} --workers 14 ${ARGS:-}
