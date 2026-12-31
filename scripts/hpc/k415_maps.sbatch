#!/bin/bash
#SBATCH --job-name=k415-maps
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --output=/scratch/katoch.aa/rogii_k415/logs/maps-%j.log
# net2 v2 12k maps of all 415 batch-12 wells (part $P of 2), same settings as m05b / the v3 maps (flux 0 -> a0)
set -euo pipefail
K=/scratch/katoch.aa/rogii_k415; V=/scratch/katoch.aa/rogii_v3
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/scratch/katoch.aa/rogii_m/pylib HF_HOME=/scratch/katoch.aa/rogii_m/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/katoch.aa/rogii24/env/bin/python $V/code/scripts/eval_net2.py --ckpt $V/v2/run/ema_12000.pt --data $K/data \
  --metric-dir /scratch/katoch.aa/rogii24/test --out $K/tmp/maps_p$P --maps $K/maps/v2_12k --maps-only --flux 0 --part $P/2
ls $K/maps/v2_12k/a0 | wc -l; echo MAPS_DONE
