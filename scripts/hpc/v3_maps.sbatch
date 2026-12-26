#!/bin/bash
#SBATCH --job-name=v3-maps
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --output=/scratch/katoch.aa/rogii_v3/logs/maps-%j.log
# batch-12 maps (68 tune + 40 hold) of a v3 EMA snapshot: CK=ema_06000 -> $M/maps/$CK/a0
set -euo pipefail
M=/scratch/katoch.aa/rogii_v3; D=/scratch/katoch.aa/rogii_m/data
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/scratch/katoch.aa/rogii_m/pylib HF_HOME=/scratch/katoch.aa/rogii_m/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/katoch.aa/rogii24/env/bin/python $M/code/scripts/eval_net2.py --ckpt $M/run/$CK.pt --data $D \
  --metric-dir /scratch/katoch.aa/rogii24/test --out $M/tmp/$CK --maps $M/maps/$CK --maps-only --flux 0
du -sh $M/maps/$CK/*; echo MAPS_DONE
