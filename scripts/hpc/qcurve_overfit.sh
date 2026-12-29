#!/bin/bash
# GPU sanity check: overfit 2 smoke strips (no augmentation) for 300 steps.
# Env overrides: GPU (a100), PART (gpu-interactive), TIME (00:45:00), MAXMIN (35), OUT (runs/q_overfit)
cd /scratch/katoch.aa/rogii_m
OUT=${OUT:-runs/q_overfit}
rm -rf $OUT && mkdir -p $OUT && cp -r qrepo $OUT/code
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib PYTHONPATH=/scratch/katoch.aa/rogii_m/pylib HF_HOME=/scratch/katoch.aa/rogii_m/hf HF_HUB_OFFLINE=1
srun -p ${PART:-gpu-interactive} --gres=gpu:${GPU:-a100}:1 -c 4 --mem=32G -t ${TIME:-00:45:00} -J q-overfit bash -c "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; /scratch/katoch.aa/rogii24/env/bin/python $OUT/code/scripts/train_qcurve.py --qdir data/qcurve_smoke --out $OUT --overfit 2 --steps 300 --val-every 50 --log-every 10 --workers 2 --save-every 1000 --snap-every 1000 --max-minutes ${MAXMIN:-35}"
echo OVERFIT_END
