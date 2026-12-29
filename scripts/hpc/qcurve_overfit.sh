#!/bin/bash
# GPU sanity check: overfit 2 smoke strips (no augmentation) for 300 steps
cd /scratch/katoch.aa/rogii_m
rm -rf runs/q_overfit && mkdir -p runs/q_overfit && cp -r qrepo runs/q_overfit/code
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib PYTHONPATH=/scratch/katoch.aa/rogii_m/pylib HF_HOME=/scratch/katoch.aa/rogii_m/hf HF_HUB_OFFLINE=1
srun -p gpu-interactive --gres=gpu:${GPU:-a100}:1 -c 4 --mem=32G -t 00:45:00 -J q-overfit bash -c "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; /scratch/katoch.aa/rogii24/env/bin/python runs/q_overfit/code/scripts/train_qcurve.py --qdir data/qcurve_smoke --out runs/q_overfit --overfit 2 --steps 300 --val-every 50 --log-every 10 --workers 2 --save-every 1000 --snap-every 1000 --max-minutes 35"
echo OVERFIT_END
