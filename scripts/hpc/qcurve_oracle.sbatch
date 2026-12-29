#!/bin/bash
#SBATCH --job-name=q-oracle
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/qoracle-%j.log
# ground truth -> targets -> perfect logits -> decoder -> score, on the 108 batch-12 tune / holdout wells
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
/scratch/katoch.aa/rogii24/env/bin/python $M/qrepo/scripts/test_qcurve.py --oracle --root $M/data --procs 16
