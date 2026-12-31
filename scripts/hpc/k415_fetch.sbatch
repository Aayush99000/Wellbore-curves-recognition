#!/bin/bash
#SBATCH --job-name=k415-fetch
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --output=/scratch/katoch.aa/rogii_k415/logs/fetch-%j.log
# the 307 batch-12 scans not on the HPC yet, read from the training dataset zip (asimandia/rogii-wellbore-train)
set -euo pipefail
K=/scratch/katoch.aa/rogii_k415
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
/scratch/katoch.aa/kaggle-cli/bin/python $K/code/scripts/kaggle_zip.py asimandia/rogii-wellbore-train --out $K/data \
    --files $K/fetch_names.txt --threads 12
n=$(ls $K/data/train_images_b12 | wc -l); du -shL $K/data/train_images_b12; echo "images $n"; test "$n" -eq 415; echo FETCH_DONE
