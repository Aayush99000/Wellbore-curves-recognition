#!/bin/bash
#SBATCH --job-name=m-fetch
#SBATCH --partition=gpu-interactive
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/fetch-%j.log
# scans + masks through the remote zip (one Kaggle API call), then crops
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
/scratch/katoch.aa/rogii24/env/bin/python $M/repo/scripts/prep_net2.py --root $M/data --steps names
/scratch/katoch.aa/kaggle-cli/bin/python $M/repo/scripts/kaggle_zip.py asimandia/rogii-wellbore-train --out $M/data \
    --files $M/data/fetch_names.txt --threads ${THREADS:-12}
/scratch/katoch.aa/rogii24/env/bin/python $M/repo/scripts/prep_net2.py --root $M/data --steps crops --procs 10
du -sh $M/data/crops
