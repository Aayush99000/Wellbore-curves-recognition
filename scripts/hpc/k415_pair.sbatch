#!/bin/bash
#SBATCH --job-name=k415-pair
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/katoch.aa/rogii_k415/logs/pair-%j.log
# per-well paired comparison: classifier fit on 295 vs 68 tune wells, same 120 holdout wells
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
/scratch/katoch.aa/rogii24/env/bin/python /scratch/katoch.aa/rogii_k415/paired.py
echo PAIR_DONE
