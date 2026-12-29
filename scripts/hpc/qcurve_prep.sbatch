#!/bin/bash
#SBATCH --job-name=q-prep
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/qprep-%j.log
# wells table + polylines + full-width strips for the query model (resumable: resubmit to continue the strips)
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
/scratch/katoch.aa/rogii24/env/bin/python $M/qrepo/scripts/prep_qcurve.py --root $M/data \
    --steps ${STEPS:-wells,polys,strips} --procs 22 --max-minutes ${MAXMIN:-680}
du -sh $M/data/qcurve/strips
