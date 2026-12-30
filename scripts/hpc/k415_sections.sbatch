#!/bin/bash
#SBATCH --job-name=k415-sec
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --output=/scratch/katoch.aa/rogii_k415/logs/sections-%j.log
# sections + window classifier + selection on net2 v2 12k maps: classifier fit on 295 wells (big), then on the old
# 68 (small); both scored on the same 120 holdout wells (old 40 + new 80); the per-well stage is shared (--cache)
set -euo pipefail
K=/scratch/katoch.aa/rogii_k415
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/scratch/katoch.aa/rogii27/pylib:/scratch/katoch.aa/rogii_m/pylib
PY=/scratch/katoch.aa/rogii24/env/bin/python; MD=/scratch/katoch.aa/rogii24/test; MP=$K/maps/v2_12k/a0
echo maps $MP $(ls $MP | wc -l) wells
for RUN in big small; do
  $PY -W ignore $K/code/scripts/sections_hpc.py --maps $MP --data $K/data_$RUN --metric-dir $MD --emb-t 0.55 \
    --gap-emb-t 0.45 --out $K/eval/$RUN --cache $K/wells_v2_12k.pkl --procs 24 --select
done
echo SECTIONS_DONE
