#!/bin/bash
#SBATCH --job-name=q-fetch
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=/scratch/katoch.aa/rogii_m/logs/qfetch-%j.log
# Every train scan (b01-b12) through the remote zip (one Kaggle API call; files already on disk are skipped).
# The query model needs only the scans + curves CSVs (targets come from the polylines, not the masks).
set -euo pipefail
M=/scratch/katoch.aa/rogii_m
Q=$M/qrepo
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
KPY=/scratch/katoch.aa/kaggle-cli/bin/python
$KPY $Q/scripts/kaggle_zip.py asimandia/rogii-wellbore-train --list > $M/data/zip_members.tsv
grep -E '^train_images_b[0-9]+/[^/]+\.tif' $M/data/zip_members.tsv | cut -f1 > $M/data/qfetch_names.txt
echo "scans listed: $(wc -l < $M/data/qfetch_names.txt)"
$KPY $Q/scripts/kaggle_zip.py asimandia/rogii-wellbore-train --out $M/data --files $M/data/qfetch_names.txt \
    --threads ${THREADS:-16}
for b in $(seq -w 1 12); do echo "b$b $(ls $M/data/train_images_b$b | grep -c '\.tif$')"; done
du -sh $M/data
