#!/bin/bash
#SBATCH --job-name=v3-score
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/katoch.aa/rogii_v3/logs/score-%j.log
# m12c on HPC: graph + ranked over 6 cells (best by tune), then sections_hpc --select at that cell, router 23
set -euo pipefail
M=/scratch/katoch.aa/rogii_v3; D=/scratch/katoch.aa/rogii_m/data; R=/scratch/katoch.aa/rogii27
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/scratch/katoch.aa/rogii27/pylib:/scratch/katoch.aa/rogii_m/pylib
PY=/scratch/katoch.aa/rogii24/env/bin/python
MP=$M/maps/$CK/a0; OUT=$M/eval/$CK; MD=/scratch/katoch.aa/rogii24/test
echo maps $MP $(ls $MP | wc -l) wells
$PY -W ignore $M/code/scripts/eval_net2.py --ckpt $MP --data $D --metric-dir $MD --out $OUT/graph --maps $MP \
  --cells 0.45:0.3,0.55:0.3,0.55:0.45,0.55:0.6,0.65:0.45,0.75:0.45 --sweep-cut "" --procs 24
CELL=$($PY -c "import json; e,g=json.load(open(\"$OUT/graph/summary.json\"))[\"best_cell\"]; print(\"\" if e is None else f\"--emb-t {e} --gap-emb-t {g}\")")
echo best cell: $CELL
$PY -W ignore $M/code/scripts/sections_hpc.py --maps $MP --data $D --metric-dir $MD $CELL --ours $R/k21 \
  --router $R/k23/router_23.pkl --out $OUT/sections --procs 24 --select
$PY -c "import pandas as pd; print(pd.read_csv(\"$OUT/sections/scores.csv\", index_col=0)[[\"tune\",\"hold\"]].round(4).to_string())"
find $OUT -name wells.pkl -delete; echo SCORE_DONE
