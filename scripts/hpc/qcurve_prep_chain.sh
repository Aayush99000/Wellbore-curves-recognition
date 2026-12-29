#!/bin/bash
# resumable strip cutting as 1 h srun links (backfills faster than a long sbatch on a busy cluster)
cd /scratch/katoch.aa/rogii_m
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib
STEPS=wells,polys,strips
for k in $(seq 1 ${LINKS:-8}); do
  srun -p short -c 8 --mem=40G -t 01:00:00 -J q-prep-srun /scratch/katoch.aa/rogii24/env/bin/python qrepo/scripts/prep_qcurve.py --root data --steps $STEPS --procs 7 --max-minutes 52
  STEPS=strips
  grep -q "to cut 0" logs/qprep-chain.log && break
done
echo CHAIN_END
