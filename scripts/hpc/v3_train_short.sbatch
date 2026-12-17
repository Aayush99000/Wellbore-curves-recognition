#!/bin/bash
#SBATCH --job-name=v3-train
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --output=/scratch/katoch.aa/rogii_v3/logs/train-%j.log
# net2 v3: fetch the Kaggle step-1,000 checkpoint (and crops p1) if missing, then resume to 6,000 steps on 2 GPUs (= Kaggle T4 x 2 setup)
set -euo pipefail
M=/scratch/katoch.aa/rogii_v3
export LD_LIBRARY_PATH=/shared/EL9/explorer/python/3.13.5/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/scratch/katoch.aa/rogii_m/pylib HF_HOME=/scratch/katoch.aa/rogii_m/hf HF_HUB_OFFLINE=1
KG=/scratch/katoch.aa/kaggle-cli/bin/kaggle
PY=/scratch/katoch.aa/rogii24/env/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo code $(cat $M/code/VERSION)
mkdir -p $M/run
if [ ! -f $M/run/last.pt ]; then
  $KG kernels output aayushkatoch/rogii-m12-net2v3-train -p $M/m12out --file-pattern "run/last.pt" > $M/logs/ckpt-job.log 2>&1
  $KG kernels output aayushkatoch/rogii-m12-net2v3-train -p $M/m12out --file-pattern "run/log.csv" >> $M/logs/ckpt-job.log 2>&1
  cp $M/m12out/run/last.pt $M/m12out/run/log.csv $M/run/
fi
if [ ! -f $M/crops-p1/crops/wells.csv ] || ls $M/crops-p1/crops/*partial* >/dev/null 2>&1; then
  rm -rf $M/crops-p1
  $KG kernels output aayushkatoch/rogii-m05a-crops-p1 -p $M/crops-p1 --file-pattern "crops/" > $M/logs/p1-job.log 2>&1
fi
ls -la $M/run $M/crops-p*/crops
$PY -c "import torch, timm, cv2; print(torch.__version__, timm.__version__, cv2.__version__, torch.cuda.device_count())"
$PY -m torch.distributed.run --standalone --nproc_per_node 2 $M/code/scripts/train_net2.py \
  --data $M/crops-p0/crops,$M/crops-p1/crops,$M/crops-p2/crops --out $M/run \
  --steps 6000 --batch 2 --crop-h 768 --crop-w 1024 --flux --w-flux 0.5 --workers 5 --save-every 250 --keep-every 1000 \
  --val-every 1000 --log-every 50 --val-crops 96 --w-near 5 --near-px 32 --crowd-share 0.6 --v3 --polys $M/polys/polys/polys \
  --emb-dim 24 --w-cnt 0.5 --w-near2 10 --near2-px 4 --max-px 24576 --lr 2e-4 --lr-enc 5e-5 --warmup 300 \
  --init-from $M/v2/run/ema_12000.pt --grad-ckpt --resume --max-minutes 100
ls -la $M/run; echo TRAIN_DONE
