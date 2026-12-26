# Wellbore curve tracing

Recovering curves as polylines from scanned well-log images. Each log is one very tall raster (about 1,100–1,700 px wide and up to 100k+ px tall), with several tracks of solid, dashed and dotted curves drawn over a printed grid. Curves cross, touch, and often run in bundles about 2 px apart.

The data and metric come from the ROGII Wellbore Curve Tracing challenge (Kaggle, 2026).

## Approach

1. **Pixel model (net2).** A ConvNeXt-base encoder with a vertical BiGRU U-Net decoder. It predicts curve foreground and a per-pixel embedding in which pixels of the same curve lie close together.
2. **Curve extraction.** The pixels are grouped into curves with a graph on the embeddings. This is done in depth-local sections, which are then stitched together, and a learned model picks the best candidates per window.
3. **Tracker baseline.** An earlier U-Net with a row-run tracker, a learned linker and a learned curve filter. It also adds copies of a curve where two truth curves coincide. It serves as a second source of curves.
4. **Colour tracks.** Inside bundles, curves hidden under the traced one are followed by their colour, and a classifier decides which tracks to keep.
5. **Window router.** For each 1,600-row metric window, gradient-boosted regressors choose among four sources: the tracker, net2 + copies, net2 + sections, and net2 + sections + colour tracks.

## Results

The metric is Curve-PQ. It matches curves one to one inside 1,600-row windows (4 px tolerance, pairs need F ≥ 0.5) and scores each window as `S = ΣF / (TP + 0.5·FN + 0.5·FP)`. Window scores are averaged per well, then over wells. "Holdout" is 40 wells of training batch 12 that were never used for fitting or tuning.

| Method | Holdout | Public LB | Private LB |
|---|---|---|---|
| U-Net + tracker + linker + copies | – | 0.6406 | 0.6730 |
| + window router with public embedding curves | 0.6976 | 0.7081 | 0.7339 |
| net2 + depth-local sections, routed | 0.7397 | 0.7579 | 0.7736 |
| Three-way window router | 0.7532 | 0.7755 | 0.7833 |
| + colour tracks (four-way router) | 0.7549 | 0.7780 | 0.7854 |
| **net2 v2 + four-way router** | **0.7594** | **0.7979** | **0.8107** |

The final private score was 0.8107 (318th of 724 teams). Most of the remaining error is in crowded windows, those with 9–16 truth curves, where curves in tight bundles are still missed. The full set of experiments is in [docs/experiments.md](docs/experiments.md).

## Repository structure

```
src/rogii/              library: data loading, metric re-implementation, models, tracking,
                        sections, copies, routing
scripts/                command-line tools: data preparation, training, inference, evaluation
scripts/hpc/            Slurm job files for the cluster runs
notebooks/
  exploration/          data analysis and metric checks
  unet_tracker/         U-Net + row-run tracker baseline
  postprocessing/       curve filters, coincident-curve copies, colour tracks
  embedding_model/      net2 training, maps, sections and evaluation
  routing/              window routers and end-to-end pipelines
docs/experiments.md     experiment log with every result
data/                   dataset (not tracked, see data/README.md)
```

## Setup

```bash
pip install -r requirements.txt
export ROGII_INPUT=$PWD/data      # where the dataset lives; see data/README.md
```

Train net2, evaluate it on batch 12 and predict test curves:

```bash
python scripts/prep_net2.py --root data --steps csv,pick,eval,download,crops
python scripts/train_net2.py --data data/crops --out runs/net2 --steps 12000 --resume
python scripts/eval_net2.py --ckpt runs/net2/ema_12000.pt --data data --metric-dir data --out runs/net2/eval
python scripts/net2_test.py --test data --ckpt runs/net2/ema_12000.pt --out net2_test.pkl
```

The notebooks import from `src/rogii/`. On Kaggle they clone this repository; locally, run them from their own folder with `ROGII_INPUT` set.

## Acknowledgements

`src/rogii/vendor/` holds third-party files under the Apache License 2.0: Simon Makumi's U-Net + pixel-embedding graph and Aeterna Data AI/ML Research's ranked pruning and window filters (see the README there). net2's architecture follows Aeterna's design. The first baseline followed the public notebook [rogii-baseline-unet-2gpu-local](https://www.kaggle.com/code/asimandia/rogii-baseline-unet-2gpu-local) (U-Net, skeleton and curve linking).
