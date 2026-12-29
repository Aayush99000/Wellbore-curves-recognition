# Plan: a query-based curve model ("qcurve")

Status: steps 0–1 in progress (2026-12-28). See "Progress" at the end.

## Why

Our best pipeline (net2 v2 + four-way router) scores 0.7594 on the batch-12 holdout and 0.8107 private. Most of the
remaining loss is in crowded windows: windows with 9–16 curves lose 0.083 on the holdout, and windows with 4–8 curves lose 0.055.
net2 works bottom-up: it predicts foreground and per-pixel embeddings, then a graph groups them. One embedding per pixel cannot
represent two curves running about 2 px apart or on top of each other. Adding a count head to net2 (v3) did not fix this.

The 1st-place solution (private 0.9283, code and write-up published at
github.com/aneeshm11/rogii-wellbore-curve-tracing-1st-place) works top-down instead. A set of learned queries each
predicts the whole mask of one curve, and coincident curves are separate targets. Their first model of this kind
scored public 0.8718 after 2,000 steps. Everything they added later (longer training, self-training, keep/drop) took
it from there to 0.92.

Goal: a model of this kind, trained by us, that beats net2 v2 on the same batch-12 holdout. As a source in our router
it should push the holdout well past 0.7594.

## Design (following the 1st-place recipe unless noted)

**Model** (`src/rogii/qcurve/model.py`)
- **Backbone:** timm `convnext_small.in12k_ft_in1k` with `features_only=True` (strides 4–32) and drop path 0.1.
- **Stem:** a full-resolution stem of 3 → 24 → 48 channels down to stride 2, three conv + GroupNorm + GELU layers.
- **FPN:** d = 256 on C2–C5. Two transformer encoder layers on P5 (8 heads, FFN 1024, sine positional encoding).
- **Pixel decoder:** P2 goes to 128 channels, is upsampled to stride 2, joined with the stem, fused to 96 channels, then projected to a 64-channel mask feature.
- **Query decoder:** 6 layers of masked cross-attention, self-attention and FFN (Mask2Former style), with 48 learned queries. Memory cycles over P5/P4/P3. The attention mask comes from the previous layer's masks, with logit ≥ 0 meaning attendable.
- **Heads per query:**
  - curve / no-curve logit;
  - mask logit, as the dot product of the query embedding with the mask feature (stride 2);
  - quality logit;
  - optionally, multiplicity logits.
- **Auxiliary heads:** semantic foreground (stride 2) and track zone (stride 8).
- Later ablation: our vertical BiGRU (from net2) on P3/P4. It helped net2, and 1st place did not try it.

**Targets** (`src/rogii/qcurve/targets.py`)
- Each curve becomes one target, rasterised from the curves-CSV polylines. We already store these per well in
  `net2.Polys`, and `net2.curve_targets` already cuts them per crop. The target is a ±1 px band per row, pooled to stride 2.
- Coincident curves are separate targets by default (1st place: 0.867 separate vs 0.831 merged with a count). Merging
  at IoU ≥ 0.85 with a multiplicity label is an ablation.
- Loss and matching use pixels inside the annotated track zone only. A query that is matched to a curve lying mostly
  outside the zone gets no-object weight 0.
- Crops are 1,024 rows × full well width (median width 1,700 px). Training keeps native resolution, and each batch
  is capped by a pixel budget, not a fixed batch size.

**Loss** (`src/rogii/qcurve/loss.py`)
- **Hungarian matching:** cost = 2·BCE + 5·Dice − 2·sigmoid(cls), using `scipy.optimize.linear_sum_assignment`.
- **Matched masks:**
  - BCE: weight 2, with in-zone negatives down-weighted;
  - Dice: weight 5;
  - row term: weight 1, a softmax over columns per row that must put its mass on the curve.
- **Other terms:**
  - classification BCE: weight 2, no-object weight 0.5;
  - quality: BCE to each mask's tolerance F;
  - semantic and zone auxiliary losses: weight 1 each.
- **Deep supervision:** the same loss on every decoder layer's output.

**Training** (`scripts/train_qcurve.py`)
- **Optimizer:** AdamW with weight decay 0.05. Head learning rate 1.5e-4, backbone 0.5×.
- **Schedule:** 500 warmup steps, then cosine down to 1 %.
- **Numerics:** bf16 autocast, gradient clip 1.0, EMA 0.999.
- **Augmentation:** horizontal and vertical flip, channel permutation, gamma 0.7–1.4, gray 8 %, rare 1-bit thresholding.
- **Steps:** 1st place saturated at about 30k steps (12k → 29.5k → 51.5k gave 0.8777 → 0.8926 → 0.8932).
- **Checkpoints:** resumable, as `train_net2.py` already is, so 2 h or 8 h Slurm jobs can chain.

**Inference** (`src/rogii/qcurve/infer.py`, `scripts/qcurve_test.py`)
- Run on non-overlapping 1,600-row windows aligned with the metric's windows, plus 32 rows of context above and
  below, at full width padded to a multiple of 32.
- **Per query:** keep it if sigmoid(cls) is at or above a tuned threshold (start at 0.05). In each row, take the contiguous run of
  logit > 0 that contains the argmax, and use its centre as the x position. Then build the polyline:
  - cut wherever consecutive rows jump more than 64 px;
  - fill gaps of up to 2 rows;
  - simplify with `cv2.approxPolyDP(0.75)`.
- **Window stitching:** Hungarian matching on the 16 overlapping rows at each window border. The metric scores
  windows independently, and cutting at window borders is almost free (0.999 in our EDA), so stitching is needed only
  to stay under 300 curves per well. Without it, 1,287 wells would exceed the cap.
- The output is in the same curve format as every other source, so `rogii.evaluate`, the router and `submit` work
  unchanged.

## Data and compute

- **Training data:** the HPC has the images of only about 1,224 wells (about 93 per batch, plus 108 from batch 12), the set picked for
  net2. 1st place trained on about 5,500 and found that "labelled wells are the limit": half the wells gave a clearly
  worse class loss. Step 1 is therefore to download all train batches to `/scratch` with the Kaggle CLI. The dataset
  is about 112 GB, and scratch has 94 TB free.
- **Crops:** 1,024-row full-width strips cut once into binary shards (net2's `ShardWriter`) with their polylines. A
  whole well PNG is too slow to decode per sample. At 12 strips per well, that is about 66k strips, roughly 20 GB.
- **Validation:** batch 12 is never used for training. The 68 tune / 40 holdout wells stay the same, so every number is
  comparable with net2 v2 (standalone select 0.8192 / 0.7457) and m11 (routed 0.7594 holdout).
- **GPUs** (Explorer, checked 2026-12-28):
  - Partition `gpu`: 8 h limit. It has 4 nodes with 8 × H200 (141 GB), 3 nodes with A100s, and V100s.
  - Partitions `gpu-short` and `gpu-interactive`: 2 h limit.
  - Memory: 1st place needed 67–75 GB at their batch size, which fits an H200. On an A100 or V100, lower the pixel budget and lengthen the schedule.
  - Speed: they measured 0.94 s/step on an H100. A 2k-step pilot takes about 35 min, and 30k steps take about 8 h, or about four 2 h jobs on an H200.
- **Kaggle:** there is no GPU quota left. Kaggle is needed only to submit, if late submissions are still accepted (not checked).

## Steps and go / no-go gates

| # | Step | Where | Rough time | Gate to continue |
|---|---|---|---|---|
| 0 | Code skeleton, unit tests on synthetic curves, overfit one crop | Mac (code), HPC smoke | 1–2 days | the model overfits one crop; GT → targets → polyline scores ≥ 0.99 with the official metric on batch 12 |
| 1 | Download all train batches, cut full-width strips and polylines | HPC CPU | ½–1 day | about 5,500 wells indexed; shard sizes as expected |
| 2 | Pilot: 2k steps, 1 × H200 | HPC GPU | about 1 h | batch-12 holdout ≥ net2 v2 standalone (0.7457) |
| 3 | Full training 25–30k steps, EMA; holdout scores by curve-count bucket | HPC GPU | about 8–10 h | clear gain in 9–16-curve windows; holdout ≥ 0.76 standalone |
| 4 | Add as a source in the window router; refit the router on tune | HPC CPU | ½ day | routed holdout > 0.7594 (m11) |
| 5 | Keep/drop classifier on candidates from about 400 train wells held out of step 3 | HPC CPU | 1 day | holdout gain (1st place: +0.011) |
| 6 | Optional: self-training on test pseudo-labels (1st place +0.004 public); late submission if Kaggle allows and the user approves | HPC GPU | 1 day | – |

If the pilot in step 2 is clearly below net2 v2, stop and look for bugs before spending GPU hours. Their first model
was already ahead of everything we built.

## Ablations, once the base works

1. Coincident curves: separate targets vs merged with multiplicity.
2. Vertical BiGRU on P3/P4.
3. Crop height of 1,024 vs 768 rows (memory).
4. 48 vs 64 queries (up to 31 curves in one window).
5. `convnext_tiny` vs `convnext_small`, for cheaper GPUs.

## Risks

- **H200 queue times:** the nodes are shared. Fallback: A100 with a smaller pixel budget.
- **Matching and loss bugs:** these are silent, and the model just learns slowly. Step 0's overfit test and oracle
  round-trip are there to catch them.
- **Test inference cost:** 1st place needed 35–50 min per model on an H100 for 1,000 test wells. That is fine on the
  HPC, but it rules out Kaggle CPU.
- **Late submissions may be closed:** then every result is measured on the batch-12 holdout only.

## Progress

**2026-12-28**
- **Code:** written in `src/rogii/qcurve/` (targets, model, loss, decode), with `scripts/prep_qcurve.py`,
  `scripts/train_qcurve.py`, `scripts/test_qcurve.py` and Slurm or `srun` wrappers in `scripts/hpc/qcurve_*`.
- **Synthetic tests pass** (CPU on the HPC):
  - targets and decoding agree within 1 px;
  - Hungarian matching is correct;
  - loss is 2.2 for perfect masks vs 125 for random ones;
  - a tiny model runs forward and backward.
- **Oracle round trip** on the 108 batch-12 tune / holdout wells (ground truth → targets → perfect logits → decoder →
  our metric):

  | Decoder | Score |
  |---|---|
  | Centre point per row, 64 px jump cut | 0.9792 |
  | Horizontal strokes on rows wider than 4 px, jump cut | 0.9957 |
  | Strokes, no jump cut | **0.9998** |

  Strokes are now the default. The jump cut costs 0.004 on clean masks, so whether to keep it on predictions is a
  tuning choice. Shifts of ±0.5 px make no difference.
- **Data:** all 5,913 train scans are on `/scratch` (70.25 GB, 0 failures).
- **Waiting on the cluster:**
  - Strip cutting is queued as 1 h `srun` links (`qcurve_prep_chain.sh`). The cluster is busy, with an estimated
    start of 2026-12-29 morning.
  - The GPU overfit check (`qcurve_overfit.sh`, 2 strips, 300 steps, A100) is also queued.
