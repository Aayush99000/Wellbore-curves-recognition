# ROGII Wellbore Curves Recognition

My solution for the Kaggle competition **ROGII Wellbore curves recognition**: given a scanned well log, trace each curve as a polyline.

## Task in short

- **Input:** one very tall RGBA TIFF per well (~1,100–1,700 px wide, up to 100k+ px tall) with several tracks of solid, dashed and dotted curves over a printed grid.
- **Output:** a JSON list of curves per well, each a list of `[x, y]` points (`null` = gap).
- **Metric (Curve-PQ):** curves are resampled every 1 px and clipped to a hidden evaluation zone, then matched one-to-one (Hungarian, F ≥ 0.5, 4 px tolerance) inside 1,600-row windows.
  `S = ΣF / (pairs + 0.5·missed + 0.5·spurious)`, averaged over windows, then over wells.

## Layout

```
data/        competition files (git-ignored, see data/README.md)
notebooks/   EDA and experiments
src/         reusable code (data loading, model, curve linking, submission)
scripts/     command-line entry points (train, predict, score)
outputs/     predictions, checkpoints, submissions (git-ignored)
```

## Notebooks

| Notebook | What it does | Where to run |
|---|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | File sizes, per-well annotation stats by batch, train vs test sizes, well/window visualisations, curve colour and dash style | Kaggle (CPU, Internet on) with both datasets attached |
| [02_metric_checks.ipynb](notebooks/02_metric_checks.ipynb) | Damages the batch-12 ground truth on purpose (cuts, gaps, shifts, merges, drops) and scores it, to learn what the metric punishes | Kaggle (CPU, Internet on), ~15 min |
| [03_linking_ceiling.ipynb](notebooks/03_linking_ceiling.ipynb) | Feeds the true batch-12 masks to the baseline's skeleton + linking step (the score with perfect pixels), probes the submission limits, checks `rogii.evaluate` against the official metric and breaks the errors down per window | Kaggle (CPU, Internet on), ~1 h |
| [04_track_true_masks.ipynb](notebooks/04_track_true_masks.ipynb) | The row-run tracker (`rogii.track`) on the true batch-12 masks, with ablations and an oracle cut at zone rectangles, plus the error breakdown | Kaggle (CPU, Internet on), ~1 h |
| [05_cut_crops.ipynb](notebooks/05_cut_crops.ipynb) | Cuts 512 px training crops (scan, per-curve line target, zone mask) from batches 1–11 and a few from batch 12 into tar shards; its output is the training notebook's input | Kaggle (CPU, Internet on), ~1–1.5 h |
| [06_train_line_model.ipynb](notebooks/06_train_line_model.ipynb) | Trains a U-Net (ResNet34, ImageNet) on the crops with a zone-masked BCE + Dice loss, then scores whole batch-12 wells (model -> tracker -> official metric) at a few thresholds | Kaggle (GPU T4 x2, Internet on), ~2.5–5 h |
| [06e_train_emb.ipynb](notebooks/06e_train_emb.ipynb) | U-Net with an embedding head (curve logit + 6-d per-pixel embedding, discriminative loss on the annotated curve ids), started from the v1 weights; batch-12 scores of the tracker without and with embedding cues | Kaggle (GPU T4 x2, Internet on) |
| [07_predict_submit.ipynb](notebooks/07_predict_submit.ipynb) | Trained model + tracker on all test wells (GPU threads + CPU tracker pool), limit-checked `submission.csv.zip`; first a sanity score on batch-12 wells. Does not submit | Kaggle (GPU T4 x2, Internet on) |
| [07b_check_inference.ipynb](notebooks/07b_check_inference.ipynb) | Checks the inference path of 07 against 06 well by well (identical) and scores packing curves that share no metric window instead of capping at 300 (worse: the capped-off curves are mostly false detections) | Kaggle (GPU T4 x2, Internet on) |
| [09_prune_curves.ipynb](notebooks/09_prune_curves.ipynb) | Pruning weak curves: support (mean probability) per traced piece, policy search on 68 batch-12 wells with the official metric, check on 40 fresh wells; writes a model card for 07 | Kaggle (GPU T4 x2, Internet on) |
| [10_learned_linking.ipynb](notebooks/10_learned_linking.ipynb) | Learned linking: junction / gap candidates of the tracker on true masks of batches 1-11, labelled by the annotated curves, two gradient-boosted classifiers for P(same curve); batch-12 true masks traced with hand costs vs the learned linker | Kaggle (CPU) |
| [11_linker_prune.ipynb](notebooks/11_linker_prune.ipynb) | Learned linker + pruning on predicted batch-12 masks: hand costs vs linker, small pruning grid, holdout check; writes a model card for 07 (weights, linker, policy) | Kaggle (GPU T4 x2, Internet on) |
| [12_linker_pred.ipynb](notebooks/12_linker_pred.ipynb) | Learned linker trained on the v1 model's PREDICTED masks of batches 1-11 (stray in-zone detections as negatives), then hand costs vs linker under pruning on batch 12; writes a model card for 07 | Kaggle (GPU T4 x2, Internet on) |
| [13a_predict.ipynb](notebooks/13a_predict.ipynb) | GPU only: U-Net probability maps of all test wells (+ 30 batch-12 sanity wells), saved compactly (`rogii.infer.save_compact`) | Kaggle (GPU T4 x2, Internet on) |
| [13b_trace_submit.ipynb](notebooks/13b_trace_submit.ipynb) | CPU only: learned linker + pruning on the maps of 13a, batch-12 sanity score, limit-checked `submission.csv.zip` (competition attached, so it can be submitted directly) | Kaggle (CPU) |
| [14a_maps.ipynb](notebooks/14a_maps.ipynb) | GPU only: compact probability maps of the 275 linker-training wells (batches 1-11) and the 108 batch-12 tuning / holdout wells, so linker and pruning studies can run on CPU | Kaggle (GPU T4 x2, Internet on) |
| [14b_gap_features.ipynb](notebooks/14b_gap_features.ipynb) | CPU only: linker with 15 new gap features (start competition, curve length, width / support, probability / mask / ink along the bridge); gap AUC old vs new, batch-12 score vs notebook 12's linker, model card for 13b | Kaggle (CPU) |
| [15_junction_features.ipynb](notebooks/15_junction_features.ipynb) | CPU only: linker with 12 new junction features (support / width / ink of both segments, local colour at the junction, long-baseline extrapolation, probability / mask / ink through the junction); junction AUC old vs new, batch-12 score vs 14b's linker, model card for 13b | Kaggle (CPU) |
| [16_mask_ablations.ipynb](notebooks/16_mask_ablations.ipynb) | CPU only: where the score goes — the same tracker + linker + pruning on batch-12 maps with false detections removed / missed ink added / the true mask (`rogii.linker.oracle_prob`), error breakdown by curves per window, re-tune of threshold + pruning for the j2 linker, model card for 13b if it wins | Kaggle (CPU) |
| [17_train_v2.ipynb](notebooks/17_train_v2.ipynb) | GPU: line model v2 — continues from v1 (or ImageNet) with optional skeleton recall loss, batch / crowded-crop oversampling and flip TTA (all in `CFG`), resumable checkpoints across 12 h sessions, then maps of the 14a wells and a model card for 13a / 14a | Kaggle (GPU T4 x2) |
| [18_crowded_windows.ipynb](notebooks/18_crowded_windows.ipynb) | CPU only: why crowded windows lose points — ceiling of perfect grouping (traced points re-grouped by truth curve, `rogii.grouping.oracle_regroup`) by curves per window, missed truth curves split into lost / coincident / fragment / swap / branch, crowded windows drawn | Kaggle (CPU) |
| [19_curve_filter.ipynb](notebooks/19_curve_filter.ipynb) | CPU only: learned curve filter (`rogii.curvefilter`: 21 features per traced curve, label from the metric's matching, gradient boosting fit on b01-b11) tuned against the hand pruning on b12; how often truth curves jump sideways (wrap-around) and how much worse they are matched; smoothing of the output | Kaggle (CPU) |
| [20_coincident_curves.ipynb](notebooks/20_coincident_curves.ipynb) | CPU only: coincident truth curves (`rogii.coincide`): missed curves split into twin / partial / lost, oracle ceilings of window copies and branch extensions, a copy classifier on (curve, window) pieces fit on b01-b11 and branch extensions of L rows, tuned on the b12 tuning wells and checked on the holdout | Kaggle (CPU) |
| [21_copy_picks.ipynb](notebooks/21_copy_picks.ipynb) | CPU only: better window copies: labels from the best joint choice of copies (`n_sel`) vs one piece alone, bundle features (`OV_FEATURES`), second copies and a crowded-window threshold; saves the traced curves (`traced_21.pkl`) so later notebooks skip tracing | Kaggle (CPU) |
| [22_embedding_reference.ipynb](notebooks/22_embedding_reference.ipynb) | GPU: the public pixel-embedding pipeline (`rogii.embed`: Simon Makumi's ResNet-34 U-Net checkpoint and graph, vendored verbatim, + Aeterna's ranked pruning, both Apache-2.0) vs ours (notebook 21's curves + copies) on the batch-12 tuning / holdout wells: mask threshold x pruning cutoff grid, official scores (also without the 48 wells the ranked filter was fit on), per-well and per-window comparison by truth curves per window, per-well oracle choice; saves the maps + embeddings (`maps22/`) | Kaggle (GPU T4 x2, Internet on) |
| [23_window_router.ipynb](notebooks/23_window_router.ipynb) | CPU only: window routing (`rogii.route`): each 1,600-row metric window taken from ours or from the embedding pipeline (pieces cut exactly at window borders), zone-free window features (curve counts / lengths of both, well medians, neighbours), ceilings per window / per well, simple count rules and a learned router (boosting on the score difference, cross-fitted by well) tuned on the batch-12 tuning wells, checked on the holdout, official scores of the routed curves; `router_23.pkl` for the submission | Kaggle (CPU) |
| [24_routed_submit.ipynb](notebooks/24_routed_submit.ipynb) | GPU: routed test submission: the embedding pipeline (THR 128, ranked pruning 0.4) on the 1,000 test wells, ours = the 13b v5 file, windows routed by `router_23.pkl` (`rogii.route.mix_a`: windows no feature row covers stay with the embedding curves), single-source wells verbatim, `submission.csv.zip`; batch-12 check of the serialisation loss and the routed score | Kaggle (GPU) |
| [25_emb_copies.ipynb](notebooks/25_emb_copies.ipynb) | CPU only: crowded windows: copies for the embedding curves (`coincide.copy_features` on notebook 22's maps, Aeterna's P(match) as the curve score via `embed.match_probas`), diagnosis of both sources by truth curves per window, oracle-copy ceilings, copy classifiers (21's as is / fit on embedding candidates cross-fitted by well / pooled), second copies and a crowded threshold, routing ours vs embedding + copies (router 23 and a refit one), `emb_copy_25.pkl`, `router_25.pkl` |
| [26_routed_copies_submit.ipynb](notebooks/26_routed_copies_submit.ipynb) | CPU: routed test submission with copies of the embedding curves: embedding curves + copy candidates of the 1,000 test wells from `emb_test_hpc2.pkl` (`scripts/emb_hpc.py --copy-features` on an HPC GPU), copies picked by `emb_copy_25.pkl` in the main process, windows routed by `router_23.pkl` between ours (13b v5) and embedding + copies, plain serialiser, `submission.csv.zip`; batch-12 check of the same code path on notebook 25's candidate table |
| [27_sections.ipynb](notebooks/27_sections.ipynb) | CPU only: depth-local sections for the embedding pipeline on notebook 22's maps: Aeterna's parallel-trace merge guard (`embed.load_graph(guard=True)`), graph per 6,400-row section with 256-row halos and one-to-one stitching (`sections.section_curves`), window classifier per (curve, 1,600-row band) (published logistic model and refits cross-fitted by well), routing ours vs the best variant with router 23; `sections_27.pkl`, `emb_sections_27.pkl`. Holdout: embedding 0.6643 -> sections + refit window 0.7115; routed 0.6887 -> 0.7246 |
| [28_net2_sections_submit.ipynb](notebooks/28_net2_sections_submit.ipynb) | CPU: routed test submission from our own model + depth-local sections: test curves from `net2_sections_test.pkl` (`scripts/net2_test.py --sections` on an HPC GPU: net2 step-10k maps -> `sections.section_job` with the refit window classifier of `scripts/sections_hpc.py`), windows routed by `router_23.pkl` between ours (13b v5) and those curves, `submission.csv.zip`; batch-12 check of the routing path (expected 0.8105 / 0.7397) |
| [m01_net2.ipynb](notebooks/m01_net2.ipynb) | Our own foreground + 16-d embedding model (`rogii.net2`: ConvNeXt-base + vertical BiGRU U-Net, after Aeterna's design) as a drop-in for the public ResNet-34 checkpoint: data via `scripts/prep_net2.py` + `scripts/kaggle_zip.py` (official instance masks, 1,536 x 1,024 native crops of 1,001 wells of b01-b11), resumable training `scripts/train_net2.py` in 2 h job chains, batch-12 evaluation `scripts/eval_net2.py` through the public graph + ranked pruning (THR 128, cutoff 0.4) vs the public checkpoint, per-window breakdown by truth curves. Step 10k: 0.7779 tune / 0.6886 hold vs public 0.7539 / 0.6643 (`runs/m01/ema_10000.pt` on the HPC) | HPC (GPU jobs, see the notebook) |
| [m02_net2_routed_submit.ipynb](notebooks/m02_net2_routed_submit.ipynb) | CPU: notebook 26's routed submission with our net2 embedding curves (`net2_test.pkl`, `scripts/net2_test.py` from `ema_10000.pt`) in place of the public ones: copies by `emb_copy_25.pkl`, windows routed by `router_23.pkl` between ours (13b v5) and net2 + copies, `submission.csv.zip`; batch-12 check of the public-embedding route (26) and the net2 route side by side (`net2_b12.pkl`): v1 batch 12 tune / hold, net2 + copies 0.7916 / 0.7063, routed m02 0.7914 / 0.7168 vs routed 26 0.7940 / 0.6976; public LB 0.7272 (26 v1: 0.7081) | Kaggle (CPU) |
| [m03_refit_router_submit.ipynb](notebooks/m03_refit_router_submit.ipynb) | CPU: notebook 28's submission (ours vs net2 + depth-local sections) with the window router refit on our own model's batch-12 curves (`scripts/refit_router.py`, pooled over net2 + copies and net2 + sections tuning windows, margin 0.05; refit in the notebook from `route_table.parquet`), `submission.csv.zip`; batch-12 check router 23 vs pooled (HPC: 0.8105 / 0.7397 -> 0.8152 / 0.7490, 32% -> 9.6% windows to ours) | Kaggle (CPU) |
| [08_submit_file.ipynb](notebooks/08_submit_file.ipynb) | Copies a finished `submission.csv.zip` into a notebook that has the competition attached, so the Submit dialog can pick it (checks ids against `sample_submission.csv`) | Kaggle (CPU) |

`src/rogii/`: `data` (paths, loading), `geometry` (resampling, zones, long-curve splitting), `link` (baseline mask -> curves), `track` (row-run tracker: mask -> curves), `crops` (training crops in tar shards), `model` (U-Net, crop dataset, masked loss, whole-well prediction), `infer` (GPU + CPU pipeline for whole wells), `embed` (public pixel-embedding model, graph and ranked pruning; third-party code in `vendor/`), `net2` (our ConvNeXt + BiGRU foreground / embedding model: crops, dataset, loss, whole-well maps for the same graph), `route` (per-window routing between two predictions), `evaluate` (Curve-PQ re-implementation with per-window error breakdown), `submit` (limit-safe submission writer), `analysis`, `viz`.

Notebooks import from `src/rogii/`. On Kaggle they `git clone` this repo; elsewhere set `ROGII_INPUT` to the data folder and run from `notebooks/`.

## Data

The data is not in this repo. It is available as public Kaggle Datasets (non-commercial use only):

- [rogii-wellbore-train](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-train)
- [rogii-wellbore-test](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-test) (test images, `metric.py`, `sample_submission.csv`)

## Validation

Batch 12 (`train_curves_b12.csv`) has the same columns as the hidden solution (`id, curves, zone`) and is used as the local validation set, scored with the official `metric.py`.

## References

- Baseline notebook: [rogii-baseline-unet-2gpu-local](https://www.kaggle.com/code/asimandia/rogii-baseline-unet-2gpu-local) (U-Net, then skeleton and curve linking; ~0.44 local)
