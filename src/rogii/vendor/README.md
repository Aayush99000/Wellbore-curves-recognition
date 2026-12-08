# Third-party files (Apache License 2.0)

| File | Source | Notes |
|---|---|---|
| `makumi_graph_cell.txt` | Simon Makumi, [ROGII \| U-Net + Pixel Embeddings \| LB 0.5999](https://www.kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999?scriptVersionId=375944065), post-processing cell | Verbatim; `rogii.embed.load_graph` checks its SHA-256 (`415457c6…`, the value pinned by Aeterna's `research/embedding_graph.py`) |
| `aeterna_ranked_filter.json` | Aeterna Data AI/ML Research, [ROGII-Wellbore-curves-recognition](https://github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition) `research/embedding_validity.json` | Fitted parameters of the ranked pruning filter (their LB 0.6818 entry) |
| `aeterna_filter_wells.json` | same repository, `docs/validation-cohorts.json` | The 48 batch-12 well ids (`validity_fit`, `validity_selection`) used to fit and select that filter |

`rogii/embed.py` re-implements the model class, tiled inference, part-length limiting and ranked filter of
Aeterna's `research/embedding_inference.py`, `embedding_graph.py` and `embedding_filter.py` (Apache-2.0).
