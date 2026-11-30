# Data

Put the competition files here. Everything in this folder except this README is git-ignored.

Expected layout:

```
data/
  train_images_b01/ ... train_images_b12/   <id>.tif
  train_masks_b01/  ... train_masks_b12/    <id>.png
  train_curves_b01.csv ... train_curves_b12.csv
  train_manifest.csv
  test_images_01/  test_images_02/
  sample_submission.csv
  metric.py
  metric_native.rs
```

Download with the Kaggle CLI (needs an API token in `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d asimandia/rogii-wellbore-test -p data --unzip
kaggle datasets download -d asimandia/rogii-wellbore-train -p data --unzip
```
