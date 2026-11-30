"""Locating the competition files and reading wells (images, masks, annotations).

The input root is /kaggle/input on Kaggle. Elsewhere (HPC) set ROGII_INPUT to the folder
that holds the unpacked files; `find` searches it a few levels deep, so the exact nesting
does not matter.
"""
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # wells are up to ~1700 x 100k+ px

BATCHES = [f"b{i:02d}" for i in range(1, 13)]
WINDOW = 1600  # metric window height (rows)


def input_root():
    return os.environ.get("ROGII_INPUT", "/kaggle/input")


@lru_cache(maxsize=None)
def find(name, max_depth=5):
    """Path of a competition file or folder, searched under the input root."""
    root = input_root()
    for dirpath, dirnames, filenames in os.walk(root):
        if name in dirnames or name in filenames:
            return os.path.join(dirpath, name)
        if dirpath[len(root):].count(os.sep) >= max_depth:
            dirnames[:] = []
        dirnames.sort()
    raise FileNotFoundError(f"{name} not found under {root}")


# ---------------------------------------------------------------- paths

def train_image_path(wid, batch):
    return os.path.join(find(f"train_images_{batch}"), f"{wid}.tif")


def train_mask_path(wid, batch):
    return os.path.join(find(f"train_masks_{batch}"), f"{wid}.png")


def test_image_paths():
    """{well id: path} for all test wells."""
    out = {}
    for d in ("test_images_01", "test_images_02"):
        folder = find(d)
        for f in sorted(os.listdir(folder)):
            if f.endswith(".tif"):
                out[f[:-4]] = os.path.join(folder, f)
    return out


# ---------------------------------------------------------------- tables

def load_manifest():
    return pd.read_csv(find("train_manifest.csv"), dtype={"id": str})


def load_curves_csv(batch):
    df = pd.read_csv(find(f"train_curves_{batch}.csv"), dtype={"id": str})
    df["batch"] = batch
    return df


def load_all_curves(batches=BATCHES):
    return pd.concat([load_curves_csv(b) for b in batches], ignore_index=True)


# ---------------------------------------------------------------- annotations

def parse_curves(curves):
    """JSON (or already-parsed list) -> list of curves; a curve is a list of (k, 2) float arrays
    (its pieces between `null` gaps). Columns are x (column), y (row)."""
    if isinstance(curves, str):
        curves = json.loads(curves)
    out = []
    for curve in curves:
        pieces, cur = [], []
        for p in curve:
            if p is None:
                if cur:
                    pieces.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        if cur:
            pieces.append(np.asarray(cur, float))
        if pieces:
            out.append(pieces)
    return out


def parse_zone(zone):
    """JSON zone -> (n, 4) array of rectangles x0, y0, x1, y1."""
    if isinstance(zone, str):
        zone = json.loads(zone)
    return np.asarray(zone, float).reshape(-1, 4)


def curves_to_json(curves, as_int=True):
    """Inverse of parse_curves: list of curves (lists of pieces) -> submission JSON string."""
    out = []
    for pieces in curves:
        cur = []
        for k, p in enumerate(pieces):
            if len(p) == 0:
                continue
            if cur:
                cur.append(None)
            p = np.rint(p).astype(int) if as_int else np.asarray(p)
            cur.extend(p.tolist())
        if cur:
            out.append(cur)
    return json.dumps(out, separators=(",", ":"))


# ---------------------------------------------------------------- images

def image_size(path):
    """(width, height) from the file header, without decoding the image."""
    with Image.open(path) as im:
        return im.size


def load_image(path, rows=None):
    """RGB uint8 array (H, W, 3). `rows=(y0, y1)` returns only that band."""
    with Image.open(path) as im:
        if rows is not None:
            y0, y1 = max(0, int(rows[0])), min(im.size[1], int(rows[1]))
            im = im.crop((0, y0, im.size[0], y1))
        return np.asarray(im.convert("RGB"))


def load_mask(path, rows=None):
    with Image.open(path) as im:
        if rows is not None:
            y0, y1 = max(0, int(rows[0])), min(im.size[1], int(rows[1]))
            im = im.crop((0, y0, im.size[0], y1))
        return np.asarray(im) > 0
