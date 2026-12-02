"""Training crops: cut once from the big TIFFs, stored as PNGs in tar shards.

Every crop has three images of the same size:
- `img`:   the scan, RGB uint8;
- `inst`:  the annotated curves drawn `thickness` px wide, each pixel = curve index + 1 (0 = background;
           where curves overlap the one drawn last wins). `inst > 0` is the line target; the indices are
           for a later instance / embedding head;
- `valid`: 255 inside the evaluation zone, 0 outside. Curves outside the zone are not annotated, so the
           loss must ignore those pixels (the baseline treats them as background).

Shards are plain tar files (`{key}.img.png`, `{key}.inst.png`, `{key}.valid.png`) plus a `meta.csv`.
"""
import io
import os
import tarfile

import cv2
import numpy as np
import pandas as pd

from .data import parse_curves, parse_zone


def zone_valid(zone, y0, x0, h, w):
    """Boolean (h, w): which pixels of the crop lie inside any zone rectangle."""
    m = np.zeros((h, w), bool)
    for zx0, zy0, zx1, zy1 in parse_zone(zone):
        r0, r1 = int(np.ceil(zy0)) - y0, int(np.floor(zy1)) - y0 + 1
        c0, c1 = int(np.ceil(zx0)) - x0, int(np.floor(zx1)) - x0 + 1
        r0, r1, c0, c1 = max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)
        if r1 > r0 and c1 > c0:
            m[r0:r1, c0:c1] = True
    return m


def draw_instances(curves, y0, x0, h, w, thickness=3, margin=8):
    """uint8 (h, w) instance map of the curves inside the crop (curves: lists of (k, 2) [x, y] pieces)."""
    inst = np.zeros((h, w), np.uint8)
    for k, pieces in enumerate(curves):
        val = min(k + 1, 255)
        for p in pieces:
            if len(p) < 2:
                continue
            ys = p[:, 1]
            # curves never go upward, so y is non-decreasing: the rows of the crop are one index range
            i0 = max(int(np.searchsorted(ys, y0 - margin, side="left")) - 1, 0)
            i1 = min(int(np.searchsorted(ys, y0 + h + margin, side="right")) + 1, len(p))
            if i1 - i0 < 2:
                continue
            q = p[i0:i1]
            if q[:, 0].max() < x0 - margin or q[:, 0].min() > x0 + w + margin:
                continue
            pts = np.rint(np.column_stack([q[:, 0] - x0, q[:, 1] - y0])).astype(np.int32)
            cv2.polylines(inst, [pts.reshape(-1, 1, 2)], False, int(val), thickness=thickness, lineType=cv2.LINE_8)
    return inst


def sample_origins(curves, zone, H, W, n, size, pos_frac=0.75, jitter=0.4, rng=None):
    """Top-left corners of n crops: `pos_frac` of them around a random annotated point inside the zone
    (uniform over vertices, i.e. roughly over curve length), the rest uniform inside the zone rectangles."""
    rng = rng or np.random.default_rng(0)
    z = parse_zone(zone)
    pts = [p for c in curves for p in c if len(p)]
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    if len(pts) and len(z):
        inz = ((pts[:, :1] >= z[:, 0]) & (pts[:, :1] <= z[:, 2]) & (pts[:, 1:] >= z[:, 1]) & (pts[:, 1:] <= z[:, 3])).any(1)
        pts = pts[inz]
    area = np.clip((z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1]), 0, None) if len(z) else np.zeros(0)
    out = []
    for t in range(n):
        if len(pts) and (t < round(pos_frac * n) or area.sum() <= 0):
            cx, cy = pts[rng.integers(len(pts))]
        elif area.sum() > 0:
            r = z[rng.choice(len(z), p=area / area.sum())]
            cx, cy = rng.uniform(r[0], r[2]), rng.uniform(r[1], r[3])
        else:
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        cx += rng.uniform(-jitter, jitter) * size
        cy += rng.uniform(-jitter, jitter) * size
        x0 = int(np.clip(round(cx - size / 2), 0, max(W - size, 0)))
        y0 = int(np.clip(round(cy - size / 2), 0, max(H - size, 0)))
        out.append((y0, x0))
    return out


def cut(image, curves, zone, origins, size, thickness=3):
    """Yield (y0, x0, img, inst, valid) for each origin; crops past the image edge are padded white."""
    H, W = image.shape[:2]
    for y0, x0 in origins:
        img = np.full((size, size, 3), 255, np.uint8)
        h, w = min(size, H - y0), min(size, W - x0)
        img[:h, :w] = image[y0:y0 + h, x0:x0 + w]
        inst = draw_instances(curves, y0, x0, size, size, thickness)
        valid = zone_valid(zone, y0, x0, size, size)
        valid[h:, :] = False
        valid[:, w:] = False
        yield y0, x0, img, inst, valid


def png(a):
    ok, buf = cv2.imencode(".png", a if a.ndim == 2 else a[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 6])
    assert ok
    return buf.tobytes()


def unpng(b, color=False):
    a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED)
    return a[:, :, ::-1].copy() if color else a


class ShardWriter:
    """Writes crops into tar shards of about `shard_bytes` each."""

    def __init__(self, folder, prefix, shard_bytes=1 << 30):
        self.folder, self.prefix, self.limit = folder, prefix, shard_bytes
        os.makedirs(folder, exist_ok=True)
        self.k, self.tar, self.size, self.total = -1, None, 0, 0
        self.rows = []

    def _next(self):
        if self.tar is not None:
            self.tar.close()
        self.k += 1
        self.name = f"{self.prefix}_{self.k:03d}.tar"
        self.tar = tarfile.open(os.path.join(self.folder, self.name), "w")
        self.size = 0

    def add(self, key, files, meta):
        if self.tar is None or self.size >= self.limit:
            self._next()
        for suffix, data in files.items():
            ti = tarfile.TarInfo(f"{key}.{suffix}")
            ti.size = len(data)
            self.tar.addfile(ti, io.BytesIO(data))
            self.size += len(data) + 1024
            self.total += len(data) + 1024
        self.rows.append({**meta, "key": key, "shard": self.name})

    def close(self):
        if self.tar is not None:
            self.tar.close()
        return pd.DataFrame(self.rows)


def read_shard(path, limit=None):
    """{key: {"img", "inst", "valid"} arrays} for the first `limit` crops of a shard (all if None;
    a whole shard decoded is tens of GB, so pass a limit to look at a few)."""
    out = {}
    with tarfile.open(path) as tar:
        for m in tar:
            key, suffix = m.name.rsplit(".", 2)[0], m.name.rsplit(".", 2)[1]
            if limit and key not in out and len(out) >= limit:
                break
            data = tar.extractfile(m).read()
            out.setdefault(key, {})[suffix] = unpng(data, color=(suffix == "img"))
    return out


def well_crops(image, curves_json, zone_json, n, size=512, seed=0, thickness=3, pos_frac=0.75):
    """Encoded crops of one well: list of (meta dict, {suffix: png bytes})."""
    curves = parse_curves(curves_json)
    rng = np.random.default_rng(seed)
    H, W = image.shape[:2]
    origins = sample_origins(curves, zone_json, H, W, n, size, pos_frac=pos_frac, rng=rng)
    res = []
    for y0, x0, img, inst, valid in cut(image, curves, zone_json, origins, size, thickness):
        meta = {"y0": y0, "x0": x0, "line_frac": float((inst > 0).mean()),
                "valid_frac": float(valid.mean()), "n_curves": int(len(np.unique(inst)) - 1)}
        res.append((meta, {"img.png": png(img), "inst.png": png(inst), "valid.png": png(valid.astype(np.uint8) * 255)}))
    return res
