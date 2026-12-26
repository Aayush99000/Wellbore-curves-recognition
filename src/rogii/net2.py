"""net2: our own foreground + pixel-embedding model, a drop-in replacement for the public ResNet-34 checkpoint
of `rogii.embed` (same outputs: a probability map and per-pixel embeddings for the vendored graph).

Design after team Aeterna's public ConvNeXt model (github.com/Aeterna-Data-AI-ML-Research/
ROGII-Wellbore-curves-recognition, Apache-2.0: `runs/phase4b_curve2former/backbone.py`, `docs/phase1c-report.md`):

- `Net2`: timm ConvNeXt encoder (default `convnext_base.fb_in22k_ft_in1k_384`), a residual one-layer vertical BiGRU
  (+ GroupNorm) on the stride-8 and stride-16 features (a curve is a top-to-bottom path, so every column sees its
  whole crop), U-Net decoder 256/192/128/96/64 (GroupNorm + SiLU) with the full-resolution RGB (+ chroma = max-min
  RGB) concatenated before the last block; heads: foreground logit + L2-normalised embedding (16-d);
- `net2_loss`: zone-masked BCE (positives x `pos_weight`, x1.5 on chromatic / faint ink) + the hardest 5 % of the
  in-zone background + Dice, and a discriminative embedding loss on the unit sphere (pull to the curve mean within
  `dv`, curve means pushed `dd` apart, x`w_near` for pairs of curves that come within `near_px` px);
- data: crops of the official instance masks (`train_masks_bXX/*.png`, as the public model was trained) cut at
  native resolution into binary shards (`ShardWriter`, `well_crops`), `CropData` reads them with flips, mild HSV
  jitter, channel permutation, faint-ink attenuation and synthetic crossings (a curve pasted from another crop);
- v2 (optional, cfg["flux"]): a 2-channel DeepFlux head (offset of every pixel within `FLUX_R` px of an annotated
  centerline to its nearest centerline pixel, trained on the 1-px polylines of the curves CSV stored with each crop as
  the "center" part); at inference `flux_blend` casts the confident pixels' votes at their predicted centerline
  positions and raises the probability there (Aeterna's `vote_map` / `blend`), so the output contract is unchanged;
- `embedding_maps2`: whole-well inference in row bands (full width), returning what `embed.embedding_maps` returns
  (uint8 probability map; rows, columns and float16 embeddings of pixels with p >= 0.3), so `embed.raw_curves` +
  `embed.ranked_filter` run unchanged (the graph's EMB_T / GAP_EMB_T are retuned for the unit-sphere embedding).
"""
import json
import os

import cv2
import numpy as np
import pandas as pd

from .crops import zone_valid
from .data import WINDOW, parse_zone

EMB_THR = 0.3
SHARED = 255          # ink of two curves (no instance id; still foreground)
PASTED = 254          # instance id of a synthetic crossing


# ---------------------------------------------------------------- crops (CPU, prep)

def _png(a, level=4):
    ok, buf = cv2.imencode(".png", a if a.ndim == 2 else a[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, level])
    assert ok
    return buf.tobytes()


def _unpng(b, color=False):
    a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED)
    return a[:, :, ::-1] if color else a


def shared_ink(ids):
    """Boolean: ink pixels with a different curve id in their 3x3 neighbourhood (touching / crossing curves)."""
    k = np.ones((3, 3), np.uint8)
    mx = cv2.dilate(ids, k)
    mn = cv2.erode(np.where(ids == 0, 255, ids).astype(np.uint8), k)
    return (ids > 0) & ((mx > ids) | (mn < ids))


def load_ids(mask_path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(mask_path) as im:
        m = np.asarray(im)
    if m.ndim == 3:
        m = m[..., 0]
    return np.minimum(m, PASTED - 1).astype(np.uint8)


def crop_origins(ids, zone, H, W, n, h, w, rng, pos=0.7, crowd_share=0.5, crowd_min=6):
    """Top-left corners of n crops: `pos` of them around a random in-zone ink pixel (`crowd_share` of those in a
    1,600-row window with >= `crowd_min` curves, when the well has one), the rest uniform in the zone rectangles."""
    z = parse_zone(zone)
    ys, xs = np.nonzero(ids)
    if len(ys) and len(z):
        inz = ((xs[:, None] >= z[:, 0]) & (xs[:, None] <= z[:, 2]) & (ys[:, None] >= z[:, 1]) & (ys[:, None] <= z[:, 3])).any(1)
        ys, xs = ys[inz], xs[inz]
    crowd = np.zeros(len(ys), bool)
    if len(ys):
        win = ys // WINDOW
        lab = ids[ys, xs].astype(np.int64)
        key = np.unique(win * 256 + lab)
        nwin = np.bincount(key // 256)
        crowd = nwin[win] >= crowd_min
    area = np.clip((z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1]), 0, None) if len(z) else np.zeros(0)
    out = []
    for _ in range(n):
        if len(ys) and (rng.random() < pos or area.sum() <= 0):
            pool = np.flatnonzero(crowd) if crowd.any() and rng.random() < crowd_share else None
            j = rng.choice(pool) if pool is not None else rng.integers(len(ys))
            cy, cx = int(ys[j]), int(xs[j])
            y0 = cy - int(rng.integers(h // 8, h - h // 8))
            x0 = cx - int(rng.integers(w // 8, w - w // 8))
        elif area.sum() > 0:
            r = z[rng.choice(len(z), p=area / area.sum())]
            y0 = int(rng.uniform(r[1], r[3])) - h // 2
            x0 = int(rng.uniform(r[0], r[2])) - w // 2
        else:
            y0, x0 = int(rng.uniform(0, max(H - h, 1))), int(rng.uniform(0, max(W - w, 1)))
        out.append((int(np.clip(y0, 0, max(H - h, 0))), int(np.clip(x0, 0, max(W - w, 0)))))
    return out


def well_crops(image_path, mask_path, zone, seed=0, h=1536, w=1024, n_min=12, n_max=48, per_curve=1.5, curves=None):
    """[(meta, {"img", "inst", "valid"[, "center"]: PNG bytes})] of one well: scan, instance ids (official mask in the
    zone; 255 = shared ink of two curves) and zone; n = clip(n_min + per_curve x curves in the zone, n_min, n_max)
    crops. With `curves` (the curves CSV JSON) also "center": the annotated polylines drawn 1 px wide (curve k -> k+1)."""
    from .crops import draw_instances
    from .data import load_image, parse_curves
    img = load_image(image_path)
    ids = load_ids(mask_path)
    H, W = ids.shape
    if img.shape[:2] != (H, W):
        raise ValueError(f"image {img.shape[:2]} vs mask {(H, W)}")
    rng = np.random.default_rng(seed)
    polys = parse_curves(curves) if curves is not None else None
    seen = np.zeros(256, bool)
    for zx0, zy0, zx1, zy1 in parse_zone(zone):
        r0, r1 = max(int(np.ceil(zy0)), 0), min(int(np.floor(zy1)) + 1, H)
        c0, c1 = max(int(np.ceil(zx0)), 0), min(int(np.floor(zx1)) + 1, W)
        if r1 > r0 and c1 > c0:
            seen |= np.bincount(ids[r0:r1, c0:c1].ravel(), minlength=256) > 0
    n_curves = int(seen[1:].sum())
    n = int(np.clip(round(n_min + per_curve * n_curves), n_min, n_max))
    res = []
    for y0, x0 in crop_origins(ids, zone, H, W, n, h, w, rng):
        hh, ww = min(h, H - y0), min(w, W - x0)
        im = np.full((h, w, 3), 255, np.uint8)
        im[:hh, :ww] = img[y0:y0 + hh, x0:x0 + ww]
        lab = np.zeros((h, w), np.uint8)
        lab[:hh, :ww] = ids[y0:y0 + hh, x0:x0 + ww]
        lab[shared_ink(lab)] = SHARED
        valid = zone_valid(zone, y0, x0, h, w)
        valid[hh:, :] = False
        valid[:, ww:] = False
        inz = lab[valid]
        n_inst = int(len(np.setdiff1d(np.unique(inz), [0, SHARED])))
        meta = {"y0": y0, "x0": x0, "h": hh, "w": ww, "n_inst": n_inst, "valid_frac": float(valid.mean()),
                "ink_frac": float((inz > 0).mean()) if len(inz) else 0.0, "well_curves": n_curves}
        files = {"img": _png(im), "inst": _png(lab), "valid": _png(valid.astype(np.uint8) * 255)}
        if polys is not None:
            cen = draw_instances(polys, y0, x0, h, w, thickness=1, margin=8)
            cen[hh:, :] = 0
            cen[:, ww:] = 0
            files["center"] = _png(cen)
        res.append((meta, files))
    return res


class ShardWriter:
    """Crops as raw PNG bytes appended to `{prefix}_{k:03d}.bin` files (~`shard_bytes` each) + rows of an index CSV
    (offsets / lengths of every part, and the crop's meta), appended by `flush_index` so a killed job keeps what it
    wrote."""

    PARTS = ("img", "inst", "valid")

    def __init__(self, folder, prefix, index_path, shard_bytes=2 << 30):
        self.folder, self.prefix, self.index_path, self.limit = folder, prefix, index_path, shard_bytes
        self.k, self.f, self.size, self.n, self.bytes, self.rows = -1, None, 0, 0, 0, []

    def _next(self):
        if self.f is not None:
            self.f.close()
        self.k += 1
        self.name = f"{self.prefix}_{self.k:03d}.bin"
        self.f = open(os.path.join(self.folder, self.name), "ab")
        self.size = self.f.tell()

    def add(self, files, meta):
        if self.f is None or self.size >= self.limit:
            self._next()
        row = {**meta, "shard": self.name}
        for p in [q for q in self.PARTS if q in files] + [q for q in files if q not in self.PARTS]:
            b = files[p]
            row[f"off_{p}"], row[f"len_{p}"] = self.size, len(b)
            self.f.write(b)
            self.size += len(b)
            self.bytes += len(b)
        row["key"] = f"{self.name}:{row['off_img']}"
        self.rows.append(row)
        self.n += 1

    def flush_index(self):
        if not self.rows:
            return
        self.f.flush()
        os.fsync(self.f.fileno())
        df = pd.DataFrame(self.rows)
        df.to_csv(self.index_path, mode="a", header=not os.path.exists(self.index_path), index=False)
        self.rows = []

    def close(self):
        self.flush_index()
        if self.f is not None:
            self.f.close()


# ---------------------------------------------------------------- dataset (CPU workers)

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import Dataset
except ImportError:  # the crop cutting does not need torch
    torch, nn, Dataset = None, None, object


FLUX_R = 12              # px: pixels this close to an annotated centerline get an offset target
FLUX_NONE = 127          # int8 offset target: no target at this pixel


def flux_targets(center, r=FLUX_R):
    """int8 (2, h, w): (dy, dx) from each pixel to its nearest centerline pixel (`center` > 0) when that is within r
    px, else FLUX_NONE."""
    h, w = center.shape
    out = np.full((2, h, w), FLUX_NONE, np.int8)
    on = center > 0
    if not on.any():
        return out
    d, lab = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    cy, cx = np.nonzero(on)                      # label k (1-based) = k-th zero pixel of the source in raster order
    near = d <= r
    yy, xx = np.nonzero(near)
    k = lab[yy, xx] - 1
    out[0, yy, xx] = np.clip(cy[k] - yy, -r, r).astype(np.int8)
    out[1, yy, xx] = np.clip(cx[k] - xx, -r, r).astype(np.int8)
    return out


# ---------------------------------------------------------------- v3: multi-curve labels from the curves CSV

PASTED_ID = 4000         # v3 curve id of a synthetic crossing's curve (curve ids are 1 + index in the curves CSV)
MASK_ID0 = 5000          # v3 ids of mask-only labels (a window without any centerline): MASK_ID0 + mask id
CNT_MAX = 3              # count classes: 0, 1, 2, 3+ curves within ~1.5 px
CNT_W = (1.0, 1.0, 2.0, 3.0)


def polys_rows(wid, curves_json):
    """(well id, [(curve index, (k, 2) float32 x, y piece), ...]) of a curves CSV row (`data.parse_curves` order)."""
    from .data import parse_curves
    return wid, [(k, np.asarray(p, np.float32)) for k, c in enumerate(parse_curves(curves_json)) for p in c]


def polys_write(items, prefix):
    """Write the polylines of many wells, `items` = iterable of `polys_rows` results, as `{prefix}.f32` (float32 x, y
    of every vertex) + `{prefix}.npz` (wells; per well its piece range; per piece its curve index and vertex range)."""
    wells, w0, pc, ps, pe = [], [], [], [], []
    n = 0
    with open(prefix + ".f32", "wb") as f:
        for wid, pieces in items:
            wells.append(wid)
            w0.append(len(pc))
            for k, a in pieces:
                f.write(np.ascontiguousarray(a, np.float32).tobytes())
                pc.append(k); ps.append(n); pe.append(n + len(a))
                n += len(a)
    w0.append(len(pc))
    np.savez(prefix + ".npz", wells=np.array(wells, dtype=object).astype(str), w0=np.array(w0, np.int64),
             curve=np.array(pc, np.int32), start=np.array(ps, np.int64), end=np.array(pe, np.int64))
    return len(wells), n


class Polys:
    """Read side of `polys_write`: `curves(well)` -> list of curves (lists of (k, 2) x, y pieces), as
    `data.parse_curves` gives them; the vertices are memory-mapped (shared by the data-loader workers)."""

    def __init__(self, prefix):
        z = np.load(prefix + ".npz")
        self.prefix = prefix
        self.pos = {w: i for i, w in enumerate(z["wells"])}
        self.w0, self.curve, self.start, self.end = z["w0"], z["curve"], z["start"], z["end"]
        self._pts = None

    @property
    def pts(self):
        if self._pts is None:
            self._pts = np.memmap(self.prefix + ".f32", np.float32, "r").reshape(-1, 2)
        return self._pts

    def curves(self, wid):
        i = self.pos.get(str(wid))
        if i is None:
            return []
        out = {}
        for p in range(self.w0[i], self.w0[i + 1]):
            out.setdefault(int(self.curve[p]), []).append(np.asarray(self.pts[self.start[p]:self.end[p]]))
        return [out[k] for k in sorted(out)]


def curve_targets(curves, y0, x0, h, w, margin=8):
    """For the window (y0, x0, h, w) in well coordinates: uint16 `cid` (h, w), the 1-px centerlines of the curves
    (curve k -> k + 1; later curves drawn over earlier ones), and uint8 `cnt` (h, w), the number of curves whose
    centerline passes within ~1.5 px of the pixel (each curve's 1-px line dilated by 3 x 3, added)."""
    cid = np.zeros((h, w), np.uint16)
    cnt = np.zeros((h, w), np.uint8)
    for k, pieces in enumerate(curves):
        pts = []
        for p in pieces:
            if len(p) < 2:
                continue
            ys = p[:, 1]
            i0 = max(int(np.searchsorted(ys, y0 - margin, side="left")) - 1, 0)
            i1 = min(int(np.searchsorted(ys, y0 + h + margin, side="right")) + 1, len(p))
            if i1 - i0 < 2:
                continue
            q = p[i0:i1]
            if q[:, 0].max() < x0 - margin or q[:, 0].min() > x0 + w + margin:
                continue
            pts.append(np.rint(np.column_stack([q[:, 0] - x0, q[:, 1] - y0])).astype(np.int32))
        if not pts:
            continue
        cv2.polylines(cid, [q.reshape(-1, 1, 2) for q in pts], False, int(k + 1), thickness=1, lineType=cv2.LINE_8)
        allp = np.concatenate(pts)
        ya, yb = max(int(allp[:, 1].min()) - 2, 0), min(int(allp[:, 1].max()) + 3, h)
        xa, xb = max(int(allp[:, 0].min()) - 2, 0), min(int(allp[:, 0].max()) + 3, w)
        if yb <= ya or xb <= xa:
            continue
        sub = np.zeros((yb - ya, xb - xa), np.uint8)
        cv2.polylines(sub, [(q - [xa, ya]).astype(np.int32).reshape(-1, 1, 2) for q in pts], False, 1, thickness=1,
                      lineType=cv2.LINE_8)
        cnt[ya:yb, xa:xb] += cv2.dilate(sub, np.ones((3, 3), np.uint8))   # (cv2 thickness=3 draws +-2 px, not +-1)
    return cid, cnt


def v3_targets(inst, cid, cnt, far_px=3.0):
    """int16 embedding target (0 = none) of every ink pixel (inst > 0, shared ink included): the curve of its nearest
    centerline (`cid`); where two centerlines pass within ~1 px (cnt >= 2) or the nearest one is farther than
    `far_px`, the curve that its official mask id maps to (the majority curve of that id's unambiguous pixels),
    else none. A window without centerlines keeps the mask ids (MASK_ID0 + id)."""
    eid = np.zeros(inst.shape, np.int16)
    ink = inst > 0
    if not ink.any():
        return eid
    on = cid > 0
    if not on.any():
        m = ink & (inst < SHARED)
        eid[m] = MASK_ID0 + inst[m].astype(np.int16)
        return eid
    d, lab = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    cy, cx = np.nonzero(on)
    yy, xx = np.nonzero(ink)
    j = lab[yy, xx] - 1
    near = cid[cy[j], cx[j]].astype(np.int64)
    dd = d[yy, xx]
    amb = cnt[yy, xx] >= 2
    iv = inst[yy, xx].astype(np.int64)
    ok = ~amb & (dd <= 2) & (iv < SHARED)
    mp = np.zeros(256, np.int64)
    if ok.any():
        u, c = np.unique(iv[ok] * 65536 + near[ok], return_counts=True)
        o = np.lexsort((-c, u // 65536))
        u = u[o]
        first = np.r_[True, np.diff(u // 65536) != 0]
        mp[u[first] // 65536] = u[first] % 65536
    eid[yy, xx] = np.where(~amb & (dd <= far_px), near, mp[iv]).astype(np.int16)
    return eid


class CropData(Dataset):
    """Crops of a `ShardWriter` index. `__getitem__` returns (img uint8 (h, w, 3), inst uint8 (h, w), valid bool
    (h, w)) of a random (h, w) window of the stored crop, augmented when `augment`; with `flux` (and a "center" part in
    the index) also int8 (2, h, w) DeepFlux offset targets (`flux_targets`)."""

    def __init__(self, folder, index, h=768, w=1024, augment=True, p_cross=0.25, p_faint=0.15, p_perm=0.3,
                 p_hsv=0.5, p_flip=0.5, flux=False, polys=None):
        self.folder, self.index = folder, index.reset_index(drop=True)
        self.h, self.w, self.augment = h, w, augment
        self.p = dict(cross=p_cross, faint=p_faint, perm=p_perm, hsv=p_hsv, flip=p_flip)
        self.flux = bool(flux)
        self.polys = polys                 # v3: `Polys` of the wells -> per-curve targets (`__getitem__` doc)
        if self.flux and polys is None and "len_center" not in self.index:
            raise ValueError("flux targets need crops with a 'center' part (prep with the curves CSV)")
        self.fds = {}
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.index)

    def _read(self, i, part):
        r = self.index.iloc[i]
        fd = self.fds.get(r["shard"])
        if fd is None:
            fd = self.fds[r["shard"]] = os.open(os.path.join(self.folder, r["shard"]), os.O_RDONLY)
        return os.pread(fd, int(r[f"len_{part}"]), int(r[f"off_{part}"]))

    def _window(self, i, rng):
        """(img, inst, valid, cen) of a window of crop i; v3: cen = (cid, cnt) of `curve_targets`."""
        img = _unpng(self._read(i, "img"), color=True)
        inst = _unpng(self._read(i, "inst"))
        valid = _unpng(self._read(i, "valid")) > 0
        cen = _unpng(self._read(i, "center")) if self.flux and self.polys is None else None
        H, W = inst.shape
        h, w = min(self.h, H), min(self.w, W)
        best = None
        for _ in range(4):                               # prefer windows that hold some of the zone
            y0 = int(rng.integers(0, H - h + 1)) if self.augment else (H - h) // 2
            x0 = int(rng.integers(0, W - w + 1)) if self.augment else (W - w) // 2
            vf = valid[y0:y0 + h, x0:x0 + w].mean()
            if best is None or vf > best[0]:
                best = (vf, y0, x0)
            if vf >= 0.05:
                break
        _, y0, x0 = best
        img, inst, valid = img[y0:y0 + h, x0:x0 + w], inst[y0:y0 + h, x0:x0 + w], valid[y0:y0 + h, x0:x0 + w]
        if cen is not None:
            cen = cen[y0:y0 + h, x0:x0 + w]
        if self.polys is not None:
            r = self.index.iloc[i]
            cid, cnt = curve_targets(self.polys.curves(r["id"]), int(r["y0"]) + y0, int(r["x0"]) + x0, h, w)
            hh, ww = int(r["h"]) - y0, int(r["w"]) - x0     # rows / columns of the stored crop beyond the scan: none
            cid[max(hh, 0):] = 0; cid[:, max(ww, 0):] = 0
            cnt[max(hh, 0):] = 0; cnt[:, max(ww, 0):] = 0
        if (h, w) != (self.h, self.w):                    # stored crop smaller than asked: pad white / outside zone
            pi = np.full((self.h, self.w, 3), 255, np.uint8); pi[:h, :w] = img
            pl = np.zeros((self.h, self.w), np.uint8); pl[:h, :w] = inst
            pv = np.zeros((self.h, self.w), bool); pv[:h, :w] = valid
            img, inst, valid = pi, pl, pv
            if cen is not None:
                pc = np.zeros((self.h, self.w), np.uint8); pc[:h, :w] = cen
                cen = pc
            if self.polys is not None:
                pc = np.zeros((self.h, self.w), np.uint16); pc[:h, :w] = cid
                pn = np.zeros((self.h, self.w), np.uint8); pn[:h, :w] = cnt
                cid, cnt = pc, pn
        return img, inst, valid, ((cid, cnt) if self.polys is not None else cen)

    def __getitem__(self, i):
        if self.polys is not None:
            return self._item3(i)
        rng = self.rng
        img, inst, valid, cen = self._window(i, rng)
        if self.augment:
            p = self.p
            if rng.random() < p["flip"]:
                img, inst, valid = img[:, ::-1], inst[:, ::-1], valid[:, ::-1]
                cen = cen[:, ::-1] if cen is not None else None
            if rng.random() < p["flip"]:
                img, inst, valid = img[::-1], inst[::-1], valid[::-1]
                cen = cen[::-1] if cen is not None else None
            img, inst, valid = np.ascontiguousarray(img), np.ascontiguousarray(inst), np.ascontiguousarray(valid)
            cen = np.ascontiguousarray(cen) if cen is not None else None
            if rng.random() < p["cross"]:
                img, inst, cen = self._cross(img, inst, valid, cen, rng)
            if rng.random() < p["faint"]:
                img = faint_ink(img, inst, rng)
            if rng.random() < p["perm"]:
                img = np.ascontiguousarray(img[:, :, rng.permutation(3)])
            if rng.random() < p["hsv"]:
                img = hsv_jitter(img, rng)
        out = (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(inst)),
               torch.from_numpy(np.ascontiguousarray(valid)))
        if self.flux:
            out = out + (torch.from_numpy(flux_targets(cen)),)
        return out

    def _cross(self, img, inst, valid, cen, rng):
        """Synthetic crossing: one curve of another crop multiplied onto this one (shifted sideways), id PASTED;
        pixels where it meets this crop's ink become SHARED. Its centerline (when the crop has one) is added too."""
        j = int(rng.integers(len(self)))
        dimg, dinst, _, dcen = self._window(j, rng)
        labs, cnt = np.unique(dinst[(dinst > 0) & (dinst < PASTED)], return_counts=True)
        labs = labs[cnt >= 300]
        if not len(labs):
            return img, inst, cen
        m = cv2.dilate((dinst == rng.choice(labs)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        dx = int(rng.integers(-256, 257))
        m = np.roll(m, dx, axis=1)
        dimg = np.roll(dimg, dx, axis=1)
        if dx > 0:
            m[:, :dx] = False
        elif dx < 0:
            m[:, dx:] = False
        if m.sum() < 100:
            return img, inst, cen
        img = img.copy()
        img[m] = (img[m].astype(np.uint16) * dimg[m].astype(np.uint16) // 255).astype(np.uint8)
        inst = inst.copy()
        ink = (cv2.dilate((dimg < 200).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & m
        inst[ink & (inst == 0)] = PASTED
        inst[ink & (inst > 0) & (inst != PASTED)] = SHARED
        if cen is not None and dcen is not None:
            dc = np.roll(dcen, dx, axis=1) > 0
            cen = cen.copy()
            cen[dc & m] = PASTED
        return img, inst, cen


    def _item3(self, i):
        """v3: (img, inst, valid, eid int16 (`v3_targets`), cnt uint8 (0..CNT_MAX), cid int16 (centerlines)[, flux
        offsets from the centerlines])."""
        rng = self.rng
        img, inst, valid, (cid, cnt) = self._window(i, rng)
        if self.augment:
            p = self.p
            for ax in (1, 0):
                if rng.random() < p["flip"]:
                    sl = (slice(None), slice(None, None, -1)) if ax == 1 else (slice(None, None, -1),)
                    img, inst, valid, cid, cnt = img[sl], inst[sl], valid[sl], cid[sl], cnt[sl]
            img, inst, valid, cid, cnt = (np.ascontiguousarray(a) for a in (img, inst, valid, cid, cnt))
            if rng.random() < p["cross"]:
                img, inst, cid, cnt = self._cross3(img, inst, cid, cnt, rng)
            if rng.random() < p["faint"]:
                img = faint_ink(img, inst, rng)
            if rng.random() < p["perm"]:
                img = np.ascontiguousarray(img[:, :, rng.permutation(3)])
            if rng.random() < p["hsv"]:
                img = hsv_jitter(img, rng)
        eid = v3_targets(inst, cid, cnt)
        out = (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(inst)),
               torch.from_numpy(np.ascontiguousarray(valid)), torch.from_numpy(eid),
               torch.from_numpy(np.minimum(cnt, CNT_MAX).astype(np.uint8)), torch.from_numpy(cid.astype(np.int16)))
        if self.flux:
            out = out + (torch.from_numpy(flux_targets(cid)),)
        return out

    def _cross3(self, img, inst, cid, cnt, rng):
        """v3 synthetic crossing (as `_cross`): the pasted curve's centerline (the donor centerline most common under
        the chosen donor curve) gets id PASTED_ID and adds 1 to the count within ~1 px of it."""
        j = int(rng.integers(len(self)))
        dimg, dinst, _, (dcid, _) = self._window(j, rng)
        labs, c = np.unique(dinst[(dinst > 0) & (dinst < PASTED)], return_counts=True)
        labs = labs[c >= 300]
        if not len(labs):
            return img, inst, cid, cnt
        sel = dinst == rng.choice(labs)
        m = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ids, c = np.unique(dcid[m & (dcid > 0)], return_counts=True)
        dc = (dcid == ids[np.argmax(c)]) & m if len(ids) else np.zeros_like(m)
        dx = int(rng.integers(-256, 257))
        m, dimg, dc = np.roll(m, dx, axis=1), np.roll(dimg, dx, axis=1), np.roll(dc, dx, axis=1)
        if dx > 0:
            m[:, :dx] = False
        elif dx < 0:
            m[:, dx:] = False
        if m.sum() < 100:
            return img, inst, cid, cnt
        dc &= m
        img = img.copy()
        img[m] = (img[m].astype(np.uint16) * dimg[m].astype(np.uint16) // 255).astype(np.uint8)
        inst = inst.copy()
        ink = (cv2.dilate((dimg < 200).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & m
        inst[ink & (inst == 0)] = PASTED
        inst[ink & (inst > 0) & (inst != PASTED)] = SHARED
        if dc.any():
            cid = cid.copy()
            cid[dc] = PASTED_ID
            band = cv2.dilate(dc.astype(np.uint8), np.ones((3, 3), np.uint8))
            cnt = np.minimum(cnt.astype(np.int32) + band, 255).astype(np.uint8)
        return img, inst, cid, cnt


def faint_ink(img, inst, rng):
    """Lighten the ink of one curve (or of all ink) towards the paper."""
    labs = np.unique(inst[(inst > 0) & (inst < SHARED)])
    if not len(labs):
        return img
    m = inst == rng.choice(labs) if rng.random() < 0.7 else inst > 0
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    a = rng.uniform(0.35, 0.7)
    img = img.copy()
    img[m] = (255 - (255 - img[m].astype(np.float32)) * a).astype(np.uint8)
    return img


def hsv_jitter(img, rng, hue=4, sat=0.12, val=0.08):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1 - sat, 1 + sat), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(1 - val, 1 + val), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def sample_weights(index, crowd_min=6, crowd_share=0.5):
    """Sampling weight per crop so that crops with >= crowd_min curves make up `crowd_share` of the draws."""
    c = index["n_inst"].to_numpy() >= crowd_min
    f = c.mean()
    if f in (0.0, 1.0):
        return np.ones(len(index))
    return np.where(c, crowd_share / f, (1 - crowd_share) / (1 - f))


# ---------------------------------------------------------------- model (GPU)

if nn is not None:
    class VerticalBiGRU(nn.Module):
        """Residual one-layer bidirectional GRU down every column of a feature map, then GroupNorm."""

        def __init__(self, c):
            super().__init__()
            self.gru = nn.GRU(c, c // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.norm = nn.GroupNorm(16, c)

        def forward(self, x):
            b, c, h, w = x.shape
            seq = x.permute(0, 3, 2, 1).reshape(b * w, h, c)
            out, _ = self.gru(seq.contiguous())
            out = out.reshape(b, w, h, c).permute(0, 3, 2, 1)
            return self.norm(x + out)

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(16, cout), nn.SiLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(16, cout), nn.SiLU(inplace=True))

        def forward(self, x):
            return self.block(x)

    class ResBlock(nn.Module):
        """Pre-activation residual block without normalisation (full resolution: fp16 under autocast; GroupNorm
        would run in fp32), its last convolution zero-initialised (starts as the identity)."""

        def __init__(self, ch, dil=1):
            super().__init__()
            self.block = nn.Sequential(nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil), nn.SiLU(),
                                       nn.Conv2d(ch, ch, 3, padding=1))
            nn.init.zeros_(self.block[3].weight)
            nn.init.zeros_(self.block[3].bias)

        def forward(self, x):
            return x + self.block(x)

    def colour_feats(x):
        """(B, 3, H, W) RGB 0..1 -> saturation-weighted hue (s cos h, s sin h) and HSV saturation (B, 3, H, W)."""
        x = x.float()
        mx, mn = x.amax(1), x.amin(1)
        c = mx - mn
        s = c / mx.clamp(min=1e-3)
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        cc = c.clamp(min=1e-3)
        h = torch.where(mx == r, torch.remainder((g - b) / cc, 6.0), torch.where(mx == g, (b - r) / cc + 2, (r - g) / cc + 4))
        h = h * (np.pi / 3)
        return torch.stack([s * torch.cos(h), s * torch.sin(h), s], 1)

    class Net2(nn.Module):
        """ConvNeXt + vertical BiGRU U-Net -> (foreground logit (B, 1, H, W), unit embedding (B, E, H, W)[, offset
        to the nearest centerline in FLUX_R units (B, 2, H, W) when `flux`]). Input: float (B, 3, H, W) in 0..1, H and W
        multiples of 32."""

        def __init__(self, backbone="convnext_base.fb_in22k_ft_in1k_384", emb_dim=16, pretrained=True, chroma=True,
                     gru=True, flux=False, refine=False, count=False):
            super().__init__()
            import timm
            self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True)
            chs = self.encoder.feature_info.channels()
            self.chroma = chroma
            self.mix16 = VerticalBiGRU(chs[2]) if gru else nn.Identity()
            self.mix8 = VerticalBiGRU(chs[1]) if gru else nn.Identity()
            self.up16 = ConvBlock(chs[3] + chs[2], 256)
            self.up8 = ConvBlock(256 + chs[1], 192)
            self.up4 = ConvBlock(192 + chs[0], 128)
            self.up2 = ConvBlock(128, 96)
            self.up1 = ConvBlock(96 + 3 + int(chroma), 64)
            self.head_fg = nn.Conv2d(64, 1, 1)
            self.head_emb = nn.Conv2d(64, emb_dim, 1)
            self.head_off = nn.Conv2d(64, 2, 1) if flux else None   # DeepFlux offset (dy, dx) / FLUX_R
            self.refine = None
            if refine:                     # v3: native-resolution refinement, residual, zero-initialised output
                self.refine = nn.ModuleList([nn.Conv2d(64 + 3 + int(chroma) + 3, 96, 1), ResBlock(96, 1),
                                             ResBlock(96, 2), nn.SiLU()])
                self.refine_out = nn.Conv2d(96, 64, 1)
                nn.init.zeros_(self.refine_out.weight)
                nn.init.zeros_(self.refine_out.bias)
            self.head_cnt = nn.Conv2d(64, CNT_MAX + 1, 1) if count else None   # v3: curves within ~1.5 px (0..3+)
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        def forward(self, x):
            f4, f8, f16, f32 = self.encoder((x - self.mean) / self.std)
            f16, f8 = self.mix16(f16), self.mix8(f8)
            up = lambda v, ref: F.interpolate(v, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
            d = self.up16(torch.cat([up(f32, f16), f16], 1))
            d = self.up8(torch.cat([up(d, f8), f8], 1))
            d = self.up4(torch.cat([up(d, f4), f4], 1))
            d = self.up2(F.interpolate(d, scale_factor=2.0, mode="bilinear", align_corners=False))
            full = [x, x.amax(1, keepdim=True) - x.amin(1, keepdim=True)] if self.chroma else [x]
            d = self.up1(torch.cat([up(d, x), *full], 1))
            if self.refine is not None:
                r = self.refine[0](torch.cat([d, *full, colour_feats(x).to(d.dtype)], 1))
                for blk in self.refine[1:3]:          # full-resolution 96-ch activations: recompute per block
                    if torch.is_grad_enabled():
                        from torch.utils.checkpoint import checkpoint
                        r = checkpoint(blk, r, use_reentrant=False)
                    else:
                        r = blk(r)
                d = d + self.refine_out(self.refine[3](r))
            out = (self.head_fg(d), F.normalize(self.head_emb(d).float(), dim=1, eps=1e-6))
            if self.head_off is not None:
                out = out + (self.head_off(d),)
            if self.head_cnt is not None:
                out = out + (self.head_cnt(d),)
            return out


def build_net2(cfg, pretrained=True):
    return Net2(cfg.get("backbone", "convnext_base.fb_in22k_ft_in1k_384"), cfg.get("emb_dim", 16), pretrained,
                cfg.get("chroma", True), cfg.get("gru", True), cfg.get("flux", False), cfg.get("refine", False),
                cfg.get("count", False))


VAL_KEYS = ["val_prec", "val_rec", "val_f1", "val_same_p90", "val_diff_min", "val_near_min", "val_near_lt05",
            "val_flux_px", "val_cnt_acc", "val_cnt_rec2"]


def read_log(path):
    """train_net2's log.csv -> DataFrame (its validation rows carry the VAL_KEYS fields after the header's)."""
    import csv
    rows = list(csv.reader(open(path)))
    head, recs = rows[0], []
    for r in rows[1:]:
        if r and r != head:
            recs.append(dict(zip(head + VAL_KEYS, map(float, r))))
    return pd.DataFrame(recs)


def split_out(net, out):
    """(fg, emb, offset or None, count logits or None) of a Net2 forward (`net` may be DDP-wrapped)."""
    n = net.module if hasattr(net, "module") else net
    i, off, cnt = 2, None, None
    if getattr(n, "head_off", None) is not None:
        off, i = out[i], i + 1
    if getattr(n, "head_cnt", None) is not None:
        cnt = out[i]
    return out[0], out[1], off, cnt


def adapt_state(sd, net):
    """A checkpoint's state dict made loadable into `net` (with strict=False): tensors of another shape are left out,
    except an embedding head with fewer output channels, whose rows go into a zero head (the extra dimensions start
    at 0, so the normalised embedding starts unchanged)."""
    own = net.state_dict()
    out = {}
    for k, v in sd.items():
        if k not in own:
            continue
        v = v.float()
        if v.shape == own[k].shape:
            out[k] = v
        elif k.startswith("head_emb.") and v.shape[0] < own[k].shape[0] and v.shape[1:] == own[k].shape[1:]:
            z = torch.zeros(own[k].shape, dtype=torch.float32)
            z[:v.shape[0]] = v
            out[k] = z
    return out


def load_net2(path, device, ema=True):
    """Net2 from a training checkpoint (EMA weights by default) or an exported weights file."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_net2(ck["cfg"], pretrained=False)
    sd = ck["ema"] if ema and ck.get("ema") is not None else ck["model"]
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    return net.eval().to(device), ck


# ---------------------------------------------------------------- loss (GPU)

def _near_pairs(lab, u, near_px=24, ds=4):
    """(K, K) bool: curves u[i], u[j] come within ~near_px px of each other in the crop (on a 1/ds grid)."""
    m = (lab[None] == u[:, None, None]).float()[:, None]                       # K, 1, H, W
    m = F.max_pool2d(m, ds, ds)
    r = max(1, int(round(near_px / ds / 2)))
    d = F.max_pool2d(m, 2 * r + 1, 1, r)
    return (d.flatten(1) @ m.flatten(1).T) > 0


def disc_loss(emb, inst, valid, dv=0.15, dd=0.85, w_near=3.0, near_px=24, max_px=16384, eid=None, cid=None,
              w_near2=10.0, near2_px=4):
    """Discriminative loss on unit embeddings (B, E, H, W): pixels within dv of their curve mean, curve means at
    least dd apart (pairs of curves within near_px px weigh w_near). inst ids 1..254 count (SHARED = no id).
    v3: `eid` (B, H, W) int16 ids of every ink pixel (`v3_targets`, 0 = none) replace inst, and pairs whose
    centerlines (`cid`) come within near2_px px weigh w_near2."""
    B, E = emb.shape[:2]
    tot, n = emb.sum() * 0.0, 0
    stats = {"pull": 0.0, "push": 0.0}
    for b in range(B):
        img_lab = eid[b].long() if eid is not None else inst[b].long()
        lab = img_lab.reshape(-1)
        m = ((lab > 0) if eid is not None else (lab > 0) & (lab < SHARED)) & valid[b].reshape(-1)
        idx = torch.nonzero(m, as_tuple=True)[0]
        if len(idx) < 20:
            continue
        if len(idx) > max_px:
            idx = idx[torch.randperm(len(idx), device=idx.device)[:max_px]]
        e = emb[b].reshape(E, -1)[:, idx].float()
        u, inv = torch.unique(lab[idx], return_inverse=True)
        k = len(u)
        cnt = torch.bincount(inv, minlength=k).float()
        mu = torch.zeros(E, k, device=e.device).index_add_(1, inv, e) / cnt
        d = (e - mu[:, inv]).norm(dim=0)
        pull = (torch.zeros(k, device=e.device).index_add_(0, inv, F.relu(d - dv) ** 2) / cnt).mean()
        push = emb.sum() * 0.0
        if k > 1:
            dm = torch.cdist(mu.T, mu.T)
            off = ~torch.eye(k, dtype=torch.bool, device=e.device)
            with torch.no_grad():
                wt = 1.0 + (w_near - 1.0) * _near_pairs(img_lab, u.long(), near_px).float()
                if cid is not None and w_near2 > 0:
                    wt = torch.where(_near_pairs(cid[b].long(), u.long(), near2_px, ds=2), torch.full_like(wt, w_near2), wt)
            push = (wt[off] * F.relu(dd - dm[off]) ** 2).sum() / wt[off].sum()
        tot = tot + pull + push
        stats["pull"] += float(pull.detach())
        stats["push"] += float(push.detach())
        n += 1
    n = max(n, 1)
    return tot / n, {k: v / n for k, v in stats.items()}


def net2_loss(fg, emb, img, inst, valid, pos_weight=3.0, hard_ink=0.5, hard_bg=0.05, w_hard=0.5, w_emb=1.0, **emb_kw):
    """fg (B, 1, H, W) logits, emb (B, E, H, W), img float (B, 3, H, W) 0..1, inst uint8 (B, H, W), valid bool."""
    logit = fg[:, 0].float()
    y = (inst > 0).float()
    v = valid.float()
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    with torch.no_grad():
        chroma = img.amax(1) - img.amin(1)
        hard = ((chroma > 12 / 255) | (img.mean(1) > 0.55)).float()
        w = v * torch.where(y > 0, pos_weight * (1 + hard_ink * hard), torch.ones_like(y))
    l_bce = (bce * w).sum() / v.sum().clamp(min=1)
    bgv = bce[(y == 0) & valid]
    l_hard = bgv.topk(max(1, int(hard_bg * bgv.numel()))).values.mean() if bgv.numel() else logit.sum() * 0.0
    p = torch.sigmoid(logit) * v
    yv = y * v
    dice = (1 - (2 * (p * yv).sum((1, 2)) + 1) / (p.sum((1, 2)) + yv.sum((1, 2)) + 1)).mean()
    l_emb, es = disc_loss(emb, inst, valid, **emb_kw)
    total = l_bce + w_hard * l_hard + dice + w_emb * l_emb
    return total, {"bce": float(l_bce.detach()), "hard": float(l_hard.detach()), "dice": float(dice.detach()),
                   "emb": float(l_emb.detach()), **es}


def count_loss(logits, cnt, inst, valid):
    """Class-weighted (CNT_W) cross-entropy of the count logits (B, CNT_MAX + 1, H, W) on the in-zone ink pixels."""
    m = (inst > 0) & valid
    if not m.any():
        return logits.sum() * 0.0
    t = cnt.long().clamp(max=CNT_MAX)[m]
    lg = logits.float().permute(0, 2, 3, 1)[m]
    return F.cross_entropy(lg, t, weight=torch.tensor(CNT_W, device=lg.device))


def flux_loss(off, tgt, valid, beta=0.1):
    """Smooth-L1 of the predicted offsets (B, 2, H, W, in FLUX_R units) against the int8 targets (B, 2, H, W,
    FLUX_NONE = none) over the in-zone pixels that have a target."""
    m = (tgt[:, 0] != FLUX_NONE) & valid
    if not m.any():
        return off.sum() * 0.0
    t = tgt.float().permute(0, 2, 3, 1)[m] / FLUX_R
    o = off.float().permute(0, 2, 3, 1)[m]
    return F.smooth_l1_loss(o, t, beta=beta)


def flux_blend(p, off, alpha=0.25, sigma=1.25, p_src=0.55, mass0=2.5, gain=2.0, top=0.9):
    """DeepFlux votes (after Aeterna's `vote_mass` / `vote_map` / `blend`): pixels with p > p_src deposit p at their
    predicted nearest centerline pixel (offset x FLUX_R, rounded); the mass is smoothed by a peak-normalised Gaussian
    (sigma), mapped to top x sigmoid(gain x (mass - mass0)), and p + alpha x max(vote - p, 0) is returned.
    p (H, W) float in 0..1, off (2, H, W) in FLUX_R units (torch, same device)."""
    if alpha <= 0:
        return p
    h, w = p.shape
    ys, xs = torch.nonzero(p > p_src, as_tuple=True)
    if not len(ys):
        return p
    ty = (ys.float() + off[0, ys, xs].float() * FLUX_R).round().long().clamp(0, h - 1)
    tx = (xs.float() + off[1, ys, xs].float() * FLUX_R).round().long().clamp(0, w - 1)
    mass = torch.zeros(h * w, device=p.device, dtype=torch.float32).index_add_(0, ty * w + tx, p[ys, xs].float())
    mass = mass.view(1, 1, h, w)
    if sigma > 0:
        r = max(1, int(np.ceil(3 * sigma)))
        g = torch.exp(-torch.arange(-r, r + 1, device=p.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
        mass = F.conv2d(mass, g.view(1, 1, 1, -1), padding=(0, r))
        mass = F.conv2d(mass, g.view(1, 1, -1, 1), padding=(r, 0))
    vote = top * torch.sigmoid(gain * (mass[0, 0] - mass0))
    return p + alpha * (vote - p).clamp(min=0)


# ---------------------------------------------------------------- inference (GPU)

def embedding_maps2(net, image, device, band=1536, halo=128, emb_thr=EMB_THR, amp=True, flux=None, count=False):
    """Like `embed.embedding_maps`: uint8 probability (H, W) and (rows, cols, float16 embeddings) of the pixels with
    p >= emb_thr, from row bands of `band` rows (+ `halo` rows of context on both sides) over the full width.
    `flux` (a dict of `flux_blend` keywords, model with an offset head): the probability is the DeepFlux-blended one
    (votes cast over the whole band, halo included). A list of such dicts returns a list of (prob, feats), one per
    dict, from one pass of the network (None in the list = no blending). `count` (v3 model with a count head): each
    result also carries uint8 count classes (0..CNT_MAX, argmax) of the same pixels: (prob, feats, counts)."""
    many = isinstance(flux, (list, tuple))
    fl = list(flux) if many else [flux]
    res = _maps_bands(net, image, device, band, halo, emb_thr, amp, fl, count)
    return res if many else res[0]


def _maps_bands(net, image, device, band, halo, emb_thr, amp, fl, count=False):
    h, w = image.shape[:2]
    wp = int(np.ceil(w / 32) * 32)
    side = band + 2 * halo
    nv = len(fl)
    prob = [np.zeros((h, w), np.uint8) for _ in range(nv)]
    ys, xs, es, cs = [[] for _ in range(nv)], [[] for _ in range(nv)], [[] for _ in range(nv)], [[] for _ in range(nv)]
    if count and getattr(net, "head_cnt", None) is None:
        raise ValueError("count classes need a model with a count head")
    cuda = str(device).startswith("cuda")
    dt = torch.bfloat16 if cuda and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    with torch.no_grad():
        for y in range(0, h, band):
            t = np.full((side, wp, 3), 255, np.uint8)
            a, b = max(0, y - halo), min(h, y + band + halo)
            t[a - (y - halo):a - (y - halo) + (b - a), :w] = image[a:b]
            x = torch.from_numpy(t).to(device).permute(2, 0, 1)[None].float() / 255
            with torch.autocast("cuda", dtype=dt, enabled=amp and cuda):
                out = net(x)
            fg, emb, off, cl = split_out(net, out)
            hh = min(band, h - y)
            p_band = torch.sigmoid(fg[0, 0, :, :w].float())
            cb = cl[0].argmax(0).byte() if count else None
            for k, f in enumerate(fl):
                if f:
                    if off is None:
                        raise ValueError("flux blending needs a model with an offset head")
                    pb = flux_blend(p_band, off[0, :, :, :w], **f)
                else:
                    pb = p_band
                p = pb[halo:halo + hh]
                prob[k][y:y + hh] = (p * 255).round().clamp(0, 255).byte().cpu().numpy()
                fy, fx = torch.nonzero(p >= emb_thr, as_tuple=True)
                es[k].append(emb[0][:, fy + halo, fx].T.half().cpu().numpy())
                ys[k].append((fy + y).int().cpu().numpy())
                xs[k].append(fx.int().cpu().numpy())
                if count:
                    cs[k].append(cb[fy + halo, fx].cpu().numpy())
    res = []
    e_dim = net.head_emb.out_channels
    for k in range(nv):
        if not ys[k]:
            r = (prob[k], (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, e_dim), np.float16)))
            res.append(r + (np.zeros(0, np.uint8),) if count else r)
        else:
            r = (prob[k], (np.concatenate(ys[k]), np.concatenate(xs[k]), np.concatenate(es[k])))
            res.append(r + (np.concatenate(cs[k]),) if count else r)
    return res


def read_index(folder, split=None):
    df = pd.read_csv(os.path.join(folder, "index.csv"), dtype={"id": str})
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
