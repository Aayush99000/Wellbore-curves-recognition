"""Public pixel-embedding pipeline (reference for notebook 22).

The pieces come from two public, Apache-2.0 sources and are kept as close to them as possible:

* model + graph: Simon Makumi, "ROGII | U-Net + Pixel Embeddings | LB 0.5999"
  (kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999, version 375944065).
  ResNet-34 U-Net with 1 + 6 outputs (curve logit + 6-d pixel embedding); its post-processing cell is vendored
  verbatim in `vendor/makumi_graph_cell.txt` and checked against the SHA-256 pinned by Aeterna's repo.
* ranked pruning: Aeterna Data AI/ML Research, github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition
  (`research/embedding_inference.py`, `embedding_filter.py`, `embedding_graph.py`; fitted parameters
  `research/embedding_validity.json` -> `vendor/aeterna_ranked_filter.json`). Their public LB: 0.6818.

Differences from Aeterna's code: the official metric's private helpers (`_sample`, `_parse_curves`) are used when a
metric module is passed, else our own 1-px resampling / parser stand in (same features up to rounding).
"""
import ast
import hashlib
import json
import os

import numpy as np

from .geometry import resample_piece

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH_CELL = os.path.join(HERE, "vendor", "makumi_graph_cell.txt")
GRAPH_CELL_SHA256 = "415457c6a7b0a25e73157ecad7f2e12f0c107d49c92e4000b9f141c572df8e64"
RANKED_JSON = os.path.join(HERE, "vendor", "aeterna_ranked_filter.json")
CHECKPOINT_SHA256 = "37d2af42466c24ef037080a34cb9df34a5cf3f3df7c1f88cbb61be55d01ec8c2"
MAX_CURVE_LENGTH = 2_000_000
TILE, HALO, EMB_THR = 1024, 64, 0.3


# ---------------------------------------------------------------- model (GPU)

def build_net():
    """ResNet-34 U-Net with the parameter names and forward pass of the published checkpoint."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models import resnet34

    class Block(nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            def conv(c):
                return nn.Sequential(nn.Conv2d(c, outputs, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))
            self.conv1, self.conv2 = conv(inputs), conv(outputs)

        def forward(self, v, skip):
            v = F.interpolate(v, scale_factor=2, mode="nearest")
            if skip is not None:
                v = torch.cat((v, skip), dim=1)
            return self.conv2(self.conv1(v))

    class WellEmbeddingNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
            self.m = nn.Module()
            self.m.encoder = resnet34(weights=None)
            del self.m.encoder.fc
            self.m.decoder = nn.Module()
            widths = [(768, 256), (384, 128), (192, 64), (128, 32), (32, 16)]
            self.m.decoder.blocks = nn.ModuleList(Block(a, b) for a, b in widths)
            self.m.segmentation_head = nn.Sequential(nn.Conv2d(16, 7, 3, padding=1))

        def forward(self, image):                       # image: (B, H, W, 3) uint8
            e = self.m.encoder
            x = (image.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            f1 = e.relu(e.bn1(e.conv1(x)))
            f2 = e.layer1(e.maxpool(f1))
            f3 = e.layer2(f2)
            f4 = e.layer3(f3)
            v = e.layer4(f4)
            for block, skip in zip(self.m.decoder.blocks, (f4, f3, f2, f1, None)):
                v = block(v, skip)
            return self.m.segmentation_head(v)

    return WellEmbeddingNet()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_net(path, device, check=True):
    import torch
    if check and sha256(path) != CHECKPOINT_SHA256:
        raise ValueError(f"{path}: not the public ResNet-34 embedding checkpoint (SHA-256 differs)")
    net = build_net()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(device)


def embedding_maps(net, image, device, batch=6):
    """Probability map (H, W) uint8 and (rows, cols, 6-d float16 embeddings) of pixels with p >= 0.3.
    1,024 px tiles with a 64 px white halo, as in the public notebook."""
    import torch
    h, w = image.shape[:2]
    side = TILE + 2 * HALO
    pad = np.full((h + 2 * HALO + TILE, w + 2 * HALO + TILE, 3), 255, np.uint8)
    pad[HALO:HALO + h, HALO:HALO + w] = image
    prob = np.zeros((h, w), np.uint8)
    tiles = [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]
    ys, xs, es = [], [], []
    with torch.no_grad():
        for b in range(0, len(tiles), batch):
            sel = tiles[b:b + batch]
            t = torch.from_numpy(np.stack([pad[y:y + side, x:x + side] for y, x in sel])).to(device)
            o = net(t).float()[:, :, HALO:HALO + TILE, HALO:HALO + TILE]
            p = torch.sigmoid(o[:, 0])
            pb = (p * 255).round().byte().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(TILE, h - y), min(TILE, w - x)
                prob[y:y + hh, x:x + ww] = pb[j, :hh, :ww]
                fy, fx = torch.nonzero(p[j, :hh, :ww] >= EMB_THR, as_tuple=True)
                es.append(o[j, 1:, fy, fx].T.half().cpu().numpy())
                ys.append((fy + y).int().cpu().numpy())
                xs.append((fx + x).int().cpu().numpy())
    if not ys:
        return prob, (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 6), np.float16))
    return prob, (np.concatenate(ys), np.concatenate(xs), np.concatenate(es))


# ---------------------------------------------------------------- graph (CPU)

_GRAPH = {}


class ParallelTraceGuard:
    """Aeterna's parallel-trace merge guard (`research/embedding_graph.py`, Apache-2.0): every graph component keeps
    its horizontal extent at rows y % 16 == 0; a union is refused when the two components are more than 8 px apart
    at three consecutive samples (d, d + 16, d + 32)."""

    def __init__(self, labels, rows, left, right, components):
        self.ranges = [{} for _ in range(components)]
        for i in np.flatnonzero(rows % 16 == 0):
            self.ranges[labels[i]][int(rows[i])] = (int(left[i]), int(right[i]))

    def conflict(self, first, second):
        a, b = self.ranges[first], self.ranges[second]
        if len(a) > len(b):
            a, b = b, a
        sep = {d for d, (l, r) in a.items() if d in b and max(b[d][0] - r, l - b[d][1]) > 8}
        return any(d + 16 in sep and d + 32 in sep for d in sep)

    def merge(self, source, target):
        a, b = self.ranges[source], self.ranges[target]
        if len(a) > len(b):
            a, b = b, a
        for d, (l, r) in a.items():
            if d in b:
                l, r = min(l, b[d][0]), max(r, b[d][1])
            b[d] = l, r
        self.ranges[source] = {}
        self.ranges[target] = b


# the four insertion points of the guard in the pinned cell (Aeterna's `load_embedding_graph(parallel_guard=True)`)
GUARD_PATCH = [
    ("    root = np.arange(nC);", "    guard = ParallelTraceGuard(lab, y, x0, x1, nC)\n    root = np.arange(nC);"),
    ("        if kind == 1:\n            if nxt_gap", "        if guard.conflict(ri, rj):\n            continue\n        if kind == 1:\n            if nxt_gap"),
    ("        root[ri] = rj", "        guard.merge(ri, rj)\n        root[ri] = rj"),
    ("            root[small] = large;", "            if guard.conflict(small, large):\n                continue\n            guard.merge(small, large)\n            root[small] = large;"),
]


def load_graph(path=GRAPH_CELL, check=True, guard=False):
    """`curves_v2(prob, (py, px, pe), params)` from the vendored public cell (only its imports, functions and P2);
    `guard=True` adds Aeterna's parallel-trace merge guard."""
    if (path, guard) in _GRAPH:
        return _GRAPH[(path, guard)]
    src = open(path).read().rstrip("\n")
    if check and hashlib.sha256(src.encode()).hexdigest() != GRAPH_CELL_SHA256:
        raise ValueError("graph cell differs from the pinned public version")
    if guard:
        for a, b in GUARD_PATCH:
            if src.count(a) != 1:
                raise ValueError("expected one guard insertion point in the pinned graph")
            src = src.replace(a, b)
    tree = ast.parse(src)
    tree.body = [n for n in tree.body
                 if isinstance(n, (ast.Import, ast.ImportFrom))
                 or isinstance(n, ast.FunctionDef) and n.name != "post_job"
                 or isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "P2"]
    ns = {"np": np, "json": json, "os": os, "ParallelTraceGuard": ParallelTraceGuard}
    exec(compile(tree, path, "exec"), ns)
    _GRAPH[(path, guard)] = ns
    return ns


def graph_params():
    return dict(load_graph()["P2"])


def limit_parts(curves, max_len=MAX_CURVE_LENGTH):
    """Split continuous parts longer than the metric's limit at an existing vertex (Aeterna's limit_continuous_parts)."""
    out = []
    for curve in curves:
        gaps = [i for i, p in enumerate(curve) if p is None]
        bounds = [-1, *gaps, len(curve)]
        pieces, changed = [], False
        for a, b in zip(bounds, bounds[1:]):
            part = curve[a + 1:b]
            if len(part) < 2:
                pieces.append(part)
                continue
            st = np.diff(np.asarray(part, float), axis=0)
            L = np.r_[0.0, np.cumsum(np.hypot(st[:, 0], st[:, 1]))]
            first, lim = 0, max_len - 1.0
            while L[-1] - L[first] > lim:
                last = int(np.searchsorted(L, L[first] + lim, side="right")) - 1
                if last <= first:
                    raise ValueError("a single segment exceeds the continuous-part limit")
                pieces.append(part[first:last + 1])
                first, changed = last, True
            pieces.append(part[first:])
        if changed:
            rebuilt = []
            for i, piece in enumerate(pieces):
                if i:
                    rebuilt.append(None)
                rebuilt.extend(piece)
            out.append(rebuilt)
        else:
            out.append(curve)
    return out


def raw_curves(prob, feats, params=None, guard=False):
    """Public graph: competition-format curves (lists of [x, y] / None); `guard` adds the parallel-trace guard."""
    p = {"GAP_MAX": 300, **(params or {})}
    return limit_parts(load_graph(guard=guard)["curves_v2"](prob, feats, p))


# ---------------------------------------------------------------- ranked pruning (CPU)

def ranked_model(path=RANKED_JSON):
    return json.load(open(path))


def _pieces(curve):
    out, cur = [], []
    for p in curve:
        if p is None:
            if cur:
                out.append(np.asarray(cur, float))
            cur = []
        else:
            cur.append(p)
    if cur:
        out.append(np.asarray(cur, float))
    return out


def curve_features(pieces, prob, sample=None):
    """Aeterna's eight features of one curve and its number of occupied 50-row bands."""
    sample = sample or (lambda p: resample_piece(p, 1.0))
    h, w = prob.shape
    pts = np.concatenate([sample(p)[::4] for p in pieces])
    x = np.rint(pts[:, 0]).astype(np.int64).clip(0, w - 1)
    y = np.rint(pts[:, 1]).astype(np.int64).clip(0, h - 1)
    y, x = np.divmod(np.unique(y * w + x), w)
    peak = np.zeros(len(y), np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            np.maximum(peak, prob[(y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)], out=peak)
    conf = peak.astype(float) / 255
    bands = np.unique(y // 50)
    spread = np.quantile(x, 0.90) - np.quantile(x, 0.10)
    return [conf.mean(), np.quantile(conf, 0.10), (conf >= 0.95).mean(), np.log1p(len(y)), np.log1p(len(bands)),
            len(bands) / (bands[-1] - bands[0] + 1), np.log1p(len(pieces)), np.log1p(spread)], len(bands)


def match_proba(feats, model):
    beta = np.asarray(model["beta"])
    z = (np.asarray(feats, float) - model["mu"]) / np.asarray(model["std"])
    return 1 / (1 + np.exp(-(beta[0] + z @ beta[1:])))


def match_probas(curves, prob, model=None, metric=None):
    """Aeterna's P(match) of every curve (lists of (k, 2) pieces, as `data.parse_curves` gives); 0 if empty."""
    model = model or ranked_model()
    sample = getattr(metric, "_sample", None)
    out = np.zeros(len(curves))
    for i, c in enumerate(curves):
        ps = [np.asarray(p, float) for p in c if len(p)]
        if ps:
            f, _ = curve_features(ps, prob, sample)
            out[i] = float(match_proba(np.asarray(f, float)[None], model)[0])
    return out


def ranked_filter(curves, prob, model=None, metric=None, score_threshold=None, minimum_coverage=None):
    """Aeterna's version-5 filter: confidence floors, then drop the lowest P(match) curves below the threshold
    while keeping >= `minimum_coverage` of the curve-depth bands. Returns the kept curves in input order."""
    model = model or ranked_model()
    thr = model["score_threshold"] if score_threshold is None else score_threshold
    cov = model["minimum_coverage"] if minimum_coverage is None else minimum_coverage
    sample = getattr(metric, "_sample", None)
    idx, F, B = [], [], []
    for i, c in enumerate(curves):
        ps = [p for p in _pieces(c) if len(p)]
        if ps:
            f, b = curve_features(ps, prob, sample)
            idx.append(i); F.append(f); B.append(b)
    if not idx:
        return []
    F, B, idx = np.asarray(F), np.asarray(B), np.asarray(idx)
    conf = F[:, 0]
    ordinary, strict = conf >= model["confidence_floor"], conf >= model["strict_confidence_floor"]
    ob = B[ordinary].sum()
    keep = np.flatnonzero(strict if ob > 0 and B[strict].sum() / ob >= cov else ordinary)
    if len(keep):
        pm = match_proba(F[keep], model)
        sel = np.ones(len(keep), bool)
        total = int(B[keep].sum())
        avail = total - int(np.ceil(cov * total))
        for j in np.argsort(pm, kind="stable"):
            if pm[j] >= thr:
                break
            if B[keep][j] <= avail:
                sel[j] = False
                avail -= B[keep][j]
        keep = keep[sel]
    return [curves[i] for i in idx[keep]]


def trace(prob, feats, params=None, ranked=True, model=None, metric=None, **filter_kw):
    """prob + embeddings -> (raw curves, ranked curves) in competition format."""
    raw = raw_curves(prob, feats, params)
    return raw, (ranked_filter(raw, prob, model, metric, **filter_kw) if ranked else raw)


def filter_wells():
    """Batch-12 ids Aeterna used to fit / select the ranked filter (scores on them are optimistic for it)."""
    d = json.load(open(os.path.join(HERE, "vendor", "aeterna_filter_wells.json")))
    return set(d["validity_fit"]) | set(d["validity_selection"])


def trace_job(args):
    """CPU worker: maps (.npz written by the GPU part, deleted here) -> {(THR, score_threshold or None): JSON}.
    `keep` (path or None) stores a compressed copy of the maps for later notebooks."""
    import time
    src, keep, thrs, sts = args
    t0 = time.time()
    try:
        prob, feats = load_maps(src)
        if keep:
            save_maps(keep, prob, feats)
        os.remove(src)
        try:
            import metric                                # the official scorer, when it is on sys.path
        except ImportError:
            metric = None
        model, out = ranked_model(), {}
        for thr in thrs:
            raw = raw_curves(prob, feats, {"THR": thr})
            out[(thr, None)] = json.dumps(raw, separators=(",", ":"))
            for st in sts:
                out[(thr, st)] = json.dumps(ranked_filter(raw, prob, model, metric, score_threshold=st),
                                            separators=(",", ":"))
        return out, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return {}, time.time() - t0, repr(ex)[:300]


def trace_copy_job(args):
    """CPU worker: like `trace_job` for one (THR, cutoff), plus the copy candidates of the kept curves (notebook 25:
    `coincide.copy_features` with `match_probas` as the curve score, on the curves parsed back from their JSON).
    args (maps .npz, deleted here; image path; THR; cutoff) -> ({"json", "keys", "X"} or None, seconds, error)."""
    import time
    from threadpoolctl import threadpool_limits
    from . import coincide as CO
    from .data import load_image, parse_curves
    src, image_path, thr, st = args
    t0 = time.time()
    try:
        prob, feats = load_maps(src)
        os.remove(src)
        try:
            import metric
        except ImportError:
            metric = None
        with threadpool_limits(1):
            raw = raw_curves(prob, feats, {"THR": thr})
            js = json.dumps(ranked_filter(raw, prob, ranked_model(), metric, score_threshold=st), separators=(",", ":"))
            curves = parse_curves(js)
            keys, X = CO.copy_features(curves, match_probas(curves, prob, metric=metric), prob, load_image(image_path))
        return {"json": js, "keys": keys, "X": X}, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return None, time.time() - t0, repr(ex)[:300]


def save_maps(path, prob, feats):
    y, x, e = feats
    np.savez_compressed(path, prob=prob, y=y.astype(np.int32), x=x.astype(np.int32), e=e.astype(np.float16))


def load_maps(path):
    z = np.load(path)
    return z["prob"], (z["y"], z["x"], z["e"])


def fuse_maps(a, b, scale_a=1.0, scale_b=1.0, weight_a=0.5):
    """Map-level ensemble of two models' maps (`load_maps` format, same image): probability = weighted mean of the
    two; embeddings = both models' embeddings side by side, each times its scale, on the pixels both embed. With each
    scale = 1 / that model's EMB_T, the graph's Euclidean chain distance is the root sum of squares of the two
    models' distances in units of their own thresholds (both at their threshold -> sqrt(2))."""
    (pa, (ya, xa, ea)), (pb, (yb, xb, eb)) = a, b
    if pa.shape != pb.shape:
        raise ValueError(f"maps of different shapes {pa.shape} vs {pb.shape}")
    prob = np.round(weight_a * pa.astype(np.float32) + (1 - weight_a) * pb.astype(np.float32)).astype(np.uint8)
    w = pa.shape[1]
    ka = ya.astype(np.int64) * w + xa
    kb = yb.astype(np.int64) * w + xb
    key, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    e = np.hstack([ea[ia].astype(np.float32) * scale_a, eb[ib].astype(np.float32) * scale_b]).astype(np.float16)
    return prob, ((key // w).astype(np.int32), (key % w).astype(np.int32), e)
