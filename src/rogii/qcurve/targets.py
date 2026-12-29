"""Targets of the query model: one per curve, as row intervals at stride 2.

Coordinates: a polyline vertex (x, y) lies in pixel (rint(x), rint(y)) (integer = pixel centre). A strip covers well
rows y0 .. y0 + h - 1 and the full width (padded to a multiple of 32). At stride 2, cell (r, c) covers pixel rows
2r, 2r + 1 and columns 2c, 2c + 1 of the strip.

A curve's target in a strip is, per cell row, the interval [lo, hi] of cell columns its centreline touches, widened by
`hw` px on both sides (rows where the curve is absent: lo = hi = -1). Rasterising on the GPU from (N, h2, 2) intervals
is cheap and the stored targets stay small. Coincident curves stay separate targets (1st place: 0.867 vs 0.831 with
one target + count).
"""
import numpy as np

from . import STRIDE


def pad32(w):
    return (w + 31) // 32 * 32


def densify(p, step=0.5):
    """(k, 2) polyline -> points every <= `step` px along it (keeps the vertices)."""
    p = np.asarray(p, np.float64)
    if len(p) < 2:
        return p
    d = np.diff(p, axis=0)
    n = np.maximum(np.ceil(np.abs(d).max(1) / step).astype(int), 1)
    t = np.concatenate([np.arange(k) / k for k in n])
    seg = np.repeat(np.arange(len(d)), n)
    out = p[seg] + d[seg] * t[:, None]
    return np.vstack([out, p[-1:]])


def curve_rows(pieces, y0, h, margin=2):
    """Full-resolution per-row extent of a curve in strip rows 0..h-1: (lo, hi) float arrays (NaN where absent)."""
    lo = np.full(h, np.inf)
    hi = np.full(h, -np.inf)
    for p in pieces:
        p = np.asarray(p, np.float64)
        if len(p) == 0:
            continue
        ys = p[:, 1]
        if ys.max() < y0 - margin or ys.min() > y0 + h + margin:
            continue
        if np.all(np.diff(ys) >= 0):                       # curves never go up: cut the piece to the strip first
            i0 = max(int(np.searchsorted(ys, y0 - margin, side="left")) - 1, 0)
            i1 = min(int(np.searchsorted(ys, y0 + h + margin, side="right")) + 1, len(p))
            p = p[i0:i1]
        q = densify(p)
        r = np.rint(q[:, 1]).astype(np.int64) - y0
        ok = (r >= 0) & (r < h)
        if not ok.any():
            continue
        r, x = r[ok], q[ok, 0]
        np.minimum.at(lo, r, x)
        np.maximum.at(hi, r, x)
    bad = ~np.isfinite(lo)
    lo[bad] = np.nan
    hi[bad] = np.nan
    return lo, hi


def rows_to_cells(lo, hi, W, hw=1.0, stride=STRIDE):
    """Full-res per-row (lo, hi) -> per cell row int16 (h2, 2) [lo, hi] cell columns (-1, -1 = absent)."""
    h = len(lo)
    h2 = (h + stride - 1) // stride
    ok = np.isfinite(lo)
    plo = np.full(h, np.iinfo(np.int64).max, np.int64)
    phi = np.full(h, -1, np.int64)
    plo[ok] = np.clip(np.rint(lo[ok] - hw), 0, W - 1).astype(np.int64)
    phi[ok] = np.clip(np.rint(hi[ok] + hw), 0, W - 1).astype(np.int64)
    pad = h2 * stride - h
    if pad:
        plo = np.concatenate([plo, np.full(pad, np.iinfo(np.int64).max)])
        phi = np.concatenate([phi, np.full(pad, -1)])
    clo = plo.reshape(h2, stride).min(1)
    chi = phi.reshape(h2, stride).max(1)
    out = np.full((h2, 2), -1, np.int16)
    has = chi >= 0
    out[has, 0] = clo[has] // stride
    out[has, 1] = chi[has] // stride
    return out


def zone_cells(rects, y0, h, W, Wp=None, stride=STRIDE):
    """uint8 (h2, Wp2): 1 where the cell's centre lies inside a zone rectangle (x0, y0, x1, y1, well coords)."""
    Wp = Wp or pad32(W)
    h2, w2 = (h + stride - 1) // stride, Wp // stride
    yc = y0 + np.arange(h2) * stride + (stride - 1) / 2
    xc = np.arange(w2) * stride + (stride - 1) / 2
    z = np.zeros((h2, w2), np.uint8)
    for x0, ya, x1, yb in np.asarray(rects, float).reshape(-1, 4):
        rr = (yc >= ya) & (yc <= yb)
        cc = (xc >= x0) & (xc <= x1) & (xc < W)
        z[np.ix_(rr, cc)] = 1
    return z


def strip_targets(curves, rects, y0, h, W, hw=1.0, min_rows=4, zone_min=0.5, stride=STRIDE):
    """Targets of the strip (rows y0 .. y0 + h - 1, full width W) of a well with `curves` (`data.parse_curves`
    format) and zone `rects`:

    lohi    int16 (N, h2, 2) per-curve cell intervals (-1 = absent),
    ignore  bool (N,)  curves with fewer than `zone_min` of their cells inside the zone (a query matched to one gets
            no class or mask loss: the zone decides what is annotated),
    cid     int32 (N,) index of the curve in `curves`,
    zone    uint8 (h2, Wp2) zone cells (Wp = width padded to a multiple of 32).
    Curves present in fewer than `min_rows` cell rows are dropped."""
    Wp = pad32(W)
    zone = zone_cells(rects, y0, h, W, Wp, stride)
    lohis, ign, cid = [], [], []
    for k, pieces in enumerate(curves):
        lo, hi = curve_rows(pieces, y0, h)
        if not np.isfinite(lo).any():
            continue
        c = rows_to_cells(lo, hi, W, hw, stride)
        rows = np.nonzero(c[:, 0] >= 0)[0]
        if len(rows) < min_rows:
            continue
        mid = ((c[rows, 0].astype(np.int64) + c[rows, 1]) // 2).clip(0, zone.shape[1] - 1)
        inz = zone[rows, mid].mean()
        lohis.append(c)
        ign.append(inz < zone_min)
        cid.append(k)
    h2 = zone.shape[0]
    lohi = np.stack(lohis) if lohis else np.zeros((0, h2, 2), np.int16)
    return {"lohi": lohi, "ignore": np.asarray(ign, bool), "cid": np.asarray(cid, np.int32), "zone": zone}


def raster(lohi, w2):
    """numpy (N, h2, 2) intervals -> bool (N, h2, w2) masks (tests / oracle; training rasterises on the GPU)."""
    cols = np.arange(w2)
    lo, hi = lohi[..., :1].astype(np.int64), lohi[..., 1:].astype(np.int64)
    return (cols >= lo) & (cols <= hi) & (lo >= 0)
