"""Polyline helpers: resampling, zone clipping, window bookkeeping (mirrors what the metric does)."""
import numpy as np

from .data import WINDOW


def resample_piece(p, step=1.0):
    """Points every `step` px along a polyline piece (k, 2) -> (m, 2). Keeps both ends."""
    p = np.asarray(p, float)
    if len(p) < 2:
        return p.copy()
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] == 0:
        return p[:1].copy()
    t = np.r_[np.arange(0.0, s[-1], step), s[-1]]
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def densify_piece(p, max_step=8.0):
    """Keep the original vertices and add points only on segments longer than `max_step`.
    Much lighter than `resample_piece` for long, wiggly curves (millions of px)."""
    p = np.asarray(p, float)
    if len(p) < 2:
        return p.copy()
    d = np.hypot(*np.diff(p, axis=0).T)
    n = np.maximum(1, np.ceil(d / max_step).astype(int))
    if (n == 1).all():
        return p.copy()
    seg = np.repeat(np.arange(len(d)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    pts = p[seg] + t[:, None] * (p[seg + 1] - p[seg])
    return np.vstack([pts, p[-1:]])


def resample_curve(pieces, step=1.0):
    """Resample every piece of a curve; returns a list of arrays (gaps stay gaps)."""
    return [resample_piece(p, step) for p in pieces]


def piece_length(p):
    p = np.asarray(p, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def in_zone(pts, zone):
    """Boolean mask: which points (m, 2) fall in any zone rectangle (n, 4)."""
    pts = np.asarray(pts, float)
    if len(pts) == 0 or len(zone) == 0:
        return np.zeros(len(pts), bool)
    x, y = pts[:, :1], pts[:, 1:2]
    z = np.asarray(zone)
    return ((x >= z[:, 0]) & (x <= z[:, 2]) & (y >= z[:, 1]) & (y <= z[:, 3])).any(1)


def zone_rect_of(pts, zone):
    """Index of the zone rectangle that holds most of the points (-1 if none)."""
    if len(pts) == 0 or len(zone) == 0:
        return -1
    x, y = pts[:, :1], pts[:, 1:2]
    z = np.asarray(zone)
    hit = (x >= z[:, 0]) & (x <= z[:, 2]) & (y >= z[:, 1]) & (y <= z[:, 3])
    counts = hit.sum(0)
    return int(counts.argmax()) if counts.max() > 0 else -1


MAX_CURVE_LEN = 2_000_000  # submission limit per curve (px)


def split_long_curves(curves, max_len=MAX_CURVE_LEN * 0.95):
    """Split any curve longer than `max_len` px into several curves (the metric rejects the whole
    submission otherwise). Length counts the jumps across `null` gaps too, to be safe."""
    out = []
    for pieces in curves:
        cur, used, prev = [], 0.0, None
        for p in pieces:
            p = np.asarray(p, float)
            if prev is not None and cur:
                used += float(np.hypot(*(p[0] - prev)))       # jump across the null gap
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            i = 0
            while True:
                j = int(np.searchsorted(s, s[i] + (max_len - used), side="right")) - 1
                if j >= len(p) - 1:                             # rest of the piece fits
                    if not (i > 0 and i == len(p) - 1):          # skip the lone end point of a split
                        cur.append(p[i:])
                        used += s[-1] - s[i]
                    break
                if j <= i:                                      # no room left in this curve
                    if cur:
                        out.append(cur)
                        cur, used = [], 0.0
                        continue
                    j = i + 1                                   # a single segment longer than max_len
                cur.append(p[i:j + 1])
                out.append(cur)
                cur, used = [], 0.0
                i = j
            prev = p[-1]
        if cur:
            out.append(cur)
    return out


def window_of(y):
    return np.floor(np.asarray(y) / WINDOW).astype(int)


def curves_per_window(curves, zone, min_len=50):
    """{window index: number of curves with >= min_len resampled in-zone points in that window}.
    `curves` are lists of pieces. Approximates which windows the metric scores."""
    counts = {}
    for pieces in curves:
        pts = np.concatenate(resample_curve(pieces)) if pieces else np.zeros((0, 2))
        pts = pts[in_zone(pts, zone)]
        if len(pts) == 0:
            continue
        w, n = np.unique(window_of(pts[:, 1]), return_counts=True)
        for wi, ni in zip(w.tolist(), n.tolist()):
            if ni >= min_len:
                counts[wi] = counts.get(wi, 0) + 1
    return counts
