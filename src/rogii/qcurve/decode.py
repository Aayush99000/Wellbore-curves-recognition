"""Masks -> polylines for the query model, per metric window, plus window stitching and the oracle round trip.

A well is processed in non-overlapping 1,600-row windows (the metric's windows, from row 0), each run with `ctx`
rows of context above and below (window input = 1600 + 2 ctx rows, a multiple of 32). Per kept query: in every cell
row, the contiguous run of logit > 0 that holds the row's argmax gives x = its centre (or the sigmoid-weighted mean);
rows with no positive logit are absent. The row sequence is cut into separate curves where x jumps more than
`max_jump` px between consecutive present rows, and into pieces (null gaps of one curve) where more than `max_gap`
cell rows are missing. Window pieces are joined across window borders by a Hungarian match of end / start points.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import STRIDE
from .targets import pad32, strip_targets

WINDOW = 1600
CTX = 32


def runs_at_argmax(m):
    """m: (h2, w2) logits -> present (h2,) bool, lo, hi (h2,) int: the run of m > 0 around each row's argmax."""
    h2, w2 = m.shape
    a = m.argmax(1)
    present = m[np.arange(h2), a] > 0
    neg = m <= 0
    idx = np.arange(w2)
    left = np.maximum.accumulate(np.where(neg, idx, -1), axis=1)
    right = np.minimum.accumulate(np.where(neg, idx, w2)[:, ::-1], axis=1)[:, ::-1]
    lo = left[np.arange(h2), a] + 1
    hi = right[np.arange(h2), a] - 1
    return present, lo, hi


def mask_to_rows(m, soft=False, sx=0.0, sy=0.0, stride=STRIDE, band=1.0):
    """(h2, w2) logits -> y, x, xl, xr (n,) in strip pixel coordinates, one entry per present cell row: x = centre
    (or sigmoid-weighted mean) of the run, [xl, xr] = the run's extent minus the target's `band` px on each side."""
    present, lo, hi = runs_at_argmax(m)
    r = np.nonzero(present)[0]
    if len(r) == 0:
        e = np.zeros(0)
        return e, e, e, e
    lo, hi = lo[r], hi[r]
    if soft:
        x = np.empty(len(r))
        for k, (rr, a, b) in enumerate(zip(r, lo, hi)):
            p = 1 / (1 + np.exp(-m[rr, a:b + 1].astype(np.float64)))
            c = np.arange(a, b + 1) * stride + (stride - 1) / 2
            x[k] = (p * c).sum() / p.sum()
    else:
        x = (lo + hi) * stride / 2 + (stride - 1) / 2            # centre of cells lo..hi in pixels
    xl = lo * stride + (stride - 1) / 2 + band
    xr = hi * stride + (stride - 1) / 2 - band
    xl, xr = np.minimum(xl, x), np.maximum(xr, x)
    y = r * stride + (stride - 1) / 2
    return y + sy, x + sx, xl + sx, xr + sx


def _points(y, x, xl, xr, wide):
    """Polyline vertices of consecutive rows; a row whose extent is wider than `wide` px becomes a horizontal stroke
    (two vertices, entered from the end nearer the previous vertex)."""
    if wide is None or xl is None:
        return np.column_stack([x, y])
    pts, px = [], None
    for yy, xx, a, b in zip(y, x, xl, xr):
        if b - a > wide:
            if px is not None and abs(b - px) < abs(a - px):
                a, b = b, a
            pts += [(a, yy), (b, yy)]
            px = b
        else:
            pts.append((xx, yy))
            px = xx
    return np.asarray(pts, np.float64)


def rows_to_curves(y, x, xl=None, xr=None, wide=4.0, max_gap=2, max_jump=64.0, stride=STRIDE, simplify=0.75):
    """One query's rows -> list of curves (lists of (k, 2) x, y pieces): a new curve where consecutive rows' extents
    are more than `max_jump` px apart, a new piece (null gap) where more than `max_gap` cell rows are missing; rows
    wider than `wide` px are drawn as horizontal strokes (None = centre points only)."""
    if len(y) == 0:
        return []
    if xl is not None:
        d = np.maximum(0, np.maximum(xl[1:] - xr[:-1], xl[:-1] - xr[1:]))
    else:
        d = np.abs(np.diff(x))
    cuts = np.flatnonzero(d > max_jump) + 1
    curves = []
    for seg in np.split(np.arange(len(y)), cuts):
        gaps = np.flatnonzero(np.diff(y[seg]) > (max_gap + 1) * stride) + 1
        pieces = []
        for g in np.split(seg, gaps):
            p = _points(y[g], x[g], None if xl is None else xl[g], None if xr is None else xr[g], wide)
            p = p.astype(np.float32)
            if simplify and len(p) > 2:
                p = cv2.approxPolyDP(p.reshape(-1, 1, 2), simplify, False).reshape(-1, 2)
            pieces.append(p)
        curves.append(pieces)
    return curves


def decode_window(masks, probs, y_top, keep_p=0.05, row0=0, row1=None, soft=False, sx=0.0, sy=0.0, **kw):
    """masks (Q, h2, w2) logits of a window input whose first row is well row `y_top`; only strip rows
    [row0, row1) are kept (the window proper, without context). Returns [(score, pieces in well coords)]."""
    out = []
    for q in np.nonzero(probs >= keep_p)[0]:
        y, x, xl, xr = mask_to_rows(masks[q], soft=soft, sx=sx, sy=sy)
        ok = (y >= row0) & (y < (row1 if row1 is not None else np.inf))
        for pieces in rows_to_curves(y[ok] + y_top, x[ok], xl[ok], xr[ok], **kw):
            out.append((float(probs[q]), pieces))
    return out


def stitch(windows, max_dx=6.0, max_dy=8.0):
    """windows: list (in order) of lists of (score, pieces). Joins a curve ending within `max_dy` rows of a window's
    bottom border to a curve of the next window starting within `max_dy` rows of it, x within `max_dx` px (Hungarian
    on |dx|). Returns [(score, pieces)] with joined curves' pieces concatenated (score = length-weighted mean)."""
    chains = []                                    # each: [score_sum, length, pieces]
    prev = []                                      # (chain index, end point) of the previous window's curves
    for win in windows:
        cur = []
        starts = []
        for s, pieces in win:
            ln = sum(len(p) for p in pieces)
            cur.append((s, ln, pieces))
            starts.append(pieces[0][0])
        link = {}
        if prev and cur:
            ends = np.array([e for _, e in prev])
            st = np.array(starts)
            dx = np.abs(ends[:, None, 0] - st[None, :, 0])
            dy = st[None, :, 1] - ends[:, None, 1]
            ok = (dx <= max_dx) & (dy >= 0) & (dy <= max_dy)
            if ok.any():
                c = np.where(ok, dx, 1e6)
                pi, ci = linear_sum_assignment(c)
                for a, b in zip(pi, ci):
                    if ok[a, b]:
                        link[b] = prev[a][0]
        new_prev = []
        for j, (s, ln, pieces) in enumerate(cur):
            if j in link:
                ch = chains[link[j]]
                ch[0] += s * ln
                ch[1] += ln
                ch[2] = ch[2] + [np.asarray(p) for p in pieces]
                ci = link[j]
            else:
                chains.append([s * ln, ln, [np.asarray(p) for p in pieces]])
                ci = len(chains) - 1
            new_prev.append((ci, pieces[-1][-1]))
        prev = new_prev
    out = []
    for ssum, ln, pieces in chains:
        merged = [pieces[0]]
        for p in pieces[1:]:                          # touching pieces across a border -> one piece
            if len(merged[-1]) and len(p) and 0 <= p[0][1] - merged[-1][-1][1] <= STRIDE * 2:
                merged[-1] = np.vstack([merged[-1], p])
            else:
                merged.append(p)
        out.append((ssum / max(ln, 1), merged))
    return out


def window_rows(H, window=WINDOW, ctx=CTX):
    """[(y_top, h, row0, row1)] per metric window: input rows y_top .. y_top + h - 1 (h = window + 2 ctx, may run
    past the image: padded), kept strip rows [row0, row1)."""
    out = []
    for w0 in range(0, H, window):
        out.append((w0 - ctx, window + 2 * ctx, ctx, ctx + min(window, H - w0)))
    return out


def oracle_curves(curves, rects, H, W, logit=6.0, keep_p=0.5, **kw):
    """Round trip of the ground truth through targets -> perfect logits -> decode -> stitch (tests the geometry of
    targets and decoder; the 1st place's stride-2 oracle scored 0.9996). Returns a list of curves (pieces)."""
    wins = []
    for y_top, h, row0, row1 in window_rows(H):
        t = strip_targets(curves, rects, y_top, h, W)
        w2 = pad32(W) // STRIDE
        if len(t["lohi"]) == 0:
            wins.append([])
            continue
        cols = np.arange(w2)
        lo, hi = t["lohi"][..., :1].astype(np.int64), t["lohi"][..., 1:].astype(np.int64)
        m = np.where((cols >= lo) & (cols <= hi) & (lo >= 0), logit, -logit).astype(np.float32)
        wins.append(decode_window(m, np.ones(len(m)), y_top, keep_p=keep_p, row0=row0, row1=row1, **kw))
    return [pieces for _, pieces in stitch(wins)]
