"""Writing submissions that the metric accepts.

The metric rejects the *whole* file if any well breaks a limit (see metric.py constants), so every
prediction goes through `sanitize_curves` before it is written.
"""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from .data import WINDOW, curves_to_json, parse_curves
from .geometry import piece_length, split_long_curves

MAX_COORD = 1e6
MAX_CURVES = 300
MAX_CURVE_LENGTH = 2_000_000
MAX_POINTS = 5_000_000          # checked here as submitted vertices per well (the strictest reading we can enforce)
MIN_LEN = 50


def curve_length(pieces):
    return sum(piece_length(p) for p in pieces)


def curve_windows(pieces, window=WINDOW):
    """Set of metric windows (rows // window) that a curve's pieces touch."""
    out = set()
    for p in pieces:
        y = np.asarray(p, float)[:, 1]
        out.update(range(int(np.floor(y.min() / window)), int(np.floor(y.max() / window)) + 1))
    return out


def pack_curves(curves, window=WINDOW):
    """Join curves that share no metric window into one submitted curve (pieces separated by null).

    The metric scores every window on its own and splits a curve at nulls, so in each window a packed
    curve is exactly the one original curve that lies there: the score does not change, but a well with
    hundreds of short curves fits under MAX_CURVES without dropping any. Longest curves are placed first;
    the pieces of a packed curve are ordered by their first row. Run `split_long_curves` afterwards.
    """
    items = sorted(((curve_length(c), curve_windows(c, window), c) for c in curves), key=lambda t: -t[0])
    bins = []                                   # [windows used, pieces]
    for _, wins, c in items:
        for b in bins:
            if not (b[0] & wins):
                b[0] |= wins
                b[1].extend(c)
                break
        else:
            bins.append([set(wins), list(c)])
    return [sorted(b[1], key=lambda p: float(np.asarray(p)[0, 1])) for b in bins]


def sanitize_curves(curves, min_len=MIN_LEN, max_curves=MAX_CURVES, max_points=MAX_POINTS, pack=False):
    """Make one well's curves (lists of (k, 2) pieces) safe to submit.

    - drops non-finite points and clips coordinates to [0, MAX_COORD)
    - rounds to whole pixels and removes repeated vertices (smaller files, same score)
    - drops curves shorter than `min_len` px (the metric ignores them anyway)
    - splits curves longer than the per-curve limit
    - `pack=True`: joins curves that share no metric window (see `pack_curves`), so nothing is dropped
    - keeps the `max_curves` longest curves
    - if the well still has too many vertices, simplifies the longest pieces until it fits
    """
    clean = []
    for pieces in curves:
        out = []
        for p in pieces:
            p = np.asarray(p, float).reshape(-1, 2)
            p = p[np.isfinite(p).all(1)]
            p = np.clip(np.rint(p), 0, MAX_COORD - 1)
            if len(p) > 1:
                keep = np.r_[True, (np.diff(p, axis=0) != 0).any(1)]
                p = p[keep]
            if len(p) >= 2:
                out.append(p)
        if out and curve_length(out) >= min_len:
            clean.append(out)
    clean = split_long_curves(clean)
    clean = [c for c in clean if curve_length(c) >= min_len]
    if pack and len(clean) > 1:
        clean = split_long_curves(pack_curves(clean))
    clean.sort(key=lambda c: -curve_length(c))
    clean = clean[:max_curves]
    n = sum(len(p) for c in clean for p in c)
    if n > max_points:
        from skimage.measure import approximate_polygon
        tol = 0.5
        while n > max_points and tol < 64:
            clean = [[approximate_polygon(p, tol) for p in c] for c in clean]
            n = sum(len(p) for c in clean for p in c)
            tol *= 2
    return clean


def check_curves_json(s):
    """List of problems (empty = OK) for one well's submission JSON string."""
    problems = []
    try:
        raw = json.loads(s)
    except Exception as e:  # noqa: BLE001
        return [f"not JSON: {e!r}"[:200]]
    if not isinstance(raw, list):
        return ["top level is not a list"]
    if len(raw) > MAX_CURVES:
        problems.append(f"{len(raw)} curves > {MAX_CURVES}")
    n_pts = 0
    for k, c in enumerate(raw):
        if not isinstance(c, list):
            problems.append(f"curve {k} is not a list"); continue
        pts = [p for p in c if p is not None]
        n_pts += len(pts)
        if any((not isinstance(p, list)) or len(p) != 2 for p in pts):
            problems.append(f"curve {k} has a point that is not [x, y]"); continue
        a = np.asarray(pts, float).reshape(-1, 2)
        if len(a) and (~np.isfinite(a)).any():
            problems.append(f"curve {k} has non-finite coordinates")
        if len(a) and (np.abs(a) >= MAX_COORD).any():
            problems.append(f"curve {k} has coordinates >= {MAX_COORD:g}")
        # metric.py limits every continuous part (between nulls), not the sum over a curve's parts
        L = max((piece_length(p) for p in parse_curves([c])[0]), default=0.0) if pts else 0.0
        if L > MAX_CURVE_LENGTH:
            problems.append(f"curve {k} part length {L:.0f} > {MAX_CURVE_LENGTH}")
    if n_pts > MAX_POINTS:
        problems.append(f"{n_pts} points > {MAX_POINTS}")
    return problems


def to_json(curves, sanitize=True, pack=False):
    """Curves (lists of pieces) -> submission JSON for one well."""
    return curves_to_json(sanitize_curves(curves, pack=pack) if sanitize else curves, as_int=True)


def check_submission(sub, ids=None):
    """DataFrame of problems per well (empty = OK). `ids`: the ids the file must contain."""
    rows = []
    if ids is not None:
        missing = set(ids) - set(sub["id"])
        extra = set(sub["id"]) - set(ids)
        if missing:
            rows.append({"id": "*", "problem": f"{len(missing)} ids missing"})
        if extra:
            rows.append({"id": "*", "problem": f"{len(extra)} unexpected ids"})
    if sub["id"].duplicated().any():
        rows.append({"id": "*", "problem": "duplicated ids"})
    for wid, s in zip(sub["id"], sub["curves"]):
        for p in check_curves_json(s):
            rows.append({"id": wid, "problem": p})
    return pd.DataFrame(rows, columns=["id", "problem"])


def write_submission(sub, path="submission.csv.zip", ids=None):
    """Check and write `sub` (columns id, curves) as a zipped CSV. Raises if any well breaks a limit."""
    bad = check_submission(sub, ids)
    if len(bad):
        raise ValueError(f"submission has {len(bad)} problems, first: {bad.head(5).to_dict('records')}")
    buf = io.StringIO()
    sub[["id", "curves"]].to_csv(buf, index=False)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", buf.getvalue())
    return path
