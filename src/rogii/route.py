"""Window routing: take each 1,600-row metric window from one of two predictions (notebook 23).

The metric scores every window on its own (points are resampled every 1 px, cut at window borders and matched
per window), so a submission may take window w from prediction A and window w + 1 from prediction B. Pieces are
cut exactly at the window borders (interpolated), so the routed curves score, window by window, like the source
they come from (up to a resampling point at the border).

Features need no zone (the test zone is hidden): curves are counted per window over the whole image.
"""
import numpy as np

from .data import WINDOW, parse_curves
from .geometry import resample_piece

MIN_PTS = 50


def split_by_window(p, window=WINDOW):
    """One piece (k, 2) -> [(window, piece), ...], cut at the window borders (crossing points inserted)."""
    p = np.asarray(p, float).reshape(-1, 2)
    if len(p) < 2:
        return [(int(np.floor(p[0, 1] / window)), p)] if len(p) else []
    ya, yb = p[:-1, 1], p[1:, 1]
    lo, hi = np.minimum(ya, yb), np.maximum(ya, yb)
    first = np.floor(lo / window) + 1                     # first border strictly above lo
    last = np.ceil(hi / window) - 1                       # last border strictly below hi
    cnt = np.maximum(last - first + 1, 0).astype(int)
    if cnt.any():
        seg = np.repeat(np.arange(len(cnt)), cnt)
        rank = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        up = yb[seg] > ya[seg]
        k = np.where(up, first[seg] + rank, last[seg] - rank) * window
        t = (k - ya[seg]) / (yb[seg] - ya[seg])
        new = p[seg] + t[:, None] * (p[seg + 1] - p[seg])
        q = np.insert(p, seg + 1, new, axis=0)
    else:
        q = p
    sw = np.floor((q[:-1, 1] + q[1:, 1]) / 2 / window).astype(int)
    cuts = np.flatnonzero(np.diff(sw)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(sw)]
    return [(int(sw[s]), q[s:e + 1]) for s, e in zip(starts, ends)]


def keep_windows(curves, keep, window=WINDOW):
    """Curves (lists of pieces) restricted to the windows for which `keep(window)` is True."""
    out = []
    for pieces in curves:
        kept = []
        for p in pieces:
            parts = split_by_window(p, window)
            flags = [keep(w) for w, _ in parts]
            if all(flags):
                kept.append(np.asarray(p, float))         # uncut: resampled exactly as in the source
                continue
            run = []                                      # join consecutive kept windows into one piece
            for (w, q), f in zip(parts, flags):
                if f:
                    run.append(q if not run else q[1:])
                elif run:
                    kept.append(np.concatenate(run)); run = []
            if run:
                kept.append(np.concatenate(run))
        if kept:
            out.append(kept)
    return out


def mix(curves_a, curves_b, use_b, window=WINDOW):
    """Window w from B if w in `use_b`, else from A. Inputs: JSON strings or lists of pieces."""
    a = parse_curves(curves_a) if isinstance(curves_a, str) else curves_a
    b = parse_curves(curves_b) if isinstance(curves_b, str) else curves_b
    use_b = set(use_b)
    return keep_windows(a, lambda w: w not in use_b, window) + keep_windows(b, lambda w: w in use_b, window)


def window_stats(curves, window=WINDOW, min_pts=MIN_PTS):
    """{window: (number of curves with >= min_pts resampled points there, their total points)} over the whole
    image (no zone)."""
    c = parse_curves(curves) if isinstance(curves, str) else curves
    out = {}
    for pieces in c:
        cnt = {}
        for p in pieces:
            if len(p) < 2:
                continue
            q = resample_piece(p, 1.0)
            w, n = np.unique(np.floor(q[:, 1] / window).astype(int), return_counts=True)
            for wi, ni in zip(w.tolist(), n.tolist()):
                cnt[wi] = cnt.get(wi, 0) + ni
        for wi, ni in cnt.items():
            if ni >= min_pts:
                n0, l0 = out.get(wi, (0, 0))
                out[wi] = (n0 + 1, l0 + ni)
    return out


FEATURES = ["n_a", "n_b", "len_a", "len_b", "n_diff", "n_ratio", "len_ratio", "well_med_a", "well_med_b",
            "nb_n_a", "nb_n_b"]


RULES = {                                   # True = take the window from A (ours); X: DataFrame with FEATURES
    "ours traces >= k curves": lambda X, k: X["n_a"] >= k,
    "emb traces >= k curves": lambda X, k: X["n_b"] >= k,
    "max of both >= k": lambda X, k: np.maximum(X["n_a"], X["n_b"]) >= k,
    "well median (ours) >= k": lambda X, k: X["well_med_a"] >= k,
    "ours traces >= k and more than emb": lambda X, k: (X["n_a"] >= k) & (X["n_a"] > X["n_b"]),
}


def decide(router, X):
    """Bool array (True = window from A) for a router dict saved by notebook 23."""
    if router["kind"] == "rule":
        return np.asarray(RULES[router["rule"]](X, router["k"]), bool)
    return router["model"].predict(X[FEATURES].values) > router["margin"]


def mix_a(curves_a, curves_b, use_a, window=WINDOW):
    """Window w from A if w in `use_a`, else from B, including windows that no feature row covers (no curve of
    either with >= 50 points there). Notebook 23's `mix(a, b, use_b)` gave those windows to A, which cut B's
    curves there even when every scored window came from B."""
    a = parse_curves(curves_a) if isinstance(curves_a, str) else curves_a
    b = parse_curves(curves_b) if isinstance(curves_b, str) else curves_b
    use_a = set(use_a)
    return keep_windows(a, lambda w: w in use_a, window) + keep_windows(b, lambda w: w not in use_a, window)


def well_rows(curves_a, curves_b):
    """(windows, feature rows) of one well: every window where A or B has a curve with >= 50 points."""
    ws = sorted(set(window_stats(curves_a)) | set(window_stats(curves_b)))
    return ws, window_features(curves_a, curves_b, ws)


def routed_json(js_a, js_b, use_a, ws, serialize):
    """Submission JSON of one well and how it was made ("a" / "b": that source's JSON verbatim, "mix").
    `use_a`: bools per window of `ws` (True = A); `serialize`: curves (lists of pieces) -> JSON."""
    a_w = {w for w, u in zip(ws, use_a) if u}
    if not a_w:
        return js_b, "b"
    if len(a_w) == len(ws):
        return js_a, "a"
    return serialize(mix_a(js_a, js_b, a_w)), "mix"


def route_well(curves_a, curves_b, router):
    """Routed curves (lists of pieces) of one well; windows of either prediction are decided by `router`."""
    import pandas as pd
    ws, X = well_rows(curves_a, curves_b)
    if not ws:
        return []
    use_a = decide(router, pd.DataFrame(X, columns=FEATURES))
    return mix_a(curves_a, curves_b, {w for w, u in zip(ws, use_a) if u})


def window_features(curves_a, curves_b, windows):
    """Feature rows (FEATURES) for the given windows of one well: counts / lengths of A and B there, the well's
    median counts and the neighbour windows' mean counts."""
    sa, sb = window_stats(curves_a), window_stats(curves_b)
    med_a = float(np.median([v[0] for v in sa.values()])) if sa else 0.0
    med_b = float(np.median([v[0] for v in sb.values()])) if sb else 0.0
    rows = []
    for w in windows:
        na, la = sa.get(w, (0, 0))
        nb, lb = sb.get(w, (0, 0))
        nba = np.mean([sa.get(w + d, (0, 0))[0] for d in (-1, 1)])
        nbb = np.mean([sb.get(w + d, (0, 0))[0] for d in (-1, 1)])
        rows.append([na, nb, la, lb, na - nb, (na + 1) / (nb + 1), (la + 1) / (lb + 1), med_a, med_b, nba, nbb])
    return np.asarray(rows, float).reshape(-1, len(FEATURES))
