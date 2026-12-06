"""Learned curve filter: keep a traced curve if a classifier says it will match a truth curve.

The hand pruning (`rogii.prune`: mean probability >= 0.93, length >= 400 px, top 100 by length x support)
judges a curve by two numbers. Notebook 16: false detections cost most in sparse windows (one-curve windows
0.64 -> 0.72 without them). Here every traced curve gets `CURVE_FEATURES` (length, support and its spread,
line width, colour against the background and its consistency, jaggedness, slope, duplicates of / crowding by
other curves, position, rank in the well), and a label from the metric's own matching: the share of its
points in windows where it is matched (Hungarian on F >= 0.5 against the truth, all candidates competing).

- `curve_features(curves, prob, image, zone)`: (n, len(CURVE_FEATURES)) float32;
- `curve_labels(curves, gt, zone)`: per curve, the matched share of its in-zone points;
- `well_rows(args)`: pool worker: trace a well (uncapped) -> features, labels, curves;
- `apply(curves, p, lengths, policy)`: keep p >= `p_min`, the `max_curves` best by p x length;
- `filter_curves(curves, prob, image, model)`: the whole filter at inference (prefilter, features, p, apply).

`MODEL_FEATURES` leaves out `zone_share`: the zone is not known at inference.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import data as D
from .evaluate import PAIR_F_MIN, TAU, _cover, window_points
from .geometry import in_zone, resample_piece

CURVE_FEATURES = ["log_len", "sup", "sup_min_piece", "n_pieces", "log_longest", "p10", "p50", "weak_share",
                  "log_yspan", "xspan", "slope_abs", "jag", "width_mean", "width_std", "ink_dist", "col_std",
                  "dup_share", "crowd", "x_rel", "zone_share", "rank_rel", "log_n_curves"]
MODEL_FEATURES = [f for f in CURVE_FEATURES if f != "zone_share"]
STEP = 4            # px between sampled points for the per-point features
WMAX = 15           # half window (px) for the line width


def _samples(pieces):
    pts = [resample_piece(np.asarray(p, float), STEP) for p in pieces if len(p) > 1]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _width(prob, x, y, thr=128):
    """Width (px) of the run of prob >= thr through each point (x, y), capped at 2 * WMAX + 1."""
    H, W = prob.shape
    xi = np.clip(np.rint(x).astype(int), 0, W - 1); yi = np.clip(np.rint(y).astype(int), 0, H - 1)
    off = np.arange(-WMAX, WMAX + 1)
    cols = np.clip(xi[:, None] + off[None], 0, W - 1)
    on = prob[yi[:, None], cols] >= thr
    c = WMAX
    left = np.where(~on[:, :c + 1][:, ::-1], np.arange(c + 1)[None], c + 1).min(1)    # first off going left
    right = np.where(~on[:, c:], np.arange(WMAX + 1)[None], WMAX + 1).min(1)
    return np.where(on[:, c], left + right - 1, 0).astype(float)


def curve_features(curves, prob, image, zone):
    """Feature matrix of traced curves (lists of pieces) on one well (zone None: zone_share = 1)."""
    zone = D.parse_zone(zone) if zone is not None else None
    H, W = prob.shape
    n = len(curves)
    if n == 0:
        return np.zeros((0, len(CURVE_FEATURES)), np.float32)
    bg = np.median(image[::max(1, H // 400), ::max(1, W // 100)].reshape(-1, 3), axis=0).astype(float)
    S = [_samples(c) for c in curves]
    allp = np.concatenate([s for s in S if len(s)]) if any(len(s) for s in S) else np.zeros((0, 2))
    owner = np.concatenate([np.full(len(s), k) for k, s in enumerate(S)]) if len(allp) else np.zeros(0, int)
    tree = cKDTree(allp) if len(allp) else None
    rows = []
    for k, (pieces, s) in enumerate(zip(curves, S)):
        lens = [float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in pieces if len(p) > 1]
        L = sum(lens)
        if len(s) == 0 or L <= 0:
            rows.append([0.0] * len(CURVE_FEATURES)); continue
        xi = np.clip(np.rint(s[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(s[:, 1]).astype(int), 0, H - 1)
        pv = prob[yi, xi].astype(float) / 255.0
        sups, off = [], 0
        for p in pieces:
            m = len(resample_piece(np.asarray(p, float), STEP)) if len(p) > 1 else 0
            if m:
                sups.append(pv[off:off + m].mean()); off += m
        wd = _width(prob, s[:, 0], s[:, 1])
        col = image[yi, xi].astype(float)
        o = np.sort(s[:, 1]); xs = s[np.argsort(s[:, 1], kind="stable"), 0]
        dx = np.diff(xs); dy = np.maximum(np.diff(o), 1e-6)
        dup = 0.0
        if tree is not None:
            nb = tree.query_ball_point(s, r=3.0)
            dup = float(np.mean([any(owner[j] != k for j in js) for js in nb]))
        rows.append([np.log1p(L), float(pv.mean()), float(min(sups) if sups else 0.0), float(len(lens)),
                     np.log1p(max(lens)), float(np.quantile(pv, 0.1)), float(np.median(pv)), float((pv < 0.5).mean()),
                     np.log1p(float(o[-1] - o[0])), float(xs.max() - xs.min()), float(np.median(np.abs(dx / dy))) if len(dx) else 0.0,
                     float(np.std(np.diff(dx))) if len(dx) > 1 else 0.0, float(wd.mean()), float(wd.std()),
                     float(np.linalg.norm(col.mean(0) - bg)), float(col.std(0).mean()), dup, 0.0,
                     float(xs.mean() / W), float(in_zone(s, zone).mean()) if zone is not None else 1.0, 0.0, np.log1p(n)])
    X = np.asarray(rows, np.float32)
    lsup = np.expm1(X[:, 0]) * X[:, 1]
    X[:, CURVE_FEATURES.index("rank_rel")] = np.argsort(np.argsort(-lsup)) / max(n, 1)
    # crowding: other curves whose row span overlaps and whose mean x lies within 50 px
    ylo = np.array([s[:, 1].min() if len(s) else 0 for s in S]); yhi = np.array([s[:, 1].max() if len(s) else 0 for s in S])
    xm = np.array([s[:, 0].mean() if len(s) else -1e9 for s in S])
    for k in range(n):
        ov = (ylo <= yhi[k]) & (yhi >= ylo[k]) & (np.abs(xm - xm[k]) <= 50)
        X[k, CURVE_FEATURES.index("crowd")] = float(ov.sum() - 1)
    return X


def curve_labels(curves, gt, zone):
    """Per traced curve: share of its in-zone points (1 px, rule "piece") in windows where the metric's matching
    pairs it with a truth curve (F >= PAIR_F_MIN, every traced curve competing)."""
    zone = D.parse_zone(zone)
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    pw, gw = window_points(curves, zone), window_points(gt, zone)
    tot = np.zeros(len(curves)); hit = np.zeros(len(curves))
    for w, P in pw.items():
        G = gw.get(w, [])
        for k, q in P:
            tot[k] += len(q)
        if not G:
            continue
        rec, _ = _cover(G, P, len(G), len(P), TAU)
        prc, _ = _cover(P, G, len(P), len(G), TAU)
        prc = prc.T
        F = np.where(rec + prc > 0, 2 * rec * prc / np.maximum(rec + prc, 1e-12), 0.0)
        gi, pi = linear_sum_assignment(-F)
        for g, p in zip(gi, pi):
            if F[g, p] >= PAIR_F_MIN:
                k, q = P[p]
                hit[k] += len(q)
    return np.where(tot > 0, hit / np.maximum(tot, 1), 0.0)


def prefilter(curves, piece_min_len=80.0, min_len=50.0):
    """Drop pieces shorter than piece_min_len, then curves shorter than min_len (as the hand policy does first)."""
    out = []
    for pieces in curves:
        keep = [np.asarray(p, np.float32) for p in pieces
                if len(p) > 1 and float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) >= piece_min_len]
        if keep and sum(float(np.hypot(*np.diff(p.astype(float), axis=0).T).sum()) for p in keep) >= min_len:
            out.append(keep)
    return out


def _length(pieces):
    return sum(float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in pieces if len(p) > 1)


def well_rows(args):
    """Pool worker: (image path, .npz map, truth JSON or None, zone JSON, threshold, tracker kwargs, linker path,
    keep curves, hand policy or None) -> {"X", "y" (None without truth), "curves" (if kept), "len", "base" (JSON
    of the hand-pruned curves, if a policy is given)}; None on error."""
    from threadpoolctl import threadpool_limits
    from . import linker as L, prune as P, submit as S, track as T
    from .infer import load_prob
    path, npz, gt, zone, thr, kw, lk, keep, base_policy = args
    try:
        prob = load_prob(npz)[0]
        image = D.load_image(path)
        with threadpool_limits(1):
            raw = T.track_curves(prob >= int(round(thr * 255)), image, linker=L._resolve(lk), prob=prob,
                                 **{**(kw or {}), "max_curves": 10 ** 6})
        base = S.to_json(P.apply(raw, P.piece_stats(raw, prob), base_policy)) if base_policy else None
        cs = prefilter(raw)
        X = curve_features(cs, prob, image, zone)
        y = curve_labels(cs, gt, zone) if gt is not None else None
        return {"X": X, "y": y, "curves": cs if keep else None, "len": np.array([_length(c) for c in cs]), "base": base}
    except Exception as e:  # noqa: BLE001
        print("well_rows failed", path, repr(e)[:200], flush=True)
        return None


def apply(curves, p, lengths, policy, return_idx=False):
    """Keep curves with p >= p_min and length >= min_len; the max_curves best by p x length (rank "p_len") or p.
    `return_idx`: also the indices of the kept curves."""
    keep = [(p[k] * lengths[k] if policy.get("rank", "p_len") == "p_len" else p[k], k) for k in range(len(curves))
            if p[k] >= policy["p_min"] and lengths[k] >= policy.get("min_len", 50.0)]
    keep.sort(key=lambda t: -t[0])
    idx = [k for _, k in keep[:int(policy["max_curves"])]]
    out = [curves[k] for k in idx]
    return (out, np.asarray(idx, int)) if return_idx else out


def filter_curves(curves, prob, image, model, return_p=False):
    """Inference: model = {"clf": fitted classifier on MODEL_FEATURES, "policy": {...}} -> kept curves
    (`return_p`: and their p)."""
    pol = model["policy"]
    cs = prefilter(curves, pol.get("piece_min_len", 80.0))
    if not cs:
        return (cs, np.zeros(0)) if return_p else cs
    X = curve_features(cs, prob, image, None)
    p = model["clf"].predict_proba(X[:, [CURVE_FEATURES.index(f) for f in MODEL_FEATURES]])[:, 1]
    out, idx = apply(cs, p, np.array([_length(c) for c in cs]), pol, return_idx=True)
    return (out, p[idx]) if return_p else out


def smooth(curves, k):
    """Each piece with x replaced by its running mean over k points (k odd; 1 = unchanged). The points stay where
    the tracker put them: resampling to 1 px first multiplied the points and made the official metric very slow."""
    if k <= 1:
        return curves
    out = []
    for pieces in curves:
        new = []
        for p in pieces:
            q = np.asarray(p, float)
            if len(q) > k:
                pad = np.r_[np.full(k // 2, q[0, 0]), q[:, 0], np.full(k // 2, q[-1, 0])]
                q = np.column_stack([np.convolve(pad, np.ones(k) / k, mode="valid"), q[:, 1]])
            new.append(q)
        out.append(new)
    return out


def wrap_jumps(gt, min_dx=60.0, max_dy=3.0):
    """{(curve index, window)} where a truth curve jumps sideways by >= min_dx px within <= max_dy rows (a curve
    leaving its track on one side and re-entering on the other, or a wild swing)."""
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    out = set()
    for k, pieces in enumerate(gt):
        for p in pieces:
            p = np.asarray(p, float)
            if len(p) < 2:
                continue
            d = np.diff(p, axis=0)
            j = np.flatnonzero((np.abs(d[:, 0]) >= min_dx) & (np.abs(d[:, 1]) <= max_dy))
            for i in j:
                out.add((k, int(p[i, 1] // D.WINDOW)))
    return out
